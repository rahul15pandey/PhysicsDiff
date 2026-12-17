"""Counterfactual baselines behind the common interface generate(x, delta, K, seed) -> (B, K, T, F).

All optimization baselines use the same one-sided target term as PhysDiffCF,

    ReLU(y* + m - f(x'))^2 / delta^2,     y* = f(x) + delta, m = margin_frac * delta,

which is unit-invariant (the earlier MSE on min-max-scaled RUL was ~1e-4 and
was dominated by the proximity term, so those optimizers never left x). The
target weight is escalated per sample until the prediction reaches y* + m,
following Wachter et al.'s procedure of increasing lambda until the prediction
reaches the target. The margin m is a tuned hyperparameter of every method:
overshooting is how any method can trade proximity for robustness.

* WachterCF        - L1 proximity + target term (Wachter et al., 2018).
* DiCECF           - K candidates optimized jointly with a DPP diversity term
                     and temporal smoothness (Mothilal et al., 2020, adapted).
* RegistryCF       - WachterCF plus the calibrated constraint violation phi:
                     the same objective as PhysDiffCF without the diffusion prior.
* VAECF            - latent perturbation of a VAE trained on training windows,
                     decoded residually: x' = x + dec(mu + d) - dec(mu); each
                     candidate starts from a draw of the encoder posterior.
* PhysVAECF        - VAECF plus the calibrated constraint violation phi of the
                     decoded candidate (the latent-space instance of the
                     physics-informed framework; VAECF is its unconstrained counterpart).

Every method starts each of its K candidates from an independent random draw
(input noise of standard deviation 0.1 for the input-space optimizers, the
encoder posterior for VAE-CF), so all methods are equally stochastic.
* NUNCF            - nearest unlike neighbours: the K training windows closest
                     to x (L1) whose predicted RUL already meets the target.
"""

import copy

import torch
import torch.nn as nn


def _seeded_noise(shape, seed, device):
    gen = torch.Generator(device=device).manual_seed(int(seed))
    return torch.randn(shape, generator=gen, device=device)


class _EscalatingOptimizer:
    """Shared Adam loop with per-sample escalation of the target weight."""

    def __init__(self, predictor, lr=0.01, rounds=5, iters=200, lam0=1.0, growth=4.0, margin_frac=0.1):
        self.predictor = predictor.eval()
        self.lr, self.rounds, self.iters = lr, rounds, iters
        self.lam0, self.growth, self.margin_frac = lam0, growth, margin_frac

    def run(self, params, decode, y_target, delta, extra_loss, constraint=None, lam_con=0.0):
        """params: tensor(s) optimized; decode(params) -> (N, T, F) candidates;
        extra_loss(candidates) -> (N,) regularizers. constraint(candidates) -> (N,)
        violation that is zero when satisfied; its weight starts at lam_con and is
        escalated like the target weight while a candidate violates it (penalty method)."""
        lam = torch.full_like(y_target, self.lam0)
        lam_c = torch.full_like(y_target, lam_con)
        opt = torch.optim.Adam(params, lr=self.lr)
        margin = self.margin_frac * float(delta)
        for _ in range(self.rounds):
            for _ in range(self.iters):
                with torch.backends.cudnn.flags(enabled=False):
                    cand = decode()
                    pred = self.predictor(cand)
                    gap = torch.relu(y_target + margin - pred) ** 2 / float(delta) ** 2
                    loss = lam * gap + extra_loss(cand)
                    if constraint is not None:
                        loss = loss + lam_c * constraint(cand)
                    loss = loss.sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                cand = decode()
                still_short = self.predictor(cand) < y_target + margin
                lam = torch.where(still_short, lam * self.growth, lam)
                if constraint is not None:
                    lam_c = torch.where(constraint(cand) > 0, lam_c * self.growth, lam_c)
        with torch.no_grad():
            return decode().detach()


class WachterCF:
    name = "Wachter-CF"

    def __init__(self, predictor, init_noise=0.1, **opt_kwargs):
        self.predictor = predictor
        self.init_noise = init_noise
        self.opt = _EscalatingOptimizer(predictor, **opt_kwargs)

    def _proximity(self, x):
        return lambda cand: (cand - x).abs().mean(dim=(1, 2))

    def generate(self, x, delta, K, seed):
        B, T, F = x.shape
        with torch.no_grad():
            y_target = (self.predictor(x) + float(delta)).repeat_interleave(K)
        xr = x.repeat_interleave(K, dim=0)
        init = xr + self.init_noise * _seeded_noise(xr.shape, seed, x.device)  # random start for every candidate
        cand = init.clone().requires_grad_(True)
        out = self.opt.run([cand], lambda: cand, y_target, delta, self._proximity(xr))
        return out.view(B, K, T, F)


class RegistryCF(WachterCF):
    name = "Registry-CF"

    def __init__(self, predictor, registry, lam_phys=1.0, **kwargs):
        super().__init__(predictor, **kwargs)
        self.registry = registry
        self.lam_phys = lam_phys

    def _proximity(self, x):
        return lambda cand: (cand - x).abs().mean(dim=(1, 2)) + self.lam_phys * self.registry.violation(cand)


class DiCECF:
    name = "DiCE"

    def __init__(self, predictor, lam_prox=0.5, lam_div=1.0, lam_smooth=0.1, init_noise=0.1, **opt_kwargs):
        self.predictor = predictor
        self.lam_prox, self.lam_div, self.lam_smooth = lam_prox, lam_div, lam_smooth
        self.init_noise = init_noise
        self.opt = _EscalatingOptimizer(predictor, **opt_kwargs)

    def generate(self, x, delta, K, seed):
        B, T, F = x.shape
        with torch.no_grad():
            y_target = (self.predictor(x) + float(delta)).repeat_interleave(K)
        xr = x.repeat_interleave(K, dim=0)
        cand = (xr + self.init_noise * _seeded_noise(xr.shape, seed, x.device)).requires_grad_(True)
        dx = xr[:, 1:] - xr[:, :-1]

        def extra(c):
            prox = (c - xr).abs().mean(dim=(1, 2))
            smooth = ((c[:, 1:] - c[:, :-1]) - dx).abs().mean(dim=(1, 2))
            groups = c.view(B, K, -1)
            dist = torch.cdist(groups, groups, p=1) / groups.shape[-1]
            kernel = 1.0 / (1.0 + dist) + 1e-4 * torch.eye(K, device=c.device)
            dpp = torch.logdet(kernel)  # larger = more diverse
            return self.lam_prox * prox + self.lam_smooth * smooth - self.lam_div * dpp.repeat_interleave(K) / K

        out = self.opt.run([cand], lambda: cand, y_target, delta, extra)
        return out.view(B, K, T, F)


class _MLPVAE(nn.Module):
    def __init__(self, seq_length, num_features, latent_dim=16, hidden=256):
        super().__init__()
        d = seq_length * num_features
        self.shape = (seq_length, num_features)
        self.enc = nn.Sequential(nn.Flatten(), nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, hidden // 2), nn.ReLU())
        self.mu = nn.Linear(hidden // 2, latent_dim)
        self.logvar = nn.Linear(hidden // 2, latent_dim)
        self.dec = nn.Sequential(nn.Linear(latent_dim, hidden // 2), nn.ReLU(), nn.Linear(hidden // 2, hidden),
                                 nn.ReLU(), nn.Linear(hidden, d))

    def encode(self, x):
        h = self.enc(x)
        return self.mu(h), self.logvar(h)

    def decode(self, z):
        return self.dec(z).view(-1, *self.shape)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.decode(z), mu, logvar


def train_vae(train_x, val_x, device, latent_dim=16, epochs=200, lr=1e-3, beta=1.0, batch_size=256,
              patience=20, seed=0):
    torch.manual_seed(seed)
    T, F = train_x.shape[1:]
    vae = _MLPVAE(T, F, latent_dim).to(device)
    opt = torch.optim.Adam(vae.parameters(), lr=lr)
    xt = torch.as_tensor(train_x, dtype=torch.float32)
    xv = torch.as_tensor(val_x, dtype=torch.float32).to(device)

    def elbo(xb, recon, mu, logvar):
        rec = ((recon - xb) ** 2).sum(dim=(1, 2))
        kl = -0.5 * (1 + logvar - mu ** 2 - logvar.exp()).sum(dim=1)
        return (rec + beta * kl).mean()

    best, best_state, wait = float("inf"), None, 0
    gen = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        vae.train()
        perm = torch.randperm(len(xt), generator=gen)
        for i in range(0, len(xt), batch_size):
            xb = xt[perm[i:i + batch_size]].to(device)
            loss = elbo(xb, *vae(xb))
            opt.zero_grad()
            loss.backward()
            opt.step()
        vae.eval()
        with torch.no_grad():
            mu, logvar = vae.encode(xv)
            val = elbo(xv, vae.decode(mu), mu, logvar).item()
        if val < best - 1e-6:
            best, best_state, wait = val, copy.deepcopy(vae.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    vae.load_state_dict(best_state)
    vae.eval()
    with torch.no_grad():
        recon_mae = (vae.decode(vae.encode(xv)[0]) - xv).abs().mean().item()
    return vae, {"best_val_elbo": best, "val_recon_mae": recon_mae, "latent_dim": latent_dim}


class VAECF:
    name = "VAE-CF"

    def __init__(self, predictor, vae, lam_latent=0.1, latent_temp=1.0, **opt_kwargs):
        self.predictor = predictor
        self.vae = vae.eval()
        self.lam_latent = lam_latent
        self.latent_temp = latent_temp
        self.opt = _EscalatingOptimizer(predictor, **opt_kwargs)

    def generate(self, x, delta, K, seed):
        B, T, F = x.shape
        with torch.no_grad():
            y_target = (self.predictor(x) + float(delta)).repeat_interleave(K)
            xr = x.repeat_interleave(K, dim=0)
            mu, logvar = self.vae.encode(xr)
            base = self.vae.decode(mu)
        # every candidate starts from its own draw of the encoder posterior q(z|x) (temperature-scaled),
        # so the K candidates are as stochastic as the diffusion samples
        std = (0.5 * logvar).exp()
        d = (self.latent_temp * std * _seeded_noise(mu.shape, seed, x.device)).requires_grad_(True)
        for p in self.vae.parameters():
            p.requires_grad_(False)
        decode = lambda: xr + self.vae.decode(mu + d) - base
        extra = lambda cand: self.lam_latent * (d ** 2).sum(dim=1)
        out = self.opt.run([d], decode, y_target, delta, extra, **self._constraint())
        return out.view(B, K, T, F)

    def _constraint(self):
        return {}


class PhysVAECF(VAECF):
    """VAE latent search guided by the physics-informed constraint registry.

    Same latent perturbation and residual decoding as VAECF, plus the calibrated
    violation phi of the decoded candidate (zero inside the envelope), i.e. the
    registry term that PhysDiffCF uses for guidance. Leaving the envelope is
    treated as a constraint violation like missing the target: its weight starts
    at lam_phys and is escalated per candidate while the candidate is outside the
    envelope. With a fixed weight, the escalating target weight overrides the
    constraint whenever the two conflict (selected on validation windows).
    """

    name = "PhysVAE-CF"

    def __init__(self, predictor, vae, registry, lam_phys=1.0, **kwargs):
        super().__init__(predictor, vae, **kwargs)
        self.registry = registry
        self.lam_phys = lam_phys

    def _constraint(self):
        return {"constraint": self.registry.violation, "lam_con": self.lam_phys}


class NUNCF:
    """Nearest unlike neighbours (retrieval from the training windows).

    Only pool windows whose prediction meets the target qualify. When a query has fewer than K
    qualifying windows, the missing candidates are the query itself (no counterfactual: invalid
    by construction) and `self.retrieved` marks them False, so retrieval failures are reported
    as such instead of being filled with arbitrary non-qualifying windows.
    """

    name = "NUN (retrieval)"

    def __init__(self, predictor, pool_x, device, chunk=256):
        self.pool = torch.as_tensor(pool_x, dtype=torch.float32, device=device)
        with torch.no_grad():
            self.pool_pred = torch.cat([predictor(self.pool[i:i + 4096]) for i in range(0, len(self.pool), 4096)])
        self.predictor = predictor
        self.chunk = chunk
        self.retrieved = None

    @property
    def reach_limit(self):
        """Largest prediction of the explained model over the retrieval pool."""
        return float(self.pool_pred.max())

    @torch.no_grad()
    def _nearest(self, x, delta, K):
        """-> (candidates (B, K, T, F), distances (B, K); inf where no qualifying window exists)."""
        B, T, F = x.shape
        y_target = self.predictor(x) + float(delta)
        flat_pool = self.pool.reshape(len(self.pool), -1)
        cands, dists = [], []
        for i in range(0, B, self.chunk):
            xq = x[i:i + self.chunk].reshape(-1, T * F)
            dist = torch.cdist(xq, flat_pool, p=1) / (T * F)
            dist = torch.where(self.pool_pred[None, :] >= y_target[i:i + self.chunk, None], dist,
                               torch.full_like(dist, float("inf")))
            d, idx = torch.topk(dist, K, dim=1, largest=False)
            cands.append(self.pool[idx])
            dists.append(d)
        return torch.cat(cands).view(B, K, T, F), torch.cat(dists)

    @torch.no_grad()
    def generate(self, x, delta, K, seed=0):
        cf, dist = self._nearest(x, delta, K)
        ok = torch.isfinite(dist)
        self.retrieved = ok
        return torch.where(ok[:, :, None, None], cf, x[:, None].expand_as(cf))

    @torch.no_grad()
    def coverage(self, x, delta):
        """Fraction of queries with at least one qualifying training window."""
        _, dist = self._nearest(x, delta, 1)
        return float(torch.isfinite(dist[:, 0]).float().mean())

    @torch.no_grad()
    def median_distance(self, x, delta):
        """Median L1 distance (per element) to the nearest unlike neighbour over the queries that have
        one: the proximity budget."""
        _, dist = self._nearest(x, delta, 1)
        d = dist[:, 0]
        d = d[torch.isfinite(d)]
        return float(d.median()) if len(d) else float("nan")
