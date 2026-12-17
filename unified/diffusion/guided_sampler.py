"""Anchored, guided reverse diffusion (the PhysDiffCF sampler).

Given a query window x and a target y* = f(x) + Delta:

1. Anchor: start from x_{t*} = sqrt(abar_{t*}) x + sqrt(1 - abar_{t*}) eps with
   t* = round(rho * T) - 1, so the edit strength rho in (0, 1] controls how far
   the counterfactual may move from x (rho = 1 starts from pure noise).
2. At every reverse step compute the clipped denoised estimate x0_hat and the
   posterior mean mu_t(x_t, x0_hat), then take guidance steps

       mu <- mu - lam_rul  * g_rul  / max(rms(g_rul),  floor)
       mu <- mu - lam_phys * g_phys / max(rms(g_phys), floor)

   with g = gradient w.r.t. x0_hat of
       target loss  ReLU(y* + m - f(x0_hat))^2   (one-sided; "mse" for ablation)
       violation    phi(x0_hat) of the calibrated constraint registry.
   rms() is the per-sample root-mean-square over all T x F entries, so lam is
   the per-element RMS displacement of one guidance step (standardized units).
3. Sample x_{t-1} ~ N(mu, posterior variance); the final step returns mu.
"""

import torch


class GuidedSampler:
    def __init__(self, score_net, scheduler, predictor, registry=None, clip_lo=None, clip_hi=None,
                 grad_floor=1e-3):
        self.score_net = score_net.eval()
        self.scheduler = scheduler
        self.predictor = predictor.eval()
        self.registry = registry
        self.grad_floor = grad_floor
        self.clip_lo = None if clip_lo is None else torch.as_tensor(clip_lo, dtype=torch.float32)
        self.clip_hi = None if clip_hi is None else torch.as_tensor(clip_hi, dtype=torch.float32)

    def _rms_normalize(self, g):
        rms = g.flatten(1).pow(2).mean(dim=1).sqrt().clamp_min(self.grad_floor)
        return g / rms.view(-1, 1, 1)

    def _clip(self, x0, query_lo, query_hi):
        """Clip to the training range widened by one standardized unit, extended per query
        to cover the query's own values (so out-of-range queries are not pulled inward)."""
        if self.clip_lo is None:
            return x0
        lo = torch.minimum(self.clip_lo.to(x0.device).view(1, -1, 1), query_lo)
        hi = torch.maximum(self.clip_hi.to(x0.device).view(1, -1, 1), query_hi)
        return torch.maximum(torch.minimum(x0, hi), lo)

    def _target_grad(self, x0_hat, y_target, margin, loss_type):
        x = x0_hat.detach().requires_grad_(True)
        with torch.enable_grad(), torch.backends.cudnn.flags(enabled=False):
            pred = self.predictor(x.transpose(1, 2))
            if loss_type == "hinge":
                loss = torch.relu(y_target + margin - pred) ** 2
            elif loss_type == "mse":  # ablation: same aim point, symmetric penalty
                loss = (pred - y_target - margin) ** 2
            else:
                raise ValueError(loss_type)
            (grad,) = torch.autograd.grad(loss.sum(), x)
        return grad

    def _phys_grad(self, x0_hat):
        x = x0_hat.detach().requires_grad_(True)
        with torch.enable_grad():
            phi = self.registry.violation(x.transpose(1, 2))
            if not phi.requires_grad:
                return torch.zeros_like(x0_hat)
            (grad,) = torch.autograd.grad(phi.sum(), x)
        return grad

    @torch.no_grad()
    def sample(self, x, y_target, rho=0.5, lam_rul=0.0, lam_phys=0.0, margin=0.0,
               loss_type="hinge", generator=None):
        """x: (B, T, F) query windows; y_target: (B,) cycles -> (B, T, F) counterfactuals."""
        s = self.scheduler
        dev = x.device
        x0 = x.transpose(1, 2).contiguous()
        query_lo = x0.amin(dim=2, keepdim=True)
        query_hi = x0.amax(dim=2, keepdim=True)
        n_steps = s.num_steps

        def randn():
            return torch.randn(x0.shape, generator=generator, device=dev)

        if rho >= 1.0:
            t_start = n_steps - 1
            xt = randn()
        else:
            t_start = max(int(round(rho * n_steps)) - 1, 0)
            ab = s.alpha_cumprod[t_start]
            xt = ab.sqrt() * x0 + (1.0 - ab).sqrt() * randn()

        for t in range(t_start, -1, -1):
            tt = torch.full((x0.shape[0],), t, device=dev, dtype=torch.long)
            eps = self.score_net(xt, tt)
            ab_t = s.alpha_cumprod[t]
            ab_prev = s.alpha_cumprod[t - 1] if t > 0 else torch.tensor(1.0, device=dev)
            beta_t = s.betas[t]
            x0_hat = self._clip((xt - (1.0 - ab_t).sqrt() * eps) / ab_t.sqrt(), query_lo, query_hi)
            mean = (ab_prev.sqrt() * beta_t / (1.0 - ab_t)) * x0_hat + \
                   (s.alphas[t].sqrt() * (1.0 - ab_prev) / (1.0 - ab_t)) * xt

            if lam_rul > 0:
                mean = mean - lam_rul * self._rms_normalize(self._target_grad(x0_hat, y_target, margin, loss_type))
            if lam_phys > 0 and self.registry is not None:
                mean = mean - lam_phys * self._rms_normalize(self._phys_grad(x0_hat))

            xt = mean + s.posterior_variance[t].sqrt() * randn() if t > 0 else mean

        return xt.transpose(1, 2).contiguous()
