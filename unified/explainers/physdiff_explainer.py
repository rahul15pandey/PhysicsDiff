"""PhysDiffCF and its ablations behind the common counterfactual interface.

Every method exposes generate(x, delta, K, seed) -> (B, K, T, F), where x is a
(B, T, F) tensor of normalized query windows and delta the requested RUL
extension in cycles.
"""

import torch


class PhysDiffCF:
    def __init__(self, sampler, predictor, rho=0.5, lam_rul=0.05, lam_phys=0.05, margin_frac=0.1,
                 loss_type="hinge", name="PhysDiffCF", batch_size=512):
        self.sampler = sampler
        self.predictor = predictor.eval()
        self.rho = rho
        self.lam_rul = lam_rul
        self.lam_phys = lam_phys
        self.margin_frac = margin_frac
        self.loss_type = loss_type
        self.name = name
        self.batch_size = batch_size

    def params(self):
        return {"rho": self.rho, "lam_rul": self.lam_rul, "lam_phys": self.lam_phys,
                "margin_frac": self.margin_frac, "loss_type": self.loss_type}

    @torch.no_grad()
    def generate(self, x, delta, K, seed):
        B, T, F = x.shape
        y_target = self.predictor(x) + float(delta)
        xr = x.repeat_interleave(K, dim=0)
        yr = y_target.repeat_interleave(K)
        gen = torch.Generator(device=x.device).manual_seed(int(seed))
        out = []
        for i in range(0, len(xr), self.batch_size):
            out.append(self.sampler.sample(
                xr[i:i + self.batch_size], yr[i:i + self.batch_size], rho=self.rho,
                lam_rul=self.lam_rul, lam_phys=self.lam_phys,
                margin=self.margin_frac * float(delta), loss_type=self.loss_type, generator=gen,
            ))
        return torch.cat(out).view(B, K, T, F)


def diffusion_variants(sampler, predictor, params):
    """PhysDiffCF plus the ablations evaluated in the paper, all at the tuned rho.

    params: dict with rho, lam_rul, lam_phys, margin_frac (the tuned PhysDiffCF setting).
    """
    p = dict(params)
    return {
        "PhysDiffCF": PhysDiffCF(sampler, predictor, **p, name="PhysDiffCF"),
        "SDEdit (no guidance)": PhysDiffCF(sampler, predictor, **{**p, "lam_rul": 0.0, "lam_phys": 0.0},
                                           name="SDEdit (no guidance)"),
        "Target-only (DiME-style)": PhysDiffCF(sampler, predictor, **{**p, "lam_phys": 0.0},
                                               name="Target-only (DiME-style)"),
        "Constraint-only": PhysDiffCF(sampler, predictor, **{**p, "lam_rul": 0.0}, name="Constraint-only"),
        "Symmetric MSE target": PhysDiffCF(sampler, predictor, **{**p, "loss_type": "mse"},
                                           name="Symmetric MSE target"),
        "Unanchored (rho=1)": PhysDiffCF(sampler, predictor, **{**p, "rho": 1.0}, name="Unanchored (rho=1)"),
    }
