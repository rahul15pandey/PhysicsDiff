"""Noise schedule of the diffusion prior (forward process q(x_t | x_0))."""

import math

import torch


class NoiseScheduler:
    """Forward-process schedule (betas, alphas and their cumulative products).

    The cosine schedule (Nichol and Dhariwal, 2021) is the default because it
    drives alpha_bar_T to ~0 even for short chains. A linear beta range of
    1e-4..0.02 only does so for T ~ 1000; with T = 50 it leaves alpha_bar_T ~ 0.6,
    i.e. the "noisiest" state still holds most of the signal.
    """

    def __init__(self, num_steps=100, beta_start=1e-4, beta_end=0.02, beta_schedule="cosine"):
        self.num_steps = num_steps
        self.beta_schedule = beta_schedule

        if beta_schedule == "linear":
            self.betas = torch.linspace(beta_start, beta_end, num_steps)
        elif beta_schedule == "cosine":
            s = 0.008
            steps = torch.arange(num_steps + 1, dtype=torch.float64) / num_steps
            f_t = torch.cos(((steps + s) / (1 + s)) * (math.pi / 2)) ** 2
            alphas_cumprod = f_t / f_t[0]
            self.betas = torch.clip(1.0 - alphas_cumprod[1:] / alphas_cumprod[:-1], min=0.0, max=0.999).float()
        else:
            raise ValueError(f"Unknown beta schedule: {beta_schedule}")

        self.alphas = 1.0 - self.betas
        self.alpha_cumprod = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alpha_cumprod = torch.sqrt(self.alpha_cumprod)
        self.sqrt_one_minus_alpha_cumprod = torch.sqrt(1.0 - self.alpha_cumprod)

        alpha_cumprod_prev = torch.cat([torch.tensor([1.0]), self.alpha_cumprod[:-1]], dim=0)
        self.posterior_variance = torch.clamp(
            self.betas * (1.0 - alpha_cumprod_prev) / (1.0 - self.alpha_cumprod), min=1e-20
        )

    @property
    def alpha_bar_T(self):
        return float(self.alpha_cumprod[-1])

    def assert_reaches_noise(self, tol=1e-3):
        """Sampling from N(0, I) is only consistent with training if alpha_bar_T ~ 0."""
        if self.alpha_bar_T > tol:
            raise ValueError(
                f"alpha_bar_T = {self.alpha_bar_T:.4f} > {tol}: the forward process does not reach "
                f"noise, so reverse sampling from N(0, I) is mismatched with training."
            )

    def add_noise(self, x_start, t, noise=None):
        t = t.long().to(x_start.device)
        if noise is None:
            noise = torch.randn_like(x_start)
        a = self.sqrt_alpha_cumprod.to(x_start.device)[t].view(-1, 1, 1)
        b = self.sqrt_one_minus_alpha_cumprod.to(x_start.device)[t].view(-1, 1, 1)
        return a * x_start + b * noise, noise

    def to(self, device):
        for name in ("betas", "alphas", "alpha_cumprod", "sqrt_alpha_cumprod",
                     "sqrt_one_minus_alpha_cumprod", "posterior_variance"):
            setattr(self, name, getattr(self, name).to(device))
        return self
