"""Gradient-free access to a black-box RUL predictor.

Wraps any callable f: (N, T, F) -> (N,) so that it can be used wherever the
explainers back-propagate through the predictor. The forward pass returns
f(x); the backward pass replaces the unavailable gradient by the antithetic
Gaussian-smoothing estimate (Nesterov and Spokoiny, 2017)

    grad f(x) ~ 1 / (2 n sigma) * sum_i [f(x + sigma u_i) - f(x - sigma u_i)] u_i,
    u_i ~ N(0, I),

which is the gradient of the smoothed predictor E_u f(x + sigma u). Every
explainer in this package therefore works with non-differentiable predictors
(here: gradient-boosted trees) without modification.
"""

import torch


class _SmoothedGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, wrapper):
        ctx.wrapper = wrapper
        ctx.save_for_backward(x)
        with torch.no_grad():
            return wrapper.fn(x.detach())

    @staticmethod
    def backward(ctx, grad_out):
        (x,) = ctx.saved_tensors
        w = ctx.wrapper
        n, sigma = w.n_dirs, w.sigma
        with torch.no_grad():
            u = torch.randn((n,) + tuple(x.shape), device=x.device, generator=w.generator)
            plus = (x.unsqueeze(0) + sigma * u).reshape(-1, *x.shape[1:])
            minus = (x.unsqueeze(0) - sigma * u).reshape(-1, *x.shape[1:])
            diff = (w.fn(plus) - w.fn(minus)).view(n, x.shape[0])
            grad = (diff.view(n, -1, *([1] * (x.dim() - 1))) * u).sum(0) / (2 * n * sigma)
            grad = grad * grad_out.view(-1, *([1] * (x.dim() - 1)))
        w.calls += 2 * n * x.shape[0]
        return grad, None


class BlackBoxPredictor:
    """Black-box predictor with zeroth-order gradients; behaves like an nn.Module in eval mode."""

    def __init__(self, fn, n_dirs=16, sigma=0.05, seed=0, device=None):
        self.fn = fn
        self.n_dirs, self.sigma = int(n_dirs), float(sigma)
        self.generator = torch.Generator(device=device) if device is not None else None
        if self.generator is not None:
            self.generator.manual_seed(seed)
        self.calls = 0

    def eval(self):
        return self

    def parameters(self):
        return iter(())

    def __call__(self, x):
        if torch.is_grad_enabled() and x.requires_grad:
            return _SmoothedGradient.apply(x, self)
        return self.fn(x)
