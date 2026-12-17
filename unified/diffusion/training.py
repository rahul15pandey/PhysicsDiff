"""Score-network training with validation-based checkpoint selection."""

import copy

import numpy as np
import torch


@torch.no_grad()
def validation_noise_mse(score_net, scheduler, val_x, device, draws=4, seed=0, batch_size=2048):
    """Noise-prediction MSE on held-out windows with fixed (t, eps) draws.

    Fixing the timesteps and noise makes the score comparable across epochs
    and across hyperparameter candidates.
    """
    score_net.eval()
    gen = torch.Generator().manual_seed(seed)
    x0_all = torch.as_tensor(val_x, dtype=torch.float32).transpose(1, 2)  # (N, F, T)
    total, count = 0.0, 0
    for _ in range(draws):
        t_all = torch.randint(0, scheduler.num_steps, (len(x0_all),), generator=gen)
        eps_all = torch.randn(x0_all.shape, generator=gen)
        for i in range(0, len(x0_all), batch_size):
            x0 = x0_all[i:i + batch_size].to(device)
            t = t_all[i:i + batch_size].to(device)
            eps = eps_all[i:i + batch_size].to(device)
            xt, _ = scheduler.add_noise(x0, t, eps)
            total += torch.sum((score_net(xt, t) - eps) ** 2).item()
            count += eps.numel()
    return total / count


def train_diffusion(score_net, scheduler, train_x, val_x, device, epochs=100, lr=5e-4,
                    batch_size=128, patience=20, seed=0, weight_decay=1e-4):
    """Standard epsilon-prediction objective; keeps the epoch with the best validation MSE."""
    torch.manual_seed(seed)
    score_net.to(device)
    scheduler.to(device)
    x = torch.as_tensor(train_x, dtype=torch.float32).transpose(1, 2).contiguous().to(device)  # (N, F, T)
    opt = torch.optim.AdamW(score_net.parameters(), lr=lr, weight_decay=weight_decay)
    lr_sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr / 100)
    gen = torch.Generator().manual_seed(seed)

    best_state, best_val, best_epoch, wait = None, float("inf"), -1, 0
    history = {"train_mse": [], "val_mse": []}
    for epoch in range(epochs):
        score_net.train()
        perm = torch.randperm(len(x), generator=gen).to(device)
        total = torch.zeros((), device=device)
        for i in range(0, len(x), batch_size):
            x0 = x[perm[i:i + batch_size]]
            t = torch.randint(0, scheduler.num_steps, (len(x0),), device=device)
            xt, eps = scheduler.add_noise(x0, t)
            loss = torch.mean((score_net(xt, t) - eps) ** 2)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(score_net.parameters(), 1.0)
            opt.step()
            total += loss.detach() * len(x0)
        lr_sched.step()
        history["train_mse"].append(total.item() / len(x))

        val = validation_noise_mse(score_net, scheduler, val_x, device)
        history["val_mse"].append(val)
        if val < best_val - 1e-6:
            best_val, best_epoch, wait = val, epoch, 0
            best_state = copy.deepcopy(score_net.state_dict())
        else:
            wait += 1
            if patience and wait >= patience:
                break

    score_net.load_state_dict(best_state)
    score_net.eval()
    history.update({"best_epoch": best_epoch, "best_val_mse": best_val, "epochs_run": len(history["val_mse"])})
    return score_net, history


def count_parameters(module):
    return int(sum(np.prod(p.shape) for p in module.parameters()))
