"""RUL predictors.

Both models map a window (B, T, F) to a scalar RUL in cycles. Targets are
scaled by `y_scale` internally, so losses are well conditioned while every
caller works in cycles.

* RULPredictorLSTM - the frozen model that counterfactuals explain.
* RULPredictorCNN  - an independently trained 1D-CNN (different inductive
  bias and seed) used only to check whether counterfactual validity transfers
  beyond the explained model.
"""

import copy

import numpy as np
import torch
import torch.nn as nn


class RULPredictorLSTM(nn.Module):
    def __init__(self, num_features, hidden_dim=64, num_layers=2, dropout=0.1, y_scale=125.0):
        super().__init__()
        self.lstm = nn.LSTM(num_features, hidden_dim, num_layers, batch_first=True,
                            dropout=dropout if num_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, 1)
        self.register_buffer("y_scale", torch.tensor(float(y_scale)))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(self.dropout(out[:, -1, :])).squeeze(-1) * self.y_scale


class RULPredictorCNN(nn.Module):
    def __init__(self, num_features, channels=32, kernel_size=5, dropout=0.2, y_scale=125.0):
        super().__init__()
        pad = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv1d(num_features, channels, kernel_size, padding=pad), nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size, padding=pad), nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size, padding=pad), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.LazyLinear(64), nn.ReLU(), nn.Linear(64, 1))
        self.register_buffer("y_scale", torch.tensor(float(y_scale)))

    def forward(self, x):
        return self.head(self.net(x.transpose(1, 2))).squeeze(-1) * self.y_scale


class RULPredictorGRU(nn.Module):
    """Validation critic: used only to select hyperparameters, never to generate or to test."""

    def __init__(self, num_features, hidden_dim=64, num_layers=1, dropout=0.1, y_scale=125.0):
        super().__init__()
        self.gru = nn.GRU(num_features, hidden_dim, num_layers, batch_first=True,
                          dropout=dropout if num_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, 1)
        self.register_buffer("y_scale", torch.tensor(float(y_scale)))

    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(self.dropout(out[:, -1, :])).squeeze(-1) * self.y_scale


def build_predictor(kind, num_features, y_scale, **hparams):
    if kind == "lstm":
        return RULPredictorLSTM(num_features, y_scale=y_scale, **hparams)
    if kind == "cnn":
        return RULPredictorCNN(num_features, y_scale=y_scale, **hparams)
    if kind == "gru":
        return RULPredictorGRU(num_features, y_scale=y_scale, **hparams)
    raise ValueError(kind)


def phm08_score(y_true, y_pred):
    """Asymmetric PHM08 score: late predictions (d > 0) are penalized more."""
    d = np.asarray(y_pred, float) - np.asarray(y_true, float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)))


def target_metrics(y_true, y_pred):
    """Generic regression metrics (no PHM08 score, which is defined for RUL in cycles only)."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_pred - y_true
    return {"rmse": float(np.sqrt(np.mean(err ** 2))), "mae": float(np.mean(np.abs(err))),
            "bias": float(np.mean(err)), "n": int(len(y_true))}


def rul_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_pred - y_true
    return {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "score": phm08_score(y_true, y_pred),
        "n": int(len(y_true)),
    }


@torch.no_grad()
def predict(model, x, device, batch_size=2048):
    """x: (N, T, F) array or tensor -> (N,) numpy predictions in cycles."""
    model.eval()
    x = torch.as_tensor(x, dtype=torch.float32)
    out = [model(x[i:i + batch_size].to(device)).cpu() for i in range(0, len(x), batch_size)]
    return torch.cat(out).numpy() if out else np.empty(0)


def fit_predictor(model, train_x, train_y, val_x, val_y, device, epochs=100, lr=1e-3,
                  weight_decay=1e-4, batch_size=256, patience=15, seed=0):
    """Train with MSE on y / y_scale; keep the epoch with the lowest validation RMSE.

    Returns the best model and a history dict. If val_x is None the model is
    trained for exactly `epochs` epochs (used for the final battery refit).
    """
    torch.manual_seed(seed)
    model.to(device)
    x = torch.as_tensor(train_x, dtype=torch.float32).to(device)
    y = torch.as_tensor(train_y, dtype=torch.float32).to(device)
    with torch.no_grad():
        model(x[:2])  # materialize lazy layers before building the optimizer
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr / 100)
    scale = float(model.y_scale)
    gen = torch.Generator().manual_seed(seed)

    best_state, best_rmse, best_epoch, wait = None, float("inf"), -1, 0
    history = {"train_loss": [], "val_rmse": []}
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(x), generator=gen).to(device)
        total = torch.zeros((), device=device)
        for i in range(0, len(x), batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = x[idx], y[idx]
            loss = torch.mean((model(xb) / scale - yb / scale) ** 2)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.detach() * len(idx)
        sched.step()
        history["train_loss"].append(total.item() / len(x))

        if val_x is None:
            continue
        err = np.asarray(predict(model, val_x, device), float) - np.asarray(val_y, float)
        rmse = float(np.sqrt(np.mean(err ** 2)))  # = rul_metrics(...)["rmse"], without the PHM08 score
        history["val_rmse"].append(rmse)
        if rmse < best_rmse - 1e-6:
            best_rmse, best_epoch, wait = rmse, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if patience and wait >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    history.update({"best_epoch": best_epoch, "best_val_rmse": best_rmse, "epochs_run": len(history["train_loss"])})
    model.eval()
    return model, history
