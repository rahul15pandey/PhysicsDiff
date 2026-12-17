"""Post-hoc discriminative score (Yoon et al., 2019): can a classifier tell
counterfactuals from real held-out windows?

A small GRU classifier is trained with k-fold cross-validation on a balanced
set of real and generated windows; the score is |balanced accuracy - 0.5| (0 means
indistinguishable, 0.5 means perfectly separable). It uses neither the
explained predictor nor the constraint registry. The real windows are chosen
by realism_matched.py so that they share the health level of the
counterfactuals (see there).
"""

import numpy as np
import torch
import torch.nn as nn


class _GRUClassifier(nn.Module):
    def __init__(self, num_features, hidden=32):
        super().__init__()
        self.gru = nn.GRU(num_features, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x):
        _, h = self.gru(x)
        return self.fc(h[-1]).squeeze(-1)


def discriminative_score(real, fake, device, folds=5, epochs=30, lr=1e-3, batch_size=128, seed=0):
    """Identical windows (a real window matched to several counterfactuals, or a
    training window retrieved for several queries) share a fold, so the
    classifier is never tested on a window it was trained on."""
    rng = np.random.default_rng(seed)
    n = min(len(real), len(fake))
    if len(real) != len(fake):
        real = real[rng.choice(len(real), n, replace=False)]
        fake = fake[rng.choice(len(fake), n, replace=False)]
    x = np.concatenate([real, fake]).astype(np.float32)
    y = np.concatenate([np.zeros(n), np.ones(n)]).astype(np.float32)
    _, groups = np.unique(x.reshape(len(x), -1), axis=0, return_inverse=True)
    groups = groups.reshape(-1)
    fold_of = np.empty(len(x), dtype=int)
    for cls in (0, 1):  # folds are assigned per class, so both classes are spread evenly
        members = np.flatnonzero(y == cls)
        uniq, inv = np.unique(groups[members], return_inverse=True)
        fold_of[members] = rng.permutation(len(uniq))[inv.reshape(-1)] % folds

    accs = []
    for k in range(folds):
        torch.manual_seed(seed + k)
        tr, te = fold_of != k, fold_of == k
        xt = torch.as_tensor(x[tr], device=device)
        yt = torch.as_tensor(y[tr], device=device)
        model = _GRUClassifier(x.shape[-1]).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        for _ in range(epochs):
            perm = torch.randperm(len(xt), device=device)
            for i in range(0, len(xt), batch_size):
                idx = perm[i:i + batch_size]
                loss = nn.functional.binary_cross_entropy_with_logits(model(xt[idx]), yt[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            pred = (model(torch.as_tensor(x[te], device=device)) > 0).cpu().numpy()
        # balanced accuracy: a classifier that only learns the class prior of a fold scores 0.5
        accs.append(0.5 * (np.mean(~pred[y[te] == 0]) + np.mean(pred[y[te] == 1])))
    return {"score": float(abs(np.mean(accs) - 0.5)), "accuracy": float(np.mean(accs)), "n_per_class": int(n),
            "distinct_windows": int(groups.max() + 1)}
