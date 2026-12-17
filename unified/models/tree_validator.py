"""Independent test-time validator: gradient-boosted regression trees on window statistics.

It belongs to a different model family than the explained LSTM, sees a
different input representation (per-channel last value, mean, standard
deviation, least-squares slope, minimum and maximum over the window) and is
not differentiable, so it is never used to generate or tune counterfactuals.
"""

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor


def window_features(x):
    """x: (N, T, F) array -> (N, 6F) per-channel window statistics."""
    x = np.asarray(x, dtype=np.float64)
    t = np.arange(x.shape[1]) - (x.shape[1] - 1) / 2.0
    slope = (x * t[None, :, None]).sum(axis=1) / (t ** 2).sum()
    return np.concatenate([x[:, -1], x.mean(axis=1), x.std(axis=1), slope, x.min(axis=1), x.max(axis=1)], axis=1)


def fit_tree_validator(train_x, train_y, seed=3):
    model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, min_samples_leaf=20, random_state=seed)
    return model.fit(window_features(train_x), train_y)


class TreeValidator:
    """Callable wrapper so the tree model can be scored like the neural predictors."""

    def __init__(self, model):
        self.model = model

    def __call__(self, x):
        pred = self.model.predict(window_features(x.detach().float().cpu().numpy()))
        return torch.as_tensor(pred, dtype=torch.float32, device=x.device)
