"""Counterfactual evaluation metrics.

For queries x (B, T, F), candidates x' (B, K, T, F) and an extension delta:

* valid             f(x') - f(x) >= delta under the explained predictor f
* proximity         mean |x' - x| over the T x F window (standardized units)
* phi               calibrated constraint violation (0 inside the envelope)
* in_envelope       every constraint family within its calibrated tolerance
* physics_ok        every first-principles family within tolerance (physics consistency)
* vp                valid AND in_envelope
* independent_valid validity under the independent test-time validator g
                    (gradient-boosted trees on window statistics)
* robust_vp         vp AND independent_valid (headline success indicator)
* critic_valid      validity under the validation critic h (1D-CNN); h is used
                    only to select hyperparameters, so on test data it is reported
                    as a secondary check
* valid_<name>      validity under further diagnostic validators (e.g. a GRU; on the
                    synthetic fleet "oracle" is the physics oracle of physics/paris_oracle.py)
* knn_ratio         L1 distance to the nearest training window, divided by the
                    median of the same distance for the real query windows
* diversity         mean pairwise L1 distance among the K candidates of a query
"""

import torch


@torch.no_grad()
def nearest_distance(x, pool, chunk=512):
    """x: (N, T, F), pool: (M, T, F) -> (N,) min per-element L1 distance to the pool."""
    flat_pool = pool.reshape(len(pool), -1)
    out = []
    for i in range(0, len(x), chunk):
        q = x[i:i + chunk].reshape(-1, flat_pool.shape[1])
        out.append((torch.cdist(q, flat_pool, p=1) / flat_pool.shape[1]).min(dim=1).values)
    return torch.cat(out)


def _validity(model, x, flat, B, K, delta):
    return (model(flat).view(B, K) - model(x)[:, None]) >= delta


@torch.no_grad()
def candidate_metrics(x, cf, delta, predictor, registry, independent=None, critic=None, extra=None,
                      knn_pool=None, knn_scale=None):
    B, K, T, F = cf.shape
    flat = cf.reshape(B * K, T, F)
    gain = predictor(flat).view(B, K) - predictor(x)[:, None]
    phi = registry.violation(flat)
    flags = registry.family_flags(flat)
    env = torch.stack(list(flags.values())).all(dim=0).view(B, K)
    valid = gain >= delta

    out = {
        "gain": gain,
        "valid": valid,
        "proximity": (cf - x[:, None]).abs().mean(dim=(2, 3)),
        "phi": phi.view(B, K),
        "in_envelope": env,
        "vp": valid & env,
    }
    for fam, flag in flags.items():
        out[f"env_{fam}"] = flag.view(B, K)
    phys = [flags[f] for f in getattr(registry, "physics_families", []) if f in flags]
    if phys:
        out["physics_ok"] = torch.stack(phys).all(dim=0).view(B, K)
    if independent is not None:
        out["independent_valid"] = _validity(independent, x, flat, B, K, delta)
        out["robust_vp"] = out["vp"] & out["independent_valid"]
    if critic is not None:
        out["critic_valid"] = _validity(critic, x, flat, B, K, delta)
        out["robust_vp_critic"] = out["vp"] & out["critic_valid"]
    for name, model in (extra or {}).items():
        out[f"valid_{name}"] = _validity(model, x, flat, B, K, delta)
    if knn_pool is not None and knn_scale:
        out["knn_ratio"] = nearest_distance(flat, knn_pool).view(B, K) / knn_scale
    if K > 1:
        g = cf.reshape(B, K, -1)
        d = torch.cdist(g, g, p=1) / g.shape[-1]
        out["diversity"] = d.sum(dim=(1, 2)) / (K * (K - 1))
    return {k: v.float().cpu().numpy() for k, v in out.items()}
