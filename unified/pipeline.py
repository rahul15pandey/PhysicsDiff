"""Shared helpers for the train -> tune -> benchmark scripts."""

import json
import os

import joblib
import numpy as np
import torch

from diffusion.guided_sampler import GuidedSampler
from diffusion.noise_scheduler import NoiseScheduler
from explainers.baselines import DiCECF, NUNCF, PhysVAECF, RegistryCF, VAECF, WachterCF, _MLPVAE
from explainers.physdiff_explainer import PhysDiffCF, diffusion_variants
from models.rul_models import build_predictor, predict
from models.score_network import UNet1D
from models.tree_validator import TreeValidator
from configs.experiments import RESULTS_ROOT
from models.blackbox import BlackBoxPredictor
from physics.constraints import ConstraintRegistry
from physics.paris_oracle import build_oracle

MAIN_METHODS = ["PhysDiffCF", "Wachter-CF", "DiCE", "Registry-CF", "VAE-CF", "PhysVAE-CF", "NUN (retrieval)"]
# The two instances of the physics-informed framework (paired tests use both as reference)
OURS = ["PhysDiffCF", "PhysVAE-CF"]
# Methods compared when the explained model is not the default LSTM (model-agnostic study)
VARIANT_METHODS = ["PhysDiffCF", "Wachter-CF", "VAE-CF", "PhysVAE-CF", "NUN (retrieval)"]
# Optimizer schedule when f is a black box (each step costs 2 x 16 extra predictor calls)
BLACKBOX_SCHEDULE = {"rounds": 3, "iters": 100}


def methods_for(cfg, with_ablations=True):
    if cfg.get("explained", "lstm") != "lstm":
        return list(VARIANT_METHODS)
    return MAIN_METHODS + TUNED_BASELINES + (ABLATIONS if with_ablations else [])


# PhysDiffCF with hyperparameters transferred from the other data domains (transfer_params.py)
TRANSFERRED = "PhysDiffCF (transferred)"
TRANSFERRED_OF = {TRANSFERRED: "PhysDiffCF"}
ABLATIONS = ["SDEdit (no guidance)", "Target-only (DiME-style)", "Constraint-only",
             "Symmetric MSE target", "Unanchored (rho=1)"]
# Anchored diffusion with target guidance only, tuned on its own grid (the ablation "Target-only
# (DiME-style)" reuses the tuned PhysDiffCF setting with lam_phys = 0). Not part of the ranking.
TARGET_ONLY_TUNED = "Target-only (tuned)"
TUNED_BASELINES = [TARGET_ONLY_TUNED]


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def model_dir(cfg):
    """Trained models (shared by the variants that explain another predictor of the same experiment)."""
    path = os.path.join(RESULTS_ROOT, cfg.get("models_from", cfg["name"]), "models")
    os.makedirs(path, exist_ok=True)
    return path


def transfer_path(cfg):
    return os.path.join(cfg["out_dir"], "transferred_params.json")


def load_transferred(cfg):
    """{transferred method name: {delta: params}}; the first format held PhysDiffCF settings only."""
    path = transfer_path(cfg)
    if not os.path.exists(path):
        return {}
    raw = load_json(path)
    if all(k in TRANSFERRED_OF.values() for k in raw):
        return {name: raw[base] for name, base in TRANSFERRED_OF.items() if base in raw}
    return {TRANSFERRED: raw}


def params_path(cfg):
    """Hyperparameters selected for this experiment (variant-specific)."""
    path = os.path.join(cfg["out_dir"], "selected_params.json")
    os.makedirs(cfg["out_dir"], exist_ok=True)
    return path


# Roles of the trained predictors for each explained model: (critic h used for tuning,
# independent test-time validator g, further diagnostic validators). No validator is f itself.
ROLES = {
    "lstm": ("cnn", "tree", ["gru"]),
    "cnn": ("gru", "tree", ["lstm"]),
    "tree": ("cnn", "lstm", ["gru"]),
}


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))

    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=default)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def actionable_queries(bundle, split, predictor, delta_max, n, seed, dev, reach_limit=None):
    """Windows whose true target is at least the task minimum (RUL: 15 cycles; wind: none) and whose
    prediction leaves room for delta_max below the upper end of the target range (RUL cap, rated power).

    reach_limit (the largest prediction of the explained model over the training windows, NUNCF.reach_limit):
    the request must also be reachable, i.e. f(x) + delta_max <= reach_limit, so that at least one real
    training window attains the requested prediction. Without it, a request can lie beyond every
    prediction the model makes on observed data and no method can meet it without extrapolating.
    The rule excludes windows only on the battery folds (none in C-MAPSS, the synthetic fleet or wind).

    Returns indices into the split, stratified over tertiles of the true target when subsampling.
    """
    ws = getattr(bundle, split)
    pred = predict(predictor, ws.x, dev)
    min_target = bundle.meta.get("min_target", 15.0)
    eligible = (ws.y >= min_target) & (pred + delta_max <= bundle.rul_cap)
    if reach_limit is not None:
        eligible &= pred + delta_max <= reach_limit
    ok = np.flatnonzero(eligible)
    if len(ok) <= n:
        return ok
    rng = np.random.default_rng(seed)
    order = ok[np.argsort(ws.y[ok], kind="stable")]
    chunks = np.array_split(order, 3)
    per = [n // 3 + (1 if i < n % 3 else 0) for i in range(3)]
    return np.sort(np.concatenate([rng.choice(c, size=min(len(c), k), replace=False) for c, k in zip(chunks, per)]))


def unreachable_count(bundle, split, predictor, delta_max, dev, reach_limit):
    """Eligible windows (task minimum and headroom) that the reachability rule excludes."""
    ws = getattr(bundle, split)
    pred = predict(predictor, ws.x, dev)
    eligible = (ws.y >= bundle.meta.get("min_target", 15.0)) & (pred + delta_max <= bundle.rul_cap)
    return int((eligible & (pred + delta_max > reach_limit)).sum()), int(eligible.sum())


class Artifacts:
    """Trained models of one experiment, loaded from results_v2/<name>/models.

    Roles (see ROLES): f is the explained predictor; the critic h selects
    hyperparameters; the independent validator g is the test-time robustness
    check; further validators are diagnostics. With the default f = LSTM:
    h = 1D-CNN, g = gradient-boosted trees on window statistics, GRU diagnostic.
    A non-differentiable f (trees) is wrapped with zeroth-order gradients.
    """

    def __init__(self, cfg, bundle, dev):
        mdir = model_dir(cfg)
        spec = load_json(os.path.join(mdir, "model_spec.json"))
        self.spec = spec
        models = {}
        for kind in ("lstm", "cnn", "gru"):
            m = build_predictor(kind, bundle.num_features, bundle.rul_cap, **spec[kind]).to(dev)
            if kind == "cnn":
                with torch.no_grad():
                    m(torch.zeros(2, bundle.seq_length, bundle.num_features, device=dev))
            m.load_state_dict(torch.load(os.path.join(mdir, f"predictor_{kind}.pth"), map_location=dev, weights_only=True))
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
            models[kind] = m
        models["tree"] = TreeValidator(joblib.load(os.path.join(mdir, "tree_validator.joblib")))
        self.models = models
        self.explained = cfg.get("explained", "lstm")
        critic, independent, extra = ROLES[self.explained]
        self.predictor = (BlackBoxPredictor(models["tree"], device=dev) if self.explained == "tree"
                          else models[self.explained])
        self.critic = models[critic]
        self.independent = models[independent]
        self.extra = {k: models[k] for k in extra}
        self.oracle = build_oracle(bundle) if bundle.meta.get("dataset") == "paris" else None
        if self.oracle is not None:
            self.extra["oracle"] = self.oracle

        d = spec["diffusion"]
        self.scheduler = NoiseScheduler(d["num_steps"], beta_schedule=d["schedule"]).to(dev)
        self.scheduler.assert_reaches_noise()
        self.score_net = UNet1D(bundle.num_features, bundle.seq_length, time_emb_dim=d["time_emb_dim"],
                                base_channels=d["base_channels"], channel_mults=tuple(d["channel_mults"])).to(dev)
        self.score_net.load_state_dict(torch.load(os.path.join(mdir, "diffusion.pth"), map_location=dev, weights_only=True))
        self.score_net.eval()
        for p in self.score_net.parameters():
            p.requires_grad_(False)

        self.registry = ConstraintRegistry.load(os.path.join(mdir, "registry.json"))
        if bundle.meta.get("dataset") == "wind":
            # physics reference forecaster: a diagnostic validator, never used to generate or tune
            from physics.wind_physics import WindReferenceForecaster
            self.extra["physics"] = WindReferenceForecaster(next(r for r in self.registry.relations if r.family == "aero"))
        self.sampler = GuidedSampler(self.score_net, self.scheduler, self.predictor, self.registry,
                                     clip_lo=self.registry.lo - 1.0, clip_hi=self.registry.hi + 1.0)

        v = spec["vae"]
        self.vae = _MLPVAE(bundle.seq_length, bundle.num_features, v["latent_dim"]).to(dev)
        self.vae.load_state_dict(torch.load(os.path.join(mdir, "vae.pth"), map_location=dev, weights_only=True))
        self.vae.eval()
        self.nun = NUNCF(self.predictor, bundle.prior.x, dev)


def build_method(name, art, params):
    """Instantiate one method with its (tuned) parameters."""
    if art.explained == "tree" and name in ("Wachter-CF", "DiCE", "Registry-CF", "VAE-CF", "PhysVAE-CF"):
        params = {**params, **BLACKBOX_SCHEDULE}
    if name in ("PhysDiffCF", TRANSFERRED):
        return PhysDiffCF(art.sampler, art.predictor, name=name, **params)
    if name == TARGET_ONLY_TUNED:
        return PhysDiffCF(art.sampler, art.predictor, name=name, **{**params, "lam_phys": 0.0})
    if name in ABLATIONS:
        return diffusion_variants(art.sampler, art.predictor, params)[name]
    if name == "Wachter-CF":
        return WachterCF(art.predictor, **params)
    if name == "DiCE":
        return DiCECF(art.predictor, **params)
    if name == "Registry-CF":
        return RegistryCF(art.predictor, art.registry, **params)
    if name == "VAE-CF":
        return VAECF(art.predictor, art.vae, **params)
    if name == "PhysVAE-CF":
        return PhysVAECF(art.predictor, art.vae, art.registry, **params)
    if name == "NUN (retrieval)":
        return art.nun
    raise ValueError(name)
