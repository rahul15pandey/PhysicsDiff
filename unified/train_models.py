"""Train and select every model of one experiment.

No selection step looks at test data: predictors are early-stopped and chosen
on validation units (battery: inner leave-one-cell-out over the two training
cells, then a refit on both for the selected number of epochs), the diffusion
prior on validation noise-prediction MSE, SINDy on held-out derivative R^2,
and constraint tolerances on validation windows. Test metrics are computed
afterwards for reporting only.

Usage: python train_models.py --experiment FD001 [--quick]
"""

import argparse
import os
import time
import warnings

import numpy as np
import torch

from configs.experiments import EXPERIMENTS, get_config, load_bundle
from diffusion.noise_scheduler import NoiseScheduler
from diffusion.training import count_parameters, train_diffusion
from explainers.baselines import train_vae
from models.rul_models import build_predictor, fit_predictor, predict, rul_metrics, target_metrics
from models.score_network import UNet1D
from build_registry import build_registry
from pipeline import device, load_json, model_dir, save_json

LSTM_GRID = [dict(hidden_dim=h, num_layers=l, dropout=d) for h in (64, 128) for l in (1, 2) for d in (0.1, 0.3)]
CNN_SPEC = dict(channels=32, kernel_size=5, dropout=0.2)
GRU_SPEC = dict(hidden_dim=64, num_layers=1, dropout=0.1)  # diagnostic only (same family as the LSTM)
DIFFUSION_GRID = {
    "cmapss": [dict(base_channels=32, channel_mults=(1, 2, 4, 8), lr=lr) for lr in (5e-4, 2e-4)],
    "battery": [dict(base_channels=c, channel_mults=(1, 2, 4), lr=1e-3) for c in (16, 32)],
    "paris": [dict(base_channels=32, channel_mults=(1, 2, 4, 8), lr=5e-4)],
    "wind": [dict(base_channels=32, channel_mults=(1, 2, 4, 8), lr=lr) for lr in (5e-4, 2e-4)],
}
TRAINING = {
    "cmapss": dict(pred_epochs=100, pred_patience=15, diff_epochs=80, diff_patience=15, vae_latent=16),
    "battery": dict(pred_epochs=400, pred_patience=50, diff_epochs=600, diff_patience=60, vae_latent=8),
    "paris": dict(pred_epochs=100, pred_patience=15, diff_epochs=80, diff_patience=15, vae_latent=8),
    "wind": dict(pred_epochs=100, pred_patience=15, diff_epochs=80, diff_patience=15, vae_latent=16),
}


def metrics_for(b):
    """PHM08 is an RUL score; other targets get RMSE, MAE and bias."""
    return target_metrics if b.meta.get("dataset") == "wind" else rul_metrics


def select_predictor_cmapss(b, dev, grid, train_kw, kind="lstm", seed=0):
    rows = []
    for spec in grid:
        model = build_predictor(kind, b.num_features, b.rul_cap, **spec)
        model, hist = fit_predictor(model, b.train.x, b.train.y, b.val.x, b.val.y, dev,
                                    epochs=train_kw["pred_epochs"], patience=train_kw["pred_patience"], seed=seed)
        rows.append({"spec": spec, "val_rmse": hist["best_val_rmse"], "best_epoch": hist["best_epoch"], "model": model})
        print(f"  {kind} {spec}: val RMSE {hist['best_val_rmse']:.2f} (epoch {hist['best_epoch']})")
    best = min(rows, key=lambda r: r["val_rmse"])
    return best["model"], best["spec"], [{k: v for k, v in r.items() if k != "model"} for r in rows]


def select_predictor_battery(b, dev, grid, train_kw, kind="lstm", seed=0):
    """Inner leave-one-cell-out over the two labeled training cells."""
    cells = sorted(np.unique(b.train.unit).tolist())
    rows = []
    for spec in grid:
        scores, epochs = [], []
        for val_cell in cells:
            fit = b.train.subset(np.flatnonzero(b.train.unit != val_cell))
            hold = b.train.subset(np.flatnonzero(b.train.unit == val_cell))
            model = build_predictor(kind, b.num_features, b.rul_cap, **spec)
            _, hist = fit_predictor(model, fit.x, fit.y, hold.x, hold.y, dev, epochs=train_kw["pred_epochs"],
                                    patience=train_kw["pred_patience"], seed=seed)
            scores.append(hist["best_val_rmse"])
            epochs.append(hist["best_epoch"] + 1)
        rows.append({"spec": spec, "val_rmse": float(np.mean(scores)), "fold_rmse": scores, "epochs": epochs})
        print(f"  {kind} {spec}: inner-LOCO RMSE {np.mean(scores):.2f} {np.round(scores, 2).tolist()} epochs {epochs}")
    best = min(rows, key=lambda r: r["val_rmse"])
    n_epochs = int(np.median(best["epochs"]))
    model = build_predictor(kind, b.num_features, b.rul_cap, **best["spec"])
    model, _ = fit_predictor(model, b.train.x, b.train.y, None, None, dev, epochs=n_epochs, patience=None, seed=seed)
    best["refit_epochs"] = n_epochs
    return model, best["spec"], rows


def predictor_test_report(model, b, dev):
    metrics = metrics_for(b)
    report = {"all_windows": metrics(b.test.y, predict(model, b.test.x, dev))}
    if b.test.is_last.any():
        last = b.test.is_last
        report["last_window"] = metrics(b.test.y[last], predict(model, b.test.x[last], dev))
    return report


def reference_report(b, registry):
    """Wind: test error of persistence (last-hour mean power) and of the physics reference forecaster."""
    from physics.wind_physics import WindReferenceForecaster
    j = b.feature_names.index("Power")
    power = b.test.x[:, :, j] * b.meta["feature_std"]["Power"] + b.meta["feature_mean"]["Power"]
    persistence = power[:, -b.meta["horizon"]:].mean(axis=1)
    aero = next(r for r in registry.relations if r.family == "aero")
    with torch.no_grad():
        ref = WindReferenceForecaster(aero)(torch.as_tensor(b.test.x)).numpy()
    return {"persistence": target_metrics(b.test.y, persistence), "physics_reference": target_metrics(b.test.y, ref)}


def train_tree(b, mdir):
    """Independent test-time validator: gradient-boosted trees on per-channel window statistics."""
    import joblib
    from models.tree_validator import fit_tree_validator

    print("Training tree-model validator")
    model = fit_tree_validator(b.train.x, b.train.y)
    joblib.dump(model, os.path.join(mdir, "tree_validator.joblib"))
    mask = b.test.is_last if b.test.is_last.any() else np.ones(len(b.test.y), bool)
    from models.tree_validator import window_features
    metrics = metrics_for(b)
    report = {"all_windows": metrics(b.test.y, model.predict(window_features(b.test.x)))}
    if b.test.is_last.any():
        report["last_window"] = metrics(b.test.y[mask], model.predict(window_features(b.test.x[mask])))
    return {"spec": model.get_params(), "test": report}


def train_critic(b, dev, train_kw, select, mdir):
    print("Training GRU (diagnostic validator)")
    critic, spec, rows = select(b, dev, [GRU_SPEC], train_kw, "gru", seed=2)
    torch.save(critic.state_dict(), os.path.join(mdir, "predictor_gru.pth"))
    return critic, spec, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True, choices=EXPERIMENTS)
    parser.add_argument("--quick", action="store_true", help="smoke test: tiny grids and few epochs")
    parser.add_argument("--only_aux", action="store_true",
                        help="train only the auxiliary validators (GRU, tree model) for an already-trained experiment")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=UserWarning)

    cfg = get_config(args.experiment)
    dev = device()
    b = load_bundle(cfg)
    kind = cfg["dataset"]
    train_kw = dict(TRAINING[kind])
    lstm_grid, diff_grid = LSTM_GRID, DIFFUSION_GRID[kind]
    if args.quick:
        lstm_grid, diff_grid = LSTM_GRID[:1], diff_grid[:1]
        train_kw.update(pred_epochs=5, diff_epochs=3, pred_patience=3, diff_patience=3)
    mdir = model_dir(cfg)
    print(b.summary())
    report = {"experiment": args.experiment, "summary": b.summary(), "meta": {k: v for k, v in b.meta.items() if k != "normalizer"}}
    t_start = time.time()
    select = select_predictor_battery if kind == "battery" else select_predictor_cmapss

    if args.only_aux:
        report = load_json(os.path.join(mdir, "training_report.json"))
        spec = load_json(os.path.join(mdir, "model_spec.json"))
        if not os.path.exists(os.path.join(mdir, "predictor_gru.pth")):
            gru, gru_spec, gru_rows = train_critic(b, dev, train_kw, select, mdir)
            report["predictor"]["gru"] = {"spec": gru_spec, "selection": gru_rows, "test": predictor_test_report(gru, b, dev)}
            spec["gru"] = gru_spec
        report["predictor"]["tree"] = train_tree(b, mdir)
        save_json(spec, os.path.join(mdir, "model_spec.json"))
        save_json(report, os.path.join(mdir, "training_report.json"))
        print("  tree test:", report["predictor"]["tree"]["test"])
        return

    # 1) explained predictor (LSTM), validation critic (1D-CNN), diagnostic GRU, independent tree validator
    saved = os.path.join(mdir, "predictors.json")
    if os.path.exists(saved) and all(os.path.exists(os.path.join(mdir, f"predictor_{k}.pth")) for k in ("lstm", "cnn", "gru")):
        # resume: the predictors of an interrupted run are reused (selection records in predictors.json)
        print("Reusing trained predictors from", saved)
        info = load_json(saved)
        loaded = {}
        for kind in ("lstm", "cnn", "gru"):
            m = build_predictor(kind, b.num_features, b.rul_cap, **info[kind]["spec"]).to(dev)
            if kind == "cnn":
                with torch.no_grad():
                    m(torch.zeros(2, b.seq_length, b.num_features, device=dev))
            m.load_state_dict(torch.load(os.path.join(mdir, f"predictor_{kind}.pth"), map_location=dev, weights_only=True))
            loaded[kind] = (m.eval(), info[kind]["spec"], info[kind]["selection"])
        (lstm, lstm_spec, lstm_rows), (cnn, cnn_spec, cnn_rows), (gru, gru_spec, gru_rows) = (
            loaded["lstm"], loaded["cnn"], loaded["gru"])
    else:
        print("Selecting LSTM predictor")
        lstm, lstm_spec, lstm_rows = select(b, dev, lstm_grid, train_kw, "lstm", seed=0)
        torch.save(lstm.state_dict(), os.path.join(mdir, "predictor_lstm.pth"))
        print("Training CNN validation critic")
        cnn, cnn_spec, cnn_rows = select(b, dev, [CNN_SPEC], train_kw, "cnn", seed=1)
        torch.save(cnn.state_dict(), os.path.join(mdir, "predictor_cnn.pth"))
        gru, gru_spec, gru_rows = train_critic(b, dev, train_kw, select, mdir)
        save_json({"lstm": {"spec": lstm_spec, "selection": lstm_rows}, "cnn": {"spec": cnn_spec, "selection": cnn_rows},
                   "gru": {"spec": gru_spec, "selection": gru_rows}}, saved)
    report["predictor"] = {"lstm": {"spec": lstm_spec, "selection": lstm_rows, "test": predictor_test_report(lstm, b, dev)},
                           "cnn": {"spec": cnn_spec, "selection": cnn_rows, "test": predictor_test_report(cnn, b, dev)},
                           "gru": {"spec": gru_spec, "selection": gru_rows, "test": predictor_test_report(gru, b, dev)},
                           "tree": train_tree(b, mdir)}
    print("  LSTM test:", report["predictor"]["lstm"]["test"])

    # 2) diffusion prior
    dcfg = cfg["diffusion"]
    scheduler = NoiseScheduler(dcfg["num_steps"], beta_schedule=dcfg["schedule"])
    scheduler.assert_reaches_noise()
    diff_rows, best_net, best_spec = [], None, None
    for spec in diff_grid:
        t0 = time.time()
        net = UNet1D(b.num_features, b.seq_length, time_emb_dim=dcfg["time_emb_dim"],
                     base_channels=spec["base_channels"], channel_mults=spec["channel_mults"])
        net, hist = train_diffusion(net, scheduler, b.prior.x, b.prior_val.x, dev, epochs=train_kw["diff_epochs"],
                                    lr=spec["lr"], patience=train_kw["diff_patience"])
        row = {**spec, "val_mse": hist["best_val_mse"], "best_epoch": hist["best_epoch"],
               "epochs_run": hist["epochs_run"], "params": count_parameters(net), "seconds": time.time() - t0}
        diff_rows.append(row)
        print(f"  diffusion {spec}: val MSE {row['val_mse']:.4f} (epoch {row['best_epoch']}, {row['seconds']:.0f}s)")
        if best_net is None or row["val_mse"] < min(r["val_mse"] for r in diff_rows[:-1]):
            best_net, best_spec = net, spec
    torch.save(best_net.state_dict(), os.path.join(mdir, "diffusion.pth"))
    report["diffusion"] = {"selection": diff_rows, "selected": best_spec, "alpha_bar_T": scheduler.alpha_bar_T}

    # 3) SINDy models, first-principles physics relations and the calibrated constraint registry
    registry, entries = build_registry(b, mdir)
    report.update(entries)
    print("  SINDy:", [(m["target"], round(m["heldout_r2"], 3), m["enabled"]) for m in entries["sindy"]])
    print("  physics:", entries["physics"])
    print("  real windows in envelope:", entries["registry"]["real_in_envelope"])
    if cfg["dataset"] == "wind":  # (`kind` is reused as a model name when predictors are resumed)
        report["reference"] = reference_report(b, registry)
        print("  reference forecasts:", report["reference"])

    # 4) VAE for the VAE-CF baseline
    vae, vae_info = train_vae(b.prior.x, b.prior_val.x, dev, latent_dim=train_kw["vae_latent"],
                              epochs=5 if args.quick else 300)
    torch.save(vae.state_dict(), os.path.join(mdir, "vae.pth"))
    report["vae"] = vae_info

    save_json({"lstm": lstm_spec, "cnn": cnn_spec, "gru": gru_spec,
               "diffusion": {**dcfg, **{k: v for k, v in best_spec.items() if k != "lr"},
                             "channel_mults": list(best_spec["channel_mults"])},
               "vae": {"latent_dim": train_kw["vae_latent"]}}, os.path.join(mdir, "model_spec.json"))
    report["seconds"] = time.time() - t_start
    save_json(report, os.path.join(mdir, "training_report.json"))
    print(f"Done in {report['seconds'] / 60:.1f} min -> {mdir}")


if __name__ == "__main__":
    main()
