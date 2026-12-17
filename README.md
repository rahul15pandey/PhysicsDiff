# Physics-guided generative counterfactual explanations for time-series regression

Code for the paper *Physics-guided generative counterfactual explanations for time-series regression*
by Rahul Pandey and Rashmi Dutta Baruah (Indian Institute of Technology Guwahati).

A counterfactual explanation of a regression model answers the question: how would this input window
have to change for the model to predict a higher value? The framework answers it with a generative
prior over time-series windows, which keeps the edited window realistic. Two terms steer the prior:

- a one-sided target loss, which asks for an increase of at least Δ;
- a physics registry, which encodes first-principles laws and physical regularities identified from
  data as calibrated constraint families.

There are two instances of the framework:

- **PhysDiffCF**: anchored guided diffusion;
- **PhysVAE-CF**: latent search in a variational autoencoder.

The experiments cover two tasks:

- **Remaining-useful-life prediction:** NASA C-MAPSS FD001–FD004, three leave-one-cell-out folds of the
  NASA Li-ion batteries, and a synthetic Paris-law crack-growth fleet.
- **Hour-ahead power forecasting:** the Kelmarsh wind farm.

## Repository layout

| Path | Content |
| --- | --- |
| `unified/` | all code; run every command from this folder |
| `unified/data/` | raw data of C-MAPSS, the NASA batteries and AI4I 2020; the wind-farm data are downloaded separately (see [Data](#data)) |
| `unified/results_v2/` | stored results: selected settings, tuning reports, test queries, per-experiment summaries and the aggregate statistics |
| `unified/paper_out/` | generated tables (LaTeX) and figures of the paper |
| `unified/docs/wind_preregistration.md` | pre-registration of the wind-farm experiments, with Amendment 1 |
| `requirements.txt` | Python packages and the versions used |

Inside `unified/`:

| Path | Content |
| --- | --- |
| `configs/experiments.py` | one configuration per experiment |
| `datasets/` | loaders and preprocessing for each dataset (see below) |
| `diffusion/` | cosine noise schedule, score-network training, anchored guided sampler |
| `physics/` | calibrated constraint registry (see below) |
| `explainers/` | PhysDiffCF and its ablations; PhysVAE-CF; the baselines Wachter-CF, DiCE, Registry-CF, VAE-CF and the nearest unlike neighbour |
| `models/` | LSTM (the explained model), CNN (validation critic), GRU (diagnostic), tree-ensemble validator, black-box wrapper with zeroth-order gradients, 1D U-Net |
| `utils/` | metrics, discriminative score, statistics (cluster bootstrap, cluster sign-flip test, Friedman/Nemenyi, Bonferroni–Dunn) |
| `analysis/` | wind data audit, equal-margin control, noise level, last-hour channel changes, query clusters, grid-extension summary, AI4I negative control |
| `pipeline.py` | shared helpers: method registry, query selection, artifact loading |
| `train_models.py`, `build_registry.py` | model training and the physics registry |
| `tune_methods.py`, `extend_grids.py`, `transfer_params.py` | hyperparameter selection on validation windows |
| `run_benchmark.py`, `realism_matched.py`, `time_methods.py` | test-set benchmark, realism score, timing |
| `aggregate_results.py` | statistics over seeds, queries and datasets (`results_v2/aggregate.json`) |
| `make_numbers.py`, `make_tables.py`, `make_supplement.py`, `make_figures.py` (with `figures_*.py`, `figstyle.py`) | every number, table and figure of the paper, written to `paper_out/` |
| `run_all.py` | runs the whole pipeline in order and skips completed steps |

The loaders in `datasets/` handle each dataset as follows:

- **C-MAPSS:** 14 sensors, RUL capped at 125, normalization per operating regime.
- **Batteries:** RUL counted in discharge cycles, ohmic resistance from the impedance records, and B0007
  as a censored validation cell.
- **Synthetic fleet:** generated from a fixed seed.
- **Kelmarsh wind farm:** a SCADA converter and a loader for hour-ahead power, with a chronological split
  and quality filters.

The registry in `physics/` contains these constraint families:

- **First-principles families:** gas path, health index, SEI coupling, Paris law, compliance, and
  wind-turbine power conversion and rotor control.
- **Data-derived families:** range, rate, trend and SINDy dynamics.

The folder also holds the physics oracle of the synthetic fleet and, for the wind farm, the physics
reference forecaster.

## Installation

Python 3.10. Install the PyTorch build that matches your CUDA version
(<https://pytorch.org/get-started/locally/>), then:

```bash
pip install -r requirements.txt
```

Every experiment fits on a 4 GB GPU; the results were produced on an NVIDIA GTX 1650.

## Data

| Dataset | Files | Source |
| --- | --- | --- |
| NASA C-MAPSS | `data/CMaps/{train,test,RUL}_FD00{1..4}.txt` (included) | NASA Prognostics Data Repository |
| NASA Li-ion batteries | `data/battery/B00{05,06,07,18}.mat` (included) | NASA Prognostics Data Repository |
| Synthetic Paris-law crack-growth fleet | generated from a fixed seed by `datasets/paris_loader.py` | this work |
| Kelmarsh wind farm SCADA (v0.0.3, 2017–2021) | `data/wind/raw/Kelmarsh_SCADA_20{17..21}_*.zip` and `Kelmarsh_WT_static.csv` (download) | Plumley (2022), Zenodo, [doi:10.5281/zenodo.5841834](https://doi.org/10.5281/zenodo.5841834), CC BY 4.0 |
| AI4I 2020 (negative control only) | `data/milling/ai4i2020.csv` (included) | UCI Machine Learning Repository, [doi:10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C) |

The wind-farm files are too large for the repository. Download them from Zenodo into
`unified/data/wind/raw/`, then convert them:

```bash
cd unified
python -I datasets/prepare_wind.py --raw data/wind/raw --out data/wind --years 2017 2018 2019 2020 2021
```

This writes `data/wind/*.parquet` and `data/wind/MANIFEST.json`. Before it trains the wind models,
`run_all.py` checks that `MANIFEST.json` has the hash pinned in the pre-registration.

## Reproducing the results

All commands run in `unified/`.

```bash
python run_all.py --dry-run     # list every step and whether its output exists
python run_all.py               # run all missing steps
```

`run_all.py` runs the stages in the order below. A step whose output already exists is skipped, so an
interrupted run can be restarted. Because the repository includes the stored results, a fresh copy
already counts most steps as done; `python run_all.py --force` reruns every step from training on and
replaces the stored results. The selection stages (train, tune, extend and transfer) use training and
validation data only; the test queries are used from the benchmark stage on.

1. `train`: predictors, validators, generative priors and the calibrated physics registry.
2. `tune`: hyperparameters of every method on 100 validation windows, within a proximity budget.
3. `extend`: extend every grid whose selected value lies at one of its ends, with the same selection
   rule.
4. `transfer`: leave-one-domain-out PhysDiffCF settings.
5. `benchmark`: all methods and ablations on the test queries (5 seeds; 3 for the explained-model
   variants).
6. Derived results:
   - the battery folds on every eligible query (`allq`);
   - the realism score;
   - the equal-margin control;
   - the noise level;
   - the wind channel changes;
   - the controlled timing run;
   - the query clusters;
   - the AI4I negative control.
7. `outputs`: aggregate statistics, then every number, table and figure of the paper.

The experiments are `FD001`–`FD004`, `Battery-B0005`, `Battery-B0006`, `Battery-B0018`, `Paris` and
`Wind`. The variants `FD001@cnn`, `FD001@tree`, `FD003@tree`, `Paris@cnn`, `Paris@tree` and `Wind@tree`
explain another predictor of the same experiment, with the tree ensemble as a black box. To run some
stages or experiments only:

```bash
python run_all.py --experiments FD001,FD001@cnn --stages train,tune,extend
```

To re-create the tables and numbers of the paper from the stored results, run:

```bash
python make_numbers.py && python make_tables.py && python make_supplement.py
```

These three scripts read only the JSON files in `results_v2/`. The trained models (`*.pth` and the
tree validators, `*.joblib`) and the per-query result arrays (`*.npz`) are not in the repository
because of their size. `make_figures.py`
needs the arrays and `aggregate_results.py` needs the per-query metrics, so both run only after the
benchmark has been run.
