# Pre-registration: hour-ahead wind-power forecasting as a second task

Written and committed before any model is trained on the wind data and before any counterfactual is generated. The test period (2020-07-01 to 2021-07-01) was not analysed. The only exception is the loader's count of test windows.

Design choices (wind-speed definition, filter thresholds, form of the physics families) were made on the training and validation periods only. The data audit is in `Code/unified/analysis/wind_audit.py` and `Code/unified/results_v2/wind_audit.json`.

After this commit, the following are fixed:
- data, task, splits and filters;
- physics registry, models and grids;
- counterfactual protocol and analyses.

The only changes allowed are fixes of documented bugs; each one is listed in `review/revision_log.md`. Every outcome is reported, including results that do not favour the proposed methods.

## Purpose

So far every experiment of the paper concerned remaining-useful-life (RUL) prediction. A second task family tests whether the framework, the physics registry and the evaluation protocol carry over unchanged to another time-series regression task. It differs in:
- its physics (aerodynamics and turbine control instead of degradation);
- its target (power forecast instead of remaining life);
- its data (operational SCADA records instead of run-to-failure trajectories).

## Data

**Source.** Plumley, C. (2022). *Kelmarsh wind farm data*, version 0.0.3. Zenodo. doi:10.5281/zenodo.5841834. Licence CC BY 4.0.
- Six Senvion MM92 turbines: rated power 2050 kW, rotor diameter 92 m, hub heights 78.5 m and 68.5 m.
- Ten-minute SCADA records, 2016 to 2021-06-30. The record time stamps the start of the interval (UTC).

**Files used.** The SCADA zips for 2017–2021 and `Kelmarsh_WT_static.csv`. Each was verified against the Zenodo MD5 checksums and converted by `datasets/prepare_wind.py`.
- MANIFEST.json SHA-256: `71404caa0811d40487d09eb38299c79962941f20611ec1de8f45d5be58a070be`
- `kelmarsh_10min.parquet` SHA-256: `1ae4d143a9d8eddf70d2cf509cc272c362c0b28bc492431ee7277398b59f993c`
- `kelmarsh_status.parquet` SHA-256: `c3df1870ea911999c14377458961cc1e1473aa837604af4211ad9e416df10078`
- Zip SHA-256 values (also recorded in MANIFEST.json):
  - 2017: `528c942caec09bf02a25651cb13b6ecb13d4a09d287b2bb546f10adc614a14e3`
  - 2018: `38be7dd50b7f5dfe5642df33117482b06c12602153af7566a9acaa2cfcf85cd7`
  - 2019: `c2f11578b9a1678be198fd7883a7dfe1b923c5b0565f806bdda5dd9d0097f4dc`
  - 2020: `1cf3ad08aaed0952055b3668e39f73bbea8e09654d28b104ad2c4041b256452a`
  - 2021: `3cfa4ab34be5e3ec31634df54a9c373c42ea7672d61997dee471735e1206ddaf`

## Task

**Input.** A window of T = 36 records (6 h) with F = 6 channels:
1. wind speed: the mean of the two nacelle anemometers. The main "Wind speed" column changes definition in April 2018, when it starts reading 0.05–0.15 m/s below the sensor mean; the sensor mean is consistent over all years.
2. wind-speed standard deviation over the 10 minutes;
3. rotor speed;
4. pitch angle: the mean of blades A–C;
5. active power;
6. nacelle ambient temperature.

All channels are z-scored with training-period statistics.

**Target.** The mean active power of the six records after the window, i.e. the next clock hour, in kW. Windows end at the last record of a clock hour (minute 50).

**Splits.** All six turbines are used in every period, because the turbines share the weather and a split by turbine would put near-duplicates of training windows into the test set.

| Period | Dates | Use |
|---|---|---|
| Training | 2017-10-01 to 2019-07-01 | Fitting. Data before October 2017 are mostly invalid. |
| Validation | 2019-07-01 to 2020-07-01 | Early stopping, registry calibration, SINDy selection, counterfactual tuning. |
| Test | 2020-07-01 to 2021-07-01 | Evaluation. v0.0.3 ends on 2021-06-30. |

A unit is a contiguous run of valid records of one turbine within one period. No window crosses a gap or a period boundary.

**Quality filters.** They are applied in this order, and their counts are reported. Every record of a window and of its target must pass them, so the task is forecasting under normal operation.
- **F1:** missing record or missing value in a channel.
- **F2:** any of
  - a status event of type Stop or Communication overlapping the record;
  - a curtailment loss above zero (zero throughout this release);
  - power held at a reduced set point: set point below 95 % of rated power and power within 5 % of rated power of it. Otherwise the set point tracks the available power and is not used as a flag.
- **F3:** values outside physical ranges.
- **F4:** stuck anemometer, i.e. a wind-speed standard deviation of 0 for 3 or more records.
- **F5:** rotor speed below 1 rpm at wind speed above 4 m/s.
- **F6:** control-signature derating: pitch above 3° while wind speed is in [4.5, 10) m/s and power is below 85 % of rated power.

No filter uses power-curve residuals.

**Audit counts** (training / validation):

| | Training | Validation |
|---|---|---|
| Records | 551 232 | 316 224 |
| F1 | 15 049 | 2 731 |
| F2 | 5 815 | 3 646 |
| F3 | 0 | 0 |
| F4 | 0 | 0 |
| F5 | 6 | 3 |
| F6 | 686 | 368 |
| Valid | 529 676 | 309 476 |
| Hourly windows | 78 299 | 44 951 |

Seeded subsamples are used: 40 000 training windows (seed 0) and 10 000 validation windows (seed 1). All 41 665 hourly test windows are kept.

## Physics registry (`physics/wind_physics.py`)

**Families taken unchanged from the RUL data sets:**
- range;
- rate;
- trend, with the same rule (expected to be absent; the audit found no trend channel);
- SINDy dynamics with targets rotor speed and power, admitted only if their held-out R² is at least 0.05.

**First-principles families.** Physics fixes the structure; the characteristic curves are estimated on the training period.
- **aero (power conversion).**
  - Law: P = ½ρACp v³ with Cp ≤ 16/27 (Betz).
  - Power is a function of the density-normalised wind speed v_n = v(ρ/ρ₀)^{1/3}, with ρ from the ideal-gas law using the nacelle temperature and the standard-atmosphere pressure at hub elevation (98.69 kPa). Power is capped at rated power.
  - P*(v_n) is a method-of-bins curve (0.5 m/s bins, at least 50 records per bin), made monotone by isotonic regression.
  - The scale is the binned 1.4826·MAD, floored at 1 % of rated power.
- **control (rotor speed and pitch).**
  - Below rated rotor speed, rotor speed tracks the optimal tip-speed ratio; above rated power, the blades are pitched.
  - ω*(v) and β*(v_n) are fitted as binned curves on records with power above 2 % of rated power. Scales are floored at 0.2 rpm and 0.5°.
  - Idling records are weighted out smoothly with weight sigmoid((P − 0.02·P_r)/(0.005·P_r)).
- **Window value of both families.**
  - Each record is scored with the Cauchy loss log(1 + r²) of its standardised residual.
  - The window value is the largest, over the hours of the window, of the mean of the four smallest of the six record losses of that hour.
  - A law must therefore hold in at least four of the six records of every hour, so single-record transients (start-ups, gusts) do not set the tolerance.
- **Why this form was chosen** (decided on validation data before any counterfactual existed). With a plain window-mean χ², transients inflated the tolerance of the control family to 282: a +5° pitch edit in partial load left the envelope in 1.8 % of windows, and a +150 kW power edit in the last hour in 3.9 %. The chosen form detects these edits as shown in the edit-sensitivity table below.

**Calibration.** As for every data set: the 0.99 quantile on validation windows, with scale = standard deviation.

**Audit fits** (training period → validation period):
- aero:
  - held-out R² 0.991;
  - effective Cp,max 0.497, below the Betz limit 0.593;
  - cut-in 3.26 m/s; rated power reached at 12.2 m/s;
  - constant-Cp law (reported only): held-out R² 0.987.
- control (operating records, 86 % of the validation period):
  - rotor held-out R² 0.973; pitch held-out R² 0.878;
  - λ* = 8.73; clipped tip-speed-ratio law held-out R² 0.963.
- Validation windows inside the envelope: 97.0 %.

**Edit sensitivity** (reported in the paper). The share of real validation windows leaving the envelope under edits of the last hour. Only windows whose last hour is in partial load were edited (54 % of windows; n = 2000).

| Edit | Δ = 150 kW | Δ = 300 kW |
|---|---|---|
| None (real windows) | 2.5 % | — |
| Power + Δ, last hour only | 14.9 % | 78.7 % |
| Power + Δ, whole window | 58.6 % | 99.3 % |
| Wind speed alone raised to the power-curve equivalent of Δ | 8.4 % | 71.6 % |
| Wind, power, rotor speed and pitch moved together along the characteristics | 2.7 % | 6.3 % |
| Pitch + 5° | 100 % | — |
| Rotor speed + 1.5 rpm | 43.7 % | — |

## Models and validators

These are the same as for RUL:
- explained LSTM f, selected from the 8-configuration grid;
- 1D-CNN critic h;
- gradient-boosted tree validator g on window statistics;
- GRU diagnostic.

Settings: 100 predictor epochs with patience 15. Diffusion prior: base width 32, multipliers (1,2,4,8), learning rates {5e-4, 2e-4}, 80 epochs with patience 15, 100 cosine steps. VAE latent dimension 16. Output scale: rated power, 2050 kW.

**Physics reference forecaster.** P*(v_n) applied to each of the last three records (30 min) and averaged, i.e. persistence of the recent wind mapped through the power characteristic.
- Its validity (`valid_physics`, a forecast gain of at least Δ) is a diagnostic on real data. It is not ground truth and it shares the aero law with the registry.
- It is not used in tuning and not used in robust validity.
- Its test RMSE is reported next to the LSTM and persistence (the mean power of the last hour).

## Counterfactual protocol

**Targets and queries.**
- Requested changes Δ ∈ {150, 300} kW, i.e. 7.3 % and 14.6 % of rated power, the same fractions of the target range as 10 and 20 cycles of the RUL cap of 125.
- Query rule: the prediction leaves room below rated power, i.e. prediction + 300 ≤ 2050 kW. There is no lower bound on the true target.
- 300 test queries, stratified over terciles of the true target, drawn with seed 2024.
- K = 3 candidates per query; generation seeds 0–4.

**Methods, tuning and transfer.**
- Methods: the 7 main methods, the 5 diffusion ablations and the transferred PhysDiffCF.
- Tuning: the same grids and the same selection rule (critic-robust VP under the NUN proximity budget, margins μ ∈ {0.1, 0.5, 1}), then `extend_grids.py` with the same progressions.
- Transfer: leave-one-domain-out over all domains, so the wind farm's transferred settings come from the three RUL domains. RUL targets whose transferred settings change are re-benchmarked for the transferred method only.

**Model independence.** Wind@tree: the tree ensemble explained as a black box, with the 5 variant methods, 3 seeds and the same black-box schedule as for RUL.

**Statistics.**
- Paired Wilcoxon tests with Holm correction within each block.
- Friedman/Nemenyi over the 14 data-set–Δ blocks (critical difference ≈ 2.41) and over 7 data sets (≈ 3.41).
- The ranks over the 12 RUL blocks must reproduce the committed values exactly; they serve as a continuity check.

**Further analyses.**
- Target-matched discriminative score (match slack 10 kW).
- Equal-margin control (VAE-CF at PhysVAE-CF's margin) where the margins differ.
- Controlled timing, merged into the existing timing file.
- Last-hour channel changes of the counterfactuals per method: mean Δv, ΔP, Δω, Δβ in physical units, and the share of candidates with Δv > 0.1 m/s.

**Reporting.** All metrics of the RUL tables are reported for the wind blocks. The paper's narrative follows the results.

## Amendment 1 (2026-10-09, before any test-period counterfactual)

**Range family on saturating channels.** During tuning, which uses validation windows only, almost every candidate of the input-space optimizers left the envelope through the range family. The cause was sub-resolution pitch values just below 0°: the pitch angle saturates at its fine-pitch stop of 0°, and 87 % of the validation queries contain such records.

The pre-registered range family takes its tolerance from validation windows, which never exceed the training range, so the tolerance was 0. With the channel lying exactly on its bound, the envelope had no interior along it, and a −0.001° excursion counted as a violation. This defect does not arise in the RUL data, where no channel saturates.

**Fix.** For the wind farm, the training range of every channel is widened by 1 % of its width on each side (`range_margin = 0.01`). That is 0.9° of pitch, 0.23 m/s of wind speed, 21 kW of power and 0.15 rpm of rotor speed, comparable to SCADA sensor accuracy. The RUL registries are unchanged (margin 0).

**Effect on validation windows** (Δ = 150 kW, settings from the interrupted tuning). In-envelope rates:
- Wachter-CF: 0.12 → 0.92
- VAE-CF: 0.00 → 0.48
- PhysVAE-CF: 0.02 → 0.67

The remaining range violations of the latent methods are pitch values more than 0.9° below the stop, and down to −11°. These are physical violations and stay counted.

**What else changed.** The registry was rebuilt and tuning restarted from scratch. Nothing else changed: the predictors, priors and all other families are the same. The edit-sensitivity table is recomputed with the rebuilt registry; the only material change is that consistent edits now leave the envelope at the base rate.
