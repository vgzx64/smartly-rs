# smartly-rs

SSD health diagnostics in Rust: **drive state → data-loss risk (ONNX ML
model) → recovery feasibility → recommendations → a separate block "can
data be erased without recovery"**.

The program **only reads** information (lsblk/smartctl/nvme) and **never
executes** deletion/erasure — erasure commands are printed for reference.

## Features

1. **Drive state** — wear, spare-block headroom, temperature, errors,
   critical_warning, verdict OK / WARNING / CRITICAL with reasons.
2. **Data-loss risk** — probability 0–100% from the embedded ML model
   (histogram gradient boosting HGB, ONNX, `ort`), with factor attribution.
3. **Recovery feasibility** — HIGH / MEDIUM / LOW + explanation.
4. **Recommendations** — step-by-step plan (ddrescue, PhotoRec/R-Studio,
   a lab).
5. **Irrecoverable data erasure** — YES / PARTIALLY / NO + methods
   (`nvme sanitize/format`, `hdparm --security-erase`, `blkdiscard`,
   LUKS/SED key destruction) and warnings.

## Build and run

```bash
cargo build --release

# List block devices (lsblk)
cargo run -- --list

# Real diagnostics (smartctl usually needs root and smartmontools)
sudo apt install smartmontools nvme-cli
cargo run --release -- --disk nvme0n1      # or /dev/sda, --disk /dev/sda

# Demo without disk access (healthy | worn | critical)
cargo run -- --demo healthy
cargo run -- --demo critical --explain     # full model interpretation
cargo run -- --demo worn --json            # JSON report (for integrations)
```

## What is queried (read-only only)

```bash
lsblk -J -b -o NAME,PATH,TYPE,MODEL,TRAN,SIZE,ROTA,SERIAL
smartctl -j -a /dev/nvmeXn1        # NVMe and SATA through one interface
nvme id-ctrl /dev/nvmeXn1 -o json  # capabilities sanitize (optional)
```

If `smartctl`/`nvme` or permissions are missing, the program does not
crash: it prints identification from `lsblk`, a list of notes, and builds
a report with reduced accuracy (visible in the `source` and `notes` fields
of the JSON).

## ML model (AI integration)

- **What it predicts**: probability of a data-loss-causing failure within
  the next 30 days, given 8 normalized input features → a single number
  0..1.
- **Trained on**: real dataset **Alibaba ssd_smart_logs** (Tianchi
  `dataId=95044`, Xu et al., DSN 2021): daily SMART slices of ~400k
  SATA-SSDs (2018–2019). Details — `docs/dataset.md`.
- **Model selection** (`assets/risk/train_risk_model.py`): logistic
  regression, its balanced variant, and histogram gradient boosting;
  test — grouped by `model#disk_id` (slices of one disk do not get split).
  The winner by PR-AUC is exported to `assets/risk/risk_model.onnx`
  (sklearn + skl2onnx, opset 15):

| model | PR-AUC | ROC-AUC | Brier |
|---|---|---|---|
| logistic | 0.163 | 0.759 | 0.037 |
| logistic_balanced | 0.182 | 0.789 | 0.190 |
| **HGB** ← exported | **0.390** | **0.848** | **0.031** |

  Baseline frequency in the test — 0.041, i.e. random PR-AUC = 0.041.
- **Inference in Rust**: `ort` crate (ONNX Runtime), model embedded in the
  binary via `include_bytes!` — works offline. If the ONNX runtime is
  unavailable, the logistic formula from the coefficients
  (`assets/risk/risk_coefficients.json`) is applied.
- **Risk levels**: thresholds are not hard-coded in the code; they are
  derived on the test sample (`assets/risk/train_metrics.json`) as the
  smallest score at which precision reaches the target, and read from JSON
  at startup:

| level | threshold | precision | recall | lift |
|---|---|---|---|---|
| medium | ≥ 0.19 | 0.54 | 0.27 | 13× |
| high | ≥ 0.31 | 0.71 | 0.23 | 17× |
| critical | ≥ 0.62 | 0.86 | 0.18 | 21× |

  precision here — the share of disks that actually failed within 30 days
  among those flagged by the model; baseline level 0.041.
- **Interpretability**: `--explain` prints each feature's contribution
  (weight × value in log-odds) from logistic regression coefficients.
  When HGB is exported, contributions are labeled conditional: the score
  of the linear approximation is printed next to them
  (`proxy_probability` in JSON), so the divergence is visible. A more
  reliable guide is **global importance** (permutation importance on the
  test, printed with `--explain`): `poh` 0.169, `spare_deficit` 0.147,
  `realloc` 0.126, `crit_warn` 0.058, `pct_used` 0.049 (in units of
  PR-AUC drop).
- **Features** (order = model input order): `pct_used, spare_deficit,
  media_err, temp, poh, crit_warn, realloc, smart_fail` — all normalized
  to 0..1 (see `src/features.rs`). Features `unsafe_shutdown` and
  `wear_cycles` are excluded from the model: in the training data the
  first was an indicator of a specific (the healthiest) disk model, and
  the second duplicated `pct_used` (details — `docs/dataset.md`).

### Model honestly

- Training — on **SATA-SSD** data-center Alibaba, inference often on
  **NVMe**: the transfer works only through the documented field mapping
  (see `docs/dataset.md`).
- Prediction horizon — "failure within the next 30 days", not "right
  now".
- Boosting is non-monotonic: vectors out of the training distribution
  (all features simultaneously pushed to the maximum) are not guaranteed
  to get a high score — Rust tests therefore verify on real held-out
  samples (`tests/fixtures/features_real.json`), not on synthetic
  extremes.
- Explanations are always built from logistic regression coefficients;
  for the exported HGB this is an approximation (`approx_explain: true`),
  and its own score is printed next to it (`proxy_probability`).
  Marginal diagnostics (`assets/risk/analyze_train_marginals.py`) shows
  why these contributions should not be trusted literally:
  `media_err`, `temp`, `crit_warn` are nearly constant in the sample.
- Risk levels (low/medium/high/critical) are not constants but thresholds
  0.19 / 0.31 / 0.62 derived on the test sample for precision
  0.54 / 0.71 / 0.86, embedded in `assets/risk/risk_coefficients.json`.
- **Honesty limit**: the model is a statistical risk score, not a verdict
  on a disk. The engine is visible in the report (`engine`), and when
  ONNX fails, `error` is set.

## Structure

```
src/
  main.rs      CLI (clap): --disk/--demo/--list/--json/--explain
  collect.rs   lsblk + smartctl -j + nvme id-ctrl (read-only)
  model.rs     unified Health structure, NVMe/SATA SMART parser
  features.rs  8 normalized features
  infer.rs     ONNX inference (ort) + fallback + feature contributions
  advise.rs    rules: state, recovery, erase verdict; forensic layer (NAND/controller/TRIM)
  report.rs    text and JSON report
  demo.rs      scenarios healthy/worn/critical
assets/        risk_model.onnx, risk_coefficients.json, train_metrics.json,
               eda_alibaba.py, build_train_alibaba.py, train_risk_model.py,
               analyze_train_marginals.py, make_features_fixture.py,
               train.csv (build artifact)
tests/fixtures smartctl -j examples (NVMe/SATA) + features_real.json (held-out)
docs/theory.md theory (SSD/NAND/controller/SMART/SATA vs NVMe) — stage 1
docs/dataset.md EDA of the Alibaba DSN'21 dataset, field mapping and v2 results
```

## Training on real data (v2)

Dataset: **Alibaba ssd_smart_logs** (Tianchi `dataId=95044`, Xu et al.,
DSN 2021) — daily SMART slices of ~400k SATA-SSDs, 6 models, 2018–2019,
16,305 failure labels. Downloaded to `downloads/` (zip, ~9 GB).

Pipeline:

```bash
# 1) EDA → docs/dataset.md (attribute coverage, distributions, sanity checks)
.venv/bin/python assets/eda_alibaba.py

# 2) Training sample assembly → assets/train.csv
#    positive: slice 1–30 days before failure_time (30-day horizon)
#    negative: ~500 random "healthy" disks per day (~1:20)
.venv/bin/python assets/risk/build_train_alibaba.py

# 2b) Diagnostics: which features actually separate failures (marginals,
#     collinearity) — input for the interpretability section in
#     docs/dataset.md
.venv/bin/python assets/risk/analyze_train_marginals.py

# 3) Training v2 (candidates: logistic / logistic_balanced / HGB;
#     split by model#disk_id without leakage; metrics →
#     assets/risk/train_metrics.json)
.venv/bin/python assets/risk/train_risk_model.py --data assets/risk/train.csv

# 4) Sample real held-out samples for Rust tests + run tests
.venv/bin/python assets/risk/make_features_fixture.py
cargo test
```

Assembled sample: **372,930 rows / 14,930 positives (4.0%) / 148,175
disks**; positives — slice 1–30 days before failure (all 16,305 labels
have their snapshot), negatives — 500 random "never-failed" disks per day.

ONNX input/output contract has not changed (8 features → `probability`),
so the Rust code only needs to be recompiled once — the model is picked
up from `include_bytes!`.

### Feature mapping vendor-SMART → features (details — `docs/dataset.md`)

- Wear: different vendors use `n_173`/`n_233` (MB1/MB2 missing →
  `wear_unknown=1`).
- Host-write counters `r_241`/`r_242` are non-monotonic, so they were not
  used.
- `smart_fail = 0` (the dataset has no self-test verdict).

### Retrain the synthetic model (for comparison/demo)

```bash
.venv/bin/python assets/risk/train_risk_model.py   # without --data
```

## Results v2 and limitations

Test (20% of disks, never seen by the model) — PR-AUC **0.390** at HGB
versus 0.163 at logistic regression at baseline frequency 0.041. Breakup
by disk models (AP on test, `assets/risk/train_metrics.json`):

| MA1 | MC2 | MB1 | MC1 | MB2 | MA2 |
|---|---|---|---|---|---|
| 0.766 | 0.548 | 0.390 | 0.339 | 0.034 | 0.016 |

Weak MA2/MB2 — these are models without normalized wear (`n_173`/`n_233`)
and with different attribute sets: for the same host-write counters,
failure is predicted poorly, which honestly reflects the data, not a
pipeline error. (MA2 additionally: its only "signal" `r_192`/unsafe_shutdowns
was excluded as a model indicator, not a physical risk factor — see
`docs/dataset.md`).

- Training — on **SATA-SSD** data-center Alibaba, inference often on
  **NVMe**: the transfer works only through the documented field mapping
  (see `docs/dataset.md`).
- Prediction horizon — "failure within the next 30 days", not "right
  now".
- Boosting is non-monotonic: vectors out of the training distribution
  (all features simultaneously pushed to the maximum) are not guaranteed
  to get a high score — Rust tests therefore verify on real held-out
  samples (`tests/fixtures/features_real.json`), not on synthetic
  extremes.
- Explanations are always built from logistic regression coefficients;
  for the exported HGB this is an approximation (`approx_explain: true`),
  and its own score is printed next to it (`proxy_probability`).
  Marginal diagnostics (`assets/risk/analyze_train_marginals.py`) shows
  why these contributions should not be trusted literally: `media_err`,
  `temp`, `crit_warn` are nearly constant in the sample.
- Risk levels (low/medium/high/critical) are not constants but thresholds
  0.19 / 0.31 / 0.62 derived on the test sample for precision
  0.54 / 0.71 / 0.86, embedded in `assets/risk/risk_coefficients.json`.

## Normality model (unsupervised, SMART)

Until `notebooks/SMART` has 30-day failure labels, risk is assessed
through an **unsupervised normality model**: a "healthy" SSD profile is
learned, and significant deviations are treated as a warning.

- **Data**: `notebooks/SMART/parsed_smart_records.csv` (168,787 records,
  233 columns) — parsing via `assets/smart/extract_smart_features.py`,
  coverage — `assets/smart/coverage_analysis.py`.
- **Training**: `assets/normality/train_normal_model.py` — IsolationForest
  is trained on "healthy" records (without `self_test == FAILED`,
  `media_err > 0`, `crit_warn > 0`, `pct_used >= 0.90`).
- **Output**: `assets/normality/anomaly_config.json` — alarm threshold
  (1st percentile of healthy ≈ 1% false alarms),
  `assets/normality/normal_model.joblib` — fitted IsolationForest.
- **Inference**: `assets/normality/detect_anomaly.py` — scores a device's
  8-feature vector, prints `NORMAL` / `ALARM`.

Validation on the training sample: healthy — 0.98% alarms (target ≈1%),
devices with fault features — 66% alarms (weak signal, not ground truth).

## Tests

```bash
cargo test          # SMART parsing, features, ML, rules, JSON
cargo clippy        # no warnings
```
