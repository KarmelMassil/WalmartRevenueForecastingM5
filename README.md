# Walmart Revenue Forecasting — How to Run

## 1. Prerequisites

Python 3.9 or higher.

Install all dependencies in one command:

```
pip install -r requirements.txt
```

---

## 2. Folder setup

Put all your files in the same folder. The structure should look like this:

```
your_project_folder/
│
├── config.py                  ← EDIT THIS if your data is in a different folder
├── requirements.txt
│
├── eda.py                     ← Phase 1: Exploratory analysis
├── features.py                ← Phase 2: Feature engineering
├── tune.py                    ← Phase 3a: Hyperparameter tuning (optional)
├── models.py                  ← Phase 3b: Train models + generate submission
├── audit.py                   ← Leakage and overfitting checks
│
└── competition_data/          ← PUT YOUR COMPETITION FILES HERE
    ├── train.csv
    ├── calendar_events.csv
    └── forecast_submission.csv
```

By default, `config.py` expects the data in a `competition_data/` subfolder
next to the scripts. If your data is somewhere else, open `config.py` and
change the `BASE_DIR` line — that is the only thing you need to edit.

---

## 3. Run order

Run the scripts in this order. Each one builds on the previous.

### Step 1 — Feature engineering (~2 minutes)

```
python features.py
```

**What it does:** Loads the raw CSVs, builds all 96 features (safe lags,
anchor-rolling, event flags, store stats, etc.), and saves two clean files:

- `features/train_features.csv` — 14,685 rows × 96 features
- `features/test_features.csv`  — 1,012 rows × 96 features

**Must run first** — every other script reads these files.

---

### Step 2 — Hyperparameter tuning (~4 minutes, optional)

```
python tune.py
```

**What it does:** Runs an Optuna Bayesian search (60 trials, 4-minute
timeout) to find the best LightGBM hyperparameters. Uses only the two
data-rich folds (Q4 2013 + Q4 2014) so Q4 2012 doesn't distort the search.

Saves the result to `best_lgbm_params.json`.

**Optional** — if you skip this step, `models.py` uses sensible defaults.
If `best_lgbm_params.json` already exists from a previous run, `models.py`
loads it automatically — you do not need to re-tune every time.

---

### Step 3 — Train models + generate submission (~4 minutes)

```
python models.py
```

**What it does:**

1. Loads tuned params from `best_lgbm_params.json` (if it exists)
2. Runs 3-fold cross-validation (Q4 2012, Q4 2013, Q4 2014) to measure
   validation RMSE and optimise ensemble weights
3. Trains final models on all available training data
4. Generates Q4 2015 predictions with hierarchical reconciliation
   (store 0 = sum of stores 1-10) and hard zeros on closed-store days
5. Saves the submission file

**Outputs:**

| File | Description |
|------|-------------|
| `models/submission.csv` | **Submit this to the competition** |
| `models/validation_summary.csv` | Per-fold RMSE for each model |
| `models/fig1_fold_rmse.png` | Fold comparison bar chart |
| `models/fig2_fold_stability.png` | RMSE stability across folds |
| `models/fig3_final_forecast.png` | Q4 2015 forecast plot |
| `models/fig4_feature_importance.png` | Top-25 LightGBM features |

---

### (Optional) Step 0 — Exploratory analysis

```
python eda.py
```

Produces 9 diagnostic plots in `eda_output/`. Run this if you want to
understand the data. Not required for the submission.

---

### (Optional) Leakage + overfitting audit

```
python audit.py
```

Runs feature ablation tests, a systematic leakage audit, and train/val
RMSE gap analysis. Takes ~5 minutes. Use this before submitting if you've
changed the features or model.

---

## 4. Expected runtimes

| Script | Time |
|--------|------|
| `features.py` | ~2 min |
| `tune.py` | ~4 min (hard timeout) |
| `models.py` | ~4 min |
| `audit.py` | ~5 min |
| `eda.py` | ~1 min |
| **Full pipeline** | **~15 min** |

Tested on a standard laptop CPU. LightGBM uses all available cores by
default (`n_jobs=-1`).

---

## 5. Common issues

**"No module named lightgbm"** — run `pip install lightgbm`

**"FileNotFoundError: train.csv"** — check that your data files are in
`competition_data/` (or update `BASE_DIR` in `config.py`)

**"No tuned params found"** — this is normal if you haven't run `tune.py`.
`models.py` uses default params and still produces a valid submission.

**Submission looks wrong** — check that `models/submission.csv` has exactly
1,012 rows and the format `{store_id}_{YYYYMMDD}` (e.g., `0_20151025`).

---

## 6. Modifying the pipeline

| Want to change | Edit |
|----------------|------|
| Data location | `config.py` — `BASE_DIR` |
| Which features to use | `models.py` — `_DATE`, `_LAGS`, `_INTER` lists |
| Add new features | `features.py` — add computation + add name to its group |
| Tuning budget | `tune.py` — `N_TRIALS` and `TIMEOUT` |
| Ensemble models | `models.py` — `MODEL_COLS` |
| Which folds to use for weights | `models.py` — `_opt_fold_names` |
