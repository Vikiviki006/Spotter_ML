# September 2025 model selection

Spotter has not disclosed the accuracy metric. Rank by MAE because it measures typical
absolute dollar error per load and is less sensitive to extremes than RMSE.
CatBoost achieved the lowest MAE, a 35.86% reduction from Ridge.
All September rates are positive (minimum $170.36), so MAPE is defined.
It weights errors on inexpensive loads more heavily.

| Candidate | MAE ($) | RMSE ($) | R² | MAPE (%) | Fit (s) | Trees used |
|---|---:|---:|---:|---:|---:|---:|
| CatBoost | 124.22 | 620.26 | 0.8342 | 5.83 | 2.67 | 153 |
| LightGBM | 127.44 | 617.12 | 0.8359 | 5.62 | 0.68 | 83 |
| XGBoost | 128.39 | 641.27 | 0.8228 | 5.32 | 45.68 | 126 |
| RandomForest | 140.76 | 624.88 | 0.8317 | 5.80 | 55.42 | 48 |
| Ridge | 193.67 | 640.50 | 0.8232 | 10.50 | 0.17 | 0 |

The saved Task 1 IDs select 38,477 January–August rows for fitting and 4,670 September
rows for comparison. All candidates use the same 4,153 sparse features from
training-only preprocessing. No October test evaluation or final refit was performed.
September also controls early stopping, so these are selection estimates.

CPU training used seed 42 and up to three estimator threads. Times measure wall time
inside fit, including early stopping checks and excluding shared preprocessing and saving.
Ridge used LSQR and alpha 10. Random forest used 48 trees of depth 11, a minimum of
10 samples per leaf and 75% bootstrap samples. XGBoost, LightGBM and CatBoost used
depth limits 6, 7 and 6 respectively, learning rate 0.06, at most 250 rounds and patience
25 on September MAE. Trees used counts the rounds used for inference.

## Reproduction

Use Python 3.12 on Linux x86-64. Run `python -m pip install -r requirements-training.txt`.
Run `python evaluate.py` to reproduce this report from trusted saved artifacts.
Each models/<candidate>.joblib contains model, seconds and selection predictions keyed by ID.
All reloaded predictions matched the originals. The shared transformer is models/preprocessor.joblib.
Run `python train.py` to fit missing artifacts only. Reuse the cache only with unchanged
data, splits, features and settings. For a fresh experiment use an empty models directory.
