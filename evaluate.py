"""Verify persisted candidates and report September performance without fitting."""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (mean_absolute_error, mean_absolute_percentage_error,
                             r2_score, root_mean_squared_error)

from train import MODELS, NAMES, partition
from pathlib import Path

OUT = Path("outputs")


def main():
    x, y = partition("selection")
    valid = joblib.load(MODELS / "preprocessor.joblib").transform(x)
    rows = []
    for name in NAMES:
        saved = joblib.load(MODELS / f"{name}.joblib")
        model = saved["model"]
        pred = model.predict(valid)
        assert saved["selection"].index.equals(y.index)
        np.testing.assert_allclose(pred, saved["selection"], rtol=1e-6, equal_nan=False)
        trees = {"Ridge": 0, "RandomForest": 48}
        if name == "XGBoost":
            trees[name] = model.best_iteration + 1
        elif name == "LightGBM":
            trees[name] = model.best_iteration_
        elif name == "CatBoost":
            trees[name] = model.tree_count_
        rows.append(dict(model=name, MAE=mean_absolute_error(y, pred),
                         RMSE=root_mean_squared_error(y, pred), R2=r2_score(y, pred),
                         MAPE_pct=100*mean_absolute_percentage_error(y, pred),
                         fit_seconds=saved["seconds"], trees_used=trees[name]))
    df = pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)
    df.index += 1
    df.to_csv(OUT/"model_comparison.csv", index_label="rank", float_format="%.6f")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for ax, metric in zip(axes, ["MAE", "RMSE"]):
        bars = ax.barh(df.model, df[metric], color=["#087e83"] + ["#7593af"]*4, height=.62)
        ax.bar_label(bars, fmt="$%.2f", padding=4)
        ax.set_xlim(0, df[metric].max()*1.32)
        ax.set_title(metric + " ($)", loc="left")
        ax.spines[["top", "right", "left"]].set_visible(False)
    axes[0].invert_yaxis()
    fig.suptitle("September 2025 selection errors   •   Lower is better", weight="bold")
    fig.savefig(OUT/"model_comparison.png", dpi=160)
    plt.close(fig)
    table = "\n".join(f"| {r.model} | {r.MAE:.2f} | {r.RMSE:.2f} | {r.R2:.4f} | "
                      f"{r.MAPE_pct:.2f} | {r.fit_seconds:.2f} | {r.trees_used} |"
                      for r in df.itertuples())
    best = df.iloc[0]
    baseline = df.loc[df.model == "Ridge", "MAE"].item()
    report = f"""# September 2025 model selection

Spotter has not disclosed the accuracy metric. Rank by MAE because it measures typical
absolute dollar error per load and is less sensitive to extremes than RMSE.
{best.model} achieved the lowest MAE, a {100*(1-best.MAE/baseline):.2f}% reduction from Ridge.
All September rates are positive (minimum ${y.min():.2f}), so MAPE is defined.
It weights errors on inexpensive loads more heavily.

| Candidate | MAE ($) | RMSE ($) | R² | MAPE (%) | Fit (s) | Trees used |
|---|---:|---:|---:|---:|---:|---:|
{table}

The saved Task 1 IDs select 38,477 January–August rows for fitting and 4,670 September
rows for comparison. All candidates use the same {valid.shape[1]:,} sparse features from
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
"""
    (OUT/"training_summary.md").write_text(report, encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
