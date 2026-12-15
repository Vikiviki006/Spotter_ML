"""Independent October evaluation. Run from the project root with python test.py."""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import (mean_absolute_error, mean_absolute_percentage_error,
                             r2_score, root_mean_squared_error)

from preprocessing import TARGET

OUT = Path("outputs")


def october():
    split = pd.read_csv(OUT/"splits.csv", index_col="load_id")
    ids = pd.read_csv("train-test.csv", usecols=["load_id"]).load_id
    assert split.index.is_unique and ids.is_unique and set(ids) == set(split.index)
    test = split.loc[split.split == "test"]
    assert len(test) == 4853 and split.date.str.startswith("2025-10-").equals(split.split == "test")
    skip = np.flatnonzero(~ids.isin(test.index)) + 1
    data = pd.read_csv("train-test.csv", index_col="load_id", skiprows=skip).loc[test.index]
    assert data.date.equals(test.date)
    y = data.pop(TARGET)
    assert np.isfinite(y).all() and (y > 0).all()
    return data, y


def plot(y, p, error):
    for name, values, label in [
        ("actual_vs_predicted", y, "Actual rate ($)"),
        ("test_residuals", error, "Predicted minus actual ($)"),
    ]:
        fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
        ax.scatter(p, values, color="#087e83", alpha=.3, s=9)
        if name == "actual_vs_predicted":
            ax.plot([p.min(), p.max()], [p.min(), p.max()], color="#b74924", label="Exact prediction")
            ax.set_yscale("log")
            ax.set_xscale("log")
            ax.set_title("October 2025  •  Actual vs predicted rates (log scales)")
        else:
            ax.axhline(0, color="#36495a", lw=1)
            med = pd.DataFrame({"p": p, "e": error}).groupby(pd.qcut(p, 10), observed=True).median()
            ax.plot(med.p, med.e, "o-", color="#b74924", label="Median by prediction decile")
            ax.set_yscale("symlog", linthresh=100)
            ax.set_title("October 2025  •  Signed errors (symmetric log scale)")
        ax.set(xlabel="Predicted rate ($)", ylabel=label)
        ax.legend()
        fig.savefig(OUT/f"{name}.png", dpi=160)
        plt.close(fig)


def main():
    config = json.loads((OUT/"best_model_config.json").read_text())
    trials = pd.read_csv(OUT/"optimization_results.csv", index_col="trial")
    assert trials.index[trials.selected].tolist() == [config["trial"]]
    sep = trials.loc[config["trial"]]
    model = CatBoostRegressor().load_model(config["artifact"])
    prep = joblib.load(config["preprocessing"])
    assert model.tree_count_ == config["retained_trees"] == sep.trees
    assert json.loads(model.get_metadata()["trial_config"]) == config["parameters"]
    x, y = october()
    matrix = prep.transform(x)
    assert np.isfinite(matrix.data).all()
    p = model.predict(matrix, thread_count=3, task_type="CPU")
    assert p.shape == y.shape and np.isfinite(p).all() and (p > 0).all()
    # Confirm that an unseen record can also be scored by itself.
    np.testing.assert_allclose(model.predict(prep.transform(x.iloc[[0]])), p[:1], atol=1e-8, rtol=0)
    error = p - y
    pd.DataFrame(dict(actual_rate=y, predicted_rate=p, residual=error)).to_csv(
        OUT/"test_predictions.csv", index_label="load_id")
    metrics = dict(MAE=mean_absolute_error(y, p), RMSE=root_mean_squared_error(y, p),
                   R2=r2_score(y, p), MAPE_pct=100*mean_absolute_percentage_error(y, p),
                   bias=error.mean(), median_absolute_error=error.abs().median(),
                   underprediction_pct=100*(error<0).mean(), p95_absolute_error=error.abs().quantile(.95))
    groups = {}
    for field, labels in {
        "equipment": x.equipment,
        "miles": pd.cut(x.distance, [0, 500, 1500, np.inf], labels=["≤500", "501–1500", ">1500"]),
    }.items():
        groups[field] = {str(k): dict(n=len(e), MAE=e.abs().mean(), bias=e.mean(),
                                      underprediction_pct=100*(e<0).mean())
                         for k, e in error.groupby(labels, observed=True)}
    selection = {k: float(sep[k]) for k in ("MAE", "RMSE", "R2", "MAPE_pct", "bias")}
    results = dict(model=config["artifact"], official_metric=None, rows=len(y),
                   train_MAE=float(sep.train_MAE), september=selection, october=metrics,
                   change={k: metrics[k]-v for k, v in selection.items()}, groups=groups)
    (OUT/"final_test_metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")
    plot(y, p, error)
    print(pd.Series(metrics).round(4).to_string())
    for field in groups.values():
        print(pd.DataFrame(field).T.round(2).to_string())


if __name__ == "__main__":
    main()
