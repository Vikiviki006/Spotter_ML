"""Select a CatBoost configuration using September only. Run with python optimize.py."""
import json
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import (mean_absolute_error, mean_absolute_percentage_error,
                             r2_score, root_mean_squared_error)

from train import MODELS, partition

OUT = Path("outputs")
TRIALS = {
    "regularized": dict(depth=5, learning_rate=.045, l2_leaf_reg=10, iterations=350),
    "absolute": dict(loss_function="MAE", depth=6, learning_rate=.08,
                     l2_leaf_reg=3, iterations=400),
    "absolute_deeper": dict(loss_function="MAE", depth=7, learning_rate=.06,
                            l2_leaf_reg=6, iterations=500),
}


def trial(name, params, x, y, v, z):
    path = MODELS / f"catboost_{name}.cbm"
    if path.exists():
        model = CatBoostRegressor().load_model(str(path))
        assert json.loads(model.get_metadata()["trial_config"]) == params
        return model, float(model.get_metadata()["seconds"])
    model = CatBoostRegressor(**params)
    start = perf_counter()
    model.fit(x, y, eval_set=(v, z), early_stopping_rounds=25, use_best_model=True)
    seconds = perf_counter() - start
    model.get_metadata()["seconds"] = str(seconds)
    model.get_metadata()["trial_config"] = json.dumps(params)
    model.save_model(str(path))
    return model, seconds


def main():
    ranking = pd.read_csv(OUT/"model_comparison.csv").sort_values("MAE")
    assert ranking.iloc[0].model == "CatBoost"
    saved = joblib.load(MODELS/"CatBoost.joblib")
    prep = joblib.load(MODELS/"preprocessor.joblib")
    train, y = partition("train")
    valid, z = partition("selection")
    x, v = prep.transform(train), prep.transform(valid)
    base = saved["model"]
    rows, models, predictions = [], {}, {}
    for name, updates in {"original": {}, **TRIALS}.items():
        params = base.get_params() | updates
        if name == "original":
            model, seconds = base, saved["seconds"]
            assert saved["selection"].index.equals(z.index)
            p = saved["selection"].to_numpy()
            np.testing.assert_allclose(p, model.predict(v))
        else:
            model, seconds = trial(name, params, x, y, v, z)
            p = model.predict(v)
        models[name], predictions[name] = model, p
        train_mae = mean_absolute_error(y, model.predict(x))
        mae = mean_absolute_error(z, p)
        rows.append(dict(trial=name, MAE=mae, RMSE=root_mean_squared_error(z, p),
                         R2=r2_score(z, p), MAPE_pct=100*mean_absolute_percentage_error(z, p),
                         train_MAE=train_mae, gap=mae-train_mae, bias=np.mean(p-z),
                         seconds=seconds, trees=model.tree_count_, depth=params["depth"],
                         learning_rate=params["learning_rate"], iterations=params["iterations"],
                         loss=params["loss_function"], l2=model.get_all_params()["l2_leaf_reg"]))
    results = pd.DataFrame(rows).set_index("trial")
    assert abs(results.iloc[0].MAE-ranking.iloc[0].MAE) < 1e-6
    winner = results.MAE.idxmin()
    results["selected"] = results.index == winner
    results.to_csv(OUT/"optimization_results.csv", float_format="%.6f")
    print(results.iloc[:, :9].round(4).to_string())
    best = MODELS/"best_model.cbm"
    models[winner].save_model(str(best))
    reloaded = CatBoostRegressor().load_model(str(best))
    np.testing.assert_allclose(reloaded.predict(v), predictions[winner], atol=1e-8, rtol=0)
    config = dict(model="CatBoostRegressor", trial=winner, metric="September MAE (unofficial)",
                  artifact=str(best), preprocessing="models/preprocessor.joblib",
                  training_period="2025-01 through 2025-08", early_stopping_rounds=25,
                  use_best_model=True, retained_trees=reloaded.tree_count_,
                  parameters=base.get_params() | TRIALS.get(winner, {}),
                  resolved_parameters=reloaded.get_all_params())
    (OUT/"best_model_config.json").write_text(json.dumps(config, indent=2)+"\n")
    diagnostics(valid, z, predictions, winner, reloaded, prep)


def diagnostics(valid, z, predictions, winner, model, prep):
    names = prep.encoder.get_feature_names_out()
    importance = pd.Series(model.get_feature_importance(), index=names)
    # Combine one-hot levels, preserving numerical feature names.
    groups = [n.split("__", 1)[1].split("_", 1)[0] if n.startswith("category__")
              else n.split("__", 1)[1] for n in names]
    top = importance.groupby(groups).sum().nlargest(10).sort_values()
    print(top.tail(4).round(2).to_dict())
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    ax.bar_label(ax.barh(top.index, top, color="#087e83"), fmt="%.2f", padding=4)
    ax.set(xlim=(0, top.max()*1.15), xlabel="PredictionValuesChange (%)",
           title="Selected CatBoost  •  Top features grouped across encoded levels")
    fig.savefig(OUT/"feature_importance.png", dpi=150)
    plt.close(fig)

    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    for ax, name in zip(axes, ["original", winner]):
        pred = predictions[name]
        error = pred - z
        for field, labels in {
            "overall": pd.Series("all", index=z.index),
            "equipment": valid.equipment,
            "miles": pd.cut(valid.distance, [0, 500, 1500, np.inf]),
        }.items():
            for group, e in error.groupby(labels, observed=True):
                rows.append(dict(trial=name, field=field, group=group, count=len(e),
                                 mean=e.mean(), median=e.median(), MAE=e.abs().mean(),
                                 under_pct=100*(e<0).mean(), over_pct=100*(e>0).mean()))
        ax.scatter(pred, error, s=5, alpha=.22, color="#087e83", rasterized=True)
        med = pd.DataFrame(dict(rate=pred, error=error)).groupby(
            pd.qcut(pred, 10, duplicates="drop"), observed=True).median()
        ax.axhline(0, lw=1, color="#333333")
        ax.plot(med.rate, med.error, "o-", color="#b74924", ms=4, label="Median by decile")
        ax.set_yscale("symlog", linthresh=100)
        ax.set(title=name.replace("_", " ").title(), xlabel="Predicted rate ($)",
               ylabel="Predicted minus actual ($, symmetric log)")
        ax.legend(loc="lower left")
    fig.suptitle("September residuals  •  Negative values indicate underprediction")
    fig.savefig(OUT/"residual_analysis.png", dpi=150)
    plt.close(fig)
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT/"residual_summary.csv", index=False, float_format="%.4f")
    print(summary.tail(7).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
