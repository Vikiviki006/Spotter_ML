"""Fit the five fixed candidates once, using the Task 1 split."""
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from preprocessing import FreightPreprocessor, TARGET

MODELS = Path("models")
NAMES = ["Ridge", "RandomForest", "XGBoost", "LightGBM", "CatBoost"]


def partition(name):
    split = pd.read_csv("outputs/splits.csv", index_col="load_id")
    assert split.index.is_unique
    rows = split[split.split == name]
    assert name in ("train", "selection")
    # Only parse labels for IDs in the requested partition.
    ids = pd.read_csv("train-test.csv", usecols=["load_id"]).load_id
    skip = np.flatnonzero(~ids.isin(rows.index)) + 1
    data = pd.read_csv("train-test.csv", skiprows=skip, index_col="load_id")
    assert data.date.equals(rows.date)
    assert len(data) == {"train": 38477, "selection": 4670}[name]
    assert (data.date.lt("2025-09-01") if name == "train" else
            data.date.str.startswith("2025-09-")).all()
    y = data.pop(TARGET)
    assert np.isfinite(y).all() and y.min() > 0
    return data, y


def candidates(selection):
    import lightgbm as lgb
    from catboost import CatBoostRegressor
    from xgboost import XGBRegressor

    common = dict(random_state=42, n_jobs=3)
    valid = dict(eval_set=[selection])
    yield "Ridge", Ridge(alpha=10, solver="lsqr", random_state=42), {}
    yield "RandomForest", RandomForestRegressor(
        n_estimators=48, max_depth=11, min_samples_leaf=10, max_samples=.75, **common), {}
    yield "XGBoost", XGBRegressor(
        n_estimators=250, max_depth=6, learning_rate=.06, tree_method="hist",
        device="cpu", eval_metric="mae", early_stopping_rounds=25, **common), dict(valid, verbose=False)
    yield "LightGBM", lgb.LGBMRegressor(
        n_estimators=250, max_depth=7, num_leaves=31, learning_rate=.06, metric="mae",
        device_type="cpu", verbosity=-1, deterministic=True, force_col_wise=True, **common
    ), dict(valid, callbacks=[lgb.early_stopping(25, verbose=False)])
    yield "CatBoost", CatBoostRegressor(
        iterations=250, depth=6, learning_rate=.06, random_seed=42, task_type="CPU",
        eval_metric="MAE", thread_count=3, allow_writing_files=False, verbose=False
    ), dict(valid, early_stopping_rounds=25, use_best_model=True)


def main():
    MODELS.mkdir(exist_ok=True)
    x, y = partition("train")
    v, z = partition("selection")
    path = MODELS / "preprocessor.joblib"
    if not path.exists():
        joblib.dump(FreightPreprocessor().fit(x), path, compress=3)
    prep = joblib.load(path)
    train, valid = prep.transform(x), prep.transform(v)
    for name, model, options in candidates((valid, z)):
        path = MODELS / f"{name}.joblib"
        if path.exists():
            continue
        start = perf_counter()
        model.fit(train, y, **options)
        seconds = perf_counter() - start
        pred = model.predict(valid)
        assert np.isfinite(pred).all()
        tmp = path.with_suffix(".tmp")
        joblib.dump(dict(model=model, seconds=seconds, selection=pd.Series(pred, index=z.index)),
                    tmp, compress=3)
        tmp.replace(path)
        print(name, round(seconds, 2), "s", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=3):
        main()
