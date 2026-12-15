"""Run python predict.py --fit once. Plain python predict.py only loads saved artifacts."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from preprocessing import FreightPreprocessor, TARGET
from score import validate_predictions

MODEL = Path("models/final_model.cbm")
PREP = Path("models/final_preprocessor.joblib")
CSV = Path("validation_predictions.csv")


def fit_final():
    config = json.loads(Path("outputs/best_model_config.json").read_text())
    # Fix the tree count selected in September, since no evaluation fold remains.
    params = config["parameters"] | {"iterations": config["retained_trees"]}
    data = pd.read_csv("train-test.csv", index_col="load_id")
    y = data.pop(TARGET)
    if not (len(y) == 48000 and y.index.is_unique and np.isfinite(y).all() and y.gt(0).all()):
        raise ValueError("Unexpected development records")
    prep = FreightPreprocessor().fit(data)
    model = CatBoostRegressor(**params)
    model.fit(prep.transform(data), y)
    if model.tree_count_ != params["iterations"]:
        raise ValueError("Incorrect final tree count")
    model.save_model(str(MODEL))
    joblib.dump(prep, PREP, compress=3)
    print(f"Fitted {model.tree_count_} trees on {len(y)} loads")


def predict():
    model = CatBoostRegressor().load_model(str(MODEL))
    prep = joblib.load(PREP)
    loads = pd.read_csv("validation.csv", index_col="load_id")
    template = pd.read_csv("validation-predictions-template.csv")
    ids = template.load_id
    if not loads.index.is_unique or set(loads.index) != set(ids):
        raise ValueError("Validation and template IDs differ or repeat")
    rates = pd.Series(model.predict(prep.transform(loads), thread_count=3), index=loads.index)
    result = pd.DataFrame({"load_id": ids, "predicted_rate": ids.map(rates)})
    validate_predictions(result)
    tmp = CSV.with_suffix(".tmp")
    result.to_csv(tmp, index=False)
    saved = pd.read_csv(tmp, float_precision="round_trip")
    validate_predictions(saved)
    pd.testing.assert_frame_equal(saved, result, check_exact=True)
    tmp.replace(CSV)
    r = saved.predicted_rate
    corr = r.corr(ids.map(loads.distance))
    report = f"""PASS — score.py validate_predictions and exact CSV round trip
Rows {len(saved)}, unique IDs {ids.nunique()}
Exact header load_id,predicted_rate with no index
All validation and template IDs matched in template order
All rates numeric, finite and positive, with no clipping
Minimum ${r.min():,.2f}, maximum ${r.max():,.2f}, mean ${r.mean():,.2f}
Median ${r.median():,.2f}, Pearson correlation with distance {corr:.4f}
Loaded {MODEL} ({model.tree_count_} trees) and {PREP}
Unseen accuracy cannot be measured without labels.
"""
    Path("outputs/submission_validation.txt").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", action="store_true", help="Refit deployment artifacts first")
    if parser.parse_args().fit:
        fit_final()
    predict()
