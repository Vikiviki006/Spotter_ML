"""Fill a copy of the fixed chart inputs with deployment predictions."""
import joblib
import pandas as pd
from catboost import CatBoostRegressor

from predict import MODEL, PREP


def main():
    rows = pd.read_csv("december-chart-inputs.csv")
    prep = joblib.load(PREP)
    model = CatBoostRegressor().load_model(str(MODEL))
    matrix = prep.transform(rows.drop(columns="predicted_rate"))
    rows["predicted_rate"] = model.predict(matrix, thread_count=3, task_type="CPU")
    rows.to_csv("outputs/december_predictions.csv", index=False)


if __name__ == "__main__":
    main()
