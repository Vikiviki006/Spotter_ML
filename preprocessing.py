"""Deterministic freight features and training-only sparse encoding."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "posted_rate"
CITIES = ["pickup", "delivery"]
TEXT = CITIES + ["equipment"]
COORD = [f"{city}_{axis}" for city in CITIES for axis in ("lat", "lon")]
NUM = ["distance", "weight", *COORD, "market_index", "quote_signal"]
CATS = TEXT + ["route", "weekday"]
CONT = ["distance", "weight", *COORD, "log_distance", "ton_miles",
        "lat_change", "lon_change", "weekend", "month_end", "day_index",
        "annual_sin", "annual_cos", "weight_missing"]


def clean(raw):
    x = raw.copy()
    for col in TEXT:
        x[col] = x[col].astype("string").str.strip().str.casefold().replace("", pd.NA)
    x["date"] = pd.to_datetime(x.date, errors="coerce")
    for col in NUM + [TARGET]:
        if col not in x:
            continue
        s = pd.to_numeric(x[col], errors="coerce").astype(float)
        valid = s.between(-90, 90) if col.endswith("_lat") else (
            s.between(-180, 180) if col.endswith("_lon") else s > 0)
        x[col] = s.where(valid & np.isfinite(s))
    return x


def partitions(raw):
    dates = pd.to_datetime(raw.date, errors="raise")
    if not dates.between("2025-01-01", "2025-10-31").all():
        raise ValueError("Unexpected development dates")
    return pd.Series(np.select([dates < "2025-09-01", dates < "2025-10-01"],
                               ["train", "selection"], default="test"), index=raw.index)


def features(raw, locations):
    x = clean(raw[TEXT + ["date", "distance", "weight"] +
                  [c for c in COORD if c in raw]])
    for city in CITIES:
        for axis in ("lat", "lon"):
            col = f"{city}_{axis}"
            fallback = x[city].map(locations[axis])
            x[col] = x[col].fillna(fallback) if col in x else fallback
    for col in TEXT:
        x[col] = x[col].fillna("__unknown__").astype(object)
    x["route"] = x.pickup + " → " + x.delivery
    x["lat_change"] = x.delivery_lat - x.pickup_lat
    x["lon_change"] = x.delivery_lon - x.pickup_lon
    x["weight_missing"] = x.weight.isna().astype(float)
    x["ton_miles"] = x.weight * x.distance / 2000
    x["log_distance"] = np.log1p(x.distance)
    dt = x.date.dt
    x["weekday"] = dt.day_name().fillna("__unknown__")
    x["weekend"] = (dt.weekday >= 5).astype(float)
    x["month_end"] = dt.is_month_end.astype(float)
    x["day_index"] = (x.date - pd.Timestamp("2025-01-01")).dt.days
    angle = 2 * np.pi * dt.dayofyear / 365.25
    x["annual_sin"], x["annual_cos"] = np.sin(angle), np.cos(angle)
    return x[CONT + CATS]


class FreightPreprocessor:
    """Fit on one training fold. Matrix rows follow input order, including for December."""
    def fit(self, train):
        x = clean(train[TEXT + COORD + ["date", "distance", "weight"]])
        self.locations = pd.concat([
            x[[city, city + "_lat", city + "_lon"]].set_axis(["city", "lat", "lon"], axis=1)
            for city in CITIES]).groupby("city").median()
        self.encoder = ColumnTransformer([
            ("numeric", make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                      StandardScaler()), CONT),
            ("category", OneHotEncoder(handle_unknown="ignore", dtype=np.float32), CATS)
        ], sparse_threshold=1.0)
        self.encoder.fit(features(train, self.locations))
        return self

    def transform(self, raw):
        return self.encoder.transform(features(raw, self.locations)).astype(np.float32)
