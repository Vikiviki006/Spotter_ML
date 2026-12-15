"""Run from the repository root with python analyze.py."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from preprocessing import (CATS, CONT, NUM, TARGET, TEXT, FreightPreprocessor,
                           clean, features, partitions)
from score import EXPECTED_IDS, DECEMBER_DATES

OUT = Path("outputs")
CHARTS = OUT / "charts"


def quality(name, raw):
    x = clean(raw)
    rows = []
    for c in raw:
        s = x[c]
        row = dict(dataset=name, column=c, dtype=str(raw[c].dtype), rows=len(s),
                   missing=raw[c].isna().sum(), invalid=(raw[c].notna() & s.isna()).sum(),
                   distinct=s.nunique(), duplicate_rows=raw.duplicated().sum(),
                   duplicate_ids=raw.load_id.duplicated().sum())
        if c in NUM:
            q1, q3 = s.quantile([.25, .75])
            span = 1.5 * (q3 - q1)
            row.update(minimum=s.min(), median=s.median(), maximum=s.max(), mean=s.mean(),
                       std=s.std(), iqr_flags=((s < q1-span) | (s > q3+span)).sum())
        elif c in TEXT:
            counts = s.value_counts()
            row.update(mode=counts.index[0], mode_count=counts.iloc[0],
                       normalized_variants=raw[c].nunique()-s.nunique())
        elif c == "date":
            row.update(minimum=s.min().date(), maximum=s.max().date())
        rows.append(row)
    return rows


def charts(t, d, v, correlations):
    def save(ax, name, title, xlabel, ylabel):
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        ax.spines[["top", "right"]].set_visible(False)
        ax.figure.tight_layout()
        ax.figure.savefig(CHARTS / (name + ".png"), dpi=150)
        plt.close(ax.figure)

    ax = plt.subplots()[1]
    ax.hist(t.posted_rate, bins=np.geomspace(t.posted_rate.min(), t.posted_rate.max(), 55),
            color="#087e83")
    ax.set_xscale("log")
    save(ax, "rates", "Training load rates", "Posted rate ($, log scale)", "Loads")
    ax = plt.subplots()[1]
    for equipment, g in t.groupby("equipment"):
        med = g.groupby(g.distance // 200)[["distance", TARGET]].median()
        ax.plot(med.distance, med.posted_rate, marker=".", label=equipment)
    ax.legend()
    save(ax, "distance", "Training medians by 200-mile band", "Miles", "Posted rate ($)")
    ax = plt.subplots()[1]
    ax.bar(correlations.index, correlations, color=np.where(correlations > 0, "#087e83", "#b74924"))
    ax.axhline(0, color="black", lw=.7)
    save(ax, "signal", "Quote signal vs. training rate per mile", "Month in 2025", "Pearson correlation")
    ax = plt.subplots()[1]
    for data, label in [(d, "Development"), (v, "Unseen")]:
        ax.hist(data.market_index.dropna(), bins=np.linspace(.65, 1.5, 45),
                density=True, alpha=.6, label=label)
    ax.legend()
    save(ax, "market", "Market index shift", "Market index", "Density")


def main():
    CHARTS.mkdir(parents=True, exist_ok=True)
    dev = pd.read_csv("train-test.csv")
    val = pd.read_csv("validation.csv")
    template = pd.read_csv("validation-predictions-template.csv")
    dec = pd.read_csv("december-chart-inputs.csv")
    assert dev.load_id.is_unique and dev.load_id.notna().all()
    assert set(dev.load_id).isdisjoint(val.load_id)
    assert val.load_id.is_unique and template.load_id.is_unique
    assert set(val.load_id) == set(template.load_id) == EXPECTED_IDS
    assert len(dec) == 31 and set(pd.to_datetime(dec.date)) == set(DECEMBER_DATES)
    assert template.predicted_rate.isna().all() and dec.predicted_rate.isna().all()
    assert dev.drop(columns=TARGET).dtypes.equals(val.dtypes)
    split = partitions(dev)
    dev[["load_id", "date"]].assign(split=split).to_csv(OUT/"splits.csv", index=False)
    train = dev.loc[split == "train"]
    t = clean(train)
    d, v = clean(dev.drop(columns=TARGET)), clean(val)
    assert d.date.max() < v.date.min()
    assert t.posted_rate.notna().all()
    audit = pd.DataFrame(quality("development", dev) + quality("validation", val))
    audit.to_csv(OUT/"data_quality_summary.csv", index=False, float_format="%.6g")

    prep = FreightPreprocessor().fit(train.drop(columns=TARGET))
    frames = {"train": train, "selection": dev.loc[split == "selection"],
              "test": dev.loc[split == "test"], "validation": val, "December": dec}
    sizes = {}
    for name, frame in frames.items():
        matrix = prep.transform(frame.drop(columns=[TARGET], errors="ignore"))
        assert matrix.shape == (len(frame), len(prep.encoder.get_feature_names_out()))
        assert np.isfinite(matrix.data).all()
        sizes[name] = len(frame)
    assert not (prep.transform(train.head()) != prep.transform(
        train.head().assign(load_id="ignored", posted_rate=-1, quote_signal=0, market_index=0))).nnz
    assert features(dec, prep.locations)[CONT].notna().all().all()
    f, u = features(d, prep.locations), features(v, prep.locations)
    shifts = []
    for c in CATS:
        unseen = sorted(set(u[c]) - set(f[c]))
        a, b = f[c].value_counts(normalize=True), u[c].value_counts(normalize=True)
        tv = a.sub(b, fill_value=0).abs().sum()/2
        shifts.append(f"| {c} | {len(a)} | {len(b)} | {len(unseen)} | {u[c].isin(unseen).sum()} | {tv:.3f} |")
        if c == "pickup":
            cities = ", ".join(unseen)
    rpm = t.posted_rate / t.distance
    corr = rpm.groupby(t.date.dt.month).apply(lambda s: s.corr(t.quote_signal.loc[s.index]))
    charts(t, d, v, corr)
    q = t.posted_rate.quantile([0, .25, .5, .75, .95, 1])
    flags = (t.posted_rate > q[.75]+1.5*(q[.75]-q[.25])).sum()
    lines = []
    for c in NUM:
        a, b = d[c], v[c]
        lines.append(f"| {c} | {a.mean():.3f} | {b.mean():.3f} | {(b.mean()-a.mean())/a.std():+.3f} |")
    report = f"""# Freight data audit

Run `python -m pip install -r requirements-eda.txt` then `python analyze.py` from the project root.

The supplied assessment text, readme.md and score.py specify no accuracy metric. Spotter scores privately.
The local scorer checks IDs, positive finite predictions and the fixed December scenario.
The referenced PDF was absent. The checkout uses root-level hyphenated filenames.

## Forecast design

Development {dev.shape} includes posted_rate in dollars. Unseen {val.shape} spans November–December 2025.
Both have load_id plus {', '.join(d.columns.drop('load_id'))}.
Use splits.csv keyed by load_id. January–August training, September selection and October test
mirror the forward forecast and never divide a day. No randomness. Keep October labels sealed
for one final evaluation. Only schema and validity checks cover all labels.
Fit FreightPreprocessor on each training partition separately. Keep IDs alongside rows and join
future predictions to the template by ID. All 12,000 unique IDs match the scorer and template.

Verified row counts {sizes}. All matrices are finite, sparse float32 with {matrix.shape[1]} columns.
The 31 December rows recover coordinates from training city medians.

## Data quality

Shared inferred types match. No repeated IDs, cross-file ID overlap or exact duplicates.
Repeated raw feature rows excluding IDs and target are {d.drop(columns="load_id").duplicated().sum()} and {v.drop(columns="load_id").duplicated().sum()}.
Development and unseen have {d.weight.isna().sum()} and {v.weight.isna().sum()} unusable weights
({dev.weight.isna().sum()} and {val.weight.isna().sum()} missing, {(dev.weight<=0).sum()} and {(val.weight<=0).sum()} nonpositive).
Market index has {d.market_index.isna().sum()} and {v.market_index.isna().sum()} gaps.
See data_quality_summary.csv for each raw field. Invalid counts exclude blanks and cover failed parsing,
nonfinite numbers, nonpositive magnitudes and impossible coordinate bounds. Numeric summaries
exclude invalid entries. IQR flags use 1.5 times each file's interquartile range and are descriptive only.
The two submission inputs intentionally have blank predicted_rate fields.

## Training labels only

Minimum, Q1, median, Q3, P95 and maximum in dollars are {', '.join(f'{z:.2f}' for z in q)}.
Mean {t.posted_rate.mean():.2f}, skew {t.posted_rate.skew():.2f}, {flags} upper IQR flags.
Retain positive tail observations because long trips can cost more.
Pearson correlations with posted rate are {t.distance.corr(t.posted_rate):.3f} for miles and
{t.weight.corr(t.posted_rate):.3f} for weight. Median dollars per mile by equipment
{rpm.groupby(t.equipment).median().round(3).to_dict()}. These ratios are diagnostic only.

## Distribution shift

| Field | Development mean | Unseen mean | Change in development SD |
|---|---:|---:|---:|
{chr(10).join(lines)}

| Field | Development levels | Unseen file levels | New levels | Affected loads | Total variation |
|---|---:|---:|---:|---:|---:|
{chr(10).join(shifts)}

New pickup cities include {cities}. New routes make location coordinates useful alongside route identity.
Total variation is half the sum of absolute category share differences.

## Feature decisions

- Numeric inputs after engineering include {', '.join(CONT)}. Ton-miles use 2,000 lb per ton.
  Invalid weights become missing. Use a missing flag, training medians and training standardization.
- Strip and case-fold text. One-hot encode {', '.join(CATS)}. Unknown levels map to zeros in their block.
  Routes are directional. Calendar cycles extrapolate into months absent from training.
- Exclude sequential load_id, labels, prediction placeholders and all target-derived values.
  Quote signal has undocumented timing and unstable monthly correlations with dollars per mile
  ({corr.round(3).to_dict()}). Leakage is unconfirmed. Exclude market_index because of drift,
  missingness and absence from December inputs. No statistics from future rows enter preprocessing.
"""
    (OUT/"eda_summary.md").write_text(report, encoding="utf-8")
    print(sizes, matrix.shape[1], "features")


if __name__ == "__main__":
    main()
