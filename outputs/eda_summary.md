# Freight data audit

Run `python -m pip install -r requirements-eda.txt` then `python analyze.py` from the project root.

The supplied assessment text, readme.md and score.py specify no accuracy metric. Spotter scores privately.
The local scorer checks IDs, positive finite predictions and the fixed December scenario.
The referenced PDF was absent. The checkout uses root-level hyphenated filenames.

## Forecast design

Development (48000, 14) includes posted_rate in dollars. Unseen (12000, 13) spans November–December 2025.
Both have load_id plus pickup, delivery, pickup_lat, pickup_lon, delivery_lat, delivery_lon, distance, equipment, weight, date, market_index, quote_signal.
Use splits.csv keyed by load_id. January–August training, September selection and October test
mirror the forward forecast and never divide a day. No randomness. Keep October labels sealed
for one final evaluation. Only schema and validity checks cover all labels.
Fit FreightPreprocessor on each training partition separately. Keep IDs alongside rows and join
future predictions to the template by ID. All 12,000 unique IDs match the scorer and template.

Verified row counts {'train': 38477, 'selection': 4670, 'test': 4853, 'validation': 12000, 'December': 31}. All matrices are finite, sparse float32 with 4153 columns.
The 31 December rows recover coordinates from training city medians.

## Data quality

Shared inferred types match. No repeated IDs, cross-file ID overlap or exact duplicates.
Repeated raw feature rows excluding IDs and target are 0 and 0.
Development and unseen have 592 and 310 unusable weights
(300 and 165 missing, 292 and 145 nonpositive).
Market index has 374 and 249 gaps.
See data_quality_summary.csv for each raw field. Invalid counts exclude blanks and cover failed parsing,
nonfinite numbers, nonpositive magnitudes and impossible coordinate bounds. Numeric summaries
exclude invalid entries. IQR flags use 1.5 times each file's interquartile range and are descriptive only.
The two submission inputs intentionally have blank predicted_rate fields.

## Training labels only

Minimum, Q1, median, Q3, P95 and maximum in dollars are 57.22, 1254.45, 2026.04, 3329.34, 4930.68, 25533.00.
Mean 2369.41, skew 1.90, 200 upper IQR flags.
Retain positive tail observations because long trips can cost more.
Pearson correlations with posted rate are 0.910 for miles and
0.044 for weight. Median dollars per mile by equipment
{'dry van': 2.045, 'flatbed': 2.213, 'reefer': 2.31}. These ratios are diagnostic only.

## Distribution shift

| Field | Development mean | Unseen mean | Change in development SD |
|---|---:|---:|---:|
| distance | 1135.857 | 1141.773 | +0.008 |
| weight | 31415.359 | 31278.007 | -0.017 |
| pickup_lat | 35.648 | 35.574 | -0.017 |
| pickup_lon | -90.929 | -90.725 | +0.015 |
| delivery_lat | 35.641 | 35.610 | -0.007 |
| delivery_lon | -90.857 | -90.914 | -0.004 |
| market_index | 1.083 | 0.927 | -0.931 |
| quote_signal | 2.062 | 2.051 | -0.038 |

| Field | Development levels | Unseen file levels | New levels | Affected loads | Total variation |
|---|---:|---:|---:|---:|---:|
| pickup | 64 | 72 | 8 | 725 | 0.068 |
| delivery | 64 | 72 | 8 | 722 | 0.067 |
| equipment | 3 | 3 | 0 | 0 | 0.003 |
| route | 4014 | 4214 | 736 | 1461 | 0.304 |
| weekday | 7 | 7 | 0 | 0 | 0.029 |

New pickup cities include allentown, charlotte, chicago, jackson, knoxville, laredo, norfolk, san diego. New routes make location coordinates useful alongside route identity.
Total variation is half the sum of absolute category share differences.

## Feature decisions

- Numeric inputs after engineering include distance, weight, pickup_lat, pickup_lon, delivery_lat, delivery_lon, log_distance, ton_miles, lat_change, lon_change, weekend, month_end, day_index, annual_sin, annual_cos, weight_missing. Ton-miles use 2,000 lb per ton.
  Invalid weights become missing. Use a missing flag, training medians and training standardization.
- Strip and case-fold text. One-hot encode pickup, delivery, equipment, route, weekday. Unknown levels map to zeros in their block.
  Routes are directional. Calendar cycles extrapolate into months absent from training.
- Exclude sequential load_id, labels, prediction placeholders and all target-derived values.
  Quote signal has undocumented timing and unstable monthly correlations with dollars per mile
  ({1: 0.447, 2: 0.479, 3: 0.486, 4: -0.472, 5: -0.459, 6: 0.477, 7: -0.468, 8: -0.014}). Leakage is unconfirmed. Exclude market_index because of drift,
  missingness and absence from December inputs. No statistics from future rows enter preprocessing.
