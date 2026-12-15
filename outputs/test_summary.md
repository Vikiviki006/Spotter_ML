# Independent October 2025 test

The frozen 218-tree CatBoost model underpredicted 81.1% of October loads, up from 69.5% in September.
The average prediction was $89.54 below the actual rate. Spotter has not disclosed its scoring metric.
MAE is the local selection criterion.

| Metric | September selection | October test |
|---|---:|---:|
| Loads | 4,670 | 4,853 |
| MAE | $110.62 | $126.62 |
| RMSE | $618.55 | $653.14 |
| R² | 0.8351 | 0.8174 |
| MAPE | 4.57% | 5.88% |
| Mean predicted minus actual | −$69.38 | −$89.54 |

MAE rose 14.47% from September and $36.00 from January–August training ($90.62).
September guided early stopping and configuration selection. The gap could reflect overfitting,
changing freight rates or both. One held-out month cannot distinguish those effects or establish
November–December accuracy.

## Where the errors occurred

| October group | Loads | MAE | Mean predicted minus actual |
|---|---:|---:|---:|
| Dry Van | 2,745 | $119.48 | −$88.10 |
| Flatbed | 918 | $121.66 | −$77.79 |
| Reefer | 1,190 | $146.92 | −$101.94 |
| Up to 500 miles | 1,079 | $53.75 | −$32.32 |
| Above 500 through 1,500 miles | 2,410 | $106.76 | −$77.70 |
| Over 1,500 miles | 1,364 | $219.35 | −$155.73 |

Long trips had the largest dollar misses. Higher dollar errors alone do not establish higher percentage errors.
The median absolute error was $48.20 and the 95th percentile was $221.77. The largest 49 misses
accounted for 43.4% of absolute error and 96.3% of squared error. All records were retained.

## Verification

Run `python test.py` with requirements-training.txt installed. The script uses the saved Task 1
IDs, training-only transformer and Task 3 model. It checks the configuration, dates and
single-record agreement with batch inference. All predictions were positive and finite.
The saved IDs and actual rates matched the source, and independent calculations confirmed the four metrics.
No fitting, tuning or inference on validation.csv occurred.

![Actual versus predicted rates](actual_vs_predicted.png)
![Residuals by predicted rate](test_residuals.png)
