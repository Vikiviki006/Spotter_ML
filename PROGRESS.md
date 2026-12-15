# Freight assessment progress

## Task 1 complete

- Reviewed supplied assessment text (PDF absent), README, scorer and four CSVs. No accuracy metric disclosed.
- Run `python -m pip install -r requirements-eda.txt` and `python analyze.py`. Reuse FreightPreprocessor in preprocessing.py, fitting only on training rows.
- Chronological 2025 split in outputs/splits.csv by load_id. Jan–Aug 38,477 train, Sep 4,670 selection, Oct 4,853 reserved test. No model trained.
- Training median posted_rate $2,026.04. Distance correlation 0.910. Flagged 592 development and 310 unseen weights for imputation. No duplicates. Unseen loads include 736 new routes.
- Use dates, geography, route, equipment, distance and shipment features. Exclude IDs, unstable quote_signal and shifted market_index. Preserve IDs for matching.
- Verified finite 4,153-column matrices across splits, all 12,000 unseen loads and 31 December inputs. Verified split IDs and four PNGs. See outputs/eda_summary.md, outputs/data_quality_summary.csv and outputs/charts/.
- Pending next assignment. Reserve October labels for final evaluation.

## Task 2 complete

- CPU-only comparison on the saved January–August and September partitions. No tuning, October scoring or final refit. No official accuracy metric available, so rank by MAE.
- September MAE in dollars ranked CatBoost 124.22, LightGBM 127.44, XGBoost 128.39, RandomForest 140.76 and Ridge 193.67. LightGBM led RMSE (617.12) and R² (0.8359). XGBoost led MAPE (5.32%).
- Installed requirements-training.txt in /workspace/freight-env. train.py saved five candidates and one shared preprocessor under models/. evaluate.py verified reloaded predictions and wrote outputs/model_comparison.csv, outputs/model_comparison.png and outputs/training_summary.md.
- Pending next assignment. October remains reserved.

## Task 3 complete

- Spotter metric undisclosed. Reused Task 2 CatBoost and models/preprocessor.joblib. Ran three CPU trials with September MAE early stopping. Run python optimize.py to reuse cached trial models and regenerate diagnostics.
- Selected models/best_model.cbm (absolute loss, depth 6, learning rate 0.08, L2 3, 218 of 400 trees). September MAE fell from $124.22 to $110.62, beating stronger regularization ($126.97) and deeper absolute loss ($114.11). RMSE fell from $620.26 to $618.55.
- Original median residual was +$2.70 approximately, with Dry Van overprediction and Flatbed/Reefer underprediction by median. The largest 47 misses contributed 39.2% of absolute error. Selected mean bias worsened from −$34.36 to −$69.38. Underprediction affected 69.5% of loads and 84% of flatbeds. Trips over 1,500 miles averaged −$122.50. Distance and log distance share 88.4% of importance and encode the same signal.
- Train to September MAE gap widened from $7.43 to $19.99 ($90.62 train). Possible overfitting or time shift. September informed selection and cannot establish future performance.
- Reload matched all 4,670 predictions. See outputs/optimization_results.csv, best_model_config.json, feature_importance.png, residual_analysis.png and residual_summary.csv. October evaluation and unseen predictions remain pending.

## Task 4 complete

- Ran test.py once on all 4,853 held-out October IDs with the frozen model and preprocessor. Verified actual rates, predictions, metrics, both PNGs and single-record inference.
- MAE $126.62 (+14.47% from September), RMSE $653.14, R² 0.8174, MAPE 5.88%. Underprediction affected 81.1% of loads. Mean bias −$89.54 overall and −$155.73 above 1,500 miles. Generalization weakened. No tuning or refit.
- Saved outputs/test_predictions.csv, final_test_metrics.json, actual_vs_predicted.png, test_residuals.png and test_summary.md. October is now evaluated. Keep it out of tuning. Unseen predictions remain pending.

## Task 5 complete

- Ran python predict.py --fit on all 48,000 labeled loads with September's 218 retained trees, unchanged parameters and refitted preprocessing. Saved models/final_model.cbm and models/final_preprocessor.joblib separately from evaluation artifacts.
- Plain python predict.py reproduced validation_predictions.csv byte-for-byte with unchanged model and transformer hashes. All 12,000 ordered IDs and positive finite rates passed score.py validate_predictions. See outputs/submission_validation.txt.
- Rates ranged from $190.08 to $6,653.97 with mean $2,334.57. Distance correlation 0.9918 and range within historical labels support plausibility. No clipping. Unseen accuracy unknown.
- Pending separate December chart and reporting tasks.

## Task 6 complete

- Ran predict_december.py using deployment artifacts without retraining. Saved outputs/december_predictions.csv with all six fixed input columns preserved.
- Unmodified score.py accepted 12,000 submission and 31 December predictions. Verified outputs/candidate_december.png decodes at 1922 × 626. Exact commands in outputs/scoring_summary.md. Spotter computes accuracy after submission.
- Pending assessment report and walkthrough.

## Task 7 complete

- Created assessment_report.pdf from saved evidence without rerunning experiments. Rendered all five pages and verified the page 5 chart matches outputs/candidate_december.png pixel for pixel.
- Renamed readme.md to README.md and documented setup, results, reproduction and submission. Checked requirements.txt pins against the installed Python 3.12 environment with an offline pip dry run.
- Added loom_script.md with screen cues and a 2:35 target. Recording the camera-on walkthrough and submitting the link remain pending.
