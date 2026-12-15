# Freight rate prediction

Estimate the dollar rate of each freight load from shipment, route and calendar information. The submission covers 12,000 November–December 2025 loads.

[Five-page assessment](assessment_report.pdf) · [Submission CSV](validation_predictions.csv) · [Official chart](outputs/candidate_december.png) · [Loom script](loom_script.md)

## Results

Spotter calculates final accuracy after submission. The local selection metric was mean absolute error in dollars. CatBoost led five candidates at $124.22 before tuning. Three targeted trials reduced that figure by 10.95%.

| Frozen CatBoost | Loads | MAE | RMSE | R² | MAPE |
|---|---:|---:|---:|---:|---:|
| September selection | 4,670 | $110.62 | $618.55 | 0.8351 | 4.57% |
| Independent October test | 4,853 | $126.62 | $653.14 | 0.8174 | 5.88% |

October predictions were low on 81.1% of loads, with a mean signed error of −$89.54. See [test analysis](outputs/test_summary.md). The deployment refit includes October and has no labeled future score.

## Setup

Use Python 3.12 on Linux x86-64 with OpenMP (libgomp1 on Debian). Run from the repository root. All training uses CPUs.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Generate predictions with the saved model

Use trusted model artifacts only. These commands need no training.

```bash
python predict.py
python predict_december.py
python score.py --predictions validation_predictions.csv --december-predictions outputs/december_predictions.csv --output-dir outputs
```

The first command joins predictions to validation-predictions-template.csv by load_id and writes validation_predictions.csv in template order. The second fills a copy of december-chart-inputs.csv. The official scorer validates both files and produces outputs/candidate_december.png. It reports no accuracy metrics.

## Repository and data preparation

| Location | Purpose |
|---|---|
| train-test.csv | 48,000 labeled loads with posted_rate as the dollar target |
| validation.csv | Unlabeled loads matched by unique load_id |
| analyze.py, preprocessing.py | Data checks, chronological split and reusable feature pipeline |
| train.py, evaluate.py, optimize.py, test.py | Candidate fits, comparison, CatBoost selection and held-out testing |
| models/ | Candidate files, best_model.cbm and preprocessor.joblib for testing, final_model.cbm and final_preprocessor.joblib for deployment |
| outputs/ | Split IDs, diagnostics, charts, scores and verification logs |
| PROGRESS.md | Decisions, results and artifact history |

Keep all four supplied CSV inputs in the root with their original names. No manual edits are required. The pipeline treats nonpositive weights as missing, learns medians and category levels on training rows, and encodes unknown categories safely. It excludes load_id, quote_signal and market_index. See [EDA](outputs/eda_summary.md).

## Reproduce training and evaluation

To inspect saved results, run `python evaluate.py` or read [the comparison](outputs/model_comparison.csv). For a full rebuild, start with an empty models/ directory after backing up saved artifacts. The training and optimization scripts reuse existing files. Generated outputs are overwritten.

```bash
python analyze.py
python train.py
python evaluate.py
python optimize.py
python test.py
python predict.py --fit
```

The split in outputs/splits.csv keeps dates intact. January–August supplies 38,477 training loads. September controls selection and early stopping. Keep October out of tuning. Use seed 42 where supported. The selected model uses MAE loss, depth 6, learning rate 0.08 and L2 regularization 3. After testing, the final command fits preprocessing and 218 selected trees on all labeled rows and writes submission predictions. Then run the December and scoring commands above. Fit times depend on hardware.

For submission, include this repository, the CSV, the PDF with the official chart and a two-to-three-minute camera-on Loom link.
