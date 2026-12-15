# Official December scoring

Run from the repository root with requirements-training.txt installed and the saved deployment artifacts available.

```bash
python predict_december.py
python score.py --predictions validation_predictions.csv --december-predictions outputs/december_predictions.csv --output-dir outputs
```

The checkout supplies december-chart-inputs.csv in the project root. The first command fills predicted_rate in a separate copy using the final CPU CatBoost model and transformer. The other six columns match the original exactly.

The unmodified scorer exited successfully and accepted all 12,000 submission predictions and 31 daily December 2025 predictions. Spotter calculates accuracy after submission. No local accuracy metric was returned.

The fixed 360-mile Lexington to Fort Wayne Dry Van load weighs 32,000 lb. Daily predictions ranged from $814.55 to $838.59. The official PNG decoded successfully at 1922 × 626 pixels.

![Official December prediction chart](candidate_december.png)
