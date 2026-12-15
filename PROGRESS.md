# Freight assessment progress

## Task 1 complete

- Reviewed supplied assessment text (PDF absent), README, scorer and four CSVs. No accuracy metric disclosed.
- Run `python -m pip install -r requirements-eda.txt` and `python analyze.py`. Reuse FreightPreprocessor in preprocessing.py, fitting only on training rows.
- Chronological 2025 split in outputs/splits.csv by load_id. Jan–Aug 38,477 train, Sep 4,670 selection, Oct 4,853 reserved test. No model trained.
- Training median posted_rate $2,026.04. Distance correlation 0.910. Flagged 592 development and 310 unseen weights for imputation. No duplicates. Unseen loads include 736 new routes.
- Use dates, geography, route, equipment, distance and shipment features. Exclude IDs, unstable quote_signal and shifted market_index. Preserve IDs for matching.
- Verified finite 4,153-column matrices across splits, all 12,000 unseen loads and 31 December inputs. Verified split IDs and four PNGs. See outputs/eda_summary.md, outputs/data_quality_summary.csv and outputs/charts/.
- Pending next assignment. Reserve October labels for final evaluation.
