# ML Model Engineering Assignment 1

I built a small batch classification system using the Wisconsin Breast Cancer dataset available in scikit-learn. The model predicts whether a record is malignant or benign.

## What I implemented

- I used all 569 records and 30 input features from the dataset.
- I made stratified train, validation, and test splits.
- I kept imputation and model training in one scikit-learn pipeline.
- I selected the prediction threshold using only the validation set.
- I added PSI-based feature drift checks with clear alert levels.
- I use the training positive-class rate as a fallback if model scoring fails.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run

Run these commands from this folder:

```powershell
python -m src.train
python -m serving.app sample.csv predictions.csv
python -m src.monitor_drift sample.csv
python benchmark.py
python -m unittest discover -s tests -v
```

Training creates `artifacts/model.joblib`, `artifacts/fallback.json`, `artifacts/evaluation.png`, and `sample.csv`. Batch prediction writes the result to `predictions.csv`. Drift monitoring writes `artifacts/drift_report.json`.

## Main files

- `src/data_pipeline.py` loads and splits the data.
- `src/train.py` trains and saves the model.
- `src/evaluate.py` calculates metrics and saves the plots.
- `src/monitor_drift.py` calculates PSI for every input feature.
- `serving/app.py` is the batch scoring entry point.
- `serving/schemas.py` contains the input checks and output schema.
- `benchmark.py` checks speed and a few unusual inputs.
- `tests/test_inference.py` checks the main inference rules.

## Input and output

The input CSV must contain at least one record, a unique `record_id`, and all 30 feature columns. A single missing feature value is imputed, but empty files, missing columns, duplicate IDs, negative values, infinite values, or a row with every feature missing are rejected.

The output contains `record_id`, `malignant_probability`, `prediction`, and `prediction_source`. `prediction_source` shows whether the normal model or the fallback was used.

## Drift alerts

I compare each new feature distribution with its training distribution using Population Stability Index (PSI):

- PSI below 0.10: stable
- PSI from 0.10 to below 0.25: warning and review
- PSI of 0.25 or more: alert and investigate retraining

I also report training and current missing-value rates for every feature. An alert is a signal to inspect the incoming data and model performance; it does not retrain the model automatically.

## Fallback

If the model cannot be loaded or its prediction call fails, batch scoring uses the positive-class rate calculated from the training data. The fallback uses a separate threshold of 0.50 instead of the model's tuned threshold. The output is marked as `fallback_prior` so it can be monitored. Invalid input is still rejected instead of using the fallback. 
