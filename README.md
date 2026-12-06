# PredictIQ – Intelligent Predictive Analytics Platform

Upload a CSV and take it through one organised machine-learning workflow:

| Step | What PredictIQ does |
|---|---|
| 1. Upload | Reads the CSV; detects rows, columns, data types, numeric vs categorical, missing values, duplicates; suggests a target column |
| 2. Preprocess | Removes duplicates, ID/constant/high-cardinality columns and rows with no target; handles missing values (median / mean / most-frequent / drop rows); optional outlier clipping; one-hot encoding; feature scaling. Imputation and scaling are fitted on the training split only (no data leakage) |
| 3. Explore (EDA) | Summary statistics, histograms, box plots, correlation heatmap, target distribution, correlation with target, per-class means, plain-language observations |
| 4. Models | Trains and compares Logistic/Linear Regression, Decision Tree, Random Forest, Gradient Boosting and KNN on a held-out test set (+ cross-validation). Classification: accuracy, precision, recall, F1, ROC AUC, confusion matrix. Regression: R², MAE, MSE, RMSE, predicted-vs-actual. Best model picked automatically |
| 5. Predict | Form-based prediction for a new record (with class probabilities and a per-feature "why this prediction" explanation), comparison across models, and batch prediction from a CSV |
| 6. Importance | Permutation feature importance on the test set (works for every model type), with a caveat that importance ≠ causation |

The task type (classification vs regression) is detected automatically from the target column and can be overridden.

## Run it

```bash
pip install -r requirements.txt
python run.py            # opens http://127.0.0.1:8000 (uses the next free port if 8000 is busy)
```

Two demo datasets are in `sample_data/` (also loadable with one click in the UI):
`customer_purchase.csv` (classification, with deliberate missing values, duplicates, an ID column and outliers) and
`sales_forecast.csv` (regression). Regenerate them with `python scripts/make_sample_data.py`.

## Project layout

```
backend/pipeline.py   all ML logic (profiling, preprocessing, EDA, training, importance, prediction)
backend/main.py       FastAPI REST API + serves the frontend
frontend/             single-page UI (plain HTML/CSS/JS, hand-drawn SVG charts, no build step)
sample_data/          demo CSVs
tests/                end-to-end API tests  (python -m pytest tests -q)
run.py                launcher
```

## API (interactive docs at `/docs`)

`POST /api/upload` · `POST /api/samples/{name}` · `POST /api/sessions/{id}/preprocess` · `GET …/eda` ·
`POST …/train` · `GET …/importance?model=` · `GET …/schema` · `POST …/predict` · `POST …/predict-csv` ·
`GET …/model` (download `.joblib`) · `GET …/clean.csv`

## Notes and limits

- Sessions live in server memory (the 25 most recent are kept); restarting the server clears them.
- Training uses at most 50,000 rows; uploads are limited to 50 MB.
- Models are evaluated on a held-out split and are trained on the training portion only.
- Feature importance explains what the *model* relies on, not what *causes* an outcome.
