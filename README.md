# German Electricity High-Price Prediction

Machine Learning Zoomcamp 2026 — Capstone Project 1. Predicts whether German/Luxembourg day-ahead electricity prices exceed **€150/MWh** for each of the **96 quarter-hour intervals** in a UTC day.

## Data and approach

- **Data:** ENTSO-E `DE_LU` prices (2022–2025), sourced from [hsilvosa/entsoe-day-ahead](https://huggingface.co/datasets/hsilvosa/entsoe-day-ahead). Run `uv run python download_data.py` to download and save `data/germany_prices.parquet`.
- **Preprocessing:** Convert hourly prices to 15-minute intervals, prefer native 15-minute observations, and use UTC throughout.
- **Features:** UTC calendar features plus historical price mean, standard deviation, minimum and maximum. Historical features use a seven-day window ending 48 hours before the previous day's **10:00 UTC** forecast cutoff.
- **Models & Tuning:** Hyperparameter-tuned Logistic Regression (`C`), Random Forest (`max_depth`, `min_samples_leaf`), and Histogram Gradient Boosting (`learning_rate`, `max_iter`, `max_leaf_nodes`).
- **Split:** Train 2022–2023; validate 2024; test 2025. Select the best model by validation Average Precision, then tune the classification threshold on validation F1.

## Run locally

From the project root, with Python 3.12+ and [uv](https://docs.astral.sh/uv/) installed:

```bash
uv sync
uv run python download_data.py
uv run python train.py
uv run python predict.py --date 2025-06-15
uv run uvicorn app:app --host 0.0.0.0 --port 8000
```

The model is saved to `models/day_ahead_high_price_model.joblib`. Command-line predictions are saved under `predictions/`.

## Run with Docker

Ensure `data/germany_prices.parquet` and `models/day_ahead_high_price_model.joblib` exist locally (by running `download_data.py` and `train.py` if needed), then build and run the container:

```bash
docker build -t german-electricity-high-price .
docker run -p 8000:8000 german-electricity-high-price
```

Test the API at <http://127.0.0.1:8000/docs>, or run:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"target_date":"2025-06-15"}'
```

Expected output: **96 timestamped probabilities and high-price classifications**.

## Live deployment (Render)

- **API base URL:** <https://german-electricity-price-prediction.onrender.com>
- **Swagger UI:** <https://german-electricity-price-prediction.onrender.com/docs>
- **Health check:** <https://german-electricity-price-prediction.onrender.com/health>

```bash
curl -X POST https://german-electricity-price-prediction.onrender.com/predict \
  -H 'Content-Type: application/json' \
  -d '{"target_date":"2025-06-15"}'
```

> Note: Hosted on Render's free tier, so the first request after 15 minutes of inactivity may take ~30–60 seconds while the container wakes up.

## Results

Training generated **129,216 labeled intervals** across **1,346 eligible UTC days** (103 days skipped for historical inputs, 12 for missing targets).

| Split | Intervals | High-price rate |
| --- | ---: | ---: |
| Train (2022–2023) | 64,032 | 42.41% |
| Validation (2024) | 31,776 | 4.92% |
| Test (2025) | 33,408 | 9.11% |

**Validation model comparison (best tuned configuration per family):**

| Model | Best parameters | Average Precision | ROC-AUC |
| --- | --- | ---: | ---: |
| Histogram Gradient Boosting | `learning_rate=0.05, max_iter=150, max_leaf_nodes=31` | **0.2573** | **0.9008** |
| Random Forest | `max_depth=None, min_samples_leaf=10` | 0.2124 | 0.8556 |
| Logistic Regression | `C=0.01` | 0.0717 | 0.6658 |

The validation random-ranking Average Precision baseline is **0.0492**. Histogram Gradient Boosting was selected, with a **0.375 probability threshold** tuned on validation data.

**2025 held-out test performance:**

| Metric | Result |
| --- | ---: |
| Average Precision | **0.3041** |
| ROC-AUC | 0.8409 |
| Precision | 0.3073 |
| Recall | 0.4384 |
| F1 | 0.3613 |

Confusion matrix: **TN 27,358; FP 3,007; FN 1,709; TP 1,334**. The large change in event rates across years is an important limitation when interpreting results.

## Limitations

This is a **historical demonstration**, not a live forecasting service. It does not automatically download new prices. The 48-hour buffer is a conservative assumption, not verified publication-time evidence. UTC delivery days differ from German market-local delivery days.
