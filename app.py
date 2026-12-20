from contextlib import asynccontextmanager
from datetime import date
import gc
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from features import build_quarter_hour_series
from predict import load_artifact, predict_day


DATA_PATH = Path("data/germany_prices.parquet")
MODEL_PATH = Path("models/day_ahead_high_price_model.joblib")
PARQUET_COLUMNS = ("timestamp_utc", "price", "resolution", "revision_number")


def _load_resources(target_app: FastAPI) -> tuple[pd.DataFrame, dict]:
    """Load and cache historical prices and the trained model artifact."""
    prices = getattr(target_app.state, "prices", None)
    artifact = getattr(target_app.state, "artifact", None)

    if prices is None:
        if not DATA_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail="Historical price dataset not found",
            )
        available = set(pq.read_schema(DATA_PATH).names)
        cols = [c for c in PARQUET_COLUMNS if c in available]
        raw = pd.read_parquet(DATA_PATH, columns=cols)
        prices = build_quarter_hour_series(raw)
        del raw
        gc.collect()
        target_app.state.prices = prices

    if artifact is None:
        if not MODEL_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail="Trained model artifact not found",
            )
        artifact = load_artifact(MODEL_PATH)
        target_app.state.artifact = artifact

    return prices, artifact


@asynccontextmanager
async def lifespan(target_app: FastAPI):
    if DATA_PATH.exists() and MODEL_PATH.exists():
        _load_resources(target_app)
    yield


app = FastAPI(
    title="German Electricity High-Price Prediction API",
    description="Predicts electricity prices exceeding €150/MWh",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictionRequest(BaseModel):
    target_date: date = Field(
        default=date(2025, 6, 15),
        description="UTC delivery date within the 2022–2025 historical dataset (YYYY-MM-DD).",
        examples=["2025-06-15"],
    )


@app.get("/")
def home():
    return {
        "message": "Electricity Price Prediction API",
        "status": "running",
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(request: PredictionRequest):
    prices, artifact = _load_resources(app)

    try:
        # Generate 96 quarter-hour predictions
        results = predict_day(
            prices,
            request.target_date.isoformat(),
            artifact,
        )

        if len(results) != 96:
            raise ValueError(
                f"Expected 96 predictions, got {len(results)}"
            )

        predictions = [
            {
                "timestamp_utc": timestamp.isoformat(),
                "high_price_probability": float(
                    row["high_price_probability"]
                ),
                "is_high_price": bool(row["is_high_price"]),
            }
            for timestamp, row in results.iterrows()
        ]

        return {
            "target_date": request.target_date.isoformat(),
            "threshold_eur_mwh": 150,
            "total_predictions": len(predictions),
            "predictions": predictions,
        }

    except (ValueError, KeyError) as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc