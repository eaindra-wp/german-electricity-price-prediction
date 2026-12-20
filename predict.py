"""Predict German day-ahead high-price events for one UTC delivery day.

Example:
    uv run python predict.py --date 2025-06-15

Requires features.py, a trained model, and the raw price parquet file.
Historical predictions are retrospective demonstrations, not live forecasts.
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from features import DAY_FEATURES, build_quarter_hour_series, make_day_features

DEFAULT_DATA_PATH = Path("data/germany_prices.parquet")
DEFAULT_MODEL_PATH = Path("models/day_ahead_high_price_model.joblib")
DEFAULT_OUTPUT_DIR = Path("predictions")


def parse_utc_day(value: str) -> pd.Timestamp:
    """Require an explicit UTC calendar date, YYYY-MM-DD."""
    try:
        day = pd.Timestamp(value)
    except (ValueError, TypeError) as exc:
        raise ValueError("--date must be a valid YYYY-MM-DD date") from exc
    if day.tzinfo is not None or day.strftime("%Y-%m-%d") != value:
        raise ValueError("--date must be exactly YYYY-MM-DD (UTC)")
    return day.tz_localize("UTC")


def load_prices(path: Path) -> pd.DataFrame:
    """Read raw records and normalize to one 15-minute UTC price series."""
    if not path.is_file():
        raise FileNotFoundError(f"Price data not found: {path}")
    raw = pd.read_parquet(path)
    prices = build_quarter_hour_series(raw)
    if prices.empty:
        raise ValueError("No usable historical prices")
    return prices


def load_artifact(path: Path) -> dict:
    """Load a trusted model artifact saved by train.py."""
    if not path.is_file():
        raise FileNotFoundError(f"Trained model not found: {path}. Run train.py first.")
    # joblib/pickle files can execute code: only load artifacts you trust.
    artifact = joblib.load(path)
    required = {
        "model", "features", "probability_cutoff", "forecast_cutoff_hour_utc",
        "historical_buffer_hours", "historical_window_days",
        "price_threshold_eur_mwh",
    }
    missing = required.difference(artifact)
    if missing:
        raise ValueError(f"Model artifact missing metadata: {sorted(missing)}")
    if list(artifact["features"]) != DAY_FEATURES:
        raise ValueError("Model feature list differs from features.py; retrain the model")
    # make_day_features currently uses exactly a 48h buffer and 7d window.
    if (artifact["historical_buffer_hours"] != 48 or
            artifact["historical_window_days"] != 7):
        raise ValueError("Model history configuration differs from features.py")
    threshold = float(artifact["probability_cutoff"])
    if not 0 <= threshold <= 1:
        raise ValueError("Invalid saved probability cutoff")
    return artifact


def predict_day(prices: pd.DataFrame, target_date, artifact: dict) -> pd.DataFrame:
    """Return 96 probabilities and classifications for one UTC delivery day.

    Price features are constructed only from the complete historical window
    defined in features.py. No target-day prices are used as features.
    """
    features = make_day_features(
        prices,
        target_date,
        cutoff_hour=int(artifact["forecast_cutoff_hour_utc"]),
    )
    if list(features.columns) != list(artifact["features"]):
        raise ValueError("Prediction features do not match training features")
    probabilities = np.asarray(
        artifact["model"].predict_proba(features[artifact["features"]])[:, 1],
        dtype=float,
    )
    if len(probabilities) != 96 or not np.isfinite(probabilities).all():
        raise ValueError("Model did not produce 96 finite probabilities")
    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Model returned probabilities outside [0, 1]")

    result = pd.DataFrame(
        {
            "high_price_probability": probabilities,
            "is_high_price": probabilities >= float(artifact["probability_cutoff"]),
        },
        index=features.index,
    )
    result.index.name = "timestamp_utc"
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", required=True, help="UTC delivery date, YYYY-MM-DD")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output", type=Path, default=None, help="Output CSV path")
    args = parser.parse_args()

    try:
        day = parse_utc_day(args.date)
        artifact = load_artifact(args.model)
        prices = load_prices(args.data)
        predictions = predict_day(prices, day, artifact)
        output = args.output or (DEFAULT_OUTPUT_DIR / f"predictions_{args.date}.csv")
        output.parent.mkdir(parents=True, exist_ok=True)
        predictions.to_csv(output)
    except (ValueError, TypeError, KeyError, FileNotFoundError) as exc:
        parser.exit(status=1, message=f"Prediction failed: {exc}\n")

    print(f"Delivery date (UTC): {args.date}")
    print(f"Price threshold: EUR {artifact['price_threshold_eur_mwh']:g}/MWh")
    print(f"Probability cutoff: {artifact['probability_cutoff']:.3f}")
    print(f"Predicted intervals: {len(predictions)}")
    print(f"Predicted high-price intervals: {int(predictions['is_high_price'].sum())}")
    print(f"Saved CSV: {output}")
    print(predictions.head().to_string())


if __name__ == "__main__":
    main()
