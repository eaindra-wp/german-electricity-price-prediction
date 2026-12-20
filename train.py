"""Train the German day-ahead high-price classifier.

Run from the project root: uv run python train.py
Requires features.py with build_quarter_hour_series and make_day_features.
"""

from pathlib import Path
import logging

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import build_quarter_hour_series, make_day_features


DATA_PATH = Path("data/germany_prices.parquet")
MODEL_PATH = Path("models/day_ahead_high_price_model.joblib")
PRICE_THRESHOLD = 150.0
FORECAST_CUTOFF_HOUR_UTC = 10
HISTORICAL_BUFFER_HOURS = 48
HISTORICAL_WINDOW_DAYS = 7
RANDOM_STATE = 42

DAY_FEATURES = [
    "hour_ending",
    "quarter",
    "day_of_week",
    "month",
    "is_weekend",
    "historical_mean",
    "historical_std",
    "historical_min",
    "historical_max",
]

logger = logging.getLogger(__name__)


def load_prices(path: Path) -> pd.DataFrame:
    """Load raw records and regularize to a UTC 15-minute price series."""
    if not path.is_file():
        raise FileNotFoundError(f"Data file not found: {path.resolve()}")

    raw = pd.read_parquet(path)
    required = {"timestamp_utc", "price", "resolution"}
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"Raw data is missing columns: {sorted(missing)}")

    raw["timestamp_utc"] = pd.to_datetime(raw["timestamp_utc"], utc=True)
    raw["price"] = pd.to_numeric(raw["price"], errors="coerce")
    prices = build_quarter_hour_series(raw)
    if prices.empty or not isinstance(prices.index, pd.DatetimeIndex):
        raise ValueError("Normalization produced no valid timestamped prices")
    if prices.index.tz is None:
        raise ValueError("Normalized price index must be timezone-aware UTC")
    return prices


def build_daily_dataset(
    prices: pd.DataFrame,
    first_day: str = "2022-01-01",
    last_day: str = "2025-12-31",
) -> pd.DataFrame:
    """Create labeled UTC quarter-hour rows using pre-cutoff features only.

    Skip whole delivery days if their historical input window or target prices
    are incomplete. Actual target prices are used only to create labels.
    """
    frames = []
    skipped_history = 0
    skipped_targets = 0

    for day in pd.date_range(first_day, last_day, freq="D", tz="UTC"):
        try:
            features = make_day_features(
                prices, day, cutoff_hour=FORECAST_CUTOFF_HOUR_UTC
            )
        except ValueError:
            skipped_history += 1
            continue

        target_prices = prices["price"].reindex(features.index)
        if target_prices.isna().any():
            skipped_targets += 1
            continue

        features = features.copy()
        features["is_high_price"] = (target_prices > PRICE_THRESHOLD).astype(int)
        frames.append(features)

    if not frames:
        raise ValueError("No eligible days: check the date range and input data")

    dataset = pd.concat(frames).sort_index()
    if not dataset.index.is_unique:
        raise ValueError("Duplicate delivery timestamps in training dataset")
    if dataset[DAY_FEATURES + ["is_high_price"]].isna().any().any():
        raise ValueError("Missing features or labels remain in training dataset")

    logger.info(
        "Eligible days: %d | skipped history: %d | skipped targets: %d | rows: %d",
        len(frames), skipped_history, skipped_targets, len(dataset),
    )
    return dataset


def split_dataset(dataset: pd.DataFrame):
    """Split chronologically without shuffling or mixing UTC delivery days."""
    splits = {
        "train": dataset.loc["2022":"2023"],
        "validation": dataset.loc["2024"],
        "test": dataset.loc["2025"],
    }
    for name, part in splits.items():
        if part.empty or part["is_high_price"].nunique() != 2:
            raise ValueError(f"{name} split is empty or lacks both target classes")
        logger.info(
            "%s: %d intervals; positive rate %.2f%%",
            name, len(part), 100 * part["is_high_price"].mean(),
        )
    return splits


def make_candidate_models() -> list[tuple[str, str, object]]:
    """Return (model_family, param_label, estimator) candidates for tuning."""
    candidates = []

    for c_val in (0.01, 0.1, 1.0, 10.0):
        candidates.append((
            "Logistic Regression",
            f"C={c_val}",
            make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=c_val,
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ))

    for max_depth, min_samples_leaf in ((10, 10), (15, 10), (None, 10), (15, 25)):
        candidates.append((
            "Random Forest",
            f"max_depth={max_depth}, min_samples_leaf={min_samples_leaf}",
            RandomForestClassifier(
                n_estimators=200,
                max_depth=max_depth,
                min_samples_leaf=min_samples_leaf,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ))

    for lr, max_iter, max_leaf_nodes in (
        (0.05, 150, 31),
        (0.05, 250, 31),
        (0.1, 150, 31),
        (0.05, 150, 63),
    ):
        candidates.append((
            "Histogram Gradient Boosting",
            f"learning_rate={lr}, max_iter={max_iter}, max_leaf_nodes={max_leaf_nodes}",
            HistGradientBoostingClassifier(
                learning_rate=lr,
                max_iter=max_iter,
                max_leaf_nodes=max_leaf_nodes,
                random_state=RANDOM_STATE,
            ),
        ))

    return candidates


def select_model(train: pd.DataFrame, validation: pd.DataFrame):
    X_train, y_train = train[DAY_FEATURES], train["is_high_price"]
    X_val, y_val = validation[DAY_FEATURES], validation["is_high_price"]

    best_per_family = {}
    all_results = []
    for family, params, model in make_candidate_models():
        logger.info("Training %s (%s)", family, params)
        model.fit(X_train, y_train)
        probabilities = model.predict_proba(X_val)[:, 1]
        ap = average_precision_score(y_val, probabilities)
        auc = roc_auc_score(y_val, probabilities)
        all_results.append({
            "model": family,
            "params": params,
            "validation_AP": ap,
            "validation_ROC_AUC": auc,
        })
        if family not in best_per_family or ap > best_per_family[family]["validation_AP"]:
            best_per_family[family] = {
                "model": family,
                "params": params,
                "validation_AP": ap,
                "validation_ROC_AUC": auc,
                "estimator": model,
            }

    tuning_df = pd.DataFrame(all_results).sort_values(
        "validation_AP", ascending=False
    ).reset_index(drop=True)
    print("\nHyperparameter tuning results (validation):\n", tuning_df.to_string(index=False))

    comparison = pd.DataFrame([
        {k: v for k, v in entry.items() if k != "estimator"}
        for entry in best_per_family.values()
    ]).sort_values("validation_AP", ascending=False).reset_index(drop=True)
    print("\nBest per model family (validation):\n", comparison.to_string(index=False))
    print(f"Validation random-ranking AP baseline: {y_val.mean():.4f}")

    best_name = comparison.loc[0, "model"]
    best_model = best_per_family[best_name]["estimator"]
    val_probabilities = best_model.predict_proba(X_val)[:, 1]

    # Tune classification threshold on validation only, not on test.
    thresholds = np.arange(0.05, 0.951, 0.025)
    scores = [
        f1_score(y_val, val_probabilities >= threshold, zero_division=0)
        for threshold in thresholds
    ]
    best_threshold = float(thresholds[int(np.argmax(scores))])
    logger.info("Selected %s with probability threshold %.3f", best_name, best_threshold)
    return best_name, best_model, best_threshold


def evaluate_test(model, threshold: float, test: pd.DataFrame) -> None:
    """Evaluate the untouched 2025 test split once after selection."""
    actual = test["is_high_price"]
    probabilities = model.predict_proba(test[DAY_FEATURES])[:, 1]
    predicted = (probabilities >= threshold).astype(int)
    print("\n2025 held-out test results:")
    print(f"Average Precision: {average_precision_score(actual, probabilities):.4f}")
    print(f"ROC-AUC:           {roc_auc_score(actual, probabilities):.4f}")
    print(f"Precision:         {precision_score(actual, predicted, zero_division=0):.4f}")
    print(f"Recall:            {recall_score(actual, predicted, zero_division=0):.4f}")
    print(f"F1:                {f1_score(actual, predicted, zero_division=0):.4f}")
    print("Confusion matrix [[TN, FP], [FN, TP]]:")
    print(confusion_matrix(actual, predicted, labels=[0, 1]))


def save_model(model, name: str, threshold: float, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "model": model,
        "model_name": name,
        "features": DAY_FEATURES,
        "probability_cutoff": threshold,
        "price_threshold_eur_mwh": PRICE_THRESHOLD,
        "forecast_cutoff_hour_utc": FORECAST_CUTOFF_HOUR_UTC,
        "historical_buffer_hours": HISTORICAL_BUFFER_HOURS,
        "historical_window_days": HISTORICAL_WINDOW_DAYS,
    }
    joblib.dump(artifact, path)
    logger.info("Saved model: %s", path.resolve())


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s"
    )

    prices = load_prices(DATA_PATH)
    dataset = build_daily_dataset(prices)
    splits = split_dataset(dataset)

    name, model, threshold = select_model(
        splits["train"],
        splits["validation"]
    )

    evaluate_test(model, threshold, splits["test"])
    save_model(model, name, threshold, MODEL_PATH)


if __name__ == "__main__":
    main()