"""UTC price normalization and cutoff-aware features for the day-ahead model.

Shared by train.py and the prediction service. Each forecast uses only a
complete seven-day historical window ending 48 hours before the prior-day
10:00 UTC forecast cutoff (configurable cutoff hour).
"""

import numpy as np
import pandas as pd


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


def build_quarter_hour_series(df: pd.DataFrame) -> pd.DataFrame:
    """Convert PT60M prices to quarters; prefer native PT15M and latest revision.

    Returns a continuous 15-minute UTC index with a `price` column. Missing
    timestamps remain NaN rather than being filled with invented prices.
    """
    required = {"timestamp_utc", "resolution", "price"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    source = df.loc[df["resolution"].isin(["PT15M", "PT60M"])].copy()
    if source.empty:
        raise ValueError("No PT15M or PT60M price records found")

    source["timestamp_utc"] = pd.to_datetime(source["timestamp_utc"], utc=True)
    source["price"] = pd.to_numeric(source["price"], errors="coerce")
    source = source.dropna(subset=["timestamp_utc"])
    if source.empty:
        raise ValueError("No valid timestamps found")

    source["original_resolution"] = source["resolution"]
    native = source.loc[source["resolution"].eq("PT15M")].copy()
    hourly = source.loc[source["resolution"].eq("PT60M")].copy()

    expanded = hourly.loc[hourly.index.repeat(4)].copy()
    expanded["timestamp_utc"] = (
        expanded["timestamp_utc"].reset_index(drop=True)
        + pd.to_timedelta(np.tile([0, 15, 30, 45], len(hourly)), unit="min")
    ).to_numpy()
    expanded["resolution"] = "PT15M"

    combined = pd.concat(
        [part for part in (native, expanded) if not part.empty], ignore_index=True
    )
    combined["resolution_priority"] = combined["original_resolution"].map(
        {"PT15M": 0, "PT60M": 1}
    )
    if "revision_number" in combined.columns:
        combined["revision_sort"] = pd.to_numeric(
            combined["revision_number"], errors="coerce"
        ).fillna(0)
    else:
        combined["revision_sort"] = 0

    combined = combined.sort_values(
        ["timestamp_utc", "resolution_priority", "revision_sort"],
        ascending=[True, True, False],
        kind="stable",
    )
    unique = combined.drop_duplicates("timestamp_utc", keep="first")
    prices = (
        unique[["timestamp_utc", "price"]]
        .sort_values("timestamp_utc")
        .set_index("timestamp_utc")
        .asfreq("15min")
    )
    prices.index.name = "timestamp_utc"
    if not prices.index.is_unique or prices.index.tz is None:
        raise ValueError("Expected a unique, timezone-aware price index")
    return prices


def make_day_features(
    prices: pd.DataFrame, target_date, cutoff_hour: int = 10
) -> pd.DataFrame:
    """Create 96 UTC quarter-hour feature rows for one future delivery day.

    The price history is a complete 7-day window ending 48 hours before the
    previous day's cutoff. This buffer is an assumption, not proof of
    historical price publication times.
    """
    if not isinstance(cutoff_hour, int) or not 0 <= cutoff_hour <= 23:
        raise ValueError("cutoff_hour must be an integer from 0 to 23")
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise TypeError("prices must have a DatetimeIndex")
    if prices.index.tz is None:
        raise ValueError("prices index must be timezone-aware")
    if not prices.index.is_unique:
        raise ValueError("prices index must contain unique timestamps")
    if "price" not in prices.columns:
        raise KeyError("prices must contain a 'price' column")

    day = pd.Timestamp(target_date)
    day = day.tz_localize("UTC") if day.tzinfo is None else day.tz_convert("UTC")
    day = day.normalize()

    cutoff = day - pd.Timedelta(days=1) + pd.Timedelta(hours=cutoff_hour)
    history_end = cutoff - pd.Timedelta(hours=48)
    history_start = history_end - pd.Timedelta(days=7)

    utc_prices = prices.sort_index().copy()
    utc_prices.index = utc_prices.index.tz_convert("UTC")
    history = utc_prices.loc[
        (utc_prices.index >= history_start) & (utc_prices.index < history_end),
        "price",
    ]
    expected = pd.date_range(history_start, periods=7 * 96, freq="15min", tz="UTC")
    if not history.index.equals(expected) or history.isna().any():
        raise ValueError(f"Missing historical prices for {day.date()}")

    delivery = pd.date_range(day, periods=96, freq="15min", tz="UTC")
    features = pd.DataFrame(index=delivery)
    features.index.name = "timestamp_utc"
    features["hour_ending"] = delivery.hour + 1
    features["quarter"] = delivery.minute // 15 + 1
    features["day_of_week"] = delivery.dayofweek
    features["month"] = delivery.month
    features["is_weekend"] = (delivery.dayofweek >= 5).astype(int)
    features["historical_mean"] = history.mean()
    features["historical_std"] = history.std()
    features["historical_min"] = history.min()
    features["historical_max"] = history.max()
    return features[DAY_FEATURES]
