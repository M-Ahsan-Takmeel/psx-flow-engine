"""Feature engineering for the PSX participant-flow models.

Takes the standardised ``(flows_df, prices_df)`` pair from :mod:`src.ingest`
and produces a modelling matrix at ``(date, sector, cohort)`` grain.

Timing convention
-----------------
NCCPL publishes flow data after the PSX close on day ``t``.  The earliest
executable entry is therefore the open of ``t+1``.  Forward targets are::

    fwd_ret_hd(t) = close(t + h) / open(t + 1) - 1

which means no day-``t`` price enters any forward target.  In particular
``fwd_ret_1d`` is the next session's open-to-close return.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import FORWARD_HORIZONS, PROCESSED_DATA_DIR, TURNOVER_ROLLING_WINDOW
from src.ingest import load_data

FEATURES_PATH = PROCESSED_DATA_DIR / "features.parquet"

TRADING_DAYS_PER_YEAR = 252
LOCK_DAY_THRESHOLD = 0.074
CSF_ROLLOVER_SESSIONS = 5
REALIZED_VOL_WINDOW = 10
MOMENTUM_WINDOW = 5

TARGET_COLUMNS = [f"fwd_ret_{horizon}d" for horizon in FORWARD_HORIZONS]
FEATURE_COLUMNS = [
    "flow_shock",
    "rolling_turnover_20d",
    "ret_lag_5d",
    "realized_vol_10d",
    "is_csf_rollover_week",
    "is_lock_day",
]
OUTPUT_COLUMNS = ["date", "sector", "cohort", *FEATURE_COLUMNS, *TARGET_COLUMNS]
REQUIRED_OUTPUT = [
    "flow_shock",
    "ret_lag_5d",
    "realized_vol_10d",
    *TARGET_COLUMNS,
]


def _csf_rollover_dates(dates: pd.Series) -> pd.DatetimeIndex:
    """Final five trading sessions of each calendar month."""
    calendar = pd.DatetimeIndex(pd.to_datetime(dates).drop_duplicates().sort_values())
    return calendar.to_series().groupby(calendar.to_period("M")).tail(CSF_ROLLOVER_SESSIONS).index


def compute_price_features(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute sector-level microstructure controls and forward targets."""
    required = {"date", "sector", "open", "close", "total_traded_value_pkr"}
    missing = required - set(prices.columns)
    if missing:
        raise ValueError(f"prices_df is missing columns: {sorted(missing)}")
    if prices.duplicated(["date", "sector"]).any():
        raise ValueError("prices_df has duplicate (date, sector) rows.")

    p = prices.copy()
    p["date"] = pd.to_datetime(p["date"])
    p = p.sort_values(["sector", "date"]).reset_index(drop=True)
    grouped = p.groupby("sector", sort=False, group_keys=False)

    p["daily_return"] = grouped["close"].pct_change()

    # Shifted rolling mean: day t uses only t-20 ... t-1 traded value.
    p["rolling_turnover_20d"] = grouped["total_traded_value_pkr"].transform(
        lambda s: s.rolling(TURNOVER_ROLLING_WINDOW, min_periods=TURNOVER_ROLLING_WINDOW)
        .mean()
        .shift(1)
    )

    p["ret_lag_5d"] = grouped["close"].transform(
        lambda s: s / s.shift(MOMENTUM_WINDOW) - 1.0
    )
    p["realized_vol_10d"] = grouped["daily_return"].transform(
        lambda s: s.rolling(REALIZED_VOL_WINDOW, min_periods=REALIZED_VOL_WINDOW).std(ddof=1)
        * np.sqrt(TRADING_DAYS_PER_YEAR)
    )

    p["is_lock_day"] = (p["daily_return"].abs() >= LOCK_DAY_THRESHOLD).astype("int8")
    p["is_csf_rollover_week"] = p["date"].isin(_csf_rollover_dates(p["date"])).astype("int8")

    # Zero-lookahead targets: enter at t+1 open, exit at t+h close.
    entry_open = grouped["open"].shift(-1)
    for horizon in FORWARD_HORIZONS:
        p[f"fwd_ret_{horizon}d"] = grouped["close"].shift(-horizon) / entry_open - 1.0

    return p


def build_feature_matrix(flows: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Merge cohort flows with sector features and forward targets.

    Rows without a complete feature set (warm-up windows) or a complete set of
    forward targets (the tail of the sample) are dropped, so the returned
    matrix is directly model-ready.
    """
    for column in ("date", "sector", "cohort", "net_pkr"):
        if column not in flows.columns:
            raise ValueError(f"flows_df is missing required column: {column}")

    price_features = compute_price_features(prices)
    merge_columns = [
        "date",
        "sector",
        "rolling_turnover_20d",
        "ret_lag_5d",
        "realized_vol_10d",
        "is_csf_rollover_week",
        "is_lock_day",
        *TARGET_COLUMNS,
    ]

    merged = flows.merge(
        price_features[merge_columns],
        on=["date", "sector"],
        how="left",
        validate="many_to_one",
    )
    merged["flow_shock"] = merged["net_pkr"] / merged["rolling_turnover_20d"].replace(0.0, np.nan)

    merged = merged.sort_values(["date", "sector", "cohort"]).reset_index(drop=True)
    merged = merged.dropna(subset=REQUIRED_OUTPUT).reset_index(drop=True)

    for column in ("is_csf_rollover_week", "is_lock_day"):
        merged[column] = merged[column].astype("int8")

    return merged[OUTPUT_COLUMNS]


def save_features(features: pd.DataFrame, path: Path | str = FEATURES_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(path, index=False)
    return path


def build_and_save_features(
    flows: pd.DataFrame | None = None,
    prices: pd.DataFrame | None = None,
    path: Path | str = FEATURES_PATH,
) -> pd.DataFrame:
    if flows is None or prices is None:
        flows, prices = load_data("demo")
    features = build_feature_matrix(flows, prices)
    save_features(features, path)
    return features


def _verify_forward_alignment(prices: pd.DataFrame, features: pd.DataFrame) -> None:
    """Index-inspection gate: fwd_ret_h must start at t+1 and never use day t."""
    sector = str(features["sector"].iloc[0])
    sector_prices = (
        prices[prices["sector"] == sector].sort_values("date").reset_index(drop=True)
    )
    position = 100
    if len(sector_prices) <= position + max(FORWARD_HORIZONS) + 1:
        position = max(20, len(sector_prices) - max(FORWARD_HORIZONS) - 2)
    date_t = sector_prices.loc[position, "date"]

    row = features[(features["sector"] == sector) & (features["date"] == date_t)].iloc[0]
    next_open = sector_prices.loc[position + 1, "open"]
    exit_close = sector_prices.loc[position + 5, "close"]
    expected = exit_close / next_open - 1.0

    print("\n--- lookahead index inspection ---")
    print(f"sector={sector}  signal date t={date_t.date()}")
    print(f"entry: open at t+1 = {next_open}")
    print(f"exit:  close at t+5 = {exit_close}")
    print(f"expected fwd_ret_5d = {expected:.6f} | stored = {row['fwd_ret_5d']:.6f}")
    print(f"day-t close ({sector_prices.loc[position, 'close']}) is not part of the target.")
    if not np.isclose(row["fwd_ret_5d"], expected):
        raise AssertionError("fwd_ret_5d does not match the t+1 open -> t+5 close convention.")


def main() -> None:
    flows, prices = load_data("demo")
    features = build_and_save_features(flows, prices)

    print(f"features: {features.shape} -> {FEATURES_PATH}")
    print(
        "date range: "
        f"{features['date'].min().date()} -> {features['date'].max().date()} "
        f"({features['date'].nunique()} sessions)"
    )
    print(f"rows: {len(features):,} = sessions x sectors x cohorts")
    print(f"NaNs in output: {int(features.isna().sum().sum())}")

    print("\n--- flow_shock summary ---")
    print(features["flow_shock"].describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]))

    print("\n--- target coverage ---")
    for column in TARGET_COLUMNS:
        print(f"{column:12s} mean={features[column].mean(): .5f}  std={features[column].std():.5f}")

    _verify_forward_alignment(prices, features)


if __name__ == "__main__":
    main()
