"""Feature engineering tests, including explicit lookahead checks."""

import numpy as np
import pandas as pd
import pytest

from src.config import FORWARD_HORIZONS
from src.features import (
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
    build_feature_matrix,
    save_features,
)
from src.mock_data import generate_mock_dataset

SECTOR = "Cement"
COHORT = "Mutual Funds"


@pytest.fixture(scope="module")
def dataset():
    flows, prices = generate_mock_dataset(n_days=60, start="2024-01-01")
    features = build_feature_matrix(flows, prices)
    return flows, prices, features


def _sector_prices(prices: pd.DataFrame) -> pd.DataFrame:
    return prices[prices["sector"] == SECTOR].sort_values("date").reset_index(drop=True)


def _row(features: pd.DataFrame, date: pd.Timestamp) -> pd.Series:
    return features[
        (features["sector"] == SECTOR)
        & (features["cohort"] == COHORT)
        & (features["date"] == date)
    ].iloc[0]


def test_output_schema_and_warmup(dataset):
    _, prices, features = dataset
    assert list(features.columns) == [
        "date",
        "sector",
        "cohort",
        "flow_shock",
        "rolling_turnover_20d",
        "ret_lag_5d",
        "realized_vol_10d",
        "is_csf_rollover_week",
        "is_lock_day",
        *TARGET_COLUMNS,
    ]
    dates = pd.DatetimeIndex(sorted(prices["date"].unique()))
    # 20-day turnover warm-up at the front, 10-day target tail at the back.
    assert features["date"].min() == dates[20]
    assert features["date"].max() == dates[-11]
    assert features["date"].nunique() == len(dates) - 30
    assert len(features) == (len(dates) - 30) * 7 * 11
    assert not features[FEATURE_COLUMNS + TARGET_COLUMNS].isna().any().any()


def test_flow_shock_uses_only_prior_turnover(dataset):
    flows, prices, features = dataset
    p = _sector_prices(prices)
    t = 25
    date = p.loc[t, "date"]
    row = _row(features, date)

    expected_turnover = p.loc[t - 20 : t - 1, "total_traded_value_pkr"].mean()
    assert np.isclose(row["rolling_turnover_20d"], expected_turnover)

    net = flows.loc[
        (flows["date"] == date) & (flows["sector"] == SECTOR) & (flows["cohort"] == COHORT),
        "net_pkr",
    ].item()
    assert np.isclose(row["flow_shock"], net / expected_turnover)

    # Changing day-t traded value must not change day-t turnover.
    mutated = prices.copy()
    mutated.loc[mutated["date"] == date, "total_traded_value_pkr"] *= 5.0
    mutated_features = build_feature_matrix(flows, mutated)
    assert np.isclose(
        _row(mutated_features, date)["rolling_turnover_20d"], expected_turnover
    )


def test_momentum_and_volatility_controls(dataset):
    _, prices, features = dataset
    p = _sector_prices(prices)
    t = 30
    date = p.loc[t, "date"]
    row = _row(features, date)

    expected_momentum = p.loc[t, "close"] / p.loc[t - 5, "close"] - 1.0
    assert np.isclose(row["ret_lag_5d"], expected_momentum)

    daily_returns = p["close"].pct_change()
    expected_vol = daily_returns.iloc[t - 9 : t + 1].std(ddof=1) * np.sqrt(252)
    assert np.isclose(row["realized_vol_10d"], expected_vol)


def test_csf_and_lock_flags(dataset):
    _, prices, features = dataset
    dates = pd.DatetimeIndex(sorted(prices["date"].unique()))
    csf_dates = dates.to_series().groupby(dates.to_period("M")).tail(5).index
    feature_dates = pd.DatetimeIndex(features["date"].unique())

    flagged_csf = pd.DatetimeIndex(
        features.loc[features["is_csf_rollover_week"] == 1, "date"].unique()
    )
    assert set(flagged_csf) == set(feature_dates.intersection(csf_dates))

    p = prices.sort_values(["sector", "date"]).copy()
    p["ret"] = p.groupby("sector")["close"].pct_change()
    lock_dates = pd.DatetimeIndex(p.loc[p["ret"].abs() >= 0.074, "date"])
    flagged_lock = pd.DatetimeIndex(
        features.loc[features["is_lock_day"] == 1, "date"].unique()
    )
    assert set(flagged_lock) == set(feature_dates.intersection(lock_dates))
    assert len(flagged_lock) > 0


def test_forward_targets_start_at_next_open(dataset):
    _, prices, features = dataset
    p = _sector_prices(prices)
    t = 30
    date = p.loc[t, "date"]
    row = _row(features, date)

    for horizon in FORWARD_HORIZONS:
        expected = p.loc[t + horizon, "close"] / p.loc[t + 1, "open"] - 1.0
        assert np.isclose(row[f"fwd_ret_{horizon}d"], expected)

    # Every cohort shares the same sector target.
    same_day = features[(features["sector"] == SECTOR) & (features["date"] == date)]
    assert same_day["fwd_ret_5d"].nunique() == 1


def test_fwd_return_never_uses_day_t_prices(dataset):
    flows, prices, features = dataset
    p = _sector_prices(prices)
    t = 30
    date = p.loc[t, "date"]
    baseline = _row(features, date)[["fwd_ret_1d", "fwd_ret_5d"]]

    mutated = prices.copy()
    day_t = (mutated["sector"] == SECTOR) & (mutated["date"] == date)
    mutated.loc[day_t, ["open", "high", "low", "close"]] *= 1.37

    after = _row(build_feature_matrix(flows, mutated), date)
    assert np.isclose(after["fwd_ret_1d"], baseline["fwd_ret_1d"])
    assert np.isclose(after["fwd_ret_5d"], baseline["fwd_ret_5d"])

    # The 5-day target starts at t+1 close, not at t close.
    expected_untouched = p.loc[t + 5, "close"] / p.loc[t + 1, "open"] - 1.0
    assert np.isclose(after["fwd_ret_5d"], expected_untouched)


def test_save_features_round_trip(dataset, tmp_path):
    _, _, features = dataset
    path = save_features(features, tmp_path / "features.parquet")
    loaded = pd.read_parquet(path)
    assert loaded.shape == features.shape
    assert list(loaded.columns) == list(features.columns)
    assert loaded["is_lock_day"].dtype == "int8"
