"""Economic and accounting invariants of the synthetic data generator."""

import numpy as np
import pandas as pd
import pytest

from src.config import COHORTS, TARGET_SECTORS
from src.mock_data import CIRCUIT_THRESHOLD, generate_mock_dataset


@pytest.fixture(scope="module")
def dataset():
    return generate_mock_dataset()


@pytest.fixture(scope="module")
def merged(dataset):
    flows, prices = dataset
    p = prices.sort_values(["sector", "date"]).copy()
    p["ret"] = p.groupby("sector")["close"].pct_change()
    p["abs_ret"] = p["ret"].abs()
    p["vol10"] = p.groupby("sector")["ret"].transform(lambda s: s.rolling(10, min_periods=5).std())
    p["fwd5"] = p.groupby("sector")["close"].transform(lambda s: s.shift(-5) / s - 1.0)

    value = p.set_index(["date", "sector"])["total_traded_value_pkr"]
    m = flows.merge(
        p[["date", "sector", "ret", "abs_ret", "vol10", "fwd5"]],
        on=["date", "sector"],
        how="left",
    )
    m["value"] = m.set_index(["date", "sector"]).index.map(value).to_numpy()
    m["flow_frac"] = m["net_pkr"] / m["value"]
    m["gross_frac"] = (m["buy_pkr"] + m["sell_pkr"]) / m["value"]

    dates = pd.DatetimeIndex(sorted(p["date"].unique()))
    last_five = dates.to_series().groupby(dates.to_period("M")).tail(5).index
    m["month_end"] = m["date"].isin(last_five)
    return m


def test_shapes_and_coverage(dataset):
    flows, prices = dataset
    assert prices.shape == (750 * 7, 8)
    assert flows.shape == (750 * 7 * 11, 6)
    assert prices["date"].nunique() == 750
    assert set(prices["sector"]) == set(TARGET_SECTORS)
    assert set(flows["cohort"]) == set(COHORTS)
    assert len(flows) // flows["date"].nunique() == 7 * 11


def test_daily_net_flows_are_zero_sum(dataset):
    flows, _ = dataset
    sums = flows.groupby(["date", "sector"])["net_pkr"].sum()
    assert len(sums) == 750 * 7
    assert (sums.abs() < 1e-6).all()
    assert sums.abs().max() == 0.0


def test_buy_sell_identity_and_signs(dataset):
    flows, _ = dataset
    assert (flows["buy_pkr"] >= 0).all()
    assert (flows["sell_pkr"] >= 0).all()
    assert np.allclose(flows["net_pkr"], flows["buy_pkr"] - flows["sell_pkr"], atol=0.0, rtol=0.0)


def test_ohlcv_sanity(dataset):
    _, prices = dataset
    assert (prices["close"] > 0).all()
    assert (prices["volume"] > 0).all()
    assert (prices["total_traded_value_pkr"] > 0).all()
    assert (prices["high"] >= prices[["open", "close"]].max(axis=1)).all()
    assert (prices["low"] <= prices[["open", "close"]].min(axis=1)).all()
    assert (prices["high"] >= prices["low"]).all()


def test_circuit_breaker_lock_days(dataset):
    _, prices = dataset
    p = prices.sort_values(["sector", "date"]).copy()
    p["ret"] = p.groupby("sector")["close"].pct_change()
    locks = p[p["ret"].abs() >= CIRCUIT_THRESHOLD]

    assert 10 <= len(locks) < 150
    assert (locks["open"] == locks["close"]).all()
    assert (locks["high"] == locks["low"]).all()

    normal = p[p["ret"].abs() < CIRCUIT_THRESHOLD]
    assert normal["ret"].abs().max() < 0.074


def test_month_end_csf_churn_spike(merged):
    for cohort, minimum_ratio in (("Broker Proprietary", 1.5), ("Banks / DFIs", 1.3)):
        sub = merged[merged["cohort"] == cohort]
        month_end = sub.loc[sub["month_end"], "gross_frac"].mean()
        other = sub.loc[~sub["month_end"], "gross_frac"].mean()
        assert month_end / other > minimum_ratio, (cohort, month_end, other)


def test_institutions_buy_before_markups(merged):
    inst = merged[merged["cohort"].isin(["Mutual Funds", "Foreign Corporates"])]
    grouped = inst.groupby(["date", "sector"], as_index=False).agg(
        flow_frac=("flow_frac", "sum"), fwd5=("fwd5", "first")
    )
    correlation = grouped["flow_frac"].corr(grouped["fwd5"])
    assert correlation > 0.04, correlation


def test_individuals_chase_high_volatility(merged):
    ind = merged[merged["cohort"] == "Individuals"]
    correlation = ind["flow_frac"].corr(ind["abs_ret"])
    assert correlation > 0.05, correlation

    cutoff = ind["abs_ret"].quantile(0.80)
    high_vol_flow = ind.loc[ind["abs_ret"] > cutoff, "flow_frac"].mean()
    normal_flow = ind.loc[ind["abs_ret"] <= cutoff, "flow_frac"].mean()
    assert high_vol_flow > 1.5 * normal_flow, (high_vol_flow, normal_flow)
