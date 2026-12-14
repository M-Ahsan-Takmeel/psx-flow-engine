"""End-to-end invariants for the PSX flow pipeline."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from src.config import (
    COHORTS,
    DISPLAY_COHORTS,
    REFERENCE_COHORT,
    REGRESSION_COHORTS,
    TARGET_SECTORS,
)
from src.features import build_feature_matrix
from src.ingest import load_data
from src.mock_data import generate_mock_dataset
from src.models import fit_sector_hmm
from src.visualize import plot_linkedin_heatmap


@pytest.fixture(scope="module")
def demo_data():
    flows, prices = generate_mock_dataset(n_days=320, start="2024-01-01")
    features = build_feature_matrix(flows, prices)
    return flows, prices, features


def _equity_rows(date: pd.Timestamp) -> list[dict]:
    rows = []
    for index, cohort in enumerate(COHORTS):
        net = 1_000.0 if index == 0 else (-1_000.0 if index == len(COHORTS) - 1 else 0.0)
        rows.append(
            {
                "Trade Date": date.strftime("%d-%m-%Y"),
                "Sector": "Commercial Banks",
                "Client Category": cohort,
                "Market Type": "Equity",
                "Buy Value (PKR)": 5_000.0 + max(net, 0.0),
                "Sell Value (PKR)": 5_000.0 + max(-net, 0.0),
            }
        )
    return rows


def test_equity_filter_drops_debt_rows(tmp_path: Path):
    rows = _equity_rows(pd.Timestamp("2024-01-02"))
    rows.append(
        {
            "Trade Date": "02-01-2024",
            "Sector": "T-Bills / Sukuk",
            "Client Category": "Mutual Funds",
            "Market Type": "Debt",
            "Buy Value (PKR)": 8_000_000_000.0,
            "Sell Value (PKR)": 0.0,
        }
    )
    pd.DataFrame(rows).to_csv(tmp_path / "nccpl.csv", index=False)

    flows, _ = load_data("real", raw_dir=tmp_path)

    assert len(flows) == len(COHORTS)
    assert set(flows["sector"]) == {"Commercial Banks"}
    assert (flows["buy_pkr"] < 8_000_000_000.0).all()


def test_daily_flows_sum_to_zero_across_cohorts(demo_data):
    flows, _, _ = demo_data
    grouped = flows.groupby(["date", "sector"])
    sums = grouped["net_pkr"].sum()
    assert sums.abs().max() < 1e-6
    assert (grouped["cohort"].nunique() == len(COHORTS)).all()


def test_forward_returns_have_no_day_t_lookahead(demo_data):
    flows, prices, features = demo_data
    sector = "Cement"
    price_frame = prices[prices["sector"] == sector].sort_values("date").reset_index(drop=True)
    position = 60
    date = price_frame.loc[position, "date"]

    baseline = features[
        (features["sector"] == sector)
        & (features["cohort"] == "Mutual Funds")
        & (features["date"] == date)
    ].iloc[0]

    mutated = prices.copy()
    day_t = (mutated["sector"] == sector) & (mutated["date"] == date)
    mutated.loc[day_t, ["open", "high", "low", "close"]] *= 1.31
    after = build_feature_matrix(flows, mutated)
    changed = after[
        (after["sector"] == sector)
        & (after["cohort"] == "Mutual Funds")
        & (after["date"] == date)
    ].iloc[0]

    assert np.isclose(changed["fwd_ret_1d"], baseline["fwd_ret_1d"])
    assert np.isclose(changed["fwd_ret_5d"], baseline["fwd_ret_5d"])

    expected = (
        price_frame.loc[position + 5, "close"] / price_frame.loc[position + 1, "open"] - 1.0
    )
    assert np.isclose(baseline["fwd_ret_5d"], expected)


def test_reference_cohort_prevents_singular_ols(demo_data):
    _, _, features = demo_data
    sector = "Commercial Banks"
    frame = features[features["sector"] == sector]

    pivot = frame.pivot(index="date", columns="cohort", values="flow_shock").sort_index()
    unique_day = frame.drop_duplicates("date").set_index("date").sort_index()
    controls = unique_day[["ret_lag_5d", "is_csf_rollover_week"]]

    all_design = sm.add_constant(
        pivot[list(COHORTS)].join(controls, how="inner"), has_constant="add"
    )
    dropped_design = sm.add_constant(
        pivot[list(REGRESSION_COHORTS)].join(controls, how="inner"), has_constant="add"
    )

    assert REFERENCE_COHORT not in dropped_design.columns
    assert np.linalg.matrix_rank(all_design.to_numpy()) < all_design.shape[1]
    assert np.linalg.matrix_rank(dropped_design.to_numpy()) == dropped_design.shape[1]

    response = unique_day["fwd_ret_5d"].reindex(dropped_design.index)
    fitted = sm.OLS(response, dropped_design).fit(
        cov_type="HAC", cov_kwds={"maxlags": 5}
    )
    assert np.isfinite(fitted.tvalues.to_numpy()).all()
    assert np.isfinite(fitted.pvalues.to_numpy()).all()


def test_hmm_labels_three_distinct_states(demo_data):
    _, prices, features = demo_data
    for sector in TARGET_SECTORS:
        result = fit_sector_hmm(features, prices, sector)
        assert result.model.n_components == 3
        assert result.emission_means.shape == (3, 3)
        assert sorted(result.raw_to_canonical) == [0, 1, 2]
        assert sorted(result.raw_to_canonical.values()) == [0, 1, 2]
        assert set(result.regimes.unique()) == {0, 1, 2}
        assert result.state_counts.sum() == len(result.panel)


def test_heatmap_writes_nonempty_png(tmp_path: Path):
    rng = np.random.default_rng(7)
    ic = pd.DataFrame(
        rng.normal(0.0, 0.05, size=(len(DISPLAY_COHORTS), len(TARGET_SECTORS))),
        index=DISPLAY_COHORTS,
        columns=TARGET_SECTORS,
    )
    pvalues = pd.DataFrame(
        rng.uniform(0.0, 1.0, size=ic.shape),
        index=ic.index,
        columns=ic.columns,
    )
    ic.attrs["pvalues"] = pvalues
    exit_liquidity = pd.DataFrame(
        rng.normal(0.0, 0.003, size=(len(COHORTS), len(TARGET_SECTORS))),
        index=COHORTS,
        columns=TARGET_SECTORS,
    )

    output = plot_linkedin_heatmap(ic, pvalues, exit_liquidity, tmp_path / "heatmap.png")

    assert output.exists()
    assert output.stat().st_size > 10_000
