"""Tests for lead-lag inference and HMM regime labelling."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import stats
from statsmodels.tsa.stattools import grangercausalitytests

from src.config import COHORTS, DISPLAY_COHORTS, REGRESSION_COHORTS, TARGET_SECTORS
from src.features import build_feature_matrix
from src.ingest import load_data
from src.models import (
    HMM_FEATURES,
    build_sector_hmm_panel,
    compute_lead_lag_metrics,
    fit_all_sector_hmms,
    fit_sector_hmm,
)


@pytest.fixture(scope="module")
def inputs():
    flows, prices = load_data("demo")
    features = build_feature_matrix(flows, prices)
    return features, prices


@pytest.fixture(scope="module")
def metrics(inputs):
    features, _ = inputs
    return compute_lead_lag_metrics(features)


@pytest.fixture(scope="module")
def hmm_outputs(inputs):
    features, prices = inputs
    return fit_all_sector_hmms(features, prices)


def test_matrix_shapes_and_bounds(metrics):
    ic, tstat, pval, granger = metrics
    for matrix in (ic, tstat, pval, granger):
        assert matrix.shape == (len(DISPLAY_COHORTS), len(TARGET_SECTORS))
        assert list(matrix.index) == list(DISPLAY_COHORTS)
        assert list(matrix.columns) == list(TARGET_SECTORS)

    assert ic.dropna().stack().between(-1.0, 1.0).all()
    assert pval.dropna().stack().between(0.0, 1.0).all()
    assert granger.dropna().stack().between(0.0, 1.0).all()
    assert ic.attrs["pvalues"].shape == ic.shape


def test_ic_matches_scipy(inputs, metrics):
    features, _ = inputs
    ic, _, _, _ = metrics
    sector, cohort = "Cement", "Mutual Funds"
    sub = features[(features["sector"] == sector) & (features["cohort"] == cohort)]
    rho, pvalue = stats.spearmanr(sub["flow_shock"], sub["fwd_ret_5d"])

    assert np.isclose(ic.loc[cohort, sector], rho)
    assert np.isclose(ic.attrs["pvalues"].loc[cohort, sector], pvalue)


def test_ols_tstat_matches_manual_fit(inputs, metrics):
    features, _ = inputs
    _, tstat, pval, _ = metrics
    sector, cohort = "Commercial Banks", "Foreign Corporates"
    frame = features[features["sector"] == sector]

    pivot = frame.pivot(index="date", columns="cohort", values="flow_shock").sort_index()
    unique_day = frame.drop_duplicates("date").set_index("date").sort_index()
    design = pivot[list(REGRESSION_COHORTS)].join(
        unique_day[["ret_lag_5d", "is_csf_rollover_week"]], how="inner"
    )
    response = unique_day["fwd_ret_5d"].reindex(design.index)
    exog = sm.add_constant(design, has_constant="add")
    fitted = sm.OLS(response, exog).fit(cov_type="HAC", cov_kwds={"maxlags": 5})

    assert np.isclose(tstat.loc[cohort, sector], fitted.tvalues[cohort])
    assert np.isclose(pval.loc[cohort, sector], fitted.pvalues[cohort])


def test_granger_matches_manual_min_lag(inputs, metrics):
    features, _ = inputs
    _, _, _, granger = metrics
    sector, cohort = "Cement", "Individuals"
    sub = features[(features["sector"] == sector) & (features["cohort"] == cohort)]
    data = pd.DataFrame(
        {
            "response": sub["fwd_ret_5d"].to_numpy(),
            "cause": sub["flow_shock"].to_numpy(),
        }
    )
    result = grangercausalitytests(data[["response", "cause"]], maxlag=3)
    manual = min(entry[0]["ssr_ftest"][1] for entry in result.values())
    assert np.isclose(granger.loc[cohort, sector], manual)


def test_hmm_panel_inst_flow_composition(inputs):
    features, prices = inputs
    sector = "Cement"
    panel = build_sector_hmm_panel(features, prices, sector)
    frame = features[features["sector"] == sector]
    pivot = frame.pivot(index="date", columns="cohort", values="flow_shock")
    expected = (pivot["Mutual Funds"] + pivot["Foreign Corporates"]).reindex(panel.index)
    assert np.allclose(panel["inst_flow_shock"], expected)
    assert list(panel.columns) == HMM_FEATURES
    assert not panel.isna().any().any()


def test_hmm_canonical_state_mapping(hmm_outputs):
    _, _, results = hmm_outputs
    result = results["Cement"]
    emission = result.emission_means
    inverse = {canonical: raw for raw, canonical in result.raw_to_canonical.items()}

    breakout = inverse[1]
    distribution = inverse[2]
    accumulation = inverse[0]

    assert emission.loc[breakout, "daily_return"] == emission["daily_return"].max()
    assert (
        emission.loc[distribution, "realized_vol_10d"]
        > emission.loc[accumulation, "realized_vol_10d"]
    )
    assert set(result.regimes.unique()) <= {0, 1, 2}
    assert result.regimes.index.equals(result.panel.index)
    assert result.state_counts.sum() == len(result.panel)


def test_hmm_is_deterministic(inputs):
    features, prices = inputs
    first = fit_sector_hmm(features, prices, "Fertilizer")
    second = fit_sector_hmm(features, prices, "Fertilizer")
    assert first.regimes.equals(second.regimes)
    assert first.raw_to_canonical == second.raw_to_canonical


def test_exit_liquidity_matrix_matches_conditioned_means(inputs, hmm_outputs):
    features, _ = inputs
    regimes, exit_liquidity, _ = hmm_outputs
    sector, cohort = "Cement", "Individuals"

    distribution_dates = regimes.loc[
        (regimes["sector"] == sector) & (regimes["regime"] == 2), "date"
    ]
    expected = features.loc[
        (features["sector"] == sector)
        & (features["cohort"] == cohort)
        & (features["date"].isin(distribution_dates)),
        "flow_shock",
    ].mean()

    assert exit_liquidity.shape == (len(COHORTS), len(TARGET_SECTORS))
    assert np.isclose(exit_liquidity.loc[cohort, sector], expected)


def test_regime_frame_covers_every_sector_day(hmm_outputs):
    regimes, _, _ = hmm_outputs
    assert set(regimes["sector"]) == set(TARGET_SECTORS)
    assert len(regimes) == 720 * len(TARGET_SECTORS)
    assert regimes.groupby("sector")["date"].nunique().eq(720).all()
    assert set(regimes["regime"].unique()) <= {0, 1, 2}
