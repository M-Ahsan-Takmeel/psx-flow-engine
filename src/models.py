"""Lead-lag inference and market-regime detection.

Part 1 — multivariate lead-lag
    For every target sector, cohort ``flow_shock`` values (all cohorts except
    the reference cohort) plus momentum/CSF controls are regressed on the
    5-day forward return with HAC (Newey-West) errors.  Pairwise Spearman
    information coefficients and Granger causality p-values are computed for
    the display cohorts.

Part 2 — 3-state Gaussian HMM
    Each sector is modelled on standardised ``[daily_return,
    realized_vol_10d, inst_flow_shock]``.  Raw HMM states are relabelled
    deterministically from their emission statistics:

    * State 1 (Breakout / Markup): highest mean daily return.
    * State 2 (Distribution / Exhaustion): higher-volatility remaining state.
    * State 0 (Accumulation): the remaining low-volatility state.

Run directly to print the IC and exit-liquidity matrices::

    .venv/bin/python -m src.models
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from hmmlearn.hmm import GaussianHMM
from scipy import stats
from statsmodels.tsa.stattools import grangercausalitytests

from src.config import (
    COHORTS,
    DISPLAY_COHORTS,
    HMM_N_STATES,
    OUTPUT_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    REGRESSION_COHORTS,
    TARGET_SECTORS,
)
from src.features import FEATURES_PATH, build_and_save_features
from src.ingest import load_data

HAC_MAXLAGS = 5
GRANGER_MAXLAG = 3
HMM_N_ITER = 200
HMM_FEATURES = ["daily_return", "realized_vol_10d", "inst_flow_shock"]

CohortMatrix = pd.DataFrame


def _empty_matrix() -> CohortMatrix:
    return pd.DataFrame(index=list(DISPLAY_COHORTS), columns=list(TARGET_SECTORS), dtype="float64")


def _empty_exit_matrix() -> CohortMatrix:
    return pd.DataFrame(index=list(COHORTS), columns=list(TARGET_SECTORS), dtype="float64")


def _granger_min_pvalue(cause: pd.Series, response: pd.Series, maxlag: int = GRANGER_MAXLAG) -> float:
    """Smallest Granger F-test p-value over lags 1..maxlag."""
    data = pd.concat(
        [response.rename("response"), cause.rename("cause")], axis=1
    ).dropna()
    if len(data) < 10 * maxlag or data["cause"].nunique() < 2:
        return float("nan")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            # statsmodels >= 0.15 takes (x, maxlag, addconst) only.
            results = grangercausalitytests(data[["response", "cause"]], maxlag=maxlag)
        except (ValueError, np.linalg.LinAlgError, ZeroDivisionError):
            return float("nan")

    pvalues: list[float] = []
    for entry in results.values():
        try:
            pvalues.append(float(entry[0]["ssr_ftest"][1]))
        except (KeyError, IndexError, TypeError):
            continue
    if not pvalues:
        return float("nan")
    return float(np.nanmin(pvalues))


def compute_lead_lag_metrics(
    features: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run sector-by-sector lead-lag inference.

    Returns
    -------
    ic_matrix
        Spearman rank IC between each display cohort's ``flow_shock`` and the
        sector's 5-day forward return. IC p-values are stored in
        ``ic_matrix.attrs["pvalues"]``.
    tstat_matrix, pval_matrix
        HAC (Newey-West, maxlags=5) t-statistics and p-values for the cohort
        coefficients in the multivariate OLS.
    granger_matrix
        Minimum Granger-causality p-value over lags 1-3 from cohort flow shock
        to forward return.
    """
    required = {
        "date",
        "sector",
        "cohort",
        "flow_shock",
        "fwd_ret_5d",
        "ret_lag_5d",
        "is_csf_rollover_week",
    }
    missing = required - set(features.columns)
    if missing:
        raise ValueError(f"features is missing columns: {sorted(missing)}")

    ic_matrix = _empty_matrix()
    tstat_matrix = _empty_matrix()
    pval_matrix = _empty_matrix()
    granger_matrix = _empty_matrix()
    ic_pvalues = _empty_matrix()

    for sector in TARGET_SECTORS:
        sector_frame = features[features["sector"] == sector]
        if sector_frame.empty:
            continue

        pivot = (
            sector_frame.pivot(index="date", columns="cohort", values="flow_shock")
            .sort_index()
        )
        missing_cohorts = [c for c in REGRESSION_COHORTS if c not in pivot.columns]
        if missing_cohorts:
            raise ValueError(f"{sector}: missing cohorts in flow_shock pivot: {missing_cohorts}")
        pivot = pivot[list(REGRESSION_COHORTS)]

        unique_day = sector_frame.drop_duplicates("date").set_index("date").sort_index()
        response = unique_day["fwd_ret_5d"]
        controls = unique_day[["ret_lag_5d", "is_csf_rollover_week"]]

        design = pivot.join(controls, how="inner")
        aligned_response = response.reindex(design.index)
        valid = design.notna().all(axis=1) & aligned_response.notna()

        exog = sm.add_constant(design.loc[valid], has_constant="add")
        model = sm.OLS(aligned_response.loc[valid], exog)
        fitted = model.fit(cov_type="HAC", cov_kwds={"maxlags": HAC_MAXLAGS})

        for cohort in DISPLAY_COHORTS:
            tstat_matrix.loc[cohort, sector] = float(fitted.tvalues.get(cohort, np.nan))
            pval_matrix.loc[cohort, sector] = float(fitted.pvalues.get(cohort, np.nan))

            cause = pivot[cohort].reindex(response.index)
            pair = pd.concat(
                [cause.rename("cause"), response.rename("response")], axis=1
            ).dropna()
            if len(pair) > 2 and pair["cause"].nunique() > 1:
                rho, ic_p = stats.spearmanr(pair["cause"], pair["response"])
                ic_matrix.loc[cohort, sector] = float(rho)
                ic_pvalues.loc[cohort, sector] = float(ic_p)
            else:
                ic_matrix.loc[cohort, sector] = np.nan
                ic_pvalues.loc[cohort, sector] = np.nan

            granger_matrix.loc[cohort, sector] = _granger_min_pvalue(cause, response)

    ic_matrix.attrs["pvalues"] = ic_pvalues
    ic_matrix.attrs["method"] = "spearman"
    return ic_matrix, tstat_matrix, pval_matrix, granger_matrix


def build_sector_hmm_panel(
    features: pd.DataFrame, prices: pd.DataFrame, sector: str
) -> pd.DataFrame:
    """Per-date HMM inputs for one sector, joined on the feature calendar."""
    price_frame = prices[prices["sector"] == sector].sort_values("date").copy()
    if price_frame.empty:
        raise ValueError(f"No prices for sector {sector!r}.")
    price_frame["date"] = pd.to_datetime(price_frame["date"])
    price_frame = price_frame.set_index("date")
    daily_return = price_frame["close"].pct_change()

    sector_features = features[features["sector"] == sector].copy()
    pivot = sector_features.pivot(index="date", columns="cohort", values="flow_shock").sort_index()
    for cohort in ("Mutual Funds", "Foreign Corporates"):
        if cohort not in pivot.columns:
            raise ValueError(f"{sector}: missing cohort {cohort!r} for inst_flow_shock.")
    inst_flow_shock = pivot["Mutual Funds"] + pivot["Foreign Corporates"]

    base = (
        sector_features.drop_duplicates("date")
        .set_index("date")[["realized_vol_10d"]]
        .sort_index()
    )
    panel = base.join(daily_return.rename("daily_return"), how="inner")
    panel = panel.join(inst_flow_shock.rename("inst_flow_shock"), how="inner")
    panel = panel[HMM_FEATURES].replace([np.inf, -np.inf], np.nan).dropna()
    if len(panel) < 60:
        raise ValueError(f"{sector}: too few observations for HMM ({len(panel)}).")
    return panel


@dataclass
class SectorHMMResult:
    """Fitted HMM plus deterministic canonical state mapping for one sector."""

    sector: str
    model: GaussianHMM
    regimes: pd.Series  # date-indexed canonical labels 0/1/2
    raw_to_canonical: dict[int, int]
    panel: pd.DataFrame
    feature_mean: np.ndarray
    feature_std: np.ndarray
    emission_means: pd.DataFrame

    @property
    def state_counts(self) -> pd.Series:
        return self.regimes.value_counts().reindex([0, 1, 2], fill_value=0)


def fit_sector_hmm(
    features: pd.DataFrame, prices: pd.DataFrame, sector: str
) -> SectorHMMResult:
    """Fit and canonically label the 3-state Gaussian HMM for one sector."""
    panel = build_sector_hmm_panel(features, prices, sector)
    values = panel[HMM_FEATURES].to_numpy(dtype="float64")
    mean = values.mean(axis=0)
    std = values.std(axis=0, ddof=0)
    std = np.where(std == 0, 1.0, std)
    standardised = (values - mean) / std

    model = GaussianHMM(
        n_components=HMM_N_STATES,
        covariance_type="full",
        n_iter=HMM_N_ITER,
        random_state=RANDOM_SEED,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(standardised)
    raw_states = model.predict(standardised)

    # Deterministic relabelling from emission means (standardised space is
    # monotonic for each feature, so ordering is identical in original units).
    emission = model.means_
    state_breakout = int(np.argmax(emission[:, 0]))
    remaining = [state for state in range(HMM_N_STATES) if state != state_breakout]
    state_distribution = max(remaining, key=lambda state: emission[state, 1])
    state_accumulation = next(state for state in remaining if state != state_distribution)
    mapping = {
        state_accumulation: 0,
        state_breakout: 1,
        state_distribution: 2,
    }

    canonical = pd.Series(raw_states, index=panel.index, name="regime").map(mapping).astype("int8")
    emission_means = pd.DataFrame(
        emission * std + mean,
        index=pd.Index(range(HMM_N_STATES), name="raw_state"),
        columns=HMM_FEATURES,
    )
    return SectorHMMResult(
        sector=sector,
        model=model,
        regimes=canonical,
        raw_to_canonical=mapping,
        panel=panel,
        feature_mean=mean,
        feature_std=std,
        emission_means=emission_means,
    )


def fit_all_sector_hmms(
    features: pd.DataFrame, prices: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, SectorHMMResult]]:
    """Fit every sector HMM and build the regime-2 exit-liquidity matrix.

    The exit matrix is indexed by all 11 cohorts; the inference matrices use
    the 8 ``DISPLAY_COHORTS``.
    """
    results: dict[str, SectorHMMResult] = {}
    regime_rows: list[pd.DataFrame] = []
    exit_liquidity = _empty_exit_matrix()

    for sector in TARGET_SECTORS:
        result = fit_sector_hmm(features, prices, sector)
        results[sector] = result
        regime_rows.append(
            pd.DataFrame(
                {
                    "date": result.regimes.index,
                    "sector": sector,
                    "regime": result.regimes.to_numpy(),
                }
            )
        )

        distribution_dates = result.regimes[result.regimes == 2].index
        distribution_flows = features[
            (features["sector"] == sector) & (features["date"].isin(distribution_dates))
        ]
        means = distribution_flows.groupby("cohort")["flow_shock"].mean()
        for cohort in COHORTS:
            exit_liquidity.loc[cohort, sector] = float(means.get(cohort, np.nan))

    regimes = pd.concat(regime_rows, ignore_index=True).sort_values(["date", "sector"])
    return regimes.reset_index(drop=True), exit_liquidity, results


def _load_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    flows, prices = load_data("demo")
    if FEATURES_PATH.exists():
        features = pd.read_parquet(FEATURES_PATH)
        features["date"] = pd.to_datetime(features["date"])
    else:
        features = build_and_save_features(flows, prices)
    return features, prices


def save_model_outputs(
    ic_matrix: pd.DataFrame,
    tstat_matrix: pd.DataFrame,
    pval_matrix: pd.DataFrame,
    granger_matrix: pd.DataFrame,
    exit_liquidity_matrix: pd.DataFrame,
    regimes: pd.DataFrame,
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ic_matrix.to_csv(OUTPUT_DIR / "ic_matrix.csv")
    tstat_matrix.to_csv(OUTPUT_DIR / "tstat_matrix.csv")
    pval_matrix.to_csv(OUTPUT_DIR / "pval_matrix.csv")
    granger_matrix.to_csv(OUTPUT_DIR / "granger_matrix.csv")
    exit_liquidity_matrix.to_csv(OUTPUT_DIR / "exit_liquidity_matrix.csv")
    regimes.to_parquet(PROCESSED_DATA_DIR / "regimes.parquet", index=False)


def main() -> None:
    pd.set_option("display.width", 160)
    features, prices = _load_inputs()

    ic_matrix, tstat_matrix, pval_matrix, granger_matrix = compute_lead_lag_metrics(features)
    regimes, exit_liquidity, hmm_results = fit_all_sector_hmms(features, prices)
    save_model_outputs(
        ic_matrix,
        tstat_matrix,
        pval_matrix,
        granger_matrix,
        exit_liquidity,
        regimes,
    )

    print(f"features: {features.shape} | sessions: {features['date'].nunique()}")

    print("\n--- IC matrix (Spearman, flow_shock vs fwd_ret_5d) ---")
    print(ic_matrix.round(4).to_string())

    print("\n--- HAC OLS t-stat matrix (fwd_ret_5d on flow_shock) ---")
    print(tstat_matrix.round(2).to_string())

    print("\n--- exit_liquidity_matrix (mean flow_shock | regime == 2) ---")
    print(exit_liquidity.round(4).to_string())

    print("\n--- regime mapping summary ---")
    for sector, result in hmm_results.items():
        counts = result.state_counts.to_dict()
        print(
            f"{sector:28s} raw->canonical {result.raw_to_canonical}  "
            f"counts {counts}"
        )

    print("\n--- verification ---")
    for cohort in ("Mutual Funds", "Foreign Corporates"):
        row = ic_matrix.loc[cohort]
        positive = int((row > 0).sum())
        print(
            f"{cohort:18s} mean IC={row.mean():+.4f}  "
            f"positive in {positive}/{len(row)} sectors"
        )
        if row.mean() <= 0:
            raise AssertionError(f"{cohort} does not show a positive breakout lead.")

    individuals = exit_liquidity.loc["Individuals"]
    print(
        f"Individuals        mean exit flow shock={individuals.mean():+.4f}  "
        f"positive in {int((individuals > 0).sum())}/{len(individuals)} sectors"
    )
    if individuals.mean() <= 0:
        raise AssertionError("Individuals do not show positive net buying in State 2.")

    print("\nRegime-2 exit liquidity and breakout ICs confirmed.")


if __name__ == "__main__":
    main()
