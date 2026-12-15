"""Central configuration for the ``psx-flow-engine``.

Single source of truth for cohort definitions, sector targets, project
paths and modelling constants shared by the ingestion, feature,
analytics and reporting layers.
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
OUTPUT_DIR: Path = PROJECT_ROOT / "output"

# ---------------------------------------------------------------------------
# NCCPL participant cohorts (all 11)
# ---------------------------------------------------------------------------
COHORTS: tuple[str, ...] = (
    "Foreign Corporates",
    "Overseas Pakistanis",
    "Foreign Individuals",
    "Mutual Funds",
    "Banks / DFIs",
    "Insurance Companies",
    "Companies",
    "Broker Proprietary",
    "Individuals",
    "NBFCs",
    "Other Organizations",
)

# Cohorts left out of the cohort x sector heatmap rows.
HEATMAP_EXCLUDED_COHORTS: tuple[str, ...] = (
    "Foreign Individuals",
    "NBFCs",
    "Other Organizations",
)

# Top 8 cohorts shown as heatmap rows, preserving COHORTS ordering.
DISPLAY_COHORTS: tuple[str, ...] = tuple(
    cohort for cohort in COHORTS if cohort not in HEATMAP_EXCLUDED_COHORTS
)

# Dropped from multivariate regressions. Cohort net flows sum to roughly
# zero across the 11 cohorts, so including all of them alongside an
# intercept would produce exact multicollinearity.
REFERENCE_COHORT: str = "Other Organizations"

# Regressors used in multivariate models (10 cohorts).
REGRESSION_COHORTS: tuple[str, ...] = tuple(
    cohort for cohort in COHORTS if cohort != REFERENCE_COHORT
)

# ---------------------------------------------------------------------------
# Target sectors
# ---------------------------------------------------------------------------
TARGET_SECTORS: tuple[str, ...] = (
    "Commercial Banks",
    "Oil & Gas Exploration",
    "Cement",
    "Fertilizer",
    "Technology & Communication",
    "Power Generation",
    "Oil & Gas Marketing",
)

# ---------------------------------------------------------------------------
# Real-data fetcher (PSX data portal)
# ---------------------------------------------------------------------------
# PSX's data portal serves a per-symbol end-of-day timeseries as JSON.
PSX_EOD_URL_TEMPLATE: str = "https://dps.psx.com.pk/timeseries/eod/{symbol}"
PSX_USER_AGENT: str = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)
PSX_REQUEST_DELAY_SECONDS: float = 1.0
PSX_REQUEST_TIMEOUT_SECONDS: float = 30.0
PSX_MAX_RETRIES: int = 2

# Liquid representative ticker for every tracked sector.  The fetcher queries
# ``PSX_EOD_URL_TEMPLATE`` once per sector, so change these symbols to track a
# different constituent without touching the pipeline.  Keys must match
# ``TARGET_SECTORS`` exactly and values must be upper-case PSX symbols.
PSX_SECTOR_TICKERS: dict[str, str] = {
    "Commercial Banks": "HBL",
    "Oil & Gas Exploration": "OGDC",
    "Cement": "LUCK",
    "Fertilizer": "FFC",
    "Technology & Communication": "SYS",
    "Power Generation": "HUBC",
    "Oil & Gas Marketing": "PSO",
}

# ---------------------------------------------------------------------------
# Modelling constants
# ---------------------------------------------------------------------------
TURNOVER_ROLLING_WINDOW: int = 20
FORWARD_HORIZONS: list[int] = [1, 3, 5, 10]
HMM_N_STATES: int = 3
RANDOM_SEED: int = 42


def _validate_config() -> None:
    """Fail fast on inconsistent or incomplete configuration."""
    if len(COHORTS) != 11:
        raise ValueError(f"Expected 11 cohorts, found {len(COHORTS)}.")
    if len(set(COHORTS)) != len(COHORTS):
        raise ValueError("COHORTS contains duplicate names.")

    if len(DISPLAY_COHORTS) != 8:
        raise ValueError(f"Expected 8 display cohorts, found {len(DISPLAY_COHORTS)}.")
    if not set(DISPLAY_COHORTS) <= set(COHORTS):
        raise ValueError("DISPLAY_COHORTS must be a subset of COHORTS.")
    if set(DISPLAY_COHORTS) & set(HEATMAP_EXCLUDED_COHORTS):
        raise ValueError("DISPLAY_COHORTS overlaps HEATMAP_EXCLUDED_COHORTS.")

    if REFERENCE_COHORT not in COHORTS:
        raise ValueError("REFERENCE_COHORT is not one of COHORTS.")
    if REFERENCE_COHORT in DISPLAY_COHORTS:
        raise ValueError("REFERENCE_COHORT must not appear in DISPLAY_COHORTS.")
    if len(REGRESSION_COHORTS) != len(COHORTS) - 1:
        raise ValueError("REGRESSION_COHORTS must exclude exactly one cohort.")

    if len(TARGET_SECTORS) != 7:
        raise ValueError(f"Expected 7 target sectors, found {len(TARGET_SECTORS)}.")
    if len(set(TARGET_SECTORS)) != len(TARGET_SECTORS):
        raise ValueError("TARGET_SECTORS contains duplicate names.")

    if set(PSX_SECTOR_TICKERS) != set(TARGET_SECTORS):
        raise ValueError("PSX_SECTOR_TICKERS must cover exactly TARGET_SECTORS.")
    invalid_tickers = [
        ticker
        for ticker in PSX_SECTOR_TICKERS.values()
        if not ticker or ticker != ticker.upper() or not ticker.isalnum()
    ]
    if invalid_tickers:
        raise ValueError(
            f"PSX_SECTOR_TICKERS must be upper-case alphanumeric symbols: {invalid_tickers}."
        )
    if len(set(PSX_SECTOR_TICKERS.values())) != len(PSX_SECTOR_TICKERS):
        raise ValueError("PSX_SECTOR_TICKERS contains duplicate symbols.")
    if PSX_REQUEST_DELAY_SECONDS < 0:
        raise ValueError("PSX_REQUEST_DELAY_SECONDS must be non-negative.")
    if PSX_REQUEST_TIMEOUT_SECONDS <= 0:
        raise ValueError("PSX_REQUEST_TIMEOUT_SECONDS must be positive.")
    if PSX_MAX_RETRIES < 0:
        raise ValueError("PSX_MAX_RETRIES must be non-negative.")

    if TURNOVER_ROLLING_WINDOW <= 0:
        raise ValueError("TURNOVER_ROLLING_WINDOW must be positive.")
    if not FORWARD_HORIZONS or any(h <= 0 for h in FORWARD_HORIZONS):
        raise ValueError("FORWARD_HORIZONS must contain positive integers.")
    if FORWARD_HORIZONS != sorted(FORWARD_HORIZONS):
        raise ValueError("FORWARD_HORIZONS must be sorted ascending.")
    if HMM_N_STATES < 2:
        raise ValueError("HMM_N_STATES must be at least 2.")


_validate_config()
