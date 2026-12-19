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
# The data portal's historical page returns an HTML table in response to a
# form POST containing the symbol.  Since 2026-09-24 PSX also requires a
# per-session request token in the ``X-Req-Id`` header.  The token is embedded
# in every HTML page as ``window.__ps._k`` and is fetched from ``PSX_PORTAL_URL``
# by :mod:`src.fetch_real_data`.
PSX_HISTORICAL_URL: str = "https://dps.psx.com.pk/historical"
PSX_PORTAL_URL: str = "https://dps.psx.com.pk/"
PSX_TOKEN_HEADER: str = "X-Req-Id"
PSX_USER_AGENT: str = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)
PSX_REQUEST_DELAY_SECONDS: float = 1.0
PSX_REQUEST_TIMEOUT_SECONDS: float = 30.0
PSX_MAX_RETRIES: int = 2

# Optional HTTP(S) proxy for PSX requests, e.g. ``http://user:pass@host:8080``.
# ``None`` uses direct connections; ``requests`` still honours the standard
# ``HTTPS_PROXY`` / ``HTTP_PROXY`` environment variables unless overridden by
# the CLI ``--proxy`` flag.  The token page and data POSTs always use the same
# proxy/egress, because PSX may bind the token to the client IP.
PSX_PROXY: str | None = None

# Liquid constituent basket for every tracked sector.  The fetcher posts once
# per symbol, then builds a turnover-weighted sector index from the basket.
# Keys must match ``TARGET_SECTORS`` exactly and values must be upper-case PSX
# symbols.  Edit a basket to add/remove constituents without touching the
# pipeline.
PSX_SECTOR_BASKETS: dict[str, list[str]] = {
    "Commercial Banks": ["MEBL", "MCB", "UBL", "HBL", "BAHL"],
    "Oil & Gas Exploration": ["OGDC", "PPL", "POL", "MARI"],
    "Cement": ["LUCK", "DGKC", "MLCF", "FCCL", "CHCC"],
    "Fertilizer": ["FFC", "EFERT", "FATIMA"],
    "Technology & Communication": ["SYS", "TRG", "AIRLINK", "PTC"],
    "Power Generation": ["HUBC", "LPL", "NCPL"],
    "Oil & Gas Marketing": ["PSO", "APL", "WAFI", "SNGP"],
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

    if set(PSX_SECTOR_BASKETS) != set(TARGET_SECTORS):
        raise ValueError("PSX_SECTOR_BASKETS must cover exactly TARGET_SECTORS.")
    invalid_tickers = [
        ticker
        for basket in PSX_SECTOR_BASKETS.values()
        for ticker in basket
        if not ticker or ticker != ticker.upper() or not ticker.isalnum()
    ]
    if invalid_tickers:
        raise ValueError(
            f"PSX_SECTOR_BASKETS must contain upper-case alphanumeric symbols: "
            f"{invalid_tickers}."
        )
    if any(not basket for basket in PSX_SECTOR_BASKETS.values()):
        raise ValueError("Every PSX_SECTOR_BASKETS entry must contain at least one symbol.")
    if any(len(set(basket)) != len(basket) for basket in PSX_SECTOR_BASKETS.values()):
        raise ValueError("PSX_SECTOR_BASKETS contains a duplicate symbol within a basket.")
    if PSX_REQUEST_DELAY_SECONDS < 0:
        raise ValueError("PSX_REQUEST_DELAY_SECONDS must be non-negative.")
    if PSX_REQUEST_TIMEOUT_SECONDS <= 0:
        raise ValueError("PSX_REQUEST_TIMEOUT_SECONDS must be positive.")
    if PSX_MAX_RETRIES < 0:
        raise ValueError("PSX_MAX_RETRIES must be non-negative.")
    for name, value in (
        ("PSX_HISTORICAL_URL", PSX_HISTORICAL_URL),
        ("PSX_PORTAL_URL", PSX_PORTAL_URL),
    ):
        if not value.startswith(("http://", "https://")):
            raise ValueError(f"{name} must be an absolute HTTP(S) URL.")
    if not PSX_TOKEN_HEADER.strip():
        raise ValueError("PSX_TOKEN_HEADER must not be empty.")

    if TURNOVER_ROLLING_WINDOW <= 0:
        raise ValueError("TURNOVER_ROLLING_WINDOW must be positive.")
    if not FORWARD_HORIZONS or any(h <= 0 for h in FORWARD_HORIZONS):
        raise ValueError("FORWARD_HORIZONS must contain positive integers.")
    if FORWARD_HORIZONS != sorted(FORWARD_HORIZONS):
        raise ValueError("FORWARD_HORIZONS must be sorted ascending.")
    if HMM_N_STATES < 2:
        raise ValueError("HMM_N_STATES must be at least 2.")


_validate_config()
