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

    if TURNOVER_ROLLING_WINDOW <= 0:
        raise ValueError("TURNOVER_ROLLING_WINDOW must be positive.")
    if not FORWARD_HORIZONS or any(h <= 0 for h in FORWARD_HORIZONS):
        raise ValueError("FORWARD_HORIZONS must contain positive integers.")
    if FORWARD_HORIZONS != sorted(FORWARD_HORIZONS):
        raise ValueError("FORWARD_HORIZONS must be sorted ascending.")
    if HMM_N_STATES < 2:
        raise ValueError("HMM_N_STATES must be at least 2.")


_validate_config()
