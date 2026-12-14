"""Invariants for the central configuration."""

from src import config


def test_all_eleven_cohorts_present():
    assert len(config.COHORTS) == 11
    assert len(set(config.COHORTS)) == 11
    assert "Foreign Corporates" in config.COHORTS
    assert "Other Organizations" in config.COHORTS


def test_display_cohorts_are_top_eight():
    assert len(config.DISPLAY_COHORTS) == 8
    assert set(config.DISPLAY_COHORTS) <= set(config.COHORTS)
    for excluded in ("Foreign Individuals", "NBFCs", "Other Organizations"):
        assert excluded not in config.DISPLAY_COHORTS


def test_reference_cohort_is_dropped_for_regressions():
    assert config.REFERENCE_COHORT == "Other Organizations"
    assert config.REFERENCE_COHORT not in config.REGRESSION_COHORTS
    assert config.REGRESSION_COHORTS == tuple(
        c for c in config.COHORTS if c != config.REFERENCE_COHORT
    )
    assert len(config.REGRESSION_COHORTS) == 10


def test_target_sectors():
    assert config.TARGET_SECTORS == (
        "Commercial Banks",
        "Oil & Gas Exploration",
        "Cement",
        "Fertilizer",
        "Technology & Communication",
        "Power Generation",
        "Oil & Gas Marketing",
    )


def test_modeling_constants():
    assert config.TURNOVER_ROLLING_WINDOW == 20
    assert config.FORWARD_HORIZONS == [1, 3, 5, 10]
    assert config.HMM_N_STATES == 3
    assert config.RANDOM_SEED == 42


def test_project_paths_exist():
    assert config.DATA_DIR.is_dir()
    assert config.RAW_DATA_DIR.is_dir()
    assert config.PROCESSED_DATA_DIR.is_dir()
    assert config.OUTPUT_DIR.is_dir()
