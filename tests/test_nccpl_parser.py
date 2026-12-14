"""Tests for the real NCCPL FIPI/LIPI and PSX sector adapter."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import pytest

from main import main
from src.config import COHORTS, TARGET_SECTORS
from src.ingest import load_data
from src.nccpl_parser import (
    FLOW_COLUMNS,
    PRICE_COLUMNS,
    canonical_cohort,
    canonical_sector,
    load_raw_directory,
    parse_flow_frame,
    read_nccpl_flows,
    read_psx_prices,
)

FIXTURES = Path(__file__).parent / "fixtures"
FLOW_FIXTURE = FIXTURES / "nccpl_fipi_lipi_sample.csv"
PRICE_FIXTURE = FIXTURES / "psx_sector_prices_sample.csv"


def test_every_canonical_cohort_is_recognised():
    for cohort in COHORTS:
        assert canonical_cohort(cohort.upper()) == cohort


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("FOREIGN CORPORATES", "Foreign Corporates"),
        ("OVERSEAS PAKISTANIS", "Overseas Pakistanis"),
        ("MUTUAL FUNDS", "Mutual Funds"),
        ("BANKS / DFI", "Banks / DFIs"),
        ("Banks/DFIs", "Banks / DFIs"),
        ("BANKS & DFIS", "Banks / DFIs"),
        ("BROKER PROPRIETARY TRADING", "Broker Proprietary"),
        ("INDIVIDUALS", "Individuals"),
        ("NBFC", "NBFCs"),
        ("OTHERS", "Other Organizations"),
    ],
)
def test_raw_nccpl_client_types_map_to_canonical_cohorts(raw: str, expected: str):
    assert canonical_cohort(raw) == expected


def test_unknown_client_type_returns_none():
    assert canonical_cohort("FOREIGN PENSION FUNDS") is None
    assert canonical_cohort("") is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("COMMERCIAL BANKS", "Commercial Banks"),
        ("OIL & GAS EXPLORATION COMPANIES", "Oil & Gas Exploration"),
        ("CEMENT", "Cement"),
        ("FERTILIZER", "Fertilizer"),
        ("TECHNOLOGY & COMMUNICATION", "Technology & Communication"),
        ("POWER GENERATION & DISTRIBUTION", "Power Generation"),
        ("OIL & GAS MARKETING COMPANIES", "Oil & Gas Marketing"),
    ],
)
def test_raw_nccpl_sector_names_map_to_target_sectors(raw: str, expected: str):
    assert canonical_sector(raw) == expected


def test_every_target_sector_is_recognised():
    for sector in TARGET_SECTORS:
        assert canonical_sector(sector.upper()) == sector


def test_csv_fixture_is_parsed_and_reconciled():
    flows, report = read_nccpl_flows(FLOW_FIXTURE)

    assert list(flows.columns) == FLOW_COLUMNS
    assert report.rows_read == 172
    assert report.rows_kept == 154
    assert report.dropped_non_equity == 2
    assert report.dropped_unmapped_cohort == 14
    assert report.dropped_unmapped_sector == 2
    assert report.dropped_invalid == 0
    assert report.unmapped_cohorts == {"FOREIGN PENSION FUNDS": 14}
    assert report.unmapped_sectors == {"SUGAR & ALLIED INDUSTRIES": 2}

    assert set(flows["cohort"]) == set(COHORTS)
    assert set(flows["sector"]) == set(TARGET_SECTORS)
    assert flows.groupby(["date", "sector"])["net_pkr"].sum().abs().max() == 0.0
    assert (flows["buy_pkr"] >= 0).all()
    assert (flows["sell_pkr"] >= 0).all()


def test_unmapped_cohorts_are_logged_not_silently_dropped(caplog):
    with caplog.at_level(logging.WARNING, logger="src.nccpl_parser"):
        _, report = read_nccpl_flows(FLOW_FIXTURE)

    assert report.dropped_unmapped_cohort > 0
    assert "unmapped client type" in caplog.text
    assert "FOREIGN PENSION FUNDS" in caplog.text


def test_parser_skips_export_preamble(tmp_path: Path):
    target = tmp_path / "nccpl_with_preamble.csv"
    body = FLOW_FIXTURE.read_text(encoding="utf-8")
    target.write_text(
        "NCCPL FIPI/LIPI Export\n"
        "Generated: 2025-11-18 09:30\n"
        "\n"
        f"{body}",
        encoding="utf-8",
    )

    flows, report = read_nccpl_flows(target)

    assert report.rows_read == 172
    assert len(flows) == 154


def test_flow_frame_without_market_type_is_rejected():
    frame = pd.read_csv(FLOW_FIXTURE).drop(columns=["Market Type"])
    with pytest.raises(ValueError, match="market_type"):
        parse_flow_frame(frame, source="no-market-type.csv")


def test_price_fixture_is_parsed():
    prices = read_psx_prices(PRICE_FIXTURE)

    assert list(prices.columns) == PRICE_COLUMNS
    assert len(prices) == 14
    assert set(prices["sector"]) == set(TARGET_SECTORS)
    assert (prices["high"] >= prices["low"]).all()
    assert (prices["high"] >= prices["close"]).all()
    assert (prices["low"] <= prices["close"]).all()
    assert prices["date"].min() == pd.Timestamp("2025-11-14")


def test_price_sector_can_be_inferred_from_filename(tmp_path: Path):
    frame = pd.read_csv(PRICE_FIXTURE)
    frame = frame[frame["Sector"] == "COMMERCIAL BANKS"].drop(columns=["Sector"])
    target = tmp_path / "commercial_banks.csv"
    frame.to_csv(target, index=False)

    prices = read_psx_prices(target)

    assert set(prices["sector"]) == {"Commercial Banks"}
    assert len(prices) == 2


def test_raw_directory_loads_flows_and_prices():
    flows, prices, reports = load_raw_directory(FIXTURES)

    assert flows.shape == (154, 6)
    assert prices.shape == (14, 8)
    assert len(reports) == 1
    assert reports[0].rows_kept == 154


def test_real_mode_ingest_uses_the_adapter():
    flows, prices = load_data("real", raw_dir=FIXTURES)

    assert flows.shape == (154, 6)
    assert prices.shape == (14, 8)
    assert set(flows["cohort"]) == set(COHORTS)
    assert set(flows["sector"]) == set(TARGET_SECTORS)
    assert flows.groupby(["date", "sector"])["net_pkr"].sum().abs().max() < 1e-6


def test_main_real_mode_prints_instructions_when_raw_dir_is_empty(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    code = main(["--mode", "real", "--raw-dir", str(tmp_path)])
    output = capsys.readouterr().out

    assert code == 0
    assert str(tmp_path) in output
    assert "nccpl_fipi_lipi.csv" in output
    assert "psx_sector_prices.csv" in output
    assert "Real data inputs" in output
