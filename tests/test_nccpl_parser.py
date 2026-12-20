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


def test_flow_parser_recomputes_net_from_gross_values():
    frame = pd.DataFrame(
        [
            {
                "Trade Date": "14-11-2025",
                "Sector": "COMMERCIAL BANKS",
                "Client Type": "FOREIGN CORPORATES",
                "Market Type": "Equity",
                "Buy Value (PKR)": "1,000",
                "Sell Value (PKR)": "(400)",
                # NCCPL's independently rounded net can differ from buy - sell by 1.
                "Net Value (PKR)": "599",
            }
        ]
    )

    flows, _ = parse_flow_frame(frame, source="rounded-net.csv")

    assert flows.loc[0, "buy_pkr"] == 1000.0
    assert flows.loc[0, "sell_pkr"] == 400.0
    assert flows.loc[0, "net_pkr"] == 600.0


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


# ---------------------------------------------------------------------------
# NCCPL Sector Wise date-range exports
# ---------------------------------------------------------------------------

RANGE_HEADER = (
    '"CLIENT TYPE","SEC CODE","SECTOR NAME","MARKET TYPE","BUY VOLUME",'
    '"BUY VALUE - PKR","SELL VOLUME","SELL VALUE - PKR","NET VOLUME",'
    '"NET VALUE - PKR","USD"'
)


def _range_row(
    client: str,
    sector: str,
    market: str,
    buy_pkr: str,
    sell_pkr: str,
    net_pkr: str,
    net_volume: str = "1",
) -> str:
    return (
        f'"{client}","S0005","{sector}","{market}","1","{buy_pkr}","1","{sell_pkr}",'
        f'"{net_volume}","{net_pkr}","1"'
    )


def _range_total(net_volume: str, net_pkr: str, market: str = "GRAND-TOTAL") -> str:
    return f'"","---","---","{market}","1","1","1","1","{net_volume}","{net_pkr}","1"'


def _write_range_export(path: Path, blocks: list[list[str]]) -> Path:
    lines = [RANGE_HEADER]
    for rows in blocks:
        lines.extend(rows)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_price_calendar(path: Path, dates: list[str]) -> Path:
    lines = ["Trade Date,Sector,Open,High,Low,Close,Volume,Total Traded Value (PKR)"]
    for date in dates:
        lines.append(f"{date},Commercial Banks,100,101,99,100,1000,100000")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_range_export_assigns_dates_and_drops_export_glitches(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    _write_price_calendar(
        tmp_path / "psx_sector_prices.csv",
        ["2024-01-01", "2024-01-02", "2024-01-03"],
    )
    _write_range_export(
        tmp_path / "fipi_sector_wise_2024-01-01_2024-01-03.csv",
        [
            [
                _range_row(
                    "FOREIGN CORPORATES", "Commercial Banks", "REG", "1000", "400", "600"
                ),
                _range_row("FOREIGN CORPORATES", "Commercial Banks", "FUT", "10", "5", "5"),
                _range_total("600", "600", market="TOTAL"),
                _range_total("600", "600"),
            ],
            [_range_total("600", "600")],
            [
                _range_row(
                    "FOREIGN CORPORATES", "Commercial Banks", "REG", "2000", "500", "1500"
                ),
                _range_total("1500", "1500"),
            ],
            [
                _range_row(
                    "FOREIGN CORPORATES", "Commercial Banks", "REG", "3000", "300", "2700"
                ),
                _range_total("2700", "2700"),
            ],
            [
                _range_row(
                    "FOREIGN CORPORATES", "Commercial Banks", "REG", "3000", "300", "2700"
                ),
                _range_row("FOREIGN CORPORATES", "Cement", "REG", "50", "50", "0"),
                _range_total("2700", "2700"),
            ],
        ],
    )

    with caplog.at_level(logging.WARNING, logger="src.nccpl_parser"):
        flows, _, _ = load_raw_directory(tmp_path)

    assert list(flows["date"].dt.strftime("%Y-%m-%d")) == [
        "2024-01-01",
        "2024-01-02",
        "2024-01-03",
        "2024-01-03",
    ]
    assert set(flows["sector"]) == {"Commercial Banks", "Cement"}
    assert set(flows["cohort"]) == {"Foreign Corporates"}
    # The FUT row, stray GRAND-TOTAL block and partial duplicate block are gone.
    assert flows["net_pkr"].sum() == 600 + 1500 + 2700 + 0
    assert "stray GRAND-TOTAL" in caplog.text
    assert "partial duplicate" in caplog.text


def test_range_export_dedupes_rows_within_each_day_only(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    _write_price_calendar(
        tmp_path / "psx_sector_prices.csv",
        ["2024-01-01", "2024-01-02"],
    )
    repeated = _range_row(
        "FOREIGN CORPORATES", "Commercial Banks", "REG", "1000", "400", "600"
    )
    _write_range_export(
        tmp_path / "fipi_sector_wise_2024-01-01_2024-01-02.csv",
        [
            [
                repeated,
                repeated,
                _range_row("FOREIGN CORPORATES", "Cement", "REG", "200", "100", "100"),
                _range_total("700", "700"),
            ],
            [repeated, _range_total("600", "600")],
        ],
    )

    with caplog.at_level(logging.WARNING, logger="src.nccpl_parser"):
        flows, _, _ = load_raw_directory(tmp_path)

    day1 = flows[flows["date"] == "2024-01-01"]
    day2 = flows[flows["date"] == "2024-01-02"]
    # The duplicate inside day 1 is removed, but the same row on day 2 stays.
    assert len(flows) == 3
    assert day1["net_pkr"].sum() == 700
    assert list(day2["net_pkr"]) == [600]
    assert "dropped 1 exact duplicate data row(s)" in caplog.text


def test_range_export_with_missing_day_aligns_by_mirrored_grand_total(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    _write_price_calendar(
        tmp_path / "psx_sector_prices.csv",
        ["2025-01-01", "2025-01-02", "2025-01-03"],
    )
    _write_range_export(
        tmp_path / "lipi_sector_wise_2025-01-01_2025-01-03.csv",
        [
            [
                _range_row("MUTUAL FUNDS", "Commercial Banks", "REG", "0", "0", "(1,000)"),
                _range_total("(1,000)", "(1,000)"),
            ],
            [
                _range_row("MUTUAL FUNDS", "Commercial Banks", "REG", "0", "0", "(2,000)"),
                _range_total("(2,000)", "(2,000)"),
            ],
            [
                _range_row("MUTUAL FUNDS", "Commercial Banks", "REG", "0", "0", "(3,000)"),
                _range_total("(3,000)", "(3,000)"),
            ],
        ],
    )
    _write_range_export(
        tmp_path / "fipi_sector_wise_2025-01-01_2025-01-03.csv",
        [
            [
                _range_row(
                    "FOREIGN CORPORATES", "Commercial Banks", "REG", "1,000", "0", "1,000"
                ),
                _range_total("1,000", "1,000"),
            ],
            [
                _range_row(
                    "FOREIGN CORPORATES", "Commercial Banks", "REG", "3,000", "0", "3,000"
                ),
                _range_total("3,000", "3,000"),
            ],
        ],
    )

    with caplog.at_level(logging.WARNING, logger="src.nccpl_parser"):
        flows, _, _ = load_raw_directory(tmp_path)

    fipi_dates = flows.loc[flows["cohort"] == "Foreign Corporates", "date"]
    lipi_dates = flows.loc[flows["cohort"] == "Mutual Funds", "date"]
    assert sorted(fipi_dates.dt.strftime("%Y-%m-%d")) == ["2025-01-01", "2025-01-03"]
    assert sorted(lipi_dates.dt.strftime("%Y-%m-%d")) == [
        "2025-01-01",
        "2025-01-02",
        "2025-01-03",
    ]
    assert "2025-01-02" in caplog.text


def test_range_export_with_inverted_filename_range_is_rejected(tmp_path: Path):
    _write_price_calendar(tmp_path / "psx_sector_prices.csv", ["2025-01-01"])
    _write_range_export(
        tmp_path / "lipi_sector_wise_2025-01-01_2024-06-30.csv",
        [
            [
                _range_row("MUTUAL FUNDS", "Commercial Banks", "REG", "1", "0", "1"),
                _range_total("1", "1"),
            ]
        ],
    )

    with pytest.raises(ValueError, match="starts after it ends"):
        load_raw_directory(tmp_path)


def test_range_export_requires_price_calendar(tmp_path: Path):
    _write_range_export(
        tmp_path / "fipi_sector_wise_2025-01-01_2025-01-01.csv",
        [
            [
                _range_row(
                    "FOREIGN CORPORATES", "Commercial Banks", "REG", "1", "0", "1"
                ),
                _range_total("1", "1"),
            ]
        ],
    )

    with pytest.raises(ValueError, match="no date column"):
        load_raw_directory(tmp_path)


def test_merged_flow_file_takes_precedence_over_staging_exports(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    _write_price_calendar(
        tmp_path / "psx_sector_prices.csv", ["2024-01-01", "2024-01-02"]
    )
    (tmp_path / "nccpl_fipi_lipi.csv").write_text(
        "Trade Date,Sector,Client Type,Market Type,Buy Value (PKR),"
        "Sell Value (PKR),Net Value (PKR)\n"
        "01-01-2024,COMMERCIAL BANKS,OTHERS,Equity,100,50,50\n",
        encoding="utf-8",
    )
    staging = tmp_path / "nccpl"
    staging.mkdir()
    _write_range_export(
        staging / "fipi_sector_wise_2024-01-02_2024-01-02.csv",
        [
            [
                _range_row(
                    "FOREIGN CORPORATES", "Commercial Banks", "REG", "1", "0", "1"
                ),
                _range_total("1", "1"),
            ]
        ],
    )

    with caplog.at_level(logging.INFO, logger="src.nccpl_parser"):
        flows, _, _ = load_raw_directory(tmp_path)

    assert list(flows["date"].dt.strftime("%Y-%m-%d")) == ["2024-01-01"]
    assert "ignoring 1 staging export" in caplog.text
