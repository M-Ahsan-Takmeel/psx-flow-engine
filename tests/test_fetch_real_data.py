"""Offline tests for the PSX price fetcher and NCCPL FIPI/LIPI merger."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import requests

from src.config import COHORTS, PSX_SECTOR_TICKERS, TARGET_SECTORS
from src.fetch_real_data import (
    RAW_PRICE_HEADERS,
    PsxFetchError,
    PsxPayloadError,
    fetch_psx_eod,
    fetch_sector_prices,
    merge_nccpl_exports,
    parse_psx_eod_payload,
)
from src.nccpl_parser import read_nccpl_flows, read_psx_prices

FLOW_HEADER = (
    "Trade Date,Sector,Client Type,Market Type,"
    "Buy Value (PKR),Sell Value (PKR),Net Value (PKR)"
)


# ---------------------------------------------------------------------------
# Fakes / helpers
# ---------------------------------------------------------------------------


class FakeResponse:
    def __init__(self, payload=None, *, status_code: int = 200, text: str | None = None):
        self.status_code = status_code
        self._payload = payload
        self.text = text if text is not None else json.dumps(payload)

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


class FakeSession:
    def __init__(self, responses: dict[str, object]):
        self.responses = responses
        self.calls: list[tuple[str, dict]] = []

    def get(self, url: str, **kwargs):
        self.calls.append((url, kwargs))
        response = self.responses[url]
        if isinstance(response, Exception):
            raise response
        return response


def _psx_rows(close: float = 100.0) -> list[dict]:
    return [
        {
            "date": "2025-11-17",
            "open": close + 1,
            "high": close + 2,
            "low": close,
            "close": close + 1,
            "volume": 1_100,
        },
        {
            "date": "2025-11-14",
            "open": close - 1,
            "high": close + 1,
            "low": close - 2,
            "close": close,
            "volume": 1_000,
        },
    ]


def _write_flow_file(path: Path, rows: list[str]) -> Path:
    path.write_text("\n".join([FLOW_HEADER, *rows]) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# PSX payload parsing
# ---------------------------------------------------------------------------


def test_sector_ticker_mapping_covers_every_target_sector():
    assert set(PSX_SECTOR_TICKERS) == set(TARGET_SECTORS)
    assert len(set(PSX_SECTOR_TICKERS.values())) == len(TARGET_SECTORS)
    assert all(ticker.isupper() and ticker.isalnum() for ticker in PSX_SECTOR_TICKERS.values())


def test_parse_list_payload_calculates_turnover_and_sorts():
    prices = parse_psx_eod_payload(
        _psx_rows(), sector="Commercial Banks", symbol="HBL"
    )

    assert len(prices) == 2
    assert list(prices["date"]) == [
        pd.Timestamp("2025-11-14"),
        pd.Timestamp("2025-11-17"),
    ]
    assert set(prices["sector"]) == {"Commercial Banks"}
    assert prices["total_traded_value_pkr"].tolist() == [100_000.0, 111_100.0]


def test_parse_wrapped_payload_and_header_arrays():
    wrapped = {
        "status": 1,
        "data": [
            ["date", "open", "high", "low", "close", "volume"],
            ["2025-11-14", "99", "101", "98", "100", "1,000"],
            ["2025-11-17", "101", "102", "100", "101", "1,100"],
        ],
    }

    prices = parse_psx_eod_payload(wrapped, sector="Cement", symbol="LUCK")

    assert len(prices) == 2
    assert prices.loc[0, "close"] == 100.0
    assert prices.loc[1, "volume"] == 1_100.0


def test_parse_missing_ohlc_falls_back_to_close():
    prices = parse_psx_eod_payload(
        [{"date": "2025-11-14", "close": "1,234.50", "volume": "10"}],
        sector="Fertilizer",
        symbol="FFC",
    )

    assert prices.loc[0, "open"] == 1_234.5
    assert prices.loc[0, "high"] == 1_234.5
    assert prices.loc[0, "low"] == 1_234.5
    assert prices.loc[0, "total_traded_value_pkr"] == 12_345.0


def test_parse_epoch_millisecond_dates():
    payload = [
        {"t": 1_763_078_400_000, "c": 100.0, "v": 5},
        {"t": 1_763_337_600_000, "c": 101.0, "v": 6},
    ]

    prices = parse_psx_eod_payload(payload, sector="Power Generation", symbol="HUBC")

    assert prices.loc[0, "date"] == pd.Timestamp("2025-11-14")
    assert prices.loc[1, "date"] == pd.Timestamp("2025-11-17")


def test_parse_html_payload_is_rejected():
    with pytest.raises(PsxPayloadError, match="HTML"):
        parse_psx_eod_payload(
            "<!DOCTYPE html><html><body>blocked</body></html>",
            sector="Commercial Banks",
            symbol="HBL",
        )


def test_parse_payload_without_close_is_rejected():
    with pytest.raises(PsxPayloadError, match="date and close"):
        parse_psx_eod_payload(
            [{"date": "2025-11-14", "volume": 10}],
            sector="Commercial Banks",
            symbol="HBL",
        )


# ---------------------------------------------------------------------------
# Network layer (fake session, no live internet)
# ---------------------------------------------------------------------------


def test_fetch_psx_eod_uses_browser_headers():
    url = "https://dps.psx.com.pk/timeseries/eod/HBL"
    session = FakeSession({url: FakeResponse(_psx_rows())})

    payload = fetch_psx_eod("HBL", session=session, timeout=7.5, max_retries=0)

    assert payload == _psx_rows()
    called_url, kwargs = session.calls[0]
    assert called_url == url
    assert kwargs["timeout"] == 7.5
    assert "Mozilla/5.0" in kwargs["headers"]["User-Agent"]
    assert kwargs["headers"]["Accept"].startswith("application/json")


def test_fetch_sector_prices_writes_documented_schema(tmp_path: Path):
    base = "https://dps.psx.com.pk/timeseries/eod/"
    session = FakeSession(
        {
            f"{base}HBL": FakeResponse(_psx_rows(100.0)),
            f"{base}LUCK": FakeResponse(_psx_rows(200.0)),
        }
    )
    sleeps: list[float] = []

    prices, failures = fetch_sector_prices(
        sectors=["Commercial Banks", "Cement"],
        output_path=tmp_path / "psx_sector_prices.csv",
        session=session,
        delay=1.5,
        max_retries=0,
        sleep=sleeps.append,
    )

    assert failures == []
    assert sleeps == [1.5]
    assert set(prices["sector"]) == {"Commercial Banks", "Cement"}

    target = tmp_path / "psx_sector_prices.csv"
    assert target.exists()
    assert target.read_text(encoding="utf-8").splitlines()[0] == ",".join(RAW_PRICE_HEADERS)

    parsed = read_psx_prices(target)
    assert len(parsed) == 4
    assert set(parsed["sector"]) == {"Commercial Banks", "Cement"}


def test_fetch_sector_prices_skips_failed_symbol(tmp_path: Path):
    base = "https://dps.psx.com.pk/timeseries/eod/"
    session = FakeSession(
        {
            f"{base}HBL": requests.ConnectionError("network down"),
            f"{base}LUCK": FakeResponse(_psx_rows(200.0)),
        }
    )

    prices, failures = fetch_sector_prices(
        sectors=["Commercial Banks", "Cement"],
        output_path=tmp_path / "prices.csv",
        session=session,
        delay=0,
        max_retries=0,
        sleep=lambda _: None,
    )

    assert len(failures) == 1
    assert "Commercial Banks" in failures[0]
    assert set(prices["sector"]) == {"Cement"}


def test_fetch_sector_prices_raises_when_all_symbols_fail(tmp_path: Path):
    base = "https://dps.psx.com.pk/timeseries/eod/"
    session = FakeSession(
        {
            f"{base}HBL": requests.ConnectionError("down"),
            f"{base}LUCK": requests.ConnectionError("down"),
        }
    )

    with pytest.raises(PsxFetchError, match="No PSX price rows"):
        fetch_sector_prices(
            sectors=["Commercial Banks", "Cement"],
            output_path=tmp_path / "prices.csv",
            session=session,
            delay=0,
            max_retries=0,
            sleep=lambda _: None,
        )


# ---------------------------------------------------------------------------
# NCCPL FIPI + LIPI merge
# ---------------------------------------------------------------------------


def test_merge_splits_fipi_lipi_and_balances(tmp_path: Path):
    fipi = _write_flow_file(
        tmp_path / "fipi.csv",
        [
            "14-11-2025,COMMERCIAL BANKS,FOREIGN CORPORATES,Equity,6000000,5000000,1000000",
            "14-11-2025,COMMERCIAL BANKS,OVERSEAS PAKISTANIS,Equity,5000000,5000000,0",
            "14-11-2025,COMMERCIAL BANKS,FOREIGN INDIVIDUALS,Equity,5000000,5000000,0",
            "14-11-2025,T-BILLS / SUKUK,MUTUAL FUNDS,Debt,8000000000,0,8000000000",
        ],
    )
    lipi = _write_flow_file(
        tmp_path / "lipi.csv",
        [
            "14-11-2025,COMMERCIAL BANKS,MUTUAL FUNDS,Equity,5000000,6000000,-1000000",
            "14-11-2025,COMMERCIAL BANKS,BANKS / DFI,Equity,5000000,5000000,0",
            "14-11-2025,COMMERCIAL BANKS,INSURANCE COMPANIES,Equity,5000000,5000000,0",
            "14-11-2025,COMMERCIAL BANKS,COMPANIES,Equity,5000000,5000000,0",
            "14-11-2025,COMMERCIAL BANKS,BROKER PROPRIETARY TRADING,Equity,5000000,5000000,0",
            "14-11-2025,COMMERCIAL BANKS,INDIVIDUALS,Equity,5000000,5000000,0",
            "14-11-2025,COMMERCIAL BANKS,NBFC,Equity,5000000,5000000,0",
            "14-11-2025,COMMERCIAL BANKS,OTHERS,Equity,5000000,5000000,0",
        ],
    )
    output = tmp_path / "merged.csv"

    report = merge_nccpl_exports(tmp_path, output_path=output)

    assert report.files_read == [fipi, lipi] or set(report.files_read) == {fipi, lipi}
    assert report.rows_written == 11
    assert report.groups == 1
    assert report.adjusted_groups == 0

    flows, _ = read_nccpl_flows(output)
    assert len(flows) == 11
    assert set(flows["cohort"]) == set(COHORTS)
    assert flows.groupby(["date", "sector"])["net_pkr"].sum().abs().max() == 0.0

    raw = pd.read_csv(output)
    assert set(raw["Market Type"]) == {"Equity"}
    assert set(raw["Client Type"]) == set(COHORTS)
    assert "T-BILLS / SUKUK" not in set(raw["Sector"])


def test_merge_fills_missing_cohorts_and_rebalances(tmp_path: Path):
    _write_flow_file(
        tmp_path / "fipi.csv",
        [
            "14-11-2025,CEMENT,FOREIGN CORPORATES,Equity,6000000,5000000,1000000",
        ],
    )
    _write_flow_file(
        tmp_path / "lipi.csv",
        [
            "14-11-2025,CEMENT,MUTUAL FUNDS,Equity,5000000,5500000,-500000",
        ],
    )
    output = tmp_path / "merged.csv"

    report = merge_nccpl_exports(tmp_path, output_path=output)

    assert report.rows_written == 11
    assert report.adjusted_groups == 1

    flows, _ = read_nccpl_flows(output)
    assert set(flows["cohort"]) == set(COHORTS)
    assert flows["net_pkr"].sum() == 0.0
    assert flows["buy_pkr"].sum() == flows["sell_pkr"].sum()
    assert flows.groupby(["date", "sector"])["net_pkr"].sum().abs().max() < 1e-9


def test_merge_ignores_price_tables(tmp_path: Path):
    _write_flow_file(
        tmp_path / "fipi.csv",
        [
            "14-11-2025,CEMENT,FOREIGN CORPORATES,Equity,6000000,5000000,1000000",
            "14-11-2025,CEMENT,OTHERS,Equity,5000000,6000000,-1000000",
        ],
    )
    (tmp_path / "prices.csv").write_text(
        "Trade Date,Sector,Open,High,Low,Close,Volume\n"
        "14-11-2025,CEMENT,100,101,99,100,1000\n",
        encoding="utf-8",
    )
    output = tmp_path / "merged.csv"

    report = merge_nccpl_exports(tmp_path, output_path=output)

    assert report.rows_written == 11
    assert report.tables_read == 1


def test_merge_rejects_folder_without_flow_tables(tmp_path: Path):
    (tmp_path / "prices.csv").write_text(
        "Trade Date,Sector,Open,High,Low,Close,Volume\n"
        "14-11-2025,CEMENT,100,101,99,100,1000\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="No NCCPL flow tables"):
        merge_nccpl_exports(tmp_path, output_path=tmp_path / "merged.csv")


def test_merge_rejects_missing_folder(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="staging folder"):
        merge_nccpl_exports(tmp_path / "missing", output_path=tmp_path / "merged.csv")
