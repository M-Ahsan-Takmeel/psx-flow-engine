"""Offline tests for the PSX price fetcher and NCCPL FIPI/LIPI merger."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import requests

from src.config import (
    COHORTS,
    PSX_PORTAL_URL,
    PSX_SECTOR_BASKETS,
    PSX_TOKEN_HEADER,
    TARGET_SECTORS,
)
from src.fetch_real_data import (
    RAW_PRICE_HEADERS,
    PsxFetchError,
    PsxPayloadError,
    aggregate_sector_baskets,
    extract_psx_token,
    fetch_psx_historical,
    fetch_psx_token,
    fetch_sector_prices,
    merge_nccpl_exports,
    parse_psx_historical_html,
)
from src.nccpl_parser import read_nccpl_flows, read_psx_prices

FLOW_HEADER = (
    "Trade Date,Sector,Client Type,Market Type,"
    "Buy Value (PKR),Sell Value (PKR),Net Value (PKR)"
)

EXPECTED_BASKETS = {
    "Commercial Banks": ["MEBL", "MCB", "UBL", "HBL", "BAHL"],
    "Oil & Gas Exploration": ["OGDC", "PPL", "POL", "MARI"],
    "Cement": ["LUCK", "DGKC", "MLCF", "FCCL", "CHCC"],
    "Fertilizer": ["FFC", "EFERT", "FATIMA"],
    "Technology & Communication": ["SYS", "TRG", "AIRLINK", "PTC"],
    "Power Generation": ["HUBC", "LPL", "NCPL"],
    "Oil & Gas Marketing": ["PSO", "APL", "WAFI", "SNGP"],
}


# ---------------------------------------------------------------------------
# Fakes / helpers
# ---------------------------------------------------------------------------


class FakeResponse:
    def __init__(self, text: str = "", *, status_code: int = 200):
        self.text = text
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


TOKEN_ONE = "TEST_TOKEN_one_abcdefghijklmnopqrstuvwxyz0123456789"
TOKEN_TWO = "TEST_TOKEN_two_abcdefghijklmnopqrstuvwxyz0123456789"


def _token_html(token: str = TOKEN_ONE) -> str:
    return (
        "<html><head><script>"
        'window.__ps = {"lc":"en","tz":"Asia/Karachi",'
        f'"_k":"{token}","rv":"1"}};'
        "</script></head><body></body></html>"
    )


class FakeSession:
    """Maps ``POST /historical`` form symbols to fake responses.

    ``get`` serves the portal page containing the request token.  Both
    ``token_html`` and per-symbol post responses may be lists, so tests can
    simulate token rotation and a 403 followed by a successful retry.
    """

    def __init__(
        self,
        responses: dict[str, object],
        *,
        token_html: str | list[str] = _token_html(),
        token_status: int = 200,
    ):
        self.responses = responses
        self.token_pages = (
            list(token_html) if isinstance(token_html, list) else [token_html]
        )
        self.token_status = token_status
        self.calls: list[tuple[str, dict, dict, float, dict | None]] = []
        self.get_calls: list[tuple[str, dict, float, dict | None]] = []

    def get(self, url: str, *, headers=None, timeout=None, proxies=None):
        self.get_calls.append((url, headers or {}, timeout, proxies))
        if len(self.token_pages) > 1:
            page = self.token_pages.pop(0)
        else:
            page = self.token_pages[0]
        if isinstance(page, Exception):
            raise page
        return FakeResponse(page, status_code=self.token_status)

    def post(self, url: str, *, data=None, headers=None, timeout=None, proxies=None):
        self.calls.append((url, data or {}, headers or {}, timeout, proxies))
        symbol = (data or {}).get("symbol", "")
        response = self.responses[symbol]
        if isinstance(response, list):
            response = response.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def _historical_html(close: float = 100.0, volume: int = 1_000) -> str:
    return f"""<!DOCTYPE html>
<html><body>
<table class="table table-striped">
  <thead>
    <tr><th>TIME</th><th>OPEN</th><th>HIGH</th><th>LOW</th><th>CLOSE</th><th>VOLUME</th></tr>
  </thead>
  <tbody>
    <tr>
      <td>Nov 17, 2025</td><td>{close + 1:g}</td><td>{close + 2:g}</td>
      <td>{close:g}</td><td>{close + 1:g}</td><td>{volume + 100:,}</td>
    </tr>
    <tr>
      <td>Nov 14, 2025</td><td>{close - 1:g}</td><td>{close + 1:g}</td>
      <td>{close - 2:g}</td><td>{close:g}</td><td>{volume:,}</td>
    </tr>
  </tbody>
</table>
</body></html>"""


def _write_flow_file(path: Path, rows: list[str]) -> Path:
    path.write_text("\n".join([FLOW_HEADER, *rows]) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# PSX historical table parsing
# ---------------------------------------------------------------------------


def test_sector_baskets_match_requested_constituents():
    assert PSX_SECTOR_BASKETS == EXPECTED_BASKETS
    assert set(PSX_SECTOR_BASKETS) == set(TARGET_SECTORS)


def test_parse_historical_table_calculates_turnover_and_sorts():
    prices = parse_psx_historical_html(
        _historical_html(), sector="Commercial Banks", symbol="MEBL"
    )

    assert len(prices) == 2
    assert list(prices["date"]) == [
        pd.Timestamp("2025-11-14"),
        pd.Timestamp("2025-11-17"),
    ]
    assert set(prices["sector"]) == {"Commercial Banks"}
    assert set(prices["symbol"]) == {"MEBL"}
    assert prices["volume"].tolist() == [1_000.0, 1_100.0]
    assert prices["total_traded_value_pkr"].tolist() == [100_000.0, 111_100.0]


def test_parse_historical_table_handles_extra_columns_and_header_case():
    html = """
    <table>
      <tr><th>Time</th><th>Open</th><th>High</th><th>Low</th><th>Close</th>
          <th>Volume</th><th>Change</th></tr>
      <tr><td>14-Nov-2025</td><td>99</td><td>101</td><td>98</td>
          <td>100</td><td>1,000</td><td>+1.0</td></tr>
    </table>
    """

    prices = parse_psx_historical_html(html, sector="Cement", symbol="LUCK")

    assert len(prices) == 1
    assert prices.loc[0, "close"] == 100.0
    assert prices.loc[0, "total_traded_value_pkr"] == 100_000.0


def test_parse_historical_html_without_table_is_rejected():
    with pytest.raises(PsxPayloadError, match="no PSX historical table"):
        parse_psx_historical_html(
            "<html><body>blocked</body></html>",
            sector="Commercial Banks",
            symbol="MEBL",
        )


def test_parse_historical_html_skips_rows_with_invalid_close():
    html = """
    <table>
      <tr><th>TIME</th><th>OPEN</th><th>HIGH</th><th>LOW</th><th>CLOSE</th><th>VOLUME</th></tr>
      <tr><td>Nov 14, 2025</td><td>99</td><td>101</td><td>98</td><td>100</td><td>1,000</td></tr>
      <tr><td>Nov 17, 2025</td><td>-</td><td>-</td><td>-</td><td>-</td><td>0</td></tr>
    </table>
    """

    prices = parse_psx_historical_html(html, sector="Cement", symbol="LUCK")

    assert len(prices) == 1
    assert prices.loc[0, "date"] == pd.Timestamp("2025-11-14")


# ---------------------------------------------------------------------------
# Network layer (fake session, no live internet)
# ---------------------------------------------------------------------------


def test_extract_psx_token_from_page():
    assert extract_psx_token(_token_html(TOKEN_ONE)) == TOKEN_ONE


@pytest.mark.parametrize(
    "html",
    [
        "",
        "<html><body>no token here</body></html>",
        '<script>window.__ps = {"lc":"en"};</script>',
        '<script>window.__ps = {_k: broken};</script>',
        '<script>window.__ps = {"_k":"too-short"};</script>',
    ],
)
def test_extract_psx_token_rejects_missing_or_malformed(html):
    assert extract_psx_token(html) is None


def test_fetch_psx_token_loads_portal_page_and_forwards_proxy():
    session = FakeSession({}, token_html=_token_html(TOKEN_ONE))
    proxy = "http://proxy.internal:8080"

    token = fetch_psx_token(session=session, timeout=9, max_retries=0, proxy=proxy)

    assert token == TOKEN_ONE
    url, headers, timeout, proxies = session.get_calls[0]
    assert url == PSX_PORTAL_URL
    assert timeout == 9
    assert proxies == {"http": proxy, "https": proxy}
    assert "X-Requested-With" not in headers
    assert "Mozilla/5.0" in headers["User-Agent"]


def test_fetch_psx_token_returns_none_for_page_without_token():
    session = FakeSession({}, token_html="<html><body>maintenance</body></html>")

    assert fetch_psx_token(session=session, max_retries=0) is None


def test_fetch_psx_historical_posts_form_and_headers():
    session = FakeSession({"MEBL": FakeResponse(_historical_html())})

    html = fetch_psx_historical("MEBL", session=session, timeout=7.5, max_retries=0)

    assert "TIME" in html
    url, data, headers, timeout, proxies = session.calls[0]
    assert url == "https://dps.psx.com.pk/historical"
    assert data == {"symbol": "MEBL"}
    assert timeout == 7.5
    assert proxies is None
    assert headers["X-Requested-With"] == "XMLHttpRequest"
    assert headers["Referer"] == "https://dps.psx.com.pk/historical"
    assert headers[PSX_TOKEN_HEADER] == TOKEN_ONE
    assert "Mozilla/5.0" in headers["User-Agent"]
    assert session.get_calls[0][0] == PSX_PORTAL_URL


def test_fetch_psx_historical_refreshes_token_after_403():
    session = FakeSession(
        {
            "MEBL": [
                FakeResponse("", status_code=403),
                FakeResponse(_historical_html()),
            ]
        },
        token_html=[_token_html(TOKEN_ONE), _token_html(TOKEN_TWO)],
    )

    html = fetch_psx_historical("MEBL", session=session, max_retries=0)

    assert "TIME" in html
    assert len(session.calls) == 2
    assert session.calls[0][2][PSX_TOKEN_HEADER] == TOKEN_ONE
    assert session.calls[1][2][PSX_TOKEN_HEADER] == TOKEN_TWO
    assert len(session.get_calls) == 2


def test_fetch_psx_historical_sends_no_token_header_when_page_lacks_one():
    session = FakeSession(
        {"MEBL": FakeResponse(_historical_html())},
        token_html="<html><body>no token</body></html>",
    )

    fetch_psx_historical("MEBL", session=session, max_retries=0)

    assert PSX_TOKEN_HEADER not in session.calls[0][2]


def test_fetch_psx_historical_forwards_proxy():
    session = FakeSession({"MEBL": FakeResponse(_historical_html())})
    proxy = "http://proxy.internal:8080"

    fetch_psx_historical("MEBL", session=session, max_retries=0, proxy=proxy)

    assert session.calls[0][4] == {"http": proxy, "https": proxy}


def test_fetch_psx_historical_explains_http_403():
    session = FakeSession({"MEBL": FakeResponse("", status_code=403)})

    with pytest.raises(PsxFetchError, match="403.*proxy"):
        fetch_psx_historical("MEBL", session=session, max_retries=0)


def test_fetch_psx_historical_raises_on_http_error():
    session = FakeSession({"MEBL": FakeResponse("error", status_code=500)})

    with pytest.raises(PsxFetchError, match="HTTP 500"):
        fetch_psx_historical("MEBL", session=session, max_retries=0)


# ---------------------------------------------------------------------------
# Sector basket aggregation
# ---------------------------------------------------------------------------


def test_aggregate_sector_baskets_turnover_weights_and_base_1000():
    constituents = pd.DataFrame(
        [
            {
                "date": "2025-11-14",
                "sector": "Commercial Banks",
                "symbol": "AAA",
                "open": 90,
                "high": 100,
                "low": 80,
                "close": 100,
                "volume": 10,
                "total_traded_value_pkr": 1_000,
            },
            {
                "date": "2025-11-14",
                "sector": "Commercial Banks",
                "symbol": "BBB",
                "open": 180,
                "high": 220,
                "low": 170,
                "close": 200,
                "volume": 5,
                "total_traded_value_pkr": 1_000,
            },
            {
                "date": "2025-11-17",
                "sector": "Commercial Banks",
                "symbol": "AAA",
                "open": 100,
                "high": 110,
                "low": 90,
                "close": 110,
                "volume": 10,
                "total_traded_value_pkr": 1_100,
            },
            {
                "date": "2025-11-17",
                "sector": "Commercial Banks",
                "symbol": "BBB",
                "open": 200,
                "high": 240,
                "low": 190,
                "close": 220,
                "volume": 10,
                "total_traded_value_pkr": 2_200,
            },
            {
                "date": "2025-11-14",
                "sector": "Cement",
                "symbol": "CCC",
                "open": 190,
                "high": 210,
                "low": 180,
                "close": 200,
                "volume": 10,
                "total_traded_value_pkr": 2_000,
            },
            {
                "date": "2025-11-17",
                "sector": "Cement",
                "symbol": "CCC",
                "open": 200,
                "high": 230,
                "low": 190,
                "close": 220,
                "volume": 10,
                "total_traded_value_pkr": 2_200,
            },
        ]
    )

    prices = aggregate_sector_baskets(constituents)

    banks = prices[prices["sector"] == "Commercial Banks"].reset_index(drop=True)
    cement = prices[prices["sector"] == "Cement"].reset_index(drop=True)

    assert banks.loc[0, "close"] == pytest.approx(1_000.0)
    assert banks.loc[0, "open"] == pytest.approx(900.0)
    assert banks.loc[0, "high"] == pytest.approx(1_066.6667)
    assert banks.loc[0, "low"] == pytest.approx(833.3333)
    assert banks.loc[0, "volume"] == 15
    assert banks.loc[0, "total_traded_value_pkr"] == 2_000
    # Both constituents rose 10% on the second day, so the chain-linked index
    # rises 10% regardless of how turnover shifted between them.
    assert banks.loc[1, "close"] == pytest.approx(1_100.0)
    assert banks.loc[1, "open"] == pytest.approx(1_000.0)
    assert banks.loc[1, "high"] == pytest.approx(1_150.0)
    assert banks.loc[1, "low"] == pytest.approx(925.0)
    assert banks.loc[1, "volume"] == 20
    assert banks.loc[1, "total_traded_value_pkr"] == 3_300

    assert cement.loc[0, "close"] == pytest.approx(1_000.0)
    assert cement.loc[1, "close"] == pytest.approx(1_100.0)


def test_aggregate_sector_baskets_uses_equal_weights_when_turnover_is_zero():
    constituents = pd.DataFrame(
        [
            {
                "date": "2025-11-14",
                "sector": "Cement",
                "symbol": "AAA",
                "open": 100,
                "high": 110,
                "low": 80,
                "close": 100,
                "volume": 0,
                "total_traded_value_pkr": 0,
            },
            {
                "date": "2025-11-14",
                "sector": "Cement",
                "symbol": "BBB",
                "open": 200,
                "high": 210,
                "low": 180,
                "close": 200,
                "volume": 0,
                "total_traded_value_pkr": 0,
            },
        ]
    )

    prices = aggregate_sector_baskets(constituents)

    assert len(prices) == 1
    assert prices.loc[0, "close"] == pytest.approx(1_000.0)
    assert prices.loc[0, "open"] == pytest.approx(1_000.0)
    assert prices.loc[0, "volume"] == 0


def test_aggregate_sector_baskets_chains_returns_across_turnover_weight_shift():
    """Flat constituents cannot move the index just because turnover rotates."""
    constituents = pd.DataFrame(
        [
            {
                "date": "2025-11-14",
                "sector": "Commercial Banks",
                "symbol": "AAA",
                "open": 100,
                "high": 100,
                "low": 100,
                "close": 100,
                "volume": 10,
                "total_traded_value_pkr": 1_000,
            },
            {
                "date": "2025-11-14",
                "sector": "Commercial Banks",
                "symbol": "BBB",
                "open": 200,
                "high": 200,
                "low": 200,
                "close": 200,
                "volume": 5,
                "total_traded_value_pkr": 1_000,
            },
            {
                "date": "2025-11-17",
                "sector": "Commercial Banks",
                "symbol": "AAA",
                "open": 100,
                "high": 100,
                "low": 100,
                "close": 100,
                "volume": 1,
                "total_traded_value_pkr": 100,
            },
            {
                "date": "2025-11-17",
                "sector": "Commercial Banks",
                "symbol": "BBB",
                "open": 200,
                "high": 200,
                "low": 200,
                "close": 200,
                "volume": 100,
                "total_traded_value_pkr": 20_000,
            },
        ]
    )

    prices = aggregate_sector_baskets(constituents)

    assert prices["close"].tolist() == pytest.approx([1_000.0, 1_000.0])
    assert prices["open"].tolist() == pytest.approx([1_000.0, 1_000.0])
    assert prices["volume"].tolist() == [15.0, 101.0]
    assert prices["total_traded_value_pkr"].tolist() == [2_000.0, 20_100.0]


def test_aggregate_sector_baskets_requires_symbol_column():
    constituents = pd.DataFrame(
        [
            {
                "date": "2025-11-14",
                "sector": "Cement",
                "open": 100,
                "high": 110,
                "low": 90,
                "close": 100,
                "volume": 10,
                "total_traded_value_pkr": 1_000,
            }
        ]
    )

    with pytest.raises(ValueError, match="symbol"):
        aggregate_sector_baskets(constituents)


# ---------------------------------------------------------------------------
# Basket fetch integration (fake session, no live internet)
# ---------------------------------------------------------------------------


def test_fetch_sector_prices_uses_basket_and_writes_documented_schema(tmp_path: Path):
    basket = PSX_SECTOR_BASKETS["Commercial Banks"]
    session = FakeSession({symbol: FakeResponse(_historical_html()) for symbol in basket})
    sleeps: list[float] = []

    prices, failures = fetch_sector_prices(
        sectors=["Commercial Banks"],
        output_path=tmp_path / "psx_sector_prices.csv",
        session=session,
        delay=1.5,
        max_retries=0,
        sleep=sleeps.append,
    )

    assert failures == []
    assert len(session.calls) == len(basket)
    assert len(session.get_calls) == 1
    assert all(call[2][PSX_TOKEN_HEADER] == TOKEN_ONE for call in session.calls)
    assert sleeps == [1.5] * (len(basket) - 1)
    assert len(prices) == 2

    first, second = prices.iloc[0], prices.iloc[1]
    assert first["close"] == pytest.approx(1_000.0)
    assert first["volume"] == len(basket) * 1_000
    assert first["total_traded_value_pkr"] == len(basket) * 100_000
    assert second["close"] == pytest.approx(1_010.0)
    assert second["volume"] == len(basket) * 1_100
    assert second["total_traded_value_pkr"] == pytest.approx(len(basket) * 111_100)

    target = tmp_path / "psx_sector_prices.csv"
    assert target.exists()
    assert target.read_text(encoding="utf-8").splitlines()[0] == ",".join(RAW_PRICE_HEADERS)

    parsed = read_psx_prices(target)
    assert len(parsed) == 2
    assert set(parsed["sector"]) == {"Commercial Banks"}


def test_fetch_sector_prices_skips_failed_constituent(tmp_path: Path):
    basket = PSX_SECTOR_BASKETS["Commercial Banks"]
    responses: dict[str, object] = {
        symbol: FakeResponse(_historical_html()) for symbol in basket[1:]
    }
    responses[basket[0]] = requests.ConnectionError("network down")
    session = FakeSession(responses)

    prices, failures = fetch_sector_prices(
        sectors=["Commercial Banks"],
        output_path=tmp_path / "prices.csv",
        session=session,
        delay=0,
        max_retries=0,
        sleep=lambda _: None,
    )

    assert len(failures) == 1
    assert basket[0] in failures[0]
    assert len(prices) == 2
    assert prices.iloc[0]["volume"] == (len(basket) - 1) * 1_000
    assert prices.iloc[0]["total_traded_value_pkr"] == (len(basket) - 1) * 100_000


def test_fetch_sector_prices_raises_when_all_constituents_fail(tmp_path: Path):
    basket = PSX_SECTOR_BASKETS["Commercial Banks"]
    session = FakeSession(
        {symbol: requests.ConnectionError("down") for symbol in basket}
    )

    with pytest.raises(PsxFetchError, match="No PSX price rows"):
        fetch_sector_prices(
            sectors=["Commercial Banks"],
            output_path=tmp_path / "prices.csv",
            session=session,
            delay=0,
            max_retries=0,
            sleep=lambda _: None,
        )


def test_fetch_sector_prices_forwards_proxy_and_flags_blocked_network(tmp_path: Path):
    basket = PSX_SECTOR_BASKETS["Commercial Banks"]
    session = FakeSession({symbol: FakeResponse("", status_code=403) for symbol in basket})
    proxy = "http://proxy.internal:8080"

    with pytest.raises(PsxFetchError, match="HTTP 403.*--proxy"):
        fetch_sector_prices(
            sectors=["Commercial Banks"],
            output_path=tmp_path / "prices.csv",
            session=session,
            delay=0,
            max_retries=0,
            sleep=lambda _: None,
            proxy=proxy,
        )

    assert {call[4]["https"] for call in session.calls} == {proxy}


def test_fetch_sector_prices_rejects_unknown_sector(tmp_path: Path):
    with pytest.raises(ValueError, match="Unknown sector"):
        fetch_sector_prices(
            sectors=["Shipping"],
            output_path=tmp_path / "prices.csv",
            session=FakeSession({}),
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


# ---------------------------------------------------------------------------
# NCCPL Sector Wise date-range exports
# ---------------------------------------------------------------------------

RANGE_HEADER = (
    '"CLIENT TYPE","SEC CODE","SECTOR NAME","MARKET TYPE","BUY VOLUME",'
    '"BUY VALUE - PKR","SELL VOLUME","SELL VALUE - PKR","NET VOLUME",'
    '"NET VALUE - PKR","USD"'
)


def _range_flow_row(client: str, sector: str, buy_pkr: str, sell_pkr: str, net: str) -> str:
    return (
        f'"{client}","S0005","{sector}","REG","1","{buy_pkr}","1","{sell_pkr}",'
        f'"1","{net}","1"'
    )


def _range_grand_total(net_volume: str, net_value: str) -> str:
    return (
        f'"","---","---","GRAND-TOTAL","1","1","1","1",'
        f'"{net_volume}","{net_value}","1"'
    )


def _write_range_export(path: Path, blocks: list[list[str]]) -> Path:
    lines = [RANGE_HEADER]
    for block in blocks:
        lines.extend(block)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_price_calendar(path: Path, dates: list[str]) -> Path:
    lines = ["Trade Date,Sector,Open,High,Low,Close,Volume,Total Traded Value (PKR)"]
    for date in dates:
        lines.append(f"{date},Commercial Banks,100,101,99,100,1000,100000")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_merge_dates_range_exports_from_psx_calendar(tmp_path: Path):
    staging = tmp_path / "nccpl"
    staging.mkdir()
    _write_price_calendar(tmp_path / "psx_sector_prices.csv", ["2025-01-01", "2025-01-02"])
    _write_range_export(
        staging / "fipi_sector_wise_2025-01-01_2025-01-02.csv",
        [
            [
                _range_flow_row(
                    "FOREIGN CORPORATES", "Commercial Banks", "6000000", "5000000", "1000000"
                ),
                _range_grand_total("1000000", "1000000"),
            ],
            [
                _range_flow_row(
                    "FOREIGN CORPORATES", "Commercial Banks", "7000000", "5000000", "2000000"
                ),
                _range_grand_total("2000000", "2000000"),
            ],
        ],
    )
    _write_range_export(
        staging / "lipi_sector_wise_2025-01-01_2025-01-02.csv",
        [
            [
                _range_flow_row(
                    "MUTUAL FUNDS", "Commercial Banks", "5000000", "6000000", "(1000000)"
                ),
                _range_grand_total("(1000000)", "(1000000)"),
            ],
            [
                _range_flow_row(
                    "MUTUAL FUNDS", "Commercial Banks", "5000000", "7000000", "(2000000)"
                ),
                _range_grand_total("(2000000)", "(2000000)"),
            ],
        ],
    )
    output = tmp_path / "merged.csv"

    report = merge_nccpl_exports(staging, output_path=output)

    assert report.rows_written == 22
    assert report.groups == 2
    assert report.adjusted_groups == 0

    flows, _ = read_nccpl_flows(output)
    assert set(flows["date"].dt.strftime("%Y-%m-%d")) == {"2025-01-01", "2025-01-02"}
    assert set(flows["cohort"]) == set(COHORTS)
    assert flows.groupby(["date", "sector"])["net_pkr"].sum().abs().max() == 0.0
    foreign = flows[flows["cohort"] == "Foreign Corporates"].set_index("date")["net_pkr"]
    assert foreign[pd.Timestamp("2025-01-01")] == 1_000_000
    assert foreign[pd.Timestamp("2025-01-02")] == 2_000_000


def test_merge_range_exports_requires_price_calendar(tmp_path: Path):
    staging = tmp_path / "nccpl"
    staging.mkdir()
    _write_range_export(
        staging / "fipi_sector_wise_2025-01-01_2025-01-01.csv",
        [
            [
                _range_flow_row(
                    "FOREIGN CORPORATES", "Commercial Banks", "6000000", "5000000", "1000000"
                ),
                _range_grand_total("1000000", "1000000"),
            ]
        ],
    )

    with pytest.raises(FileNotFoundError, match="PSX session dates"):
        merge_nccpl_exports(
            staging,
            output_path=tmp_path / "merged.csv",
            prices_path=tmp_path / "missing_prices.csv",
        )
