"""Fetch real PSX prices and stage NCCPL FIPI/LIPI exports.

Two independent jobs live here, both driven from the command line:

``--fetch-prices``
    POST each symbol in ``PSX_SECTOR_BASKETS`` to the PSX data portal's
    historical page, parse the returned HTML table, and build a
    turnover-weighted sector index.  Results are written to
    ``data/raw/psx_sector_prices.csv`` in the schema documented in
    ``README.md``.  Requests use browser headers, a polite delay and bounded
    retries; a failed symbol is logged and skipped so one bad constituent
    cannot abort the whole run.

    Since 2026-09-24 the portal rejects data requests without an ``X-Req-Id``
    request token.  The token is embedded in every HTML page as
    ``window.__ps._k``; this module fetches it once per run, sends it on every
    historical POST, and refreshes it once if a request is rejected with HTTP
    403.  ``--proxy`` (or the standard ``HTTPS_PROXY`` environment variable)
    routes both the token fetch and the data requests through a proxy, keeping
    them on the same egress IP.

``--merge-nccpl-dir``
    Read every FIPI/LIPI CSV/XLSX file in a folder, canonicalise the columns,
    tag all rows as ``Equity``, combine both sides, fill missing cohorts with
    zero, and force each ``(date, sector)`` block to net to zero before writing
    ``data/raw/nccpl_fipi_lipi.csv``.  The result is re-parsed with
    :mod:`src.nccpl_parser` as a final validation step.

Examples
--------
    .venv/bin/python -m src.fetch_real_data --fetch-prices
    .venv/bin/python -m src.fetch_real_data --merge-nccpl-dir data/raw/nccpl
    .venv/bin/python -m src.fetch_real_data --fetch-prices --merge-nccpl-dir data/raw/nccpl
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup
from src.config import (
    COHORTS,
    PSX_HISTORICAL_URL,
    PSX_MAX_RETRIES,
    PSX_PORTAL_URL,
    PSX_PROXY,
    PSX_REQUEST_DELAY_SECONDS,
    PSX_REQUEST_TIMEOUT_SECONDS,
    PSX_SECTOR_BASKETS,
    PSX_TOKEN_HEADER,
    PSX_USER_AGENT,
    RAW_DATA_DIR,
    TARGET_SECTORS,
)
from src.nccpl_parser import (
    FLOW_COLUMNS,
    PRICE_COLUMNS,
    classify_table,
    discover_raw_files,
    is_range_export,
    parse_flow_frame,
    parse_range_export_tables,
    read_nccpl_flows,
    read_psx_prices,
    read_tables,
)

LOGGER = logging.getLogger(__name__)

DEFAULT_PRICES_PATH: Path = RAW_DATA_DIR / "psx_sector_prices.csv"
DEFAULT_FLOWS_PATH: Path = RAW_DATA_DIR / "nccpl_fipi_lipi.csv"

RAW_FLOW_HEADERS = [
    "Trade Date",
    "Sector",
    "Client Type",
    "Market Type",
    "Buy Value (PKR)",
    "Sell Value (PKR)",
    "Net Value (PKR)",
]
RAW_PRICE_HEADERS = [
    "Trade Date",
    "Sector",
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    "Total Traded Value (PKR)",
]

_SUM_TOLERANCE = 1e-3
_RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class PsxFetchError(RuntimeError):
    """Raised when a PSX request cannot be completed."""


class PsxPayloadError(PsxFetchError):
    """Raised when a PSX response does not contain the expected history table."""


# ---------------------------------------------------------------------------
# Payload parsing
# ---------------------------------------------------------------------------

_DATE_KEYS = (
    "date",
    "trade_date",
    "trading_date",
    "timestamp",
    "time",
    "dt",
    "t",
)
_OPEN_KEYS = ("open", "open_price", "o")
_HIGH_KEYS = ("high", "high_price", "h")
_LOW_KEYS = ("low", "low_price", "l")
_CLOSE_KEYS = ("close", "close_price", "closing_price", "last", "price", "c")
_VOLUME_KEYS = ("volume", "vol", "traded_volume", "shares_traded", "quantity", "v")
_WRAPPER_KEYS = ("data", "timeseries", "result", "results", "rows", "points", "history")


def _normalise_key(value: object) -> str:
    """Lowercase, underscore-separated key used for defensive column matching."""
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def _find_column(frame: pd.DataFrame, aliases: tuple[str, ...]) -> str | None:
    for alias in aliases:
        if alias in frame.columns:
            return alias
    return None


def _to_numeric(series: pd.Series) -> pd.Series:
    """Parse numbers containing commas, currency text, or parentheses."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce").astype("float64")

    text = series.astype("string").str.strip()
    negative = text.str.match(r"^\(.*\)$", na=False)
    cleaned = (
        text.str.replace("\u00a0", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.replace("\u2212", "-", regex=False)
        .str.replace("\u2013", "-", regex=False)
        .str.replace(r"[^0-9.+\-]", "", regex=True)
    )
    values = pd.to_numeric(cleaned, errors="coerce")
    return values.where(~negative | values.isna(), -values.abs()).astype("float64")


def _epoch_to_timestamp(value: float) -> pd.Timestamp:
    unit = "ms" if abs(value) >= 1e11 else "s"
    return pd.to_datetime(value, unit=unit, errors="coerce")


def _parse_date_value(value: object) -> pd.Timestamp:
    if value is None:
        return pd.NaT
    if isinstance(value, float) and pd.isna(value):
        return pd.NaT
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return _epoch_to_timestamp(float(value))

    text = str(value).strip()
    if not text:
        return pd.NaT
    try:
        number = float(text.replace(",", ""))
    except ValueError:
        number = None
    if number is not None and 1e9 <= abs(number) <= 1e13:
        return _epoch_to_timestamp(number)

    try:
        parsed = pd.to_datetime(text, errors="coerce", format="mixed", dayfirst=True)
    except (TypeError, ValueError):
        parsed = pd.to_datetime(text, errors="coerce", dayfirst=True)
    if pd.isna(parsed):
        return pd.NaT
    return pd.Timestamp(parsed).normalize()


def _parse_date_series(series: pd.Series) -> pd.Series:
    parsed = [_parse_date_value(value) for value in series.tolist()]
    return pd.Series(parsed, index=series.index, dtype="datetime64[ns]")


def _empty_prices() -> pd.DataFrame:
    prices = pd.DataFrame({column: pd.Series(dtype="float64") for column in PRICE_COLUMNS})
    prices["date"] = pd.to_datetime(prices["date"])
    prices["sector"] = prices["sector"].astype("string")
    return prices


def _row_cells(row: Any) -> list[str]:
    return [cell.get_text(" ", strip=True) for cell in row.find_all(["th", "td"])]


def _find_history_table(soup: BeautifulSoup) -> tuple[list[str], list[Any]] | None:
    """Return ``(header_keys, data_rows)`` for the first matching history table."""
    required = {"open", "high", "low", "close", "volume"}
    for table in soup.find_all("table"):
        rows = table.find_all("tr")
        for index, row in enumerate(rows):
            header = [_normalise_key(cell) for cell in _row_cells(row)]
            if required <= set(header) and any(alias in header for alias in _DATE_KEYS):
                return header, rows[index + 1 :]
    return None


def parse_psx_historical_html(
    html: str,
    *,
    sector: str,
    symbol: str = "<unknown>",
) -> pd.DataFrame:
    """Parse the PSX ``POST /historical`` HTML table into tidy constituent prices.

    The table must expose ``TIME``, ``OPEN``, ``HIGH``, ``LOW``, ``CLOSE`` and
    ``VOLUME`` columns (case/whitespace insensitive).  Rows missing a date or
    close are dropped, missing OHLC fields fall back to close, and turnover is
    always ``close * volume`` for that constituent.
    """
    if not html or not str(html).strip():
        raise PsxPayloadError(f"{symbol}: PSX returned an empty historical response.")

    soup = BeautifulSoup(str(html), "html.parser")
    found = _find_history_table(soup)
    if found is None:
        raise PsxPayloadError(
            f"{symbol}: no PSX historical table with TIME/OPEN/HIGH/LOW/CLOSE/VOLUME "
            "columns was found."
        )
    header, data_rows = found

    records: list[dict[str, str]] = []
    for row in data_rows:
        cells = _row_cells(row)
        if len(cells) < len(header):
            continue
        records.append(dict(zip(header, cells)))

    if not records:
        return _empty_prices()

    frame = pd.DataFrame(records)
    date_col = _find_column(frame, _DATE_KEYS)
    close_col = _find_column(frame, _CLOSE_KEYS)
    if date_col is None or close_col is None:
        raise PsxPayloadError(
            f"{symbol}: historical table is missing a date or close column."
        )

    open_col = _find_column(frame, _OPEN_KEYS)
    high_col = _find_column(frame, _HIGH_KEYS)
    low_col = _find_column(frame, _LOW_KEYS)
    volume_col = _find_column(frame, _VOLUME_KEYS)

    close = _to_numeric(frame[close_col])
    volume = (
        _to_numeric(frame[volume_col]).fillna(0.0)
        if volume_col is not None
        else pd.Series(0.0, index=frame.index, dtype="float64")
    )

    out = pd.DataFrame(
        {
            "date": _parse_date_series(frame[date_col]),
            "sector": sector,
            "symbol": symbol,
            "open": _to_numeric(frame[open_col]) if open_col else close,
            "high": _to_numeric(frame[high_col]) if high_col else close,
            "low": _to_numeric(frame[low_col]) if low_col else close,
            "close": close,
            "volume": volume,
        }
    )
    out["total_traded_value_pkr"] = out["close"] * out["volume"]

    out = out.dropna(subset=["date", "close"])
    if out.empty:
        return _empty_prices()
    out = (
        out.sort_values("date")
        .drop_duplicates(subset=["date"], keep="last")
        .reset_index(drop=True)
    )
    return out[[*PRICE_COLUMNS, "symbol"]]


# ---------------------------------------------------------------------------
# Network access
# ---------------------------------------------------------------------------


# ``window.__ps`` is a flat JSON object on every PSX HTML page.  The regex is
# deliberately non-greedy: it stops at the first ``}`` followed by ``;`` or
# ``</script>``, which is how the portal emits it.
_PS_TOKEN_PATTERN = re.compile(
    r"window\.__ps\s*=\s*(\{.*?\})\s*(?:;|</script>)",
    re.DOTALL,
)
_TOKEN_PATTERN = re.compile(r"^[A-Za-z0-9_-]{16,}$")


def extract_psx_token(html: str) -> str | None:
    """Return ``window.__ps._k`` from a PSX page, or ``None`` if absent.

    The portal embeds its request token in every HTML page, for example::

        window.__ps = {"lc":"en","tz":"Asia/Karachi","_k":"...","rv":"1"};

    The value is sent as the ``X-Req-Id`` header on data requests.  A missing
    or malformed token returns ``None`` rather than raising, so the caller can
    fall back to a tokenless request or report an actionable error.
    """
    if not html:
        return None
    match = _PS_TOKEN_PATTERN.search(str(html))
    if match is None:
        return None
    try:
        payload = json.loads(match.group(1))
    except (TypeError, ValueError):
        return None
    token = payload.get("_k") if isinstance(payload, dict) else None
    if not isinstance(token, str) or _TOKEN_PATTERN.fullmatch(token) is None:
        return None
    return token


def fetch_psx_token(
    *,
    session: Any | None = None,
    timeout: float = PSX_REQUEST_TIMEOUT_SECONDS,
    max_retries: int = PSX_MAX_RETRIES,
    sleep: Any = time.sleep,
    portal_url: str = PSX_PORTAL_URL,
    proxy: str | None = None,
) -> str | None:
    """Fetch a PSX ``X-Req-Id`` token from the data portal's home page.

    The token fetch is a plain page load (no ``X-Requested-With`` header) and
    uses the same session, proxy and timeout as the subsequent data requests,
    because PSX may bind the token to the client IP.  Returns ``None`` when the
    page cannot be fetched or does not contain a token; callers can then either
    continue without the header or surface a clearer error.
    """
    client = session if session is not None else requests
    headers = {
        "User-Agent": PSX_USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": portal_url,
    }
    proxies = {"http": proxy, "https": proxy} if proxy else None

    for attempt in range(max_retries + 1):
        try:
            response = client.get(
                portal_url,
                headers=headers,
                timeout=timeout,
                proxies=proxies,
            )
        except requests.RequestException as exc:
            if attempt < max_retries:
                sleep(min(2**attempt, 5))
                continue
            LOGGER.warning("Could not fetch PSX request token: %s", exc)
            return None

        status = int(getattr(response, "status_code", 200))
        if status in _RETRYABLE_STATUS and attempt < max_retries:
            sleep(min(2**attempt, 5))
            continue
        if status != 200:
            LOGGER.warning(
                "Could not fetch PSX request token from %s: HTTP %s",
                portal_url,
                status,
            )
            return None

        token = extract_psx_token(getattr(response, "text", ""))
        if token is None:
            LOGGER.warning(
                "PSX token page did not contain a valid window.__ps._k token."
            )
        return token

    return None


def fetch_psx_historical(
    symbol: str,
    *,
    session: Any | None = None,
    token: str | None = None,
    timeout: float = PSX_REQUEST_TIMEOUT_SECONDS,
    max_retries: int = PSX_MAX_RETRIES,
    sleep: Any = time.sleep,
    url: str = PSX_HISTORICAL_URL,
    portal_url: str = PSX_PORTAL_URL,
    proxy: str | None = None,
) -> str:
    """POST one symbol to ``/historical`` and return the HTML history table.

    A request token is obtained automatically when *token* is omitted.  If the
    portal answers HTTP 403, the token is refreshed once and the POST is
    retried before failing; this covers the roughly five-minute token rotation
    without turning a normal expiry into a user-visible error.
    """
    client = session if session is not None else requests
    proxies = {"http": proxy, "https": proxy} if proxy else None

    active_token = token
    if active_token is None:
        active_token = fetch_psx_token(
            session=client,
            timeout=timeout,
            max_retries=max_retries,
            sleep=sleep,
            portal_url=portal_url,
            proxy=proxy,
        )

    auth_retry_used = False
    last_error: Exception | None = None
    attempt = 0
    while attempt <= max_retries:
        headers = {
            "User-Agent": PSX_USER_AGENT,
            "X-Requested-With": "XMLHttpRequest",
            "Referer": url,
        }
        if active_token:
            headers[PSX_TOKEN_HEADER] = active_token

        try:
            response = client.post(
                url,
                data={"symbol": symbol},
                headers=headers,
                timeout=timeout,
                proxies=proxies,
            )
        except requests.RequestException as exc:
            last_error = exc
            if attempt < max_retries:
                sleep(min(2**attempt, 5))
                attempt += 1
                continue
            break

        status = int(getattr(response, "status_code", 200))
        if status == 403 and not auth_retry_used:
            auth_retry_used = True
            refreshed = fetch_psx_token(
                session=client,
                timeout=timeout,
                max_retries=max_retries,
                sleep=sleep,
                portal_url=portal_url,
                proxy=proxy,
            )
            if refreshed is None:
                raise PsxFetchError(
                    f"{symbol}: PSX returned HTTP 403 and a fresh "
                    f"{PSX_TOKEN_HEADER} request token could not be obtained. "
                    "Retry in a minute; if the problem persists, route both the "
                    "token page and the data requests through --proxy / "
                    "PSX_PROXY / HTTPS_PROXY."
                )
            active_token = refreshed
            continue

        if status in _RETRYABLE_STATUS and attempt < max_retries:
            last_error = PsxFetchError(f"HTTP {status}")
            sleep(min(2**attempt, 5))
            attempt += 1
            continue
        if status == 403:
            raise PsxFetchError(
                f"{symbol}: PSX returned HTTP 403 (access denied) after "
                f"refreshing the {PSX_TOKEN_HEADER} request token. The token may "
                "be bound to a different egress IP, or the portal may be "
                "rate-limiting this network. Wait a minute and retry, or use "
                "--proxy / PSX_PROXY / HTTPS_PROXY."
            )
        if status >= 400:
            raise PsxFetchError(f"{symbol}: PSX returned HTTP {status}.")

        text = getattr(response, "text", "")
        if not text or not text.strip():
            raise PsxPayloadError(f"{symbol}: PSX returned an empty response.")
        return text

    raise PsxFetchError(f"{symbol}: could not fetch PSX historical data ({last_error}).")


def aggregate_sector_baskets(constituent_prices: pd.DataFrame) -> pd.DataFrame:
    """Build chain-linked, turnover-weighted sector indices from constituents.

    A simple daily weighted average of price levels is not a valid index: when
    turnover shifts between a high-priced and a low-priced constituent, the
    average level jumps even if every constituent is flat.  This function
    instead chains daily constituent returns:

    - each constituent's daily OHLC ratios are measured against its own
      previous close;
    - ratios are weighted by the constituent's previous-session turnover
      (falling back to the current session, then equal weights);
    - the sector index is compounded from its first close of ``1000.0``.

    Volume and turnover are still summed per ``(date, sector)``.  Rows for a
    constituent without a previous close are excluded from that date's return
    and the remaining weights are renormalised.
    """
    if constituent_prices.empty:
        return _empty_prices()

    required = [*PRICE_COLUMNS, "symbol"]
    missing = [column for column in required if column not in constituent_prices.columns]
    if missing:
        raise ValueError(f"Constituent prices are missing columns: {missing}.")

    frame = constituent_prices[required].copy()
    frame["date"] = pd.to_datetime(frame["date"])
    for field in PRICE_COLUMNS[2:]:
        frame[field] = pd.to_numeric(frame[field], errors="coerce")
    frame = frame.dropna(subset=["date", "sector", "symbol", "close"])
    if frame.empty:
        return _empty_prices()

    frame["volume"] = frame["volume"].fillna(0.0)
    frame["total_traded_value_pkr"] = frame["total_traded_value_pkr"].fillna(
        frame["close"] * frame["volume"]
    )
    for field in ("open", "high", "low"):
        frame[field] = frame[field].fillna(frame["close"])

    frame = (
        frame.sort_values(["sector", "symbol", "date"])
        .drop_duplicates(subset=["date", "sector", "symbol"], keep="last")
        .reset_index(drop=True)
    )

    weight = frame["total_traded_value_pkr"].where(
        frame["total_traded_value_pkr"] > 0,
        frame["close"] * frame["volume"],
    )
    frame["_weight"] = weight.where(weight > 0, 0.0)
    keys = ["date", "sector"]
    symbol_keys = ["sector", "symbol"]

    # Previous close and previous-session turnover for each constituent.
    frame["_prev_close"] = frame.groupby(symbol_keys, sort=False)["close"].shift(1)
    frame["_prev_weight"] = frame.groupby(symbol_keys, sort=False)["_weight"].shift(1)
    frame["_return_weight"] = (
        frame["_prev_weight"]
        .where(frame["_prev_weight"] > 0, frame["_weight"])
        .fillna(0.0)
    )
    valid_return = frame["_prev_close"].notna() & (frame["_prev_close"] > 0)
    frame["_valid_return"] = valid_return

    raw_weight_sum = (
        frame["_return_weight"]
        .where(valid_return, 0.0)
        .groupby([frame["date"], frame["sector"]])
        .transform("sum")
    )
    frame["_effective_weight"] = frame["_return_weight"].where(valid_return, 0.0)
    # If every constituent has zero turnover, fall back to equal weights.
    frame["_effective_weight"] = frame["_effective_weight"].where(
        raw_weight_sum > 0, 1.0
    ).where(valid_return, 0.0)

    for field in ("open", "high", "low", "close"):
        ratio = frame[field] / frame["_prev_close"]
        contribution = (ratio * frame["_effective_weight"]).fillna(0.0)
        frame[f"_{field}_ratio_weighted"] = contribution.groupby(
            [frame["date"], frame["sector"]]
        ).transform("sum")

    frame["_ratio_weight_sum"] = frame.groupby(keys)["_effective_weight"].transform(
        "sum"
    )

    # First-date base values use current-session turnover, or equal weights.
    frame["_current_weight_sum"] = frame.groupby(keys)["_weight"].transform("sum")
    frame["_base_weight"] = frame["_weight"].where(
        frame["_current_weight_sum"] > 0, 1.0
    )
    frame["_base_weight_sum"] = frame.groupby(keys)["_base_weight"].transform("sum")
    for field in ("open", "high", "low", "close"):
        contribution = frame[field] * frame["_base_weight"]
        frame[f"_{field}_base_weighted"] = contribution.groupby(
            [frame["date"], frame["sector"]]
        ).transform("sum")

    spec: dict[str, tuple[str, str]] = {
        "volume": ("volume", "sum"),
        "total_traded_value_pkr": ("total_traded_value_pkr", "sum"),
        "_ratio_weight_sum": ("_ratio_weight_sum", "first"),
        "_base_weight_sum": ("_base_weight_sum", "first"),
    }
    for field in ("open", "high", "low", "close"):
        spec[f"_{field}_ratio_weighted"] = (f"_{field}_ratio_weighted", "first")
        spec[f"_{field}_base_weighted"] = (f"_{field}_base_weighted", "first")

    grouped = frame.groupby(keys, as_index=False).agg(**spec)

    records: list[dict[str, Any]] = []
    for sector, sector_frame in grouped.groupby("sector", sort=False):
        sector_frame = sector_frame.sort_values("date").reset_index(drop=True)
        previous_close: float | None = None
        for _, row in sector_frame.iterrows():
            if previous_close is None:
                base_close = row["_close_base_weighted"] / row["_base_weight_sum"]
                if not pd.notna(base_close) or base_close <= 0:
                    base_close = 1.0
                scale = 1000.0 / base_close
                values = {
                    field: (
                        row[f"_{field}_base_weighted"]
                        / row["_base_weight_sum"]
                        * scale
                    )
                    for field in ("open", "high", "low")
                }
                values["close"] = 1000.0
            elif row["_ratio_weight_sum"] > 0:
                values = {
                    field: (
                        previous_close
                        * row[f"_{field}_ratio_weighted"]
                        / row["_ratio_weight_sum"]
                    )
                    for field in ("open", "high", "low", "close")
                }
            else:
                # No constituent had a usable previous close (for example the
                # first session after a long suspension): carry the level.
                values = {field: previous_close for field in ("open", "high", "low", "close")}

            records.append(
                {
                    "date": row["date"],
                    "sector": sector,
                    "open": values["open"],
                    "high": values["high"],
                    "low": values["low"],
                    "close": values["close"],
                    "volume": row["volume"],
                    "total_traded_value_pkr": row["total_traded_value_pkr"],
                }
            )
            previous_close = values["close"]

    return (
        pd.DataFrame.from_records(records, columns=PRICE_COLUMNS)
        .sort_values(["date", "sector"])
        .reset_index(drop=True)
    )


def write_price_csv(prices: pd.DataFrame, path: Path | str = DEFAULT_PRICES_PATH) -> Path:
    """Write tidy prices using the documented raw-file headers."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    out = prices.copy()
    out["Trade Date"] = pd.to_datetime(out["date"]).dt.strftime("%d-%m-%Y")
    out = out.rename(
        columns={
            "sector": "Sector",
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "volume": "Volume",
            "total_traded_value_pkr": "Total Traded Value (PKR)",
        }
    )
    out[RAW_PRICE_HEADERS].to_csv(target, index=False, float_format="%.2f")
    return target


def fetch_sector_prices(
    *,
    sectors: Sequence[str] | None = None,
    output_path: Path | str | None = DEFAULT_PRICES_PATH,
    session: Any | None = None,
    delay: float = PSX_REQUEST_DELAY_SECONDS,
    timeout: float = PSX_REQUEST_TIMEOUT_SECONDS,
    max_retries: int = PSX_MAX_RETRIES,
    sleep: Any = time.sleep,
    url: str = PSX_HISTORICAL_URL,
    portal_url: str = PSX_PORTAL_URL,
    proxy: str | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Fetch every sector basket and write the aggregated price CSV.

    One request token is fetched before the basket loop and reused for every
    constituent, which keeps the extra page load to a single request per run.
    Returns ``(prices, failures)``.  Individual symbols that fail are logged
    and skipped; :class:`PsxFetchError` is raised only when no constituent
    returns usable rows.
    """
    selected = list(sectors) if sectors is not None else list(TARGET_SECTORS)
    unknown = sorted(set(selected) - set(PSX_SECTOR_BASKETS))
    if unknown:
        raise ValueError(f"Unknown sector(s): {unknown}. Choose from {list(TARGET_SECTORS)}.")

    plan = [
        (sector, symbol)
        for sector in selected
        for symbol in PSX_SECTOR_BASKETS[sector]
    ]
    token = fetch_psx_token(
        session=session,
        timeout=timeout,
        max_retries=max_retries,
        sleep=sleep,
        portal_url=portal_url,
        proxy=proxy,
    )
    if token is not None:
        LOGGER.debug("Obtained PSX request token for this run.")

    frames: list[pd.DataFrame] = []
    failures: list[str] = []
    for index, (sector, symbol) in enumerate(plan):
        try:
            html = fetch_psx_historical(
                symbol,
                session=session,
                token=token,
                timeout=timeout,
                max_retries=max_retries,
                sleep=sleep,
                url=url,
                portal_url=portal_url,
                proxy=proxy,
            )
            frame = parse_psx_historical_html(html, sector=sector, symbol=symbol)
            if frame.empty:
                raise PsxPayloadError(f"{symbol}: table contained no usable rows.")
            frames.append(frame)
            LOGGER.info("Fetched %s constituent %s: %d session(s)", sector, symbol, len(frame))
        except PsxFetchError as exc:
            failures.append(f"{sector} ({symbol}): {exc}")
            LOGGER.warning("Skipping %s (%s): %s", sector, symbol, exc)

        if delay and index < len(plan) - 1:
            sleep(delay)

    if not frames:
        blocked = any("HTTP 403" in failure for failure in failures)
        hint = (
            " PSX returned HTTP 403 for every constituent; the X-Req-Id request "
            "token was rejected or the network is being rate-limited. Wait a "
            "minute and retry, or use --proxy / PSX_PROXY / HTTPS_PROXY so the "
            "token page and data requests share one egress IP."
            if blocked
            else ""
        )
        raise PsxFetchError(
            "No PSX price rows were fetched. Check the endpoint, network access, "
            f"or the symbols in PSX_SECTOR_BASKETS.{hint}"
        )

    prices = aggregate_sector_baskets(pd.concat(frames, ignore_index=True))
    if output_path is not None:
        target = write_price_csv(prices, output_path)
        LOGGER.info(
            "Wrote %d sector row(s) across %d sector(s) to %s",
            len(prices),
            prices["sector"].nunique(),
            target,
        )
    return prices, failures


# ---------------------------------------------------------------------------
# NCCPL FIPI/LIPI merge
# ---------------------------------------------------------------------------

_MARKET_COLUMN_ALIASES = {
    "market_type",
    "market",
    "market_segment",
    "board",
    "instrument_type",
}


@dataclass
class MergeReport:
    """Summary of a FIPI/LIPI staging run."""

    output_path: Path
    files_read: list[Path] = field(default_factory=list)
    tables_read: int = 0
    rows_in: int = 0
    rows_written: int = 0
    groups: int = 0
    adjusted_groups: int = 0


def _has_market_type_column(frame: pd.DataFrame) -> bool:
    return any(_normalise_key(column) in _MARKET_COLUMN_ALIASES for column in frame.columns)


def _parse_flow_table(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    prepared = frame.copy()
    if not _has_market_type_column(prepared):
        # The staging folder is equity-only by definition; add the column the
        # parser requires so debt/equity filtering remains explicit downstream.
        prepared["market_type"] = "Equity"
    parsed, _ = parse_flow_frame(prepared, source=source)
    parsed["market_type"] = "Equity"
    return parsed


def _complete_cohorts(flows: pd.DataFrame) -> pd.DataFrame:
    """Ensure every ``(date, sector)`` block has one row per canonical cohort."""
    if flows.empty:
        return flows[["date", "sector", "cohort", "buy_pkr", "sell_pkr", "net_pkr"]].copy()
    pairs = (
        flows[["date", "sector"]]
        .drop_duplicates()
        .sort_values(["date", "sector"])
        .reset_index(drop=True)
    )
    cohort_count = len(COHORTS)
    pair_count = len(pairs)
    full_index = pd.MultiIndex.from_arrays(
        [
            np.repeat(pairs["date"].to_numpy(), cohort_count),
            np.repeat(pairs["sector"].to_numpy(), cohort_count),
            np.tile(np.asarray(COHORTS, dtype=object), pair_count),
        ],
        names=["date", "sector", "cohort"],
    )
    if not flows.set_index(["date", "sector", "cohort"]).index.is_unique:
        raise AssertionError("Flow rows must be unique before completing cohorts.")
    completed = (
        flows.set_index(["date", "sector", "cohort"])[["buy_pkr", "sell_pkr", "net_pkr"]]
        .reindex(full_index, fill_value=0.0)
        .reset_index()
    )
    completed["buy_pkr"] = completed["buy_pkr"].astype("float64")
    completed["sell_pkr"] = completed["sell_pkr"].astype("float64")
    completed["net_pkr"] = completed["net_pkr"].astype("float64")
    return completed


def _balance_flows(flows: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Force each ``(date, sector)`` block to net to zero.

    The residual is absorbed by the cohort with the largest gross flow, on the
    buy side for a shortfall and on the sell side for an excess.  This keeps
    both gross values non-negative.
    """
    balanced = flows.copy()
    if balanced.empty:
        return balanced, 0
    group_keys = [balanced["date"], balanced["sector"]]
    residual_by_row = balanced.groupby(group_keys, sort=False)["net_pkr"].transform("sum")
    nonzero = residual_by_row.abs() > 1e-9
    if not nonzero.any():
        return balanced, 0

    gross = balanced["buy_pkr"] + balanced["sell_pkr"]
    target_by_group = gross.groupby(group_keys, sort=False).idxmax()
    group_residual = (
        balanced.loc[nonzero]
        .groupby(["date", "sector"], sort=False)["net_pkr"]
        .sum()
    )
    targets = target_by_group.reindex(group_residual.index)
    residuals = group_residual.to_numpy(dtype=float)
    excess = residuals > 0

    sell_values = balanced.loc[targets, "sell_pkr"].to_numpy(dtype=float).copy()
    buy_values = balanced.loc[targets, "buy_pkr"].to_numpy(dtype=float).copy()
    sell_values[excess] += residuals[excess]
    buy_values[~excess] += -residuals[~excess]
    balanced.loc[targets, "sell_pkr"] = sell_values
    balanced.loc[targets, "buy_pkr"] = buy_values
    balanced.loc[targets, "net_pkr"] = buy_values - sell_values
    return balanced, int(len(group_residual))


def write_flow_csv(flows: pd.DataFrame, path: Path | str = DEFAULT_FLOWS_PATH) -> Path:
    """Write canonical flows using the documented raw-file headers."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    out = flows.copy()
    out["Trade Date"] = pd.to_datetime(out["date"]).dt.strftime("%d-%m-%Y")
    out["Market Type"] = "Equity"
    out = out.rename(
        columns={
            "sector": "Sector",
            "cohort": "Client Type",
            "buy_pkr": "Buy Value (PKR)",
            "sell_pkr": "Sell Value (PKR)",
            "net_pkr": "Net Value (PKR)",
        }
    )
    out[RAW_FLOW_HEADERS].to_csv(target, index=False, float_format="%.6f")
    return target


def _session_calendar(source: Path, prices_path: Path | str | None) -> list[pd.Timestamp]:
    """Return PSX trading sessions needed to date NCCPL range exports."""
    if prices_path is not None:
        candidates = [Path(prices_path)]
    else:
        candidates = [
            source.resolve().parent / "psx_sector_prices.csv",
            DEFAULT_PRICES_PATH,
        ]
    found = next((candidate for candidate in candidates if candidate.exists()), None)
    if found is None:
        raise FileNotFoundError(
            "Date-range NCCPL exports need PSX session dates; provide a PSX price CSV "
            f"(looked for: {', '.join(str(candidate) for candidate in candidates)})."
        )
    prices = read_psx_prices(found)
    return sorted(prices["date"].dropna().unique().tolist())


def merge_nccpl_exports(
    source_dir: Path | str,
    *,
    output_path: Path | str = DEFAULT_FLOWS_PATH,
    prices_path: Path | str | None = None,
) -> MergeReport:
    """Merge all FIPI/LIPI exports in ``source_dir`` into one balanced CSV.

    Dated flow tables need no calendar.  NCCPL Sector Wise date-range exports
    (no date column) are dated from the PSX sessions in ``prices_path``, or
    from ``psx_sector_prices.csv`` beside ``source_dir`` / the default path.
    """
    source = Path(source_dir)
    if not source.is_dir():
        raise FileNotFoundError(f"NCCPL staging folder not found: {source}")

    target = Path(output_path)
    files = [
        path
        for path in discover_raw_files(source)
        if path.resolve() != target.resolve()
    ]
    if not files:
        raise FileNotFoundError(f"No CSV/XLSX files found under {source}.")

    parts: list[pd.DataFrame] = []
    range_tables: list[tuple[str, pd.DataFrame]] = []
    tables_read = 0
    for path in files:
        for source_name, frame in read_tables(path):
            if frame.empty:
                continue
            if classify_table(frame) == "flows":
                parts.append(_parse_flow_table(frame, source_name))
                tables_read += 1
            elif is_range_export(frame, source=source_name):
                range_tables.append((source_name, frame))
                tables_read += 1
            else:
                LOGGER.info("Skipping non-flow table %s", source_name)

    if range_tables:
        sessions = _session_calendar(source, prices_path)
        range_flows, _ = parse_range_export_tables(range_tables, sessions)
        parts.append(range_flows)

    if not parts:
        raise ValueError(
            f"No NCCPL flow tables found under {source}. A flow file needs date, "
            "sector and client type columns, or Sector Wise GRAND-TOTAL blocks."
        )

    combined = pd.concat(parts, ignore_index=True)
    rows_in = len(combined)
    flows = (
        combined.groupby(["date", "sector", "cohort"], as_index=False)[
            ["buy_pkr", "sell_pkr", "net_pkr"]
        ]
        .sum()
        .reset_index(drop=True)
    )
    flows = _complete_cohorts(flows)
    flows, adjusted = _balance_flows(flows)
    flows = flows.sort_values(["date", "sector", "cohort"]).reset_index(drop=True)
    write_flow_csv(flows, target)

    # Final validation through the same adapter used by the real pipeline.
    validated, _ = read_nccpl_flows(target)
    sums = validated.groupby(["date", "sector"])["net_pkr"].sum()
    if not sums.empty and sums.abs().max() >= _SUM_TOLERANCE:
        raise AssertionError(
            "Merged NCCPL flows do not net to zero: "
            f"max |sum(net_pkr)| = {sums.abs().max():.6g}."
        )
    missing = set(COHORTS) - set(validated["cohort"])
    if missing:
        raise AssertionError(f"Merged NCCPL flows are missing cohorts: {sorted(missing)}.")
    if list(validated.columns) != FLOW_COLUMNS:
        raise AssertionError(f"Unexpected validated columns: {list(validated.columns)}.")

    LOGGER.info(
        "Merged %d table(s) from %d file(s): %d input row(s) -> %d row(s), "
        "%d date/sector block(s), %d rebalanced",
        tables_read,
        len(files),
        rows_in,
        len(flows),
        flows.groupby(["date", "sector"]).ngroups,
        adjusted,
    )
    return MergeReport(
        output_path=target,
        files_read=files,
        tables_read=tables_read,
        rows_in=rows_in,
        rows_written=len(flows),
        groups=flows.groupby(["date", "sector"]).ngroups,
        adjusted_groups=adjusted,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def configure_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fetch PSX sector prices and stage NCCPL FIPI/LIPI exports."
    )
    parser.add_argument(
        "--fetch-prices",
        action="store_true",
        help="Fetch PSX historical prices for the baskets in PSX_SECTOR_BASKETS.",
    )
    parser.add_argument(
        "--merge-nccpl-dir",
        type=Path,
        default=None,
        metavar="FOLDER",
        help="Merge every FIPI/LIPI CSV/XLSX in FOLDER into one balanced file.",
    )
    parser.add_argument(
        "--prices-out",
        type=Path,
        default=DEFAULT_PRICES_PATH,
        help=(
            "PSX price CSV destination for --fetch-prices; also used as the "
            f"session calendar for --merge-nccpl-dir (default: {DEFAULT_PRICES_PATH})."
        ),
    )
    parser.add_argument(
        "--flows-out",
        type=Path,
        default=DEFAULT_FLOWS_PATH,
        help=f"Merged flow CSV destination (default: {DEFAULT_FLOWS_PATH}).",
    )
    parser.add_argument(
        "--sectors",
        nargs="+",
        choices=TARGET_SECTORS,
        default=None,
        help="Limit --fetch-prices to these sectors (default: all).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=PSX_REQUEST_DELAY_SECONDS,
        help=f"Seconds between PSX requests (default: {PSX_REQUEST_DELAY_SECONDS}).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=PSX_REQUEST_TIMEOUT_SECONDS,
        help=f"Per-request timeout in seconds (default: {PSX_REQUEST_TIMEOUT_SECONDS}).",
    )
    parser.add_argument(
        "--proxy",
        default=PSX_PROXY,
        metavar="URL",
        help=(
            "Optional HTTP(S) proxy for PSX requests, e.g. "
            "http://user:pass@host:8080. Standard HTTPS_PROXY/HTTP_PROXY "
            "environment variables are honoured when omitted."
        ),
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(getattr(logging, args.log_level))

    if not args.fetch_prices and args.merge_nccpl_dir is None:
        parser.error("choose --fetch-prices and/or --merge-nccpl-dir")

    status = 0
    if args.fetch_prices:
        try:
            prices, failures = fetch_sector_prices(
                sectors=args.sectors,
                output_path=args.prices_out,
                delay=args.delay,
                timeout=args.timeout,
                proxy=args.proxy,
            )
            print(
                f"prices: {len(prices)} row(s), {prices['sector'].nunique()} sector(s) "
                f"-> {args.prices_out}"
            )
            if failures:
                print("skipped symbols:")
                for failure in failures:
                    print(f"  - {failure}")
                status = 1
        except (PsxFetchError, ValueError) as exc:
            LOGGER.error("Price fetch failed: %s", exc)
            status = 1

    if args.merge_nccpl_dir is not None:
        try:
            report = merge_nccpl_exports(
                args.merge_nccpl_dir,
                output_path=args.flows_out,
                prices_path=args.prices_out,
            )
            print(
                f"flows: {report.rows_written} row(s), {report.groups} date/sector "
                f"block(s), {report.adjusted_groups} rebalanced -> {report.output_path}"
            )
        except (FileNotFoundError, ValueError, AssertionError) as exc:
            LOGGER.error("NCCPL merge failed: %s", exc)
            status = 1

    return status


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
