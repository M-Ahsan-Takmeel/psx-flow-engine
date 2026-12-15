"""Fetch real PSX prices and stage NCCPL FIPI/LIPI exports.

Two independent jobs live here, both driven from the command line:

``--fetch-prices``
    Query the PSX data portal once per tracked sector and write
    ``data/raw/psx_sector_prices.csv`` in the schema documented in
    ``README.md``.  Requests use a browser ``User-Agent``, a polite delay and
    bounded retries; a failed symbol is logged and skipped so one bad endpoint
    cannot abort the whole run.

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
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from src.config import (
    COHORTS,
    PSX_EOD_URL_TEMPLATE,
    PSX_MAX_RETRIES,
    PSX_REQUEST_DELAY_SECONDS,
    PSX_REQUEST_TIMEOUT_SECONDS,
    PSX_SECTOR_TICKERS,
    PSX_USER_AGENT,
    RAW_DATA_DIR,
    TARGET_SECTORS,
)
from src.nccpl_parser import (
    FLOW_COLUMNS,
    PRICE_COLUMNS,
    classify_table,
    discover_raw_files,
    parse_flow_frame,
    read_nccpl_flows,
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
    """Raised when a PSX response is not the expected JSON timeseries."""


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


def _rows_from_list(rows: list[Any]) -> list[Any]:
    if not rows:
        return []
    first = rows[0]
    if isinstance(first, Mapping):
        return rows
    if isinstance(first, (list, tuple)):
        header = [_normalise_key(cell) for cell in first]
        if not any(alias in header for alias in _CLOSE_KEYS):
            raise PsxPayloadError(
                "Array payload needs a header row containing a close/price column."
            )
        return [dict(zip(header, row)) for row in rows[1:]]
    raise PsxPayloadError(f"Unsupported row type: {type(first).__name__}.")


def _unwrap_payload(payload: Any) -> list[Any]:
    """Return the row list from a JSON string, list, or wrapped mapping."""
    if isinstance(payload, str):
        text = payload.strip()
        if not text:
            raise PsxPayloadError("PSX returned an empty response.")
        if text.startswith("<"):
            raise PsxPayloadError(
                "PSX returned HTML instead of JSON; the endpoint may require a "
                "browser session or has changed."
            )
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise PsxPayloadError(f"PSX response is not valid JSON: {exc}") from exc

    if isinstance(payload, list):
        return _rows_from_list(payload)

    if isinstance(payload, Mapping):
        normalised = {_normalise_key(key): value for key, value in payload.items()}
        if any(alias in normalised for alias in _CLOSE_KEYS):
            return [payload]
        for key in _WRAPPER_KEYS:
            if key not in normalised:
                continue
            nested = normalised[key]
            if isinstance(nested, list):
                return _rows_from_list(nested)
            if isinstance(nested, Mapping):
                try:
                    return _unwrap_payload(nested)
                except PsxPayloadError:
                    continue
        keys = ", ".join(sorted(normalised)[:8])
        raise PsxPayloadError(f"No row list found in PSX payload (keys: {keys}).")

    raise PsxPayloadError(f"Unsupported PSX payload type: {type(payload).__name__}.")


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


def parse_psx_eod_payload(
    payload: Any,
    *,
    sector: str,
    symbol: str = "<unknown>",
) -> pd.DataFrame:
    """Parse one PSX ``/timeseries/eod/{symbol}`` payload into tidy prices.

    The parser accepts a JSON string, a bare list of row objects, a list of
    header/row arrays, or a mapping wrapping the rows under ``data`` /
    ``timeseries`` / ``result``.  Rows missing a date or close are dropped;
    missing OHLC fields fall back to close and turnover is always
    ``close * volume``.
    """
    rows = _unwrap_payload(payload)
    if not rows:
        return _empty_prices()

    records: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise PsxPayloadError(f"{symbol}: row is not an object: {type(row).__name__}.")
        records.append({_normalise_key(key): value for key, value in row.items()})

    frame = pd.DataFrame(records)
    if frame.empty:
        return _empty_prices()

    date_col = _find_column(frame, _DATE_KEYS)
    close_col = _find_column(frame, _CLOSE_KEYS)
    if date_col is None or close_col is None:
        available = ", ".join(map(str, frame.columns[:10]))
        raise PsxPayloadError(
            f"{symbol}: payload needs date and close columns (found: {available})."
        )

    open_col = _find_column(frame, _OPEN_KEYS)
    high_col = _find_column(frame, _HIGH_KEYS)
    low_col = _find_column(frame, _LOW_KEYS)
    volume_col = _find_column(frame, _VOLUME_KEYS)

    close = _to_numeric(frame[close_col])
    volume = (
        _to_numeric(frame[volume_col])
        if volume_col is not None
        else pd.Series(float("nan"), index=frame.index, dtype="float64")
    )

    out = pd.DataFrame(
        {
            "date": _parse_date_series(frame[date_col]),
            "sector": sector,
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
    return out[PRICE_COLUMNS]


# ---------------------------------------------------------------------------
# Network access
# ---------------------------------------------------------------------------


def fetch_psx_eod(
    symbol: str,
    *,
    session: Any | None = None,
    timeout: float = PSX_REQUEST_TIMEOUT_SECONDS,
    max_retries: int = PSX_MAX_RETRIES,
    sleep: Any = time.sleep,
    url_template: str = PSX_EOD_URL_TEMPLATE,
) -> Any:
    """Fetch one symbol's EOD JSON with browser headers and bounded retries."""
    url = url_template.format(symbol=symbol)
    client = session if session is not None else requests
    headers = {
        "User-Agent": PSX_USER_AGENT,
        "Accept": "application/json, text/plain, */*",
        "Referer": f"https://dps.psx.com.pk/company/{symbol}",
    }

    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            response = client.get(url, headers=headers, timeout=timeout)
        except requests.RequestException as exc:
            last_error = exc
            if attempt < max_retries:
                sleep(min(2**attempt, 5))
                continue
            break

        status = int(getattr(response, "status_code", 200))
        if status in _RETRYABLE_STATUS and attempt < max_retries:
            last_error = PsxFetchError(f"HTTP {status}")
            sleep(min(2**attempt, 5))
            continue
        if status >= 400:
            raise PsxFetchError(f"{symbol}: PSX returned HTTP {status}.")

        text = getattr(response, "text", "")
        if text and text.lstrip().startswith("<"):
            raise PsxPayloadError(
                f"{symbol}: PSX returned HTML instead of JSON; the endpoint may "
                "require a browser session or has changed."
            )
        try:
            return response.json()
        except (ValueError, AttributeError):
            if not text:
                raise PsxPayloadError(f"{symbol}: PSX returned an empty response.")
            try:
                return json.loads(text)
            except json.JSONDecodeError as exc:
                raise PsxPayloadError(f"{symbol}: invalid JSON response: {exc}") from exc

    raise PsxFetchError(f"{symbol}: could not fetch PSX EOD data ({last_error}).")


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
    url_template: str = PSX_EOD_URL_TEMPLATE,
) -> tuple[pd.DataFrame, list[str]]:
    """Fetch one representative ticker per sector and write a price CSV.

    Returns ``(prices, failures)``.  Individual symbols that fail are logged
    and skipped; :class:`PsxFetchError` is raised only when no sector succeeds.
    """
    selected = list(sectors) if sectors is not None else list(TARGET_SECTORS)
    unknown = sorted(set(selected) - set(PSX_SECTOR_TICKERS))
    if unknown:
        raise ValueError(f"Unknown sector(s): {unknown}. Choose from {list(TARGET_SECTORS)}.")

    frames: list[pd.DataFrame] = []
    failures: list[str] = []
    for index, sector in enumerate(selected):
        symbol = PSX_SECTOR_TICKERS[sector]
        try:
            payload = fetch_psx_eod(
                symbol,
                session=session,
                timeout=timeout,
                max_retries=max_retries,
                sleep=sleep,
                url_template=url_template,
            )
            frame = parse_psx_eod_payload(payload, sector=sector, symbol=symbol)
            if frame.empty:
                raise PsxPayloadError(f"{symbol}: payload contained no usable rows.")
            frames.append(frame)
            LOGGER.info("Fetched %s via %s: %d session(s)", sector, symbol, len(frame))
        except PsxFetchError as exc:
            failures.append(f"{sector} ({symbol}): {exc}")
            LOGGER.warning("Skipping %s (%s): %s", sector, symbol, exc)

        if delay and index < len(selected) - 1:
            sleep(delay)

    if not frames:
        raise PsxFetchError(
            "No PSX price rows were fetched. Check the endpoint, network access, "
            "or the symbols in PSX_SECTOR_TICKERS."
        )

    prices = (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates(subset=["date", "sector"], keep="last")
        .sort_values(["date", "sector"])
        .reset_index(drop=True)
    )
    if output_path is not None:
        target = write_price_csv(prices, output_path)
        LOGGER.info("Wrote %d price row(s) to %s", len(prices), target)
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
    blocks: list[pd.DataFrame] = []
    for (date, sector), group in flows.groupby(["date", "sector"], sort=False):
        block = (
            group.set_index("cohort")[["buy_pkr", "sell_pkr", "net_pkr"]]
            .reindex(list(COHORTS), fill_value=0.0)
        )
        block["date"] = date
        block["sector"] = sector
        blocks.append(block.reset_index())
    return pd.concat(blocks, ignore_index=True)


def _balance_flows(flows: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Force each ``(date, sector)`` block to net to zero.

    The residual is absorbed by the cohort with the largest gross flow, on the
    buy side for a shortfall and on the sell side for an excess.  This keeps
    both gross values non-negative.
    """
    balanced = flows.copy()
    adjusted = 0
    for _, indices in balanced.groupby(["date", "sector"], sort=False).groups.items():
        residual = balanced.loc[indices, "net_pkr"].sum()
        if abs(residual) <= 1e-9:
            continue
        target = (
            balanced.loc[indices, "buy_pkr"] + balanced.loc[indices, "sell_pkr"]
        ).idxmax()
        if residual > 0:
            balanced.loc[target, "sell_pkr"] += residual
        else:
            balanced.loc[target, "buy_pkr"] += -residual
        balanced.loc[target, "net_pkr"] = (
            balanced.loc[target, "buy_pkr"] - balanced.loc[target, "sell_pkr"]
        )
        adjusted += 1
    return balanced, adjusted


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


def merge_nccpl_exports(
    source_dir: Path | str,
    *,
    output_path: Path | str = DEFAULT_FLOWS_PATH,
) -> MergeReport:
    """Merge all FIPI/LIPI exports in ``source_dir`` into one balanced CSV."""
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
    tables_read = 0
    for path in files:
        for source_name, frame in read_tables(path):
            if frame.empty:
                continue
            if classify_table(frame) != "flows":
                LOGGER.info("Skipping non-flow table %s", source_name)
                continue
            parts.append(_parse_flow_table(frame, source_name))
            tables_read += 1

    if not parts:
        raise ValueError(
            f"No NCCPL flow tables found under {source}. A flow file needs date, "
            "sector and client type columns."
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
        help="Fetch PSX EOD prices for the sectors in PSX_SECTOR_TICKERS.",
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
        help=f"Price CSV destination (default: {DEFAULT_PRICES_PATH}).",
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
                args.merge_nccpl_dir, output_path=args.flows_out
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
