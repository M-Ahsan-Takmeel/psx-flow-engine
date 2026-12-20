"""Adapter for real NCCPL FIPI/LIPI and PSX sector exports.

The public entry point is :func:`load_raw_directory`, which discovers CSV/XLSX
files under ``data/raw/``, classifies every sheet as flow or price data,
canonicalises raw client types and sector names, and returns tidy frames that
match the schemas used by :mod:`src.ingest`.

NCCPL exports vary in casing, spacing, punctuation and column order.  Mapping
is done on a punctuation-free key, so ``"BANKS / DFI"``, ``"Banks/DFIs"`` and
``"BANKS & DFIS"`` all resolve to ``"Banks / DFIs"``.  Client types that cannot
be mapped are dropped with a WARNING that lists the offending values; sector
rows outside :data:`src.config.TARGET_SECTORS` are reported at INFO level.

Supported layout examples are documented in ``README.md`` under
*Real data inputs*.
"""

from __future__ import annotations

import io
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from src.config import COHORTS, RAW_DATA_DIR, TARGET_SECTORS

LOGGER = logging.getLogger(__name__)

FLOW_COLUMNS = ["date", "sector", "cohort", "buy_pkr", "sell_pkr", "net_pkr"]
PRICE_COLUMNS = [
    "date",
    "sector",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "total_traded_value_pkr",
]
SUPPORTED_SUFFIXES = {".csv", ".xlsx", ".xls"}


class NoEquityRows(ValueError):
    """Raised when a table contains only debt/non-equity rows."""


# ---------------------------------------------------------------------------
# Value normalisation
# ---------------------------------------------------------------------------


def _key(value: object) -> str:
    """Lowercase, punctuation-free key used for alias matching.

    ``&``/``and`` are removed so ``"Oil & Gas"`` becomes ``"oil gas"`` and
    ``"Banks and DFIs"`` becomes ``"banks dfis"``.
    """
    text = str(value).strip().lower().replace("&", " and ")
    text = re.sub(r"\band\b", " ", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _slug(name: object) -> str:
    return re.sub(r"[^0-9a-z]+", "_", str(name).strip().lower()).strip("_")


def _build_alias_map(
    canonical: Iterable[str], extras: dict[str, str] | None = None
) -> dict[str, str]:
    mapping = {_key(name): name for name in canonical}
    if extras:
        mapping.update({_key(alias): target for alias, target in extras.items()})
    return mapping


COHORT_ALIASES = _build_alias_map(
    COHORTS,
    {
        "foreign corporate": "Foreign Corporates",
        "foreign corporates fc": "Foreign Corporates",
        "fc": "Foreign Corporates",
        "overseas pakistani": "Overseas Pakistanis",
        "foreign individual": "Foreign Individuals",
        "mutual fund": "Mutual Funds",
        "mutual funds mf": "Mutual Funds",
        "mf": "Mutual Funds",
        "banks dfis": "Banks / DFIs",
        "banks dfi": "Banks / DFIs",
        "bank dfi": "Banks / DFIs",
        "bank dfis": "Banks / DFIs",
        "dfi": "Banks / DFIs",
        "dfis": "Banks / DFIs",
        "insurance company": "Insurance Companies",
        "insurance": "Insurance Companies",
        "corporate body": "Companies",
        "corporate bodies": "Companies",
        "company": "Companies",
        "broker proprietary trading": "Broker Proprietary",
        "brokers proprietary": "Broker Proprietary",
        "broker prop": "Broker Proprietary",
        "broker prop trading": "Broker Proprietary",
        "proprietary trading": "Broker Proprietary",
        "prop trading": "Broker Proprietary",
        "individual": "Individuals",
        "retail": "Individuals",
        "retail investor": "Individuals",
        "retail investors": "Individuals",
        "nbfc": "NBFCs",
        "nbfcs": "NBFCs",
        "non banking financial companies": "NBFCs",
        "non bank financial companies": "NBFCs",
        "others": "Other Organizations",
        "other": "Other Organizations",
        "other organisation": "Other Organizations",
        "other organizations": "Other Organizations",
        "other organization": "Other Organizations",
    },
)

SECTOR_ALIASES = _build_alias_map(
    TARGET_SECTORS,
    {
        "commercial bank": "Commercial Banks",
        "banks": "Commercial Banks",
        "banking": "Commercial Banks",
        "oil gas exploration": "Oil & Gas Exploration",
        "oil gas exploration companies": "Oil & Gas Exploration",
        "oil gas exploration company": "Oil & Gas Exploration",
        "exploration companies": "Oil & Gas Exploration",
        "exploration": "Oil & Gas Exploration",
        "cement company": "Cement",
        "cement companies": "Cement",
        "fertilizer company": "Fertilizer",
        "fertilizer companies": "Fertilizer",
        "fertiliser": "Fertilizer",
        "fertiliser company": "Fertilizer",
        "fertiliser companies": "Fertilizer",
        "technology communication": "Technology & Communication",
        "tech communication": "Technology & Communication",
        "technology companies": "Technology & Communication",
        "power generation distribution": "Power Generation",
        "power generation company": "Power Generation",
        "power generation companies": "Power Generation",
        "oil gas marketing": "Oil & Gas Marketing",
        "oil gas marketing companies": "Oil & Gas Marketing",
        "oil gas marketing company": "Oil & Gas Marketing",
        "oil marketing companies": "Oil & Gas Marketing",
    },
)


def canonical_cohort(value: object) -> str | None:
    """Map a raw NCCPL client type to a canonical cohort, or ``None``."""
    key = _key(value)
    if not key:
        return None
    mapped = COHORT_ALIASES.get(key)
    if mapped:
        return mapped

    # Conservative prefix fallbacks for exports that append qualifiers.
    if key.startswith("foreign corporate"):
        return "Foreign Corporates"
    if key.startswith("overseas pakistani"):
        return "Overseas Pakistanis"
    if key.startswith("foreign individual"):
        return "Foreign Individuals"
    if key.startswith("mutual fund"):
        return "Mutual Funds"
    if "bank" in key and "dfi" in key:
        return "Banks / DFIs"
    if key.startswith("insurance"):
        return "Insurance Companies"
    if "broker" in key and ("prop" in key or "proprietary" in key):
        return "Broker Proprietary"
    if key.startswith(("company", "companies")):
        return "Companies"
    if key.startswith("individual") or key.startswith("retail"):
        return "Individuals"
    if "nbfc" in key or "non banking financial" in key or "non bank financial" in key:
        return "NBFCs"
    if key.startswith("other"):
        return "Other Organizations"
    return None


def canonical_sector(value: object) -> str | None:
    """Map a raw NCCPL/PSX sector name to a target sector, or ``None``."""
    key = _key(value)
    if not key:
        return None
    mapped = SECTOR_ALIASES.get(key)
    if mapped:
        return mapped

    # Marketing is checked before exploration because both share "oil gas".
    if "oil gas marketing" in key or "oil marketing" in key:
        return "Oil & Gas Marketing"
    if "oil gas exploration" in key or "exploration" in key:
        return "Oil & Gas Exploration"
    if "commercial bank" in key:
        return "Commercial Banks"
    if key.startswith("cement"):
        return "Cement"
    if key.startswith(("fertilizer", "fertiliser")):
        return "Fertilizer"
    if "technology" in key and "communication" in key:
        return "Technology & Communication"
    if key.startswith("power generation"):
        return "Power Generation"
    return None


# ---------------------------------------------------------------------------
# Column normalisation / parsing helpers
# ---------------------------------------------------------------------------

COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "date": (
        "date",
        "trade_date",
        "trading_date",
        "settlement_date",
        "business_date",
        "session_date",
        "report_date",
    ),
    "sector": (
        "sector",
        "sector_name",
        "market_sector",
        "industry",
        "sectoral_index",
    ),
    "cohort": (
        "cohort",
        "client_type",
        "client_category",
        "investor_type",
        "investor_category",
        "participant_category",
        "category",
    ),
    "market_type": (
        "market_type",
        "market",
        "market_segment",
        "board",
        "instrument_type",
    ),
    "buy_pkr": (
        "buy_pkr",
        "buy_value_pkr",
        "buy_value",
        "buy_amount",
        "buy_value_rs",
        "purchase_value_pkr",
        "purchase_value",
        "buy",
    ),
    "sell_pkr": (
        "sell_pkr",
        "sell_value_pkr",
        "sell_value",
        "sell_amount",
        "sell_value_rs",
        "sale_value_pkr",
        "sale_value",
        "sell",
    ),
    "net_pkr": (
        "net_pkr",
        "net_value_pkr",
        "net_value",
        "net_amount",
        "net_flow",
        "net",
    ),
    "open": ("open", "open_price"),
    "high": ("high", "high_price"),
    "low": ("low", "low_price"),
    "close": ("close", "close_price", "closing_price"),
    "volume": ("volume", "traded_volume", "shares_traded", "quantity"),
    "total_traded_value_pkr": (
        "total_traded_value_pkr",
        "total_traded_value",
        "traded_value_pkr",
        "traded_value",
        "turnover_pkr",
        "turnover_value",
        "value_traded",
    ),
}


def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    renamed: dict[object, str] = {}
    for index, column in enumerate(df.columns):
        slug = _slug(column)
        renamed[column] = slug or f"column_{index}"
    out = df.rename(columns=renamed)
    return out.loc[:, ~out.columns.duplicated()]


def _resolve(df: pd.DataFrame, aliases: tuple[str, ...]) -> str | None:
    for alias in aliases:
        if alias in df.columns:
            return alias
    return None


def _find_metric(df: pd.DataFrame, prefix: str) -> str | None:
    """Find a value column such as ``buy_value_in_pkr`` by prefix."""
    tokens = ("value", "amount", "pkr", "rs", "rupee", "turnover")
    for column in df.columns:
        if column == prefix or column.startswith(prefix + "_"):
            if column == prefix or any(token in column for token in tokens):
                return column
    return None


def _resolve_metric(df: pd.DataFrame, key: str) -> str | None:
    column = _resolve(df, COLUMN_ALIASES[key])
    if column is not None:
        return column
    if key in {"buy_pkr", "sell_pkr", "net_pkr"}:
        prefix = "buy" if key == "buy_pkr" else ("sell" if key == "sell_pkr" else "net")
        return _find_metric(df, prefix)
    return None


def _resolve_flow_columns(df: pd.DataFrame) -> dict[str, str]:
    resolved: dict[str, str] = {}
    for key in ("date", "sector", "cohort", "market_type", "buy_pkr", "sell_pkr", "net_pkr"):
        column = _resolve_metric(df, key) if key.endswith("_pkr") else _resolve(df, COLUMN_ALIASES[key])
        if column is None:
            column = _fallback_column(df, key)
        if column is not None:
            resolved[key] = column
    return resolved


def _fallback_column(df: pd.DataFrame, key: str) -> str | None:
    for column in df.columns:
        if key == "date" and "date" in column:
            return column
        if key == "sector" and ("sector" in column or "industry" in column):
            return column
        if key == "cohort" and (
            "cohort" in column
            or ("client" in column and ("type" in column or "category" in column))
            or ("investor" in column and ("type" in column or "category" in column))
        ):
            return column
        if key == "market_type" and (
            "market" in column and ("type" in column or "segment" in column or "board" in column)
        ):
            return column
    return None


def _to_numeric(series: pd.Series) -> pd.Series:
    """Parse numbers containing commas, currency text, or parentheses."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")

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
    return values.where(~negative | values.isna(), -values.abs())


def _parse_dates(series: pd.Series) -> pd.Series:
    """Handle ISO/day-first strings and Excel serial numbers."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series, errors="coerce").dt.normalize()

    numeric = pd.to_numeric(series, errors="coerce")
    valid_numeric = numeric.dropna()
    if not valid_numeric.empty and valid_numeric.between(20_000, 80_000).all():
        return pd.to_datetime(
            numeric, unit="D", origin="1899-12-30", errors="coerce"
        ).dt.normalize()

    text = series.astype("string").str.strip()
    iso = text.str.match(r"^\d{4}-\d{1,2}-\d{1,2}$", na=False)
    try:
        parsed = pd.to_datetime(text, errors="coerce", format="mixed", dayfirst=True)
    except (TypeError, ValueError):
        parsed = pd.to_datetime(text, errors="coerce", dayfirst=True)
    if iso.any():
        parsed.loc[iso] = pd.to_datetime(text.loc[iso], errors="coerce")
    return parsed.dt.normalize()


_DEBT_TOKENS = (
    "debt",
    "t bill",
    "tbill",
    "sukuk",
    "bond",
    "fixed income",
    "money market",
    "treasury",
    "government securities",
    "govt securities",
    "gsec",
)


def _is_equity_market(value: object) -> bool:
    key = _key(value)
    if not key:
        return False
    if any(token in key for token in _DEBT_TOKENS):
        return False
    if "equity" in key:
        return True
    return key.startswith(("ready", "cash", "regular", "spot", "t 2", "reg", "normal"))


def _format_counts(counts: pd.Series, limit: int = 10) -> str:
    counts = counts.sort_values(ascending=False)
    shown = counts.head(limit)
    text = ", ".join(f"{name!r} x{int(count)}" for name, count in shown.items())
    if len(counts) > limit:
        text += f", ... (+{len(counts) - limit} more)"
    return text


# ---------------------------------------------------------------------------
# File reading and table classification
# ---------------------------------------------------------------------------

def _detect_header(raw: pd.DataFrame) -> int:
    for index in range(min(30, len(raw))):
        keys = [_key(value) for value in raw.iloc[index].tolist() if str(value).strip()]
        if not keys:
            continue
        has_date = any("date" in key for key in keys)
        has_sector = any("sector" in key for key in keys)
        has_client = any(
            ("client" in key and ("type" in key or "category" in key))
            or "cohort" in key
            or ("investor" in key and ("type" in key or "category" in key))
            for key in keys
        )
        price_tokens = sum(
            any(token in key for token in ("open", "high", "low", "close", "volume"))
            for key in keys
        )
        if has_date and ((has_sector and has_client) or price_tokens >= 2):
            return index
    return 0


def _frame_from_raw(raw: pd.DataFrame, header_index: int) -> pd.DataFrame:
    header = [
        str(value).strip() or f"column_{index}"
        for index, value in enumerate(raw.iloc[header_index].tolist())
    ]
    frame = raw.iloc[header_index + 1 :].copy()
    frame.columns = header
    return frame.reset_index(drop=True)


_DELIMITERS = (",", ";", "\t", "|")


def _line_is_header(cells: list[str]) -> bool:
    keys = [_key(cell.strip().strip('"')) for cell in cells if cell.strip()]
    if not keys:
        return False
    has_date = any("date" in key for key in keys)
    has_sector = any("sector" in key for key in keys)
    has_client = any(
        ("client" in key and ("type" in key or "category" in key))
        or "cohort" in key
        or ("investor" in key and ("type" in key or "category" in key))
        for key in keys
    )
    price_tokens = sum(
        any(token in key for token in ("open", "high", "low", "close", "volume"))
        for key in keys
    )
    return has_date and ((has_sector and has_client) or price_tokens >= 2)


def _find_header_line(lines: list[str]) -> tuple[int, str]:
    """Locate the real header row after any export preamble/title lines."""
    for index, line in enumerate(lines[:30]):
        if not line.strip():
            continue
        matching = [
            delimiter
            for delimiter in _DELIMITERS
            if _line_is_header(line.split(delimiter))
        ]
        if matching:
            delimiter = max(matching, key=lambda candidate: len(line.split(candidate)))
            return index, delimiter
    return 0, ","


def _read_csv(path: Path) -> pd.DataFrame:
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = path.read_text(encoding=encoding)
        except UnicodeDecodeError as exc:
            last_error = exc
            continue

        lines = text.splitlines()
        header_index, delimiter = _find_header_line(lines)
        payload = "\n".join(lines[header_index:])
        try:
            return pd.read_csv(
                io.StringIO(payload),
                sep=delimiter,
                dtype=str,
                keep_default_na=False,
            )
        except Exception:
            try:
                return pd.read_csv(
                    io.StringIO(payload),
                    sep=delimiter,
                    dtype=str,
                    keep_default_na=False,
                    engine="python",
                    on_bad_lines="skip",
                )
            except Exception as exc:  # pragma: no cover - malformed export
                last_error = exc
                continue
    raise ValueError(f"Could not read CSV {path}: {last_error}")


def _read_excel(path: Path) -> list[tuple[str, pd.DataFrame]]:
    sheets = pd.read_excel(
        path,
        sheet_name=None,
        header=None,
        dtype=str,
        keep_default_na=False,
    )
    tables: list[tuple[str, pd.DataFrame]] = []
    for sheet, raw in sheets.items():
        if raw.empty:
            continue
        frame = _frame_from_raw(raw, _detect_header(raw))
        if not frame.empty:
            tables.append((f"{path.name}:{sheet}", frame))
    return tables


def read_tables(path: Path | str) -> list[tuple[str, pd.DataFrame]]:
    """Read every table in a CSV/XLSX file, preserving the source label."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return [(path.name, _read_csv(path))]
    if suffix in {".xlsx", ".xls"}:
        return _read_excel(path)
    raise ValueError(f"Unsupported file type: {path}")


def discover_raw_files(raw_dir: Path | str = RAW_DATA_DIR) -> list[Path]:
    """Return sorted CSV/XLSX files below ``raw_dir`` (empty if missing)."""
    directory = Path(raw_dir)
    if not directory.exists():
        return []
    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    )


def infer_sector_from_filename(name: str | Path) -> str | None:
    """Infer a target sector from filenames like ``commercial_banks.csv``."""
    key = _key(Path(name).stem)
    key = re.sub(
        r"\b(psx|nccpl|sector|index|historical|data|daily|price|prices|ohlc)\b",
        " ",
        key,
    )
    key = re.sub(r"\s+", " ", key).strip()
    for alias in sorted(SECTOR_ALIASES, key=len, reverse=True):
        if alias and alias in key:
            return SECTOR_ALIASES[alias]
    return None


def classify_table(frame: pd.DataFrame, *, default_sector: str | None = None) -> str | None:
    """Return ``"flows"``, ``"prices"`` or ``None`` for a raw table."""
    columns = _normalise_columns(frame)
    date_col = _resolve(columns, COLUMN_ALIASES["date"]) or _fallback_column(columns, "date")
    sector_col = _resolve(columns, COLUMN_ALIASES["sector"]) or _fallback_column(columns, "sector")
    cohort_col = _resolve(columns, COLUMN_ALIASES["cohort"]) or _fallback_column(columns, "cohort")
    close_col = _resolve(columns, COLUMN_ALIASES["close"])

    if date_col and sector_col and cohort_col:
        return "flows"
    if date_col and close_col and (sector_col or default_sector):
        return "prices"
    return None


# ---------------------------------------------------------------------------
# Public parsers
# ---------------------------------------------------------------------------


@dataclass
class FlowParseReport:
    """What happened while canonicalising one flow table."""

    source: str
    rows_read: int = 0
    rows_kept: int = 0
    dropped_non_equity: int = 0
    dropped_invalid: int = 0
    dropped_unmapped_cohort: int = 0
    dropped_unmapped_sector: int = 0
    unmapped_cohorts: dict[str, int] = field(default_factory=dict)
    unmapped_sectors: dict[str, int] = field(default_factory=dict)

    @property
    def rows_dropped(self) -> int:
        return self.rows_read - self.rows_kept


def parse_flow_frame(
    df: pd.DataFrame, *, source: str = "<memory>"
) -> tuple[pd.DataFrame, FlowParseReport]:
    """Canonicalise one raw NCCPL flow table.

    Returns the tidy frame plus a :class:`FlowParseReport`.  Unmapped client
    types and sectors are dropped, but always reported/logged.
    """
    if df.empty:
        raise ValueError(f"{source}: flow table is empty.")

    frame = _normalise_columns(df)
    columns = _resolve_flow_columns(frame)
    missing = [key for key in ("date", "sector", "cohort") if key not in columns]
    if missing:
        raise ValueError(f"{source}: flow file needs {', '.join(missing)} columns.")
    if "market_type" not in columns:
        raise ValueError(
            f"{source}: flow file has no market_type column; refusing to mix debt and equity flows."
        )

    date = _parse_dates(frame[columns["date"]])
    sector_raw = frame[columns["sector"]].astype("string").str.strip()
    cohort_raw = frame[columns["cohort"]].astype("string").str.strip()
    market_raw = frame[columns["market_type"]].astype("string").str.strip()

    buy_col = columns.get("buy_pkr")
    sell_col = columns.get("sell_pkr")
    net_col = columns.get("net_pkr")
    buy = _to_numeric(frame[buy_col]) if buy_col else None
    sell = _to_numeric(frame[sell_col]) if sell_col else None
    net = _to_numeric(frame[net_col]) if net_col else None
    # NCCPL Sector Wise exports sign sell consideration values as negative
    # (e.g. "(81,608,567)") while the canonical schema uses non-negative
    # gross buy and sell values with net = buy - sell.  For already-positive
    # tables this abs() is a no-op.
    if sell is not None:
        sell = sell.abs()

    if buy is None and sell is None:
        raise ValueError(
            f"{source}: flow file needs buy and sell values (or at least two of buy/sell/net)."
        )
    if buy is not None and sell is not None:
        # NCCPL rounds buy, sell and net independently, so the reported net
        # can differ from buy - sell by 1 PKR.  Recompute it from the gross
        # values so the canonical schema is internally consistent (and daily
        # balancing has no residual baked into the largest cohort).
        net = buy - sell
    elif net is None:
        raise ValueError(
            f"{source}: flow file needs at least two of buy/sell/net values."
        )
    elif buy is None:
        buy = sell + net
    else:  # sell is None
        sell = buy - net

    report = FlowParseReport(source=source, rows_read=len(frame))
    out = pd.DataFrame(
        {
            "date": date,
            "sector": sector_raw.map(canonical_sector),
            "cohort": cohort_raw.map(canonical_cohort),
            "buy_pkr": buy.astype("float64"),
            "sell_pkr": sell.astype("float64"),
            "net_pkr": net.astype("float64"),
            "market_type": market_raw,
        }
    )

    equity_mask = out["market_type"].map(_is_equity_market)
    report.dropped_non_equity = int((~equity_mask).sum())
    if report.dropped_non_equity:
        LOGGER.info(
            "%s: dropped %d non-equity row(s)",
            source,
            report.dropped_non_equity,
        )
    out = out.loc[equity_mask]
    if out.empty:
        raise NoEquityRows(
            f"{source}: no equity rows found. Check the market_type values "
            "(expected Equity/Ready/Cash; Debt rows are excluded)."
        )

    out = out.dropna(subset=["date", "buy_pkr", "sell_pkr", "net_pkr"])

    unmapped_cohort = out["cohort"].isna()
    if unmapped_cohort.any():
        raw_counts = cohort_raw.loc[out.index[unmapped_cohort]].value_counts()
        report.unmapped_cohorts = {str(k): int(v) for k, v in raw_counts.items()}
        report.dropped_unmapped_cohort = int(unmapped_cohort.sum())
        LOGGER.warning(
            "%s: dropped %d row(s) with unmapped client type(s): %s",
            source,
            report.dropped_unmapped_cohort,
            _format_counts(raw_counts),
        )
        out = out.loc[~unmapped_cohort]

    unmapped_sector = out["sector"].isna()
    if unmapped_sector.any():
        raw_counts = sector_raw.loc[out.index[unmapped_sector]].value_counts()
        report.unmapped_sectors = {str(k): int(v) for k, v in raw_counts.items()}
        report.dropped_unmapped_sector = int(unmapped_sector.sum())
        LOGGER.info(
            "%s: dropped %d row(s) outside TARGET_SECTORS: %s",
            source,
            report.dropped_unmapped_sector,
            _format_counts(raw_counts),
        )
        out = out.loc[~unmapped_sector]

    out = out.dropna(subset=["date", "sector", "cohort", "buy_pkr", "sell_pkr", "net_pkr"])
    report.rows_kept = len(out)
    report.dropped_invalid = max(
        0,
        report.rows_read
        - report.dropped_non_equity
        - report.dropped_unmapped_cohort
        - report.dropped_unmapped_sector
        - report.rows_kept,
    )
    LOGGER.info(
        "%s: kept %d/%d flow row(s) (%d sectors, %d cohorts)",
        source,
        report.rows_kept,
        report.rows_read,
        out["sector"].nunique(),
        out["cohort"].nunique(),
    )
    return out[FLOW_COLUMNS].reset_index(drop=True), report


def parse_price_frame(
    df: pd.DataFrame,
    *,
    source: str = "<memory>",
    default_sector: str | None = None,
) -> pd.DataFrame:
    """Canonicalise one PSX sector-index price table."""
    if df.empty:
        raise ValueError(f"{source}: price table is empty.")

    frame = _normalise_columns(df)
    date_col = _resolve(frame, COLUMN_ALIASES["date"]) or _fallback_column(frame, "date")
    close_col = _resolve(frame, COLUMN_ALIASES["close"])
    sector_col = _resolve(frame, COLUMN_ALIASES["sector"]) or _fallback_column(frame, "sector")
    if date_col is None or close_col is None:
        raise ValueError(f"{source}: price file needs date and close columns.")
    if sector_col is None and default_sector is None:
        raise ValueError(
            f"{source}: price file needs a sector column (or a sector name in the filename)."
        )

    if sector_col is not None:
        sector_raw = frame[sector_col].astype("string").str.strip()
        mapped = sector_raw.map(canonical_sector)
    else:
        sector_raw = pd.Series(default_sector, index=frame.index, dtype="string")
        mapped = sector_raw

    close = _to_numeric(frame[close_col])
    open_col = _resolve(frame, COLUMN_ALIASES["open"])
    high_col = _resolve(frame, COLUMN_ALIASES["high"])
    low_col = _resolve(frame, COLUMN_ALIASES["low"])
    volume_col = _resolve(frame, COLUMN_ALIASES["volume"])
    value_col = _resolve(frame, COLUMN_ALIASES["total_traded_value_pkr"])

    open_ = _to_numeric(frame[open_col]) if open_col else close
    high = _to_numeric(frame[high_col]) if high_col else close
    low = _to_numeric(frame[low_col]) if low_col else close
    volume = _to_numeric(frame[volume_col]) if volume_col else pd.Series(np.nan, index=frame.index)
    traded_value = _to_numeric(frame[value_col]) if value_col else volume * close

    out = pd.DataFrame(
        {
            "date": _parse_dates(frame[date_col]),
            "sector": mapped,
            "open": open_.astype("float64"),
            "high": high.astype("float64"),
            "low": low.astype("float64"),
            "close": close.astype("float64"),
            "volume": volume.astype("float64"),
            "total_traded_value_pkr": traded_value.astype("float64"),
        }
    )

    market_col = _resolve(frame, COLUMN_ALIASES["market_type"]) or _fallback_column(
        frame, "market_type"
    )
    if market_col is not None:
        equity = frame[market_col].astype("string").str.strip().map(_is_equity_market)
        out = out.loc[equity]

    before = len(out)
    out = out.dropna(subset=["date", "sector", "close"])
    dropped = before - len(out)
    if dropped:
        LOGGER.info("%s: dropped %d price row(s) with missing date/sector/close", source, dropped)
    if out.empty:
        raise ValueError(f"{source}: no usable price rows found.")
    LOGGER.info(
        "%s: kept %d price row(s) across %d sector(s)",
        source,
        len(out),
        out["sector"].nunique(),
    )
    return out[PRICE_COLUMNS].reset_index(drop=True)


# ---------------------------------------------------------------------------
# NCCPL date-range exports
# ---------------------------------------------------------------------------
#
# NCCPL's Sector Wise downloads for a date range arrive as a single CSV with
# one header and one block per trading session, each block closed by a
# ``GRAND-TOTAL`` row.  There is no date column: dates are implied by the
# chronological order of the blocks inside the filename's date range.
#
# Two export glitches seen in real downloads are handled here:
#   * a stray ``GRAND-TOTAL`` row splits a day into a 1-row block (dropped);
#   * a truncated block repeats rows from the following day (dropped).
# When a block is missing from one report, the remaining blocks are aligned
# against the ``GRAND-TOTAL`` of the complete report (FIPI and LIPI totals are
# mirror images) to find which sessions are absent.

_RANGE_NAME_RE = re.compile(r"(\d{4}-\d{2}-\d{2})_(\d{4}-\d{2}-\d{2})")
_SENTINEL_MARKETS = frozenset({"TOTAL", "GRAND-TOTAL"})
_SIGNATURE_TOLERANCE = 0.02
_PARTIAL_DUPLICATE_SHARE = 0.9


def _range_export_layout(frame: pd.DataFrame) -> dict[str, str | None] | None:
    """Return resolved columns when ``frame`` looks like an NCCPL Sector Wise export."""
    columns = _normalise_columns(frame)
    if _resolve(columns, COLUMN_ALIASES["date"]) or _fallback_column(columns, "date"):
        return None
    sector = _resolve(columns, COLUMN_ALIASES["sector"]) or _fallback_column(columns, "sector")
    cohort = _resolve(columns, COLUMN_ALIASES["cohort"]) or _fallback_column(columns, "cohort")
    market = _resolve(columns, COLUMN_ALIASES["market_type"]) or _fallback_column(
        columns, "market_type"
    )
    net_value = _resolve_metric(columns, "net_pkr")
    if not (sector and cohort and market and net_value):
        return None
    net_volume = "net_volume" if "net_volume" in columns.columns else None
    return {
        "sector": sector,
        "cohort": cohort,
        "market_type": market,
        "net_value": net_value,
        "net_volume": net_volume,
    }


def _has_grand_total(frame: pd.DataFrame, layout: dict[str, str | None]) -> bool:
    columns = _normalise_columns(frame)
    markets = (
        columns[layout["market_type"]].astype("string").str.strip().str.upper().fillna("")
    )
    return bool(markets.eq("GRAND-TOTAL").any())


def is_range_export(frame: pd.DataFrame, *, source: str = "<memory>") -> bool:
    """True for NCCPL Sector Wise exports without a date column.

    Normal range exports close each day with a ``GRAND-TOTAL`` row.  A
    single-day download can omit that row (and is only accepted when the
    filename names that one day), which keeps the corrupt 2026-11-18 fragment
    parseable without mistaking arbitrary tables for range exports.
    """
    layout = _range_export_layout(frame)
    if layout is None:
        return False
    if _has_grand_total(frame, layout):
        return True
    try:
        start, end = _filename_range(source)
    except ValueError:
        return False
    return start == end


def _cell_text(value: object) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value)


def _row_tuples(frame: pd.DataFrame) -> set[tuple[str, ...]]:
    columns = [frame[column].tolist() for column in frame.columns]
    return {
        tuple(_cell_text(value) for value in row)
        for row in zip(*columns)
    }


def _row_hashes(frame: pd.DataFrame) -> set[int]:
    """Return a hash set of ``frame`` rows for fast overlap screening."""
    if frame.empty:
        return set()
    return set(pd.util.hash_pandas_object(frame, index=False).to_numpy())


def _mostly_repeats(block: pd.DataFrame, following: pd.DataFrame) -> bool:
    rows = _row_hashes(block)
    if not rows:
        return False
    if len(rows & _row_hashes(following)) / len(rows) < _PARTIAL_DUPLICATE_SHARE:
        return False
    # Confirm on full row values so a hash collision cannot drop a day.
    exact = _row_tuples(block)
    return bool(exact) and (
        len(exact & _row_tuples(following)) / len(exact) >= _PARTIAL_DUPLICATE_SHARE
    )


@dataclass
class RangeExportBlocks:
    """Daily data blocks split out of one NCCPL date-range export."""

    source: str
    blocks: list[pd.DataFrame]
    signatures: list[tuple[float, float] | None]
    dropped_empty: int = 0
    dropped_partial: int = 0
    dropped_duplicates: int = 0


def _dedupe_rows(data: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop exact duplicate data rows (an NCCPL export glitch in some files)."""
    before = len(data)
    deduped = data.drop_duplicates(ignore_index=True)
    return deduped, before - len(deduped)


def _split_client_restarts(
    data: pd.DataFrame, client_column: str
) -> list[pd.DataFrame]:
    """Split a block when a new session restarts the client-type sequence.

    A broken export can omit a day's ``GRAND-TOTAL``, concatenating the next
    session directly after it.  Within a real session each client type forms
    one contiguous run (across market segments); seeing a client type re-enter
    after another cohort has run therefore marks the next session.
    """
    clients = (
        data[client_column].astype("string").str.strip().fillna("").tolist()
    )
    starts: list[int] = [0]
    seen: set[str] = set()
    previous = None
    for index, client in enumerate(clients):
        if not client or client == previous:
            continue
        if client in seen:
            starts.append(index)
            seen = set()
        seen.add(client)
        previous = client
    if len(starts) == 1:
        return [data.reset_index(drop=True)]
    ends = [*starts[1:], len(data)]
    return [
        data.iloc[start:end].reset_index(drop=True)
        for start, end in zip(starts, ends)
    ]


def _split_blocks(
    data: pd.DataFrame, client_column: str
) -> list[pd.DataFrame]:
    return _split_client_restarts(data, client_column)


def split_range_export(frame: pd.DataFrame, *, source: str = "<memory>") -> RangeExportBlocks:
    """Split a date-range export into its daily data blocks.

    ``TOTAL``/``GRAND-TOTAL`` rows are removed from the returned blocks; the
    ``GRAND-TOTAL`` ``(net_volume, net_value)`` pair is kept as a signature
    used to align incomplete exports against the trading calendar.  A fragment
    whose day has no ``GRAND-TOTAL`` row (or a single-day export without one)
    gets a ``None`` signature and is dated positionally when it is the only
    block for its filename range.
    """
    layout = _range_export_layout(frame)
    if layout is None:
        raise ValueError(f"{source}: not an NCCPL date-range export (no date column).")

    columns = _normalise_columns(frame).reset_index(drop=True)
    markets = (
        columns[layout["market_type"]]
        .astype("string")
        .str.strip()
        .str.upper()
        .fillna("")
        .to_numpy(dtype=object)
    )
    is_grand = np.fromiter(
        (value == "GRAND-TOTAL" for value in markets), dtype=bool, count=len(markets)
    )
    is_sentinel = np.fromiter(
        (value in _SENTINEL_MARKETS for value in markets), dtype=bool, count=len(markets)
    )
    client_column = layout["cohort"]
    gt_positions = np.flatnonzero(is_grand)

    dropped_empty = 0
    dropped_duplicates = 0
    raw_blocks: list[tuple[pd.DataFrame, tuple[float, float] | None]] = []
    raw_hashes: list[set[int]] = []
    if gt_positions.size == 0:
        start_day, end_day = _filename_range(source)
        if start_day != end_day:
            raise ValueError(
                f"{source}: date-range export has no GRAND-TOTAL rows; only a "
                "single-day export without GRAND-TOTAL is supported."
            )
        data = columns.loc[~is_sentinel].copy()
        data, duplicates = _dedupe_rows(data)
        dropped_duplicates += duplicates
        if data.empty:
            raise ValueError(f"{source}: single-day export contains no data rows.")
        for section in _split_blocks(data, client_column):
            raw_blocks.append((section, None))
            raw_hashes.append(_row_hashes(section))
    else:
        # Parse every GRAND-TOTAL signature in one vectorised pass; a scalar
        # _to_numeric call per block is far too slow across a 10-year staging set.
        gt_rows = columns.iloc[gt_positions]
        volume_column = layout["net_volume"]
        gt_volumes = (
            _to_numeric(gt_rows[volume_column]).to_numpy(dtype=float)
            if volume_column
            else np.full(len(gt_positions), np.nan)
        )
        gt_values = _to_numeric(gt_rows[layout["net_value"]]).to_numpy(dtype=float)

        last_gt = int(gt_positions[-1])
        region = columns.iloc[:last_gt]
        data_mask = ~is_sentinel[:last_gt]
        data_region = region.loc[data_mask].copy()
        if data_region.empty:
            dropped_empty = len(gt_positions)
        else:
            # Tag each data row with the GRAND-TOTAL block it belongs to and
            # remove exact duplicate rows within that block in one pass.  A
            # precomputed row hash also speeds up adjacent-block overlap checks.
            hash_col = "__nccpl_row_hash__"
            while hash_col in data_region.columns:
                hash_col += "_"
            data_region[hash_col] = pd.util.hash_pandas_object(
                data_region, index=False
            ).to_numpy()
            block_ids = np.cumsum(is_grand[:last_gt])[data_mask]
            raw_sizes = np.bincount(block_ids, minlength=len(gt_positions))
            dropped_empty = int(np.sum(raw_sizes == 0))
            marker = "__nccpl_block__"
            while marker in data_region.columns:
                marker += "_"
            probe = data_region.copy()
            probe[marker] = block_ids
            duplicate_mask = probe.duplicated(keep="first").to_numpy(dtype=bool)
            dropped_duplicates = int(duplicate_mask.sum())
            unique_data = data_region.loc[~duplicate_mask].reset_index(drop=True)
            unique_ids = block_ids[~duplicate_mask]
            sizes = np.bincount(unique_ids, minlength=len(gt_positions))
            offset = 0
            for number, size in enumerate(sizes):
                if size == 0:
                    continue
                chunk = unique_data.iloc[offset : offset + int(size)].reset_index(drop=True)
                offset += int(size)
                signature = (float(gt_volumes[number]), float(gt_values[number]))
                sections = _split_blocks(chunk, client_column)
                for section_index, section in enumerate(sections):
                    section_signature = signature if section_index == len(sections) - 1 else None
                    raw_hashes.append(set(section[hash_col].tolist()))
                    raw_blocks.append(
                        (section.drop(columns=hash_col), section_signature)
                    )
        if last_gt + 1 < len(columns):
            LOGGER.warning(
                "%s: ignored %d row(s) after the last GRAND-TOTAL",
                source,
                len(columns) - last_gt - 1,
            )

    blocks: list[pd.DataFrame] = []
    signatures: list[tuple[float, float] | None] = []
    dropped_partial = 0
    key_cache: dict[int, set[tuple[str, ...]]] = {}

    def keys_for(index: int) -> set[tuple[str, ...]]:
        if index not in key_cache:
            key_cache[index] = _row_tuples(raw_blocks[index][0])
        return key_cache[index]

    for index, (data, signature) in enumerate(raw_blocks):
        if index + 1 < len(raw_blocks):
            following = raw_blocks[index + 1][0]
            if len(data) < len(following):
                hashes = raw_hashes[index]
                if (
                    hashes
                    and len(hashes & raw_hashes[index + 1]) / len(hashes)
                    >= _PARTIAL_DUPLICATE_SHARE
                ):
                    rows = keys_for(index)
                    overlap = len(rows & keys_for(index + 1)) if rows else 0
                    if rows and overlap / len(rows) >= _PARTIAL_DUPLICATE_SHARE:
                        dropped_partial += 1
                        LOGGER.warning(
                            "%s: dropped %d-row partial duplicate block before block %d",
                            source,
                            len(data),
                            index + 2,
                        )
                        continue
        blocks.append(data.reset_index(drop=True))
        signatures.append(signature)

    if dropped_empty:
        LOGGER.warning("%s: dropped %d stray GRAND-TOTAL block(s)", source, dropped_empty)
    if dropped_duplicates:
        LOGGER.warning(
            "%s: dropped %d exact duplicate data row(s)", source, dropped_duplicates
        )
    if not blocks:
        raise ValueError(f"{source}: date-range export contains no daily blocks.")
    return RangeExportBlocks(
        source=source,
        blocks=blocks,
        signatures=signatures,
        dropped_empty=dropped_empty,
        dropped_partial=dropped_partial,
        dropped_duplicates=dropped_duplicates,
    )


def _report_kind(source: str) -> str:
    """Return ``fipi`` / ``lipi`` (or the source name) for overlap detection."""
    match = re.search(
        r"(?:^|[_-])(fipi|lipi)(?:[_-]|$)", Path(source).stem, flags=re.IGNORECASE
    )
    return match.group(1).lower() if match else Path(source).stem.lower()


def _filename_range(source: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    match = _RANGE_NAME_RE.search(Path(source).name)
    if match is None:
        raise ValueError(
            f"{source}: date-range export has no date column and no "
            "YYYY-MM-DD_YYYY-MM-DD range in its filename; rename it with its export dates."
        )
    start = pd.Timestamp(match.group(1)).normalize()
    end = pd.Timestamp(match.group(2)).normalize()
    if start > end:
        raise ValueError(
            f"{source}: filename range starts after it ends "
            f"({match.group(1)} > {match.group(2)}); rename it with the correct end date."
        )
    return start, end


def _signatures_mirror(left: tuple[float, float], right: tuple[float, float]) -> bool:
    """True when two GRAND-TOTALs are opposites (FIPI vs LIPI) within tolerance."""
    for a, b in zip(left, right):
        if pd.isna(a) or pd.isna(b):
            continue
        if abs(a + b) > _SIGNATURE_TOLERANCE * max(abs(a), abs(b), 1.0):
            return False
    return True


def _align_blocks_to_days(
    blocks: RangeExportBlocks,
    days: list[pd.Timestamp],
    reference: dict[pd.Timestamp, list[tuple[float, float]]],
) -> list[pd.Timestamp]:
    assigned: list[pd.Timestamp] = []
    cursor = 0
    for number, signature in enumerate(blocks.signatures, start=1):
        if signature is None:
            raise ValueError(
                f"{blocks.source}: day block {number}/{len(blocks.signatures)} has no "
                "GRAND-TOTAL signature and cannot be aligned inside a partial range export."
            )
        match_at = None
        for index in range(cursor, len(days)):
            known = reference.get(days[index])
            if known and any(_signatures_mirror(signature, other) for other in known):
                match_at = index
                break
        if match_at is None:
            raise ValueError(
                f"{blocks.source}: day block {number}/{len(blocks.signatures)} matches no "
                "remaining session's GRAND-TOTAL; re-export the missing or overlapping day."
            )
        if match_at > cursor:
            missing = ", ".join(day.strftime("%Y-%m-%d") for day in days[cursor:match_at])
            LOGGER.warning("%s: no rows for session(s) %s", blocks.source, missing)
        assigned.append(days[match_at])
        cursor = match_at + 1
    if cursor < len(days):
        missing = ", ".join(day.strftime("%Y-%m-%d") for day in days[cursor:])
        LOGGER.warning("%s: no rows for session(s) %s", blocks.source, missing)
    return assigned


def parse_range_export_tables(
    tables: list[tuple[str, pd.DataFrame]],
    sessions: Iterable[object],
) -> tuple[pd.DataFrame, list[FlowParseReport]]:
    """Canonicalise NCCPL date-range exports using the PSX trading calendar.

    ``tables`` holds ``(source_name, frame)`` pairs; the date range is read
    from each source name.  ``sessions`` are the trading dates from the PSX
    price file.  Complete exports are dated positionally; exports with fewer
    blocks than sessions are aligned by matching their ``GRAND-TOTAL`` rows
    against the already-dated exports (FIPI and LIPI totals are mirrors).
    """
    dates = pd.to_datetime(list(sessions), errors="coerce")
    calendar = sorted(
        {pd.Timestamp(day).normalize() for day in dates if not pd.isna(day)}
    )
    if not calendar:
        raise ValueError("Date-range exports need PSX session dates to assign dates.")

    prepared: list[tuple[RangeExportBlocks, list[pd.Timestamp], bool]] = []
    reference: dict[pd.Timestamp, list[tuple[float, float]]] = {}
    for source, frame in tables:
        start, end = _filename_range(source)
        days = [day for day in calendar if start <= day <= end]
        if not days:
            raise ValueError(
                f"{source}: no PSX session between {start.date()} and {end.date()}."
            )
        blocks = split_range_export(frame, source=source)
        if len(blocks.blocks) > len(days):
            raise ValueError(
                f"{source}: found {len(blocks.blocks)} daily block(s) for {len(days)} "
                f"session(s) between {start.date()} and {end.date()}."
            )
        complete = len(blocks.blocks) == len(days)
        if complete:
            for day, signature in zip(days, blocks.signatures):
                if signature is not None:
                    reference.setdefault(day, []).append(signature)
        prepared.append((blocks, days, complete))

    flows_parts: list[pd.DataFrame] = []
    reports: list[FlowParseReport] = []
    used_days: dict[tuple[pd.Timestamp, str], str] = {}
    for blocks, days, complete in prepared:
        assigned = days if complete else _align_blocks_to_days(blocks, days, reference)
        kind = _report_kind(blocks.source)
        duplicate_days = [day for day in assigned if (day, kind) in used_days]
        if duplicate_days:
            # A single-day download is redundant when the matching range export
            # already covers that session (the yearly 2026 FIPI export contains
            # the same 2026-11-18 rows, fused with 2026-11-19).
            if (
                complete
                and len(blocks.blocks) == 1
                and blocks.signatures == [None]
                and len(assigned) == 1
            ):
                LOGGER.info(
                    "%s: skipped duplicate single-day export for %s; already covered by %s",
                    blocks.source,
                    assigned[0].strftime("%Y-%m-%d"),
                    used_days[(assigned[0], kind)],
                )
                continue
            first = duplicate_days[0]
            previous = used_days[(first, kind)]
            raise ValueError(
                f"{blocks.source}: session {first.date()} is already covered by "
                f"{previous}; remove overlapping exports."
            )
        for day in assigned:
            used_days[(day, kind)] = blocks.source
        dated = pd.concat(
            [block.assign(trade_date=day) for day, block in zip(assigned, blocks.blocks)],
            ignore_index=True,
        )
        parsed, report = parse_flow_frame(dated, source=blocks.source)
        flows_parts.append(parsed)
        reports.append(report)

    if not flows_parts:
        raise ValueError("No NCCPL date-range flow tables were parsed.")
    return pd.concat(flows_parts, ignore_index=True), reports


def read_nccpl_flows(path: Path | str) -> tuple[pd.DataFrame, FlowParseReport]:
    """Parse all flow tables in one CSV/XLSX export."""
    path = Path(path)
    parts: list[pd.DataFrame] = []
    reports: list[FlowParseReport] = []
    for source, frame in read_tables(path):
        if classify_table(frame) == "flows":
            try:
                parsed, report = parse_flow_frame(frame, source=source)
            except NoEquityRows:
                LOGGER.info("%s: skipped debt-only flow table", source)
                continue
            parts.append(parsed)
            reports.append(report)
    if not parts:
        raise ValueError(f"{path}: no NCCPL flow table found.")
    flows = pd.concat(parts, ignore_index=True)
    combined = FlowParseReport(
        source=str(path),
        rows_read=sum(report.rows_read for report in reports),
        rows_kept=len(flows),
        dropped_non_equity=sum(report.dropped_non_equity for report in reports),
        dropped_invalid=sum(report.dropped_invalid for report in reports),
        dropped_unmapped_cohort=sum(report.dropped_unmapped_cohort for report in reports),
        dropped_unmapped_sector=sum(report.dropped_unmapped_sector for report in reports),
    )
    for report in reports:
        for name, count in report.unmapped_cohorts.items():
            combined.unmapped_cohorts[name] = combined.unmapped_cohorts.get(name, 0) + count
        for name, count in report.unmapped_sectors.items():
            combined.unmapped_sectors[name] = combined.unmapped_sectors.get(name, 0) + count
    return flows, combined


def read_psx_prices(path: Path | str) -> pd.DataFrame:
    """Parse all price tables in one PSX sector-index CSV/XLSX file."""
    path = Path(path)
    default_sector = infer_sector_from_filename(path.name)
    parts: list[pd.DataFrame] = []
    for source, frame in read_tables(path):
        if classify_table(frame, default_sector=default_sector) == "prices":
            parts.append(parse_price_frame(frame, source=source, default_sector=default_sector))
    if not parts:
        raise ValueError(f"{path}: no PSX price table found.")
    return pd.concat(parts, ignore_index=True)


def _empty_prices() -> pd.DataFrame:
    prices = pd.DataFrame({column: pd.Series(dtype="float64") for column in PRICE_COLUMNS})
    prices["date"] = pd.to_datetime(prices["date"])
    prices["sector"] = prices["sector"].astype("string")
    return prices


def load_raw_directory(
    raw_dir: Path | str = RAW_DATA_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, list[FlowParseReport]]:
    """Load every CSV/XLSX below ``raw_dir`` into tidy ``(flows, prices, reports)``.

    Flow files need date, sector, client type and market type columns.  NCCPL
    Sector Wise date-range exports (no date column, ``GRAND-TOTAL`` blocks) are
    dated from the PSX price sessions in the same directory.  Price files need
    date, close and either a sector column or a sector name in the filename.
    Multiple files and multi-sheet workbooks are concatenated.

    When the balanced ``nccpl_fipi_lipi.csv`` produced by the merger is present,
    raw staging exports under ``nccpl/`` are ignored so they are not counted
    twice.
    """
    directory = Path(raw_dir)
    files = discover_raw_files(directory)
    merged_flows = directory / "nccpl_fipi_lipi.csv"
    staging_dir = (directory / "nccpl").resolve()
    if merged_flows.exists():
        staging = [path for path in files if path.resolve().is_relative_to(staging_dir)]
        if staging:
            LOGGER.info(
                "Using merged %s; ignoring %d staging export(s) under %s",
                merged_flows.name,
                len(staging),
                staging_dir,
            )
            files = [path for path in files if path.resolve() not in {p.resolve() for p in staging}]
    if not files:
        raise FileNotFoundError(f"No CSV/XLSX files found under {directory}.")

    flow_parts: list[pd.DataFrame] = []
    price_parts: list[pd.DataFrame] = []
    range_tables: list[tuple[str, pd.DataFrame]] = []
    reports: list[FlowParseReport] = []
    for path in files:
        default_sector = infer_sector_from_filename(path.name)
        for source, frame in read_tables(path):
            kind = classify_table(frame, default_sector=default_sector)
            if kind == "flows":
                try:
                    parsed, report = parse_flow_frame(frame, source=source)
                except NoEquityRows:
                    LOGGER.info("%s: skipped debt-only flow table", source)
                    continue
                flow_parts.append(parsed)
                reports.append(report)
            elif kind == "prices":
                price_parts.append(
                    parse_price_frame(frame, source=source, default_sector=default_sector)
                )
            elif is_range_export(frame, source=source):
                range_tables.append((source, frame))
            else:
                LOGGER.warning(
                    "%s: skipped table with unrecognised columns: %s",
                    source,
                    list(frame.columns)[:8],
                )

    if range_tables:
        if not price_parts:
            raise ValueError(
                f"Date-range NCCPL exports under {directory} have no date column; "
                "add a PSX price file with trading dates alongside them."
            )
        session_dates = pd.concat(price_parts, ignore_index=True)["date"].dropna().unique()
        range_flows, range_reports = parse_range_export_tables(range_tables, session_dates)
        flow_parts.append(range_flows)
        reports.extend(range_reports)

    if not flow_parts:
        raise ValueError(
            f"No flow rows found under {directory}. A flow file needs date, sector, "
            "client type and market type columns."
        )

    flows = pd.concat(flow_parts, ignore_index=True).drop_duplicates()
    flows = (
        flows.groupby(["date", "sector", "cohort"], as_index=False)[
            ["buy_pkr", "sell_pkr", "net_pkr"]
        ]
        .sum()
        .sort_values(["date", "sector", "cohort"])
        .reset_index(drop=True)
    )

    if price_parts:
        prices = pd.concat(price_parts, ignore_index=True)
        prices = (
            prices.drop_duplicates(subset=["date", "sector"], keep="last")
            .sort_values(["date", "sector"])
            .reset_index(drop=True)
        )
    else:
        prices = _empty_prices()

    return flows, prices, reports


if __name__ == "__main__":  # pragma: no cover - manual smoke test
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s | %(message)s")
    parser = argparse.ArgumentParser(description="Inspect real NCCPL/PSX raw exports.")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DATA_DIR)
    args = parser.parse_args()
    flows, prices, reports = load_raw_directory(args.raw_dir)
    print(f"flows={flows.shape} prices={prices.shape}")
    for report in reports:
        print(
            f"{report.source}: kept {report.rows_kept}/{report.rows_read} "
            f"(unmapped cohorts={report.dropped_unmapped_cohort}, "
            f"unmapped sectors={report.dropped_unmapped_sector})"
        )
