"""Unified ingestion for NCCPL participant flows and PSX price data.

``load_data("demo")`` reads the synthetic Parquet files produced by
:mod:`src.mock_data`; ``load_data("real")`` delegates to
:mod:`src.nccpl_parser`, which discovers CSV/XLSX exports under ``data/raw/``,
canonicalises client types and sectors, keeps only Equity-market rows, and
returns tidy frames.

The standard flow schema is::

    date, sector, cohort, buy_pkr, sell_pkr, net_pkr

and every ``(date, sector)`` group must have net flows summing to zero.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import PROCESSED_DATA_DIR, RAW_DATA_DIR
from src.nccpl_parser import FLOW_COLUMNS, PRICE_COLUMNS, load_raw_directory  # noqa: F401

SUM_TOLERANCE = 1e-3


def assert_zero_sum(flows: pd.DataFrame, tolerance: float = SUM_TOLERANCE) -> None:
    """Raise if cohort net flows do not net out within tolerance per day/sector."""
    if flows.empty:
        return
    sums = flows.groupby(["date", "sector"], sort=False)["net_pkr"].sum()
    offenders = sums[sums.abs() >= tolerance]
    if not offenders.empty:
        preview = offenders.head(5).to_string()
        raise AssertionError(
            "Daily cohort net flows do not sum to zero "
            f"(tolerance {tolerance:g}). Offending (date, sector) groups:\n{preview}"
        )


def _validate_flows(flows: pd.DataFrame) -> None:
    missing = [col for col in FLOW_COLUMNS if col not in flows.columns]
    if missing:
        raise ValueError(f"Missing required flow columns: {missing}")
    if flows.empty:
        raise ValueError("Flow data is empty.")

    if flows[["date", "sector", "cohort"]].isna().any().any():
        raise ValueError("Flow data contains null date/sector/cohort values.")
    if flows[["buy_pkr", "sell_pkr", "net_pkr"]].isna().any().any():
        raise ValueError("Flow data contains null buy/sell/net values.")
    if (flows["buy_pkr"] < -1e-9).any() or (flows["sell_pkr"] < -1e-9).any():
        raise ValueError("buy_pkr and sell_pkr must be non-negative.")


def _load_demo(processed_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    flows_path = processed_dir / "mock_flows.parquet"
    prices_path = processed_dir / "mock_prices.parquet"

    if not flows_path.exists() or not prices_path.exists():
        from src.mock_data import generate_mock_dataset, write_mock_dataset

        flows, prices = generate_mock_dataset()
        write_mock_dataset(flows, prices, flows_path, prices_path)

    flows = pd.read_parquet(flows_path)
    prices = pd.read_parquet(prices_path)
    flows["date"] = pd.to_datetime(flows["date"])
    prices["date"] = pd.to_datetime(prices["date"])
    return flows, prices


def _load_real(raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    flows, prices, _ = load_raw_directory(raw_dir)
    return flows, prices


def load_data(
    mode: str = "demo",
    *,
    raw_dir: Path | str | None = None,
    processed_dir: Path | str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load ``(flows_df, prices_df)`` in ``demo`` or ``real`` mode.

    In both modes the flow schema is standardised and the market-clearing
    identity is asserted. In ``real`` mode only Equity-market rows are kept.
    """
    mode_key = str(mode).strip().lower()
    if mode_key not in {"demo", "real"}:
        raise ValueError(f"mode must be 'demo' or 'real', got {mode!r}.")

    if mode_key == "demo":
        target_dir = Path(processed_dir) if processed_dir is not None else PROCESSED_DATA_DIR
        flows, prices = _load_demo(target_dir)
    else:
        target_dir = Path(raw_dir) if raw_dir is not None else RAW_DATA_DIR
        flows, prices = _load_real(target_dir)

    flows = flows[FLOW_COLUMNS].copy()
    flows["date"] = pd.to_datetime(flows["date"])
    _validate_flows(flows)
    assert_zero_sum(flows)

    prices = prices.copy()
    prices["date"] = pd.to_datetime(prices["date"])
    return flows.reset_index(drop=True), prices.reset_index(drop=True)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Load demo or real NCCPL/PSX data.")
    parser.add_argument("--mode", choices=["demo", "real"], default="demo")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DATA_DIR)
    args = parser.parse_args()
    flows, prices = load_data(args.mode, raw_dir=args.raw_dir)
    max_abs_sum = flows.groupby(["date", "sector"])["net_pkr"].sum().abs().max()
    print(f"mode={args.mode} flows={flows.shape} prices={prices.shape}")
    print(f"max |sum net_pkr| = {max_abs_sum:.3e}")


if __name__ == "__main__":
    main()
