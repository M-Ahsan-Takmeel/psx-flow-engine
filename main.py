"""End-to-end CLI for the PSX flow engine.

Examples
--------
    .venv/bin/python main.py --mode demo
    .venv/bin/python main.py --mode real
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

from src.config import (
    FORWARD_HORIZONS,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    TURNOVER_ROLLING_WINDOW,
)
from src.features import FEATURES_PATH, build_feature_matrix, save_features
from src.ingest import load_data
from src.models import (
    compute_lead_lag_metrics,
    fit_all_sector_hmms,
    save_model_outputs,
)
from src.nccpl_parser import discover_raw_files
from src.visualize import DEFAULT_OUTPUT, plot_linkedin_heatmap

LOGGER = logging.getLogger("psx_flow_engine")
LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(message)s"
DATE_FORMAT = "%H:%M:%S"


def configure_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(level=level, format=LOG_FORMAT, datefmt=DATE_FORMAT)


def real_data_instructions(raw_dir: Path = RAW_DATA_DIR) -> str:
    """Friendly guidance shown when ``--mode real`` has no input files."""
    flow_path = raw_dir / "nccpl_fipi_lipi.csv"
    price_path = raw_dir / "psx_sector_prices.csv"
    return f"""No NCCPL/PSX input files found in {raw_dir}.

Add at least one flow export and rerun `main.py --mode real`:

  {flow_path}
    Trade Date,Sector,Client Type,Market Type,Buy Value (PKR),Sell Value (PKR),Net Value (PKR)

  {price_path}   (optional, but needed for HMM regimes)
    Trade Date,Sector,Open,High,Low,Close,Volume,Total Traded Value (PKR)

CSV, XLSX and multi-sheet workbooks are all supported. Client types such as
FOREIGN CORPORATES, BANKS / DFI and BROKER PROPRIETARY TRADING are mapped
automatically; unmapped rows are logged and skipped. See README.md
("Real data inputs") for the full schema and accepted aliases.

Build these files automatically with:

  .venv/bin/python -m src.fetch_real_data --fetch-prices
  .venv/bin/python -m src.fetch_real_data --merge-nccpl-dir <staging-folder>"""


def run_pipeline(
    mode: str = "demo",
    heatmap_path: str | Path = DEFAULT_OUTPUT,
    raw_dir: str | Path | None = None,
) -> Path:
    """Run ingestion → features → models → heatmap and return the PNG path."""
    started = time.perf_counter()

    LOGGER.info("[1/5] Loading %s data", mode)
    flows, prices = load_data(mode, raw_dir=raw_dir)
    LOGGER.info(
        "      flows=%s | prices=%s | sessions=%s",
        flows.shape,
        prices.shape,
        flows["date"].nunique(),
    )
    if mode == "real" and prices.empty:
        raise RuntimeError(
            "Real mode needs a price file (date, sector, close/OHLCV) under data/raw/ "
            "to build returns and HMM regimes."
        )
    if prices.empty:
        raise RuntimeError("No prices available; cannot build features or regimes.")

    LOGGER.info("[2/5] Building feature matrix")
    features = build_feature_matrix(flows, prices)
    if features.empty:
        minimum = TURNOVER_ROLLING_WINDOW + max(FORWARD_HORIZONS) + 1
        raise RuntimeError(
            f"Only {flows['date'].nunique()} sessions were loaded; the feature matrix "
            f"is empty. Add more history to {raw_dir or 'data/raw'} "
            f"(at least {minimum} sessions are needed for the 20-day warm-up and "
            f"{max(FORWARD_HORIZONS)}-day forward targets)."
        )
    save_features(features)
    LOGGER.info(
        "      features=%s | %s -> %s | saved to %s",
        features.shape,
        features["date"].min().date(),
        features["date"].max().date(),
        FEATURES_PATH,
    )

    LOGGER.info("[3/5] Running lead-lag inference (HAC OLS, IC, Granger)")
    ic_matrix, tstat_matrix, pval_matrix, granger_matrix = compute_lead_lag_metrics(features)
    LOGGER.info(
        "      mean IC: Mutual Funds=%+.4f | Foreign Corporates=%+.4f",
        ic_matrix.loc["Mutual Funds"].mean(),
        ic_matrix.loc["Foreign Corporates"].mean(),
    )

    LOGGER.info("[4/5] Fitting 3-state sector HMMs")
    regimes, exit_liquidity, hmm_results = fit_all_sector_hmms(features, prices)
    save_model_outputs(
        ic_matrix,
        tstat_matrix,
        pval_matrix,
        granger_matrix,
        exit_liquidity,
        regimes,
    )
    LOGGER.info(
        "      regimes=%s | exit-liquidity=%s | saved to %s",
        regimes.shape,
        exit_liquidity.shape,
        PROCESSED_DATA_DIR / "regimes.parquet",
    )
    for sector, result in hmm_results.items():
        counts = result.state_counts.to_dict()
        LOGGER.debug("      %s: %s", sector, counts)

    LOGGER.info("[5/5] Rendering heatmap")
    heatmap = plot_linkedin_heatmap(
        ic_matrix,
        pval_matrix,
        exit_liquidity,
        output_path=heatmap_path,
    )
    size_kb = heatmap.stat().st_size / 1024
    elapsed = time.perf_counter() - started
    LOGGER.info("      %s (%.0f KB)", heatmap, size_kb)
    LOGGER.info("Pipeline complete in %.1fs", elapsed)
    return heatmap


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the PSX NCCPL flow engine end to end."
    )
    parser.add_argument(
        "--mode",
        choices=("demo", "real"),
        default="demo",
        help="demo uses synthetic Parquet data; real reads data/raw CSV/XLSX files",
    )
    parser.add_argument(
        "--heatmap",
        type=Path,
        default=Path(DEFAULT_OUTPUT),
        help=f"output PNG path (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path(RAW_DATA_DIR),
        help=f"real-mode input directory (default: {RAW_DATA_DIR})",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING"),
        default="INFO",
        help="logging verbosity (default: INFO)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging(getattr(logging, args.log_level))

    if args.mode == "real" and not discover_raw_files(args.raw_dir):
        print(real_data_instructions(args.raw_dir))
        return 0

    try:
        run_pipeline(
            mode=args.mode,
            heatmap_path=args.heatmap,
            raw_dir=args.raw_dir if args.mode == "real" else None,
        )
    except RuntimeError as exc:
        LOGGER.error("%s", exc)
        return 2
    except Exception:
        LOGGER.exception("Pipeline failed")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
