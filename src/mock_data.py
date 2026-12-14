"""Realistic synthetic NCCPL participant flows and PSX sector prices.

The generator is deliberately *price-first*: sector paths are simulated with
market cycles, multi-day markups, volatility clustering and occasional
circuit-breaker locks.  Cohort flows are then derived from those paths so the
behavioural stories (early institutional accumulation, retail exit liquidity,
month-end CSF churn) are embedded in the data rather than attached as labels.

Accounting guarantees
---------------------
* ``buy_pkr`` and ``sell_pkr`` are non-negative.
* ``net_pkr == buy_pkr - sell_pkr`` exactly.
* For every ``(date, sector)``, ``sum(net_pkr) == 0`` across all 11 cohorts.

Run directly to (re)build the demo parquet files::

    .venv/bin/python -m src.mock_data
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    COHORTS,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    REFERENCE_COHORT,
    TARGET_SECTORS,
)

DEFAULT_N_DAYS = 750
DEFAULT_START_DATE = "2023-01-02"
DEFAULT_FLOWS_PATH = PROCESSED_DATA_DIR / "mock_flows.parquet"
DEFAULT_PRICES_PATH = PROCESSED_DATA_DIR / "mock_prices.parquet"

# PSX circuit breakers historically kick in at +/-7.5%; the spec asks for
# lock days with |daily_return| >= 0.074, so 7.5% locks satisfy it.
CIRCUIT_LOCK_RETURN = 0.075
CIRCUIT_THRESHOLD = 0.074

# Per-sector simulation profiles: starting price (PKR), market beta,
# baseline daily volatility, and baseline daily traded value (PKR).
SECTOR_PROFILES: dict[str, dict[str, float]] = {
    "Commercial Banks": {"price": 45.0, "beta": 1.05, "vol": 0.012, "value": 6.5e9},
    "Oil & Gas Exploration": {"price": 120.0, "beta": 0.95, "vol": 0.014, "value": 4.0e9},
    "Cement": {"price": 320.0, "beta": 1.20, "vol": 0.016, "value": 3.0e9},
    "Fertilizer": {"price": 260.0, "beta": 0.90, "vol": 0.013, "value": 2.2e9},
    "Technology & Communication": {"price": 85.0, "beta": 1.30, "vol": 0.020, "value": 2.8e9},
    "Power Generation": {"price": 28.0, "beta": 0.85, "vol": 0.013, "value": 1.6e9},
    "Oil & Gas Marketing": {"price": 180.0, "beta": 1.00, "vol": 0.014, "value": 1.8e9},
}

# Average share of one-side gross activity; sums to 1.0.
COHORT_PARTICIPATION: dict[str, float] = {
    "Foreign Corporates": 0.11,
    "Overseas Pakistanis": 0.040,
    "Foreign Individuals": 0.030,
    "Mutual Funds": 0.140,
    "Banks / DFIs": 0.080,
    "Insurance Companies": 0.035,
    "Companies": 0.080,
    "Broker Proprietary": 0.100,
    "Individuals": 0.340,
    "NBFCs": 0.025,
    "Other Organizations": 0.020,
}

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
FLOW_COLUMNS = ["date", "sector", "cohort", "buy_pkr", "sell_pkr", "net_pkr"]


@dataclass(frozen=True)
class MarkupEpisode:
    """A planned multi-day sector markup."""

    start: int
    length: int
    daily_return: float
    strength: float  # normalised to [0, 1] for flow sizing


@dataclass
class PriceContext:
    """Simulation state needed to build flows consistently with prices."""

    dates: pd.DatetimeIndex
    sectors: list[str]
    returns: np.ndarray  # (n_sectors, n_days)
    traded_value: np.ndarray  # (n_sectors, n_days), PKR
    episodes: dict[str, list[MarkupEpisode]]
    top_mask: np.ndarray  # (n_sectors, n_days) exhaustion/top windows
    month_end_mask: np.ndarray  # (n_days,) last 5 trading days of month


def trading_days(n_days: int = DEFAULT_N_DAYS, start: str = DEFAULT_START_DATE) -> pd.DatetimeIndex:
    """Business-day trading calendar (Mon-Fri)."""
    if n_days <= 0:
        raise ValueError("n_days must be positive.")
    return pd.bdate_range(start=start, periods=n_days, freq="B")


def _build_episodes(rng: np.random.Generator, n_days: int) -> list[MarkupEpisode]:
    """Schedule non-overlapping multi-day markups for one sector."""
    n_episodes = int(rng.integers(5, 9))
    starts: list[int] = []
    attempts = 0
    while len(starts) < n_episodes and attempts < 2_000:
        attempts += 1
        candidate = int(rng.integers(15, n_days - 12))
        if all(abs(candidate - existing) >= 14 for existing in starts):
            starts.append(candidate)
    starts.sort()

    episodes: list[MarkupEpisode] = []
    for start in starts:
        length = int(rng.integers(3, 7))  # 3-6 sessions
        daily = float(rng.uniform(0.010, 0.024))
        strength = float(np.clip((daily - 0.010) / 0.014, 0.0, 1.0))
        episodes.append(MarkupEpisode(start, length, daily, strength))
    return episodes


def _month_end_mask(dates: pd.DatetimeIndex) -> np.ndarray:
    """Last five trading sessions of each calendar month."""
    last_five = dates.to_series().groupby(dates.to_period("M")).tail(5).index
    return dates.isin(last_five)


def _simulate_market(rng: np.random.Generator, n_days: int) -> np.ndarray:
    """Market return series with stochastic volatility and stress windows."""
    base_vol = 0.0075
    log_vol = np.empty(n_days)
    log_vol[0] = np.log(base_vol)
    for t in range(1, n_days):
        log_vol[t] = 0.94 * log_vol[t - 1] + 0.06 * np.log(base_vol) + 0.10 * rng.standard_normal()
    vol = np.exp(log_vol)

    for _ in range(3):
        start = int(rng.integers(0, max(n_days - 20, 1)))
        length = int(rng.integers(8, 20))
        vol[start : start + length] *= rng.uniform(1.5, 2.2)

    return 0.00025 + vol * rng.standard_normal(n_days)


def _simulate_prices(
    rng: np.random.Generator, n_days: int = DEFAULT_N_DAYS
) -> tuple[pd.DataFrame, PriceContext]:
    """Simulate OHLCV for every target sector."""
    dates = trading_days(n_days)
    sectors = list(TARGET_SECTORS)
    n_sectors = len(sectors)
    market_returns = _simulate_market(rng, n_days)
    month_end = _month_end_mask(dates)

    returns = np.zeros((n_sectors, n_days))
    traded_value = np.zeros((n_sectors, n_days))
    top_mask = np.zeros((n_sectors, n_days), dtype=bool)
    episodes_by_sector: dict[str, list[MarkupEpisode]] = {}
    rows: list[pd.DataFrame] = []

    for si, sector in enumerate(sectors):
        profile = SECTOR_PROFILES[sector]
        episodes = _build_episodes(rng, n_days)
        episodes_by_sector[sector] = episodes

        base_vol = profile["vol"]
        log_vol = np.empty(n_days)
        log_vol[0] = np.log(base_vol)
        for t in range(1, n_days):
            log_vol[t] = (
                0.93 * log_vol[t - 1] + 0.07 * np.log(base_vol) + 0.11 * rng.standard_normal()
            )
        vol = np.exp(log_vol)

        # Idiosyncratic volatility storms.
        for _ in range(int(rng.integers(1, 4))):
            start = int(rng.integers(0, max(n_days - 25, 1)))
            length = int(rng.integers(8, 22))
            vol[start : start + length] *= rng.uniform(1.4, 2.0)

        markup_drift = np.zeros(n_days)
        volume_boost = np.ones(n_days)

        for episode in episodes:
            start = episode.start
            end = min(start + episode.length, n_days)
            markup_drift[start:end] += episode.daily_return
            volume_boost[start:end] *= 1.55
            vol[start:end] *= 1.10

            # Exhaustion/top window: final two markup days plus three after.
            top_start = max(start + episode.length - 2, 0)
            top_end = min(start + episode.length + 3, n_days)
            top_mask[si, top_start:top_end] = True
            vol[top_start:top_end] *= 1.65
            volume_boost[top_start:top_end] *= 1.40

            # Post-markup giveback (retail provides exit liquidity).
            for t in range(start + episode.length, min(start + episode.length + 4, n_days)):
                markup_drift[t] -= 0.006

        lock_mask = rng.random(n_days) < 0.008
        lock_sign = np.where(rng.random(n_days) < 0.55, 1.0, -1.0)

        open_ = np.empty(n_days)
        high = np.empty(n_days)
        low = np.empty(n_days)
        close = np.empty(n_days)
        volume = np.empty(n_days, dtype=np.int64)

        prev_close = profile["price"] * rng.uniform(0.75, 1.25)
        for t in range(n_days):
            if lock_mask[t]:
                ret = lock_sign[t] * CIRCUIT_LOCK_RETURN
                op = cl = prev_close * (1.0 + ret)
                hi = lo = cl
                target_value = profile["value"] * 0.20 * rng.lognormal(0.0, 0.20)
                typical_price = cl
            else:
                ret = (
                    profile["beta"] * market_returns[t]
                    + 0.00020
                    + vol[t] * rng.standard_normal()
                    + markup_drift[t]
                )
                ret = float(np.clip(ret, -np.log(1.073), np.log(1.073)))
                gap = float(np.clip(rng.normal(0.0, 0.30 * vol[t]), -0.03, 0.03))
                op = prev_close * np.exp(gap)
                cl = prev_close * np.exp(ret)
                hi = max(op, cl) * np.exp(abs(rng.normal(0.0, 0.35 * vol[t])))
                lo = min(op, cl) * np.exp(-abs(rng.normal(0.0, 0.35 * vol[t])))
                turnover_multiplier = 1.0 + 1.6 * abs(ret) / max(base_vol, 1e-9)
                target_value = (
                    profile["value"]
                    * turnover_multiplier
                    * volume_boost[t]
                    * rng.lognormal(0.0, 0.28)
                )
                typical_price = (hi + lo + cl) / 3.0

            op, hi, lo, cl = (round(float(x), 2) for x in (op, hi, lo, cl))
            hi = max(hi, op, cl)
            lo = min(lo, op, cl)

            shares = max(int(target_value / max(typical_price, 1e-9)), 100)
            value = float(shares * typical_price)

            open_[t], high[t], low[t], close[t] = op, hi, lo, cl
            volume[t] = shares
            traded_value[si, t] = value
            returns[si, t] = cl / prev_close - 1.0
            prev_close = cl

        rows.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "sector": sector,
                    "open": open_,
                    "high": high,
                    "low": low,
                    "close": close,
                    "volume": volume,
                    "total_traded_value_pkr": traded_value[si],
                }
            )
        )

    prices = pd.concat(rows, ignore_index=True).sort_values(["date", "sector"]).reset_index(drop=True)
    context = PriceContext(
        dates=dates,
        sectors=sectors,
        returns=returns,
        traded_value=traded_value,
        episodes=episodes_by_sector,
        top_mask=top_mask,
        month_end_mask=month_end,
    )
    return prices, context


def _simulate_flows(rng: np.random.Generator, context: PriceContext) -> pd.DataFrame:
    """Derive zero-sum cohort flows from the simulated price context."""
    sectors = context.sectors
    dates = context.dates
    n_sectors = len(sectors)
    n_days = len(dates)
    n_cohorts = len(COHORTS)
    value = context.traded_value

    idx = {cohort: i for i, cohort in enumerate(COHORTS)}
    mf, fc = idx["Mutual Funds"], idx["Foreign Corporates"]
    ind, banks, broker = idx["Individuals"], idx["Banks / DFIs"], idx["Broker Proprietary"]

    # Signed pressure in PKR; later centred to sum to zero.
    pressure = rng.normal(0.0, 0.006, size=(n_cohorts, n_sectors, n_days)) * value[None, :, :]

    # 1) Mutual Funds and Foreign Corporates accumulate 2-5 sessions before markups.
    lead_weights = ((5, 0.35), (4, 0.60), (3, 0.90), (2, 1.25))
    for si, sector in enumerate(sectors):
        for episode in context.episodes[sector]:
            amplitude = value[si] * (0.012 + 0.012 * episode.strength)
            for lead, weight in lead_weights:
                t = episode.start - lead
                if 0 <= t < n_days:
                    pressure[mf, si, t] += amplitude[t] * weight
                    pressure[fc, si, t] += amplitude[t] * 0.75 * weight

    # 2) Individuals chase high-volatility exhaustion/top windows; institutions distribute.
    top_intensity = np.where(
        context.top_mask,
        rng.uniform(0.022, 0.042, size=(n_sectors, n_days)),
        0.0,
    )
    pressure[ind] += value * top_intensity
    pressure[mf] -= value * top_intensity * 0.35
    pressure[fc] -= value * top_intensity * 0.30

    # 3) Last-five-session CSF rollover: gross churn spike plus alternating direction.
    month_sign = np.where(dates.to_period("M").asi8 % 2 == 0, 1.0, -1.0)
    for t in np.flatnonzero(context.month_end_mask):
        pressure[banks, :, t] += value[:, t] * 0.012 * month_sign[t]
        pressure[broker, :, t] += value[:, t] * 0.008 * month_sign[t]

    # Market clearing: cohort net flows sum to zero on every (date, sector).
    pressure -= pressure.mean(axis=0, keepdims=True)

    gross_multiplier = np.ones((n_cohorts, n_sectors, n_days))
    gross_multiplier[broker][:, context.month_end_mask] = 2.4
    gross_multiplier[banks][:, context.month_end_mask] = 2.1

    shares = np.array([COHORT_PARTICIPATION[c] for c in COHORTS])[:, None, None]
    base_gross = shares * value[None, :, :]
    gross = np.maximum(base_gross * gross_multiplier, 2.1 * np.abs(pressure))

    buy = gross / 2.0 + pressure
    sell = gross / 2.0 - pressure
    if buy.min() < 0 or sell.min() < 0:
        raise RuntimeError("Generated negative buy/sell values; pressure exceeds gross capacity.")

    # Whole rupees keep the zero-sum identity exact in float64.
    buy = np.rint(buy)
    sell = np.rint(sell)
    net = buy - sell

    reference = idx[REFERENCE_COHORT]
    buy[reference] -= net.sum(axis=0)
    net = buy - sell

    max_abs_sum = float(np.abs(net.sum(axis=0)).max())
    if max_abs_sum > 1e-6:
        raise RuntimeError(f"Zero-sum violation in generated flows: {max_abs_sum:.6g}")

    buy_long = buy.transpose(2, 1, 0).reshape(-1)
    sell_long = sell.transpose(2, 1, 0).reshape(-1)
    net_long = net.transpose(2, 1, 0).reshape(-1)

    flows = pd.DataFrame(
        {
            "date": np.repeat(dates.to_numpy(), n_sectors * n_cohorts),
            "sector": np.tile(np.repeat(np.array(sectors), n_cohorts), n_days),
            "cohort": np.tile(np.array(COHORTS), n_days * n_sectors),
            "buy_pkr": buy_long.astype("float64"),
            "sell_pkr": sell_long.astype("float64"),
            "net_pkr": net_long.astype("float64"),
        }
    )
    return flows.sort_values(["date", "sector", "cohort"]).reset_index(drop=True)


def generate_mock_dataset(
    n_days: int = DEFAULT_N_DAYS,
    seed: int = RANDOM_SEED,
    start: str = DEFAULT_START_DATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(flows_df, prices_df)`` for ``n_days`` synthetic sessions."""
    price_rng = np.random.default_rng(seed)
    flow_rng = np.random.default_rng(seed + 1)

    prices, context = _simulate_prices(price_rng, n_days=n_days)
    # Allow alternate calendars without regenerating the price simulation.
    if start != DEFAULT_START_DATE:
        prices = prices.copy()
        shift = pd.Timestamp(start) - pd.Timestamp(DEFAULT_START_DATE)
        prices["date"] = prices["date"] + shift
        context.dates = pd.DatetimeIndex(prices["date"].drop_duplicates().sort_values())
        context.month_end_mask = _month_end_mask(context.dates)

    # _simulate_flows reads context.dates, which was already shifted above.
    flows = _simulate_flows(flow_rng, context)

    return flows[FLOW_COLUMNS], prices[PRICE_COLUMNS]


def write_mock_dataset(
    flows: pd.DataFrame,
    prices: pd.DataFrame,
    flows_path: Path | str = DEFAULT_FLOWS_PATH,
    prices_path: Path | str = DEFAULT_PRICES_PATH,
) -> tuple[Path, Path]:
    """Persist the demo data as Parquet."""
    flows_path = Path(flows_path)
    prices_path = Path(prices_path)
    flows_path.parent.mkdir(parents=True, exist_ok=True)
    prices_path.parent.mkdir(parents=True, exist_ok=True)
    flows.to_parquet(flows_path, index=False)
    prices.to_parquet(prices_path, index=False)
    return flows_path, prices_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic PSX/NCCPL demo data.")
    parser.add_argument("--days", type=int, default=DEFAULT_N_DAYS)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--start", type=str, default=DEFAULT_START_DATE)
    parser.add_argument("--flows-out", type=Path, default=DEFAULT_FLOWS_PATH)
    parser.add_argument("--prices-out", type=Path, default=DEFAULT_PRICES_PATH)
    args = parser.parse_args()

    flows, prices = generate_mock_dataset(args.days, args.seed, args.start)
    flows_path, prices_path = write_mock_dataset(flows, prices, args.flows_out, args.prices_out)
    max_abs_sum = flows.groupby(["date", "sector"])["net_pkr"].sum().abs().max()
    print(f"flows:  {flows.shape} -> {flows_path}")
    print(f"prices: {prices.shape} -> {prices_path}")
    print(f"max |sum net_pkr| per (date, sector): {max_abs_sum:.3e}")


if __name__ == "__main__":
    main()
