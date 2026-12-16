# psx-flow-engine

![PSX Institutional Flow & Sector Rotation Matrix](output/psx_fipi_lipi_heatmap.png)

![Data: synthetic demo](https://img.shields.io/badge/data-synthetic%20demo-orange)

> **Chart provenance:** the heatmap above was generated with
> `main.py --mode demo` using the synthetic price/flow generator. After fetching
> or staging real exports, run `main.py --mode real` to regenerate it and update
> this badge to `real`.

Analytics engine for NCCPL participant-wise flow data on the Pakistan Stock
Exchange (PSX): cohort-level positioning, sector rotation, forward-return
regressions, and Hidden Markov market regimes.

## Status

**All steps complete** — environment/config, synthetic data generator, unified
demo/real ingestion, a dedicated NCCPL/PSX real-data adapter, a PSX price
fetcher plus NCCPL FIPI/LIPI merger, the zero-lookahead feature matrix,
lead-lag inference, 3-state HMM regimes, and the publication heatmap.
`main.py --mode demo` runs the whole pipeline end to end; real exports drop into
`data/raw/` (or are fetched with `src/fetch_real_data.py`) and run with
`main.py --mode real`.

## Environment

| Item | Value |
| --- | --- |
| OS / Python | Linux, Python 3.13.5 (`.venv`) |
| CPU / RAM | 2 cores, 2.7 GB |
| Disk | ~2 GB free after install |

All dependencies are pinned in [`requirements.txt`](requirements.txt). Setup:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Matplotlib runs headless, so use the `Agg` backend when rendering figures
(e.g. `matplotlib.use("Agg")`).

## Layout

```text
psx-flow-engine/
├── data/
│   ├── raw/            # source NCCPL exports, untouched
│   └── processed/      # validated tidy Parquet (one row per date/cohort/sector)
├── output/             # generated figures, tables, model artifacts
├── src/
│   ├── __init__.py
│   ├── config.py       # single source of truth for cohorts, sectors, constants
│   ├── mock_data.py    # synthetic price/flow generator
│   ├── ingest.py       # unified demo/real loaders + validation
│   ├── nccpl_parser.py # real NCCPL/PSX adapter + alias mapping
│   ├── fetch_real_data.py # PSX EOD fetcher + FIPI/LIPI merger
│   ├── features.py     # flow shocks, controls, forward targets
│   ├── models.py       # lead-lag OLS/IC/Granger + HMM regimes
│   └── visualize.py    # two-panel dark heatmap (Agg backend)
├── main.py             # argparse CLI: full pipeline, --mode demo|real
├── tests/
│   ├── conftest.py
│   ├── fixtures/
│   │   ├── nccpl_fipi_lipi_sample.csv
│   │   └── psx_sector_prices_sample.csv
│   ├── test_config.py
│   ├── test_mock_data.py
│   ├── test_ingest.py
│   ├── test_nccpl_parser.py
│   ├── test_fetch_real_data.py
│   ├── test_features.py
│   ├── test_models.py
│   └── test_pipeline.py
├── requirements.txt
└── README.md
```

## Configuration (`src/config.py`)

- **`COHORTS`** — all 11 NCCPL participant cohorts.
- **`DISPLAY_COHORTS`** — the 8 cohorts used as heatmap rows; excludes
  Foreign Individuals, NBFCs, and Other Organizations.
- **`REFERENCE_COHORT`** — `"Other Organizations"`, dropped from multivariate
  regressions. Cohort net flows sum to approximately zero, so including all
  11 cohorts plus an intercept would be exactly collinear.
- **`REGRESSION_COHORTS`** — the remaining 10 cohorts, used as regressors.
- **`TARGET_SECTORS`** — the 7 sectors tracked through the pipeline.
- **Modelling constants** — 20-day turnover window, forward horizons of
  1/3/5/10 days, a 3-state HMM, and seed 42.
- Paths (`RAW_DATA_DIR`, `PROCESSED_DATA_DIR`, `OUTPUT_DIR`) resolve relative to
  the repository, independent of the working directory.

A module-level `_validate_config()` fails fast if the cohort/sector sets or
constants become inconsistent.

## Data layer

### Synthetic demo (`src/mock_data.py`)

The generator is **price-first**: 750 business days (from 2023-01-02) are
simulated for all 7 sectors, then cohort flows are derived from those paths so
the behavioural effects are real signal, not labels.

- Prices include a common market factor, volatility clustering, multi-day
  sector markups, and occasional ±7.5% circuit-breaker lock days. Normal moves
  are capped below the 7.4% circuit threshold; lock days have
  `open == high == low == close`.
- `Mutual Funds` and `Foreign Corporates` accumulate 2–5 sessions before
  markups, which gives their flows predictive power for forward returns.
- `Individuals` buy heavily during high-volatility exhaustion/top windows while
  institutions distribute (retail exit liquidity).
- `Broker Proprietary` and `Banks / DFIs` show a roughly 2× gross-flow spike in
  the last five trading sessions of each month (CSF rollover week).

Generated artifacts:

- `data/processed/mock_prices.parquet` — 5,250 rows.
- `data/processed/mock_flows.parquet` — 57,750 rows.

### Loading (`src/ingest.py`)

```python
from src.ingest import load_data

flows, prices = load_data("demo")   # auto-generates mock files if missing
flows, prices = load_data("real")   # reads data/raw/**/*.csv|xlsx|xls
```

Flow schema (both modes):

| Column | Meaning |
| --- | --- |
| `date` | trading session |
| `sector` | PSX sector |
| `cohort` | one of the 11 NCCPL cohorts |
| `buy_pkr` / `sell_pkr` | non-negative gross participant value |
| `net_pkr` | `buy_pkr - sell_pkr` |

Price schema: `date, sector, open, high, low, close, volume,
total_traded_value_pkr`.

Real mode requires `date`, `sector`, `cohort`, `market_type` and flow values;
column aliases such as `Trade Date`, `Client Category`, `Buy Value (PKR)` are
normalised automatically. Rows are filtered to `market_type == "Equity"`
(dropping T-Bill/Sukuk debt flows), and every `(date, sector)` group is asserted
to satisfy `abs(sum(net_pkr)) < 1e-3`. Price files are optional; without one,
an empty price frame is returned.

### Fetching real inputs (`src/fetch_real_data.py`)

Two commands move the project from demo data to real data:

```bash
# 1. PSX historical prices for each liquid sector basket
.venv/bin/python -m src.fetch_real_data --fetch-prices

# 2. Merge every FIPI/LIPI export in a staging folder
.venv/bin/python -m src.fetch_real_data --merge-nccpl-dir data/raw/nccpl
```

`--fetch-prices` POSTs each constituent to the PSX Data Portal historical page
(`https://dps.psx.com.pk/historical`) with a browser `User-Agent`,
`X-Requested-With: XMLHttpRequest`, the historical-page `Referer`, a 1-second
delay between requests and two bounded retries. The response is an HTML table
with `TIME/OPEN/HIGH/LOW/CLOSE/VOLUME` columns, parsed with BeautifulSoup's
built-in `html.parser` (no `lxml` or extra C dependency required). Turnover is
`close * volume` per constituent.

The sector → basket map lives in `PSX_SECTOR_BASKETS` in `src/config.py` (for
example `Commercial Banks → MEBL, MCB, UBL, HBL, BAHL`). Constituent rows are
combined per `(date, sector)` by summing volume and turnover and computing
turnover-weighted OHLC, then each sector is rebased to a close of `1000.0` on
its first date. Failed symbols are logged and skipped, and the command only
fails when no constituent returns usable rows. Output is
`data/raw/psx_sector_prices.csv` in the schema below.

`--merge-nccpl-dir` recursively reads every CSV/XLSX below the folder, maps
client types and sector aliases through `src/nccpl_parser.py`, tags
`Market Type = Equity`, drops debt/non-target rows, and merges FIPI + LIPI on
`(date, sector, cohort)`. Missing cohorts are filled with zeros and each
`(date, sector)` block is rebalanced so all 11 cohorts net to zero. The written
`data/raw/nccpl_fipi_lipi.csv` is then re-parsed by the adapter as a validation
step.

Useful flags: `--sectors`, `--prices-out`, `--flows-out`, `--delay`,
`--timeout`, `--proxy` and `--log-level`. Both jobs are covered by offline
tests (fake HTTP session and local FIPI/LIPI fixtures); pytest never touches the
live PSX endpoint.

**If `--fetch-prices` fails with HTTP 403.** The portal's WAF rejects POST/AJAX
requests to `/historical` and `/timeseries/...` from some networks and regions
(GET pages still return 200, and even a real browser on the page receives 403).
Route the fetch through an allowed egress with `--proxy URL` (or set
`PSX_PROXY` in `src/config.py`, or the standard `HTTPS_PROXY`/`HTTP_PROXY`
environment variables). The command reports a specific 403 hint when every
constituent is blocked.

### Real data inputs (`src/nccpl_parser.py`)

Drop exports into `data/raw/`; CSV, XLSX and multi-sheet workbooks are read
recursively. Header rows are detected after any preamble/title lines, and
`Trade Date` values may be ISO, day-first or Excel serial dates. `&`/`and`,
slashes, case and extra whitespace are ignored during alias matching.

#### `data/raw/nccpl_fipi_lipi.csv`

Exact expected headers (extra columns are ignored):

```csv
Trade Date,Sector,Client Type,Market Type,Buy Value (PKR),Sell Value (PKR),Net Value (PKR)
14-11-2025,COMMERCIAL BANKS,FOREIGN CORPORATES,Equity,125000000,98000000,27000000
14-11-2025,COMMERCIAL BANKS,MUTUAL FUNDS,Equity,95000000,101000000,-6000000
14-11-2025,OIL & GAS EXPLORATION COMPANIES,BANKS / DFI,Equity,45000000,30000000,15000000
14-11-2025,CEMENT,BROKER PROPRIETARY TRADING,Equity,70000000,82000000,-12000000
14-11-2025,T-BILLS / SUKUK,MUTUAL FUNDS,Debt,8000000000,0,8000000000
```

The rows above are abridged; every `(date, sector)` block must contain all eleven
cohorts and net to zero.

- **`Sector`** is mapped to `TARGET_SECTORS`; raw names such as
  `OIL & GAS EXPLORATION COMPANIES`, `POWER GENERATION & DISTRIBUTION` and
  `OIL & GAS MARKETING COMPANIES` resolve to the canonical sectors. Rows in
  other PSX sectors are reported and skipped.
- **`Client Type`** is mapped to `COHORTS`; accepted raw forms include
  `FOREIGN CORPORATES`, `OVERSEAS PAKISTANIS`, `MUTUAL FUNDS`, `BANKS / DFI`,
  `INSURANCE COMPANIES`, `COMPANIES`, `BROKER PROPRIETARY TRADING`,
  `INDIVIDUALS`, `NBFC`, `OTHERS`. Unmapped client types are **logged with
  their row counts and skipped** — never dropped silently.
- **`Market Type`** must be present. Equity/Ready/Cash rows are kept; anything
  containing Debt, T-Bill, Sukuk, Bond or Money Market is discarded.
- `Net Value (PKR)` is optional; when absent it is computed as
  `Buy Value - Sell Value`. Every `(date, sector)` must net to zero across the
  eleven cohorts.

#### `data/raw/psx_sector_prices.csv`

Exact expected headers (`Market Type` is optional):

```csv
Trade Date,Sector,Open,High,Low,Close,Volume,Total Traded Value (PKR)
14-11-2025,COMMERCIAL BANKS,14529.01,14732.87,14427.30,14645.00,100000000,1464500000000
14-11-2025,OIL & GAS EXPLORATION COMPANIES,11523.00,11684.69,11442.34,11615.00,100000000,1161500000000
17-11-2025,CEMENT,42112.00,42674.00,41850.00,42520.00,102000000,4337040000000
```

If `Sector` is absent, the adapter infers it from the filename (for example
`commercial_banks.csv`). Missing `open/high/low` fall back to `close`; missing
`Total Traded Value` falls back to `Volume × Close`.

`main.py --mode real` checks `data/raw/` first and prints this schema (rather
than a traceback) when the directory is still empty. Use `--raw-dir` to point at
another directory. The parser can also be exercised directly:

```bash
.venv/bin/python -m src.nccpl_parser --raw-dir data/raw
```

## Feature layer (`src/features.py`)

`python -m src.features` writes `data/processed/features.parquet`:
55,440 rows (720 sessions × 7 sectors × 11 cohorts), 13 columns, no NaNs.

### Features

| Column | Definition |
| --- | --- |
| `flow_shock` | `net_pkr / rolling_turnover_20d`; the normalised cohort signal |
| `rolling_turnover_20d` | 20-session mean sector traded value, shifted 1 day (day *t* uses *t-20 … t-1*) |
| `ret_lag_5d` | trailing 5-session sector return, `close_t / close_{t-5} - 1` |
| `realized_vol_10d` | 10-session return standard deviation × √252 |
| `is_csf_rollover_week` | 1 in the final 5 trading sessions of a calendar month |
| `is_lock_day` | 1 when `abs(daily_return) >= 0.074` |

### Zero-lookahead targets

NCCPL publishes flows after the day-*t* close, so entry is at the **open of
*t+1*** and forward returns are:

```text
fwd_ret_hd(t) = close(t + h) / open(t + 1) - 1
```

Thus `fwd_ret_1d` is the next session's open-to-close return, and no target
contains day-*t* price movement. Warm-up rows (first 20 sessions) and the
10-session target tail are dropped, leaving a model-ready matrix. The test
suite proves the timing by mutating day-*t* OHLC and confirming every forward
target on that date is unchanged.

## Models (`src/models.py`)

`python -m src.models` runs both analytics blocks and writes results to
`output/` plus `data/processed/regimes.parquet`.

### Multivariate lead-lag

For each target sector, the design matrix contains `flow_shock` for the 10
cohorts in `REGRESSION_COHORTS` (all except Other Organizations) plus
`ret_lag_5d` and `is_csf_rollover_week`. OLS predicts `fwd_ret_5d` with
**HAC / Newey-West** errors (`maxlags=5`) to handle overlapping forward returns.

- `ic_matrix` / `tstat_matrix` / `pval_matrix` / `granger_matrix` are
  8 × 7 (`DISPLAY_COHORTS` × `TARGET_SECTORS`).
- `ic_matrix` holds pairwise Spearman ICs; IC p-values live in
  `ic_matrix.attrs["pvalues"]`.
- `pval_matrix` holds the OLS HAC p-values paired with `tstat_matrix`.
- `granger_matrix` holds the minimum Granger causality p-value across lags 1–3
  (statsmodels 0.15 result format).

### 3-state Gaussian HMM

Each sector is fitted on standardised `[daily_return, realized_vol_10d,
inst_flow_shock]` (`inst_flow_shock` = Mutual Funds + Foreign Corporates).
Raw states are relabelled deterministically from emission means:

| Label | Rule |
| --- | --- |
| `1` Breakout / Markup | highest mean daily return |
| `2` Distribution / Exhaustion | higher-volatility state of the remaining two |
| `0` Accumulation | remaining low-volatility state |

`exit_liquidity_matrix` is the mean `flow_shock` for every cohort conditional on
regime 2 (11 cohorts × 7 sectors). On the demo data, Mutual Funds and Foreign
Corporates show positive breakout ICs and Individuals show positive State-2
buying.

## Reporting (`src/visualize.py` + `main.py`)

`plot_linkedin_heatmap()` renders a single 16:9, 300 dpi PNG with a dark slate
theme (`#0F172A` background, off-white text). It selects the `Agg` backend at
import time, so it works headless.

- **Left panel** — *Who Leads Breakouts? (5D Forward Return IC)*: diverging
  colormap centered at zero, annotated with the IC and significance stars
  (`*` p<0.05, `**` p<0.01) from `ic_matrix.attrs["pvalues"]`.
- **Right panel** — *Who Provides Exit Liquidity? (Distribution Regime Net
  Flow)*: the mean State-2 `flow_shock` for the same display cohorts.
- Shared title/subtitle and a footer legend; rotated sector labels are drawn
  inside reserved margins so nothing clips.

`main.py` exposes the whole pipeline:

```bash
.venv/bin/python main.py --mode demo    # synthetic data -> heatmap
.venv/bin/python main.py --mode real    # data/raw -> heatmap
.venv/bin/python main.py --help         # --raw-dir, --heatmap, --log-level
```

`run_pipeline()` logs five stages (load → features → lead-lag → HMM →
heatmap), saves every intermediate artifact, and returns the PNG path.
`tests/test_pipeline.py` covers the end-to-end invariants: equity-only
filtering, the cross-sectional zero-sum identity, zero-lookahead forward
returns, reference-cohort removal preventing singular OLS, three distinct HMM
states, and a non-empty PNG render.

The committed `output/psx_fipi_lipi_heatmap.png` and `output/*.csv` matrices are
tracked so the chart and result tables render directly on GitHub; generated
Parquet files, `.venv/` and caches stay gitignored. The badge at the top records
whether the committed chart is demo or real output.

## Design pipeline

1. **Ingest** — `src.nccpl_parser` reads raw NCCPL/PSX exports from
   `data/raw/`, maps client types and sectors, filters to equity, validates
   schemas and the zero-sum identity, and returns tidy frames for the pipeline.
2. **Features** — net flow per (date, cohort, sector); 20-day rolling turnover;
   forward returns at each horizon.
3. **Analytics**
   - Cohort × sector net-flow heatmaps over `DISPLAY_COHORTS` × `TARGET_SECTORS`.
   - OLS regressions of forward returns on the 10 `REGRESSION_COHORTS`, with
     HAC (Newey–West) standard errors.
   - 3-state Gaussian HMM over market return, volatility, and turnover, fitted
     with `RANDOM_SEED` for reproducibility.
4. **Report** — a single dark 300 dpi heatmap comparing breakout leadership
   (IC) with distribution-regime exit liquidity, written to `output/`; every
   stage covered by pytest.

## Commands

```bash
.venv/bin/python main.py --mode demo  # full pipeline -> output/psx_fipi_lipi_heatmap.png
.venv/bin/python main.py --mode real  # same, using data/raw exports
.venv/bin/python -m src.fetch_real_data --fetch-prices  # PSX EOD -> data/raw
.venv/bin/python -m src.fetch_real_data --merge-nccpl-dir data/raw/nccpl
.venv/bin/python -m src.nccpl_parser --raw-dir data/raw  # inspect real exports
.venv/bin/python -m src.mock_data     # (re)build synthetic Parquet files
.venv/bin/python -m src.ingest        # load demo data and print shapes / zero-sum
.venv/bin/python -m src.features      # build features.parquet + lookahead check
.venv/bin/python -m src.models        # lead-lag matrices + HMM regimes
.venv/bin/python -m pytest            # run tests
.venv/bin/python -m pytest -q         # quiet
```
