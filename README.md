# psx-flow-engine

![PSX Institutional Flow & Sector Rotation Matrix](output/psx_fipi_lipi_heatmap.png)

![Python](https://img.shields.io/badge/python-3.13-blue)
![Tests](https://img.shields.io/badge/tests-114%20passing-brightgreen)
![Data: real NCCPL/PSX](https://img.shields.io/badge/data-real%20NCCPL%2FPSX-brightgreen)

> **Chart provenance:** the heatmap above was generated with
> `main.py --mode real` using live-fetched PSX sector prices and locally staged
> NCCPL FIPI/LIPI exports covering 2016-12-19 to 2026-12-18. Model-ready
> features span 2017-01-16 to 2026-12-04 after warm-up and forward-target
> tails.

Analytics engine for NCCPL participant-wise flow data on the Pakistan Stock
Exchange (PSX): cohort-level positioning, sector rotation, forward-return
regressions, and Hidden Markov market regimes.

The project has two independent input paths:

- **PSX prices** — fetched live from the public PSX Data Portal, with the
  request-token handshake PSX has required since 24 September 2026.
- **NCCPL flows** — staged from FIPI/LIPI exports downloaded from NCCPL.

Once both inputs exist, `main.py --mode real` builds features, runs lead-lag
inference and HMM regimes, and renders the publication heatmap.

---

## Table of contents

- [Quick start](#quick-start)
- [What this project answers](#what-this-project-answers)
- [Status](#status)
- [Environment](#environment)
- [Project layout](#project-layout)
- [Pipeline](#pipeline)
- [Configuration](#configuration)
- [Data sources](#data-sources)
  - [PSX historical prices](#psx-historical-prices)
  - [PSX request token (`X-Req-Id`)](#psx-request-token-x-req-id)
  - [Sector baskets and aggregation](#sector-baskets-and-aggregation)
  - [NCCPL FIPI/LIPI exports](#nccpl-fipilipi-exports)
- [Raw file schemas](#raw-file-schemas)
- [Feature layer](#feature-layer)
- [Models](#models)
- [Reporting](#reporting)
- [Commands](#commands)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)
- [Data provenance and limitations](#data-provenance-and-limitations)

---

## Quick start

```bash
# 1. Install pinned dependencies
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

# 2. Run the full synthetic demo (no network, no external files)
.venv/bin/python main.py --mode demo

# 3. Fetch real PSX sector prices (one request per constituent)
.venv/bin/python -m src.fetch_real_data --fetch-prices

# 4. Merge NCCPL FIPI/LIPI exports dropped into data/raw/nccpl/
.venv/bin/python -m src.fetch_real_data --merge-nccpl-dir data/raw/nccpl

# 5. Run the real pipeline once both inputs are present
.venv/bin/python main.py --mode real

# 6. Run the offline test suite
.venv/bin/python -m pytest -q
```

The demo path is self-contained. The real path requires **both** a price file
and a flow file; `main.py --mode real` prints a schema guide instead of a
traceback when `data/raw/` is still empty.

---

## What this project answers

- Which participant cohorts (foreign corporates, mutual funds, banks,
  individuals, …) lead sector breakouts?
- Which cohorts provide exit liquidity during distribution/exhaustion regimes?
- How do cohort flow shocks relate to forward sector returns at 1/3/5/10
  sessions?
- Do flows Granger-cause returns, or is the relationship contemporaneous?
- Which sectors are in accumulation, breakout/markup, or distribution regimes?

The output is a single dark, publication-ready heatmap comparing 5-day forward
return information coefficients with distribution-regime net flows, plus CSV
matrices for further analysis.

---

## Status

**All pipeline steps are implemented and tested** — environment/config,
synthetic data generator, unified demo/real ingestion, a dedicated NCCPL/PSX
real-data adapter, a PSX price fetcher with the current request-token
handshake, the NCCPL FIPI/LIPI merger, the zero-lookahead feature matrix,
lead-lag inference, 3-state HMM regimes, and the publication heatmap.

| Component | State |
| --- | --- |
| Synthetic demo pipeline | Complete |
| Real PSX price fetch | Complete; verified live against `dps.psx.com.pk` |
| NCCPL FIPI/LIPI merge | Complete; requires user-downloaded exports |
| Feature matrix / models / heatmap | Complete |
| Offline test suite | 114 tests passing |

Live price verification at the time of writing: `POST /historical` for `HBL`
returned 2,480 daily rows from **2016-12-19 to 2026-12-18** (about ten years).
The endpoint returns the symbol's full available history in one response, so
there is no month-by-month loop. A full basket fetch produced **17,360 sector
rows** (2,480 sessions × 7 sectors) with no nulls and every sector based at
`1000.0` on its first date.

At the time of writing, the merged NCCPL flow file covers all **2,480 PSX
sessions** from **2016-12-19 to 2026-12-18** across 7 sectors × 11 cohorts
(190,960 rows, zero-sum balanced).

---

## Environment

| Item | Value |
| --- | --- |
| OS / Python | Linux, Python 3.13.5 (`.venv`) |
| CPU / RAM | 2 cores, 2.7 GB |
| Disk | ~2 GB free after install |
| Plot backend | Matplotlib `Agg` (headless) |

All direct dependencies are pinned in [`requirements.txt`](requirements.txt):
NumPy, pandas, SciPy, statsmodels, hmmlearn, Matplotlib, seaborn, openpyxl,
PyArrow, requests, BeautifulSoup, and pytest.

Matplotlib runs headless, so figures use the `Agg` backend (set at import time
in `src/visualize.py`).

---

## Project layout

```text
psx-flow-engine/
├── data/
│   ├── raw/                 # source NCCPL exports and fetched PSX prices
│   │   ├── nccpl/           # FIPI/LIPI staging folder (user-supplied)
│   │   ├── nccpl_fipi_lipi.csv
│   │   └── psx_sector_prices.csv
│   └── processed/           # validated tidy Parquet (date/cohort/sector)
├── output/                  # generated figures, CSV matrices, model artifacts
├── src/
│   ├── __init__.py
│   ├── config.py            # single source of truth for cohorts/sectors/constants
│   ├── mock_data.py         # synthetic price/flow generator
│   ├── ingest.py            # unified demo/real loaders + validation
│   ├── nccpl_parser.py      # real NCCPL/PSX adapter + alias mapping
│   ├── fetch_real_data.py   # PSX fetcher + token handshake + FIPI/LIPI merger
│   ├── features.py          # flow shocks, controls, forward targets
│   ├── models.py            # lead-lag OLS/IC/Granger + HMM regimes
│   └── visualize.py         # two-panel dark heatmap (Agg backend)
├── main.py                  # argparse CLI: full pipeline, --mode demo|real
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

Generated Parquet files, the virtual environment, caches, and raw data are
gitignored. The committed chart and `output/*.csv` matrices are tracked so the
result renders directly on GitHub.

---

## Pipeline

```text
NCCPL FIPI/LIPI exports ──┐
                          ├──► ingest / validate ──► features ──► lead-lag OLS
PSX historical prices ────┘                                      ├─► IC / Granger
                                                                 ├─► 3-state HMM
                                                                 └─► heatmap + CSV
```

1. **Ingest** — `src.nccpl_parser` reads raw NCCPL/PSX exports from
   `data/raw/`, maps client types and sectors, filters to equity, validates
   schemas and the zero-sum identity, and returns tidy frames.
2. **Features** — net flow per `(date, cohort, sector)`, 20-day rolling
   turnover, trailing returns/volatility, and zero-lookahead forward targets.
3. **Analytics** — cohort × sector flow matrices, HAC/Newey–West OLS,
   Spearman IC, pairwise Granger causality, and a 3-state Gaussian HMM per
   sector.
4. **Report** — a single 300 dpi dark heatmap plus CSV matrices, written to
   `output/`.

Every stage is covered by pytest. The test suite proves the zero-lookahead
timing by mutating day-*t* OHLC and confirming that forward targets for day *t*
do not change.

---

## Configuration

`src/config.py` is the single source of truth.

### Cohorts

- **`COHORTS`** — all 11 NCCPL participant cohorts.
- **`DISPLAY_COHORTS`** — the 8 cohorts used as heatmap rows; excludes Foreign
  Individuals, NBFCs, and Other Organizations.
- **`REFERENCE_COHORT`** — `"Other Organizations"`, dropped from multivariate
  regressions. Cohort net flows sum to approximately zero, so including all 11
  cohorts plus an intercept would be exactly collinear.
- **`REGRESSION_COHORTS`** — the remaining 10 cohorts, used as regressors.

### Sectors and modelling

- **`TARGET_SECTORS`** — the 7 sectors tracked through the pipeline.
- **`PSX_SECTOR_BASKETS`** — liquid constituents used to build each sector
  index. Keys must match `TARGET_SECTORS`; symbols must be upper-case PSX
  tickers. Edit a basket without touching the pipeline.
- **Modelling constants** — 20-day turnover window, forward horizons of
  1/3/5/10 days, a 3-state HMM, and seed 42.

### PSX network settings

| Constant | Default | Purpose |
| --- | --- | --- |
| `PSX_HISTORICAL_URL` | `https://dps.psx.com.pk/historical` | Historical POST endpoint |
| `PSX_PORTAL_URL` | `https://dps.psx.com.pk/` | Page that embeds the request token |
| `PSX_TOKEN_HEADER` | `X-Req-Id` | Header PSX requires on data requests |
| `PSX_USER_AGENT` | Chrome-like Linux UA | Browser identity for page/data requests |
| `PSX_REQUEST_DELAY_SECONDS` | `1.0` | Polite delay between constituents |
| `PSX_REQUEST_TIMEOUT_SECONDS` | `30.0` | Per-request timeout |
| `PSX_MAX_RETRIES` | `2` | Bounded retries for transient failures |
| `PSX_PROXY` | `None` | Optional HTTP(S) proxy for token + data requests |

Paths (`RAW_DATA_DIR`, `PROCESSED_DATA_DIR`, `OUTPUT_DIR`) resolve relative to
the repository, independent of the working directory. A module-level
`_validate_config()` fails fast if cohort/sector sets, URLs, or constants
become inconsistent.

---

## Data sources

### PSX historical prices

`src/fetch_real_data.py --fetch-prices` posts one form field per symbol:

```text
POST https://dps.psx.com.pk/historical
Content-Type: application/x-www-form-urlencoded
X-Requested-With: XMLHttpRequest
X-Req-Id: <window.__ps._k>
Referer: https://dps.psx.com.pk/historical

symbol=HBL
```

The portal responds with an HTML table:

| Column | Meaning |
| --- | --- |
| `DATE` (or `TIME`) | trading session |
| `OPEN` | session open |
| `HIGH` | session high |
| `LOW` | session low |
| `CLOSE` | session close |
| `VOLUME` | shares traded |

Parsing uses BeautifulSoup with the built-in `html.parser`; no `lxml` or extra
C dependency is required. For each constituent row, turnover is
`close * volume`.

Important behavior verified against the live portal:

- **The response contains the symbol's full available history**, not just the
  current month. Date parameters are not needed.
- **One POST per symbol** is enough; the fetcher does not loop over months.
- **Failed symbols are logged and skipped.** The command exits non-zero if any
  constituent was skipped, but still writes the sectors that succeeded.
- **The command fails only when no constituent returns usable rows.**

The 28 basket constituents produce 28 data POSTs. With the default one-second
delay, a run typically takes about half a minute plus network time.

### PSX request token (`X-Req-Id`)

Since **24 September 2026**, the PSX Data Portal rejects data (XHR) requests
with HTTP 403 unless they carry an `X-Req-Id` header. The value is embedded in
every HTML page:

```html
<script>
  window.__ps = {"lc":"en","tz":"Asia/Karachi","_k":"<token>","rv":"1"};
</script>
```

The fetcher implements the handshake explicitly:

1. `GET https://dps.psx.com.pk/` with a normal browser `User-Agent` and no
   `X-Requested-With` header.
2. Extract and validate `window.__ps._k`.
3. Send the value as `X-Req-Id` on every `POST /historical`.
4. If a POST returns **403**, fetch a fresh token once and retry the POST.
5. If the refreshed request is also 403, raise an actionable error instead of
   silently retrying forever.

Tokens rotate roughly every five minutes. One token is fetched per run and
reused across all constituents, which keeps the extra traffic to a single page
load.

**The token may be bound to the client IP.** The token page and the data POSTs
therefore always use the same session, proxy, and egress. If you use
`--proxy` or `HTTPS_PROXY`, both requests go through it.

If the token page cannot be read, the fetcher falls back to sending the POST
without the header and reports the resulting 403 with a token-specific hint.
It never logs the token value.

### Sector baskets and aggregation

| Sector | Constituents |
| --- | --- |
| Commercial Banks | `MEBL`, `MCB`, `UBL`, `HBL`, `BAHL` |
| Oil & Gas Exploration | `OGDC`, `PPL`, `POL`, `MARI` |
| Cement | `LUCK`, `DGKC`, `MLCF`, `FCCL`, `CHCC` |
| Fertilizer | `FFC`, `EFERT`, `FATIMA` |
| Technology & Communication | `SYS`, `TRG`, `AIRLINK`, `PTC` |
| Power Generation | `HUBC`, `LPL`, `NCPL` |
| Oil & Gas Marketing | `PSO`, `APL`, `WAFI`, `SNGP` |

The sector series is a **chain-linked, turnover-weighted index**, not a daily
weighted average of price levels. Averaging price levels with changing weights
would make a sector jump simply because turnover rotated from a high-priced
constituent to a low-priced one, even when every constituent was flat.

For each constituent and date:

1. Compute daily OHLC ratios against that constituent's previous close.
2. Weight each ratio by the constituent's **previous-session turnover**
   (`close × volume`), falling back to current-session turnover and then to
   equal weights. A constituent with no previous close is excluded for that
   date and the remaining weights are renormalised.
3. Compound the weighted close return from the sector's base close of
   **1000.0**; derive open/high/low from the weighted open/high/low ratios
   multiplied by the previous index close.

Volume and turnover are summed per `(date, sector)`. Missing open/high/low
fields fall back to close. The result is written to
`data/raw/psx_sector_prices.csv` in the schema below.

### NCCPL FIPI/LIPI exports

Download participant-wise flow files from NCCPL and place them under
`data/raw/nccpl/` (CSV, XLSX, XLS, or multi-sheet workbooks). Then run:

```bash
.venv/bin/python -m src.fetch_real_data --merge-nccpl-dir data/raw/nccpl
```

The merger:

1. Recursively discovers CSV/XLSX files (skipping its own output).
2. Detects the real header row after any title/preamble lines.
3. Maps sector and client-type aliases through `src/nccpl_parser.py`.
4. Tags every row as `Market Type = Equity` and drops debt/T-Bill/Sukuk rows.
5. Combines FIPI and LIPI on `(date, sector, cohort)`.
6. Fills missing cohorts with zeros.
7. Recomputes each row's net value as `Buy - Sell` (NCCPL rounds gross and net
   independently, occasionally leaving a 1 PKR mismatch), then rebalances each
   `(date, sector)` block so all 11 cohorts net to zero.
8. Writes `data/raw/nccpl_fipi_lipi.csv` and re-parses it as a final
   validation step.

Unmapped client types are **logged with row counts and skipped**, never
silently dropped.

#### NCCPL Sector Wise date-range exports

The merger also accepts NCCPL **Sector Wise** range exports: one header, no
date column, and one daily block per trading session closed by a
`GRAND-TOTAL` row. Dates are assigned from the PSX trading calendar in
`data/raw/psx_sector_prices.csv` (override with `--prices-out` when running
the fetcher), so a price file must be present beside the staging folder. Chunk
yearly FIPI exports and half-yearly LIPI exports to keep NCCPL downloads
responsive.

Export glitches handled automatically, with warnings:

- stray empty `GRAND-TOTAL` blocks are dropped;
- exact duplicate rows inside one daily block are deduplicated;
- a truncated block repeating the following day's rows is dropped;
- a block missing its `GRAND-TOTAL` row is split where a new session restarts
  the client-type sequence (for example FIPI 2026-11-18 fused into 2026-11-19);
- an export with missing days is aligned by matching its `GRAND-TOTAL` pair
  against the mirrored FIPI/LIPI total on the PSX calendar;
- overlapping date ranges within the same report family (`fipi` or `lipi`)
  are rejected, while complementary same-day FIPI and LIPI blocks combine.

---

## Raw file schemas

### `data/raw/nccpl_fipi_lipi.csv`

Exact expected headers (extra columns are ignored):

```csv
Trade Date,Sector,Client Type,Market Type,Buy Value (PKR),Sell Value (PKR),Net Value (PKR)
14-11-2025,COMMERCIAL BANKS,FOREIGN CORPORATES,Equity,125000000,98000000,27000000
14-11-2025,COMMERCIAL BANKS,MUTUAL FUNDS,Equity,95000000,101000000,-6000000
14-11-2025,OIL & GAS EXPLORATION COMPANIES,BANKS / DFI,Equity,45000000,30000000,15000000
14-11-2025,CEMENT,BROKER PROPRIETARY TRADING,Equity,70000000,82000000,-12000000
14-11-2025,T-BILLS / SUKUK,MUTUAL FUNDS,Debt,8000000000,0,8000000000
```

The rows above are abridged. Every `(date, sector)` block must contain all
eleven cohorts and net to zero.

- **`Sector`** maps to `TARGET_SECTORS`; raw names such as
  `OIL & GAS EXPLORATION COMPANIES`, `POWER GENERATION & DISTRIBUTION`, and
  `OIL & GAS MARKETING COMPANIES` resolve to canonical sectors. Rows in other
  PSX sectors are reported and skipped.
- **`Client Type`** maps to `COHORTS`; accepted raw forms include
  `FOREIGN CORPORATES`, `OVERSEAS PAKISTANIS`, `MUTUAL FUNDS`, `BANKS / DFI`,
  `INSURANCE COMPANIES`, `COMPANIES`, `BROKER PROPRIETARY TRADING`,
  `INDIVIDUALS`, `NBFC`, and `OTHERS`.
- **`Market Type`** must be present. Equity/Ready/Cash rows are kept; anything
  containing Debt, T-Bill, Sukuk, Bond, or Money Market is discarded.
- **`Net Value (PKR)`** is optional and recomputed as `Buy Value - Sell Value`
  whenever both gross values are present (removing 1 PKR independent-rounding
  discrepancies); if the gross columns are incomplete, at least two of
  buy/sell/net must be supplied.

### `data/raw/psx_sector_prices.csv`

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

Inspect real inputs without running the full pipeline:

```bash
.venv/bin/python -m src.nccpl_parser --raw-dir data/raw
```

`main.py --mode real` checks `data/raw/` first and prints this schema instead
of a traceback when the directory is still empty. Use `--raw-dir` to point at
another directory.

---

## Feature layer

`python -m src.features` writes `data/processed/features.parquet`:
55,440 rows (720 sessions × 7 sectors × 11 cohorts), 13 columns, no NaNs, on
the demo dataset.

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

---

## Models

`python -m src.models` runs both analytics blocks and writes results to
`output/` plus `data/processed/regimes.parquet`.

### Multivariate lead-lag

For each target sector, the design matrix contains `flow_shock` for the 10
cohorts in `REGRESSION_COHORTS` (all except Other Organizations) plus
`ret_lag_5d` and `is_csf_rollover_week`. OLS predicts `fwd_ret_5d` with
**HAC / Newey–West** errors (`maxlags=5`) to handle overlapping forward returns.

- `ic_matrix` / `tstat_matrix` / `pval_matrix` / `granger_matrix` are
  8 × 7 (`DISPLAY_COHORTS` × `TARGET_SECTORS`).
- `ic_matrix` holds pairwise Spearman ICs; IC p-values live in
  `ic_matrix.attrs["pvalues"]`.
- `pval_matrix` holds the OLS HAC p-values paired with `tstat_matrix`.
- `granger_matrix` holds the minimum Granger causality p-value across lags 1–3
  (statsmodels 0.15 result format).

### 3-state Gaussian HMM

Each sector is fitted on standardised
`[daily_return, realized_vol_10d, inst_flow_shock]`
(`inst_flow_shock` = Mutual Funds + Foreign Corporates). Raw states are
relabelled deterministically from emission means:

| Label | Rule |
| --- | --- |
| `1` Breakout / Markup | highest mean daily return |
| `2` Distribution / Exhaustion | higher-volatility state of the remaining two |
| `0` Accumulation | remaining low-volatility state |

`exit_liquidity_matrix` is the mean `flow_shock` for every cohort conditional
on regime 2 (11 cohorts × 7 sectors). On the demo data, Mutual Funds and
Foreign Corporates show positive breakout ICs and Individuals show positive
State-2 buying.

---

## Reporting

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

---

## Commands

```bash
# Full pipelines
.venv/bin/python main.py --mode demo
.venv/bin/python main.py --mode real

# Real inputs
.venv/bin/python -m src.fetch_real_data --fetch-prices
.venv/bin/python -m src.fetch_real_data --merge-nccpl-dir data/raw/nccpl
.venv/bin/python -m src.fetch_real_data \
    --fetch-prices --merge-nccpl-dir data/raw/nccpl

# Inspect / rebuild individual stages
.venv/bin/python -m src.nccpl_parser --raw-dir data/raw
.venv/bin/python -m src.mock_data
.venv/bin/python -m src.ingest
.venv/bin/python -m src.features
.venv/bin/python -m src.models

# Tests
.venv/bin/python -m pytest
.venv/bin/python -m pytest -q
```

### `fetch_real_data` flags

| Flag | Purpose |
| --- | --- |
| `--fetch-prices` | Fetch PSX history for every basket constituent |
| `--merge-nccpl-dir FOLDER` | Merge every FIPI/LIPI CSV/XLSX under `FOLDER` |
| `--sectors S1 S2 ...` | Limit `--fetch-prices` to selected sectors |
| `--prices-out PATH` | Price CSV destination |
| `--flows-out PATH` | Merged flow CSV destination |
| `--delay SECONDS` | Delay between PSX requests (default `1.0`) |
| `--timeout SECONDS` | Per-request timeout (default `30`) |
| `--proxy URL` | HTTP(S) proxy for token + data requests |
| `--log-level LEVEL` | `DEBUG`, `INFO`, `WARNING`, or `ERROR` |

`--proxy` takes precedence over `PSX_PROXY`; if both are omitted, standard
`HTTPS_PROXY` / `HTTP_PROXY` environment variables are honoured by `requests`.

---

## Testing

```bash
.venv/bin/python -m pytest -q
```

Current result: **114 passed**. The suite is fully offline:

- PSX tests use a fake HTTP session with a synthetic token page and HTML
  history tables.
- NCCPL tests use local CSV fixtures and temporary directories.
- No test contacts `dps.psx.com.pk`, NCCPL, or any other network service.

Coverage highlights:

- token extraction, malformed-token rejection, and token-page proxy forwarding;
- `X-Req-Id` sent on historical POSTs;
- one token refresh and retry after HTTP 403;
- tokenless fallback and actionable 403 diagnostics;
- proxy forwarding for both token and data requests;
- chain-linked basket aggregation (turnover weights, equal-weight fallback,
  base 1000, and stability when turnover shifts between flat constituents);
- raw CSV schemas and round-trip parsing;
- NCCPL alias mapping, equity filtering, cohort completion, zero-sum balancing;
- Sector Wise range-export date assignment, mirrored-total alignment, duplicate
  and glitch cleanup, and missing-calendar errors;
- zero-lookahead feature timing and HMM state ordering.

---

## Troubleshooting

### `--fetch-prices` returns HTTP 403

The portal requires a valid `X-Req-Id` token. The fetcher obtains and refreshes
it automatically, so a persistent 403 usually means one of:

1. **Token page unavailable or changed.** Check that
   `https://dps.psx.com.pk/` returns 200 and still contains
   `window.__ps = {... "_k": "..."}`.
2. **Token and data requests use different egress IPs.** If you use a proxy,
   make sure it is applied to both; the fetcher does this automatically for
   `--proxy` / `PSX_PROXY` / `HTTPS_PROXY`.
3. **Rate limiting.** Wait a minute and retry. The fetcher already uses a
   one-second delay and bounded retries.
4. **Temporary portal maintenance.** Check the portal in a browser; retry later.

Do **not** respond by aggressively rotating user agents or hammering the
endpoint. One clear browser identity plus the token is the supported pattern.

### `--fetch-prices` succeeds but skips symbols

A skipped symbol is usually renamed, delisted, or temporarily unavailable.
The log names the symbol and the failure. Update `PSX_SECTOR_BASKETS` if a
ticker has changed. The command exits non-zero when any symbol is skipped, but
still writes the successful sectors.

### `main.py --mode real` prints a schema guide

`data/raw/` has no flow file. Download NCCPL FIPI/LIPI exports into
`data/raw/nccpl/` and run the merge command. Prices alone are not enough for
the real pipeline.

### Feature matrix is empty

The pipeline needs at least **31 sessions** (20-day warm-up + 10-day forward
target + 1). Add more history to the raw exports.

### NCCPL merge raises a zero-sum assertion

The merged file did not net to zero for some `(date, sector)`. Common causes:

- a partial export missing one side (FIPI or LIPI);
- duplicate rows from overlapping files;
- an unmapped client type that was skipped (check the log);
- a sector alias that did not resolve.

Fix the source exports and re-run the merge.

### `ModuleNotFoundError` or missing Parquet engine

Activate the project virtual environment and install the pinned requirements:

```bash
.venv/bin/python -m pip install -r requirements.txt
```

### Charts do not open in a window

Expected: the project forces Matplotlib's headless `Agg` backend. Open the
generated PNG from `output/` instead.

---

## Data provenance and limitations

- **Prices** come from the public PSX Data Portal. The fetcher sends one
  request per symbol, keeps a polite delay, and does not bypass authentication
  or access controls.
- **Flows** come from NCCPL FIPI/LIPI exports supplied by the user. The
  repository does not redistribute NCCPL data.
- Raw data and generated Parquet files are gitignored; only code, tests, the
  README, and the committed real-data chart/matrices are tracked.
- The committed heatmap and matrices were regenerated from the local real-data
  run and are not investment advice or a live trading signal.
- PSX may change its HTML, token mechanism, or endpoint behavior. The fetcher
  fails with a clear error rather than silently producing empty data.
- Sector baskets are liquid representative samples, not official PSX sector
  indices. Changing a basket changes the sector series; document any change.
- PSX historical closes are **not corporate-action adjusted**. Splits, bonus
  issues, and dividends can appear as one-day price drops in the raw feed; this
  is especially visible in a sector's largest negative daily returns. The data
  are kept as reported rather than silently adjusted.
- Forward-return analysis is observational. It identifies lead-lag
  associations, not causal trading edges.

---

## License and attribution

This repository is a research/analytics project. PSX and NCCPL data remain
subject to their respective terms of use. If you publish results, cite the
data sources and describe whether the run used demo or real inputs.
