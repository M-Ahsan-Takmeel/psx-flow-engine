"""Ingestion tests: demo mode, real-mode normalisation and equity filtering."""

from pathlib import Path

import pandas as pd
import pytest

from src.config import COHORTS, TARGET_SECTORS
from src.ingest import load_data


def _equity_rows(dates: list[pd.Timestamp], sector: str = "Commercial Banks") -> list[dict]:
    rows = []
    for date in dates:
        for i, cohort in enumerate(COHORTS):
            net = 1_000.0 if i == 0 else (-1_000.0 if i == len(COHORTS) - 1 else 0.0)
            rows.append(
                {
                    "Trade Date": date.strftime("%d-%m-%Y"),
                    "Sector": sector,
                    "Client Category": cohort,
                    "Market Type": "Equity",
                    "Buy Value (PKR)": 5_000.0 + max(net, 0.0),
                    "Sell Value (PKR)": 5_000.0 + max(-net, 0.0),
                }
            )
    return rows


def test_demo_loader_returns_standard_frames():
    flows, prices = load_data("demo")
    assert list(flows.columns) == ["date", "sector", "cohort", "buy_pkr", "sell_pkr", "net_pkr"]
    assert flows.shape == (750 * 7 * 11, 6)
    assert prices.shape == (750 * 7, 8)
    assert set(flows["sector"]) == set(TARGET_SECTORS)
    assert flows.groupby(["date", "sector"])["net_pkr"].sum().abs().max() < 1e-3


def test_real_mode_filters_debt_and_normalises(tmp_path: Path):
    dates = [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")]
    records = _equity_rows(dates)
    # A debt row with huge flows must be discarded.
    records.append(
        {
            "Trade Date": "02-01-2024",
            "Sector": "T-Bills",
            "Client Category": "Foreign Corporates",
            "Market Type": "Debt",
            "Buy Value (PKR)": 9_999_999_999.0,
            "Sell Value (PKR)": 0.0,
        }
    )
    pd.DataFrame(records).to_csv(tmp_path / "nccpl_flows.csv", index=False)

    flows, prices = load_data("real", raw_dir=tmp_path)

    assert len(flows) == 2 * 11
    assert set(flows["sector"]) == {"Commercial Banks"}
    assert flows["date"].min() == pd.Timestamp("2024-01-02")
    assert flows.groupby(["date", "sector"])["net_pkr"].sum().abs().max() < 1e-3
    assert (flows["buy_pkr"] < 9_999_999_999.0).all()
    assert prices.empty


def test_real_mode_normalises_category_names(tmp_path: Path):
    rows = _equity_rows([pd.Timestamp("2024-01-02")], sector="Commercial Banks")
    rows[0]["Client Category"] = "Banks/DFIs"
    rows[1]["Client Category"] = "Mutual Fund"
    pd.DataFrame(rows).to_csv(tmp_path / "flows.csv", index=False)

    flows, _ = load_data("real", raw_dir=tmp_path)
    cohorts = set(flows["cohort"])
    assert "Banks / DFIs" in cohorts
    assert "Mutual Funds" in cohorts
    assert "Banks/DFIs" not in cohorts


def test_real_mode_reads_xlsx_sheets(tmp_path: Path):
    rows = _equity_rows([pd.Timestamp("2024-01-02")])
    equity = pd.DataFrame(rows)
    debt = pd.DataFrame(
        [
            {
                "Trade Date": "02-01-2024",
                "Sector": "Sukuk",
                "Client Category": "Mutual Funds",
                "Market Type": "Debt",
                "Buy Value (PKR)": 5_000.0,
                "Sell Value (PKR)": 1_000.0,
            }
        ]
    )
    with pd.ExcelWriter(tmp_path / "nccpl.xlsx", engine="openpyxl") as writer:
        equity.to_excel(writer, sheet_name="Equity", index=False)
        debt.to_excel(writer, sheet_name="Debt", index=False)

    flows, _ = load_data("real", raw_dir=tmp_path)
    assert len(flows) == 11
    assert set(flows["sector"]) == {"Commercial Banks"}


def test_real_mode_requires_equity_marker(tmp_path: Path):
    rows = _equity_rows([pd.Timestamp("2024-01-02")])
    frame = pd.DataFrame(rows).drop(columns=["Market Type"])
    frame.to_csv(tmp_path / "flows.csv", index=False)

    with pytest.raises(ValueError, match="market_type"):
        load_data("real", raw_dir=tmp_path)


def test_real_mode_rejects_unbalanced_net_flows(tmp_path: Path):
    rows = _equity_rows([pd.Timestamp("2024-01-02")])
    # Collapse the last cohort so the day no longer nets out.
    rows = [row for row in rows if row["Client Category"] != COHORTS[-1]]
    pd.DataFrame(rows).to_csv(tmp_path / "flows.csv", index=False)

    with pytest.raises(AssertionError, match="sum to zero"):
        load_data("real", raw_dir=tmp_path)


def test_real_mode_loads_prices_when_present(tmp_path: Path):
    pd.DataFrame(_equity_rows([pd.Timestamp("2024-01-02")])).to_csv(
        tmp_path / "flows.csv", index=False
    )
    price_records = [
        {
            "Trade Date": "02-01-2024",
            "Sector": "Commercial Banks",
            "Open": 100.0,
            "High": 105.0,
            "Low": 99.0,
            "Close": 104.0,
            "Volume": 1_000_000,
            "Total Traded Value (PKR)": 104_000_000.0,
            "Market Type": "Equity",
        }
    ]
    pd.DataFrame(price_records).to_csv(tmp_path / "prices.csv", index=False)

    flows, prices = load_data("real", raw_dir=tmp_path)
    assert len(flows) == 11
    assert len(prices) == 1
    assert prices.loc[0, "close"] == 104.0
    assert prices.loc[0, "total_traded_value_pkr"] == 104_000_000.0
