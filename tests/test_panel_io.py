from pathlib import Path

import pandas as pd

from research.panels.io import build_research_panels_from_parquet


def test_build_research_panels_from_parquet_writes_outputs(tmp_path):
    daily = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(["2021-03-29", "2021-03-31"]),
            "symbol": ["000001", "000001"],
            "close": [10.0, 10.5],
            "amount": [1000.0, 2000.0],
            "volume": [100, 200],
            "float_market_value": [100.0, 110.0],
            "total_market_value": [200.0, 210.0],
            "trade_status": [1, 1],
            "is_normal_trade": [True, True],
        }
    )
    ann = pd.DataFrame(
        {
            "symbol": ["000001"],
            "short_name": ["平安银行"],
            "report_type": [4],
            "period_end": pd.to_datetime(["2020-12-31"]),
            "announce_date": pd.to_datetime(["2021-03-15"]),
            "announce_weekday": [1],
            "publication_id": [1],
        }
    )
    income = pd.DataFrame(
        {
            "symbol": ["000001"],
            "period_end": pd.to_datetime(["2020-12-31"]),
            "short_name": ["平安银行"],
            "report_type": ["A"],
            "if_correct": [0],
            "declare_date": [pd.NaT],
            "statement_type": ["income"],
            "net_profit": [20.0],
            "operating_revenue": [100.0],
            "total_profit": [30.0],
        }
    )
    balance = pd.DataFrame(
        {
            "symbol": ["000001"],
            "period_end": pd.to_datetime(["2020-12-31"]),
            "short_name": ["平安银行"],
            "report_type": ["A"],
            "if_correct": [0],
            "declare_date": [pd.NaT],
            "statement_type": ["balance"],
            "total_assets": [500.0],
            "total_liabilities": [200.0],
            "total_current_assets": [150.0],
            "total_current_liabilities": [75.0],
            "cash_and_deposits": [50.0],
            "accounts_receivable": [25.0],
            "inventory": [10.0],
        }
    )
    cashflow = pd.DataFrame(
        {
            "symbol": ["000001"],
            "period_end": pd.to_datetime(["2020-12-31"]),
            "short_name": ["平安银行"],
            "report_type": ["A"],
            "if_correct": [0],
            "declare_date": [pd.NaT],
            "statement_type": ["cashflow_direct"],
            "net_operating_cash_flow": [30.0],
        }
    )
    daily_path = tmp_path / "daily.parquet"
    ann_path = tmp_path / "ann.parquet"
    income_path = tmp_path / "income.parquet"
    balance_path = tmp_path / "balance.parquet"
    cashflow_path = tmp_path / "cashflow.parquet"
    out_dir = tmp_path / "out"
    daily.to_parquet(daily_path, index=False)
    ann.to_parquet(ann_path, index=False)
    income.to_parquet(income_path, index=False)
    balance.to_parquet(balance_path, index=False)
    cashflow.to_parquet(cashflow_path, index=False)

    outputs = build_research_panels_from_parquet(
        daily_path=daily_path,
        announcement_path=ann_path,
        income_path=income_path,
        balance_path=balance_path,
        cashflow_path=cashflow_path,
        output_dir=out_dir,
    )

    assert (out_dir / "monthly_returns.parquet").exists()
    assert (out_dir / "financial_snapshot.parquet").exists()
    assert (out_dir / "monthly_financial_snapshot.parquet").exists()
    assert (out_dir / "monthly_factor_panel.parquet").exists()
    assert (out_dir / "financial_statements.parquet").exists()
    assert outputs["monthly_factor_panel"].loc[0, "symbol"] == "000001"


def test_build_research_panels_from_parquet_supports_daily_directory(tmp_path):
    daily_dir = tmp_path / "daily_parts"
    daily_dir.mkdir()
    pd.DataFrame(
        {
            "trade_date": pd.to_datetime(["2021-03-29"]),
            "symbol": ["000001"],
            "close": [10.0],
            "amount": [1000.0],
            "volume": [100],
            "float_market_value": [100.0],
            "total_market_value": [200.0],
            "trade_status": [1],
            "is_normal_trade": [True],
        }
    ).to_parquet(daily_dir / "part1.parquet", index=False)
    pd.DataFrame(
        {
            "trade_date": pd.to_datetime(["2021-03-31"]),
            "symbol": ["000001"],
            "close": [10.5],
            "amount": [2000.0],
            "volume": [200],
            "float_market_value": [110.0],
            "total_market_value": [210.0],
            "trade_status": [1],
            "is_normal_trade": [True],
        }
    ).to_parquet(daily_dir / "part2.parquet", index=False)
    ann = pd.DataFrame(
        {
            "symbol": ["000001"],
            "short_name": ["平安银行"],
            "report_type": [4],
            "period_end": pd.to_datetime(["2020-12-31"]),
            "announce_date": pd.to_datetime(["2021-03-15"]),
            "announce_weekday": [1],
            "publication_id": [1],
        }
    )
    ann_path = tmp_path / "ann.parquet"
    income_path = tmp_path / "income.parquet"
    balance_path = tmp_path / "balance.parquet"
    cashflow_path = tmp_path / "cashflow.parquet"
    out_dir = tmp_path / "out"
    ann.to_parquet(ann_path, index=False)
    pd.DataFrame(
        {
            "symbol": ["000001"],
            "period_end": pd.to_datetime(["2020-12-31"]),
            "net_profit": [20.0],
            "operating_revenue": [100.0],
        }
    ).to_parquet(income_path, index=False)
    pd.DataFrame(
        {
            "symbol": ["000001"],
            "period_end": pd.to_datetime(["2020-12-31"]),
            "total_assets": [500.0],
            "total_liabilities": [200.0],
            "total_current_assets": [150.0],
            "total_current_liabilities": [75.0],
            "cash_and_deposits": [50.0],
            "accounts_receivable": [25.0],
            "inventory": [10.0],
        }
    ).to_parquet(balance_path, index=False)
    pd.DataFrame(
        {
            "symbol": ["000001"],
            "period_end": pd.to_datetime(["2020-12-31"]),
            "net_operating_cash_flow": [30.0],
        }
    ).to_parquet(cashflow_path, index=False)

    outputs = build_research_panels_from_parquet(
        daily_path=daily_dir,
        announcement_path=ann_path,
        income_path=income_path,
        balance_path=balance_path,
        cashflow_path=cashflow_path,
        output_dir=out_dir,
    )

    assert outputs["monthly_returns"].shape[0] == 1
    assert outputs["monthly_factor_panel"].shape[0] == 1
