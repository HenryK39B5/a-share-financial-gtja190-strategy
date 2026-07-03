import pandas as pd

from research.panels.builder import build_research_panels


def test_build_research_panels_runs_on_tiny_inputs():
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
    announcements = pd.DataFrame(
        {
            "symbol": ["000001"],
            "short_name": ["平安银行"],
            "report_type": [4],
            "period_end": pd.to_datetime(["2020-12-31"]),
            "announce_date": pd.to_datetime(["2021-03-15"]),
            "announce_weekday": [1],
            "publication_id": [1],
            "profit_before_adjustment": [10.0],
            "profit_after_adjustment": [11.0],
            "equity_per_share_before_adjustment": [1.1],
            "equity_per_share_after_adjustment": [1.2],
            "eps_before_adjustment": [0.1],
            "eps_after_adjustment": [0.2],
            "net_profit": [20.0],
            "net_operating_cash_flow": [30.0],
            "operating_revenue": [100.0],
            "total_assets": [500.0],
            "total_liabilities": [200.0],
            "total_current_assets": [150.0],
            "total_current_liabilities": [75.0],
            "cash_and_deposits": [50.0],
            "accounts_receivable": [25.0],
            "inventory": [10.0],
        }
    )

    outputs = build_research_panels(daily, announcements)

    assert set(outputs) == {
        "monthly_returns",
        "financial_snapshot",
        "monthly_financial_snapshot",
        "monthly_factor_panel",
    }
    assert outputs["monthly_factor_panel"].loc[0, "symbol"] == "000001"
