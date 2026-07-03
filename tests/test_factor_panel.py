import pandas as pd

from research.panels.factor_panel import build_monthly_factor_panel


def test_build_monthly_factor_panel_merges_returns_and_derives_ratios():
    monthly_returns = pd.DataFrame(
        {
            "symbol": ["000001"],
            "month_end": pd.to_datetime(["2021-03-31"]),
            "month_return": [0.05],
            "month_end_close": [11.0],
            "month_amount": [1000.0],
            "month_volume": [100],
            "month_end_float_market_value": [120.0],
            "month_end_total_market_value": [220.0],
            "trade_days": [20],
        }
    )
    financial_snapshot = pd.DataFrame(
        {
            "symbol": ["000001"],
            "month_end": pd.to_datetime(["2021-03-31"]),
            "announce_date": pd.to_datetime(["2021-03-15"]),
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

    panel = build_monthly_factor_panel(monthly_returns, financial_snapshot)

    assert panel.loc[0, "symbol"] == "000001"
    assert panel.loc[0, "net_margin"] == 0.2
    assert panel.loc[0, "cash_flow_to_profit"] == 1.5
    assert panel.loc[0, "asset_liability_ratio"] == 0.4
    assert panel.loc[0, "current_ratio"] == 2.0
    assert panel.loc[0, "cash_ratio"] == 0.1
    assert panel.loc[0, "gross_asset_return"] == 0.04
    assert panel.loc[0, "quality_balance"] == 0.58
