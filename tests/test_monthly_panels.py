import pytest
import pandas as pd

from research.panels.monthly import build_monthly_return_panel


def test_build_monthly_return_panel_aggregates_month_end_features():
    daily = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(
                ["2020-01-02", "2020-01-03", "2020-01-31", "2020-02-03"]
            ),
            "symbol": ["000001", "000001", "000001", "000001"],
            "close": [10.0, 10.5, 11.0, 11.2],
            "amount": [1000.0, 2000.0, 3000.0, 4000.0],
            "volume": [100, 200, 300, 400],
            "float_market_value": [100.0, 110.0, 120.0, 130.0],
            "total_market_value": [200.0, 210.0, 220.0, 230.0],
            "trade_status": [1, 1, 1, 1],
            "is_normal_trade": [True, True, True, True],
        }
    )

    monthly = build_monthly_return_panel(daily)

    assert monthly.loc[0, "symbol"] == "000001"
    assert monthly.loc[0, "month_end"].strftime("%Y-%m-%d") == "2020-01-31"
    assert monthly.loc[0, "month_return"] == pytest.approx(0.1)
    assert monthly.loc[0, "month_amount"] == 6000.0
    assert monthly.loc[0, "month_volume"] == 600
    assert monthly.loc[0, "month_end_close"] == 11.0
    assert monthly.loc[0, "month_end_float_market_value"] == 120.0
