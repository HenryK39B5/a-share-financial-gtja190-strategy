import pandas as pd

from research.backtest.long_only import run_monthly_top_quantile_backtest


def test_run_monthly_top_quantile_backtest_selects_highest_scores():
    panel = pd.DataFrame(
        {
            "symbol": ["000001", "000002", "000003", "000004", "000005"] * 2,
            "month_end": pd.to_datetime(["2021-03-31"] * 5 + ["2021-04-30"] * 5),
            "composite_score": [1, 2, 3, 4, 5, 10, 9, 8, 7, 6],
            "next_month_return": [0.01, 0.02, 0.03, 0.04, 0.05, 0.05, 0.04, 0.03, 0.02, 0.01],
        }
    )

    result = run_monthly_top_quantile_backtest(panel, score_column="composite_score", top_fraction=0.2)

    assert result.loc[0, "selected_symbols"] == ["000005"]
    assert result.loc[0, "portfolio_return"] == 0.05
    assert result.loc[0, "selected_count"] == 1
    assert result.loc[1, "selected_symbols"] == ["000001"]
    assert result.loc[1, "portfolio_return"] == 0.05
