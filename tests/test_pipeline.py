import pandas as pd

from research.pipeline import build_rolling_selection_history


def test_build_rolling_selection_history_handles_short_history():
    panel = pd.DataFrame(
        {
            "symbol": ["000001"] * 3,
            "month_end": pd.to_datetime(["2021-01-31", "2021-02-28", "2021-03-31"]),
            "next_month_return": [0.01, 0.02, 0.03],
            "net_margin": [0.1, 0.2, 0.3],
            "cash_flow_to_profit": [1.0, 1.1, 1.2],
        }
    )

    history = build_rolling_selection_history(
        panel,
        feature_columns=["net_margin", "cash_flow_to_profit"],
        window_months=36,
    )

    assert history.empty


def test_build_rolling_selection_history_marks_two_stage_selection():
    months = pd.date_range("2018-01-31", periods=40, freq="ME")
    panel = pd.DataFrame(
        {
            "symbol": ["000001"] * len(months),
            "month_end": months,
            "next_month_return": [0.01 + i * 0.001 for i in range(len(months))],
            "net_margin": [0.1 + i * 0.01 for i in range(len(months))],
            "cash_flow_to_profit": [1.0 + i * 0.02 for i in range(len(months))],
        }
    )

    history = build_rolling_selection_history(
        panel,
        feature_columns=["net_margin", "cash_flow_to_profit"],
        window_months=36,
    )

    assert not history.empty
    assert "selection_method" in history.columns
    assert set(history["selection_method"]) == {"lasso_then_ridge"}
