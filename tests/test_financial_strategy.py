from __future__ import annotations

import pandas as pd

from research.strategies.financial_strategy import run_financial_strategy_research


def _sample_modeling_panel() -> pd.DataFrame:
    months = pd.period_range("2021-01", periods=6, freq="M").astype(str)
    rows = []
    for month_index, holding_period_id in enumerate(months):
        for symbol_index, symbol in enumerate(["000001", "000002", "000003", "000004", "000005"]):
            quality = float(symbol_index + 1)
            rows.append(
                {
                    "holding_period_id": holding_period_id,
                    "signal_date": pd.Timestamp("2021-01-28") + pd.offsets.MonthEnd(month_index),
                    "rebalance_date": pd.Timestamp("2021-01-29") + pd.offsets.MonthEnd(month_index),
                    "next_rebalance_date": pd.Timestamp("2021-02-26") + pd.offsets.MonthEnd(month_index),
                    "symbol": symbol,
                    "is_model_universe": True,
                    "next_period_return_total_csmar": quality * 0.01,
                    "financial_net_margin": quality,
                    "financial_cash_flow_to_profit": quality * 2,
                    "financial_asset_liability_ratio": 6.0 - quality,
                }
            )
    return pd.DataFrame(rows)


def test_run_financial_strategy_research_uses_rolling_history_and_top_fraction():
    panel = _sample_modeling_panel()

    result = run_financial_strategy_research(
        panel,
        window_months=3,
        top_fraction=0.2,
        min_train_months=3,
        min_train_observations=10,
    )

    scores = result["scores"]
    backtest = result["backtest"]
    selection = result["selection_history"]
    performance = result["performance"]

    assert scores["holding_period_id"].min() == "2021-04"
    assert set(scores["holding_period_id"].unique()) == {"2021-04", "2021-05", "2021-06"}
    assert selection["train_start"].min() == "2021-01"
    assert selection["holding_period_id"].min() == "2021-04"
    assert backtest["selected_count"].tolist() == [1, 1, 1]
    assert backtest["selected_symbols"].tolist() == [["000005"], ["000005"], ["000005"]]
    assert backtest["portfolio_return"].tolist() == [0.05, 0.05, 0.05]
    assert backtest["portfolio_nav"].iloc[-1] > 1.15
    assert performance.set_index("metric").loc["months", "value"] == 3.0
