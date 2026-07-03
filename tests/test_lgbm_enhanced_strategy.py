from __future__ import annotations

import pandas as pd
import pytest

from research.strategies.lgbm_enhanced_strategy import (
    get_lgbm_feature_columns,
    run_lgbm_enhanced_strategy_research,
)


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
                    "financial_cash_flow_to_profit": quality * 0.5,
                    "financial_period_end": pd.Timestamp("2020-12-31"),
                    "financial_visible_at": pd.Timestamp("2021-01-20"),
                    "Alpha001": quality * 2.0,
                    "Alpha002": 10.0 - quality,
                    "Alpha030": quality * 100.0,
                }
            )
    return pd.DataFrame(rows)


def test_lgbm_feature_columns_include_financial_and_gtja_exclude_metadata_and_alpha030():
    panel = _sample_modeling_panel()

    features = get_lgbm_feature_columns(panel)

    assert "financial_net_margin" in features
    assert "financial_cash_flow_to_profit" in features
    assert "Alpha001" in features
    assert "Alpha002" in features
    assert "financial_period_end" not in features
    assert "financial_visible_at" not in features
    assert "Alpha030" not in features


def test_lgbm_enhanced_strategy_uses_rolling_rank_labels_and_builds_comparison():
    panel = _sample_modeling_panel()
    financial_backtest = pd.DataFrame(
        {
            "holding_period_id": ["2021-04", "2021-05", "2021-06"],
            "portfolio_return": [0.01, 0.01, 0.01],
        }
    )
    benchmark = pd.DataFrame(
        {
            "holding_period_id": ["2021-04", "2021-05", "2021-06"],
            "benchmark_return": [0.005, 0.005, 0.005],
        }
    )

    result = run_lgbm_enhanced_strategy_research(
        panel,
        financial_backtest=financial_backtest,
        benchmark=benchmark,
        window_months=3,
        min_train_months=3,
        min_train_observations=10,
        top_fraction=0.2,
        model_params={
            "n_estimators": 30,
            "learning_rate": 0.1,
            "num_leaves": 7,
            "min_child_samples": 1,
            "random_state": 42,
            "n_jobs": 1,
            "verbose": -1,
        },
    )

    scores = result["scores"]
    backtest = result["backtest"]
    comparison = result["comparison"]
    feature_importance = result["feature_importance"]

    assert set(scores["holding_period_id"].unique()) == {"2021-04", "2021-05", "2021-06"}
    assert scores["lgbm_rank_label"].between(0.0, 1.0).all()
    assert backtest["selected_count"].tolist() == [1, 1, 1]
    assert backtest["selected_symbols"].tolist() == [["000005"], ["000005"], ["000005"]]
    assert backtest["portfolio_return"].tolist() == [0.05, 0.05, 0.05]
    assert {
        "lgbm_return",
        "financial_return",
        "benchmark_return",
        "excess_vs_financial_return",
        "excess_vs_benchmark_return",
        "lgbm_nav",
        "financial_nav",
        "benchmark_nav",
        "excess_vs_financial_nav",
        "excess_vs_benchmark_nav",
    }.issubset(comparison.columns)
    assert comparison["excess_vs_financial_return"].tolist() == pytest.approx([0.04, 0.04, 0.04])
    assert comparison["excess_vs_benchmark_return"].tolist() == pytest.approx([0.045, 0.045, 0.045])
    assert {"holding_period_id", "feature", "importance_gain", "importance_split"}.issubset(feature_importance.columns)
