from __future__ import annotations

import pandas as pd
import pytest

from research.reporting.figures_tables import (
    ArtifactRecord,
    MAIN_SERIES_ORDER,
    REPORT_PALETTE,
    build_catalog_markdown,
    build_performance_display_table,
    expected_report_artifacts,
    format_metric_value,
    summarize_financial_selection,
    summarize_lgbm_importance,
)


def test_format_metric_value_uses_report_units():
    assert format_metric_value("cumulative_return", 0.6814777) == "68.15%"
    assert format_metric_value("sharpe", 0.4120814) == "0.412"
    assert format_metric_value("total_transaction_cost", 2_824_949.648) == "282.49 万元"
    assert format_metric_value("days", 1678.0) == "1678"


def test_build_performance_display_table_pivots_core_metrics():
    performance = pd.DataFrame(
        [
            {"strategy_name": "benchmark_hs300", "execution_mode": "benchmark", "metric": "cumulative_return", "value": 0.4613},
            {"strategy_name": "benchmark_hs300", "execution_mode": "benchmark", "metric": "sharpe", "value": 0.3067},
            {"strategy_name": "lgbm", "execution_mode": "liquidity", "metric": "cumulative_return", "value": 0.6815},
            {"strategy_name": "lgbm", "execution_mode": "liquidity", "metric": "sharpe", "value": 0.4121},
        ]
    )

    table = build_performance_display_table(performance)

    assert table["序列"].tolist() == ["沪深300", "LightGBM 流动性约束"]
    assert table["累计收益"].tolist() == ["46.13%", "68.15%"]
    assert table["Sharpe"].tolist() == ["0.307", "0.412"]


def test_summarize_lgbm_importance_aggregates_gain_and_marks_feature_family():
    importance = pd.DataFrame(
        [
            {"holding_period_id": "2021-01", "feature": "Alpha001", "importance_gain": 10.0, "importance_split": 2.0},
            {"holding_period_id": "2021-02", "feature": "Alpha001", "importance_gain": 30.0, "importance_split": 4.0},
            {"holding_period_id": "2021-01", "feature": "financial_roe", "importance_gain": 20.0, "importance_split": 1.0},
        ]
    )

    summary = summarize_lgbm_importance(importance, top_n=2)

    assert summary["feature"].tolist() == ["Alpha001", "financial_roe"]
    assert summary["feature_family"].tolist() == ["GTJA190", "Financial"]
    assert summary["importance_gain"].tolist() == [40.0, 20.0]
    assert summary["month_count"].tolist() == [2, 1]


def test_summarize_financial_selection_counts_frequency_and_direction():
    selection = pd.DataFrame(
        [
            {"holding_period_id": "2021-01", "feature": "financial_roe", "ridge_coefficient": 0.2},
            {"holding_period_id": "2021-02", "feature": "financial_roe", "ridge_coefficient": 0.4},
            {"holding_period_id": "2021-01", "feature": "financial_leverage", "ridge_coefficient": -0.1},
        ]
    )

    summary = summarize_financial_selection(selection, top_n=2)

    assert summary["feature"].tolist() == ["financial_roe", "financial_leverage"]
    assert summary["selected_months"].tolist() == [2, 1]
    assert summary["avg_coefficient"].tolist() == pytest.approx([0.3, -0.1])
    assert summary["direction"].tolist() == ["正向", "负向"]


def test_build_catalog_markdown_lists_relative_artifacts():
    markdown = build_catalog_markdown(
        [
            ArtifactRecord(
                kind="figure",
                path="figures/figure_01_execution_nav.png",
                title="策略净值曲线",
                purpose="比较可交易策略与沪深300。",
            ),
            ArtifactRecord(
                kind="table",
                path="tables/table_01_execution_performance.md",
                title="绩效指标表",
                purpose="报告主绩效表。",
            ),
        ]
    )

    assert "# 图表与结果表目录" in markdown
    assert "figures/figure_01_execution_nav.png" in markdown
    assert "tables/table_01_execution_performance.md" in markdown
    assert "报告主绩效表" in markdown


def test_report_palette_uses_requested_brand_colors():
    assert REPORT_PALETTE["primary_blue"] == "#144386"
    assert REPORT_PALETTE["accent_gold"] == "#BA9966"
    assert REPORT_PALETTE["logo_red"] == "#D82542"
    assert REPORT_PALETTE["soft_background"] == "#EEF2F3"


def test_main_report_series_focuses_on_tradable_results():
    assert MAIN_SERIES_ORDER == [
        "LightGBM 流动性约束",
        "沪深300",
        "纯财务流动性约束",
    ]


def test_expected_report_artifacts_exclude_ideal_no_cost_backtest():
    records = expected_report_artifacts()
    figure_paths = [record.path for record in records if record.kind == "figure"]

    assert len(figure_paths) == 5
    assert "figures/figure_06_ideal_monthly_nav.png" not in figure_paths
    assert all("ideal" not in path for path in figure_paths)
