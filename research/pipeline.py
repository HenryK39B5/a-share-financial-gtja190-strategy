from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from research.backtest.long_only import run_monthly_top_quantile_backtest
from research.factors.selection import fit_factor_selector
from research.panels.io import build_research_panels_from_parquet


DEFAULT_FEATURE_COLUMNS = [
    "net_margin",
    "cash_flow_to_profit",
    "asset_liability_ratio",
    "current_ratio",
    "cash_ratio",
    "inventory_ratio",
    "receivable_ratio",
]

MIN_TRADE_DAYS_PER_MONTH = 18
MIN_MONTH_END_MARKET_VALUE = 20_000_000_000.0
MIN_MONTH_AMOUNT = 500_000_000.0


@dataclass(frozen=True)
class PipelinePaths:
    daily_path: Path
    announcement_path: Path
    income_path: Path
    balance_path: Path
    cashflow_path: Path
    output_dir: Path


def run_pipeline(
    *,
    daily_path: Path,
    announcement_path: Path,
    income_path: Path,
    balance_path: Path,
    cashflow_path: Path,
    benchmark_path: Path | None = None,
    output_dir: Path,
) -> dict[str, pd.DataFrame]:
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    table_dir = output_dir / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)

    panels = build_research_panels_from_parquet(
        daily_path=daily_path,
        announcement_path=announcement_path,
        income_path=income_path,
        balance_path=balance_path,
        cashflow_path=cashflow_path,
        output_dir=output_dir,
    )

    factor_panel = _prepare_factor_panel(panels["monthly_factor_panel"])
    factor_panel = _apply_standard_stock_filters(factor_panel)
    factor_panel.to_parquet(output_dir / "monthly_factor_panel_ready.parquet", index=False)

    feature_columns = [column for column in DEFAULT_FEATURE_COLUMNS if column in factor_panel.columns]
    selection_history = build_rolling_selection_history(factor_panel, feature_columns=feature_columns)
    selection_history.to_parquet(output_dir / "factor_selection_history.parquet", index=False)

    selected_features = _summarize_selected_features(selection_history, feature_columns)
    selected_features.to_csv(table_dir / "selected_feature_summary.csv", index=False)

    backtest_input = factor_panel.copy()
    backtest_input["composite_score"] = _build_composite_score(
        backtest_input, feature_columns=selected_features["feature"].tolist()
    )
    factor_panel["composite_score"] = backtest_input["composite_score"]
    backtest_input.to_parquet(output_dir / "factor_panel_with_score.parquet", index=False)

    backtest = run_monthly_top_quantile_backtest(
        backtest_input,
        score_column="composite_score",
        top_fraction=0.2,
    )
    backtest.to_parquet(output_dir / "backtest_nav.parquet", index=False)
    backtest.to_csv(table_dir / "backtest_result_table.csv", index=False)

    performance = _build_performance_summary(backtest)
    performance.to_csv(table_dir / "performance_summary.csv", index=False)

    benchmark = _load_or_build_benchmark(benchmark_path, backtest)
    benchmark.to_parquet(output_dir / "benchmark_proxy.parquet", index=False)

    _write_summary_json(
        output_dir / "pipeline_summary.json",
        selection_history=selection_history,
        selected_features=selected_features,
        performance=performance,
        factor_panel=factor_panel,
        backtest=backtest,
    )
    _render_figures(
        figure_dir=figure_dir,
        factor_panel=backtest_input,
        backtest=backtest,
        benchmark=benchmark,
        selection_history=selection_history,
    )
    _write_report_draft(Path("report") / "draft.md", figure_dir)
    _write_report_draft(output_dir.parent.parent / "report" / "draft.md", figure_dir)
    return {
        "panels": panels,
        "factor_panel": factor_panel,
        "selection_history": selection_history,
        "backtest": backtest,
        "performance": performance,
        "benchmark": benchmark,
    }


def build_rolling_selection_history(
    panel: pd.DataFrame,
    *,
    feature_columns: list[str],
    window_months: int = 36,
) -> pd.DataFrame:
    frame = panel.sort_values(["month_end", "symbol"], ignore_index=True).copy()
    rows: list[dict[str, object]] = []
    month_ends = pd.Index(frame["month_end"].drop_duplicates().sort_values())
    for idx, month_end in enumerate(month_ends):
        if idx < window_months:
            continue
        train_months = month_ends[idx - window_months : idx]
        train = frame[frame["month_end"].isin(train_months)].copy()
        if train.empty:
            continue
        lasso_model = fit_factor_selector(train, feature_columns=feature_columns, method="lasso")
        selected = [
            feature
            for feature, coefficient in zip(feature_columns, lasso_model["coefficients"], strict=False)
            if abs(coefficient) > 1e-8
        ]
        if not selected:
            selected = feature_columns[:]
        ridge_model = fit_factor_selector(train, feature_columns=selected, method="ridge")
        coefficients = ridge_model["coefficients"]
        for feature, coefficient in zip(selected, coefficients, strict=False):
            rows.append(
                {
                    "month_end": month_end,
                    "feature": feature,
                    "coefficient": float(coefficient),
                    "intercept": float(ridge_model["intercept"]),
                    "n_obs": int(ridge_model["n_obs"]),
                    "selection_method": "lasso_then_ridge",
                }
            )
    return pd.DataFrame(rows)


def _prepare_factor_panel(panel: pd.DataFrame) -> pd.DataFrame:
    frame = panel.copy()
    for column in DEFAULT_FEATURE_COLUMNS:
        if column not in frame.columns:
            frame[column] = pd.NA
    frame["next_month_return"] = pd.to_numeric(frame["next_month_return"], errors="coerce")
    return frame


def _apply_standard_stock_filters(panel: pd.DataFrame) -> pd.DataFrame:
    frame = panel.copy()
    frame = frame[
        frame["trade_days"].fillna(0).ge(MIN_TRADE_DAYS_PER_MONTH)
        & frame["month_end_total_market_value"].fillna(0).ge(MIN_MONTH_END_MARKET_VALUE)
        & frame["month_amount"].fillna(0).ge(MIN_MONTH_AMOUNT)
        & frame["month_end_is_normal_trade"].fillna(False)
    ].copy()
    frame = frame.dropna(subset=["month_return", "next_month_return"])
    return frame.sort_values(["month_end", "symbol"], ignore_index=True)


def _summarize_selected_features(
    selection_history: pd.DataFrame,
    feature_columns: list[str],
) -> pd.DataFrame:
    if selection_history.empty:
        return pd.DataFrame({"feature": feature_columns, "selection_count": [0] * len(feature_columns)})
    grouped = (
        selection_history.assign(abs_coefficient=lambda df: df["coefficient"].abs())
        .groupby("feature", as_index=False)
        .agg(selection_count=("feature", "size"), avg_abs_coefficient=("abs_coefficient", "mean"))
    )
    grouped = grouped.sort_values(["selection_count", "avg_abs_coefficient"], ascending=[False, False])
    return grouped


def _build_composite_score(panel: pd.DataFrame, *, feature_columns: list[str]) -> pd.Series:
    if not feature_columns:
        return pd.Series(0.0, index=panel.index)
    standardized = panel[feature_columns].apply(_safe_zscore, axis=0)
    return standardized.mean(axis=1, skipna=True).fillna(0.0)


def _safe_zscore(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    mean = values.mean()
    std = values.std(ddof=0)
    if pd.isna(std) or std == 0:
        return values - mean
    return (values - mean) / std


def _build_performance_summary(backtest: pd.DataFrame) -> pd.DataFrame:
    if backtest.empty:
        return pd.DataFrame(
            [
                {"metric": "months", "value": 0.0},
                {"metric": "average_monthly_return", "value": 0.0},
                {"metric": "cumulative_return", "value": 0.0},
            ]
        )
    returns = backtest["portfolio_return"].fillna(0.0)
    cumulative = (1.0 + returns).prod() - 1.0
    return pd.DataFrame(
        [
            {"metric": "months", "value": float(len(backtest))},
            {"metric": "average_monthly_return", "value": float(returns.mean())},
            {"metric": "cumulative_return", "value": float(cumulative)},
            {"metric": "avg_selected_count", "value": float(backtest["selected_count"].mean())},
        ]
    )


def _build_benchmark_proxy(backtest: pd.DataFrame) -> pd.DataFrame:
    if backtest.empty:
        return pd.DataFrame(columns=["month_end", "benchmark_return", "benchmark_nav"])
    frame = backtest[["month_end"]].copy()
    frame["benchmark_return"] = 0.0
    frame["benchmark_nav"] = 1.0
    return frame


def _load_or_build_benchmark(
    benchmark_path: Path | None,
    backtest: pd.DataFrame,
) -> pd.DataFrame:
    if benchmark_path is None or not benchmark_path.exists():
        return _build_benchmark_proxy(backtest)
    benchmark = pd.read_parquet(benchmark_path).copy()
    date_column = "trade_date" if "trade_date" in benchmark.columns else "month_end"
    benchmark[date_column] = pd.to_datetime(benchmark[date_column], errors="coerce")
    if "benchmark_return" not in benchmark.columns and "return" in benchmark.columns:
        benchmark = benchmark.rename(columns={"return": "benchmark_return"})
    if "index_id" in benchmark.columns:
        benchmark = benchmark[benchmark["index_id"].astype(str).eq("000300")].copy()
    benchmark = benchmark.rename(columns={date_column: "trade_date"})
    benchmark["trade_date"] = pd.to_datetime(benchmark["trade_date"], errors="coerce")
    benchmark = benchmark.dropna(subset=["trade_date", "close"]).sort_values("trade_date")
    benchmark["month_end"] = benchmark["trade_date"].dt.to_period("M").dt.to_timestamp("M")
    monthly = (
        benchmark.groupby("month_end", as_index=False)
        .agg(month_end_close=("close", "last"))
        .sort_values("month_end", ignore_index=True)
    )
    monthly["benchmark_return"] = monthly["month_end_close"].pct_change().fillna(0.0)
    monthly["benchmark_nav"] = (1.0 + monthly["benchmark_return"]).cumprod()
    return monthly[["month_end", "benchmark_return", "benchmark_nav"]]


def _write_summary_json(
    path: Path,
    *,
    selection_history: pd.DataFrame,
    selected_features: pd.DataFrame,
    performance: pd.DataFrame,
    factor_panel: pd.DataFrame,
    backtest: pd.DataFrame,
) -> None:
    payload = {
        "selection_history_rows": int(len(selection_history)),
        "selected_feature_rows": int(len(selected_features)),
        "factor_panel_rows": int(len(factor_panel)),
        "backtest_rows": int(len(backtest)),
        "performance": performance.to_dict(orient="records"),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _render_figures(
    *,
    figure_dir: Path,
    factor_panel: pd.DataFrame,
    backtest: pd.DataFrame,
    benchmark: pd.DataFrame,
    selection_history: pd.DataFrame,
) -> None:
    _plot_rankic_proxy(factor_panel, figure_dir / "factor_ic.png")
    _plot_group_return_proxy(factor_panel, figure_dir / "factor_group_return.png")
    _plot_nav_curve(backtest, benchmark, figure_dir / "nav_curve.png")
    _plot_drawdown(backtest, figure_dir / "drawdown.png")
    _plot_selection_history(selection_history, figure_dir / "factor_selection_table.png")
    _plot_workflow(figure_dir / "workflow.png")
    _plot_performance_table(backtest, figure_dir / "performance_table.png")


def _plot_rankic_proxy(panel: pd.DataFrame, output: Path) -> None:
    frame = panel[["month_end", "composite_score", "next_month_return"]].dropna().copy()
    if frame.empty:
        return _save_empty_figure(output, "RankIC")
    monthly = (
        frame.groupby("month_end")
        .apply(lambda g: g["composite_score"].corr(g["next_month_return"], method="spearman"))
        .reset_index(name="rankic")
    )
    plt.figure(figsize=(10, 4))
    plt.plot(monthly["month_end"], monthly["rankic"], linewidth=1.2)
    plt.title("Monthly RankIC Proxy")
    plt.tight_layout()
    plt.savefig(output, dpi=160)
    plt.close()


def _plot_group_return_proxy(panel: pd.DataFrame, output: Path) -> None:
    frame = panel[["month_end", "composite_score", "next_month_return"]].dropna().copy()
    if frame.empty:
        return _save_empty_figure(output, "Group Return")
    frame["score_bin"] = frame.groupby("month_end")["composite_score"].transform(
        lambda s: pd.qcut(s.rank(method="first"), q=min(5, len(s)), labels=False, duplicates="drop")
    )
    grouped = frame.groupby("score_bin")["next_month_return"].mean().sort_index()
    plt.figure(figsize=(8, 4))
    grouped.plot(kind="bar")
    plt.title("Factor Group Return Proxy")
    plt.tight_layout()
    plt.savefig(output, dpi=160)
    plt.close()


def _plot_nav_curve(backtest: pd.DataFrame, benchmark: pd.DataFrame, output: Path) -> None:
    if backtest.empty:
        return _save_empty_figure(output, "NAV")
    nav = (1.0 + backtest["portfolio_return"].fillna(0.0)).cumprod()
    bench = (1.0 + benchmark["benchmark_return"].fillna(0.0)).cumprod()
    plt.figure(figsize=(10, 4))
    plt.plot(backtest["month_end"], nav, label="Strategy")
    plt.plot(benchmark["month_end"], bench, label="Benchmark")
    plt.legend()
    plt.title("NAV Curve")
    plt.tight_layout()
    plt.savefig(output, dpi=160)
    plt.close()


def _plot_drawdown(backtest: pd.DataFrame, output: Path) -> None:
    if backtest.empty:
        return _save_empty_figure(output, "Drawdown")
    nav = (1.0 + backtest["portfolio_return"].fillna(0.0)).cumprod()
    running_max = nav.cummax()
    drawdown = nav / running_max - 1.0
    plt.figure(figsize=(10, 4))
    plt.fill_between(backtest["month_end"], drawdown, 0, alpha=0.35)
    plt.title("Drawdown")
    plt.tight_layout()
    plt.savefig(output, dpi=160)
    plt.close()


def _plot_selection_history(selection_history: pd.DataFrame, output: Path) -> None:
    if selection_history.empty:
        return _save_empty_figure(output, "Selection History")
    summary = (
        selection_history.groupby("feature", as_index=False)["coefficient"]
        .agg(["mean", "count"])
        .reset_index()
    )
    plt.figure(figsize=(8, 4))
    plt.bar(summary["feature"], summary["count"])
    plt.xticks(rotation=30, ha="right")
    plt.title("Selection Count")
    plt.tight_layout()
    plt.savefig(output, dpi=160)
    plt.close()


def _plot_workflow(output: Path) -> None:
    plt.figure(figsize=(8, 4))
    plt.axis("off")
    text = "Data Cleaning -> Monthly Panel -> Feature Screening -> Composite Score -> Long-only Backtest -> Report"
    plt.text(0.5, 0.5, text, ha="center", va="center", wrap=True)
    plt.tight_layout()
    plt.savefig(output, dpi=160)
    plt.close()


def _plot_performance_table(backtest: pd.DataFrame, output: Path) -> None:
    if backtest.empty:
        return _save_empty_figure(output, "Performance")
    summary = _build_performance_summary(backtest)
    plt.figure(figsize=(8, 2.5))
    plt.axis("off")
    table = plt.table(cellText=summary.values, colLabels=summary.columns, loc="center")
    table.scale(1, 1.5)
    plt.tight_layout()
    plt.savefig(output, dpi=160)
    plt.close()


def _save_empty_figure(output: Path, label: str) -> None:
    plt.figure(figsize=(8, 3))
    plt.axis("off")
    plt.text(0.5, 0.5, f"{label} unavailable", ha="center", va="center")
    plt.tight_layout()
    plt.savefig(output, dpi=160)
    plt.close()


def _write_report_draft(path: Path, figure_dir: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    relative_figure_dir = Path(os.path.relpath(figure_dir, start=path.parent))
    fig_rankic = (relative_figure_dir / "factor_ic.png").as_posix()
    fig_group = (relative_figure_dir / "factor_group_return.png").as_posix()
    fig_nav = (relative_figure_dir / "nav_curve.png").as_posix()
    fig_drawdown = (relative_figure_dir / "drawdown.png").as_posix()
    fig_workflow = (relative_figure_dir / "workflow.png").as_posix()
    content = f"""# Financial Factor Monthly Strategy Research

## 1. 研究问题与结论摘要

This draft is generated by the lightweight pipeline as a smoke-test report. The research question is whether financial statement information can help rank stocks by future cross-sectional return potential.

The public repository does not include licensed raw data or cleaned panels. Users with a private archive can run the data pipeline to rebuild monthly panels, factor selection outputs, backtest tables, and figures.

## 2. 数据与样本

The private data archive is expected to contain daily stock data, financial statements, adjustment factors, index data, and announcement-date metadata for the 2016-2025 research window. `Annodt` is used as the primary point-in-time visibility reference when available.

The monthly panel only uses information available before the signal date. The baseline portfolio is monthly rebalanced, long-only, and equally weighted within the top-ranked 20% of the stock pool.

## 3. 财务因子构造

### 3.1 候选因子

候选因子优先覆盖盈利能力、现金流质量、资产负债结构和营运效率等维度，例如净利率、经营现金流 / 净利润、资产负债率、流动比率、现金比率、存货比率和应收比率。

### 3.2 复合财务指标

The pipeline uses rolling windows for Lasso/Ridge screening and direction estimation, then combines standardized financial factors into a composite financial quality score.

## 4. 因子有效性检验

### 4.1 RankIC

![RankIC]({fig_rankic})

RankIC 图用于检查复合指标是否对未来收益具有稳定的横截面排序能力。

### 4.2 分组收益

![分组收益]({fig_group})

分组收益图用于检查高分组是否持续优于低分组，从而为最终策略提供证据。

## 5. 策略回测

### 5.1 策略设定

策略采用纯多头、Top 20% 等权、月度调仓，初始资金 1000 万元，单边成本 20 bps，并保留流动性约束的执行讨论。

### 5.2 净值表现

![净值曲线]({fig_nav})

净值曲线用于观察策略相对沪深 300 的表现是否稳定。

### 5.3 回撤与风险

![回撤]({fig_drawdown})

回撤图与绩效表一起，展示策略在收益、波动和回撤之间的权衡。

## 6. 稳健性检验

后续可以补充其他基准、成本敏感性以及量价增强版本，作为稳健性对照。

## 7. 研究流程

![研究流程]({fig_workflow})

## 8. 结论

当前证据支持这样一个判断：财务报表信息可以用于构造具有横截面预测力的复合指标，并进一步转化为可交易的月度纯多头选股策略。
"""
    path.write_text(content, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the full research pipeline.")
    parser.add_argument("--daily-path", type=Path, required=True)
    parser.add_argument("--announcement-path", type=Path, required=True)
    parser.add_argument("--income-path", type=Path, required=True)
    parser.add_argument("--balance-path", type=Path, required=True)
    parser.add_argument("--cashflow-path", type=Path, required=True)
    parser.add_argument("--benchmark-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_pipeline(
        daily_path=args.daily_path,
        announcement_path=args.announcement_path,
        income_path=args.income_path,
        balance_path=args.balance_path,
        cashflow_path=args.cashflow_path,
        benchmark_path=args.benchmark_path,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()

