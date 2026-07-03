from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import seaborn as sns


DEFAULT_INPUT_ROOT = Path("outputs/remote_final")
DEFAULT_REPORT_DIR = Path("report")

REPORT_PALETTE = {
    "primary_blue": "#144386",
    "soft_background": "#EEF2F3",
    "accent_gold": "#BA9966",
    "logo_red": "#D82542",
    "table_dark_gray": "#CCCFD9",
    "table_light_gray": "#E7E9ED",
    "text": "#1F2933",
    "muted_text": "#5B6472",
    "grid": "#D8DDE3",
    "white": "#FFFFFF",
}

SERIES_LABELS = {
    ("benchmark_hs300", "benchmark"): "沪深300",
    ("financial", "fixed_cost"): "纯财务固定成本",
    ("financial", "liquidity"): "纯财务流动性约束",
    ("lgbm", "fixed_cost"): "LightGBM 固定成本",
    ("lgbm", "liquidity"): "LightGBM 流动性约束",
}

SERIES_ORDER = [
    "沪深300",
    "纯财务固定成本",
    "纯财务流动性约束",
    "LightGBM 固定成本",
    "LightGBM 流动性约束",
]

MAIN_SERIES_ORDER = [
    "LightGBM 流动性约束",
    "沪深300",
    "纯财务流动性约束",
]

SERIES_STYLES = {
    "LightGBM 流动性约束": {"color": REPORT_PALETTE["primary_blue"], "linewidth": 2.8, "zorder": 5},
    "沪深300": {"color": REPORT_PALETTE["accent_gold"], "linewidth": 2.2, "zorder": 4},
    "纯财务流动性约束": {"color": REPORT_PALETTE["table_dark_gray"], "linewidth": 2.1, "zorder": 3},
    "LightGBM 固定成本": {"color": "#5D78A8", "linewidth": 1.8, "zorder": 2},
    "纯财务固定成本": {"color": "#A9B0BD", "linewidth": 1.8, "zorder": 2},
}

CORE_METRICS = {
    "cumulative_return": "累计收益",
    "annualized_return": "年化收益",
    "annualized_volatility": "年化波动",
    "sharpe": "Sharpe",
    "max_drawdown": "最大回撤",
    "monthly_win_rate": "月胜率",
}

EXECUTION_METRICS = {
    "total_transaction_cost": "总交易成本",
    "avg_cash_weight": "平均现金权重",
    "avg_daily_turnover_amount": "平均日成交金额",
    "avg_execution_completion_rate": "平均成交完成率",
    "max_trade_amount_to_adv": "最大成交额/ADV",
    "round_lot_blocked_amount": "整手阻塞金额",
}


@dataclass(frozen=True)
class ArtifactRecord:
    kind: str
    path: str
    title: str
    purpose: str


def expected_report_artifacts() -> list[ArtifactRecord]:
    return [
        ArtifactRecord("figure", "figures/figure_01_execution_nav.png", "正式交易执行净值曲线", "比较 LightGBM 增强、纯财务策略和沪深300在可交易约束下的净值表现。"),
        ArtifactRecord("figure", "figures/figure_02_execution_drawdown.png", "正式交易执行回撤曲线", "展示三条核心序列的回撤路径和尾部风险。"),
        ArtifactRecord("figure", "figures/figure_03_execution_impact.png", "成本与流动性约束影响", "比较固定成本版和流动性约束版的累计收益差异。"),
        ArtifactRecord("figure", "figures/figure_04_lgbm_feature_importance.png", "LightGBM 特征重要性", "说明增强模型主要使用哪些财务和 GTJA190 特征。"),
        ArtifactRecord("figure", "figures/figure_05_financial_selection_frequency.png", "财务因子滚动筛选频率", "展示 Lasso/Ridge 中最常被选入复合财务指标的变量。"),
        ArtifactRecord("table", "tables/table_01_execution_performance.md", "正式交易执行绩效", "报告主绩效表，采用流动性约束版作为主结果。"),
        ArtifactRecord("table", "tables/table_02_execution_impact.md", "交易执行约束摘要", "展示成本、现金、成交完成率和整手阻塞等可交易性指标。"),
        ArtifactRecord("table", "tables/table_03_lgbm_feature_importance.md", "LightGBM 特征重要性 Top 15", "用于解释量价增强模块的主要信息来源。"),
        ArtifactRecord("table", "tables/table_04_financial_selection_frequency.md", "财务因子筛选频率 Top 12", "用于解释复合财务指标的构成。"),
        ArtifactRecord("table", "tables/table_05_execution_final_nav.md", "期末净值与累计收益", "快速引用各策略最终净值。"),
        ArtifactRecord("table", "tables/table_06_execution_quality_checks.md", "交易回测质量检查", "证明整手、ADV 和负持仓等约束已通过检查。"),
    ]


def format_metric_value(metric: str, value: float) -> str:
    if pd.isna(value):
        return ""
    metric = str(metric)
    value = float(value)
    if metric in {"days", "months", "position_count", "selected_months", "month_count"}:
        return f"{int(round(value))}"
    if metric in {
        "cumulative_return",
        "annualized_return",
        "annualized_volatility",
        "max_drawdown",
        "monthly_win_rate",
        "avg_cash_weight",
        "avg_execution_completion_rate",
        "avg_trade_amount_to_adv",
        "max_trade_amount_to_adv",
    }:
        return f"{value * 100:.2f}%"
    if metric in {
        "total_transaction_cost",
        "avg_daily_turnover_amount",
        "round_lot_blocked_amount",
        "liquidity_blocked_amount",
    }:
        return f"{value / 10000:.2f} 万元"
    if metric == "sharpe":
        return f"{value:.3f}"
    return f"{value:.4f}"


def build_performance_display_table(performance: pd.DataFrame) -> pd.DataFrame:
    frame = performance.copy()
    frame["序列"] = [
        SERIES_LABELS.get((row.strategy_name, row.execution_mode), f"{row.strategy_name}-{row.execution_mode}")
        for row in frame.itertuples(index=False)
    ]
    frame = frame[frame["metric"].isin(CORE_METRICS)].copy()
    frame["指标"] = frame["metric"].map(CORE_METRICS)
    frame["展示值"] = [format_metric_value(metric, value) for metric, value in zip(frame["metric"], frame["value"], strict=False)]
    table = frame.pivot_table(index="序列", columns="指标", values="展示值", aggfunc="first").reset_index()
    ordered_columns = ["序列", *CORE_METRICS.values()]
    for column in ordered_columns:
        if column not in table.columns:
            table[column] = ""
    table["序列排序"] = table["序列"].map({label: i for i, label in enumerate(SERIES_ORDER)}).fillna(999)
    return table.sort_values("序列排序")[ordered_columns].reset_index(drop=True)


def build_execution_display_table(performance: pd.DataFrame) -> pd.DataFrame:
    frame = performance.copy()
    frame = frame[frame["metric"].isin(EXECUTION_METRICS)].copy()
    frame["序列"] = [
        SERIES_LABELS.get((row.strategy_name, row.execution_mode), f"{row.strategy_name}-{row.execution_mode}")
        for row in frame.itertuples(index=False)
    ]
    frame["指标"] = frame["metric"].map(EXECUTION_METRICS)
    frame["展示值"] = [format_metric_value(metric, value) for metric, value in zip(frame["metric"], frame["value"], strict=False)]
    table = frame.pivot_table(index="序列", columns="指标", values="展示值", aggfunc="first").reset_index()
    ordered_columns = ["序列", *EXECUTION_METRICS.values()]
    for column in ordered_columns:
        if column not in table.columns:
            table[column] = ""
    table["序列排序"] = table["序列"].map({label: i for i, label in enumerate(SERIES_ORDER)}).fillna(999)
    return table.sort_values("序列排序")[ordered_columns].reset_index(drop=True)


def summarize_lgbm_importance(importance: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    if importance.empty:
        return pd.DataFrame(columns=["feature", "feature_family", "importance_gain", "importance_split", "month_count"])
    summary = (
        importance.groupby("feature", as_index=False)
        .agg(
            importance_gain=("importance_gain", "sum"),
            importance_split=("importance_split", "sum"),
            month_count=("holding_period_id", "nunique"),
        )
        .sort_values(["importance_gain", "importance_split"], ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    summary["feature_family"] = np.where(summary["feature"].str.startswith("financial_"), "Financial", "GTJA190")
    return summary[["feature", "feature_family", "importance_gain", "importance_split", "month_count"]]


def summarize_financial_selection(selection: pd.DataFrame, top_n: int = 12) -> pd.DataFrame:
    if selection.empty:
        return pd.DataFrame(columns=["feature", "selected_months", "avg_coefficient", "direction"])
    summary = (
        selection.groupby("feature", as_index=False)
        .agg(
            selected_months=("holding_period_id", "nunique"),
            avg_coefficient=("ridge_coefficient", "mean"),
        )
        .sort_values(["selected_months", "avg_coefficient"], ascending=[False, False])
        .head(top_n)
        .reset_index(drop=True)
    )
    summary["direction"] = np.where(summary["avg_coefficient"] >= 0, "正向", "负向")
    return summary[["feature", "selected_months", "avg_coefficient", "direction"]]


def build_catalog_markdown(records: list[ArtifactRecord]) -> str:
    lines = [
        "# 图表与结果表目录",
        "",
        "本目录由 `research.reporting.figures_tables` 生成，用于最终报告引用和复核。",
        "",
        "| 类型 | 文件 | 标题 | 用途 |",
        "| --- | --- | --- | --- |",
    ]
    for record in records:
        kind = "图" if record.kind == "figure" else "表"
        lines.append(f"| {kind} | `{record.path}` | {record.title} | {record.purpose} |")
    lines.append("")
    return "\n".join(lines)


def generate_report_artifacts(
    *,
    input_root: Path = DEFAULT_INPUT_ROOT,
    report_dir: Path = DEFAULT_REPORT_DIR,
) -> dict[str, object]:
    input_root = Path(input_root)
    report_dir = Path(report_dir)
    figures_dir = report_dir / "figures"
    tables_dir = report_dir / "tables"
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    trade_dir = input_root / "trade_execution_backtest_v1"
    financial_dir = input_root / "financial_strategy_v1"
    lgbm_dir = input_root / "lgbm_enhanced_strategy_v1"

    performance = pd.read_csv(trade_dir / "tables" / "execution_performance.csv")
    nav = pd.read_parquet(trade_dir / "nav" / "execution_nav.parquet")
    comparison = pd.read_csv(trade_dir / "tables" / "execution_comparison.csv")
    quality = pd.read_csv(trade_dir / "quality" / "execution_quality_summary.csv")
    financial_selection = pd.read_parquet(financial_dir / "factor_selection_history.parquet")
    lgbm_importance = pd.read_parquet(lgbm_dir / "feature_importance.parquet")

    records: list[ArtifactRecord] = []
    expected_records = expected_report_artifacts()
    stale_ideal_figure = figures_dir / "figure_06_ideal_monthly_nav.png"
    stale_ideal_figure.unlink(missing_ok=True)
    _configure_plot_style()

    figure_01 = figures_dir / "figure_01_execution_nav.png"
    _plot_execution_nav(nav, figure_01)
    records.append(expected_records[0])

    figure_02 = figures_dir / "figure_02_execution_drawdown.png"
    _plot_execution_drawdown(nav, figure_02)
    records.append(expected_records[1])

    figure_03 = figures_dir / "figure_03_execution_impact.png"
    _plot_execution_impact(performance, figure_03)
    records.append(expected_records[2])

    feature_summary = summarize_lgbm_importance(lgbm_importance, top_n=15)
    figure_04 = figures_dir / "figure_04_lgbm_feature_importance.png"
    _plot_feature_importance(feature_summary, figure_04)
    records.append(expected_records[3])

    selection_summary = summarize_financial_selection(financial_selection, top_n=12)
    figure_05 = figures_dir / "figure_05_financial_selection_frequency.png"
    _plot_financial_selection(selection_summary, figure_05)
    records.append(expected_records[4])

    performance_table = build_performance_display_table(performance)
    performance_path = tables_dir / "table_01_execution_performance.md"
    _write_markdown_table(performance_table, performance_path, "表 1：正式交易执行绩效")
    records.append(expected_records[5])

    execution_table = build_execution_display_table(performance)
    execution_path = tables_dir / "table_02_execution_impact.md"
    _write_markdown_table(execution_table, execution_path, "表 2：交易执行约束摘要")
    records.append(expected_records[6])

    feature_table = _format_feature_summary(feature_summary)
    feature_path = tables_dir / "table_03_lgbm_feature_importance.md"
    _write_markdown_table(feature_table, feature_path, "表 3：LightGBM 特征重要性 Top 15")
    records.append(expected_records[7])

    selection_table = _format_selection_summary(selection_summary)
    selection_path = tables_dir / "table_04_financial_selection_frequency.md"
    _write_markdown_table(selection_table, selection_path, "表 4：财务因子滚动筛选频率 Top 12")
    records.append(expected_records[8])

    comparison_path = tables_dir / "table_05_execution_final_nav.md"
    _write_markdown_table(_format_execution_comparison(comparison), comparison_path, "表 5：期末净值与累计收益")
    records.append(expected_records[9])

    quality_path = tables_dir / "table_06_execution_quality_checks.md"
    _write_markdown_table(_format_quality_summary(quality), quality_path, "表 6：交易回测质量检查")
    records.append(expected_records[10])

    catalog_path = report_dir / "figure_table_catalog.md"
    catalog_path.write_text(build_catalog_markdown(records), encoding="utf-8")

    return {
        "figures": sum(1 for record in records if record.kind == "figure"),
        "tables": sum(1 for record in records if record.kind == "table"),
        "catalog": str(catalog_path),
        "report_dir": str(report_dir),
    }


def _configure_plot_style() -> None:
    sns.set_theme(style="whitegrid")
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.dpi"] = 180
    plt.rcParams["figure.facecolor"] = REPORT_PALETTE["white"]
    plt.rcParams["axes.facecolor"] = REPORT_PALETTE["white"]
    plt.rcParams["axes.edgecolor"] = REPORT_PALETTE["table_dark_gray"]
    plt.rcParams["axes.labelcolor"] = REPORT_PALETTE["text"]
    plt.rcParams["xtick.color"] = REPORT_PALETTE["muted_text"]
    plt.rcParams["ytick.color"] = REPORT_PALETTE["muted_text"]
    plt.rcParams["grid.color"] = REPORT_PALETTE["grid"]
    plt.rcParams["grid.linewidth"] = 0.7
    plt.rcParams["axes.titleweight"] = "bold"


def _series_label(strategy_name: str, execution_mode: str) -> str:
    return SERIES_LABELS.get((strategy_name, execution_mode), f"{strategy_name}-{execution_mode}")


def _prepare_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(REPORT_PALETTE["table_dark_gray"])
    ax.spines["bottom"].set_color(REPORT_PALETTE["table_dark_gray"])
    ax.grid(axis="y", alpha=0.75)
    ax.grid(axis="x", alpha=0.18)


def _add_source_note(fig: plt.Figure, note: str = "数据来源：CSMAR；作者计算") -> None:
    fig.text(0.99, 0.015, note, ha="right", va="bottom", fontsize=8.5, color=REPORT_PALETTE["muted_text"])


def _annotate_line_end(ax: plt.Axes, group: pd.DataFrame, label: str) -> None:
    if group.empty:
        return
    last = group.sort_values("trade_date").iloc[-1]
    cumulative_return = float(last["portfolio_nav"] - 1.0)
    style = SERIES_STYLES[label]
    ax.annotate(
        f"{label} {cumulative_return * 100:.1f}%",
        xy=(last["trade_date"], last["portfolio_nav"]),
        xytext=(8, 0),
        textcoords="offset points",
        va="center",
        fontsize=9,
        color=style["color"],
        fontweight="bold" if label == "LightGBM 流动性约束" else "normal",
    )


def _plot_execution_nav(nav: pd.DataFrame, output_path: Path) -> None:
    frame = nav.copy()
    frame["trade_date"] = pd.to_datetime(frame["trade_date"])
    frame["label"] = [_series_label(row.strategy_name, row.execution_mode) for row in frame.itertuples(index=False)]
    frame = frame[frame["label"].isin(MAIN_SERIES_ORDER)].copy()
    fig, ax = plt.subplots(figsize=(11.5, 6.3))
    ax.axhspan(0.95, 1.05, color=REPORT_PALETTE["soft_background"], alpha=0.75, zorder=0)
    for label in MAIN_SERIES_ORDER:
        group = frame[frame["label"].eq(label)]
        if group.empty:
            continue
        style = SERIES_STYLES[label]
        ax.plot(
            group["trade_date"],
            group["portfolio_nav"],
            label=label,
            linewidth=style["linewidth"],
            color=style["color"],
            zorder=style["zorder"],
        )
        _annotate_line_end(ax, group, label)
    ax.set_title("交易约束后净值表现", loc="left", fontsize=16, color=REPORT_PALETTE["text"], pad=28)
    ax.text(
        0,
        1.02,
        "1000 万初始资金，单边 20 bps，ADV 5%，最多 5 日执行，买入按 100 股整数倍",
        transform=ax.transAxes,
        fontsize=9.5,
        color=REPORT_PALETTE["muted_text"],
    )
    ax.set_xlabel("")
    ax.set_ylabel("组合净值")
    ax.legend(loc="upper left", frameon=True, facecolor=REPORT_PALETTE["white"], edgecolor=REPORT_PALETTE["table_dark_gray"], fontsize=9.5)
    ax.set_xlim(frame["trade_date"].min(), frame["trade_date"].max() + pd.Timedelta(days=210))
    _prepare_axis(ax)
    _add_source_note(fig)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _plot_execution_drawdown(nav: pd.DataFrame, output_path: Path) -> None:
    frame = nav.copy()
    frame["trade_date"] = pd.to_datetime(frame["trade_date"])
    frame["label"] = [_series_label(row.strategy_name, row.execution_mode) for row in frame.itertuples(index=False)]
    frame = frame[frame["label"].isin(MAIN_SERIES_ORDER)].copy()
    fig, ax = plt.subplots(figsize=(11.5, 6.3))
    for label in MAIN_SERIES_ORDER:
        group = frame[frame["label"].eq(label)].sort_values("trade_date").copy()
        if group.empty:
            continue
        drawdown = group["portfolio_nav"] / group["portfolio_nav"].cummax() - 1.0
        style = SERIES_STYLES[label]
        ax.plot(group["trade_date"], drawdown, label=label, linewidth=style["linewidth"], color=style["color"], zorder=style["zorder"])
    ax.axhline(0, color=REPORT_PALETTE["text"], linewidth=0.8, alpha=0.5)
    ax.fill_between(frame["trade_date"].drop_duplicates().sort_values(), -0.5, -0.3, color=REPORT_PALETTE["logo_red"], alpha=0.055, zorder=0)
    ax.set_title("最大回撤路径", loc="left", fontsize=16, color=REPORT_PALETTE["text"], pad=28)
    ax.text(0, 1.02, "回撤越接近 0 表示从历史高点修复越充分", transform=ax.transAxes, fontsize=9.5, color=REPORT_PALETTE["muted_text"])
    ax.set_xlabel("")
    ax.set_ylabel("回撤")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    ax.legend(loc="lower left", frameon=True, facecolor=REPORT_PALETTE["white"], edgecolor=REPORT_PALETTE["table_dark_gray"], fontsize=9.5)
    _prepare_axis(ax)
    _add_source_note(fig)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _plot_execution_impact(performance: pd.DataFrame, output_path: Path) -> None:
    frame = performance[performance["metric"].eq("cumulative_return")].copy()
    frame["label"] = [_series_label(row.strategy_name, row.execution_mode) for row in frame.itertuples(index=False)]
    frame = frame[frame["strategy_name"].isin(["financial", "lgbm"])].copy()
    frame["策略"] = frame["strategy_name"].map({"financial": "纯财务策略", "lgbm": "LightGBM 增强"})
    frame["执行口径"] = frame["execution_mode"].map({"fixed_cost": "固定成本", "liquidity": "流动性约束"})
    fig, ax = plt.subplots(figsize=(10.5, 6.0))
    sns.barplot(
        data=frame,
        x="策略",
        y=frame["value"] * 100,
        hue="执行口径",
        palette={"固定成本": REPORT_PALETTE["table_dark_gray"], "流动性约束": REPORT_PALETTE["primary_blue"]},
        ax=ax,
    )
    ax.set_title("执行约束对累计收益的影响", loc="left", fontsize=16, color=REPORT_PALETTE["text"], pad=28)
    ax.text(0, 1.02, "固定成本版作为对照；报告主结果采用流动性约束版", transform=ax.transAxes, fontsize=9.5, color=REPORT_PALETTE["muted_text"])
    ax.set_xlabel("")
    ax.set_ylabel("累计收益（%）")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", padding=3, fontsize=9)
    ax.legend(title="", loc="upper left", frameon=True, facecolor=REPORT_PALETTE["white"], edgecolor=REPORT_PALETTE["table_dark_gray"])
    _prepare_axis(ax)
    _add_source_note(fig)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _plot_feature_importance(summary: pd.DataFrame, output_path: Path) -> None:
    frame = summary.sort_values("importance_gain", ascending=True)
    colors = frame["feature_family"].map({"Financial": REPORT_PALETTE["primary_blue"], "GTJA190": REPORT_PALETTE["accent_gold"]}).fillna(REPORT_PALETTE["table_dark_gray"])
    fig, ax = plt.subplots(figsize=(10.5, 7.0))
    ax.barh(frame["feature"], frame["importance_gain"], color=colors, edgecolor=REPORT_PALETTE["white"], linewidth=0.8)
    ax.set_title("LightGBM 主要特征来源", loc="left", fontsize=16, color=REPORT_PALETTE["text"], pad=28)
    ax.text(0, 1.02, "按 83 个滚动模型的 Gain 重要性汇总", transform=ax.transAxes, fontsize=9.5, color=REPORT_PALETTE["muted_text"])
    ax.set_xlabel("Gain 汇总")
    ax.set_ylabel("")
    _prepare_axis(ax)
    _add_source_note(fig, "数据来源：CSMAR、GTJA190 公式；作者计算")
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _plot_financial_selection(summary: pd.DataFrame, output_path: Path) -> None:
    frame = summary.sort_values("selected_months", ascending=True)
    colors = np.where(frame["direction"].eq("正向"), REPORT_PALETTE["primary_blue"], REPORT_PALETTE["logo_red"])
    fig, ax = plt.subplots(figsize=(10.5, 6.4))
    ax.barh(frame["feature"], frame["selected_months"], color=colors, edgecolor=REPORT_PALETTE["white"], linewidth=0.8)
    ax.set_title("复合财务指标的变量构成", loc="left", fontsize=16, color=REPORT_PALETTE["text"], pad=28)
    ax.text(0, 1.02, "按 rolling 36 个月 Lasso/Ridge 筛选频率统计", transform=ax.transAxes, fontsize=9.5, color=REPORT_PALETTE["muted_text"])
    ax.set_xlabel("入选月份数")
    ax.set_ylabel("")
    _prepare_axis(ax)
    _add_source_note(fig)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _format_feature_summary(summary: pd.DataFrame) -> pd.DataFrame:
    result = summary.copy()
    result = result.rename(
        columns={
            "feature": "特征",
            "feature_family": "类别",
            "importance_gain": "Gain 汇总",
            "importance_split": "Split 汇总",
            "month_count": "出现月份数",
        }
    )
    result["Gain 汇总"] = result["Gain 汇总"].map(lambda value: f"{value:.2f}")
    result["Split 汇总"] = result["Split 汇总"].map(lambda value: f"{value:.0f}")
    return result


def _format_selection_summary(summary: pd.DataFrame) -> pd.DataFrame:
    result = summary.copy()
    result = result.rename(
        columns={
            "feature": "财务因子",
            "selected_months": "入选月份数",
            "avg_coefficient": "平均 Ridge 系数",
            "direction": "方向",
        }
    )
    result["平均 Ridge 系数"] = result["平均 Ridge 系数"].map(lambda value: f"{value:.5f}")
    return result


def _format_execution_comparison(comparison: pd.DataFrame) -> pd.DataFrame:
    result = comparison.copy()
    result["序列"] = [_series_label(row.strategy_name, row.execution_mode) for row in result.itertuples(index=False)]
    result = result[["序列", "portfolio_nav", "total_asset_value", "cumulative_return"]].rename(
        columns={"portfolio_nav": "期末净值", "total_asset_value": "期末资产", "cumulative_return": "累计收益"}
    )
    result["期末净值"] = result["期末净值"].map(lambda value: f"{value:.4f}")
    result["期末资产"] = result["期末资产"].map(lambda value: f"{value / 10000:.2f} 万元")
    result["累计收益"] = result["累计收益"].map(lambda value: f"{value * 100:.2f}%")
    result["序列排序"] = result["序列"].map({label: i for i, label in enumerate(SERIES_ORDER)}).fillna(999)
    return result.sort_values("序列排序")[["序列", "期末净值", "期末资产", "累计收益"]].reset_index(drop=True)


def _format_quality_summary(quality: pd.DataFrame) -> pd.DataFrame:
    labels = {
        "nav_rows": "净值记录数",
        "holding_rows": "持仓记录数",
        "order_rows": "订单记录数",
        "trade_rows": "成交记录数",
        "min_cash": "最低现金",
        "negative_position_count": "负持仓记录数",
        "liquidity_non_round_lot_buy_count": "流动性版非整手买入数",
        "adv_violation_count": "ADV 违规数",
    }
    result = quality.copy()
    result["指标"] = result["metric"].map(labels).fillna(result["metric"])
    result["数值"] = result.apply(lambda row: _format_quality_value(row["metric"], row["value"]), axis=1)
    return result[["指标", "数值"]]


def _format_quality_value(metric: str, value: float) -> str:
    if metric == "min_cash":
        return f"{value:.8f}"
    return f"{int(round(float(value))):,}"


def _write_markdown_table(table: pd.DataFrame, output_path: Path, title: str) -> None:
    lines = [f"# {title}", "", *dataframe_to_markdown(table), ""]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def dataframe_to_markdown(table: pd.DataFrame) -> list[str]:
    if table.empty:
        return ["| 空表 |", "| --- |"]
    frame = table.astype(str)
    columns = frame.columns.tolist()
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        escaped = [str(value).replace("|", "\\|").replace("\n", " ") for value in row]
        lines.append("| " + " | ".join(escaped) + " |")
    return lines


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate report figures and result tables from local final outputs.")
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = generate_report_artifacts(input_root=args.input_root, report_dir=args.report_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
