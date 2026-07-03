from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from research.strategies.financial_strategy import LABEL_COLUMN


SCORE_COLUMN = "lgbm_score"
RANK_LABEL_COLUMN = "lgbm_rank_label"
EXCLUDED_FINANCIAL_COLUMNS = {"financial_period_end", "financial_visible_at"}

DEFAULT_MODEL_PARAMS: dict[str, Any] = {
    "objective": "regression",
    "learning_rate": 0.03,
    "n_estimators": 300,
    "num_leaves": 31,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "random_state": 42,
    "n_jobs": -1,
    "verbose": -1,
}


def get_lgbm_feature_columns(panel: pd.DataFrame) -> list[str]:
    financial = [
        column
        for column in panel.columns
        if column.startswith("financial_") and column not in EXCLUDED_FINANCIAL_COLUMNS
    ]
    gtja = [column for column in panel.columns if column.startswith("Alpha") and column != "Alpha030"]
    return sorted(financial) + sorted(gtja)


def run_lgbm_enhanced_strategy_research(
    panel: pd.DataFrame,
    *,
    financial_backtest: pd.DataFrame | None = None,
    benchmark: pd.DataFrame | None = None,
    window_months: int = 36,
    top_fraction: float = 0.2,
    min_train_months: int | None = None,
    min_train_observations: int = 200,
    min_feature_nonnull: float = 0.5,
    winsorize_lower: float = 0.01,
    winsorize_upper: float = 0.99,
    model_params: dict[str, Any] | None = None,
) -> dict[str, pd.DataFrame]:
    frame = _prepare_panel(panel)
    feature_columns = get_lgbm_feature_columns(frame)
    min_train_months = window_months if min_train_months is None else min_train_months
    scores: list[pd.DataFrame] = []
    importance_rows: list[dict[str, object]] = []
    month_rows: list[dict[str, object]] = []
    months = sorted(frame["holding_period_id"].dropna().unique().tolist())

    params = DEFAULT_MODEL_PARAMS.copy()
    if model_params:
        params.update(model_params)

    for month_index, holding_period_id in enumerate(months):
        if month_index < min_train_months:
            continue
        train_months = months[max(0, month_index - window_months) : month_index]
        if len(train_months) < min_train_months:
            continue

        train = frame[frame["holding_period_id"].isin(train_months)].copy()
        predict = frame[frame["holding_period_id"].eq(holding_period_id)].copy()
        model_bundle = _fit_month_model(
            train,
            feature_columns=feature_columns,
            min_train_observations=min_train_observations,
            min_feature_nonnull=min_feature_nonnull,
            winsorize_lower=winsorize_lower,
            winsorize_upper=winsorize_upper,
            model_params=params,
        )
        if model_bundle is None or predict.empty:
            continue

        month_scores = _score_month(predict, model_bundle)
        scores.append(month_scores)
        month_rows.append(
            {
                "holding_period_id": holding_period_id,
                "train_start": train_months[0],
                "train_end": train_months[-1],
                "train_observations": int(model_bundle["train_observations"]),
                "available_feature_count": int(len(model_bundle["features"])),
                "candidate_count": int(len(month_scores.dropna(subset=[SCORE_COLUMN, LABEL_COLUMN]))),
            }
        )
        model = model_bundle["model"]
        features = list(model_bundle["features"])
        booster = model.booster_
        gain = booster.feature_importance(importance_type="gain")
        split = booster.feature_importance(importance_type="split")
        for feature, importance_gain, importance_split in zip(features, gain, split, strict=False):
            importance_rows.append(
                {
                    "holding_period_id": holding_period_id,
                    "feature": feature,
                    "importance_gain": float(importance_gain),
                    "importance_split": float(importance_split),
                }
            )

    score_frame = pd.concat(scores, ignore_index=True, sort=False) if scores else _empty_scores_frame(frame)
    backtest = run_top_fraction_backtest(score_frame, score_column=SCORE_COLUMN, top_fraction=top_fraction)
    feature_importance = pd.DataFrame(importance_rows)
    model_history = pd.DataFrame(month_rows)
    comparison = build_strategy_comparison(
        backtest,
        financial_backtest=financial_backtest,
        benchmark=benchmark,
    )
    performance = build_lgbm_performance_tables(backtest, comparison)
    quality = build_lgbm_quality_summary(score_frame, backtest, model_history, feature_importance)
    return {
        "scores": score_frame,
        "backtest": backtest,
        "comparison": comparison,
        "feature_importance": feature_importance,
        "model_history": model_history,
        "performance": performance,
        "quality": quality,
    }


def run_lgbm_enhanced_strategy_from_parquet(
    *,
    modeling_panel_path: Path,
    output_dir: Path,
    financial_backtest_path: Path | None = None,
    index_daily_path: Path | None = None,
    benchmark_index_id: str = "000300",
    window_months: int = 36,
    top_fraction: float = 0.2,
    min_train_months: int | None = None,
    min_train_observations: int = 200,
    min_feature_nonnull: float = 0.5,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    table_dir = output_dir / "tables"
    quality_dir = output_dir / "quality"
    metadata_dir = output_dir / "metadata"
    table_dir.mkdir(parents=True, exist_ok=True)
    quality_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    panel = pd.read_parquet(modeling_panel_path)
    financial_backtest = pd.read_parquet(financial_backtest_path) if financial_backtest_path else None
    benchmark = None
    if index_daily_path is not None:
        index_daily = pd.read_parquet(index_daily_path)
        benchmark = build_benchmark_returns_from_index_daily(panel, index_daily, index_id=benchmark_index_id)

    result = run_lgbm_enhanced_strategy_research(
        panel,
        financial_backtest=financial_backtest,
        benchmark=benchmark,
        window_months=window_months,
        top_fraction=top_fraction,
        min_train_months=min_train_months,
        min_train_observations=min_train_observations,
        min_feature_nonnull=min_feature_nonnull,
    )

    result["scores"].to_parquet(output_dir / "lgbm_scores.parquet", index=False)
    result["backtest"].to_parquet(output_dir / "lgbm_backtest_nav.parquet", index=False)
    result["comparison"].to_parquet(output_dir / "comparison_nav.parquet", index=False)
    result["feature_importance"].to_parquet(output_dir / "feature_importance.parquet", index=False)
    result["model_history"].to_parquet(output_dir / "model_history.parquet", index=False)
    result["performance"].to_csv(table_dir / "lgbm_strategy_performance.csv", index=False, encoding="utf-8-sig")
    comparison_performance = build_comparison_performance(result["comparison"])
    comparison_performance.to_csv(table_dir / "strategy_comparison_performance.csv", index=False, encoding="utf-8-sig")
    result["quality"].to_csv(quality_dir / "lgbm_strategy_quality_summary.csv", index=False, encoding="utf-8-sig")

    summary = build_lgbm_summary(result)
    summary.update(
        {
            "modeling_panel_path": str(modeling_panel_path),
            "financial_backtest_path": str(financial_backtest_path) if financial_backtest_path else None,
            "index_daily_path": str(index_daily_path) if index_daily_path else None,
            "output_dir": str(output_dir),
            "window_months": window_months,
            "top_fraction": top_fraction,
            "min_train_months": min_train_months if min_train_months is not None else window_months,
            "min_train_observations": min_train_observations,
            "min_feature_nonnull": min_feature_nonnull,
            "benchmark_index_id": benchmark_index_id,
        }
    )
    (metadata_dir / "lgbm_strategy_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return summary


def run_top_fraction_backtest(
    scores: pd.DataFrame,
    *,
    score_column: str,
    top_fraction: float = 0.2,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    if scores.empty:
        return pd.DataFrame(
            columns=[
                "holding_period_id",
                "signal_date",
                "rebalance_date",
                "next_rebalance_date",
                "candidate_count",
                "selected_symbols",
                "selected_count",
                "portfolio_return",
                "portfolio_nav",
            ]
        )
    for holding_period_id, group in scores.groupby("holding_period_id", sort=True):
        candidates = group.dropna(subset=[score_column, LABEL_COLUMN]).copy()
        if candidates.empty:
            continue
        ordered = candidates.sort_values(score_column, ascending=True).reset_index(drop=True)
        selected_count = max(1, math.ceil(len(ordered) * top_fraction))
        selected = ordered.iloc[-selected_count:]
        rows.append(
            {
                "holding_period_id": holding_period_id,
                "signal_date": selected["signal_date"].iloc[0] if "signal_date" in selected else pd.NaT,
                "rebalance_date": selected["rebalance_date"].iloc[0] if "rebalance_date" in selected else pd.NaT,
                "next_rebalance_date": selected["next_rebalance_date"].iloc[0] if "next_rebalance_date" in selected else pd.NaT,
                "candidate_count": int(len(candidates)),
                "selected_symbols": selected["symbol"].tolist(),
                "selected_count": int(len(selected)),
                "portfolio_return": float(selected[LABEL_COLUMN].mean()),
            }
        )
    result = pd.DataFrame(rows).sort_values("holding_period_id", ignore_index=True)
    if result.empty:
        return result
    result["portfolio_nav"] = (1.0 + result["portfolio_return"].fillna(0.0)).cumprod()
    return result


def build_strategy_comparison(
    lgbm_backtest: pd.DataFrame,
    *,
    financial_backtest: pd.DataFrame | None = None,
    benchmark: pd.DataFrame | None = None,
) -> pd.DataFrame:
    if lgbm_backtest.empty:
        return pd.DataFrame(columns=["holding_period_id"])
    comparison = lgbm_backtest[["holding_period_id", "portfolio_return"]].rename(
        columns={"portfolio_return": "lgbm_return"}
    )
    if financial_backtest is not None and not financial_backtest.empty:
        financial = financial_backtest.copy()
        financial["holding_period_id"] = financial["holding_period_id"].astype(str)
        return_column = "portfolio_return" if "portfolio_return" in financial else "financial_return"
        comparison = comparison.merge(
            financial[["holding_period_id", return_column]].rename(columns={return_column: "financial_return"}),
            on="holding_period_id",
            how="left",
        )
    else:
        comparison["financial_return"] = np.nan
    if benchmark is not None and not benchmark.empty:
        bench = benchmark.copy()
        bench["holding_period_id"] = bench["holding_period_id"].astype(str)
        comparison = comparison.merge(
            bench[["holding_period_id", "benchmark_return"]],
            on="holding_period_id",
            how="left",
        )
    else:
        comparison["benchmark_return"] = np.nan

    comparison["financial_return"] = pd.to_numeric(comparison["financial_return"], errors="coerce")
    comparison["benchmark_return"] = pd.to_numeric(comparison["benchmark_return"], errors="coerce")
    comparison["excess_vs_financial_return"] = comparison["lgbm_return"] - comparison["financial_return"]
    comparison["excess_vs_benchmark_return"] = comparison["lgbm_return"] - comparison["benchmark_return"]
    for return_column, nav_column in [
        ("lgbm_return", "lgbm_nav"),
        ("financial_return", "financial_nav"),
        ("benchmark_return", "benchmark_nav"),
        ("excess_vs_financial_return", "excess_vs_financial_nav"),
        ("excess_vs_benchmark_return", "excess_vs_benchmark_nav"),
    ]:
        comparison[nav_column] = (1.0 + comparison[return_column].fillna(0.0)).cumprod()
    return comparison.sort_values("holding_period_id", ignore_index=True)


def build_benchmark_returns_from_index_daily(
    panel: pd.DataFrame,
    index_daily: pd.DataFrame,
    *,
    index_id: str = "000300",
) -> pd.DataFrame:
    periods = (
        panel[["holding_period_id", "rebalance_date", "next_rebalance_date"]]
        .drop_duplicates()
        .dropna(subset=["holding_period_id", "rebalance_date", "next_rebalance_date"])
        .copy()
    )
    periods["holding_period_id"] = periods["holding_period_id"].astype(str)
    periods["rebalance_date"] = pd.to_datetime(periods["rebalance_date"], errors="coerce")
    periods["next_rebalance_date"] = pd.to_datetime(periods["next_rebalance_date"], errors="coerce")
    index_frame = index_daily.copy()
    index_frame["index_id"] = index_frame["index_id"].astype(str).str.zfill(6)
    index_frame = index_frame[index_frame["index_id"].eq(str(index_id).zfill(6))].copy()
    index_frame["trade_date"] = pd.to_datetime(index_frame["trade_date"], errors="coerce")
    index_frame["return"] = pd.to_numeric(index_frame["return"], errors="coerce")
    index_frame = index_frame.dropna(subset=["trade_date"]).sort_values("trade_date", ignore_index=True)
    rows: list[dict[str, object]] = []
    for row in periods.sort_values("holding_period_id").itertuples(index=False):
        mask = (index_frame["trade_date"] > row.rebalance_date) & (
            index_frame["trade_date"] <= row.next_rebalance_date
        )
        returns = index_frame.loc[mask, "return"].dropna()
        if returns.empty:
            benchmark_return = np.nan
        else:
            benchmark_return = float((1.0 + returns).prod() - 1.0)
        rows.append({"holding_period_id": row.holding_period_id, "benchmark_return": benchmark_return})
    return pd.DataFrame(rows)


def build_lgbm_performance_tables(backtest: pd.DataFrame, comparison: pd.DataFrame) -> pd.DataFrame:
    rows = _performance_rows(backtest["portfolio_return"] if not backtest.empty else pd.Series(dtype="float64"), "lgbm")
    if not comparison.empty:
        rows.extend(_performance_rows(comparison["financial_return"], "financial"))
        rows.extend(_performance_rows(comparison["benchmark_return"], "benchmark"))
        rows.extend(_performance_rows(comparison["excess_vs_financial_return"], "excess_vs_financial"))
        rows.extend(_performance_rows(comparison["excess_vs_benchmark_return"], "excess_vs_benchmark"))
    return pd.DataFrame(rows)


def build_comparison_performance(comparison: pd.DataFrame) -> pd.DataFrame:
    if comparison.empty:
        return pd.DataFrame(columns=["series", "metric", "value"])
    rows: list[dict[str, object]] = []
    for return_column, series_name in [
        ("lgbm_return", "lgbm"),
        ("financial_return", "financial"),
        ("benchmark_return", "benchmark"),
        ("excess_vs_financial_return", "excess_vs_financial"),
        ("excess_vs_benchmark_return", "excess_vs_benchmark"),
    ]:
        rows.extend(_performance_rows(comparison[return_column], series_name))
    return pd.DataFrame(rows)


def build_lgbm_quality_summary(
    scores: pd.DataFrame,
    backtest: pd.DataFrame,
    model_history: pd.DataFrame,
    feature_importance: pd.DataFrame,
) -> pd.DataFrame:
    rows = [
        {"metric": "score_rows", "value": float(len(scores))},
        {"metric": "score_months", "value": float(scores["holding_period_id"].nunique()) if not scores.empty else 0.0},
        {"metric": "backtest_months", "value": float(len(backtest))},
        {"metric": "model_months", "value": float(len(model_history))},
        {
            "metric": "avg_train_observations",
            "value": float(model_history["train_observations"].mean()) if not model_history.empty else 0.0,
        },
        {
            "metric": "avg_available_feature_count",
            "value": float(model_history["available_feature_count"].mean()) if not model_history.empty else 0.0,
        },
        {
            "metric": "feature_importance_rows",
            "value": float(len(feature_importance)),
        },
    ]
    if not backtest.empty:
        rows.extend(
            [
                {"metric": "avg_candidate_count", "value": float(backtest["candidate_count"].mean())},
                {"metric": "avg_selected_count", "value": float(backtest["selected_count"].mean())},
            ]
        )
    return pd.DataFrame(rows)


def build_lgbm_summary(result: dict[str, pd.DataFrame]) -> dict[str, object]:
    performance = result["performance"]
    performance_map = {
        (row["series"], row["metric"]): row["value"]
        for row in performance.to_dict(orient="records")
        if "series" in row and "metric" in row
    }
    return {
        "score_rows": int(len(result["scores"])),
        "backtest_months": int(len(result["backtest"])),
        "comparison_months": int(len(result["comparison"])),
        "model_months": int(len(result["model_history"])),
        "feature_importance_rows": int(len(result["feature_importance"])),
        "lgbm_cumulative_return": performance_map.get(("lgbm", "cumulative_return")),
        "lgbm_annualized_return": performance_map.get(("lgbm", "annualized_return")),
        "lgbm_max_drawdown": performance_map.get(("lgbm", "max_drawdown")),
        "excess_vs_financial_cumulative_return": performance_map.get(
            ("excess_vs_financial", "cumulative_return")
        ),
        "excess_vs_benchmark_cumulative_return": performance_map.get(
            ("excess_vs_benchmark", "cumulative_return")
        ),
    }


def _prepare_panel(panel: pd.DataFrame) -> pd.DataFrame:
    frame = panel.copy()
    frame["holding_period_id"] = frame["holding_period_id"].astype(str)
    frame["symbol"] = frame["symbol"].astype(str).str.zfill(6)
    frame[LABEL_COLUMN] = pd.to_numeric(frame[LABEL_COLUMN], errors="coerce")
    if "is_model_universe" in frame.columns:
        frame = frame[frame["is_model_universe"].fillna(False).astype(bool)].copy()
    frame = frame.dropna(subset=["holding_period_id", "symbol", LABEL_COLUMN])
    frame[RANK_LABEL_COLUMN] = frame.groupby("holding_period_id")[LABEL_COLUMN].rank(pct=True, method="average")
    return frame.sort_values(["holding_period_id", "symbol"], ignore_index=True)


def _fit_month_model(
    train: pd.DataFrame,
    *,
    feature_columns: list[str],
    min_train_observations: int,
    min_feature_nonnull: float,
    winsorize_lower: float,
    winsorize_upper: float,
    model_params: dict[str, Any],
) -> dict[str, object] | None:
    available = []
    for feature in feature_columns:
        if feature not in train.columns:
            continue
        values = pd.to_numeric(train[feature], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if values.notna().mean() >= min_feature_nonnull and values.nunique(dropna=True) > 1:
            available.append(feature)
    if not available:
        return None
    frame = train[[RANK_LABEL_COLUMN, *available]].copy()
    y = pd.to_numeric(frame[RANK_LABEL_COLUMN], errors="coerce")
    X = frame[available].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    keep = y.notna()
    X = X.loc[keep]
    y = y.loc[keep]
    if len(X) < min_train_observations:
        return None
    lower = X.quantile(winsorize_lower)
    upper = X.quantile(winsorize_upper)
    X = X.clip(lower=lower, upper=upper, axis=1)
    medians = X.median()
    X = X.fillna(medians)
    model = lgb.LGBMRegressor(**model_params)
    model.fit(X, y)
    return {
        "model": model,
        "features": available,
        "lower": lower.to_dict(),
        "upper": upper.to_dict(),
        "medians": medians.to_dict(),
        "train_observations": int(len(X)),
    }


def _score_month(predict: pd.DataFrame, model_bundle: dict[str, object]) -> pd.DataFrame:
    features = list(model_bundle["features"])
    X = predict[features].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    lower = pd.Series(model_bundle["lower"])
    upper = pd.Series(model_bundle["upper"])
    medians = pd.Series(model_bundle["medians"])
    X = X.clip(lower=lower, upper=upper, axis=1).fillna(medians)
    result = predict.copy()
    result[SCORE_COLUMN] = model_bundle["model"].predict(X)
    result["lgbm_feature_count"] = len(features)
    return result


def _empty_scores_frame(panel: pd.DataFrame) -> pd.DataFrame:
    columns = list(panel.columns)
    for column in [SCORE_COLUMN, "lgbm_feature_count"]:
        if column not in columns:
            columns.append(column)
    return pd.DataFrame(columns=columns)


def _performance_rows(returns: pd.Series, series_name: str) -> list[dict[str, object]]:
    values = pd.to_numeric(returns, errors="coerce").dropna()
    if values.empty:
        return [
            {"series": series_name, "metric": "months", "value": 0.0},
            {"series": series_name, "metric": "cumulative_return", "value": np.nan},
        ]
    cumulative_return = float((1.0 + values).prod() - 1.0)
    annualized_return = float((1.0 + cumulative_return) ** (12.0 / len(values)) - 1.0)
    annualized_volatility = float(values.std(ddof=0) * math.sqrt(12.0))
    sharpe = annualized_return / annualized_volatility if annualized_volatility > 0 else np.nan
    nav = (1.0 + values).cumprod()
    drawdown = nav / nav.cummax() - 1.0
    return [
        {"series": series_name, "metric": "months", "value": float(len(values))},
        {"series": series_name, "metric": "average_monthly_return", "value": float(values.mean())},
        {"series": series_name, "metric": "cumulative_return", "value": cumulative_return},
        {"series": series_name, "metric": "annualized_return", "value": annualized_return},
        {"series": series_name, "metric": "annualized_volatility", "value": annualized_volatility},
        {"series": series_name, "metric": "sharpe", "value": float(sharpe) if pd.notna(sharpe) else np.nan},
        {"series": series_name, "metric": "max_drawdown", "value": float(drawdown.min())},
        {"series": series_name, "metric": "monthly_win_rate", "value": float(values.gt(0).mean())},
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run GTJA190 + financial LightGBM enhanced rank strategy.")
    parser.add_argument("--modeling-panel-path", type=Path, required=True)
    parser.add_argument("--financial-backtest-path", type=Path, default=None)
    parser.add_argument("--index-daily-path", type=Path, default=None)
    parser.add_argument("--benchmark-index-id", default="000300")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--window-months", type=int, default=36)
    parser.add_argument("--top-fraction", type=float, default=0.2)
    parser.add_argument("--min-train-months", type=int, default=None)
    parser.add_argument("--min-train-observations", type=int, default=200)
    parser.add_argument("--min-feature-nonnull", type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_lgbm_enhanced_strategy_from_parquet(
        modeling_panel_path=args.modeling_panel_path,
        output_dir=args.output_dir,
        financial_backtest_path=args.financial_backtest_path,
        index_daily_path=args.index_daily_path,
        benchmark_index_id=args.benchmark_index_id,
        window_months=args.window_months,
        top_fraction=args.top_fraction,
        min_train_months=args.min_train_months,
        min_train_observations=args.min_train_observations,
        min_feature_nonnull=args.min_feature_nonnull,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
