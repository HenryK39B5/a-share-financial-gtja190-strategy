from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, Ridge
from sklearn.preprocessing import StandardScaler


LABEL_COLUMN = "next_period_return_total_csmar"
SCORE_COLUMN = "financial_composite_score"
EXCLUDED_FINANCIAL_COLUMNS = {"financial_period_end", "financial_visible_at"}


def run_financial_strategy_research(
    panel: pd.DataFrame,
    *,
    window_months: int = 36,
    top_fraction: float = 0.2,
    min_train_months: int | None = None,
    min_train_observations: int = 200,
    lasso_alpha: float = 0.001,
    ridge_alpha: float = 1.0,
) -> dict[str, pd.DataFrame]:
    frame = _prepare_panel(panel)
    feature_columns = _financial_feature_columns(frame)
    min_train_months = window_months if min_train_months is None else min_train_months
    scores: list[pd.DataFrame] = []
    selection_rows: list[dict[str, object]] = []
    months = sorted(frame["holding_period_id"].dropna().unique().tolist())

    for month_index, holding_period_id in enumerate(months):
        if month_index < min_train_months:
            continue
        train_months = months[max(0, month_index - window_months) : month_index]
        if len(train_months) < min_train_months:
            continue
        train = frame[frame["holding_period_id"].isin(train_months)].copy()
        predict = frame[frame["holding_period_id"].eq(holding_period_id)].copy()
        model = _fit_lasso_ridge_model(
            train,
            feature_columns=feature_columns,
            min_train_observations=min_train_observations,
            lasso_alpha=lasso_alpha,
            ridge_alpha=ridge_alpha,
        )
        if model is None or predict.empty:
            continue
        month_scores = _score_prediction_month(predict, model)
        scores.append(month_scores)
        for feature, coefficient in zip(model["selected_features"], model["ridge_coefficients"], strict=False):
            selection_rows.append(
                {
                    "holding_period_id": holding_period_id,
                    "train_start": train_months[0],
                    "train_end": train_months[-1],
                    "feature": feature,
                    "ridge_coefficient": float(coefficient),
                    "direction": int(np.sign(coefficient)) if coefficient != 0 else 1,
                    "n_obs": int(model["n_obs"]),
                    "selected_feature_count": int(len(model["selected_features"])),
                    "method": "lasso_then_ridge",
                }
            )

    score_frame = pd.concat(scores, ignore_index=True, sort=False) if scores else _empty_scores_frame(frame)
    selection_history = pd.DataFrame(selection_rows)
    backtest = run_top_fraction_backtest(score_frame, top_fraction=top_fraction)
    performance = build_performance_summary(backtest)
    return {
        "scores": score_frame,
        "selection_history": selection_history,
        "backtest": backtest,
        "performance": performance,
    }


def run_financial_strategy_from_parquet(
    *,
    modeling_panel_path: Path,
    output_dir: Path,
    window_months: int = 36,
    top_fraction: float = 0.2,
    min_train_months: int | None = None,
    min_train_observations: int = 200,
    lasso_alpha: float = 0.001,
    ridge_alpha: float = 1.0,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    table_dir = output_dir / "tables"
    quality_dir = output_dir / "quality"
    metadata_dir = output_dir / "metadata"
    table_dir.mkdir(parents=True, exist_ok=True)
    quality_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    panel = pd.read_parquet(modeling_panel_path)
    result = run_financial_strategy_research(
        panel,
        window_months=window_months,
        top_fraction=top_fraction,
        min_train_months=min_train_months,
        min_train_observations=min_train_observations,
        lasso_alpha=lasso_alpha,
        ridge_alpha=ridge_alpha,
    )
    result["selection_history"].to_parquet(output_dir / "factor_selection_history.parquet", index=False)
    result["scores"].to_parquet(output_dir / "financial_scores.parquet", index=False)
    result["backtest"].to_parquet(output_dir / "financial_backtest_nav.parquet", index=False)
    result["performance"].to_csv(table_dir / "financial_strategy_performance.csv", index=False, encoding="utf-8-sig")
    quality = build_financial_strategy_quality(result)
    quality.to_csv(quality_dir / "financial_strategy_quality_summary.csv", index=False, encoding="utf-8-sig")
    summary = build_financial_strategy_summary(result)
    summary.update(
        {
            "modeling_panel_path": str(modeling_panel_path),
            "output_dir": str(output_dir),
            "window_months": window_months,
            "top_fraction": top_fraction,
            "min_train_months": min_train_months if min_train_months is not None else window_months,
            "min_train_observations": min_train_observations,
            "lasso_alpha": lasso_alpha,
            "ridge_alpha": ridge_alpha,
        }
    )
    (metadata_dir / "financial_strategy_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return summary


def run_top_fraction_backtest(scores: pd.DataFrame, *, top_fraction: float = 0.2) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    if scores.empty:
        return pd.DataFrame(columns=["holding_period_id", "selected_symbols", "selected_count", "portfolio_return", "portfolio_nav"])
    for holding_period_id, group in scores.groupby("holding_period_id", sort=True):
        candidates = group.dropna(subset=[SCORE_COLUMN, LABEL_COLUMN]).copy()
        if candidates.empty:
            continue
        ordered = candidates.sort_values(SCORE_COLUMN, ascending=True).reset_index(drop=True)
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


def build_performance_summary(backtest: pd.DataFrame) -> pd.DataFrame:
    if backtest.empty:
        return pd.DataFrame(
            [
                {"metric": "months", "value": 0.0},
                {"metric": "cumulative_return", "value": 0.0},
            ]
        )
    returns = pd.to_numeric(backtest["portfolio_return"], errors="coerce").fillna(0.0)
    cumulative_return = float((1.0 + returns).prod() - 1.0)
    annualized_return = float((1.0 + cumulative_return) ** (12.0 / len(returns)) - 1.0) if len(returns) else 0.0
    annualized_volatility = float(returns.std(ddof=0) * math.sqrt(12.0)) if len(returns) else 0.0
    sharpe = annualized_return / annualized_volatility if annualized_volatility > 0 else np.nan
    nav = (1.0 + returns).cumprod()
    drawdown = nav / nav.cummax() - 1.0
    rows = [
        {"metric": "months", "value": float(len(returns))},
        {"metric": "average_monthly_return", "value": float(returns.mean())},
        {"metric": "cumulative_return", "value": cumulative_return},
        {"metric": "annualized_return", "value": annualized_return},
        {"metric": "annualized_volatility", "value": annualized_volatility},
        {"metric": "sharpe", "value": float(sharpe) if pd.notna(sharpe) else np.nan},
        {"metric": "max_drawdown", "value": float(drawdown.min())},
        {"metric": "monthly_win_rate", "value": float(returns.gt(0).mean())},
        {"metric": "avg_candidate_count", "value": float(backtest["candidate_count"].mean()) if "candidate_count" in backtest else np.nan},
        {"metric": "avg_selected_count", "value": float(backtest["selected_count"].mean()) if "selected_count" in backtest else np.nan},
    ]
    return pd.DataFrame(rows)


def build_financial_strategy_quality(result: dict[str, pd.DataFrame]) -> pd.DataFrame:
    scores = result["scores"]
    selection = result["selection_history"]
    backtest = result["backtest"]
    rows = [
        {"metric": "score_rows", "value": float(len(scores))},
        {"metric": "score_months", "value": float(scores["holding_period_id"].nunique()) if not scores.empty else 0.0},
        {"metric": "selection_rows", "value": float(len(selection))},
        {"metric": "selected_feature_unique_count", "value": float(selection["feature"].nunique()) if not selection.empty else 0.0},
        {"metric": "backtest_months", "value": float(len(backtest))},
    ]
    if not backtest.empty:
        rows.extend(
            [
                {"metric": "candidate_count_min", "value": float(backtest["candidate_count"].min())},
                {"metric": "candidate_count_median", "value": float(backtest["candidate_count"].median())},
                {"metric": "candidate_count_max", "value": float(backtest["candidate_count"].max())},
            ]
        )
    return pd.DataFrame(rows)


def build_financial_strategy_summary(result: dict[str, pd.DataFrame]) -> dict[str, object]:
    performance = result["performance"]
    performance_map = {row["metric"]: row["value"] for row in performance.to_dict(orient="records")}
    return {
        "score_rows": int(len(result["scores"])),
        "selection_rows": int(len(result["selection_history"])),
        "backtest_months": int(len(result["backtest"])),
        "performance": performance.to_dict(orient="records"),
        "cumulative_return": performance_map.get("cumulative_return"),
        "annualized_return": performance_map.get("annualized_return"),
        "max_drawdown": performance_map.get("max_drawdown"),
    }


def _prepare_panel(panel: pd.DataFrame) -> pd.DataFrame:
    frame = panel.copy()
    frame["holding_period_id"] = frame["holding_period_id"].astype(str)
    frame["symbol"] = frame["symbol"].astype(str).str.zfill(6)
    frame[LABEL_COLUMN] = pd.to_numeric(frame[LABEL_COLUMN], errors="coerce")
    if "is_model_universe" in frame.columns:
        frame = frame[frame["is_model_universe"].fillna(False).astype(bool)].copy()
    frame = frame.dropna(subset=["holding_period_id", "symbol", LABEL_COLUMN])
    return frame.sort_values(["holding_period_id", "symbol"], ignore_index=True)


def _financial_feature_columns(panel: pd.DataFrame) -> list[str]:
    return [
        column
        for column in panel.columns
        if column.startswith("financial_") and column not in EXCLUDED_FINANCIAL_COLUMNS
    ]


def _fit_lasso_ridge_model(
    train: pd.DataFrame,
    *,
    feature_columns: list[str],
    min_train_observations: int,
    lasso_alpha: float,
    ridge_alpha: float,
) -> dict[str, object] | None:
    available = [
        feature
        for feature in feature_columns
        if train[feature].notna().mean() >= 0.5 and pd.to_numeric(train[feature], errors="coerce").std(ddof=0) > 0
    ]
    if not available:
        return None
    frame = train[[LABEL_COLUMN, *available]].copy()
    y = pd.to_numeric(frame[LABEL_COLUMN], errors="coerce")
    X = frame[available].apply(pd.to_numeric, errors="coerce")
    keep = y.notna()
    X = X.loc[keep]
    y = y.loc[keep]
    if len(X) < min_train_observations:
        return None
    medians = X.median()
    X = X.fillna(medians)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    lasso = Lasso(alpha=lasso_alpha, max_iter=10000)
    lasso.fit(X_scaled, y)
    selected = [feature for feature, coefficient in zip(available, lasso.coef_, strict=False) if abs(coefficient) > 1e-10]
    if not selected:
        selected = available
    selected_indices = [available.index(feature) for feature in selected]
    ridge = Ridge(alpha=ridge_alpha)
    ridge.fit(X_scaled[:, selected_indices], y)
    return {
        "available_features": available,
        "selected_features": selected,
        "ridge_coefficients": ridge.coef_.tolist(),
        "medians": medians.to_dict(),
        "n_obs": int(len(X)),
    }


def _score_prediction_month(predict: pd.DataFrame, model: dict[str, object]) -> pd.DataFrame:
    selected_features = list(model["selected_features"])
    coefficients = np.asarray(model["ridge_coefficients"], dtype="float64")
    directions = np.where(coefficients < 0, -1.0, 1.0)
    medians = model["medians"]
    result = predict.copy()
    feature_scores = []
    for feature, direction in zip(selected_features, directions, strict=False):
        values = pd.to_numeric(result[feature], errors="coerce").fillna(float(medians.get(feature, 0.0)))
        zscore = _cross_section_zscore(_winsorize(values))
        feature_scores.append(direction * zscore)
    if not feature_scores:
        result[SCORE_COLUMN] = np.nan
    else:
        result[SCORE_COLUMN] = pd.concat(feature_scores, axis=1).mean(axis=1, skipna=True)
    result["selected_financial_feature_count"] = len(selected_features)
    return result


def _winsorize(series: pd.Series, lower: float = 0.01, upper: float = 0.99) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    if values.notna().sum() < 3:
        return values
    return values.clip(values.quantile(lower), values.quantile(upper))


def _cross_section_zscore(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    std = values.std(ddof=0)
    if pd.isna(std) or std == 0:
        return values * 0.0
    return (values - values.mean()) / std


def _empty_scores_frame(panel: pd.DataFrame) -> pd.DataFrame:
    columns = list(panel.columns)
    for column in [SCORE_COLUMN, "selected_financial_feature_count"]:
        if column not in columns:
            columns.append(column)
    return pd.DataFrame(columns=columns)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run pure financial rolling selection and long-only strategy.")
    parser.add_argument("--modeling-panel-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--window-months", type=int, default=36)
    parser.add_argument("--top-fraction", type=float, default=0.2)
    parser.add_argument("--min-train-months", type=int, default=None)
    parser.add_argument("--min-train-observations", type=int, default=200)
    parser.add_argument("--lasso-alpha", type=float, default=0.001)
    parser.add_argument("--ridge-alpha", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_financial_strategy_from_parquet(
        modeling_panel_path=args.modeling_panel_path,
        output_dir=args.output_dir,
        window_months=args.window_months,
        top_fraction=args.top_fraction,
        min_train_months=args.min_train_months,
        min_train_observations=args.min_train_observations,
        lasso_alpha=args.lasso_alpha,
        ridge_alpha=args.ridge_alpha,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
