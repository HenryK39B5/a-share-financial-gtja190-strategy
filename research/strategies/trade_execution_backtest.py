from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from research.strategies.financial_strategy import LABEL_COLUMN


DEFAULT_INITIAL_CAPITAL = 10_000_000.0
DEFAULT_TRANSACTION_COST_RATE = 0.002
DEFAULT_ADV_LIMIT = 0.05
DEFAULT_EXECUTION_DAYS = 5
ROUND_LOT_SIZE = 100.0


@dataclass
class Position:
    shares: float = 0.0
    market_value: float = 0.0
    last_price: float = np.nan


@dataclass
class PendingPlan:
    holding_period_id: str
    rebalance_date: pd.Timestamp
    next_rebalance_date: pd.Timestamp
    start_date: pd.Timestamp
    end_date: pd.Timestamp
    target_weights: dict[str, float]
    target_values: dict[str, float]


def build_target_portfolios(
    scores: pd.DataFrame,
    *,
    strategy_name: str,
    score_column: str,
    top_fraction: float = 0.2,
) -> pd.DataFrame:
    frame = scores.copy()
    frame["holding_period_id"] = frame["holding_period_id"].astype(str)
    frame["symbol"] = frame["symbol"].astype(str).str.zfill(6)
    frame[score_column] = pd.to_numeric(frame[score_column], errors="coerce")
    if LABEL_COLUMN in frame.columns:
        frame[LABEL_COLUMN] = pd.to_numeric(frame[LABEL_COLUMN], errors="coerce")
        frame = frame.dropna(subset=[score_column, LABEL_COLUMN])
    else:
        frame = frame.dropna(subset=[score_column])
    rows: list[pd.DataFrame] = []
    for holding_period_id, group in frame.groupby("holding_period_id", sort=True):
        candidates = group.sort_values(score_column, ascending=False).copy()
        if candidates.empty:
            continue
        selected_count = max(1, math.ceil(len(candidates) * top_fraction))
        selected = candidates.head(selected_count).copy()
        selected["strategy_name"] = strategy_name
        selected["target_weight"] = 1.0 / selected_count
        selected["selection_rank"] = np.arange(1, len(selected) + 1)
        rows.append(
            selected[
                [
                    "strategy_name",
                    "holding_period_id",
                    "signal_date",
                    "rebalance_date",
                    "next_rebalance_date",
                    "symbol",
                    "target_weight",
                    "selection_rank",
                ]
            ]
        )
    if not rows:
        return pd.DataFrame(
            columns=[
                "strategy_name",
                "holding_period_id",
                "signal_date",
                "rebalance_date",
                "next_rebalance_date",
                "symbol",
                "target_weight",
            ]
        )
    result = pd.concat(rows, ignore_index=True, sort=False)
    for column in ["signal_date", "rebalance_date", "next_rebalance_date"]:
        result[column] = pd.to_datetime(result[column], errors="coerce")
    return result.sort_values(["holding_period_id", "selection_rank"], ignore_index=True)


def prepare_daily_market(daily: pd.DataFrame) -> pd.DataFrame:
    frame = daily.copy()
    frame["trade_date"] = pd.to_datetime(frame["trade_date"], errors="coerce")
    frame["symbol"] = frame["symbol"].astype(str).str.zfill(6)
    for column in ["close", "amount", "return_with_dividend"]:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if "return_with_dividend" not in frame.columns:
        frame["return_with_dividend"] = np.nan
    if "is_normal_trade" not in frame.columns:
        frame["is_normal_trade"] = True
    frame["is_normal_trade"] = frame["is_normal_trade"].fillna(False).astype(bool)
    frame = frame.dropna(subset=["trade_date", "symbol"]).sort_values(["symbol", "trade_date"], ignore_index=True)
    amount_for_adv = frame["amount"].where(frame["is_normal_trade"], np.nan)
    frame["adv20_amount"] = (
        amount_for_adv.groupby(frame["symbol"]).rolling(20, min_periods=1).mean().reset_index(level=0, drop=True)
    )
    return frame.sort_values(["trade_date", "symbol"], ignore_index=True)


def run_execution_backtest(
    targets: pd.DataFrame,
    daily: pd.DataFrame,
    *,
    strategy_name: str,
    execution_mode: str,
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    transaction_cost_rate: float = DEFAULT_TRANSACTION_COST_RATE,
    adv_limit: float = DEFAULT_ADV_LIMIT,
    execution_days: int = DEFAULT_EXECUTION_DAYS,
) -> dict[str, pd.DataFrame]:
    if execution_mode not in {"fixed_cost", "liquidity"}:
        raise ValueError(f"Unsupported execution_mode: {execution_mode}")
    target_frame = _prepare_targets(targets, strategy_name=strategy_name)
    market = prepare_daily_market(daily)
    if target_frame.empty:
        empty_nav = pd.DataFrame()
        return {"nav": empty_nav, "holdings": pd.DataFrame(), "orders": pd.DataFrame(), "trades": pd.DataFrame()}

    start_date = target_frame["rebalance_date"].min()
    end_date = target_frame["next_rebalance_date"].max()
    trade_dates = sorted(market.loc[market["trade_date"].between(start_date, end_date), "trade_date"].dropna().unique())
    trade_dates = [pd.Timestamp(date) for date in trade_dates]
    market_by_date = {pd.Timestamp(date): group.set_index("symbol") for date, group in market.groupby("trade_date", sort=True)}
    targets_by_rebalance = {pd.Timestamp(date): group.copy() for date, group in target_frame.groupby("rebalance_date", sort=True)}

    cash = float(initial_capital)
    positions: dict[str, Position] = {}
    pending_plan: PendingPlan | None = None
    nav_rows: list[dict[str, object]] = []
    holding_rows: list[dict[str, object]] = []
    order_rows: list[dict[str, object]] = []
    trade_rows: list[dict[str, object]] = []
    previous_total_asset = float(initial_capital)

    for trade_date in trade_dates:
        day_market = market_by_date.get(trade_date, pd.DataFrame())
        _mark_positions_to_market(positions, day_market)

        if trade_date in targets_by_rebalance:
            group = targets_by_rebalance[trade_date]
            pending_plan = _build_pending_plan(group, trade_dates, trade_date, positions, cash, execution_days)
            if execution_mode == "fixed_cost":
                day_orders, day_trades, cash = _execute_fixed_cost_plan(
                    pending_plan,
                    positions,
                    day_market,
                    cash,
                    transaction_cost_rate,
                    strategy_name,
                    execution_mode,
                    trade_date,
                )
                order_rows.extend(day_orders)
                trade_rows.extend(day_trades)
                pending_plan = None

        turnover_amount = 0.0
        transaction_cost = 0.0
        buy_amount = 0.0
        sell_amount = 0.0
        unfilled_buy_amount = 0.0
        unfilled_sell_amount = 0.0
        if execution_mode == "liquidity" and pending_plan is not None and pending_plan.start_date <= trade_date <= pending_plan.end_date:
            day_orders, day_trades, cash = _execute_liquidity_plan(
                pending_plan,
                positions,
                day_market,
                cash,
                transaction_cost_rate,
                adv_limit,
                strategy_name,
                execution_mode,
                trade_date,
            )
            order_rows.extend(day_orders)
            trade_rows.extend(day_trades)
            if trade_date >= pending_plan.end_date:
                pending_plan = None

        if trade_rows:
            todays_trades = [row for row in trade_rows if row["trade_date"] == trade_date and row["execution_mode"] == execution_mode and row["strategy_name"] == strategy_name]
            turnover_amount = float(sum(row["filled_amount"] for row in todays_trades))
            transaction_cost = float(sum(row["transaction_cost"] for row in todays_trades))
            buy_amount = float(sum(row["filled_amount"] for row in todays_trades if row["side"] == "buy"))
            sell_amount = float(sum(row["filled_amount"] for row in todays_trades if row["side"] == "sell"))
        if order_rows:
            todays_orders = [row for row in order_rows if row["trade_date"] == trade_date and row["execution_mode"] == execution_mode and row["strategy_name"] == strategy_name]
            unfilled_buy_amount = float(sum(row.get("unfilled_buy_amount", 0.0) for row in todays_orders))
            unfilled_sell_amount = float(sum(row.get("unfilled_sell_amount", 0.0) for row in todays_orders))

        gross_position_value = _portfolio_value(positions)
        total_asset_value = cash + gross_position_value
        daily_return = total_asset_value / previous_total_asset - 1.0 if previous_total_asset else 0.0
        previous_total_asset = total_asset_value
        nav_rows.append(
            {
                "trade_date": trade_date,
                "strategy_name": strategy_name,
                "execution_mode": execution_mode,
                "cash": cash,
                "gross_position_value": gross_position_value,
                "total_asset_value": total_asset_value,
                "portfolio_nav": total_asset_value / initial_capital,
                "daily_return": daily_return,
                "turnover_amount": turnover_amount,
                "transaction_cost": transaction_cost,
                "buy_amount": buy_amount,
                "sell_amount": sell_amount,
                "unfilled_buy_amount": unfilled_buy_amount,
                "unfilled_sell_amount": unfilled_sell_amount,
                "cash_weight": cash / total_asset_value if total_asset_value else np.nan,
                "position_count": int(sum(1 for position in positions.values() if position.shares > 0)),
            }
        )
        holding_rows.extend(_holding_rows(positions, pending_plan, strategy_name, execution_mode, trade_date, total_asset_value))

    return {
        "nav": pd.DataFrame(nav_rows),
        "holdings": pd.DataFrame(holding_rows),
        "orders": pd.DataFrame(order_rows),
        "trades": pd.DataFrame(trade_rows),
    }


def run_trade_execution_research(
    *,
    financial_scores: pd.DataFrame,
    lgbm_scores: pd.DataFrame,
    daily: pd.DataFrame,
    top_fraction: float = 0.2,
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    transaction_cost_rate: float = DEFAULT_TRANSACTION_COST_RATE,
    adv_limit: float = DEFAULT_ADV_LIMIT,
    execution_days: int = DEFAULT_EXECUTION_DAYS,
) -> dict[str, pd.DataFrame]:
    strategy_specs = [
        ("financial", financial_scores, "financial_composite_score"),
        ("lgbm", lgbm_scores, "lgbm_score"),
    ]
    nav_frames = []
    holdings_frames = []
    orders_frames = []
    trades_frames = []
    target_frames = []
    for strategy_name, scores, score_column in strategy_specs:
        targets = build_target_portfolios(
            scores,
            strategy_name=strategy_name,
            score_column=score_column,
            top_fraction=top_fraction,
        )
        target_frames.append(targets)
        for execution_mode in ["fixed_cost", "liquidity"]:
            result = run_execution_backtest(
                targets,
                daily,
                strategy_name=strategy_name,
                execution_mode=execution_mode,
                initial_capital=initial_capital,
                transaction_cost_rate=transaction_cost_rate,
                adv_limit=adv_limit,
                execution_days=execution_days,
            )
            nav_frames.append(result["nav"])
            holdings_frames.append(result["holdings"])
            orders_frames.append(result["orders"])
            trades_frames.append(result["trades"])
    nav = pd.concat(nav_frames, ignore_index=True, sort=False) if nav_frames else pd.DataFrame()
    holdings = pd.concat(holdings_frames, ignore_index=True, sort=False) if holdings_frames else pd.DataFrame()
    orders = pd.concat(orders_frames, ignore_index=True, sort=False) if orders_frames else pd.DataFrame()
    trades = pd.concat(trades_frames, ignore_index=True, sort=False) if trades_frames else pd.DataFrame()
    targets = pd.concat(target_frames, ignore_index=True, sort=False) if target_frames else pd.DataFrame()
    performance = build_execution_performance(nav, trades=trades, orders=orders)
    comparison = build_execution_comparison(nav)
    quality = build_execution_quality(nav, holdings, orders, trades)
    return {
        "targets": targets,
        "nav": nav,
        "holdings": holdings,
        "orders": orders,
        "trades": trades,
        "performance": performance,
        "comparison": comparison,
        "quality": quality,
    }


def run_trade_execution_from_parquet(
    *,
    financial_scores_path: Path,
    lgbm_scores_path: Path,
    daily_dir: Path,
    output_dir: Path,
    index_daily_path: Path | None = None,
    top_fraction: float = 0.2,
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    transaction_cost_rate: float = DEFAULT_TRANSACTION_COST_RATE,
    adv_limit: float = DEFAULT_ADV_LIMIT,
    execution_days: int = DEFAULT_EXECUTION_DAYS,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    for subdir in ["nav", "holdings", "trades", "orders", "tables", "quality", "metadata"]:
        (output_dir / subdir).mkdir(parents=True, exist_ok=True)

    financial_scores = pd.read_parquet(financial_scores_path)
    lgbm_scores = pd.read_parquet(lgbm_scores_path)
    daily = _read_daily_dir(daily_dir)
    result = run_trade_execution_research(
        financial_scores=financial_scores,
        lgbm_scores=lgbm_scores,
        daily=daily,
        top_fraction=top_fraction,
        initial_capital=initial_capital,
        transaction_cost_rate=transaction_cost_rate,
        adv_limit=adv_limit,
        execution_days=execution_days,
    )
    if index_daily_path is not None and not result["nav"].empty:
        index_daily = pd.read_parquet(index_daily_path)
        benchmark_nav = build_benchmark_nav(
            index_daily,
            pd.to_datetime(result["nav"]["trade_date"].drop_duplicates().sort_values()),
            initial_capital=initial_capital,
        )
        result["nav"] = pd.concat([result["nav"], benchmark_nav], ignore_index=True, sort=False)
        result["performance"] = build_execution_performance(result["nav"], trades=result["trades"], orders=result["orders"])
        result["comparison"] = build_execution_comparison(result["nav"])
        result["quality"] = build_execution_quality(result["nav"], result["holdings"], result["orders"], result["trades"])
    result["nav"].to_parquet(output_dir / "nav" / "execution_nav.parquet", index=False)
    result["holdings"].to_parquet(output_dir / "holdings" / "daily_holdings.parquet", index=False)
    result["trades"].to_parquet(output_dir / "trades" / "trade_ledger.parquet", index=False)
    result["orders"].to_parquet(output_dir / "orders" / "order_ledger.parquet", index=False)
    result["targets"].to_parquet(output_dir / "targets.parquet", index=False)
    result["performance"].to_csv(output_dir / "tables" / "execution_performance.csv", index=False, encoding="utf-8-sig")
    result["comparison"].to_csv(output_dir / "tables" / "execution_comparison.csv", index=False, encoding="utf-8-sig")
    result["quality"].to_csv(output_dir / "quality" / "execution_quality_summary.csv", index=False, encoding="utf-8-sig")
    summary = build_execution_summary(result)
    summary.update(
        {
            "financial_scores_path": str(financial_scores_path),
            "lgbm_scores_path": str(lgbm_scores_path),
            "daily_dir": str(daily_dir),
            "index_daily_path": str(index_daily_path) if index_daily_path else None,
            "output_dir": str(output_dir),
            "top_fraction": top_fraction,
            "initial_capital": initial_capital,
            "transaction_cost_rate": transaction_cost_rate,
            "adv_limit": adv_limit,
            "execution_days": execution_days,
        }
    )
    (output_dir / "metadata" / "execution_backtest_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return summary


def round_buy_shares(raw_shares: float) -> float:
    if pd.isna(raw_shares) or raw_shares <= 0:
        return 0.0
    return math.floor(raw_shares / ROUND_LOT_SIZE) * ROUND_LOT_SIZE


def round_sell_shares(raw_shares: float, current_shares: float, target_shares: float) -> float:
    if pd.isna(raw_shares) or raw_shares <= 0 or current_shares <= 0:
        return 0.0
    if target_shares <= 1e-9:
        return min(current_shares, raw_shares)
    return min(current_shares, math.floor(raw_shares / ROUND_LOT_SIZE) * ROUND_LOT_SIZE)


def available_trade_cash(cash: float, transaction_cost_rate: float) -> float:
    return max(0.0, cash / (1.0 + transaction_cost_rate))


def build_execution_performance(
    nav: pd.DataFrame,
    *,
    trades: pd.DataFrame | None = None,
    orders: pd.DataFrame | None = None,
) -> pd.DataFrame:
    if nav.empty:
        return pd.DataFrame(columns=["strategy_name", "execution_mode", "metric", "value"])
    rows = []
    for (strategy_name, execution_mode), group in nav.groupby(["strategy_name", "execution_mode"], sort=True):
        daily = group.sort_values("trade_date")
        month_nav = daily.copy()
        month_nav["month"] = pd.to_datetime(month_nav["trade_date"]).dt.to_period("M").astype(str)
        monthly = month_nav.groupby("month", as_index=False).tail(1).copy()
        monthly_return = monthly["portfolio_nav"].pct_change()
        if not monthly.empty:
            monthly_return.iloc[0] = monthly["portfolio_nav"].iloc[0] - 1.0
        values = pd.to_numeric(monthly_return, errors="coerce").fillna(0.0)
        cumulative_return = float(daily["portfolio_nav"].iloc[-1] - 1.0)
        annualized_return = float((1.0 + cumulative_return) ** (252.0 / len(daily)) - 1.0) if len(daily) else np.nan
        annualized_volatility = float(daily["daily_return"].std(ddof=0) * math.sqrt(252.0)) if len(daily) else np.nan
        sharpe = annualized_return / annualized_volatility if annualized_volatility and annualized_volatility > 0 else np.nan
        drawdown = daily["portfolio_nav"] / daily["portfolio_nav"].cummax() - 1.0
        trades_group = _filter_group(trades, strategy_name, execution_mode)
        orders_group = _filter_group(orders, strategy_name, execution_mode)
        metrics = {
            "days": float(len(daily)),
            "months": float(monthly["month"].nunique()),
            "cumulative_return": cumulative_return,
            "annualized_return": annualized_return,
            "annualized_volatility": annualized_volatility,
            "sharpe": float(sharpe) if pd.notna(sharpe) else np.nan,
            "max_drawdown": float(drawdown.min()),
            "monthly_win_rate": float(values.gt(0).mean()) if len(values) else np.nan,
            "total_transaction_cost": float(trades_group["transaction_cost"].sum()) if not trades_group.empty else 0.0,
            "avg_cash_weight": float(daily["cash_weight"].mean()) if "cash_weight" in daily else 0.0,
            "avg_daily_turnover_amount": float(daily["turnover_amount"].mean()) if "turnover_amount" in daily else 0.0,
            "avg_execution_completion_rate": _completion_rate(orders_group),
            "avg_trade_amount_to_adv": float(trades_group["trade_amount_to_adv"].mean()) if not trades_group.empty else 0.0,
            "max_trade_amount_to_adv": float(trades_group["trade_amount_to_adv"].max()) if not trades_group.empty else 0.0,
            "round_lot_blocked_amount": float(orders_group["round_lot_blocked_amount"].sum()) if not orders_group.empty else 0.0,
            "liquidity_blocked_amount": float(orders_group["liquidity_blocked_amount"].sum()) if not orders_group.empty else 0.0,
        }
        for metric, value in metrics.items():
            rows.append(
                {
                    "strategy_name": strategy_name,
                    "execution_mode": execution_mode,
                    "metric": metric,
                    "value": value,
                }
            )
    return pd.DataFrame(rows)


def build_benchmark_nav(
    index_daily: pd.DataFrame,
    execution_dates: pd.Series | pd.Index | list[pd.Timestamp],
    *,
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    index_id: str = "000300",
) -> pd.DataFrame:
    dates = pd.to_datetime(pd.Series(execution_dates), errors="coerce").dropna().drop_duplicates().sort_values()
    frame = index_daily.copy()
    frame["index_id"] = frame["index_id"].astype(str).str.zfill(6)
    frame["trade_date"] = pd.to_datetime(frame["trade_date"], errors="coerce")
    frame["return"] = pd.to_numeric(frame["return"], errors="coerce")
    frame = frame[frame["index_id"].eq(str(index_id).zfill(6))].copy()
    frame = frame.dropna(subset=["trade_date"]).sort_values("trade_date")
    aligned = pd.DataFrame({"trade_date": dates})
    aligned = aligned.merge(frame[["trade_date", "return"]], on="trade_date", how="left")
    aligned["daily_return"] = aligned["return"].fillna(0.0)
    aligned["portfolio_nav"] = (1.0 + aligned["daily_return"]).cumprod()
    aligned["total_asset_value"] = aligned["portfolio_nav"] * initial_capital
    aligned["strategy_name"] = "benchmark_hs300"
    aligned["execution_mode"] = "benchmark"
    aligned["cash"] = 0.0
    aligned["gross_position_value"] = aligned["total_asset_value"]
    aligned["turnover_amount"] = 0.0
    aligned["transaction_cost"] = 0.0
    aligned["buy_amount"] = 0.0
    aligned["sell_amount"] = 0.0
    aligned["unfilled_buy_amount"] = 0.0
    aligned["unfilled_sell_amount"] = 0.0
    aligned["cash_weight"] = 0.0
    aligned["position_count"] = 1
    return aligned[
        [
            "trade_date",
            "strategy_name",
            "execution_mode",
            "cash",
            "gross_position_value",
            "total_asset_value",
            "portfolio_nav",
            "daily_return",
            "turnover_amount",
            "transaction_cost",
            "buy_amount",
            "sell_amount",
            "unfilled_buy_amount",
            "unfilled_sell_amount",
            "cash_weight",
            "position_count",
        ]
    ]


def build_execution_comparison(nav: pd.DataFrame) -> pd.DataFrame:
    if nav.empty:
        return pd.DataFrame()
    terminal = (
        nav.sort_values("trade_date")
        .groupby(["strategy_name", "execution_mode"], as_index=False)
        .tail(1)[["strategy_name", "execution_mode", "portfolio_nav", "total_asset_value"]]
        .copy()
    )
    terminal["cumulative_return"] = terminal["portfolio_nav"] - 1.0
    return terminal.sort_values(["strategy_name", "execution_mode"], ignore_index=True)


def build_execution_quality(
    nav: pd.DataFrame,
    holdings: pd.DataFrame,
    orders: pd.DataFrame,
    trades: pd.DataFrame,
) -> pd.DataFrame:
    rows = [
        {"metric": "nav_rows", "value": float(len(nav))},
        {"metric": "holding_rows", "value": float(len(holdings))},
        {"metric": "order_rows", "value": float(len(orders))},
        {"metric": "trade_rows", "value": float(len(trades))},
        {"metric": "min_cash", "value": float(nav["cash"].min()) if not nav.empty else 0.0},
        {"metric": "negative_position_count", "value": float((holdings["shares"] < -1e-9).sum()) if not holdings.empty else 0.0},
    ]
    if not trades.empty:
        buy_trades = trades[trades["side"].eq("buy") & trades["execution_mode"].eq("liquidity")]
        rows.append({"metric": "liquidity_non_round_lot_buy_count", "value": float(((buy_trades["filled_shares"] % 100).abs() > 1e-9).sum())})
        rows.append({"metric": "adv_violation_count", "value": float((trades["filled_amount"] > trades["adv_cap_amount"].fillna(np.inf) + 1e-6).sum())})
    return pd.DataFrame(rows)


def build_execution_summary(result: dict[str, pd.DataFrame]) -> dict[str, object]:
    nav = result["nav"]
    comparison = result["comparison"]
    return {
        "nav_rows": int(len(nav)),
        "holding_rows": int(len(result["holdings"])),
        "order_rows": int(len(result["orders"])),
        "trade_rows": int(len(result["trades"])),
        "series_count": int(nav[["strategy_name", "execution_mode"]].drop_duplicates().shape[0]) if not nav.empty else 0,
        "terminal_nav": comparison.to_dict(orient="records") if not comparison.empty else [],
    }


def _prepare_targets(targets: pd.DataFrame, *, strategy_name: str) -> pd.DataFrame:
    frame = targets.copy()
    if "strategy_name" not in frame.columns:
        frame["strategy_name"] = strategy_name
    frame = frame[frame["strategy_name"].eq(strategy_name)].copy()
    frame["holding_period_id"] = frame["holding_period_id"].astype(str)
    frame["symbol"] = frame["symbol"].astype(str).str.zfill(6)
    frame["target_weight"] = pd.to_numeric(frame["target_weight"], errors="coerce")
    for column in ["signal_date", "rebalance_date", "next_rebalance_date"]:
        frame[column] = pd.to_datetime(frame[column], errors="coerce")
    return frame.dropna(subset=["rebalance_date", "symbol", "target_weight"]).sort_values(
        ["rebalance_date", "symbol"], ignore_index=True
    )


def _build_pending_plan(
    target_group: pd.DataFrame,
    trade_dates: list[pd.Timestamp],
    trade_date: pd.Timestamp,
    positions: dict[str, Position],
    cash: float,
    execution_days: int,
) -> PendingPlan:
    total_asset = cash + _portfolio_value(positions)
    weights = dict(zip(target_group["symbol"], target_group["target_weight"], strict=False))
    values = {symbol: total_asset * weight for symbol, weight in weights.items()}
    end_index = min(len(trade_dates) - 1, trade_dates.index(trade_date) + execution_days - 1)
    return PendingPlan(
        holding_period_id=str(target_group["holding_period_id"].iloc[0]),
        rebalance_date=trade_date,
        next_rebalance_date=pd.Timestamp(target_group["next_rebalance_date"].iloc[0]),
        start_date=trade_date,
        end_date=trade_dates[end_index],
        target_weights=weights,
        target_values=values,
    )


def _execute_fixed_cost_plan(
    plan: PendingPlan,
    positions: dict[str, Position],
    day_market: pd.DataFrame,
    cash: float,
    transaction_cost_rate: float,
    strategy_name: str,
    execution_mode: str,
    trade_date: pd.Timestamp,
) -> tuple[list[dict[str, object]], list[dict[str, object]], float]:
    symbols = sorted(set(positions) | set(plan.target_values))
    diffs = []
    for symbol in symbols:
        price, normal_trade, adv20 = _market_row(day_market, symbol)
        if not normal_trade or pd.isna(price) or price <= 0:
            continue
        current_value = positions.get(symbol, Position()).market_value
        target_value = plan.target_values.get(symbol, 0.0)
        diff_value = target_value - current_value
        if abs(diff_value) > 1e-9:
            diffs.append((symbol, price, adv20, diff_value))
    sell_diffs = [(symbol, price, adv20, diff) for symbol, price, adv20, diff in diffs if diff < 0]
    buy_diffs = [(symbol, price, adv20, diff) for symbol, price, adv20, diff in diffs if diff > 0]
    orders: list[dict[str, object]] = []
    trades: list[dict[str, object]] = []

    for symbol, price, adv20, diff in sell_diffs:
        current = positions.get(symbol, Position())
        requested_amount = abs(diff)
        sell_amount = min(requested_amount, current.market_value)
        shares = sell_amount / price if price else 0.0
        cash = _apply_trade(positions, symbol, "sell", shares, price, transaction_cost_rate, cash)
        trades.append(_trade_row(strategy_name, execution_mode, trade_date, symbol, "sell", shares, shares, price, sell_amount, sell_amount * transaction_cost_rate, adv20, np.nan, True, "filled"))
        orders.append(_order_row(strategy_name, execution_mode, trade_date, symbol, "sell", shares, shares, sell_amount, 0.0, 0.0, 0.0, adv20, np.nan, True, "filled"))

    total_buy = sum(diff for _, _, _, diff in buy_diffs)
    buy_scale = min(1.0, available_trade_cash(cash, transaction_cost_rate) / total_buy) if total_buy > 0 else 0.0
    for symbol, price, adv20, diff in buy_diffs:
        buy_amount = diff * buy_scale
        shares = buy_amount / price if price else 0.0
        cash = _apply_trade(positions, symbol, "buy", shares, price, transaction_cost_rate, cash)
        unfilled = max(0.0, diff - buy_amount)
        trades.append(_trade_row(strategy_name, execution_mode, trade_date, symbol, "buy", shares, shares, price, buy_amount, buy_amount * transaction_cost_rate, adv20, np.nan, True, "filled"))
        orders.append(_order_row(strategy_name, execution_mode, trade_date, symbol, "buy", shares, shares, buy_amount, unfilled, 0.0, 0.0, adv20, np.nan, True, "filled" if unfilled <= 1e-9 else "cash_scaled"))
    _drop_zero_positions(positions)
    return orders, trades, cash


def _execute_liquidity_plan(
    plan: PendingPlan,
    positions: dict[str, Position],
    day_market: pd.DataFrame,
    cash: float,
    transaction_cost_rate: float,
    adv_limit: float,
    strategy_name: str,
    execution_mode: str,
    trade_date: pd.Timestamp,
) -> tuple[list[dict[str, object]], list[dict[str, object]], float]:
    symbols = sorted(set(positions) | set(plan.target_values))
    orders: list[dict[str, object]] = []
    trades: list[dict[str, object]] = []
    for symbol in symbols:
        price, normal_trade, adv20 = _market_row(day_market, symbol)
        current = positions.get(symbol, Position())
        current_value = current.market_value
        target_value = plan.target_values.get(symbol, 0.0)
        diff_value = target_value - current_value
        if abs(diff_value) <= 1e-9:
            continue
        if not normal_trade or pd.isna(price) or price <= 0:
            side = "buy" if diff_value > 0 else "sell"
            orders.append(_order_row(strategy_name, execution_mode, trade_date, symbol, side, 0.0, 0.0, 0.0, max(diff_value, 0.0), max(-diff_value, 0.0), 0.0, adv20, np.nan, False, "not_tradable"))
            continue
        adv_cap = adv20 * adv_limit if pd.notna(adv20) and adv20 > 0 else np.nan
        if diff_value > 0:
            cash_cap = available_trade_cash(cash, transaction_cost_rate)
            allowed_amount = min(diff_value, cash_cap)
            if pd.notna(adv_cap):
                allowed_amount = min(allowed_amount, adv_cap)
            requested_shares = diff_value / price
            filled_shares = round_buy_shares(allowed_amount / price)
            filled_amount = filled_shares * price
            unfilled_buy = max(0.0, diff_value - filled_amount)
            round_lot_blocked = max(0.0, allowed_amount - filled_amount) if filled_shares <= 0 or filled_amount < allowed_amount else 0.0
            liquidity_blocked = max(0.0, diff_value - adv_cap) if pd.notna(adv_cap) and adv_cap < diff_value else 0.0
            if filled_shares > 0:
                cash = _apply_trade(positions, symbol, "buy", filled_shares, price, transaction_cost_rate, cash)
                trades.append(_trade_row(strategy_name, execution_mode, trade_date, symbol, "buy", requested_shares, filled_shares, price, filled_amount, filled_amount * transaction_cost_rate, adv20, adv_cap, True, "filled"))
            orders.append(_order_row(strategy_name, execution_mode, trade_date, symbol, "buy", requested_shares, filled_shares, filled_amount, unfilled_buy, 0.0, round_lot_blocked, adv20, adv_cap, True, "partial" if unfilled_buy > 1e-9 else "filled", liquidity_blocked))
        else:
            requested_amount = abs(diff_value)
            target_shares = target_value / price if price else 0.0
            raw_shares = min(current.shares, requested_amount / price if price else 0.0)
            if pd.notna(adv_cap):
                raw_shares = min(raw_shares, adv_cap / price)
            filled_shares = round_sell_shares(raw_shares, current.shares, target_shares)
            filled_amount = filled_shares * price
            unfilled_sell = max(0.0, requested_amount - filled_amount)
            liquidity_blocked = max(0.0, requested_amount - adv_cap) if pd.notna(adv_cap) and adv_cap < requested_amount else 0.0
            if filled_shares > 0:
                cash = _apply_trade(positions, symbol, "sell", filled_shares, price, transaction_cost_rate, cash)
                trades.append(_trade_row(strategy_name, execution_mode, trade_date, symbol, "sell", raw_shares, filled_shares, price, filled_amount, filled_amount * transaction_cost_rate, adv20, adv_cap, True, "filled"))
            orders.append(_order_row(strategy_name, execution_mode, trade_date, symbol, "sell", raw_shares, filled_shares, filled_amount, 0.0, unfilled_sell, 0.0, adv20, adv_cap, True, "partial" if unfilled_sell > 1e-9 else "filled", liquidity_blocked))
    _drop_zero_positions(positions)
    return orders, trades, cash


def _mark_positions_to_market(positions: dict[str, Position], day_market: pd.DataFrame) -> None:
    if day_market.empty:
        return
    for symbol, position in list(positions.items()):
        if position.shares <= 0 and position.market_value <= 0:
            continue
        if symbol not in day_market.index:
            continue
        row = day_market.loc[symbol]
        daily_return = pd.to_numeric(row.get("return_with_dividend", np.nan), errors="coerce")
        price = pd.to_numeric(row.get("close", np.nan), errors="coerce")
        if pd.notna(daily_return):
            position.market_value = max(0.0, position.market_value * (1.0 + float(daily_return)))
        elif pd.notna(price) and pd.notna(position.last_price) and position.last_price > 0:
            position.market_value = max(0.0, position.market_value * float(price) / position.last_price)
        if pd.notna(price) and price > 0:
            position.last_price = float(price)


def _apply_trade(
    positions: dict[str, Position],
    symbol: str,
    side: str,
    shares: float,
    price: float,
    transaction_cost_rate: float,
    cash: float,
) -> float:
    if shares <= 0:
        return cash
    position = positions.setdefault(symbol, Position(last_price=price))
    amount = shares * price
    cost = amount * transaction_cost_rate
    if side == "buy":
        position.shares += shares
        position.market_value += amount
        position.last_price = price
        cash -= amount + cost
    else:
        sell_shares = min(shares, position.shares)
        sell_amount = sell_shares * price
        value_reduction = min(position.market_value, sell_amount)
        position.shares -= sell_shares
        position.market_value -= value_reduction
        position.last_price = price
        cash += sell_amount - sell_amount * transaction_cost_rate
    return cash


def _market_row(day_market: pd.DataFrame, symbol: str) -> tuple[float, bool, float]:
    if day_market.empty or symbol not in day_market.index:
        return np.nan, False, np.nan
    row = day_market.loc[symbol]
    price = pd.to_numeric(row.get("close", np.nan), errors="coerce")
    amount = pd.to_numeric(row.get("amount", np.nan), errors="coerce")
    normal_trade = bool(row.get("is_normal_trade", False)) and pd.notna(price) and price > 0 and pd.notna(amount) and amount > 0
    adv20 = pd.to_numeric(row.get("adv20_amount", np.nan), errors="coerce")
    if pd.isna(adv20) or adv20 <= 0:
        adv20 = amount if pd.notna(amount) and amount > 0 else np.nan
    return float(price) if pd.notna(price) else np.nan, normal_trade, float(adv20) if pd.notna(adv20) else np.nan


def _portfolio_value(positions: dict[str, Position]) -> float:
    return float(sum(max(0.0, position.market_value) for position in positions.values()))


def _drop_zero_positions(positions: dict[str, Position]) -> None:
    for symbol in list(positions):
        if positions[symbol].shares <= 1e-9 and positions[symbol].market_value <= 1e-6:
            del positions[symbol]


def _holding_rows(
    positions: dict[str, Position],
    pending_plan: PendingPlan | None,
    strategy_name: str,
    execution_mode: str,
    trade_date: pd.Timestamp,
    total_asset_value: float,
) -> list[dict[str, object]]:
    rows = []
    target_weights = pending_plan.target_weights if pending_plan else {}
    for symbol, position in positions.items():
        if position.shares <= 0 and position.market_value <= 0:
            continue
        rows.append(
            {
                "trade_date": trade_date,
                "strategy_name": strategy_name,
                "execution_mode": execution_mode,
                "symbol": symbol,
                "shares": position.shares,
                "close": position.last_price,
                "market_value": position.market_value,
                "weight": position.market_value / total_asset_value if total_asset_value else np.nan,
                "target_weight": target_weights.get(symbol, np.nan),
                "is_target_member": symbol in target_weights,
            }
        )
    return rows


def _trade_row(
    strategy_name: str,
    execution_mode: str,
    trade_date: pd.Timestamp,
    symbol: str,
    side: str,
    requested_shares: float,
    filled_shares: float,
    price: float,
    filled_amount: float,
    transaction_cost: float,
    adv20_amount: float,
    adv_cap_amount: float,
    normal_trade: bool,
    status: str,
) -> dict[str, object]:
    return {
        "trade_date": trade_date,
        "strategy_name": strategy_name,
        "execution_mode": execution_mode,
        "symbol": symbol,
        "side": side,
        "requested_shares": requested_shares,
        "filled_shares": filled_shares,
        "price": price,
        "filled_amount": filled_amount,
        "transaction_cost": transaction_cost,
        "adv20_amount": adv20_amount,
        "adv_cap_amount": adv_cap_amount,
        "trade_amount_to_adv": filled_amount / adv20_amount if pd.notna(adv20_amount) and adv20_amount > 0 else np.nan,
        "normal_trade": normal_trade,
        "status": status,
    }


def _order_row(
    strategy_name: str,
    execution_mode: str,
    trade_date: pd.Timestamp,
    symbol: str,
    side: str,
    requested_shares: float,
    filled_shares: float,
    filled_amount: float,
    unfilled_buy_amount: float,
    unfilled_sell_amount: float,
    round_lot_blocked_amount: float,
    adv20_amount: float,
    adv_cap_amount: float,
    normal_trade: bool,
    status: str,
    liquidity_blocked_amount: float = 0.0,
) -> dict[str, object]:
    return {
        "trade_date": trade_date,
        "strategy_name": strategy_name,
        "execution_mode": execution_mode,
        "symbol": symbol,
        "side": side,
        "requested_shares": requested_shares,
        "filled_shares": filled_shares,
        "filled_amount": filled_amount,
        "unfilled_buy_amount": unfilled_buy_amount,
        "unfilled_sell_amount": unfilled_sell_amount,
        "round_lot_blocked_amount": round_lot_blocked_amount,
        "liquidity_blocked_amount": liquidity_blocked_amount,
        "adv20_amount": adv20_amount,
        "adv_cap_amount": adv_cap_amount,
        "normal_trade": normal_trade,
        "status": status,
    }


def _filter_group(frame: pd.DataFrame | None, strategy_name: str, execution_mode: str) -> pd.DataFrame:
    if frame is None or frame.empty:
        return pd.DataFrame()
    return frame[frame["strategy_name"].eq(strategy_name) & frame["execution_mode"].eq(execution_mode)].copy()


def _completion_rate(orders: pd.DataFrame) -> float:
    if orders.empty:
        return 1.0
    requested = orders["filled_amount"].fillna(0.0) + orders["unfilled_buy_amount"].fillna(0.0) + orders["unfilled_sell_amount"].fillna(0.0)
    denom = requested.sum()
    if denom <= 0:
        return 1.0
    return float(orders["filled_amount"].sum() / denom)


def _read_daily_dir(daily_dir: Path) -> pd.DataFrame:
    files = sorted(daily_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files under {daily_dir}")
    return pd.concat((pd.read_parquet(file) for file in files), ignore_index=True, sort=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run fixed-cost and liquidity-constrained trade execution backtests.")
    parser.add_argument("--financial-scores-path", type=Path, required=True)
    parser.add_argument("--lgbm-scores-path", type=Path, required=True)
    parser.add_argument("--daily-dir", type=Path, required=True)
    parser.add_argument("--index-daily-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--initial-capital", type=float, default=DEFAULT_INITIAL_CAPITAL)
    parser.add_argument("--transaction-cost-rate", type=float, default=DEFAULT_TRANSACTION_COST_RATE)
    parser.add_argument("--adv-limit", type=float, default=DEFAULT_ADV_LIMIT)
    parser.add_argument("--execution-days", type=int, default=DEFAULT_EXECUTION_DAYS)
    parser.add_argument("--top-fraction", type=float, default=0.2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_trade_execution_from_parquet(
        financial_scores_path=args.financial_scores_path,
        lgbm_scores_path=args.lgbm_scores_path,
        daily_dir=args.daily_dir,
        index_daily_path=args.index_daily_path,
        output_dir=args.output_dir,
        initial_capital=args.initial_capital,
        transaction_cost_rate=args.transaction_cost_rate,
        adv_limit=args.adv_limit,
        execution_days=args.execution_days,
        top_fraction=args.top_fraction,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
