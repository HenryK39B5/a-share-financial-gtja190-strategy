from __future__ import annotations

import pandas as pd
import pytest

from research.strategies.trade_execution_backtest import (
    build_benchmark_nav,
    build_target_portfolios,
    run_execution_backtest,
)


def _score_panel() -> pd.DataFrame:
    rows = []
    for symbol_index, symbol in enumerate(["000001", "000002", "000003", "000004", "000005"], start=1):
        rows.append(
            {
                "holding_period_id": "2021-01",
                "signal_date": pd.Timestamp("2021-01-04"),
                "rebalance_date": pd.Timestamp("2021-01-05"),
                "next_rebalance_date": pd.Timestamp("2021-01-12"),
                "symbol": symbol,
                "score": float(symbol_index),
                "next_period_return_total_csmar": symbol_index * 0.01,
            }
        )
    return pd.DataFrame(rows)


def _two_month_targets() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "strategy_name": "demo",
                "holding_period_id": "2021-01",
                "signal_date": pd.Timestamp("2021-01-04"),
                "rebalance_date": pd.Timestamp("2021-01-05"),
                "next_rebalance_date": pd.Timestamp("2021-01-08"),
                "symbol": "000001",
                "target_weight": 0.5,
            },
            {
                "strategy_name": "demo",
                "holding_period_id": "2021-01",
                "signal_date": pd.Timestamp("2021-01-04"),
                "rebalance_date": pd.Timestamp("2021-01-05"),
                "next_rebalance_date": pd.Timestamp("2021-01-08"),
                "symbol": "000002",
                "target_weight": 0.5,
            },
            {
                "strategy_name": "demo",
                "holding_period_id": "2021-02",
                "signal_date": pd.Timestamp("2021-01-08"),
                "rebalance_date": pd.Timestamp("2021-01-11"),
                "next_rebalance_date": pd.Timestamp("2021-01-14"),
                "symbol": "000002",
                "target_weight": 0.5,
            },
            {
                "strategy_name": "demo",
                "holding_period_id": "2021-02",
                "signal_date": pd.Timestamp("2021-01-08"),
                "rebalance_date": pd.Timestamp("2021-01-11"),
                "next_rebalance_date": pd.Timestamp("2021-01-14"),
                "symbol": "000003",
                "target_weight": 0.5,
            },
        ]
    )


def _daily_market() -> pd.DataFrame:
    dates = pd.date_range("2021-01-05", "2021-01-14", freq="B")
    rows = []
    base_prices = {"000001": 10.0, "000002": 20.0, "000003": 30.0}
    for date_index, trade_date in enumerate(dates):
        for symbol, base_price in base_prices.items():
            close = base_price + date_index
            rows.append(
                {
                    "trade_date": trade_date,
                    "symbol": symbol,
                    "close": close,
                    "amount": 10_000_000.0,
                    "return_with_dividend": 0.01,
                    "is_normal_trade": True,
                }
            )
    return pd.DataFrame(rows)


def test_build_target_portfolios_selects_top_fraction_equal_weight():
    targets = build_target_portfolios(
        _score_panel(),
        strategy_name="demo",
        score_column="score",
        top_fraction=0.4,
    )

    assert targets["symbol"].tolist() == ["000005", "000004"]
    assert targets["target_weight"].tolist() == pytest.approx([0.5, 0.5])
    assert targets["strategy_name"].unique().tolist() == ["demo"]


def test_fixed_cost_execution_uses_drifted_portfolio_and_charges_costs():
    result = run_execution_backtest(
        _two_month_targets(),
        _daily_market(),
        strategy_name="demo",
        execution_mode="fixed_cost",
        initial_capital=100_000.0,
        transaction_cost_rate=0.002,
    )

    nav = result["nav"]
    trades = result["trades"]

    assert nav["execution_mode"].unique().tolist() == ["fixed_cost"]
    assert trades["transaction_cost"].sum() > 0
    assert nav["cash"].min() >= -1e-6
    assert nav["total_asset_value"].iloc[-1] != pytest.approx(100_000.0)
    assert nav["turnover_amount"].sum() > 0


def test_liquidity_execution_respects_adv_and_round_lot_constraints():
    targets = _two_month_targets().query("holding_period_id == '2021-01'").copy()
    daily = _daily_market()
    daily["amount"] = 25_000.0

    result = run_execution_backtest(
        targets,
        daily,
        strategy_name="demo",
        execution_mode="liquidity",
        initial_capital=100_000.0,
        transaction_cost_rate=0.002,
        adv_limit=0.05,
        execution_days=2,
    )

    nav = result["nav"]
    trades = result["trades"]
    orders = result["orders"]

    buys = trades[trades["side"].eq("buy")]
    assert not buys.empty
    assert (buys["filled_shares"] % 100 == 0).all()
    assert (buys["filled_amount"] <= buys["adv_cap_amount"] + 1e-9).all()
    assert orders["unfilled_buy_amount"].sum() > 0
    assert orders["round_lot_blocked_amount"].sum() > 0
    assert nav["cash"].iloc[-1] > 0


def test_build_benchmark_nav_aligns_hs300_to_execution_dates():
    execution_dates = pd.to_datetime(["2021-01-05", "2021-01-06", "2021-01-07"])
    index_daily = pd.DataFrame(
        {
            "index_id": ["000300", "000300", "000300", "000905"],
            "trade_date": pd.to_datetime(["2021-01-05", "2021-01-06", "2021-01-07", "2021-01-07"]),
            "return": [0.01, -0.02, 0.03, 0.50],
        }
    )

    benchmark = build_benchmark_nav(index_daily, execution_dates, initial_capital=100_000.0)

    assert benchmark["strategy_name"].unique().tolist() == ["benchmark_hs300"]
    assert benchmark["execution_mode"].unique().tolist() == ["benchmark"]
    assert benchmark["portfolio_nav"].tolist() == pytest.approx([1.01, 0.9898, 1.019494])
    assert benchmark["total_asset_value"].iloc[-1] == pytest.approx(101_949.4)
