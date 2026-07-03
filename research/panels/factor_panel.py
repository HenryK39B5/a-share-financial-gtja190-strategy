from __future__ import annotations

import numpy as np
import pandas as pd


def build_monthly_factor_panel(
    monthly_returns: pd.DataFrame,
    financial_snapshot: pd.DataFrame,
) -> pd.DataFrame:
    returns = monthly_returns.copy()
    returns = returns.sort_values(["symbol", "month_end"], ignore_index=True)
    returns["next_month_return"] = returns.groupby("symbol")["month_return"].shift(-1)
    financial = financial_snapshot.copy()
    merged = returns.merge(financial, on=["symbol", "month_end"], how="left")

    merged["net_margin"] = _safe_div(merged["net_profit"], merged["operating_revenue"])
    merged["cash_flow_to_profit"] = _safe_div(merged["net_operating_cash_flow"], merged["net_profit"])
    merged["asset_liability_ratio"] = _safe_div(merged["total_liabilities"], merged["total_assets"])
    merged["current_ratio"] = _safe_div(merged["total_current_assets"], merged["total_current_liabilities"])
    merged["cash_ratio"] = _safe_div(merged["cash_and_deposits"], merged["total_assets"])
    merged["inventory_ratio"] = _safe_div(merged["inventory"], merged["total_assets"])
    merged["receivable_ratio"] = _safe_div(merged["accounts_receivable"], merged["total_assets"])
    merged["gross_asset_return"] = _safe_div(merged["net_profit"], merged["total_assets"])
    merged["equity_multiplier"] = _safe_div(merged["total_assets"], merged.get("total_equity"))
    merged["working_capital_ratio"] = _safe_div(
        merged["total_current_assets"] - merged["total_current_liabilities"], merged["total_assets"]
    )
    merged["liquidity_gap_ratio"] = _safe_div(
        merged["cash_and_deposits"] + merged["accounts_receivable"] - merged["total_current_liabilities"],
        merged["total_assets"],
    )
    merged["cash_to_liabilities"] = _safe_div(merged["cash_and_deposits"], merged["total_liabilities"])
    merged["sales_to_assets"] = _safe_div(merged["operating_revenue"], merged["total_assets"])
    merged["operating_cash_to_assets"] = _safe_div(merged["net_operating_cash_flow"], merged["total_assets"])
    merged["cash_cover_profit"] = _safe_div(merged["net_operating_cash_flow"], merged["net_profit"])
    merged["profit_margin_spread"] = merged["net_margin"] - merged["cash_flow_to_profit"]
    merged["quality_balance"] = (
        merged["gross_asset_return"].fillna(0.0)
        + merged["cash_flow_to_profit"].fillna(0.0)
        + merged["sales_to_assets"].fillna(0.0)
    ) / 3.0
    return merged.sort_values(["month_end", "symbol"], ignore_index=True)


def _safe_div(numerator: pd.Series, denominator: pd.Series | None) -> pd.Series:
    if denominator is None:
        return pd.Series(np.nan, index=numerator.index, dtype="float64")
    denom = pd.to_numeric(denominator, errors="coerce")
    numer = pd.to_numeric(numerator, errors="coerce")
    return numer / denom.replace(0, pd.NA)
