from __future__ import annotations

import pandas as pd


def build_monthly_return_panel(daily: pd.DataFrame) -> pd.DataFrame:
    frame = daily.copy()
    frame["trade_date"] = pd.to_datetime(frame["trade_date"], errors="coerce")
    if "is_normal_trade" in frame.columns:
        frame = frame[frame["is_normal_trade"].fillna(False)].copy()
    frame["month_end"] = frame["trade_date"].dt.to_period("M").dt.to_timestamp("M")
    frame = frame.sort_values(["symbol", "trade_date"]).copy()

    aggregated = (
        frame.groupby(["symbol", "month_end"], as_index=False)
        .agg(
            month_end_close=("close", "last"),
            month_amount=("amount", "sum"),
            month_volume=("volume", "sum"),
            month_end_float_market_value=("float_market_value", "last"),
            month_end_total_market_value=("total_market_value", "last"),
            month_end_is_normal_trade=("is_normal_trade", "last"),
            trade_days=("trade_date", "count"),
            month_return=("close", lambda values: float(values.iloc[-1] / values.iloc[0] - 1.0) if len(values) > 1 else 0.0),
        )
    )
    return aggregated.sort_values(["month_end", "symbol"], ignore_index=True)
