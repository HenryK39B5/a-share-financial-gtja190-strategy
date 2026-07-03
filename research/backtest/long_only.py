from __future__ import annotations

import math

import pandas as pd


def run_monthly_top_quantile_backtest(
    panel: pd.DataFrame,
    *,
    score_column: str,
    top_fraction: float = 0.2,
) -> pd.DataFrame:
    frame = panel.copy()
    results = []
    for month_end, group in frame.groupby("month_end"):
        group = group.dropna(subset=[score_column, "next_month_return"]).copy()
        if group.empty:
            continue
        ordered = group.sort_values(score_column, ascending=True).reset_index(drop=True)
        selected_count = max(1, math.ceil(len(ordered) * top_fraction))
        selected = ordered.iloc[-selected_count:]
        portfolio_return = float(selected["next_month_return"].mean())
        results.append(
            {
                "month_end": month_end,
                "selected_symbols": selected["symbol"].tolist(),
                "selected_count": int(len(selected)),
                "portfolio_return": portfolio_return,
            }
        )
    result = pd.DataFrame(results).sort_values("month_end", ignore_index=True)
    if result.empty:
        return result
    result["portfolio_nav"] = (1.0 + result["portfolio_return"].fillna(0.0)).cumprod()
    return result
