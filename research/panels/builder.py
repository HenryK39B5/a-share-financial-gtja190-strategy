from __future__ import annotations

import pandas as pd

from research.panels.factor_panel import build_monthly_factor_panel
from research.panels.financial import build_monthly_financial_snapshot
from research.panels.monthly import build_monthly_return_panel


def build_research_panels(
    daily: pd.DataFrame,
    financial_snapshot: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    monthly_returns = build_monthly_return_panel(daily)
    month_ends = monthly_returns["month_end"].drop_duplicates().sort_values()
    monthly_financial_snapshot = build_monthly_financial_snapshot(financial_snapshot, month_ends)
    monthly_factor_panel = build_monthly_factor_panel(
        monthly_returns, monthly_financial_snapshot
    )
    return {
        "monthly_returns": monthly_returns,
        "financial_snapshot": financial_snapshot,
        "monthly_financial_snapshot": monthly_financial_snapshot,
        "monthly_factor_panel": monthly_factor_panel,
    }
