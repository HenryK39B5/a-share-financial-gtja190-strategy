from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from research.panels.builder import build_research_panels
from research.panels.financial import align_financial_statements_to_announcements


INCOME_OUTPUT_COLUMNS = [
    "net_profit",
    "operating_revenue",
    "total_profit",
    "total_operating_revenue",
    "total_operating_cost",
    "operating_profit",
    "net_profit_parent",
    "basic_eps",
]

BALANCE_OUTPUT_COLUMNS = [
    "cash_and_deposits",
    "accounts_receivable",
    "inventory",
    "total_current_assets",
    "total_assets",
    "total_current_liabilities",
    "total_liabilities",
    "total_equity",
]

CASHFLOW_OUTPUT_COLUMNS = [
    "cash_received_from_sales",
    "operating_cash_inflow_total",
    "operating_cash_outflow_total",
    "net_operating_cash_flow",
    "net_investing_cash_flow",
    "net_financing_cash_flow",
]

FACTOR_OUTPUT_COLUMNS = [
    "net_margin",
    "cash_flow_to_profit",
    "asset_liability_ratio",
    "current_ratio",
    "cash_ratio",
    "inventory_ratio",
    "receivable_ratio",
    "gross_asset_return",
    "equity_multiplier",
    "working_capital_ratio",
    "liquidity_gap_ratio",
    "cash_to_liabilities",
    "sales_to_assets",
    "operating_cash_to_assets",
    "cash_cover_profit",
    "profit_margin_spread",
    "quality_balance",
]


def build_research_panels_from_parquet(
    *,
    daily_path: Path,
    announcement_path: Path,
    income_path: Path | None = None,
    balance_path: Path | None = None,
    cashflow_path: Path | None = None,
    output_dir: Path,
) -> dict[str, pd.DataFrame]:
    output_dir.mkdir(parents=True, exist_ok=True)
    daily = _read_parquet_input(daily_path)
    announcements = pd.read_parquet(announcement_path)
    financial_snapshot = _build_financial_snapshot_from_files(
        announcements=announcements,
        income_path=income_path,
        balance_path=balance_path,
        cashflow_path=cashflow_path,
    )
    outputs = build_research_panels(daily, financial_snapshot)
    aligned_statements = financial_snapshot
    monthly_snapshot = outputs["monthly_financial_snapshot"]
    outputs["financial_statements"] = aligned_statements
    outputs["monthly_returns"].to_parquet(output_dir / "monthly_returns.parquet", index=False)
    outputs["financial_snapshot"].to_parquet(output_dir / "financial_snapshot.parquet", index=False)
    monthly_snapshot.to_parquet(output_dir / "monthly_financial_snapshot.parquet", index=False)
    outputs["monthly_factor_panel"].to_parquet(
        output_dir / "monthly_factor_panel.parquet", index=False
    )
    aligned_statements.to_parquet(output_dir / "financial_statements.parquet", index=False)
    return outputs


def _read_parquet_input(path: Path) -> pd.DataFrame:
    if path.is_dir():
        frames = [pd.read_parquet(file) for file in sorted(path.glob("*.parquet"))]
        if not frames:
            raise FileNotFoundError(f"no parquet files found in {path}")
        return pd.concat(frames, ignore_index=True, sort=False)
    return pd.read_parquet(path)


def _build_financial_snapshot_from_files(
    *,
    announcements: pd.DataFrame,
    income_path: Path | None,
    balance_path: Path | None,
    cashflow_path: Path | None,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    if income_path is not None:
        frames.append(_select_statement_columns(pd.read_parquet(income_path), INCOME_OUTPUT_COLUMNS))
    if balance_path is not None:
        frames.append(
            _select_statement_columns(pd.read_parquet(balance_path), BALANCE_OUTPUT_COLUMNS)
        )
    if cashflow_path is not None:
        frames.append(
            _select_statement_columns(pd.read_parquet(cashflow_path), CASHFLOW_OUTPUT_COLUMNS)
        )
    if not frames:
        return announcements
    merged = frames[0].copy()
    for frame in frames[1:]:
        merged = merged.merge(frame, on=["symbol", "period_end"], how="outer")
    return align_financial_statements_to_announcements(merged, announcements)


def _select_statement_columns(frame: pd.DataFrame, wanted_columns: list[str]) -> pd.DataFrame:
    keep = ["symbol", "period_end", *[column for column in wanted_columns if column in frame.columns]]
    return frame[keep].copy()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build monthly research panels from parquet.")
    parser.add_argument("--daily-path", type=Path, required=True)
    parser.add_argument("--announcement-path", type=Path, required=True)
    parser.add_argument("--income-path", type=Path, default=None)
    parser.add_argument("--balance-path", type=Path, default=None)
    parser.add_argument("--cashflow-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs = build_research_panels_from_parquet(
        daily_path=args.daily_path,
        announcement_path=args.announcement_path,
        income_path=args.income_path,
        balance_path=args.balance_path,
        cashflow_path=args.cashflow_path,
        output_dir=args.output_dir,
    )
    print(outputs["monthly_factor_panel"].head().to_string())


if __name__ == "__main__":
    main()
