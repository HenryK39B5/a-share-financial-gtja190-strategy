from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.panels.io import BALANCE_OUTPUT_COLUMNS, CASHFLOW_OUTPUT_COLUMNS, INCOME_OUTPUT_COLUMNS


DEFAULT_MIN_TOTAL_MARKET_VALUE = 20_000_000_000.0
DEFAULT_MIN_ADV20_AMOUNT = 50_000_000.0
DEFAULT_MIN_TRADE_DAYS_20 = 15


def build_modeling_panel(
    *,
    daily: pd.DataFrame,
    gtja_features: pd.DataFrame,
    financial_statements: pd.DataFrame,
    min_total_market_value: float = DEFAULT_MIN_TOTAL_MARKET_VALUE,
    min_adv20_amount: float = DEFAULT_MIN_ADV20_AMOUNT,
    min_trade_days_20: int = DEFAULT_MIN_TRADE_DAYS_20,
) -> pd.DataFrame:
    panel = _prepare_gtja_features(gtja_features)
    panel = _attach_next_rebalance_date(panel)
    prepared_daily = _prepare_daily_market(daily)
    panel = _attach_total_return_label(panel, prepared_daily)
    panel = _attach_signal_market_features(panel, prepared_daily)
    financial_snapshot = build_financial_snapshot_for_signal_dates(
        financial_statements,
        panel["signal_date"].drop_duplicates().sort_values(),
    )
    panel = panel.merge(financial_snapshot, on=["symbol", "signal_date"], how="left")
    panel = _apply_model_universe_flags(
        panel,
        min_total_market_value=min_total_market_value,
        min_adv20_amount=min_adv20_amount,
        min_trade_days_20=min_trade_days_20,
    )
    return panel.sort_values(["signal_date", "symbol"], ignore_index=True)


def build_modeling_panel_from_parquet(
    *,
    processed_dir: Path,
    gtja_feature_path: Path,
    output_dir: Path,
    min_total_market_value: float = DEFAULT_MIN_TOTAL_MARKET_VALUE,
    min_adv20_amount: float = DEFAULT_MIN_ADV20_AMOUNT,
    min_trade_days_20: int = DEFAULT_MIN_TRADE_DAYS_20,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    daily = _read_parquet_input(processed_dir / "daily_returns_parts")
    gtja_features = pd.read_parquet(gtja_feature_path)
    financial_statements = _build_financial_statement_frame(processed_dir)
    panel = build_modeling_panel(
        daily=daily,
        gtja_features=gtja_features,
        financial_statements=financial_statements,
        min_total_market_value=min_total_market_value,
        min_adv20_amount=min_adv20_amount,
        min_trade_days_20=min_trade_days_20,
    )
    panel.to_parquet(output_dir / "modeling_panel.parquet", index=False)
    quality = build_modeling_panel_quality(panel)
    quality_dir = output_dir / "quality"
    quality_dir.mkdir(parents=True, exist_ok=True)
    quality.to_csv(quality_dir / "modeling_panel_quality_summary.csv", index=False, encoding="utf-8-sig")
    summary = build_modeling_panel_summary(panel)
    metadata_dir = output_dir / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    (metadata_dir / "modeling_panel_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return summary


def build_financial_snapshot_for_signal_dates(
    financial_statements: pd.DataFrame,
    signal_dates: pd.Series | pd.DatetimeIndex,
) -> pd.DataFrame:
    frame = financial_statements.copy()
    frame["period_end"] = pd.to_datetime(frame["period_end"], errors="coerce")
    if "visible_at" not in frame.columns:
        frame["visible_at"] = frame.get("announce_date")
    frame["visible_at"] = pd.to_datetime(frame["visible_at"], errors="coerce")
    frame = _ensure_financial_columns(frame)
    frame = frame.dropna(subset=["symbol", "visible_at"]).copy()
    frame = frame.sort_values(["symbol", "visible_at", "period_end"], ignore_index=True)

    snapshots: list[pd.DataFrame] = []
    for signal_date in pd.to_datetime(signal_dates, errors="coerce").dropna().drop_duplicates().sort_values():
        visible = frame[frame["visible_at"] <= signal_date].copy()
        if visible.empty:
            continue
        latest = visible.groupby("symbol", as_index=False).tail(1).copy()
        latest["signal_date"] = signal_date
        snapshots.append(_financial_feature_frame(latest))
    if not snapshots:
        return pd.DataFrame(columns=["symbol", "signal_date", "financial_period_end", "financial_visible_at"])
    return pd.concat(snapshots, ignore_index=True, sort=False).sort_values(["signal_date", "symbol"], ignore_index=True)


def build_modeling_panel_quality(panel: pd.DataFrame) -> pd.DataFrame:
    alpha_columns = [column for column in panel.columns if column.startswith("Alpha")]
    financial_columns = [column for column in panel.columns if column.startswith("financial_") and column not in {"financial_period_end", "financial_visible_at"}]
    label = pd.to_numeric(panel.get("next_period_return_total_csmar"), errors="coerce")
    monthly_counts = panel.groupby("holding_period_id", dropna=True).size() if "holding_period_id" in panel else pd.Series(dtype="int64")
    financial_visible = pd.to_datetime(panel.get("financial_visible_at"), errors="coerce")
    signal_date = pd.to_datetime(panel.get("signal_date"), errors="coerce")
    visible_mask = financial_visible.notna() & signal_date.notna()
    rebalance_date = pd.to_datetime(panel.get("rebalance_date"), errors="coerce")
    next_rebalance_date = pd.to_datetime(panel.get("next_rebalance_date"), errors="coerce")
    rebalance_mask = rebalance_date.notna() & next_rebalance_date.notna()
    rows = [
        {"metric": "rows", "value": float(len(panel))},
        {"metric": "months", "value": float(panel["holding_period_id"].nunique()) if "holding_period_id" in panel else 0.0},
        {"metric": "symbols", "value": float(panel["symbol"].nunique()) if "symbol" in panel else 0.0},
        {"metric": "gtja_feature_count", "value": float(len(alpha_columns))},
        {"metric": "financial_feature_count", "value": float(len(financial_columns))},
        {"metric": "label_non_null_rate", "value": float(label.notna().mean()) if len(label) else np.nan},
        {"metric": "model_universe_rows", "value": float(_bool_sum(panel["is_model_universe"])) if "is_model_universe" in panel else 0.0},
        {"metric": "monthly_rows_min", "value": float(monthly_counts.min()) if len(monthly_counts) else 0.0},
        {"metric": "monthly_rows_median", "value": float(monthly_counts.median()) if len(monthly_counts) else 0.0},
        {"metric": "monthly_rows_max", "value": float(monthly_counts.max()) if len(monthly_counts) else 0.0},
        {"metric": "label_mean", "value": float(label.mean()) if label.notna().any() else np.nan},
        {"metric": "label_std", "value": float(label.std(ddof=0)) if label.notna().any() else np.nan},
        {"metric": "label_p01", "value": float(label.quantile(0.01)) if label.notna().any() else np.nan},
        {"metric": "label_p50", "value": float(label.quantile(0.50)) if label.notna().any() else np.nan},
        {"metric": "label_p99", "value": float(label.quantile(0.99)) if label.notna().any() else np.nan},
        {"metric": "label_abs_gt_0_5_count", "value": float(label.abs().gt(0.5).sum()) if len(label) else 0.0},
        {"metric": "financial_any_nonnull_rate", "value": float(panel[financial_columns].notna().any(axis=1).mean()) if financial_columns else 0.0},
        {"metric": "financial_visible_at_violation_count", "value": float((visible_mask & (financial_visible > signal_date)).sum())},
        {"metric": "rebalance_order_violation_count", "value": float((rebalance_mask & (next_rebalance_date <= rebalance_date)).sum())},
    ]
    for column in [
        "has_signal_market_row",
        "signal_is_normal_trade",
        "passes_market_value_filter",
        "passes_adv20_filter",
        "passes_trade_days_20_filter",
    ]:
        if column in panel.columns:
            rows.append({"metric": f"{column}_rate", "value": float(panel[column].fillna(False).mean())})
    return pd.DataFrame(rows)


def build_modeling_panel_summary(panel: pd.DataFrame) -> dict[str, object]:
    quality = build_modeling_panel_quality(panel)
    return {
        "rows": int(len(panel)),
        "months": int(panel["holding_period_id"].nunique()) if "holding_period_id" in panel else 0,
        "symbols": int(panel["symbol"].nunique()) if "symbol" in panel else 0,
        "date_min": str(pd.to_datetime(panel["signal_date"]).min().date()) if len(panel) else "",
        "date_max": str(pd.to_datetime(panel["signal_date"]).max().date()) if len(panel) else "",
        "gtja_feature_count": int(len([column for column in panel.columns if column.startswith("Alpha")])),
        "financial_feature_count": int(len([column for column in panel.columns if column.startswith("financial_") and column not in {"financial_period_end", "financial_visible_at"}])),
        "model_universe_rows": int(_bool_sum(panel["is_model_universe"])) if "is_model_universe" in panel else 0,
        "quality": quality.to_dict(orient="records"),
    }


def _prepare_gtja_features(gtja_features: pd.DataFrame) -> pd.DataFrame:
    required = {"holding_period_id", "signal_date", "rebalance_date", "symbol"}
    missing = sorted(required - set(gtja_features.columns))
    if missing:
        raise ValueError(f"gtja feature matrix is missing required columns: {missing}")
    frame = gtja_features.copy()
    frame["signal_date"] = pd.to_datetime(frame["signal_date"], errors="coerce")
    frame["rebalance_date"] = pd.to_datetime(frame["rebalance_date"], errors="coerce")
    frame["symbol"] = frame["symbol"].astype(str).str.zfill(6)
    return frame.dropna(subset=["signal_date", "symbol"]).copy()


def _bool_sum(series: pd.Series) -> int:
    return int(series.map(bool).sum())


def _attach_next_rebalance_date(panel: pd.DataFrame) -> pd.DataFrame:
    period_dates = (
        panel[["holding_period_id", "signal_date", "rebalance_date"]]
        .drop_duplicates("holding_period_id")
        .sort_values("signal_date", ignore_index=True)
    )
    period_dates["next_rebalance_date"] = period_dates["rebalance_date"].shift(-1)
    return panel.merge(period_dates[["holding_period_id", "next_rebalance_date"]], on="holding_period_id", how="left")


def _prepare_daily_market(daily: pd.DataFrame) -> pd.DataFrame:
    frame = daily.copy()
    frame["trade_date"] = pd.to_datetime(frame["trade_date"], errors="coerce")
    frame["symbol"] = frame["symbol"].astype(str).str.zfill(6)
    frame["return_with_dividend"] = pd.to_numeric(frame["return_with_dividend"], errors="coerce").fillna(0.0)
    for column in ["amount", "total_market_value", "float_market_value", "close"]:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if "is_normal_trade" not in frame.columns:
        frame["is_normal_trade"] = True
    frame["is_normal_trade"] = frame["is_normal_trade"].fillna(False).astype(bool)
    frame = frame.dropna(subset=["trade_date", "symbol"]).sort_values(["symbol", "trade_date"], ignore_index=True)
    safe_return = frame["return_with_dividend"].clip(lower=-0.999999999)
    frame["__log_return_total"] = np.log1p(safe_return)
    frame["__cum_log_return_total"] = frame.groupby("symbol")["__log_return_total"].cumsum()
    amount_for_adv = frame["amount"].where(frame["is_normal_trade"], np.nan)
    frame["adv20_amount"] = amount_for_adv.groupby(frame["symbol"]).rolling(20, min_periods=1).mean().reset_index(level=0, drop=True)
    frame["trade_days_20"] = frame["is_normal_trade"].astype(int).groupby(frame["symbol"]).rolling(20, min_periods=1).sum().reset_index(level=0, drop=True)
    return frame


def _attach_total_return_label(panel: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    lookup = daily[["symbol", "trade_date", "__cum_log_return_total"]].copy()
    result = panel.merge(
        lookup.rename(columns={"trade_date": "rebalance_date", "__cum_log_return_total": "__entry_cum_log"}),
        on=["symbol", "rebalance_date"],
        how="left",
    )
    result = result.merge(
        lookup.rename(columns={"trade_date": "next_rebalance_date", "__cum_log_return_total": "__exit_cum_log"}),
        on=["symbol", "next_rebalance_date"],
        how="left",
    )
    diff = result["__exit_cum_log"] - result["__entry_cum_log"]
    result["next_period_return_total_csmar"] = np.expm1(diff)
    invalid = result["next_rebalance_date"].isna() | result["__entry_cum_log"].isna() | result["__exit_cum_log"].isna()
    result.loc[invalid, "next_period_return_total_csmar"] = np.nan
    return result.drop(columns=["__entry_cum_log", "__exit_cum_log"])


def _attach_signal_market_features(panel: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    market = daily[
        [
            "symbol",
            "trade_date",
            "is_normal_trade",
            "amount",
            "total_market_value",
            "float_market_value",
            "close",
            "adv20_amount",
            "trade_days_20",
        ]
    ].rename(
        columns={
            "trade_date": "signal_date",
            "is_normal_trade": "signal_is_normal_trade",
            "amount": "signal_amount",
            "total_market_value": "signal_total_market_value",
            "float_market_value": "signal_float_market_value",
            "close": "signal_close",
        }
    )
    result = panel.merge(market, on=["symbol", "signal_date"], how="left")
    result["has_signal_market_row"] = result["signal_close"].notna()
    return result


def _apply_model_universe_flags(
    panel: pd.DataFrame,
    *,
    min_total_market_value: float,
    min_adv20_amount: float,
    min_trade_days_20: int,
) -> pd.DataFrame:
    result = panel.copy()
    result["passes_market_value_filter"] = result["signal_total_market_value"].fillna(0.0).ge(min_total_market_value)
    result["passes_adv20_filter"] = result["adv20_amount"].fillna(0.0).ge(min_adv20_amount)
    result["passes_trade_days_20_filter"] = result["trade_days_20"].fillna(0.0).ge(min_trade_days_20)
    is_model_universe = (
        result["rebalance_date"].notna()
        & result["next_rebalance_date"].notna()
        & result["next_period_return_total_csmar"].notna()
        & result["has_signal_market_row"].fillna(False)
        & result["signal_is_normal_trade"].fillna(False)
        & result["passes_market_value_filter"]
        & result["passes_adv20_filter"]
        & result["passes_trade_days_20_filter"]
    )
    result["is_model_universe"] = is_model_universe.astype(object)
    return result


def _financial_feature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    result = pd.DataFrame(
        {
            "symbol": frame["symbol"].astype(str).str.zfill(6),
            "signal_date": frame["signal_date"],
            "financial_period_end": frame["period_end"],
            "financial_visible_at": frame["visible_at"],
        }
    )
    result["financial_net_margin"] = _safe_div(frame["net_profit"], frame["operating_revenue"])
    result["financial_cash_flow_to_profit"] = _safe_div(frame["net_operating_cash_flow"], frame["net_profit"])
    result["financial_asset_liability_ratio"] = _safe_div(frame["total_liabilities"], frame["total_assets"])
    result["financial_current_ratio"] = _safe_div(frame["total_current_assets"], frame["total_current_liabilities"])
    result["financial_cash_ratio"] = _safe_div(frame["cash_and_deposits"], frame["total_assets"])
    result["financial_inventory_ratio"] = _safe_div(frame["inventory"], frame["total_assets"])
    result["financial_receivable_ratio"] = _safe_div(frame["accounts_receivable"], frame["total_assets"])
    result["financial_gross_asset_return"] = _safe_div(frame["net_profit"], frame["total_assets"])
    result["financial_equity_multiplier"] = _safe_div(frame["total_assets"], frame["total_equity"])
    result["financial_working_capital_ratio"] = _safe_div(
        frame["total_current_assets"] - frame["total_current_liabilities"], frame["total_assets"]
    )
    result["financial_liquidity_gap_ratio"] = _safe_div(
        frame["cash_and_deposits"] + frame["accounts_receivable"] - frame["total_current_liabilities"],
        frame["total_assets"],
    )
    result["financial_cash_to_liabilities"] = _safe_div(frame["cash_and_deposits"], frame["total_liabilities"])
    result["financial_sales_to_assets"] = _safe_div(frame["operating_revenue"], frame["total_assets"])
    result["financial_operating_cash_to_assets"] = _safe_div(frame["net_operating_cash_flow"], frame["total_assets"])
    result["financial_cash_cover_profit"] = _safe_div(frame["net_operating_cash_flow"], frame["net_profit"])
    result["financial_profit_margin_spread"] = result["financial_net_margin"] - result["financial_cash_flow_to_profit"]
    result["financial_quality_balance"] = (
        result["financial_gross_asset_return"].fillna(0.0)
        + result["financial_cash_flow_to_profit"].fillna(0.0)
        + result["financial_sales_to_assets"].fillna(0.0)
    ) / 3.0
    return result


def _ensure_financial_columns(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    columns = set(INCOME_OUTPUT_COLUMNS + BALANCE_OUTPUT_COLUMNS + CASHFLOW_OUTPUT_COLUMNS)
    for column in columns:
        if column not in result.columns:
            result[column] = pd.NA
    return result


def _safe_div(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    numer = pd.to_numeric(numerator, errors="coerce")
    denom = pd.to_numeric(denominator, errors="coerce")
    return numer / denom.replace(0, pd.NA)


def _build_financial_statement_frame(processed_dir: Path) -> pd.DataFrame:
    announcements = pd.read_parquet(processed_dir / "report_announcement.parquet")
    frames = [
        _select_statement_columns(pd.read_parquet(processed_dir / "income_statement.parquet"), INCOME_OUTPUT_COLUMNS),
        _select_statement_columns(pd.read_parquet(processed_dir / "balance_sheet.parquet"), BALANCE_OUTPUT_COLUMNS),
        _select_statement_columns(pd.read_parquet(processed_dir / "cashflow_direct.parquet"), CASHFLOW_OUTPUT_COLUMNS),
    ]
    merge_keys = ["symbol", "period_end", "report_type"]
    frames = [_normalize_financial_merge_keys(frame) for frame in frames]
    merged = frames[0]
    for frame in frames[1:]:
        merged = merged.merge(frame, on=merge_keys, how="outer")
    ann = announcements[["symbol", "period_end", "report_type", "announce_date", "visible_at"]].copy()
    ann = _normalize_financial_merge_keys(ann)
    ann = ann.drop(columns=["report_type"]).drop_duplicates(["symbol", "period_end"])
    return merged.merge(ann, on=["symbol", "period_end"], how="left")


def _select_statement_columns(frame: pd.DataFrame, wanted_columns: list[str]) -> pd.DataFrame:
    keep = ["symbol", "period_end", "report_type", *[column for column in wanted_columns if column in frame.columns]]
    return frame[keep].copy()


def _normalize_financial_merge_keys(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["symbol"] = result["symbol"].astype(str).str.zfill(6)
    result["period_end"] = pd.to_datetime(result["period_end"], errors="coerce")
    result["report_type"] = result["report_type"].astype(str)
    return result


def _read_parquet_input(path: Path) -> pd.DataFrame:
    if path.is_dir():
        files = sorted(path.glob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"no parquet files found under {path}")
        return pd.concat((pd.read_parquet(file) for file in files), ignore_index=True, sort=False)
    return pd.read_parquet(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build monthly modeling panel from processed data and GTJA features.")
    parser.add_argument("--processed-dir", type=Path, required=True)
    parser.add_argument("--gtja-feature-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-total-market-value", type=float, default=DEFAULT_MIN_TOTAL_MARKET_VALUE)
    parser.add_argument("--min-adv20-amount", type=float, default=DEFAULT_MIN_ADV20_AMOUNT)
    parser.add_argument("--min-trade-days-20", type=int, default=DEFAULT_MIN_TRADE_DAYS_20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = build_modeling_panel_from_parquet(
        processed_dir=args.processed_dir,
        gtja_feature_path=args.gtja_feature_path,
        output_dir=args.output_dir,
        min_total_market_value=args.min_total_market_value,
        min_adv20_amount=args.min_adv20_amount,
        min_trade_days_20=args.min_trade_days_20,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
