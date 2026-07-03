from __future__ import annotations

from collections.abc import Mapping

import pandas as pd


A_SHARE_MARKET_TYPES = {1, 4, 16, 32, 64}
NORMAL_TRADE_STATUS = {1}


def normalize_symbol(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    return text.zfill(6)


def clean_daily_frame(raw: pd.DataFrame) -> pd.DataFrame:
    frame = raw.copy()
    frame["symbol"] = frame["Stkcd"].map(normalize_symbol)
    frame["trade_date"] = pd.to_datetime(frame["Trddt"], errors="coerce")
    frame["market_type"] = pd.to_numeric(frame["Markettype"], errors="coerce").astype("Int64")
    frame = frame[frame["market_type"].isin(A_SHARE_MARKET_TYPES)].copy()

    rename_map = {
        "Opnprc": "open",
        "Hiprc": "high",
        "Loprc": "low",
        "Clsprc": "close",
        "Dnshrtrd": "volume",
        "Dnvaltrd": "amount",
        "Dsmvosd": "float_market_value",
        "Dsmvtll": "total_market_value",
        "Dretwd": "return_with_dividend",
        "Dretnd": "return_without_dividend",
        "Adjprcwd": "adj_close_with_dividend",
        "Adjprcnd": "adj_close_without_dividend",
        "Capchgdt": "capital_change_date",
        "Trdsta": "trade_status",
        "PreClosePrice": "pre_close",
        "ChangeRatio": "change_ratio",
        "LimitDown": "limit_down",
        "LimitUp": "limit_up",
        "LimitStatus": "limit_status",
    }
    frame = frame.rename(columns=rename_map)

    for column in ("float_market_value", "total_market_value"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce") * 1000

    frame["is_a_share"] = True
    frame["is_normal_trade"] = pd.to_numeric(frame["trade_status"], errors="coerce").isin(
        NORMAL_TRADE_STATUS
    )
    frame["capital_change_date"] = pd.to_datetime(frame["capital_change_date"], errors="coerce")

    columns = [
        "trade_date",
        "symbol",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "amount",
        "float_market_value",
        "total_market_value",
        "return_with_dividend",
        "return_without_dividend",
        "adj_close_with_dividend",
        "adj_close_without_dividend",
        "market_type",
        "capital_change_date",
        "trade_status",
        "pre_close",
        "change_ratio",
        "limit_down",
        "limit_up",
        "limit_status",
        "is_a_share",
        "is_normal_trade",
    ]
    return frame[[column for column in columns if column in frame.columns]].sort_values(
        ["trade_date", "symbol"], ignore_index=True
    )


def clean_financial_frame(
    raw: pd.DataFrame,
    *,
    statement_type: str,
    field_map: Mapping[str, str],
) -> pd.DataFrame:
    frame = raw.copy()
    frame = frame[frame["Typrep"].astype(str).str.strip().eq("A")].copy()
    frame["symbol"] = frame["Stkcd"].map(normalize_symbol)
    frame["period_end"] = pd.to_datetime(frame["Accper"], errors="coerce")
    frame["declare_date"] = pd.to_datetime(frame["DeclareDate"], errors="coerce")
    frame["statement_type"] = statement_type

    common_map = {
        "ShortName": "short_name",
        "Typrep": "report_type",
        "IfCorrect": "if_correct",
    }
    frame = frame.rename(columns={**common_map, **dict(field_map)})

    columns = [
        "symbol",
        "short_name",
        "period_end",
        "report_type",
        "if_correct",
        "declare_date",
        "statement_type",
        *field_map.values(),
    ]
    return frame[[column for column in columns if column in frame.columns]].sort_values(
        ["symbol", "period_end"], ignore_index=True
    )


def clean_adjust_factor_frame(raw: pd.DataFrame) -> pd.DataFrame:
    frame = raw.copy()
    frame["symbol"] = frame["Symbol"].map(normalize_symbol)
    frame["trade_date"] = pd.to_datetime(frame["TradingDate"], errors="coerce")
    frame = frame.rename(
        columns={
            "FwardFactor": "forward_factor",
            "BwardFactor": "backward_factor",
            "CumulateFwardFactor": "cum_forward_factor",
            "CumulateBwardFactor": "cum_backward_factor",
        }
    )
    columns = [
        "trade_date",
        "symbol",
        "forward_factor",
        "backward_factor",
        "cum_forward_factor",
        "cum_backward_factor",
    ]
    return frame[columns].sort_values(["trade_date", "symbol"], ignore_index=True)


def clean_index_daily_frame(raw: pd.DataFrame) -> pd.DataFrame:
    frame = raw.copy()
    frame["index_id"] = frame["Indexcd"].map(normalize_symbol)
    frame["trade_date"] = pd.to_datetime(frame["Idxtrd01"], errors="coerce")
    frame = frame.rename(
        columns={
            "Idxtrd02": "open",
            "Idxtrd03": "high",
            "Idxtrd04": "low",
            "Idxtrd05": "close",
            "Idxtrd06": "volume",
            "Idxtrd07": "amount",
            "Idxtrd08": "return",
            "Idxtrd09": "index_name",
        }
    )
    numeric_columns = ["open", "high", "low", "close", "volume", "amount", "return"]
    for column in numeric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["return"] = frame["return"] / 100.0
    columns = [
        "index_id",
        "trade_date",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "amount",
        "return",
        "index_name",
    ]
    return frame[columns].dropna(subset=["index_id", "trade_date"]).sort_values(
        ["index_id", "trade_date"], ignore_index=True
    )


def clean_report_announcement_frame(raw: pd.DataFrame) -> pd.DataFrame:
    frame = raw.copy()
    frame = frame[frame["Reptyp"].astype(str).str.strip().isin({"1", "2", "3", "4"})].copy()
    frame["symbol"] = frame["Stkcd"].map(normalize_symbol)
    frame["period_end"] = pd.to_datetime(frame["Accper"].astype(str).str.replace("-00", "-01"), errors="coerce")
    frame["announce_date"] = pd.to_datetime(
        frame["Annodt"].astype(str).str.replace("-00", "-01"), errors="coerce"
    )
    frame["visible_at"] = _resolve_visible_at(frame["announce_date"], frame["period_end"])
    frame["report_type"] = pd.to_numeric(frame["Reptyp"], errors="coerce").astype("Int64")
    frame["announce_weekday"] = pd.to_numeric(frame["Annowk"], errors="coerce").astype("Int64")
    frame["publication_id"] = pd.to_numeric(frame["Annopub"], errors="coerce").astype("Int64")
    rename_map = {
        "Stknme": "short_name",
        "Profita": "profit_before_adjustment",
        "Profitb": "profit_after_adjustment",
        "Asseta": "equity_per_share_before_adjustment",
        "Assetb": "equity_per_share_after_adjustment",
        "Erana": "eps_before_adjustment",
        "Eranb": "eps_after_adjustment",
    }
    frame = frame.rename(columns=rename_map)
    columns = [
        "symbol",
        "short_name",
        "report_type",
        "period_end",
        "announce_date",
        "visible_at",
        "announce_weekday",
        "publication_id",
        "profit_before_adjustment",
        "profit_after_adjustment",
        "equity_per_share_before_adjustment",
        "equity_per_share_after_adjustment",
        "eps_before_adjustment",
        "eps_after_adjustment",
    ]
    return frame[[column for column in columns if column in frame.columns]].sort_values(
        ["symbol", "period_end"], ignore_index=True
    )


def _resolve_visible_at(announce_date: pd.Series, period_end: pd.Series) -> pd.Series:
    visible = announce_date + pd.offsets.BDay(1)
    fallback = pd.to_datetime(period_end, errors="coerce") + pd.Timedelta(days=60)
    return visible.where(announce_date.notna(), fallback)
