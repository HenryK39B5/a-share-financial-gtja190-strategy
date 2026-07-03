from __future__ import annotations

from collections.abc import Mapping

import pandas as pd


PRICE_BASIS_RAW = "raw_price"
PRICE_BASIS_ASOF_BACKWARD_ADJUSTED = "asof_anchored_backward_adjusted"
PRICE_COLUMNS = ("open", "high", "low", "close")
COMPARABLE_PRICE_COLUMNS = {column: f"{column}_comparable" for column in PRICE_COLUMNS}
COMPARABLE_PRICE_COLUMNS["vwap"] = "vwap_comparable"


def apply_asof_comparable_prices(
    daily: pd.DataFrame,
    adjust_factor: pd.DataFrame,
) -> pd.DataFrame:
    """Attach same-date comparable columns without changing raw trading fields.

    Same-date comparable columns are identity-scaled because each row is anchored
    to its own trade date. Use make_asof_comparable_window() when a historical
    rolling window must be adjusted to a single signal date anchor.
    """

    frame = _merge_adjust_factor(daily, adjust_factor)
    multiplier = pd.Series(1.0, index=frame.index)
    return _attach_comparable_columns(
        frame,
        multiplier=multiplier,
        anchor_cum_backward_factor=frame["row_cum_backward_factor"],
    )


def make_asof_comparable_window(
    daily: pd.DataFrame,
    adjust_factor: pd.DataFrame,
    *,
    as_of: pd.Timestamp | str,
    symbol: str | None = None,
) -> pd.DataFrame:
    """Adjust all rows in a daily window to the selected as-of date anchor."""

    frame = _merge_adjust_factor(daily, adjust_factor)
    if symbol is not None:
        frame = frame[frame["symbol"].astype(str).str.zfill(6).eq(str(symbol).zfill(6))].copy()
    anchor_date = pd.Timestamp(as_of)
    anchor_factors = frame.loc[
        frame["trade_date"].eq(anchor_date), ["symbol", "row_cum_backward_factor"]
    ].rename(columns={"row_cum_backward_factor": "anchor_cum_backward_factor"})
    if anchor_factors.empty:
        raise ValueError(f"no anchor adjust factor found for as_of={anchor_date.date()}")
    frame = frame.merge(anchor_factors, on="symbol", how="left")
    if frame["anchor_cum_backward_factor"].isna().any():
        missing = sorted(frame.loc[frame["anchor_cum_backward_factor"].isna(), "symbol"].unique())
        raise ValueError(f"missing anchor adjust factor for symbols: {missing[:5]}")
    multiplier = frame["row_cum_backward_factor"] / frame["anchor_cum_backward_factor"]
    return _attach_comparable_columns(
        frame,
        multiplier=multiplier,
        anchor_cum_backward_factor=frame["anchor_cum_backward_factor"],
    )


def use_price_columns(
    frame: pd.DataFrame,
    price_columns: Mapping[str, str],
) -> pd.DataFrame:
    """Return a copy whose canonical OHLC/VWAP fields come from selected columns."""

    result = frame.copy()
    for target, source in price_columns.items():
        if source not in result.columns:
            raise KeyError(f"price source column does not exist: {source}")
        result[target] = pd.to_numeric(result[source], errors="coerce")
    return result


def _merge_adjust_factor(daily: pd.DataFrame, adjust_factor: pd.DataFrame) -> pd.DataFrame:
    frame = daily.copy()
    factors = adjust_factor[["trade_date", "symbol", "cum_backward_factor"]].copy()
    frame["trade_date"] = pd.to_datetime(frame["trade_date"])
    factors["trade_date"] = pd.to_datetime(factors["trade_date"])
    frame["symbol"] = frame["symbol"].astype(str).str.zfill(6)
    factors["symbol"] = factors["symbol"].astype(str).str.zfill(6)
    frame = frame.sort_values(["trade_date", "symbol"], ignore_index=True)
    factors = factors.sort_values(["trade_date", "symbol"], ignore_index=True)
    merged = pd.merge_asof(
        frame,
        factors.rename(columns={"trade_date": "factor_date"}),
        left_on="trade_date",
        right_on="factor_date",
        by="symbol",
        direction="backward",
    )
    merged["row_cum_backward_factor"] = pd.to_numeric(
        merged["cum_backward_factor"], errors="coerce"
    ).fillna(1.0)
    return merged.drop(columns=["factor_date", "cum_backward_factor"]).sort_values(
        ["symbol", "trade_date"],
        ignore_index=True,
    )


def _attach_comparable_columns(
    frame: pd.DataFrame,
    *,
    multiplier: pd.Series,
    anchor_cum_backward_factor: pd.Series,
) -> pd.DataFrame:
    result = frame.copy()
    result["anchor_cum_backward_factor"] = pd.to_numeric(
        anchor_cum_backward_factor, errors="coerce"
    )
    for column in PRICE_COLUMNS:
        result[f"{column}_comparable"] = pd.to_numeric(result[column], errors="coerce") * multiplier
    raw_vwap = pd.to_numeric(result["amount"], errors="coerce") / pd.to_numeric(
        result["volume"], errors="coerce"
    ).replace(0, pd.NA)
    result["vwap_raw"] = raw_vwap
    result["vwap_comparable"] = raw_vwap * multiplier
    result["price_basis"] = PRICE_BASIS_ASOF_BACKWARD_ADJUSTED
    return result
