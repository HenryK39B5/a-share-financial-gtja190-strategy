from __future__ import annotations

import numpy as np
import pandas as pd


def _sorted(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.sort_values(["symbol", "trade_date"], kind="mergesort")


def _restore_order(original: pd.DataFrame, values: pd.Series) -> pd.Series:
    return values.reindex(original.index)


def _by_symbol(frame: pd.DataFrame, column: str):
    sorted_frame = _sorted(frame)
    return sorted_frame, sorted_frame.groupby("symbol", sort=False)[column]


def xrank(frame: pd.DataFrame, column: str) -> pd.Series:
    values = frame.groupby("trade_date", sort=False)[column].rank(pct=True)
    return values.reindex(frame.index)


def delay(frame: pd.DataFrame, column: str, periods: int = 1) -> pd.Series:
    sorted_frame, grouped = _by_symbol(frame, column)
    values = grouped.shift(periods)
    return _restore_order(frame, values)


def delta(frame: pd.DataFrame, column: str, periods: int = 1) -> pd.Series:
    return pd.to_numeric(frame[column], errors="coerce") - delay(frame, column, periods)


def ts_mean(frame: pd.DataFrame, column: str, window: int) -> pd.Series:
    sorted_frame, grouped = _by_symbol(frame, column)
    values = grouped.rolling(window, min_periods=window).mean().reset_index(level=0, drop=True)
    return _restore_order(frame, values)


def ts_sum(frame: pd.DataFrame, column: str, window: int) -> pd.Series:
    sorted_frame, grouped = _by_symbol(frame, column)
    values = grouped.rolling(window, min_periods=window).sum().reset_index(level=0, drop=True)
    return _restore_order(frame, values)


def ts_prod(frame: pd.DataFrame, column: str, window: int) -> pd.Series:
    sorted_frame, grouped = _by_symbol(frame, column)
    values = grouped.rolling(window, min_periods=window).apply(np.prod, raw=True)
    values = values.reset_index(level=0, drop=True)
    return _restore_order(frame, values)


def ts_cumsum(frame: pd.DataFrame, column: str) -> pd.Series:
    sorted_frame, grouped = _by_symbol(frame, column)
    values = grouped.cumsum()
    return _restore_order(frame, values)


def ts_std(frame: pd.DataFrame, column: str, window: int) -> pd.Series:
    sorted_frame, grouped = _by_symbol(frame, column)
    values = grouped.rolling(window, min_periods=window).std(ddof=0).reset_index(level=0, drop=True)
    return _restore_order(frame, values)


def ts_min(frame: pd.DataFrame, column: str, window: int) -> pd.Series:
    sorted_frame, grouped = _by_symbol(frame, column)
    values = grouped.rolling(window, min_periods=window).min().reset_index(level=0, drop=True)
    return _restore_order(frame, values)


def ts_max(frame: pd.DataFrame, column: str, window: int) -> pd.Series:
    sorted_frame, grouped = _by_symbol(frame, column)
    values = grouped.rolling(window, min_periods=window).max().reset_index(level=0, drop=True)
    return _restore_order(frame, values)


def ts_rank(frame: pd.DataFrame, column: str, window: int) -> pd.Series:
    sorted_frame, grouped = _by_symbol(frame, column)

    def rank_last(values: np.ndarray) -> float:
        last = values[-1]
        less_count = np.sum(values < last)
        equal_count = np.sum(values == last)
        average_rank = less_count + (equal_count + 1.0) / 2.0
        return float(average_rank / len(values))

    values = grouped.rolling(window, min_periods=window).apply(rank_last, raw=True)
    values = values.reset_index(level=0, drop=True)
    return _restore_order(frame, values)


def correlation(frame: pd.DataFrame, left: str, right: str, window: int) -> pd.Series:
    sorted_frame = _sorted(frame)
    parts = []
    for _, group in sorted_frame.groupby("symbol", sort=False):
        values = group[left].rolling(window, min_periods=window).corr(group[right])
        values.index = group.index
        parts.append(values)
    if not parts:
        return pd.Series(dtype="float64", index=frame.index)
    return pd.concat(parts).reindex(frame.index)


def covariance(frame: pd.DataFrame, left: str, right: str, window: int) -> pd.Series:
    sorted_frame = _sorted(frame)
    parts = []
    for _, group in sorted_frame.groupby("symbol", sort=False):
        values = group[left].rolling(window, min_periods=window).cov(group[right])
        values.index = group.index
        parts.append(values)
    if not parts:
        return pd.Series(dtype="float64", index=frame.index)
    return pd.concat(parts).reindex(frame.index)


def decay_linear(frame: pd.DataFrame, column: str, window: int) -> pd.Series:
    sorted_frame, grouped = _by_symbol(frame, column)
    weights = np.arange(1, window + 1, dtype="float64")
    weights = weights / weights.sum()

    def weighted(values: np.ndarray) -> float:
        return float(np.dot(values, weights))

    values = grouped.rolling(window, min_periods=window).apply(weighted, raw=True)
    values = values.reset_index(level=0, drop=True)
    return _restore_order(frame, values)


def highday(frame: pd.DataFrame, column: str, window: int) -> pd.Series:
    sorted_frame, grouped = _by_symbol(frame, column)

    def days_since_high(values: np.ndarray) -> float:
        return float(window - 1 - int(np.nanargmax(values)))

    values = grouped.rolling(window, min_periods=window).apply(days_since_high, raw=True)
    values = values.reset_index(level=0, drop=True)
    return _restore_order(frame, values)


def lowday(frame: pd.DataFrame, column: str, window: int) -> pd.Series:
    sorted_frame, grouped = _by_symbol(frame, column)

    def days_since_low(values: np.ndarray) -> float:
        return float(window - 1 - int(np.nanargmin(values)))

    values = grouped.rolling(window, min_periods=window).apply(days_since_low, raw=True)
    values = values.reset_index(level=0, drop=True)
    return _restore_order(frame, values)


def sma(frame: pd.DataFrame, column: str, window: int, weight: int) -> pd.Series:
    sorted_frame, grouped = _by_symbol(frame, column)

    def recursive(values: pd.Series) -> pd.Series:
        result = []
        previous = np.nan
        for value in values:
            if pd.isna(value):
                current = previous
            elif pd.isna(previous):
                current = float(value)
            else:
                current = (weight * float(value) + (window - weight) * previous) / window
            result.append(current)
            previous = current
        return pd.Series(result, index=values.index)

    values = grouped.transform(recursive)
    return _restore_order(frame, values)


def wma(frame: pd.DataFrame, column: str, window: int) -> pd.Series:
    return decay_linear(frame, column, window)


def regbeta(frame: pd.DataFrame, column: str, window: int) -> pd.Series:
    sorted_frame, grouped = _by_symbol(frame, column)
    x = np.arange(1, window + 1, dtype="float64")
    x_mean = x.mean()
    denominator = float(((x - x_mean) ** 2).sum())

    def slope(values: np.ndarray) -> float:
        y = values.astype("float64")
        y_mean = y.mean()
        return float(((x - x_mean) * (y - y_mean)).sum() / denominator)

    values = grouped.rolling(window, min_periods=window).apply(slope, raw=True)
    values = values.reset_index(level=0, drop=True)
    return _restore_order(frame, values)


def regbeta_xy(frame: pd.DataFrame, y_column: str, x_column: str, window: int) -> pd.Series:
    sorted_frame = _sorted(frame)
    parts = []
    for _, group in sorted_frame.groupby("symbol", sort=False):
        x_values = pd.to_numeric(group[x_column], errors="coerce")
        y_values = pd.to_numeric(group[y_column], errors="coerce")
        cov = y_values.rolling(window, min_periods=window).cov(x_values)
        var = x_values.rolling(window, min_periods=window).var(ddof=1)
        values = cov / var.replace(0, pd.NA)
        values.index = group.index
        parts.append(values)
    if not parts:
        return pd.Series(dtype="float64", index=frame.index)
    return pd.concat(parts).reindex(frame.index)


def sum_if(frame: pd.DataFrame, value_column: str, condition_column: str, window: int) -> pd.Series:
    temp = frame.copy()
    temp["_sum_if_value"] = pd.to_numeric(temp[value_column], errors="coerce").where(
        temp[condition_column].fillna(False), 0.0
    )
    return ts_sum(temp, "_sum_if_value", window)


def count_true(frame: pd.DataFrame, condition_column: str, window: int) -> pd.Series:
    temp = frame.copy()
    temp["_count_true_value"] = temp[condition_column].fillna(False).astype(float)
    return ts_sum(temp, "_count_true_value", window)
