import pandas as pd
import pandas.testing as pdt

from research.factors.gtja_operators import (
    correlation,
    count_true,
    decay_linear,
    delay,
    delta,
    highday,
    lowday,
    regbeta,
    regbeta_xy,
    sma,
    sum_if,
    ts_cumsum,
    ts_mean,
    ts_prod,
    ts_rank,
    wma,
    xrank,
)


def test_cross_sectional_rank_is_by_trade_date_percentile():
    frame = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(["2021-01-04", "2021-01-04", "2021-01-05"]),
            "symbol": ["000001", "000002", "000001"],
            "value": [1.0, 3.0, 2.0],
        }
    )

    ranked = xrank(frame, "value")

    assert ranked.tolist() == [0.5, 1.0, 1.0]


def test_delay_delta_and_ts_mean_are_symbol_aware():
    frame = pd.DataFrame(
        {
            "symbol": ["000001", "000001", "000001", "000002"],
            "trade_date": pd.to_datetime(["2021-01-01", "2021-01-02", "2021-01-03", "2021-01-01"]),
            "close": [10.0, 12.0, 15.0, 20.0],
        }
    )

    pdt.assert_series_equal(
        delay(frame, "close", 1),
        pd.Series([float("nan"), 10.0, 12.0, float("nan")]),
        check_names=False,
    )
    pdt.assert_series_equal(
        delta(frame, "close", 1),
        pd.Series([float("nan"), 2.0, 3.0, float("nan")]),
        check_names=False,
    )
    pdt.assert_series_equal(
        ts_mean(frame, "close", 2),
        pd.Series([float("nan"), 11.0, 13.5, float("nan")]),
        check_names=False,
    )


def test_ts_rank_correlation_and_decay_linear():
    frame = pd.DataFrame(
        {
            "symbol": ["000001"] * 4,
            "trade_date": pd.date_range("2021-01-01", periods=4),
            "a": [1.0, 2.0, 3.0, 4.0],
            "b": [2.0, 4.0, 6.0, 8.0],
        }
    )

    pdt.assert_series_equal(
        ts_rank(frame, "a", 3),
        pd.Series([float("nan"), float("nan"), 1.0, 1.0]),
        check_names=False,
    )
    pdt.assert_series_equal(
        correlation(frame, "a", "b", 3).round(6),
        pd.Series([float("nan"), float("nan"), 1.0, 1.0]),
        check_names=False,
    )
    pdt.assert_series_equal(
        decay_linear(frame, "a", 3).round(6),
        pd.Series([float("nan"), float("nan"), 2.333333, 3.333333]),
        check_names=False,
    )


def test_ts_rank_uses_average_percentile_rank_for_last_value_ties():
    frame = pd.DataFrame(
        {
            "symbol": ["000001"] * 4,
            "trade_date": pd.date_range("2021-01-01", periods=4),
            "a": [1.0, 2.0, 2.0, 1.0],
        }
    )

    pdt.assert_series_equal(
        ts_rank(frame, "a", 3).round(6),
        pd.Series([float("nan"), float("nan"), 0.833333, 0.333333]),
        check_names=False,
    )


def test_highday_and_lowday_return_days_since_extreme():
    frame = pd.DataFrame(
        {
            "symbol": ["000001"] * 4,
            "trade_date": pd.date_range("2021-01-01", periods=4),
            "high": [1.0, 5.0, 3.0, 4.0],
            "low": [4.0, 3.0, 1.0, 2.0],
        }
    )

    pdt.assert_series_equal(
        highday(frame, "high", 3),
        pd.Series([float("nan"), float("nan"), 1.0, 2.0]),
        check_names=False,
    )
    pdt.assert_series_equal(
        lowday(frame, "low", 3),
        pd.Series([float("nan"), float("nan"), 0.0, 1.0]),
        check_names=False,
    )


def test_sma_wma_and_regbeta_are_symbol_aware():
    frame = pd.DataFrame(
        {
            "symbol": ["000001"] * 5,
            "trade_date": pd.date_range("2021-01-01", periods=5),
            "close": [1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )

    pdt.assert_series_equal(
        sma(frame, "close", 3, 1).round(6),
        pd.Series([1.0, 1.333333, 1.888889, 2.592593, 3.395062]),
        check_names=False,
    )
    pdt.assert_series_equal(
        wma(frame, "close", 3).round(6),
        pd.Series([float("nan"), float("nan"), 2.333333, 3.333333, 4.333333]),
        check_names=False,
    )
    pdt.assert_series_equal(
        regbeta(frame, "close", 3).round(6),
        pd.Series([float("nan"), float("nan"), 1.0, 1.0, 1.0]),
        check_names=False,
    )


def test_sum_if_and_count_true_use_rolling_conditions():
    frame = pd.DataFrame(
        {
            "symbol": ["000001"] * 4,
            "trade_date": pd.date_range("2021-01-01", periods=4),
            "value": [1.0, 2.0, 3.0, 4.0],
            "condition": [True, False, True, True],
        }
    )

    pdt.assert_series_equal(
        sum_if(frame, "value", "condition", 3),
        pd.Series([float("nan"), float("nan"), 4.0, 7.0]),
        check_names=False,
    )
    pdt.assert_series_equal(
        count_true(frame, "condition", 3),
        pd.Series([float("nan"), float("nan"), 2.0, 2.0]),
        check_names=False,
    )


def test_ts_prod_ts_cumsum_and_regbeta_xy_are_symbol_aware():
    frame = pd.DataFrame(
        {
            "symbol": ["000001"] * 4,
            "trade_date": pd.date_range("2021-01-01", periods=4),
            "x": [1.0, 2.0, 3.0, 4.0],
            "y": [3.0, 5.0, 7.0, 9.0],
        }
    )

    pdt.assert_series_equal(
        ts_prod(frame, "x", 3),
        pd.Series([float("nan"), float("nan"), 6.0, 24.0]),
        check_names=False,
    )
    pdt.assert_series_equal(
        ts_cumsum(frame, "x"),
        pd.Series([1.0, 3.0, 6.0, 10.0]),
        check_names=False,
    )
    pdt.assert_series_equal(
        regbeta_xy(frame, "y", "x", 3).round(6),
        pd.Series([float("nan"), float("nan"), 2.0, 2.0]),
        check_names=False,
    )
