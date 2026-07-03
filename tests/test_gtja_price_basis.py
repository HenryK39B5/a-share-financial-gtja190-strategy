import pandas as pd

from research.factors.gtja_price_basis import (
    PRICE_BASIS_ASOF_BACKWARD_ADJUSTED,
    apply_asof_comparable_prices,
    make_asof_comparable_window,
)


def test_apply_asof_comparable_prices_adds_same_day_comparable_columns():
    daily = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(["2021-01-01", "2021-01-02"]),
            "symbol": ["000001", "000001"],
            "open": [10.0, 12.0],
            "high": [11.0, 13.0],
            "low": [9.0, 11.0],
            "close": [10.0, 12.0],
            "volume": [100.0, 100.0],
            "amount": [1000.0, 1200.0],
        }
    )
    factors = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(["2021-01-01", "2021-01-02"]),
            "symbol": ["000001", "000001"],
            "cum_backward_factor": [2.0, 1.0],
        }
    )

    result = apply_asof_comparable_prices(daily, factors)

    assert result.loc[0, "close_comparable"] == 10.0
    assert result.loc[1, "close_comparable"] == 12.0
    assert result.loc[0, "vwap_comparable"] == 10.0
    assert result.loc[1, "vwap_comparable"] == 12.0
    assert set(result["price_basis"]) == {PRICE_BASIS_ASOF_BACKWARD_ADJUSTED}


def test_make_asof_comparable_window_adjusts_history_to_anchor_trade_date():
    daily = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(["2021-01-01", "2021-01-02"]),
            "symbol": ["000001", "000001"],
            "open": [10.0, 12.0],
            "high": [11.0, 13.0],
            "low": [9.0, 11.0],
            "close": [10.0, 12.0],
            "volume": [100.0, 100.0],
            "amount": [1000.0, 1200.0],
        }
    )
    factors = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(["2021-01-01", "2021-01-02"]),
            "symbol": ["000001", "000001"],
            "cum_backward_factor": [2.0, 1.0],
        }
    )

    result = make_asof_comparable_window(
        daily,
        factors,
        as_of=pd.Timestamp("2021-01-02"),
    )

    assert result.loc[0, "close_comparable"] == 20.0
    assert result.loc[1, "close_comparable"] == 12.0
    assert result.loc[0, "vwap_comparable"] == 20.0
    assert result.loc[1, "vwap_comparable"] == 12.0


def test_apply_asof_comparable_prices_handles_multi_symbol_inputs():
    daily = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(
                ["2021-01-01", "2021-01-02", "2021-01-01", "2021-01-02"]
            ),
            "symbol": ["000001", "000001", "000002", "000002"],
            "open": [10.0, 12.0, 20.0, 21.0],
            "high": [11.0, 13.0, 21.0, 22.0],
            "low": [9.0, 11.0, 19.0, 20.0],
            "close": [10.0, 12.0, 20.0, 21.0],
            "volume": [100.0, 100.0, 200.0, 200.0],
            "amount": [1000.0, 1200.0, 4000.0, 4200.0],
        }
    )
    factors = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(
                ["2021-01-01", "2021-01-02", "2021-01-01", "2021-01-02"]
            ),
            "symbol": ["000001", "000001", "000002", "000002"],
            "cum_backward_factor": [2.0, 1.0, 3.0, 3.0],
        }
    )

    result = apply_asof_comparable_prices(daily, factors)

    assert len(result) == 4
    assert set(result["symbol"]) == {"000001", "000002"}
    assert result["close_comparable"].notna().all()
