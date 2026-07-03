import pandas as pd
from pandas.testing import assert_frame_equal

from research.cleaning.transforms import (
    clean_adjust_factor_frame,
    clean_daily_frame,
    clean_financial_frame,
    clean_index_daily_frame,
)


def test_clean_daily_frame_normalizes_codes_filters_a_share_and_scales_market_value():
    raw = pd.DataFrame(
        {
            "Stkcd": [1, "000002", "200001"],
            "Trddt": ["2020-01-02", "2020-01-02", "2020-01-02"],
            "Opnprc": [10.0, 20.0, 3.0],
            "Hiprc": [11.0, 21.0, 3.1],
            "Loprc": [9.0, 19.0, 2.9],
            "Clsprc": [10.5, 20.5, 3.0],
            "Dnshrtrd": [100, 200, 300],
            "Dnvaltrd": [1000.0, 2000.0, 3000.0],
            "Dsmvosd": [1.5, 2.5, 3.5],
            "Dsmvtll": [4.5, 5.5, 6.5],
            "Dretwd": [0.01, 0.02, 0.03],
            "Dretnd": [0.011, 0.022, 0.033],
            "Adjprcwd": [12.0, 22.0, 4.0],
            "Adjprcnd": [11.0, 21.0, 3.5],
            "Markettype": [1, 16, 2],
            "Capchgdt": ["2019-01-01", "2019-01-01", "2019-01-01"],
            "Trdsta": [1, 3, 1],
            "Ahshrtrd_D": [None, None, None],
            "Ahvaltrd_D": [None, None, None],
            "PreClosePrice": [10.4, 20.4, 2.9],
            "ChangeRatio": [0.01, 0.02, 0.03],
            "LimitDown": [9.4, 18.4, 2.5],
            "LimitUp": [11.4, 22.4, 3.5],
            "LimitStatus": [0, 1, -1],
        }
    )

    cleaned = clean_daily_frame(raw)

    assert list(cleaned["symbol"]) == ["000001", "000002"]
    assert cleaned["trade_date"].dt.strftime("%Y-%m-%d").tolist() == [
        "2020-01-02",
        "2020-01-02",
    ]
    assert cleaned["float_market_value"].tolist() == [1500.0, 2500.0]
    assert cleaned["total_market_value"].tolist() == [4500.0, 5500.0]
    assert cleaned["is_a_share"].tolist() == [True, True]
    assert cleaned["is_normal_trade"].tolist() == [True, False]


def test_clean_financial_frame_keeps_consolidated_reports_and_renames_common_fields():
    raw = pd.DataFrame(
        {
            "Stkcd": [1, 1],
            "ShortName": ["平安银行", "平安银行"],
            "Accper": ["2020-12-31", "2020-12-31"],
            "Typrep": ["A", "B"],
            "IfCorrect": [0, 0],
            "DeclareDate": [None, None],
            "B002000000": [100.0, 90.0],
            "B001101000": [1000.0, 950.0],
        }
    )

    cleaned = clean_financial_frame(
        raw,
        statement_type="income",
        field_map={
            "B002000000": "net_profit",
            "B001101000": "operating_revenue",
        },
    )

    assert cleaned.shape[0] == 1
    row = cleaned.iloc[0]
    assert row["symbol"] == "000001"
    assert row["period_end"].strftime("%Y-%m-%d") == "2020-12-31"
    assert row["statement_type"] == "income"
    assert row["net_profit"] == 100.0
    assert row["operating_revenue"] == 1000.0


def test_clean_adjust_factor_frame_normalizes_codes_and_dates():
    raw = pd.DataFrame(
        {
            "TradingDate": ["2020-01-02"],
            "Symbol": [1],
            "FwardFactor": [0.9],
            "BwardFactor": [1.1],
            "CumulateFwardFactor": [0.8],
            "CumulateBwardFactor": [1.2],
        }
    )

    cleaned = clean_adjust_factor_frame(raw)

    assert cleaned.to_dict("records") == [
        {
            "trade_date": pd.Timestamp("2020-01-02"),
            "symbol": "000001",
            "forward_factor": 0.9,
            "backward_factor": 1.1,
            "cum_forward_factor": 0.8,
            "cum_backward_factor": 1.2,
        }
    ]


def test_clean_index_daily_frame_standardizes_fields_and_percent_return():
    raw = pd.DataFrame(
        {
            "Indexcd": ["000300"],
            "Idxtrd01": ["2021-01-04"],
            "Idxtrd02": [5212.931],
            "Idxtrd03": [5284.434],
            "Idxtrd04": [5190.937],
            "Idxtrd05": [5267.718],
            "Idxtrd06": [2117113.82],
            "Idxtrd07": [45279617.56],
            "Idxtrd08": [1.0828],
            "Idxtrd09": ["沪深300"],
        }
    )

    cleaned = clean_index_daily_frame(raw)

    expected = pd.DataFrame(
        {
            "index_id": ["000300"],
            "trade_date": [pd.Timestamp("2021-01-04")],
            "open": [5212.931],
            "high": [5284.434],
            "low": [5190.937],
            "close": [5267.718],
            "volume": [2117113.82],
            "amount": [45279617.56],
            "return": [0.010828],
            "index_name": ["沪深300"],
        }
    )
    assert_frame_equal(cleaned, expected)
