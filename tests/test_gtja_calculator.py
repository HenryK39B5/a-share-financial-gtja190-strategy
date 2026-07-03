import pandas as pd

from research.factors.gtja_calculator import (
    build_gtja190_candidate_registry,
    build_research_factor_registry,
    build_smoke_factor_registry,
    compute_factors_long,
    prepare_gtja_daily_inputs,
)


def test_prepare_gtja_daily_inputs_adds_vwap_and_benchmark_columns():
    daily = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(["2021-01-04"]),
            "symbol": ["000001"],
            "open": [10.0],
            "high": [11.0],
            "low": [9.0],
            "close": [10.5],
            "volume": [100.0],
            "amount": [1050.0],
            "return_without_dividend": [0.05],
        }
    )
    index_daily = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(["2021-01-04"]),
            "index_id": ["000300"],
            "open": [5000.0],
            "close": [5100.0],
        }
    )

    prepared = prepare_gtja_daily_inputs(daily, index_daily)

    assert prepared.loc[0, "vwap"] == 10.5
    assert prepared.loc[0, "ret"] == 0.05
    assert prepared.loc[0, "benchmark_index_open"] == 5000.0
    assert prepared.loc[0, "benchmark_index_close"] == 5100.0


def test_prepare_gtja_daily_inputs_adds_directional_movement_fields():
    daily = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(["2021-01-04", "2021-01-05"]),
            "symbol": ["000001", "000001"],
            "open": [10.0, 12.0],
            "high": [11.0, 14.0],
            "low": [9.0, 11.0],
            "close": [10.5, 13.0],
            "volume": [100.0, 120.0],
            "amount": [1050.0, 1560.0],
            "return_without_dividend": [0.05, 0.238095],
        }
    )

    prepared = prepare_gtja_daily_inputs(daily)

    assert prepared.loc[1, "dtm"] == 2.0
    assert prepared.loc[1, "dbm"] == 0.0
    assert prepared.loc[1, "hd"] == 3.0
    assert prepared.loc[1, "ld"] == -2.0
    assert prepared.loc[1, "tr"] == 3.5


def test_prepare_gtja_daily_inputs_can_use_comparable_price_columns():
    daily = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(["2021-01-04"]),
            "symbol": ["000001"],
            "open": [10.0],
            "high": [11.0],
            "low": [9.0],
            "close": [10.5],
            "volume": [100.0],
            "amount": [1050.0],
            "return_without_dividend": [0.05],
            "open_comparable": [20.0],
            "high_comparable": [22.0],
            "low_comparable": [18.0],
            "close_comparable": [21.0],
            "vwap_comparable": [21.0],
        }
    )

    prepared = prepare_gtja_daily_inputs(
        daily,
        price_columns={
            "open": "open_comparable",
            "high": "high_comparable",
            "low": "low_comparable",
            "close": "close_comparable",
            "vwap": "vwap_comparable",
        },
    )

    assert prepared.loc[0, "open"] == 20.0
    assert prepared.loc[0, "close"] == 21.0
    assert prepared.loc[0, "vwap"] == 21.0
    assert prepared.loc[0, "raw_close"] == 10.5


def test_compute_factors_long_returns_minimal_long_schema():
    daily = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(["2021-01-04", "2021-01-05", "2021-01-04", "2021-01-05"]),
            "symbol": ["000001", "000001", "000002", "000002"],
            "open": [10.0, 11.0, 20.0, 18.0],
            "high": [11.0, 12.0, 21.0, 19.0],
            "low": [9.0, 10.0, 19.0, 17.0],
            "close": [10.5, 11.5, 19.5, 18.5],
            "volume": [100.0, 120.0, 200.0, 220.0],
            "amount": [1050.0, 1380.0, 3900.0, 4070.0],
            "return_without_dividend": [0.05, 0.095238, -0.025, -0.051282],
        }
    )
    prepared = prepare_gtja_daily_inputs(daily)

    factors = compute_factors_long(
        prepared,
        registry=build_smoke_factor_registry(),
        formula_version="test_v1",
        source_dataset_id="unit",
    )

    assert list(factors.columns) == [
        "trade_date",
        "symbol",
        "factor_id",
        "factor_value",
        "formula_version",
        "source_dataset_id",
    ]
    assert set(factors["factor_id"]) >= {"Alpha002", "Alpha014", "Alpha020"}
    assert set(factors["formula_version"]) == {"test_v1"}
    assert set(factors["source_dataset_id"]) == {"unit"}


def test_smoke_registry_contains_representative_factor_families():
    registry = build_smoke_factor_registry()

    assert {
        "Alpha001",
        "Alpha002",
        "Alpha014",
        "Alpha020",
        "Alpha031",
        "Alpha053",
        "Alpha057",
        "Alpha063",
        "Alpha069",
        "Alpha075",
        "Alpha083",
        "Alpha103",
        "Alpha132",
        "Alpha168",
        "Alpha177",
    }.issubset(registry)


def test_research_registry_extends_smoke_with_broader_formula_set():
    registry = build_research_factor_registry()

    assert set(build_smoke_factor_registry()).issubset(registry)
    assert len(registry) >= 90
    assert {
        "Alpha003",
        "Alpha004",
        "Alpha011",
        "Alpha023",
        "Alpha049",
        "Alpha080",
        "Alpha116",
        "Alpha133",
        "Alpha147",
        "Alpha182",
        "Alpha191",
    }.issubset(registry)


def test_gtja190_candidate_registry_targets_all_except_alpha30():
    registry = build_gtja190_candidate_registry()

    assert len(registry) >= 185
    assert "Alpha030" not in registry
    assert "Alpha001" in registry
    assert "Alpha191" in registry


def test_research_registry_includes_gtja190_expansion_batches():
    registry = build_research_factor_registry()

    assert {
        "Alpha008",
        "Alpha012",
        "Alpha016",
        "Alpha026",
        "Alpha035",
        "Alpha036",
        "Alpha041",
        "Alpha045",
        "Alpha054",
        "Alpha056",
        "Alpha061",
        "Alpha064",
        "Alpha073",
        "Alpha074",
        "Alpha077",
        "Alpha078",
        "Alpha090",
        "Alpha091",
        "Alpha092",
        "Alpha101",
        "Alpha104",
        "Alpha113",
        "Alpha115",
        "Alpha117",
        "Alpha119",
        "Alpha121",
        "Alpha123",
        "Alpha125",
        "Alpha130",
        "Alpha143",
        "Alpha144",
        "Alpha149",
        "Alpha157",
        "Alpha165",
        "Alpha181",
        "Alpha183",
        "Alpha186",
        "Alpha190",
    }.issubset(registry)


def test_gtja190_expansion_batch_computes_on_small_panel_without_runtime_errors():
    trade_dates = pd.date_range("2021-01-01", periods=280, freq="B")
    rows = []
    for symbol, base in [("000001", 10.0), ("000002", 20.0)]:
        for index, trade_date in enumerate(trade_dates):
            close = base + index * 0.03 + (index % 7) * 0.02
            open_price = close * (1.0 - 0.002)
            high = close * (1.0 + 0.01)
            low = close * (1.0 - 0.01)
            volume = 1000.0 + index * 3.0 + (5.0 if symbol == "000002" else 0.0)
            rows.append(
                {
                    "trade_date": trade_date,
                    "symbol": symbol,
                    "open": open_price,
                    "high": high,
                    "low": low,
                    "close": close,
                    "volume": volume,
                    "amount": close * volume,
                    "return_without_dividend": 0.001 + (index % 5) * 0.0001,
                }
            )
    daily = pd.DataFrame(rows)
    index_daily = pd.DataFrame(
        {
            "trade_date": trade_dates,
            "index_id": "000300",
            "open": [4000.0 + i * 0.5 for i in range(len(trade_dates))],
            "close": [4001.0 + i * 0.45 for i in range(len(trade_dates))],
        }
    )
    prepared = prepare_gtja_daily_inputs(daily, index_daily)
    target_ids = {
        "Alpha008",
        "Alpha012",
        "Alpha016",
        "Alpha026",
        "Alpha035",
        "Alpha036",
        "Alpha041",
        "Alpha045",
        "Alpha054",
        "Alpha056",
        "Alpha061",
        "Alpha064",
        "Alpha073",
        "Alpha074",
        "Alpha077",
        "Alpha078",
        "Alpha090",
        "Alpha091",
        "Alpha092",
        "Alpha101",
        "Alpha104",
        "Alpha113",
        "Alpha115",
        "Alpha117",
        "Alpha119",
        "Alpha121",
        "Alpha123",
        "Alpha125",
        "Alpha130",
        "Alpha143",
        "Alpha144",
        "Alpha149",
        "Alpha157",
        "Alpha165",
        "Alpha181",
        "Alpha183",
        "Alpha186",
        "Alpha190",
    }
    registry = {
        factor_id: spec
        for factor_id, spec in build_research_factor_registry().items()
        if factor_id in target_ids
    }

    factors = compute_factors_long(
        prepared,
        registry=registry,
        formula_version="unit_gtja190",
        source_dataset_id="unit",
    )

    assert set(factors["factor_id"]) == target_ids
    assert len(factors) == len(prepared) * len(target_ids)


def test_alpha138_cleans_non_finite_correlation_chain():
    trade_dates = pd.date_range("2020-01-01", periods=120, freq="B")
    rows = []
    for symbol_index, symbol in enumerate(["000001", "000002", "000003"]):
        for index, trade_date in enumerate(trade_dates):
            close = 10.0 + symbol_index + index * 0.05
            rows.append(
                {
                    "trade_date": trade_date,
                    "symbol": symbol,
                    "open": close,
                    "high": close + 0.2,
                    "low": close - 0.2,
                    "close": close,
                    "volume": 1000.0,
                    "amount": close * 1000.0,
                    "return_without_dividend": 0.001,
                }
            )
    prepared = prepare_gtja_daily_inputs(pd.DataFrame(rows))
    spec = build_research_factor_registry()["Alpha138"]

    values = spec.compute(prepared)

    assert values.notna().mean() > 0.4


def test_alpha149_uses_available_filtered_benchmark_down_days():
    trade_dates = pd.date_range("2021-01-01", periods=300, freq="B")
    rows = []
    index_rows = []
    benchmark_close = 4000.0
    close = 10.0
    for index, trade_date in enumerate(trade_dates):
        benchmark_open = benchmark_close
        benchmark_close = benchmark_close * (0.998 if index % 2 == 0 else 1.002)
        close = close * (0.999 if index % 2 == 0 else 1.001)
        rows.append(
            {
                "trade_date": trade_date,
                "symbol": "000001",
                "open": close * 0.999,
                "high": close * 1.01,
                "low": close * 0.99,
                "close": close,
                "volume": 1000.0 + index,
                "amount": close * (1000.0 + index),
                "return_without_dividend": close / 10.0 - 1.0,
            }
        )
        index_rows.append(
            {
                "trade_date": trade_date,
                "index_id": "000300",
                "open": benchmark_open,
                "close": benchmark_close,
            }
        )
    prepared = prepare_gtja_daily_inputs(pd.DataFrame(rows), pd.DataFrame(index_rows))
    registry = build_research_factor_registry()

    factors = compute_factors_long(
        prepared,
        registry={"Alpha149": registry["Alpha149"]},
        formula_version="unit_gtja190",
        source_dataset_id="unit",
    )

    assert factors["factor_value"].notna().any()


def test_research_registry_includes_remaining_gtja190_pending_factors():
    registry = build_research_factor_registry()

    assert {
        "Alpha017",
        "Alpha028",
        "Alpha039",
        "Alpha044",
        "Alpha055",
        "Alpha084",
        "Alpha086",
        "Alpha087",
        "Alpha094",
        "Alpha098",
        "Alpha099",
        "Alpha107",
        "Alpha108",
        "Alpha111",
        "Alpha114",
        "Alpha124",
        "Alpha127",
        "Alpha128",
        "Alpha129",
        "Alpha131",
        "Alpha137",
        "Alpha138",
        "Alpha140",
        "Alpha141",
        "Alpha142",
        "Alpha146",
        "Alpha148",
        "Alpha152",
        "Alpha154",
        "Alpha156",
        "Alpha159",
        "Alpha162",
        "Alpha163",
        "Alpha164",
        "Alpha166",
        "Alpha169",
        "Alpha170",
        "Alpha171",
        "Alpha173",
        "Alpha179",
        "Alpha180",
    }.issubset(registry)


def test_remaining_gtja190_pending_factors_compute_on_small_panel_without_runtime_errors():
    trade_dates = pd.date_range("2021-01-01", periods=320, freq="B")
    rows = []
    for symbol, base in [("000001", 10.0), ("000002", 18.0)]:
        for index, trade_date in enumerate(trade_dates):
            close = base + index * 0.04 + (index % 11) * 0.015
            open_price = close * (1.0 + ((index % 5) - 2) * 0.001)
            high = max(open_price, close) * 1.012
            low = min(open_price, close) * 0.988
            volume = 1000.0 + index * 5.0 + (13.0 if symbol == "000002" else 0.0)
            rows.append(
                {
                    "trade_date": trade_date,
                    "symbol": symbol,
                    "open": open_price,
                    "high": high,
                    "low": low,
                    "close": close,
                    "volume": volume,
                    "amount": close * volume,
                    "return_without_dividend": close / base - 1.0,
                }
            )
    index_daily = pd.DataFrame(
        {
            "trade_date": trade_dates,
            "index_id": "000300",
            "open": [4000.0 + i * 0.35 for i in range(len(trade_dates))],
            "close": [4001.0 + i * 0.31 + ((-1) ** i) * 2.0 for i in range(len(trade_dates))],
        }
    )
    prepared = prepare_gtja_daily_inputs(pd.DataFrame(rows), index_daily)
    target_ids = {
        "Alpha017",
        "Alpha028",
        "Alpha039",
        "Alpha044",
        "Alpha055",
        "Alpha084",
        "Alpha086",
        "Alpha087",
        "Alpha094",
        "Alpha098",
        "Alpha099",
        "Alpha107",
        "Alpha108",
        "Alpha111",
        "Alpha114",
        "Alpha124",
        "Alpha127",
        "Alpha128",
        "Alpha129",
        "Alpha131",
        "Alpha137",
        "Alpha138",
        "Alpha140",
        "Alpha141",
        "Alpha142",
        "Alpha146",
        "Alpha148",
        "Alpha152",
        "Alpha154",
        "Alpha156",
        "Alpha159",
        "Alpha162",
        "Alpha163",
        "Alpha164",
        "Alpha166",
        "Alpha169",
        "Alpha170",
        "Alpha171",
        "Alpha173",
        "Alpha179",
        "Alpha180",
    }
    registry = {
        factor_id: spec
        for factor_id, spec in build_research_factor_registry().items()
        if factor_id in target_ids
    }

    factors = compute_factors_long(
        prepared,
        registry=registry,
        formula_version="unit_gtja190",
        source_dataset_id="unit",
    )

    assert set(factors["factor_id"]) == target_ids
    assert len(factors) == len(prepared) * len(target_ids)
