from __future__ import annotations

import pandas as pd

from research.factors.compute_gtja_factors import compute_gtja_factor_store


def test_compute_gtja_factor_store_writes_partitioned_long_tables_and_quality(tmp_path):
    processed_dir = tmp_path / "processed"
    daily_dir = processed_dir / "daily_returns_parts"
    daily_dir.mkdir(parents=True)
    output_dir = tmp_path / "gtja"

    dates = pd.bdate_range("2021-01-01", periods=70)
    rows = []
    for symbol_index, symbol in enumerate(["000001", "000002"]):
        for day_index, trade_date in enumerate(dates):
            close = 10.0 + symbol_index + day_index * 0.1
            rows.append(
                {
                    "trade_date": trade_date,
                    "symbol": symbol,
                    "open": close - 0.1,
                    "high": close + 0.2,
                    "low": close - 0.3,
                    "close": close,
                    "volume": 1000.0 + day_index * 10 + symbol_index,
                    "amount": close * (1000.0 + day_index * 10 + symbol_index),
                    "return_without_dividend": 0.01,
                }
            )
    pd.DataFrame(rows).to_parquet(daily_dir / "part.parquet", index=False)
    pd.DataFrame(
        {
            "trade_date": dates,
            "index_id": ["000300"] * len(dates),
            "open": [5000.0 + idx for idx in range(len(dates))],
            "close": [5001.0 + idx for idx in range(len(dates))],
        }
    ).to_parquet(processed_dir / "index_daily.parquet", index=False)

    summary = compute_gtja_factor_store(
        processed_dir=processed_dir,
        output_dir=output_dir,
        registry_name="smoke",
        formula_version="test_v1",
        source_dataset_id="unit",
    )

    assert summary["factor_count"] == 15
    assert (output_dir / "daily_factors" / "factor_id=Alpha014" / "year=2021" / "part.parquet").exists()
    assert (output_dir / "quality" / "daily_factor_quality_summary.csv").exists()
    alpha014 = pd.read_parquet(
        output_dir / "daily_factors" / "factor_id=Alpha014" / "year=2021" / "part.parquet"
    )
    assert list(alpha014.columns) == [
        "trade_date",
        "symbol",
        "factor_id",
        "factor_value",
        "formula_version",
        "source_dataset_id",
    ]
    quality = pd.read_csv(output_dir / "quality" / "daily_factor_quality_summary.csv")
    assert set(quality["factor_id"]) >= {"Alpha001", "Alpha014", "Alpha075"}


def test_compute_gtja_factor_store_supports_parallel_factor_jobs(tmp_path):
    processed_dir = tmp_path / "processed"
    daily_dir = processed_dir / "daily_returns_parts"
    daily_dir.mkdir(parents=True)
    output_dir = tmp_path / "gtja"

    dates = pd.bdate_range("2021-01-01", periods=30)
    rows = [
        {
            "trade_date": trade_date,
            "symbol": "000001",
            "open": 10.0 + idx,
            "high": 10.5 + idx,
            "low": 9.5 + idx,
            "close": 10.2 + idx,
            "volume": 1000.0 + idx,
            "amount": (10.2 + idx) * (1000.0 + idx),
            "return_without_dividend": 0.01,
        }
        for idx, trade_date in enumerate(dates)
    ]
    pd.DataFrame(rows).to_parquet(daily_dir / "part.parquet", index=False)

    summary = compute_gtja_factor_store(
        processed_dir=processed_dir,
        output_dir=output_dir,
        registry_name="smoke",
        formula_version="test_v1",
        source_dataset_id="unit",
        n_jobs=2,
    )

    assert summary["n_jobs"] == 2
    assert (output_dir / "daily_factors" / "factor_id=Alpha020" / "year=2021" / "part.parquet").exists()


def test_compute_gtja_factor_store_can_compute_selected_factors_and_finalize_existing(tmp_path):
    processed_dir = tmp_path / "processed"
    daily_dir = processed_dir / "daily_returns_parts"
    daily_dir.mkdir(parents=True)
    output_dir = tmp_path / "gtja"

    dates = pd.bdate_range("2021-01-01", periods=35)
    rows = [
        {
            "trade_date": trade_date,
            "symbol": "000001",
            "open": 10.0 + idx,
            "high": 10.5 + idx,
            "low": 9.5 + idx,
            "close": 10.2 + idx,
            "volume": 1000.0 + idx,
            "amount": (10.2 + idx) * (1000.0 + idx),
            "return_without_dividend": 0.01,
        }
        for idx, trade_date in enumerate(dates)
    ]
    pd.DataFrame(rows).to_parquet(daily_dir / "part.parquet", index=False)

    compute_gtja_factor_store(
        processed_dir=processed_dir,
        output_dir=output_dir,
        registry_name="smoke",
        formula_version="test_v1",
        source_dataset_id="unit",
        factor_ids=["Alpha014"],
    )
    summary = compute_gtja_factor_store(
        processed_dir=processed_dir,
        output_dir=output_dir,
        registry_name="smoke",
        formula_version="test_v1",
        source_dataset_id="unit",
        factor_ids=["Alpha020"],
        finalize_existing=True,
    )

    assert summary["factor_count"] == 2
    quality = pd.read_csv(output_dir / "quality" / "daily_factor_quality_summary.csv")
    assert set(quality["factor_id"]) == {"Alpha014", "Alpha020"}


def test_compute_gtja_factor_store_supports_comparable_price_skip_existing_and_profile(tmp_path):
    processed_dir = tmp_path / "processed"
    daily_dir = processed_dir / "daily_returns_parts"
    daily_dir.mkdir(parents=True)
    output_dir = tmp_path / "gtja"

    dates = pd.bdate_range("2021-01-01", periods=8)
    rows = [
        {
            "trade_date": trade_date,
            "symbol": "000001",
            "open": 10.0 + idx,
            "high": 10.5 + idx,
            "low": 9.5 + idx,
            "close": 10.0 + idx,
            "volume": 1000.0,
            "amount": (10.0 + idx) * 1000.0,
            "return_without_dividend": 0.01,
        }
        for idx, trade_date in enumerate(dates)
    ]
    pd.DataFrame(rows).to_parquet(daily_dir / "part.parquet", index=False)
    pd.DataFrame(
        {
            "trade_date": dates,
            "symbol": ["000001"] * len(dates),
            "cum_backward_factor": [2.0] + [1.0] * (len(dates) - 1),
        }
    ).to_parquet(processed_dir / "adjust_factor.parquet", index=False)

    summary = compute_gtja_factor_store(
        processed_dir=processed_dir,
        output_dir=output_dir,
        registry_name="research",
        formula_version="gtja190_comparable_v1",
        source_dataset_id="unit",
        factor_ids=["Alpha014"],
        skip_existing=True,
        price_basis="comparable",
        profile=True,
    )

    assert summary["price_basis"] == "asof_anchored_backward_adjusted"
    assert summary["skip_existing"] is True
    assert (output_dir / "profiles" / "factor_runtime_summary.csv").exists()
    alpha014 = pd.read_parquet(
        output_dir / "daily_factors" / "factor_id=Alpha014" / "year=2021" / "part.parquet"
    )
    assert alpha014["factor_value"].notna().any()

    second = compute_gtja_factor_store(
        processed_dir=processed_dir,
        output_dir=output_dir,
        registry_name="research",
        formula_version="gtja190_comparable_v1",
        source_dataset_id="unit",
        factor_ids=["Alpha014"],
        skip_existing=True,
        price_basis="comparable",
    )

    assert second["skipped_factor_count"] == 1


def test_compute_gtja_factor_store_fast_finalizes_existing_partitions_without_inputs(tmp_path):
    processed_dir = tmp_path / "processed"
    daily_dir = processed_dir / "daily_returns_parts"
    daily_dir.mkdir(parents=True)
    output_dir = tmp_path / "gtja"

    dates = pd.bdate_range("2021-01-01", periods=30)
    rows = [
        {
            "trade_date": trade_date,
            "symbol": "000001",
            "open": 10.0 + idx,
            "high": 10.5 + idx,
            "low": 9.5 + idx,
            "close": 10.2 + idx,
            "volume": 1000.0 + idx,
            "amount": (10.2 + idx) * (1000.0 + idx),
            "return_without_dividend": 0.01,
        }
        for idx, trade_date in enumerate(dates)
    ]
    pd.DataFrame(rows).to_parquet(daily_dir / "part.parquet", index=False)

    compute_gtja_factor_store(
        processed_dir=processed_dir,
        output_dir=output_dir,
        registry_name="research",
        formula_version="test_v1",
        source_dataset_id="unit",
        factor_ids=["Alpha014"],
    )
    (daily_dir / "part.parquet").unlink()

    summary = compute_gtja_factor_store(
        processed_dir=processed_dir,
        output_dir=output_dir,
        registry_name="research",
        formula_version="test_v1",
        source_dataset_id="unit",
        factor_ids=["Alpha014"],
        n_jobs=2,
        skip_existing=True,
        finalize_existing=True,
        profile=True,
    )

    assert summary["finalize_fast_path"] is True
    assert summary["factor_count"] == 1
    assert summary["skipped_factor_count"] == 1
    quality = pd.read_csv(output_dir / "quality" / "daily_factor_quality_summary.csv")
    assert quality["factor_id"].tolist() == ["Alpha014"]


def test_compute_gtja_factor_store_keeps_group_profile_files(tmp_path):
    processed_dir = tmp_path / "processed"
    daily_dir = processed_dir / "daily_returns_parts"
    daily_dir.mkdir(parents=True)
    output_dir = tmp_path / "gtja"

    dates = pd.bdate_range("2021-01-01", periods=8)
    rows = [
        {
            "trade_date": trade_date,
            "symbol": "000001",
            "open": 10.0 + idx,
            "high": 10.5 + idx,
            "low": 9.5 + idx,
            "close": 10.0 + idx,
            "volume": 1000.0,
            "amount": (10.0 + idx) * 1000.0,
            "return_without_dividend": 0.01,
        }
        for idx, trade_date in enumerate(dates)
    ]
    pd.DataFrame(rows).to_parquet(daily_dir / "part.parquet", index=False)

    compute_gtja_factor_store(
        processed_dir=processed_dir,
        output_dir=output_dir,
        registry_name="smoke",
        formula_version="test_v1",
        source_dataset_id="unit",
        factor_ids=["Alpha014"],
        factor_group="light",
        profile=True,
    )

    assert (output_dir / "profiles" / "factor_runtime_summary.csv").exists()
    assert (output_dir / "profiles" / "factor_runtime_summary_light.csv").exists()


def test_compute_gtja_factor_store_prefilters_smoke_window_before_preparing_inputs(tmp_path):
    processed_dir = tmp_path / "processed"
    daily_dir = processed_dir / "daily_returns_parts"
    daily_dir.mkdir(parents=True)
    output_dir = tmp_path / "gtja"

    dates = pd.bdate_range("2020-01-01", "2022-12-30")
    rows = [
        {
            "trade_date": trade_date,
            "symbol": "000001",
            "open": 10.0 + idx * 0.01,
            "high": 10.5 + idx * 0.01,
            "low": 9.5 + idx * 0.01,
            "close": 10.2 + idx * 0.01,
            "volume": 1000.0 + idx,
            "amount": (10.2 + idx * 0.01) * (1000.0 + idx),
            "return_without_dividend": 0.001,
        }
        for idx, trade_date in enumerate(dates)
    ]
    pd.DataFrame(rows).to_parquet(daily_dir / "part.parquet", index=False)
    pd.DataFrame(
        {
            "trade_date": dates,
            "symbol": ["000001"] * len(dates),
            "cum_backward_factor": [1.0] * len(dates),
        }
    ).to_parquet(processed_dir / "adjust_factor.parquet", index=False)

    summary = compute_gtja_factor_store(
        processed_dir=processed_dir,
        output_dir=output_dir,
        registry_name="research",
        formula_version="gtja190_comparable_v1",
        source_dataset_id="unit",
        factor_ids=["Alpha014"],
        start_date="2022-01-03",
        end_date="2022-12-30",
        price_basis="comparable",
        input_warmup_days=300,
    )

    assert summary["daily_rows"] == len(pd.bdate_range("2022-01-03", "2022-12-30"))
    assert summary["input_start_date"] == "2021-03-09"
    assert summary["prepared_input_rows"] < len(dates)
