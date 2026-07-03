from __future__ import annotations

import pandas as pd

from research.factors.gtja_signal_snapshots import build_gtja_signal_snapshots


def _write_factor_partition(root, factor_id: str, dates: pd.DatetimeIndex) -> None:
    rows = []
    for symbol_offset, symbol in enumerate(["000001", "000002"]):
        for day_offset, trade_date in enumerate(dates):
            rows.append(
                {
                    "trade_date": trade_date,
                    "symbol": symbol,
                    "factor_id": factor_id,
                    "factor_value": float(day_offset + symbol_offset * 100),
                    "formula_version": "unit_v1",
                    "source_dataset_id": "unit",
                }
            )
    frame = pd.DataFrame(rows)
    for year, year_frame in frame.groupby(frame["trade_date"].dt.year):
        year_dir = root / f"factor_id={factor_id}" / f"year={year}"
        year_dir.mkdir(parents=True)
        year_frame.to_parquet(year_dir / "part.parquet", index=False)


def test_build_gtja_signal_snapshots_writes_long_partitions_and_wide_matrix(tmp_path):
    daily_factors_dir = tmp_path / "daily_factors"
    output_dir = tmp_path / "gtja"
    dates = pd.bdate_range("2021-01-01", "2021-02-26")
    _write_factor_partition(daily_factors_dir, "Alpha001", dates)
    _write_factor_partition(daily_factors_dir, "Alpha002", dates)

    summary = build_gtja_signal_snapshots(
        daily_factors_dir=daily_factors_dir,
        output_dir=output_dir,
        signal_rules=["month_end_minus_1", "month_last_5day_mean"],
        write_wide=True,
        n_jobs=1,
    )

    assert summary["factor_count"] == 2
    assert summary["signal_rules"] == ["month_end_minus_1", "month_last_5day_mean"]
    assert summary["long_rows"] == 16
    assert (
        output_dir
        / "signal_snapshots"
        / "signal_rule=month_end_minus_1"
        / "year=2021"
        / "part-Alpha001.parquet"
    ).exists()
    assert (
        output_dir
        / "signal_snapshots"
        / "signal_rule=month_last_5day_mean"
        / "year=2021"
        / "part-Alpha002.parquet"
    ).exists()

    month_end_minus_1 = pd.read_parquet(
        output_dir
        / "signal_snapshots"
        / "signal_rule=month_end_minus_1"
        / "year=2021"
        / "part-Alpha001.parquet"
    )
    jan_signal = month_end_minus_1[
        (month_end_minus_1["holding_period_id"] == "2021-01")
        & (month_end_minus_1["symbol"] == "000001")
    ].iloc[0]
    assert jan_signal["signal_date"].strftime("%Y-%m-%d") == "2021-01-28"
    assert jan_signal["rebalance_date"].strftime("%Y-%m-%d") == "2021-01-29"
    assert jan_signal["factor_value"] == 19.0

    last_5_mean = pd.read_parquet(
        output_dir
        / "signal_snapshots"
        / "signal_rule=month_last_5day_mean"
        / "year=2021"
        / "part-Alpha001.parquet"
    )
    feb_mean = last_5_mean[
        (last_5_mean["holding_period_id"] == "2021-02")
        & (last_5_mean["symbol"] == "000001")
    ].iloc[0]
    assert feb_mean["signal_date"].strftime("%Y-%m-%d") == "2021-02-26"
    assert feb_mean["factor_value"] == 38.0

    wide = pd.read_parquet(
        output_dir
        / "feature_matrix"
        / "signal_rule=month_end_minus_1"
        / "feature_matrix.parquet"
    )
    assert set(["holding_period_id", "signal_date", "rebalance_date", "symbol", "Alpha001", "Alpha002"]) <= set(
        wide.columns
    )
    assert len(wide) == 4

    quality = pd.read_csv(output_dir / "quality" / "signal_snapshot_quality_summary.csv")
    assert set(quality["factor_id"]) == {"Alpha001", "Alpha002"}
    assert set(quality["signal_rule"]) == {"month_end_minus_1", "month_last_5day_mean"}


def test_build_gtja_signal_snapshots_can_limit_wide_matrix_to_selected_rules(tmp_path):
    daily_factors_dir = tmp_path / "daily_factors"
    output_dir = tmp_path / "gtja"
    dates = pd.bdate_range("2021-01-01", "2021-02-26")
    _write_factor_partition(daily_factors_dir, "Alpha001", dates)

    summary = build_gtja_signal_snapshots(
        daily_factors_dir=daily_factors_dir,
        output_dir=output_dir,
        signal_rules=["month_end_minus_1", "month_last_5day_mean"],
        wide_signal_rules=["month_end_minus_1"],
    )

    assert summary["wide_signal_rules"] == ["month_end_minus_1"]
    assert (
        output_dir
        / "feature_matrix"
        / "signal_rule=month_end_minus_1"
        / "feature_matrix.parquet"
    ).exists()
    assert not (
        output_dir
        / "feature_matrix"
        / "signal_rule=month_last_5day_mean"
        / "feature_matrix.parquet"
    ).exists()


def test_signal_rules_use_global_monthly_trading_calendar_not_symbol_calendar(tmp_path):
    daily_factors_dir = tmp_path / "daily_factors"
    output_dir = tmp_path / "gtja"
    factor_dir = daily_factors_dir / "factor_id=Alpha001" / "year=2021"
    factor_dir.mkdir(parents=True)
    frame = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(
                [
                    "2021-01-25",
                    "2021-01-26",
                    "2021-01-27",
                    "2021-01-28",
                    "2021-01-29",
                    "2021-01-25",
                    "2021-01-26",
                    "2021-01-27",
                    "2021-01-29",
                ]
            ),
            "symbol": [
                "000001",
                "000001",
                "000001",
                "000001",
                "000001",
                "000002",
                "000002",
                "000002",
                "000002",
            ],
            "factor_id": ["Alpha001"] * 9,
            "factor_value": [1.0, 2.0, 3.0, 4.0, 5.0, 11.0, 12.0, 13.0, 15.0],
            "formula_version": ["unit_v1"] * 9,
            "source_dataset_id": ["unit"] * 9,
        }
    )
    frame.to_parquet(factor_dir / "part.parquet", index=False)

    build_gtja_signal_snapshots(
        daily_factors_dir=daily_factors_dir,
        output_dir=output_dir,
        signal_rules=["month_end_minus_1"],
        write_wide=False,
    )

    snapshot = pd.read_parquet(
        output_dir
        / "signal_snapshots"
        / "signal_rule=month_end_minus_1"
        / "year=2021"
        / "part-Alpha001.parquet"
    )
    assert snapshot["signal_date"].dt.strftime("%Y-%m-%d").unique().tolist() == ["2021-01-28"]
    assert snapshot["symbol"].tolist() == ["000001"]
    assert snapshot["rebalance_date"].dt.strftime("%Y-%m-%d").unique().tolist() == ["2021-01-29"]
