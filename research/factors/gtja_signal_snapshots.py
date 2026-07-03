from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd


SignalRule = Literal["month_end", "month_end_minus_1", "month_end_minus_2", "month_last_5day_mean"]
DEFAULT_SIGNAL_RULES: list[SignalRule] = [
    "month_end_minus_1",
    "month_end",
    "month_end_minus_2",
    "month_last_5day_mean",
]


def build_gtja_signal_snapshots(
    *,
    daily_factors_dir: Path,
    output_dir: Path,
    signal_rules: list[str] | None = None,
    factor_ids: list[str] | None = None,
    write_wide: bool = True,
    wide_signal_rules: list[str] | None = None,
    n_jobs: int = 1,
) -> dict[str, object]:
    daily_factors_dir = daily_factors_dir.resolve()
    output_dir = output_dir.resolve()
    rules = _normalize_signal_rules(signal_rules)
    wide_rules = _normalize_wide_signal_rules(rules, wide_signal_rules, write_wide)
    selected_factor_ids = _discover_factor_ids(daily_factors_dir, factor_ids)

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "signal_snapshots").mkdir(parents=True, exist_ok=True)
    (output_dir / "quality").mkdir(parents=True, exist_ok=True)
    if write_wide:
        (output_dir / "feature_matrix").mkdir(parents=True, exist_ok=True)

    tasks = [
        (daily_factors_dir, output_dir, factor_id, rules)
        for factor_id in selected_factor_ids
    ]
    if n_jobs <= 1 or len(tasks) <= 1:
        rows = [_process_factor_signal_snapshots(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=n_jobs) as executor:
            rows = list(executor.map(_process_factor_signal_snapshots, tasks))

    quality_rows = [row for factor_rows in rows for row in factor_rows]
    quality = pd.DataFrame(quality_rows)
    if quality.empty:
        quality = pd.DataFrame(
            columns=[
                "signal_rule",
                "factor_id",
                "rows",
                "non_null_rows",
                "coverage",
                "mean",
                "std",
                "min",
                "max",
                "inf_count",
                "nan_count",
                "start_signal_date",
                "end_signal_date",
            ]
        )
    quality = quality.sort_values(["signal_rule", "factor_id"], ignore_index=True)
    quality.to_csv(output_dir / "quality" / "signal_snapshot_quality_summary.csv", index=False, encoding="utf-8-sig")

    wide_rows = 0
    if write_wide:
        wide_rows = _write_wide_feature_matrices(output_dir, wide_rules)

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "daily_factors_dir": str(daily_factors_dir),
        "output_dir": str(output_dir),
        "signal_rules": rules,
        "factor_count": len(selected_factor_ids),
        "factor_ids": selected_factor_ids,
        "long_rows": int(quality["rows"].sum()) if "rows" in quality.columns else 0,
        "wide_rows": int(wide_rows),
        "write_wide": write_wide,
        "wide_signal_rules": wide_rules,
        "n_jobs": n_jobs,
    }
    metadata_dir = output_dir / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    (metadata_dir / "gtja_signal_snapshot_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def _normalize_signal_rules(signal_rules: list[str] | None) -> list[str]:
    rules = signal_rules or DEFAULT_SIGNAL_RULES
    allowed = set(DEFAULT_SIGNAL_RULES)
    unknown = sorted(set(rules) - allowed)
    if unknown:
        raise ValueError(f"unknown signal rules: {unknown}")
    return list(dict.fromkeys(rules))


def _normalize_wide_signal_rules(
    signal_rules: list[str],
    wide_signal_rules: list[str] | None,
    write_wide: bool,
) -> list[str]:
    if not write_wide:
        return []
    rules = signal_rules if wide_signal_rules is None else wide_signal_rules
    unknown = sorted(set(rules) - set(signal_rules))
    if unknown:
        raise ValueError(f"wide signal rules must be a subset of signal_rules: {unknown}")
    return list(dict.fromkeys(rules))


def _discover_factor_ids(daily_factors_dir: Path, factor_ids: list[str] | None) -> list[str]:
    available = sorted(
        path.name.split("=", 1)[1]
        for path in daily_factors_dir.glob("factor_id=*")
        if path.is_dir()
    )
    if factor_ids is None:
        return available
    missing = sorted(set(factor_ids) - set(available))
    if missing:
        raise ValueError(f"missing factor partitions: {missing}")
    return [factor_id for factor_id in factor_ids if factor_id in available]


def _process_factor_signal_snapshots(task: tuple[Path, Path, str, list[str]]) -> list[dict[str, object]]:
    daily_factors_dir, output_dir, factor_id, rules = task
    frame = _read_factor_partition(daily_factors_dir, factor_id)
    quality_rows: list[dict[str, object]] = []
    if frame.empty:
        return quality_rows
    snapshots = _build_factor_snapshots(frame, rules)
    for rule, snapshot in snapshots.items():
        _write_long_snapshot_partitions(output_dir, rule, factor_id, snapshot)
        quality_rows.append(_summarize_snapshot(rule, factor_id, snapshot))
    return quality_rows


def _read_factor_partition(daily_factors_dir: Path, factor_id: str) -> pd.DataFrame:
    files = sorted((daily_factors_dir / f"factor_id={factor_id}").glob("year=*/part.parquet"))
    if not files:
        return pd.DataFrame()
    frame = pd.concat((pd.read_parquet(path) for path in files), ignore_index=True, sort=False)
    frame["trade_date"] = pd.to_datetime(frame["trade_date"], errors="coerce")
    frame = frame.dropna(subset=["trade_date", "symbol"]).copy()
    frame["factor_id"] = factor_id
    return frame.sort_values(["symbol", "trade_date"], ignore_index=True)


def _build_factor_snapshots(frame: pd.DataFrame, rules: list[str]) -> dict[str, pd.DataFrame]:
    work = frame.copy()
    work["holding_period_id"] = work["trade_date"].dt.to_period("M").astype(str)
    calendar = _build_global_calendar(work)
    result: dict[str, pd.DataFrame] = {}
    for rule in rules:
        if rule == "month_end":
            signal_dates = _select_calendar_signal_dates(calendar, offset_from_month_end=0)
            selected = _select_exact_signal_date_rows(work, signal_dates)
        elif rule == "month_end_minus_1":
            signal_dates = _select_calendar_signal_dates(calendar, offset_from_month_end=1)
            selected = _select_exact_signal_date_rows(work, signal_dates)
        elif rule == "month_end_minus_2":
            signal_dates = _select_calendar_signal_dates(calendar, offset_from_month_end=2)
            selected = _select_exact_signal_date_rows(work, signal_dates)
        elif rule == "month_last_5day_mean":
            selected = _last_n_day_mean(work, calendar, n=5)
        else:
            raise ValueError(f"unknown signal rule: {rule}")
        selected["signal_rule"] = rule
        result[rule] = selected[
            [
                "holding_period_id",
                "signal_rule",
                "signal_date",
                "rebalance_date",
                "symbol",
                "factor_id",
                "factor_value",
                "formula_version",
            ]
        ].sort_values(["signal_date", "symbol"], ignore_index=True)
    return result


def _build_global_calendar(frame: pd.DataFrame) -> pd.DataFrame:
    calendar = (
        frame[["trade_date"]]
        .drop_duplicates()
        .sort_values("trade_date", ignore_index=True)
    )
    calendar["holding_period_id"] = calendar["trade_date"].dt.to_period("M").astype(str)
    calendar["rebalance_date"] = calendar["trade_date"].shift(-1)
    return calendar


def _select_calendar_signal_dates(
    calendar: pd.DataFrame,
    *,
    offset_from_month_end: int,
) -> pd.DataFrame:
    position = -(offset_from_month_end + 1)
    selected = (
        calendar.groupby("holding_period_id", sort=False)
        .nth(position)
        .reset_index()
        .rename(columns={"trade_date": "signal_date"})
    )
    return selected[["holding_period_id", "signal_date", "rebalance_date"]]


def _select_exact_signal_date_rows(frame: pd.DataFrame, signal_dates: pd.DataFrame) -> pd.DataFrame:
    selected = frame.merge(
        signal_dates,
        left_on=["holding_period_id", "trade_date"],
        right_on=["holding_period_id", "signal_date"],
        how="inner",
    )
    return selected


def _last_n_day_mean(frame: pd.DataFrame, calendar: pd.DataFrame, *, n: int) -> pd.DataFrame:
    selected_dates = _select_calendar_signal_dates(calendar, offset_from_month_end=0)
    last_dates = calendar.groupby("holding_period_id", sort=False).tail(n)[
        ["holding_period_id", "trade_date"]
    ]
    tail = frame.merge(last_dates, on=["holding_period_id", "trade_date"], how="inner")
    base_columns = ["holding_period_id", "symbol", "factor_id"]
    metadata = (
        tail.sort_values(["symbol", "holding_period_id", "trade_date"])
        .groupby(base_columns, as_index=False)
        .agg(
            signal_date=("trade_date", "last"),
            formula_version=("formula_version", "last"),
        )
    )
    values = (
        tail.groupby(base_columns, as_index=False)["factor_value"]
        .mean()
        .rename(columns={"factor_value": "factor_value"})
    )
    result = metadata.merge(values, on=base_columns, how="left")
    return result.drop(columns=["signal_date"]).merge(selected_dates, on="holding_period_id", how="left")


def _write_long_snapshot_partitions(output_dir: Path, rule: str, factor_id: str, snapshot: pd.DataFrame) -> None:
    if snapshot.empty:
        return
    years = pd.to_datetime(snapshot["signal_date"], errors="coerce").dt.year
    for year in sorted(years.dropna().unique()):
        year_frame = snapshot.loc[years.eq(year)].copy()
        year_dir = output_dir / "signal_snapshots" / f"signal_rule={rule}" / f"year={int(year)}"
        year_dir.mkdir(parents=True, exist_ok=True)
        year_frame.to_parquet(year_dir / f"part-{factor_id}.parquet", index=False)


def _summarize_snapshot(rule: str, factor_id: str, snapshot: pd.DataFrame) -> dict[str, object]:
    values = pd.to_numeric(snapshot["factor_value"], errors="coerce")
    finite_values = values[np.isfinite(values)]
    return {
        "signal_rule": rule,
        "factor_id": factor_id,
        "rows": int(len(snapshot)),
        "non_null_rows": int(values.notna().sum()),
        "coverage": float(values.notna().mean()) if len(values) else np.nan,
        "mean": float(finite_values.mean()) if len(finite_values) else np.nan,
        "std": float(finite_values.std(ddof=0)) if len(finite_values) else np.nan,
        "min": float(finite_values.min()) if len(finite_values) else np.nan,
        "max": float(finite_values.max()) if len(finite_values) else np.nan,
        "inf_count": int(np.isinf(values).sum()),
        "nan_count": int(values.isna().sum()),
        "start_signal_date": str(pd.to_datetime(snapshot["signal_date"]).min().date()) if len(snapshot) else "",
        "end_signal_date": str(pd.to_datetime(snapshot["signal_date"]).max().date()) if len(snapshot) else "",
    }


def _write_wide_feature_matrices(output_dir: Path, rules: list[str]) -> int:
    total_rows = 0
    for rule in rules:
        files = sorted((output_dir / "signal_snapshots" / f"signal_rule={rule}").glob("year=*/part-*.parquet"))
        if not files:
            continue
        long = pd.concat((pd.read_parquet(path) for path in files), ignore_index=True, sort=False)
        wide = (
            long.pivot_table(
                index=["holding_period_id", "signal_date", "rebalance_date", "symbol"],
                columns="factor_id",
                values="factor_value",
                aggfunc="last",
            )
            .reset_index()
            .sort_values(["signal_date", "symbol"], ignore_index=True)
        )
        wide.columns.name = None
        output = output_dir / "feature_matrix" / f"signal_rule={rule}"
        output.mkdir(parents=True, exist_ok=True)
        wide.to_parquet(output / "feature_matrix.parquet", index=False)
        total_rows += len(wide)
    return total_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build monthly GTJA signal snapshots from daily factor partitions.")
    parser.add_argument("--daily-factors-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--signal-rules",
        default=",".join(DEFAULT_SIGNAL_RULES),
        help="Comma-separated rules: month_end,month_end_minus_1,month_end_minus_2,month_last_5day_mean.",
    )
    parser.add_argument("--factor-ids", default=None, help="Comma-separated factor ids to include.")
    parser.add_argument("--no-wide", action="store_true", help="Skip feature_matrix wide-table generation.")
    parser.add_argument(
        "--wide-signal-rules",
        default=None,
        help="Comma-separated subset of signal rules for feature_matrix generation.",
    )
    parser.add_argument("--n-jobs", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = build_gtja_signal_snapshots(
        daily_factors_dir=args.daily_factors_dir,
        output_dir=args.output_dir,
        signal_rules=args.signal_rules.split(",") if args.signal_rules else None,
        factor_ids=args.factor_ids.split(",") if args.factor_ids else None,
        write_wide=not args.no_wide,
        wide_signal_rules=args.wide_signal_rules.split(",") if args.wide_signal_rules else None,
        n_jobs=args.n_jobs,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
