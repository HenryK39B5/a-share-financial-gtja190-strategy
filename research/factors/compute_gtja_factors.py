from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Literal

import numpy as np
import pandas as pd

from research.factors.gtja_calculator import (
    FactorSpec,
    prepare_gtja_daily_inputs,
)
from research.factors.gtja_price_basis import (
    COMPARABLE_PRICE_COLUMNS,
    PRICE_BASIS_ASOF_BACKWARD_ADJUSTED,
    PRICE_BASIS_RAW,
    apply_asof_comparable_prices,
)
from research.factors.gtja_registry import RegistryName, select_registry


PriceBasisName = Literal["raw", "comparable"]

_WORKER_FRAME: pd.DataFrame | None = None
_WORKER_DAILY_FACTORS_DIR: Path | None = None
_WORKER_REGISTRY_NAME: RegistryName | None = None
_WORKER_FORMULA_VERSION: str | None = None
_WORKER_SOURCE_DATASET_ID: str | None = None
_WORKER_REVIEW_INVENTORY: Path | None = None
_WORKER_FACTOR_GROUP: str | None = None


def load_daily_inputs(
    processed_dir: Path,
    *,
    input_start_date: pd.Timestamp | None = None,
    input_end_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    daily_dir = processed_dir / "daily_returns_parts"
    files = sorted(daily_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet files found under {daily_dir}")
    frame = pd.concat((pd.read_parquet(path) for path in files), ignore_index=True, sort=False)
    return _filter_trade_date_window(frame, input_start_date=input_start_date, input_end_date=input_end_date)


def load_index_daily(
    processed_dir: Path,
    *,
    input_start_date: pd.Timestamp | None = None,
    input_end_date: pd.Timestamp | None = None,
) -> pd.DataFrame | None:
    path = processed_dir / "index_daily.parquet"
    if not path.exists():
        return None
    frame = pd.read_parquet(path)
    return _filter_trade_date_window(frame, input_start_date=input_start_date, input_end_date=input_end_date)


def load_adjust_factor(
    processed_dir: Path,
    *,
    input_start_date: pd.Timestamp | None = None,
    input_end_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    path = processed_dir / "adjust_factor.parquet"
    if not path.exists():
        raise FileNotFoundError(f"no adjust factor parquet found at {path}")
    frame = pd.read_parquet(path)
    return _filter_trade_date_window(frame, input_start_date=input_start_date, input_end_date=input_end_date)


def _filter_trade_date_window(
    frame: pd.DataFrame,
    *,
    input_start_date: pd.Timestamp | None = None,
    input_end_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    if input_start_date is None and input_end_date is None:
        return frame
    result = frame.copy()
    result["trade_date"] = pd.to_datetime(result["trade_date"], errors="coerce")
    if input_start_date is not None:
        result = result[result["trade_date"] >= input_start_date]
    if input_end_date is not None:
        result = result[result["trade_date"] <= input_end_date]
    return result.copy()


def _resolve_input_window(
    *,
    start_date: str | None,
    end_date: str | None,
    input_warmup_days: int,
) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
    input_start_date = None
    if start_date is not None and input_warmup_days > 0:
        input_start_date = pd.Timestamp(start_date) - pd.Timedelta(days=input_warmup_days)
    input_end_date = pd.Timestamp(end_date) if end_date is not None else None
    return input_start_date, input_end_date


def compute_gtja_factor_store(
    *,
    processed_dir: Path,
    output_dir: Path,
    registry_name: RegistryName = "research",
    formula_version: str = "gtja191_v1",
    source_dataset_id: str = "csmar_2016_2025",
    benchmark_index_id: str = "000300",
    start_date: str | None = None,
    end_date: str | None = None,
    n_jobs: int = 1,
    factor_ids: list[str] | None = None,
    finalize_existing: bool = False,
    factor_group: str | None = None,
    skip_existing: bool = False,
    price_basis: PriceBasisName = "raw",
    profile: bool = False,
    review_inventory: Path | None = None,
    input_warmup_days: int = 0,
) -> dict[str, object]:
    processed_dir = processed_dir.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    registry = select_registry(
        registry_name,
        review_csv=review_inventory,
        factor_group=factor_group,
    )
    if factor_ids is not None:
        missing = sorted(set(factor_ids) - set(registry))
        if missing:
            raise ValueError(f"unknown factor ids: {missing}")
        registry = {factor_id: registry[factor_id] for factor_id in factor_ids}

    daily_factors_dir = output_dir / "daily_factors"
    metadata_dir = output_dir / "metadata"
    quality_dir = output_dir / "quality"
    profiles_dir = output_dir / "profiles"
    daily_factors_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)
    quality_dir.mkdir(parents=True, exist_ok=True)
    if profile:
        profiles_dir.mkdir(parents=True, exist_ok=True)

    skipped_factor_ids: list[str] = []
    if skip_existing:
        skipped_factor_ids = [
            factor_id for factor_id in registry if _factor_partition_exists(daily_factors_dir, factor_id)
        ]
    if finalize_existing and skip_existing and len(skipped_factor_ids) == len(registry):
        quality_rows, definition_rows = summarize_existing_factor_store(
            daily_factors_dir=daily_factors_dir,
            registry=select_registry(
                registry_name,
                review_csv=review_inventory,
                factor_group=factor_group,
            ),
            formula_version=formula_version,
            source_dataset_id=source_dataset_id,
            n_jobs=n_jobs,
        )
        quality, profile_frame = _write_quality_definition_outputs(
            quality_rows=quality_rows,
            definition_rows=definition_rows,
            quality_dir=quality_dir,
            metadata_dir=metadata_dir,
            profiles_dir=profiles_dir,
            profile=profile,
            factor_group=factor_group,
        )
        previous_summary = _load_previous_summary(metadata_dir)
        price_basis_label = previous_summary.get(
            "price_basis",
            PRICE_BASIS_ASOF_BACKWARD_ADJUSTED if price_basis == "comparable" else PRICE_BASIS_RAW,
        )
        summary = {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "processed_dir": str(processed_dir),
            "output_dir": str(output_dir),
            "registry_name": registry_name,
            "factor_count": len(quality_rows),
            "daily_rows": int(quality["rows"].max()) if len(quality) and "rows" in quality else 0,
            "prepared_input_rows": int(previous_summary.get("prepared_input_rows", 0) or 0),
            "input_start_date": previous_summary.get("input_start_date", ""),
            "input_end_date": previous_summary.get("input_end_date", ""),
            "input_warmup_days": input_warmup_days,
            "symbol_count": int(previous_summary.get("symbol_count", 0) or 0),
            "start_date": str(quality["start_date"].min()) if len(quality) and "start_date" in quality else "",
            "end_date": str(quality["end_date"].max()) if len(quality) and "end_date" in quality else "",
            "formula_version": formula_version,
            "source_dataset_id": source_dataset_id,
            "has_index_daily": bool(previous_summary.get("has_index_daily", False)),
            "n_jobs": n_jobs,
            "factor_ids": sorted(row["factor_id"] for row in definition_rows),
            "finalize_existing": finalize_existing,
            "factor_group": factor_group,
            "skip_existing": skip_existing,
            "skipped_factor_ids": sorted(skipped_factor_ids),
            "skipped_factor_count": len(skipped_factor_ids),
            "price_basis": price_basis_label,
            "profile": profile,
            "profile_factor_count": int(len(profile_frame)),
            "finalize_fast_path": True,
        }
        (metadata_dir / "gtja_factor_store_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return summary

    input_start_date, input_end_date = _resolve_input_window(
        start_date=start_date,
        end_date=end_date,
        input_warmup_days=input_warmup_days,
    )
    daily = load_daily_inputs(
        processed_dir,
        input_start_date=input_start_date,
        input_end_date=input_end_date,
    )
    price_basis_label = PRICE_BASIS_RAW
    price_columns = None
    if price_basis == "comparable":
        daily = apply_asof_comparable_prices(
            daily,
            load_adjust_factor(
                processed_dir,
                input_start_date=input_start_date,
                input_end_date=input_end_date,
            ),
        )
        price_columns = COMPARABLE_PRICE_COLUMNS
        price_basis_label = PRICE_BASIS_ASOF_BACKWARD_ADJUSTED
    elif price_basis != "raw":
        raise ValueError(f"unknown price basis: {price_basis}")
    index_daily = load_index_daily(
        processed_dir,
        input_start_date=input_start_date,
        input_end_date=input_end_date,
    )
    frame = prepare_gtja_daily_inputs(
        daily,
        index_daily,
        benchmark_index_id=benchmark_index_id,
        price_columns=price_columns,
    )
    prepared_input_rows = int(len(frame))
    if start_date is not None:
        frame = frame[frame["trade_date"] >= pd.Timestamp(start_date)].copy()
    if end_date is not None:
        frame = frame[frame["trade_date"] <= pd.Timestamp(end_date)].copy()
    frame = frame.sort_values(["symbol", "trade_date"], ignore_index=True)

    if skip_existing:
        remaining_registry: dict[str, FactorSpec] = {}
        for factor_id, spec in registry.items():
            if factor_id not in skipped_factor_ids:
                remaining_registry[factor_id] = spec
        registry = remaining_registry

    if n_jobs <= 1:
        results = []
        for factor_id, spec in registry.items():
            started = perf_counter()
            quality, definition = _compute_and_write_factor(
                factor_id,
                spec,
                frame,
                daily_factors_dir,
                formula_version,
                source_dataset_id,
            )
            runtime_seconds = perf_counter() - started
            quality["runtime_seconds"] = runtime_seconds
            results.append((quality, definition))
    else:
        results = []
        with ProcessPoolExecutor(
            max_workers=n_jobs,
            initializer=_init_factor_worker,
            initargs=(
                frame,
                daily_factors_dir,
                registry_name,
                formula_version,
                source_dataset_id,
                review_inventory,
                factor_group,
            ),
        ) as executor:
            futures = [executor.submit(_compute_and_write_factor_by_id, factor_id) for factor_id in registry]
            for future in as_completed(futures):
                results.append(future.result())

    if finalize_existing:
        quality_rows, definition_rows = summarize_existing_factor_store(
            daily_factors_dir=daily_factors_dir,
            registry=select_registry(
                registry_name,
                review_csv=review_inventory,
                factor_group=factor_group,
            ),
            formula_version=formula_version,
            source_dataset_id=source_dataset_id,
            n_jobs=n_jobs,
        )
    else:
        quality_rows = [quality for quality, _definition in results]
        definition_rows = [definition for _quality, definition in results]

    quality, _profile_frame = _write_quality_definition_outputs(
        quality_rows=quality_rows,
        definition_rows=definition_rows,
        quality_dir=quality_dir,
        metadata_dir=metadata_dir,
        profiles_dir=profiles_dir,
        profile=profile,
        factor_group=factor_group,
    )

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "processed_dir": str(processed_dir),
        "output_dir": str(output_dir),
        "registry_name": registry_name,
        "factor_count": len(quality_rows),
        "daily_rows": int(len(frame)),
        "prepared_input_rows": prepared_input_rows,
        "input_start_date": str(input_start_date.date()) if input_start_date is not None else "",
        "input_end_date": str(input_end_date.date()) if input_end_date is not None else "",
        "input_warmup_days": input_warmup_days,
        "symbol_count": int(frame["symbol"].nunique()),
        "start_date": str(frame["trade_date"].min().date()) if len(frame) else "",
        "end_date": str(frame["trade_date"].max().date()) if len(frame) else "",
        "formula_version": formula_version,
        "source_dataset_id": source_dataset_id,
        "has_index_daily": index_daily is not None,
        "n_jobs": n_jobs,
        "factor_ids": sorted(registry),
        "finalize_existing": finalize_existing,
        "factor_group": factor_group,
        "skip_existing": skip_existing,
        "skipped_factor_ids": sorted(skipped_factor_ids),
        "skipped_factor_count": len(skipped_factor_ids),
        "price_basis": price_basis_label,
        "profile": profile,
    }
    (metadata_dir / "gtja_factor_store_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def summarize_existing_factor_store(
    *,
    daily_factors_dir: Path,
    registry: dict[str, FactorSpec],
    formula_version: str,
    source_dataset_id: str,
    n_jobs: int = 1,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    tasks: list[tuple[Path, str, str, str]] = []
    for factor_dir in sorted(daily_factors_dir.glob("factor_id=*")):
        if not factor_dir.is_dir():
            continue
        factor_id = factor_dir.name.split("=", 1)[1]
        spec = registry.get(factor_id)
        tasks.append((factor_dir, spec.formula if spec is not None else "", formula_version, source_dataset_id))
    if n_jobs <= 1 or len(tasks) <= 1:
        rows = [_summarize_factor_dir(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=n_jobs) as executor:
            rows = list(executor.map(_summarize_factor_dir, tasks))
    rows = [row for row in rows if row is not None]
    rows.sort(key=lambda item: item[0]["factor_id"])
    quality_rows = [quality for quality, _definition in rows]
    definition_rows = [definition for _quality, definition in rows]
    return quality_rows, definition_rows


def _factor_partition_exists(daily_factors_dir: Path, factor_id: str) -> bool:
    factor_dir = daily_factors_dir / f"factor_id={factor_id}"
    return factor_dir.exists() and any(factor_dir.glob("year=*/part.parquet"))


def _summarize_factor_dir(
    task: tuple[Path, str, str, str],
) -> tuple[dict[str, object], dict[str, object]] | None:
    factor_dir, formula, formula_version, source_dataset_id = task
    factor_id = factor_dir.name.split("=", 1)[1]
    files = sorted(factor_dir.glob("year=*/part.parquet"))
    if not files:
        return None
    frame = pd.concat((pd.read_parquet(path) for path in files), ignore_index=True, sort=False)
    values = pd.to_numeric(frame["factor_value"], errors="coerce")
    finite_values = values[np.isfinite(values)]
    non_null = values.notna()
    quality = {
        "factor_id": factor_id,
        "rows": int(len(values)),
        "non_null_rows": int(non_null.sum()),
        "coverage": float(non_null.mean()) if len(values) else np.nan,
        "mean": float(finite_values.mean()) if len(finite_values) else np.nan,
        "std": float(finite_values.std(ddof=0)) if len(finite_values) else np.nan,
        "min": float(finite_values.min()) if len(finite_values) else np.nan,
        "max": float(finite_values.max()) if len(finite_values) else np.nan,
        "inf_count": int(np.isinf(values).sum()),
        "nan_count": int(values.isna().sum()),
        "start_date": str(pd.to_datetime(frame["trade_date"]).min().date()) if len(frame) else "",
        "end_date": str(pd.to_datetime(frame["trade_date"]).max().date()) if len(frame) else "",
    }
    definition = {
        "factor_id": factor_id,
        "formula": formula,
        "implementation_status": "implemented",
        "formula_version": formula_version,
        "source_dataset_id": source_dataset_id,
    }
    return quality, definition


def _write_quality_definition_outputs(
    *,
    quality_rows: list[dict[str, object]],
    definition_rows: list[dict[str, object]],
    quality_dir: Path,
    metadata_dir: Path,
    profiles_dir: Path,
    profile: bool,
    factor_group: str | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    quality = pd.DataFrame(quality_rows)
    if "factor_id" not in quality.columns:
        quality = pd.DataFrame(
            columns=[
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
                "start_date",
                "end_date",
            ]
        )
    quality = quality.sort_values("factor_id", ignore_index=True)
    quality.to_csv(quality_dir / "daily_factor_quality_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(definition_rows).to_parquet(metadata_dir / "gtja_factor_definitions.parquet", index=False)

    profile_frame = pd.DataFrame()
    if profile:
        profiles_dir.mkdir(parents=True, exist_ok=True)
        profile_columns = [
            column for column in ["factor_id", "runtime_seconds", "rows", "coverage"] if column in quality.columns
        ]
        profile_frame = quality[profile_columns]
        profile_frame.to_csv(profiles_dir / "factor_runtime_summary.csv", index=False, encoding="utf-8-sig")
        if factor_group:
            profile_frame.to_csv(
                profiles_dir / f"factor_runtime_summary_{factor_group}.csv",
                index=False,
                encoding="utf-8-sig",
            )
    return quality, profile_frame


def _load_previous_summary(metadata_dir: Path) -> dict[str, object]:
    path = metadata_dir / "gtja_factor_store_summary.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def _init_factor_worker(
    frame: pd.DataFrame,
    daily_factors_dir: Path,
    registry_name: RegistryName,
    formula_version: str,
    source_dataset_id: str,
    review_inventory: Path | None,
    factor_group: str | None,
) -> None:
    global _WORKER_FRAME
    global _WORKER_DAILY_FACTORS_DIR
    global _WORKER_REGISTRY_NAME
    global _WORKER_FORMULA_VERSION
    global _WORKER_SOURCE_DATASET_ID
    global _WORKER_REVIEW_INVENTORY
    global _WORKER_FACTOR_GROUP

    _WORKER_FRAME = frame
    _WORKER_DAILY_FACTORS_DIR = daily_factors_dir
    _WORKER_REGISTRY_NAME = registry_name
    _WORKER_FORMULA_VERSION = formula_version
    _WORKER_SOURCE_DATASET_ID = source_dataset_id
    _WORKER_REVIEW_INVENTORY = review_inventory
    _WORKER_FACTOR_GROUP = factor_group


def _compute_and_write_factor_by_id(factor_id: str) -> tuple[dict[str, object], dict[str, object]]:
    if (
        _WORKER_FRAME is None
        or _WORKER_DAILY_FACTORS_DIR is None
        or _WORKER_REGISTRY_NAME is None
        or _WORKER_FORMULA_VERSION is None
        or _WORKER_SOURCE_DATASET_ID is None
    ):
        raise RuntimeError("factor worker was not initialized")
    registry = select_registry(
        _WORKER_REGISTRY_NAME,
        review_csv=_WORKER_REVIEW_INVENTORY,
        factor_group=_WORKER_FACTOR_GROUP,
    )
    started = perf_counter()
    quality, definition = _compute_and_write_factor(
        factor_id,
        registry[factor_id],
        _WORKER_FRAME,
        _WORKER_DAILY_FACTORS_DIR,
        _WORKER_FORMULA_VERSION,
        _WORKER_SOURCE_DATASET_ID,
    )
    quality["runtime_seconds"] = perf_counter() - started
    return quality, definition


def _compute_and_write_factor(
    factor_id: str,
    spec: FactorSpec,
    frame: pd.DataFrame,
    daily_factors_dir: Path,
    formula_version: str,
    source_dataset_id: str,
) -> tuple[dict[str, object], dict[str, object]]:
    base = frame[["trade_date", "symbol"]].copy()
    years = frame["trade_date"].dt.year
    raw_values = pd.to_numeric(spec.compute(frame), errors="coerce")
    inf_count = int(np.isinf(raw_values).sum())
    values = raw_values.replace([np.inf, -np.inf], np.nan)
    factor_frame = base.copy()
    factor_frame["factor_id"] = factor_id
    factor_frame["factor_value"] = values
    factor_frame["formula_version"] = formula_version
    factor_frame["source_dataset_id"] = source_dataset_id

    for year in sorted(years.dropna().unique()):
        year_frame = factor_frame.loc[years.eq(year)].copy()
        year_dir = daily_factors_dir / f"factor_id={factor_id}" / f"year={int(year)}"
        year_dir.mkdir(parents=True, exist_ok=True)
        year_frame.to_parquet(year_dir / "part.parquet", index=False)

    finite_values = values[np.isfinite(values)]
    non_null = values.notna()
    quality = {
        "factor_id": factor_id,
        "rows": int(len(values)),
        "non_null_rows": int(non_null.sum()),
        "coverage": float(non_null.mean()) if len(values) else np.nan,
        "mean": float(finite_values.mean()) if len(finite_values) else np.nan,
        "std": float(finite_values.std(ddof=0)) if len(finite_values) else np.nan,
        "min": float(finite_values.min()) if len(finite_values) else np.nan,
        "max": float(finite_values.max()) if len(finite_values) else np.nan,
        "inf_count": inf_count,
        "nan_count": int(values.isna().sum()),
        "start_date": str(frame["trade_date"].min().date()) if len(frame) else "",
        "end_date": str(frame["trade_date"].max().date()) if len(frame) else "",
    }
    definition = {
        "factor_id": factor_id,
        "formula": spec.formula,
        "implementation_status": "implemented",
        "formula_version": formula_version,
        "source_dataset_id": source_dataset_id,
    }
    return quality, definition


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute GTJA factor long-store from cleaned parquet data.")
    parser.add_argument("--processed-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--registry", choices=["smoke", "research", "gtja190_comparable"], default="research")
    parser.add_argument("--formula-version", default="gtja191_v1")
    parser.add_argument("--source-dataset-id", default="csmar_2016_2025")
    parser.add_argument("--benchmark-index-id", default="000300")
    parser.add_argument("--start-date", default=None)
    parser.add_argument("--end-date", default=None)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--factor-ids", default=None, help="Comma-separated factor ids to compute, e.g. Alpha005,Alpha085.")
    parser.add_argument("--finalize-existing", action="store_true", help="Rebuild metadata and quality summary from existing factor partitions after computing selected factors.")
    parser.add_argument("--factor-group", default=None, help="Optional review inventory complexity group to compute.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip factor ids with existing year partitions.")
    parser.add_argument("--price-basis", choices=["raw", "comparable"], default="raw")
    parser.add_argument("--profile", action="store_true", help="Write per-factor runtime profile.")
    parser.add_argument("--review-inventory", type=Path, default=None)
    parser.add_argument("--input-warmup-days", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = compute_gtja_factor_store(
        processed_dir=args.processed_dir,
        output_dir=args.output_dir,
        registry_name=args.registry,
        formula_version=args.formula_version,
        source_dataset_id=args.source_dataset_id,
        benchmark_index_id=args.benchmark_index_id,
        start_date=args.start_date,
        end_date=args.end_date,
        n_jobs=args.n_jobs,
        factor_ids=args.factor_ids.split(",") if args.factor_ids else None,
        finalize_existing=args.finalize_existing,
        factor_group=args.factor_group,
        skip_existing=args.skip_existing,
        price_basis=args.price_basis,
        profile=args.profile,
        review_inventory=args.review_inventory,
        input_warmup_days=args.input_warmup_days,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
