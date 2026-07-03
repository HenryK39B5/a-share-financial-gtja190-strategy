from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Sequence

import pandas as pd

from research.cleaning.transforms import (
    clean_adjust_factor_frame,
    clean_daily_frame,
    clean_financial_frame,
    clean_index_daily_frame,
    clean_report_announcement_frame,
)


INCOME_FIELD_MAP = {
    "B001100000": "total_operating_revenue",
    "B001101000": "operating_revenue",
    "B001200000": "total_operating_cost",
    "B001300000": "operating_profit",
    "B001000000": "total_profit",
    "B001400000": "non_operating_income",
    "B002000000": "net_profit",
    "B002000101": "net_profit_parent",
    "B003000000": "basic_eps",
}

REPORT_ANNOUNCEMENT_FIELD_MAP = {
    "Reptyp": "report_type",
    "Accper": "period_end",
    "Annodt": "announce_date",
    "Annopub": "publication_id",
    "Annowk": "announce_weekday",
    "Profita": "profit_before_adjustment",
    "Profitb": "profit_after_adjustment",
    "Asseta": "equity_per_share_before_adjustment",
    "Assetb": "equity_per_share_after_adjustment",
    "Erana": "eps_before_adjustment",
    "Eranb": "eps_after_adjustment",
}

BALANCE_FIELD_MAP = {
    "A001101000": "cash_and_deposits",
    "A001111000": "accounts_receivable",
    "A001123000": "inventory",
    "A001100000": "total_current_assets",
    "A001000000": "total_assets",
    "A002100000": "total_current_liabilities",
    "A002000000": "total_liabilities",
    "A003000000": "total_equity",
}

CASHFLOW_FIELD_MAP = {
    "C001001000": "cash_received_from_sales",
    "C001100000": "operating_cash_inflow_total",
    "C001200000": "operating_cash_outflow_total",
    "C001000000": "net_operating_cash_flow",
    "C002000000": "net_investing_cash_flow",
    "C003000000": "net_financing_cash_flow",
}


@dataclass(frozen=True)
class RawSources:
    daily_files: tuple[Path, ...]
    income_file: Path
    balance_file: Path
    cashflow_file: Path
    adjust_factor_file: Path
    report_announcement_file: Path
    index_daily_files: tuple[Path, ...]


def discover_raw_sources(raw_dir: Path) -> RawSources:
    files = sorted(path for path in raw_dir.rglob("*.xlsx") if "[DES]" not in path.name)
    daily_files = tuple(
        path
        for path in files
        if path.name.startswith("TRD_Dalyr") and re.search(r"日个股回报率文件", str(path.parent))
    )
    index_daily_files = tuple(path for path in files if path.name == "IDX_Idxtrd.xlsx")
    return RawSources(
        daily_files=daily_files,
        income_file=_single(files, "FS_Comins.xlsx"),
        balance_file=_single(files, "FS_Combas.xlsx"),
        cashflow_file=_single(files, "FS_Comscfd.xlsx"),
        adjust_factor_file=_single(files, "TRD_AdjustFactor.xlsx"),
        report_announcement_file=_single(files, "IAR_Rept.xlsx"),
        index_daily_files=index_daily_files,
    )


def _single(files: Sequence[Path], name: str) -> Path:
    matches = [path for path in files if path.name == name]
    if len(matches) != 1:
        raise FileNotFoundError(f"expected exactly one {name}, found {len(matches)}")
    return matches[0]


def read_csmar_excel(path: Path, *, nrows: int | None = None) -> pd.DataFrame:
    return pd.read_excel(path, engine="calamine", skiprows=[1, 2], nrows=nrows)


def write_daily_files(
    daily_files: Sequence[Path],
    output_dir: Path,
    *,
    limit_rows: int | None,
) -> list[dict[str, object]]:
    daily_dir = output_dir / "daily_returns_parts"
    daily_dir.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, object]] = []
    for index, path in enumerate(daily_files, start=1):
        raw = read_csmar_excel(path, nrows=limit_rows)
        cleaned = clean_daily_frame(raw)
        output_file = daily_dir / f"{path.stem}_{index:02d}.parquet"
        cleaned.to_parquet(output_file, index=False)
        summaries.append(_frame_summary("daily_returns", path, output_file, cleaned))
    return summaries


def write_financial_file(
    path: Path,
    output_dir: Path,
    *,
    statement_type: str,
    field_map: dict[str, str],
    filename: str,
    limit_rows: int | None,
) -> dict[str, object]:
    raw = read_csmar_excel(path, nrows=limit_rows)
    cleaned = clean_financial_frame(raw, statement_type=statement_type, field_map=field_map)
    output_file = output_dir / filename
    cleaned.to_parquet(output_file, index=False)
    return _frame_summary(statement_type, path, output_file, cleaned)


def write_adjust_factor_file(
    path: Path,
    output_dir: Path,
    *,
    limit_rows: int | None,
) -> dict[str, object]:
    raw = read_csmar_excel(path, nrows=limit_rows)
    cleaned = clean_adjust_factor_frame(raw)
    output_file = output_dir / "adjust_factor.parquet"
    cleaned.to_parquet(output_file, index=False)
    return _frame_summary("adjust_factor", path, output_file, cleaned)


def write_report_announcement_file(
    path: Path,
    output_dir: Path,
    *,
    limit_rows: int | None,
) -> dict[str, object]:
    raw = read_csmar_excel(path, nrows=limit_rows)
    cleaned = clean_report_announcement_frame(raw)
    output_file = output_dir / "report_announcement.parquet"
    cleaned.to_parquet(output_file, index=False)
    return _frame_summary("report_announcement", path, output_file, cleaned)


def write_index_daily_file(
    paths: Sequence[Path],
    output_dir: Path,
    *,
    limit_rows: int | None,
) -> dict[str, object]:
    frames = [clean_index_daily_frame(read_csmar_excel(path, nrows=limit_rows)) for path in paths]
    cleaned = pd.concat(frames, ignore_index=True, sort=False)
    cleaned = cleaned.drop_duplicates(subset=["index_id", "trade_date"]).sort_values(
        ["index_id", "trade_date"], ignore_index=True
    )
    output_file = output_dir / "index_daily.parquet"
    cleaned.to_parquet(output_file, index=False)
    return _frame_summary("index_daily", paths[0] if paths else Path(""), output_file, cleaned)


def build_clean_data(raw_dir: Path, output_dir: Path, *, limit_rows: int | None = None) -> dict:
    raw_dir = raw_dir.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    sources = discover_raw_sources(raw_dir)
    summaries = []
    summaries.extend(write_daily_files(sources.daily_files, output_dir, limit_rows=limit_rows))
    summaries.append(
        write_financial_file(
            sources.income_file,
            output_dir,
            statement_type="income",
            field_map=INCOME_FIELD_MAP,
            filename="income_statement.parquet",
            limit_rows=limit_rows,
        )
    )
    summaries.append(
        write_financial_file(
            sources.balance_file,
            output_dir,
            statement_type="balance",
            field_map=BALANCE_FIELD_MAP,
            filename="balance_sheet.parquet",
            limit_rows=limit_rows,
        )
    )
    summaries.append(
        write_financial_file(
            sources.cashflow_file,
            output_dir,
            statement_type="cashflow_direct",
            field_map=CASHFLOW_FIELD_MAP,
            filename="cashflow_direct.parquet",
            limit_rows=limit_rows,
        )
    )
    summaries.append(
        write_adjust_factor_file(sources.adjust_factor_file, output_dir, limit_rows=limit_rows)
    )
    summaries.append(
        write_report_announcement_file(
            sources.report_announcement_file, output_dir, limit_rows=limit_rows
        )
    )
    if sources.index_daily_files:
        summaries.append(
            write_index_daily_file(
                sources.index_daily_files,
                output_dir,
                limit_rows=limit_rows,
            )
        )

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "raw_dir": str(raw_dir),
        "output_dir": str(output_dir),
        "limit_rows": limit_rows,
        "sources": {
            "daily_files": [str(path) for path in sources.daily_files],
            "income_file": str(sources.income_file),
            "balance_file": str(sources.balance_file),
            "cashflow_file": str(sources.cashflow_file),
            "adjust_factor_file": str(sources.adjust_factor_file),
            "report_announcement_file": str(sources.report_announcement_file),
            "index_daily_files": [str(path) for path in sources.index_daily_files],
        },
        "tables": summaries,
    }
    (output_dir / "data_quality_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "data_quality_summary.md").write_text(
        render_markdown_summary(summary),
        encoding="utf-8",
    )
    return summary


def _frame_summary(
    table: str,
    source_file: Path,
    output_file: Path,
    frame: pd.DataFrame,
) -> dict[str, object]:
    summary: dict[str, object] = {
        "table": table,
        "source_file": str(source_file),
        "output_file": str(output_file),
        "rows": int(len(frame)),
        "columns": list(frame.columns),
    }
    if "symbol" in frame.columns:
        summary["securities"] = int(frame["symbol"].nunique())
    if "trade_date" in frame.columns and len(frame) > 0:
        summary["min_trade_date"] = str(frame["trade_date"].min().date())
        summary["max_trade_date"] = str(frame["trade_date"].max().date())
    if "period_end" in frame.columns and len(frame) > 0:
        summary["min_period_end"] = str(frame["period_end"].min().date())
        summary["max_period_end"] = str(frame["period_end"].max().date())
    return summary


def render_markdown_summary(summary: dict) -> str:
    lines = [
        "# 数据清洗质量摘要",
        "",
        f"- 生成时间：{summary['created_at']}",
        f"- 原始目录：`{summary['raw_dir']}`",
        f"- 输出目录：`{summary['output_dir']}`",
        f"- 单文件行数限制：`{summary['limit_rows']}`",
        "",
        "| 表 | 行数 | 证券数 | 日期范围 | 输出 |",
        "| --- | ---: | ---: | --- | --- |",
    ]
    for item in summary["tables"]:
        start = item.get("min_trade_date") or item.get("min_period_end") or ""
        end = item.get("max_trade_date") or item.get("max_period_end") or ""
        date_range = f"{start} 至 {end}" if start or end else ""
        lines.append(
            "| {table} | {rows} | {securities} | {date_range} | `{output}` |".format(
                table=item["table"],
                rows=item["rows"],
                securities=item.get("securities", ""),
                date_range=date_range,
                output=item["output_file"],
            )
        )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean CSMAR Excel files into parquet datasets.")
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit-rows", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = build_clean_data(args.raw_dir, args.output_dir, limit_rows=args.limit_rows)
    print(render_markdown_summary(summary))


if __name__ == "__main__":
    main()
