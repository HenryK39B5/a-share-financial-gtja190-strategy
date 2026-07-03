from __future__ import annotations

import pandas as pd


def build_monthly_financial_snapshot(
    announcements: pd.DataFrame,
    month_ends: pd.Series | pd.DatetimeIndex,
) -> pd.DataFrame:
    frame = announcements.copy()
    if "visible_at" not in frame.columns:
        frame["visible_at"] = frame["announce_date"]
    frame["announce_date"] = pd.to_datetime(frame["announce_date"], errors="coerce")
    frame["visible_at"] = pd.to_datetime(frame["visible_at"], errors="coerce")
    frame["period_end"] = pd.to_datetime(frame["period_end"], errors="coerce")
    frame = frame.sort_values(["symbol", "visible_at", "period_end"]).copy()

    month_ends = pd.to_datetime(month_ends, errors="coerce")
    snapshots = []
    for month_end in month_ends:
        visible = frame[frame["visible_at"] <= month_end].copy()
        if visible.empty:
            continue
        latest = visible.groupby("symbol", as_index=False).tail(1).copy()
        latest["month_end"] = month_end
        snapshots.append(latest)
    if not snapshots:
        return pd.DataFrame(columns=list(frame.columns) + ["month_end"])
    result = pd.concat(snapshots, ignore_index=True)
    return result.sort_values(["month_end", "symbol"], ignore_index=True)


def align_financial_statements_to_announcements(
    statements: pd.DataFrame,
    announcements: pd.DataFrame,
) -> pd.DataFrame:
    frame = statements.copy()
    ann = announcements.copy()
    frame["period_end"] = pd.to_datetime(frame["period_end"], errors="coerce")
    ann["period_end"] = pd.to_datetime(ann["period_end"], errors="coerce")
    ann["announce_date"] = pd.to_datetime(ann["announce_date"], errors="coerce")
    if "visible_at" in ann.columns:
        ann["visible_at"] = pd.to_datetime(ann["visible_at"], errors="coerce")
    else:
        ann["visible_at"] = ann["announce_date"]
    merged = frame.merge(
        ann[["symbol", "period_end", "announce_date", "visible_at"]],
        on=["symbol", "period_end"],
        how="left",
        suffixes=("", "_announcement"),
    )
    return merged.sort_values(["symbol", "period_end"], ignore_index=True)


def assemble_monthly_financial_snapshot(
    statements: pd.DataFrame,
    announcements: pd.DataFrame,
    month_ends: pd.Series | pd.DatetimeIndex,
) -> pd.DataFrame:
    frame = align_financial_statements_to_announcements(statements, announcements)
    return build_monthly_financial_snapshot(frame, month_ends)
