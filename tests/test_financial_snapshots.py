import pandas as pd

from research.panels.financial import build_monthly_financial_snapshot
from research.panels.financial import align_financial_statements_to_announcements


def test_build_monthly_financial_snapshot_uses_latest_announced_report():
    announcements = pd.DataFrame(
        {
            "symbol": ["000001", "000001", "000001"],
            "period_end": pd.to_datetime(["2020-09-30", "2020-12-31", "2020-12-31"]),
            "announce_date": pd.to_datetime(["2020-10-28", "2021-03-15", "2021-04-01"]),
            "statement_type": ["income", "income", "income"],
            "net_profit": [10.0, 20.0, 21.0],
        }
    )
    month_ends = pd.to_datetime(["2020-10-31", "2021-03-31", "2021-04-30"])

    snapshot = build_monthly_financial_snapshot(announcements, month_ends)

    assert snapshot.loc[0, "net_profit"] == 10.0
    assert snapshot.loc[1, "net_profit"] == 20.0
    assert snapshot.loc[2, "net_profit"] == 21.0


def test_align_financial_statements_to_announcements_merges_announce_date():
    statements = pd.DataFrame(
        {
            "symbol": ["000001"],
            "period_end": pd.to_datetime(["2020-12-31"]),
            "net_profit": [20.0],
        }
    )
    announcements = pd.DataFrame(
        {
            "symbol": ["000001"],
            "period_end": pd.to_datetime(["2020-12-31"]),
            "announce_date": pd.to_datetime(["2021-03-15"]),
        }
    )

    aligned = align_financial_statements_to_announcements(statements, announcements)

    assert aligned.loc[0, "announce_date"] == pd.Timestamp("2021-03-15")
