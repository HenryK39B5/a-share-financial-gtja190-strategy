from __future__ import annotations

import pandas as pd
import pytest

from research.panels.modeling_panel import build_modeling_panel
from research.panels.modeling_panel import build_modeling_panel_from_parquet


def test_build_modeling_panel_uses_total_return_label_and_signal_date_financial_pit():
    daily = pd.DataFrame(
        {
            "trade_date": pd.to_datetime(
                [
                    "2021-01-28",
                    "2021-01-29",
                    "2021-02-01",
                    "2021-02-25",
                    "2021-02-26",
                    "2021-01-28",
                    "2021-01-29",
                    "2021-02-01",
                    "2021-02-25",
                    "2021-02-26",
                ]
            ),
            "symbol": ["000001"] * 5 + ["000002"] * 5,
            "return_with_dividend": [0.0, 0.5, 0.10, 0.0, 0.20, 0.0, 0.0, -0.10, 0.0, 0.10],
            "return_without_dividend": [0.0] * 10,
            "amount": [100.0] * 10,
            "total_market_value": [300.0] * 10,
            "float_market_value": [200.0] * 10,
            "is_normal_trade": [True] * 10,
            "close": [10.0] * 10,
        }
    )
    gtja = pd.DataFrame(
        {
            "holding_period_id": ["2021-01", "2021-01", "2021-02", "2021-02"],
            "signal_date": pd.to_datetime(["2021-01-28", "2021-01-28", "2021-02-25", "2021-02-25"]),
            "rebalance_date": pd.to_datetime(["2021-01-29", "2021-01-29", "2021-02-26", "2021-02-26"]),
            "symbol": ["000001", "000002", "000001", "000002"],
            "Alpha001": [1.0, 2.0, 3.0, 4.0],
        }
    )
    financial = pd.DataFrame(
        {
            "symbol": ["000001", "000001", "000002"],
            "period_end": pd.to_datetime(["2020-09-30", "2020-12-31", "2020-12-31"]),
            "visible_at": pd.to_datetime(["2020-10-30", "2021-01-29", "2021-01-20"]),
            "net_profit": [10.0, 30.0, 20.0],
            "operating_revenue": [100.0, 100.0, 100.0],
            "net_operating_cash_flow": [12.0, 33.0, 24.0],
            "total_liabilities": [40.0, 30.0, 50.0],
            "total_assets": [100.0, 100.0, 100.0],
            "total_current_assets": [60.0, 70.0, 80.0],
            "total_current_liabilities": [30.0, 35.0, 40.0],
            "cash_and_deposits": [20.0, 30.0, 40.0],
            "inventory": [10.0, 10.0, 10.0],
            "accounts_receivable": [5.0, 6.0, 7.0],
            "total_equity": [60.0, 70.0, 50.0],
        }
    )

    panel = build_modeling_panel(
        daily=daily,
        gtja_features=gtja,
        financial_statements=financial,
        min_total_market_value=0.0,
        min_adv20_amount=0.0,
        min_trade_days_20=1,
    )

    jan_000001 = panel[(panel["holding_period_id"] == "2021-01") & (panel["symbol"] == "000001")].iloc[0]
    assert jan_000001["next_rebalance_date"].strftime("%Y-%m-%d") == "2021-02-26"
    assert jan_000001["next_period_return_total_csmar"] == pytest.approx(0.32)
    assert jan_000001["financial_net_margin"] == pytest.approx(0.10)
    assert jan_000001["financial_period_end"].strftime("%Y-%m-%d") == "2020-09-30"
    assert jan_000001["is_model_universe"] is True

    feb_000001 = panel[(panel["holding_period_id"] == "2021-02") & (panel["symbol"] == "000001")].iloc[0]
    assert pd.isna(feb_000001["next_period_return_total_csmar"])
    assert feb_000001["financial_net_margin"] == pytest.approx(0.30)
    assert feb_000001["financial_period_end"].strftime("%Y-%m-%d") == "2020-12-31"

    jan_000002 = panel[(panel["holding_period_id"] == "2021-01") & (panel["symbol"] == "000002")].iloc[0]
    assert jan_000002["next_period_return_total_csmar"] == pytest.approx(-0.01)
    assert jan_000002["financial_cash_flow_to_profit"] == pytest.approx(1.2)


def test_build_modeling_panel_from_parquet_normalizes_financial_report_type_keys(tmp_path):
    processed_dir = tmp_path / "processed"
    daily_dir = processed_dir / "daily_returns_parts"
    daily_dir.mkdir(parents=True)
    output_dir = tmp_path / "modeling"
    gtja_path = tmp_path / "feature_matrix.parquet"

    pd.DataFrame(
        {
            "trade_date": pd.to_datetime(["2021-01-28", "2021-01-29", "2021-02-25", "2021-02-26"]),
            "symbol": ["000001"] * 4,
            "return_with_dividend": [0.0, 0.0, 0.0, 0.1],
            "return_without_dividend": [0.0] * 4,
            "amount": [100.0] * 4,
            "total_market_value": [300.0] * 4,
            "float_market_value": [200.0] * 4,
            "is_normal_trade": [True] * 4,
            "close": [10.0] * 4,
        }
    ).to_parquet(daily_dir / "part.parquet", index=False)
    pd.DataFrame(
        {
            "holding_period_id": ["2021-01", "2021-02"],
            "signal_date": pd.to_datetime(["2021-01-28", "2021-02-25"]),
            "rebalance_date": pd.to_datetime(["2021-01-29", "2021-02-26"]),
            "symbol": ["000001", "000001"],
            "Alpha001": [1.0, 2.0],
        }
    ).to_parquet(gtja_path, index=False)
    pd.DataFrame(
        {
            "symbol": ["000001"],
            "period_end": pd.to_datetime(["2020-12-31"]),
            "report_type": ["4"],
            "announce_date": pd.to_datetime(["2021-01-20"]),
            "visible_at": pd.to_datetime(["2021-01-20"]),
        }
    ).to_parquet(processed_dir / "report_announcement.parquet", index=False)
    statement_common = {
        "symbol": ["000001"],
        "period_end": pd.to_datetime(["2020-12-31"]),
        "report_type": [4],
    }
    pd.DataFrame({**statement_common, "net_profit": [10.0], "operating_revenue": [100.0]}).to_parquet(
        processed_dir / "income_statement.parquet", index=False
    )
    pd.DataFrame({**statement_common, "total_assets": [100.0], "total_liabilities": [40.0]}).to_parquet(
        processed_dir / "balance_sheet.parquet", index=False
    )
    pd.DataFrame({**statement_common, "net_operating_cash_flow": [12.0]}).to_parquet(
        processed_dir / "cashflow_direct.parquet", index=False
    )

    summary = build_modeling_panel_from_parquet(
        processed_dir=processed_dir,
        gtja_feature_path=gtja_path,
        output_dir=output_dir,
        min_total_market_value=0.0,
        min_adv20_amount=0.0,
        min_trade_days_20=1,
    )

    panel = pd.read_parquet(output_dir / "modeling_panel.parquet")
    quality = pd.read_csv(output_dir / "quality" / "modeling_panel_quality_summary.csv")
    assert summary["rows"] == 2
    assert panel.loc[0, "financial_net_margin"] == pytest.approx(0.1)
    assert quality.set_index("metric").loc["financial_visible_at_violation_count", "value"] == 0.0
