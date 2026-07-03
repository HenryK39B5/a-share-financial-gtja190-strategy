from pathlib import Path

from research.cleaning.build_clean_data import (
    CASHFLOW_FIELD_MAP,
    INCOME_FIELD_MAP,
    discover_raw_sources,
)
from research.cleaning.transforms import clean_report_announcement_frame


def touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("", encoding="utf-8")


def test_discover_raw_sources_finds_csmar_inputs(tmp_path):
    touch(tmp_path / "日个股回报率文件A" / "TRD_Dalyr.xlsx")
    touch(tmp_path / "日个股回报率文件A" / "TRD_Dalyr1.xlsx")
    touch(tmp_path / "日个股回报率文件A" / "TRD_Dalyr[DES][xlsx].txt")
    touch(tmp_path / "利润表195856776" / "FS_Comins.xlsx")
    touch(tmp_path / "资产负债表200020758" / "FS_Combas.xlsx")
    touch(tmp_path / "现金流量表(直接法)195809112" / "FS_Comscfd.xlsx")
    touch(tmp_path / "股票价格复权因子表(日)200123791" / "TRD_AdjustFactor.xlsx")
    touch(tmp_path / "年、中、季报基本情况文件005321182" / "IAR_Rept.xlsx")
    touch(tmp_path / "指数日行情" / "国内指数日行情文件A" / "IDX_Idxtrd.xlsx")
    touch(tmp_path / "指数日行情" / "国内指数日行情文件B" / "IDX_Idxtrd.xlsx")

    sources = discover_raw_sources(tmp_path)

    assert [path.name for path in sources.daily_files] == ["TRD_Dalyr.xlsx", "TRD_Dalyr1.xlsx"]
    assert sources.income_file.name == "FS_Comins.xlsx"
    assert sources.balance_file.name == "FS_Combas.xlsx"
    assert sources.cashflow_file.name == "FS_Comscfd.xlsx"
    assert sources.adjust_factor_file.name == "TRD_AdjustFactor.xlsx"
    assert sources.report_announcement_file.name == "IAR_Rept.xlsx"
    assert [path.name for path in sources.index_daily_files] == ["IDX_Idxtrd.xlsx", "IDX_Idxtrd.xlsx"]


def test_financial_field_maps_use_csmar_statement_descriptions():
    assert INCOME_FIELD_MAP["B001000000"] == "total_profit"
    assert CASHFLOW_FIELD_MAP["C001000000"] == "net_operating_cash_flow"
    assert CASHFLOW_FIELD_MAP["C001100000"] == "operating_cash_inflow_total"
    assert CASHFLOW_FIELD_MAP["C001200000"] == "operating_cash_outflow_total"


def test_clean_report_announcement_frame_uses_announce_date(tmp_path):
    raw = __import__("pandas").DataFrame(
        {
            "Stkcd": [1],
            "Stknme": ["平安银行"],
            "Reptyp": [4],
            "Accper": ["2020-12-31"],
            "Sctcd": [2],
            "Annodt": ["2021-03-15"],
            "Annowk": [1],
            "Annopub": [1],
            "Profita": [10.0],
            "Profitb": [11.0],
            "Asseta": [1.1],
            "Assetb": [1.2],
            "Erana": [0.1],
            "Eranb": [0.2],
        }
    )

    cleaned = clean_report_announcement_frame(raw)

    assert cleaned.to_dict("records") == [
        {
            "symbol": "000001",
            "short_name": "平安银行",
            "report_type": 4,
            "period_end": __import__("pandas").Timestamp("2020-12-31"),
            "announce_date": __import__("pandas").Timestamp("2021-03-15"),
            "visible_at": __import__("pandas").Timestamp("2021-03-16"),
            "announce_weekday": 1,
            "publication_id": 1,
            "profit_before_adjustment": 10.0,
            "profit_after_adjustment": 11.0,
            "equity_per_share_before_adjustment": 1.1,
            "equity_per_share_after_adjustment": 1.2,
            "eps_before_adjustment": 0.1,
            "eps_after_adjustment": 0.2,
        }
    ]
