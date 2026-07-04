from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.factors.gtja_calculator import build_research_factor_registry

OUTPUT = ROOT / "docs" / "04A_GTJA190因子实现长表.md"

FIELD_PATTERN = re.compile(r"\b(CLOSE|OPEN|HIGH|LOW|VOLUME|VOL|AMOUNT|VWAP|RET|BENCHMARKINDEXCLOSE|BENCHMARKINDEXOPEN)\b")
OPERATOR_PATTERN = re.compile(
    r"\b(RANK|TSRANK|CORR|COVARIANCE|COV|DELTA|DELAY|SUM|MEAN|STD|STDDEV|TSMIN|TSMAX|MIN|MAX|"
    r"DECAYLINEAR|SMA|WMA|REGBETA|COUNT|SUMIF|SUMAC|PROD|HIGHDAY|LOWDAY|FILTER|SIGNEDPOWER)\b"
)

FAMILY_RULES = [
    ("volume", "成交量与流动性"),
    ("amount", "成交量与流动性"),
    ("vwap", "VWAP 偏离"),
    ("corr", "价量相关性"),
    ("cov", "价量相关性"),
    ("rank", "截面排序"),
    ("ret", "收益反转或动量"),
    ("delay", "动量或反转"),
    ("mean", "均线趋势"),
    ("std", "波动率"),
]

NOTES = {
    "Alpha054": "原表未显式给出 STD 窗口；实现中采用与同式相关项一致的 10 日窗口。",
    "Alpha075": "使用基准指数开盘价和收盘价字段。",
    "Alpha149": "使用基准下跌市场过滤和回归 beta。",
    "Alpha181": "使用基准指数均值调整项。",
    "Alpha182": "使用个股与基准指数开收盘方向一致性。",
    "Alpha157": "对紧凑嵌套表达式采用可运行近似实现；需要关注覆盖率和极值。",
    "Alpha165": "SUMAC 表达式按振荡器语义解释。",
    "Alpha183": "SUMAC 表达式按振荡器语义解释。",
}


def compact(values: set[str]) -> str:
    return ", ".join(sorted(values)) if values else "派生"


def family_for(formula: str) -> str:
    lower = formula.lower()
    for token, family in FAMILY_RULES:
        if token in lower:
            return family
    return "价格行为"


def main() -> None:
    registry = build_research_factor_registry()
    rows = []
    for factor_id, spec in sorted(registry.items()):
        formula = spec.formula
        fields = set(FIELD_PATTERN.findall(formula.upper()))
        operators = set(OPERATOR_PATTERN.findall(formula.upper()))
        rows.append(
            "| {factor} | {family} | {fields} | {operators} | 已实现 | {notes} |".format(
                factor=factor_id,
                family=family_for(formula),
                fields=compact(fields),
                operators=compact(operators),
                notes=NOTES.get(factor_id, "可比价格版本。"),
            )
        )

    body = "\n".join(rows)
    OUTPUT.write_text(
        f"""# 04A GTJA190 因子实现长表

这张表汇总公开代码中已经实现的 190 个 GTJA 量价因子。它用于复盘字段依赖、主要算子和实现备注，不替代原始研究资料，也不重新发布原始公式来源。

## 范围

原始 GTJA 因子体系包含 191 个编号因子。本项目实现 190 个，并排除 `Alpha030`。排除原因是它需要 MKT、SMB、HML 等外部风格因子收益，不属于本项目统一数据管线。

代码实现见 `research/factors/gtja_calculator.py`，相关测试见 `tests/test_gtja_calculator.py` 和 `tests/test_gtja_operators.py`。

## 因子表

| 因子 | 因子族 | 主要字段 | 主要算子 | 实现状态 | 备注 |
| --- | --- | --- | --- | --- | --- |
{body}

---

上一章：[04 GTJA190 量价因子体系](04_GTJA190量价因子体系.md)  
下一章：[05 LightGBM 横截面排序](05_LightGBM横截面排序.md)  
返回：[文档目录](README.md)
""",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
