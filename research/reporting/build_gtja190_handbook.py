from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.factors.gtja_calculator import build_research_factor_registry

OUTPUT = ROOT / "docs" / "gtja190_factor_handbook.md"

FIELD_PATTERN = re.compile(r"\b(CLOSE|OPEN|HIGH|LOW|VOLUME|VOL|AMOUNT|VWAP|RET|BENCHMARKINDEXCLOSE|BENCHMARKINDEXOPEN)\b")
OPERATOR_PATTERN = re.compile(
    r"\b(RANK|TSRANK|CORR|COVARIANCE|COV|DELTA|DELAY|SUM|MEAN|STD|STDDEV|TSMIN|TSMAX|MIN|MAX|"
    r"DECAYLINEAR|SMA|WMA|REGBETA|COUNT|SUMIF|SUMAC|PROD|HIGHDAY|LOWDAY|FILTER|SIGNEDPOWER)\b"
)

FAMILY_RULES = [
    ("volume", "Volume and liquidity"),
    ("amount", "Volume and liquidity"),
    ("vwap", "VWAP and price deviation"),
    ("corr", "Price-volume correlation"),
    ("cov", "Price-volume correlation"),
    ("rank", "Cross-sectional rank"),
    ("ret", "Return reversal or momentum"),
    ("delay", "Momentum or reversal"),
    ("mean", "Moving-average trend"),
    ("std", "Volatility"),
]

NOTES = {
    "Alpha054": "The original table omits the STD window; this implementation uses a 10-day window consistent with the companion correlation term.",
    "Alpha075": "Uses benchmark index open/close fields.",
    "Alpha149": "Uses benchmark down-market filtering and regression beta.",
    "Alpha181": "Uses benchmark mean-adjusted index terms.",
    "Alpha182": "Uses benchmark open/close direction agreement.",
    "Alpha157": "Implemented as a runnable approximation of a compact nested expression; monitor coverage and outliers.",
    "Alpha165": "SUMAC expression follows an oscillator-style interpretation.",
    "Alpha183": "SUMAC expression follows an oscillator-style interpretation.",
}


def compact(values: set[str]) -> str:
    return ", ".join(sorted(values)) if values else "derived"


def family_for(formula: str) -> str:
    lower = formula.lower()
    for token, family in FAMILY_RULES:
        if token in lower:
            return family
    return "Price action"


def main() -> None:
    registry = build_research_factor_registry()
    rows = []
    for factor_id, spec in sorted(registry.items()):
        formula = spec.formula
        fields = set(FIELD_PATTERN.findall(formula.upper()))
        operators = set(OPERATOR_PATTERN.findall(formula.upper()))
        rows.append(
            "| {factor} | {family} | {fields} | {operators} | implemented | {notes} |".format(
                factor=factor_id,
                family=family_for(formula),
                fields=compact(fields),
                operators=compact(operators),
                notes=NOTES.get(factor_id, "Comparable-price implementation."),
            )
        )

    body = "\n".join(rows)
    OUTPUT.write_text(
        f"""# GTJA190 Factor Handbook

## Scope

This handbook summarizes the 190 GTJA price-volume factors implemented in this repository. The original GTJA factor system contains 191 numbered alphas; this project implements 190 comparable-price factors and excludes Alpha030 because it requires external style factor returns.

The table is intentionally compact. It is a public implementation guide, not a redistribution of the original research report. For exact implementation details, read `research/factors/gtja_calculator.py` and the unit tests under `tests/`.

## Formula Families

The implemented factors mainly fall into these families:

- Price reversal and momentum based on lagged close, open, high, and low values.
- Volume and liquidity pressure using volume, amount, ADV-style rolling averages, and VWAP.
- Price-volume correlation and covariance signals.
- Moving-average, volatility, and oscillator-style indicators.
- Benchmark-conditional factors using CSI 300 index open/close fields where required.

## Factor Table

| Factor | Family | Main Fields | Main Operators | Implementation Status | Notes |
| --- | --- | --- | --- | --- | --- |
{body}

## Excluded Factor

Alpha030 is excluded because it requires external style factor returns such as MKT, SMB, and HML, which are outside the unified data pipeline used in this project.

## Reading The Formulas

The code computes factors on comparable prices for signal generation. Raw prices remain relevant for trading execution, while factor windows are adjusted with price-adjustment factors to reduce distortions from splits and corporate actions.

Most GTJA formulas combine cross-sectional ranking with rolling time-series operators. This means a factor value should be read as a relative signal within the investable universe at a specific signal date, not as an absolute valuation metric.
""",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
