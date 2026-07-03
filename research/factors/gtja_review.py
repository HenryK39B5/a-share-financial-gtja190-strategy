from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


VISUAL_RISK_TOKENS = (
    "DELAT",
    "COVIANCE",
    "BANCHMARK",
    "VDELAY",
    "REGRESI",
    "CLOSE E",
    "DELA Y",
    "数据来源",
    "STEP1",
)
SPECIAL_OPERATORS = ("SELF", "FILTER", "SUMAC", "PROD", "SUMIF", "REGBETA")
EXTERNAL_DATA_FACTORS = {"Alpha030"}
INDEX_DAILY_FACTORS = {"Alpha075", "Alpha149", "Alpha181", "Alpha182"}


def normalize_factor_id(alpha: str) -> str:
    number = int(str(alpha).replace("Alpha", "").strip())
    return f"Alpha{number:03d}"


def formula_has_balanced_parentheses(formula: str) -> bool:
    balance = 0
    for char in formula:
        if char == "(":
            balance += 1
        elif char == ")":
            balance -= 1
        if balance < 0:
            return False
    return balance == 0


def build_review_inventory(source_csv: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with source_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            factor_id = normalize_factor_id(str(raw["alpha"]))
            formula = str(raw.get("formula") or "").strip()
            formula_upper = formula.upper()
            dependencies = [
                item.strip().upper()
                for item in str(raw.get("deps") or "").split(",")
                if item.strip()
            ]
            operator_dependencies = [
                operator for operator in SPECIAL_OPERATORS if operator in formula_upper
            ]
            risk_reasons = _risk_reasons(
                formula=formula,
                formula_upper=formula_upper,
                operator_dependencies=operator_dependencies,
            )
            requires_visual_check = bool(risk_reasons)
            if factor_id in EXTERNAL_DATA_FACTORS:
                review_status = "external_data_required"
            elif requires_visual_check:
                review_status = "needs_visual_check"
            else:
                review_status = "review_passed"
            rows.append(
                {
                    "factor_id": factor_id,
                    "source_status": str(raw.get("status") or ""),
                    "raw_formula": formula,
                    "normalized_formula": formula,
                    "dependencies": "|".join(dependencies),
                    "operator_dependencies": "|".join(operator_dependencies),
                    "review_status": review_status,
                    "implementation_status": "pending",
                    "complexity_group": _infer_complexity_group(
                        formula_upper=formula_upper,
                        operator_dependencies=operator_dependencies,
                    ),
                    "requires_visual_check": requires_visual_check,
                    "risk_reasons": "|".join(risk_reasons),
                    "requires_index_daily": factor_id in INDEX_DAILY_FACTORS,
                    "review_notes": str(raw.get("review_notes") or ""),
                    "source_ref": str(source_csv),
                }
            )
    return rows


def write_review_inventory(source_csv: Path, output_csv: Path, output_json: Path) -> None:
    rows = build_review_inventory(source_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0]) if rows else []
    with output_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    output_json.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


def _risk_reasons(
    *,
    formula: str,
    formula_upper: str,
    operator_dependencies: list[str],
) -> list[str]:
    reasons: list[str] = []
    for token in VISUAL_RISK_TOKENS:
        if token in formula_upper:
            reasons.append(f"ocr_token:{token}")
    if not formula_has_balanced_parentheses(formula):
        reasons.append("unbalanced_parentheses")
    if operator_dependencies:
        reasons.append("special_operator")
    return reasons


def _infer_complexity_group(
    *,
    formula_upper: str,
    operator_dependencies: list[str],
) -> str:
    if operator_dependencies or "REG" in formula_upper or "BENCHMARK" in formula_upper:
        return "special"
    if any(token in formula_upper for token in ("CORR", "COV", "TSRANK", "DECAY")):
        return "heavy"
    if any(token in formula_upper for token in ("SMA", "WMA", "STD", "SUM", "COUNT")):
        return "medium"
    return "light"
