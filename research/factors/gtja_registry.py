from __future__ import annotations

import csv
from pathlib import Path
from typing import Literal

from research.factors.gtja_calculator import (
    FactorSpec,
    build_gtja190_candidate_registry,
    build_research_factor_registry,
    build_smoke_factor_registry,
)


IMPLEMENTED_STATUSES = {"implemented_raw_v1", "implemented_comparable_v1"}
RegistryName = Literal["smoke", "research", "gtja190_comparable"]


def build_registry_from_review(
    review_csv: Path,
    *,
    factor_group: str | None = None,
    base_registry: dict[str, FactorSpec] | None = None,
) -> dict[str, FactorSpec]:
    base = build_gtja190_candidate_registry() if base_registry is None else base_registry
    allowed: set[str] = set()
    with review_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["review_status"] != "review_passed":
                continue
            if row["implementation_status"] not in IMPLEMENTED_STATUSES:
                continue
            if factor_group is not None and row["complexity_group"] != factor_group:
                continue
            allowed.add(row["factor_id"])
    return {factor_id: spec for factor_id, spec in base.items() if factor_id in allowed}


def select_registry(
    name: RegistryName,
    *,
    review_csv: Path | None = None,
    factor_group: str | None = None,
) -> dict[str, FactorSpec]:
    if name == "smoke":
        return build_smoke_factor_registry()
    if name == "research":
        registry = build_research_factor_registry()
        if factor_group is not None:
            return _filter_by_review_group(registry, review_csv, factor_group)
        return registry
    if name == "gtja190_comparable":
        if review_csv is None:
            review_csv = Path("references/gtja191/gtja190_review_inventory.csv")
        return build_registry_from_review(review_csv, factor_group=factor_group)
    raise ValueError(f"unknown registry: {name}")


def _filter_by_review_group(
    registry: dict[str, FactorSpec],
    review_csv: Path | None,
    factor_group: str,
) -> dict[str, FactorSpec]:
    if review_csv is None:
        review_csv = Path("references/gtja191/gtja190_review_inventory.csv")
    allowed: set[str] = set()
    with review_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["complexity_group"] == factor_group:
                allowed.add(row["factor_id"])
    return {factor_id: spec for factor_id, spec in registry.items() if factor_id in allowed}
