from pathlib import Path

from research.factors.gtja_registry import build_registry_from_review
from research.factors.gtja_calculator import build_research_factor_registry


def test_registry_from_review_excludes_unreviewed_and_external_factors(tmp_path):
    review = tmp_path / "review.csv"
    review.write_text(
        "factor_id,review_status,implementation_status,complexity_group\n"
        "Alpha001,review_passed,implemented_comparable_v1,light\n"
        "Alpha030,external_data_required,blocked,special\n"
        "Alpha043,needs_visual_check,pending,medium\n",
        encoding="utf-8",
    )

    registry = build_registry_from_review(review)

    assert "Alpha001" in registry
    assert "Alpha030" not in registry
    assert "Alpha043" not in registry


def test_registry_from_review_filters_by_factor_group(tmp_path):
    review = tmp_path / "review.csv"
    review.write_text(
        "factor_id,review_status,implementation_status,complexity_group\n"
        "Alpha001,review_passed,implemented_comparable_v1,light\n"
        "Alpha014,review_passed,implemented_comparable_v1,medium\n",
        encoding="utf-8",
    )

    registry = build_registry_from_review(review, factor_group="medium")

    assert set(registry) == {"Alpha014"}


def test_public_research_registry_builds_gtja190_without_placeholders():
    registry = build_research_factor_registry()

    assert len(registry) == 190
    assert "Alpha001" in registry
    assert "Alpha030" not in registry
    assert "Alpha014" in registry
    for factor_id, spec in registry.items():
        assert "pending implementation" not in spec.formula

