from pathlib import Path

from research.factors.gtja_review import build_review_inventory, write_review_inventory


def test_build_review_inventory_marks_alpha30_external_and_detects_visual_risks(tmp_path):
    source = tmp_path / "inventory.csv"
    source.write_text(
        "alpha,status,deps,formula,review_notes\n"
        "Alpha1,可直接实现,\"CLOSE,OPEN,VOLUME\",\"(-1 * CORR(RANK(DELTA(LOG(VOLUME), 1)), RANK(((CLOSE - OPEN) / OPEN)), 6))\",\n"
        "Alpha30,暂缓实现,\"CLOSE,HML,MKT,SMB\",\"WMA((REGRESI(CLOSE/DELAY(CLOSE)-1,MKT,SMB,HML , 60))^2,20)\",requires MKT/SMB/HML factor returns\n"
        "Alpha43,可直接实现,\"CLOSE,VOLUME\",\"SUM((CLOSE>DELAY(CLOSE,1)?VOLUME:(CLOSE<VDELAY(CLOSE,1)?-VOLUME:0)),6)\",\n",
        encoding="utf-8",
    )

    inventory = build_review_inventory(source)

    by_id = {row["factor_id"]: row for row in inventory}
    assert by_id["Alpha001"]["review_status"] == "review_passed"
    assert by_id["Alpha030"]["review_status"] == "external_data_required"
    assert by_id["Alpha043"]["review_status"] == "needs_visual_check"
    assert by_id["Alpha043"]["requires_visual_check"] is True


def test_write_review_inventory_creates_csv_and_json_outputs(tmp_path):
    source = tmp_path / "inventory.csv"
    source.write_text(
        "alpha,status,deps,formula,review_notes\n"
        "Alpha1,可直接实现,CLOSE,CLOSE-DELAY(CLOSE,1),\n",
        encoding="utf-8",
    )
    output_csv = tmp_path / "out" / "review.csv"
    output_json = tmp_path / "out" / "review.json"

    write_review_inventory(source, output_csv, output_json)

    assert output_csv.exists()
    assert output_json.exists()
    assert "Alpha001" in output_csv.read_text(encoding="utf-8-sig")
