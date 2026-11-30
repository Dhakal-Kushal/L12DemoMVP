import json

import pytest
from PIL import Image

from pipeline import llava_context as chat


def test_chat_joins_optional_reports_by_run_and_building(tmp_path, monkeypatch):
    run = "pair2_20261129_161540_327682"
    boxes = [{"box_id": 1, "bbox_xyxy": [0, 0, 8, 8]}]
    metadata = {"run_id": run, "pair_id": 2, "before": {"source_sha256": "a"},
                "after": {"source_sha256": "b", "boxes": boxes}}
    header = {"run_id": run, "pair_id": 2, "source_sha256": {"before": "a", "after": "b"}}
    image = Image.new("RGB", (10, 10))
    monkeypatch.setattr(chat, "read_stage2_export", lambda path: metadata)
    monkeypatch.setattr(chat, "load_source_images", lambda data: [(None, image)] * 2)
    for name in ("STAGE3_OUTPUT_DIR", "STAGE4_OUTPUT_DIR"):
        monkeypatch.setattr(chat.config, name, str(tmp_path / name))
        (tmp_path / name / run).mkdir(parents=True)
    anomaly_path = tmp_path / "STAGE3_OUTPUT_DIR" / run / "anomalies.json"
    grade_path = tmp_path / "STAGE4_OUTPUT_DIR" / run / "damage_grades.json"
    anomaly_path.write_text(json.dumps({**header, "boxes": [
        {"box_id": 1, "status": "completed", "anomaly_score": 0.5}]}))
    records = chat.load_run(run)[2]
    assert records[0]["damage_grade"] is None
    assert "ordered by anomaly score" in chat.overview_context(records, 10, 10)
    grade_path.write_text(json.dumps({**header, "buildings": [
        {"box_id": 1, "status": "provisional", "damage_grade": 2,
         "damage_label": "major-damage", "review_required": True}]}))
    assert chat.load_run(run)[2][0]["anomaly_score"] == 0.5
    anomaly_path.unlink()
    record = chat.load_run(run)[2][0]
    assert record["damage_grade"] == 2 and record["anomaly_score"] is None
    grade_path.write_text(grade_path.read_text().replace('"box_id": 1', '"box_id": 2'))
    with pytest.raises(ValueError, match="building IDs"):
        chat.load_run(run)
