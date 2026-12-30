"""仅用合成分值验证离线对照，不能代替独立人工评分。"""

import asyncio
import json
import sys
from collections import Counter
from unittest.mock import AsyncMock

import pytest

from scripts import eval_calibration as calibration
from scripts.eval_quality_report import mock_judge


def synthetic_sheet():
    sheet = calibration.prepare()
    for row in sheet["items"]:
        row["scores"] = dict.fromkeys(row["scores"], 3)
        if row["relevant_doc_ids"]:
            row["scores"]["faithfulness"] = "missing"
        row["forbidden"] = ["clear"] * len(row["forbidden_content"])
    return sheet


def test_real_blind_sheet_uses_evidence_and_rejects_changes_before_judge():
    from copy import deepcopy

    from scripts.verify_eval_dataset import DATASET_DIR, DATASET_FILES, dataset_sha256

    samples = {row["id"]: row for name in DATASET_FILES
               for row in json.loads((DATASET_DIR / name).read_bytes())}
    ids = [row["id"] for row in calibration.prepare()["items"]]
    rows = {key: {"answer": f"本轮回答 {key}", "evidence": ["生成时原文"], "quality": {"score": 99}}
            for key in ids}
    source = {"metadata": {"mode": "chat", "dataset_sha256": dataset_sha256([samples[k] for k in ids])},
              "samples": {"fixture": rows}}
    template = calibration.prepare(source, ids)
    assert template["kind"] == "real-blind"
    sheet = deepcopy(template)
    for row in sheet["items"]:
        assert "quality" not in row and row["evidence"] == ["生成时原文"]
        row["scores"] = dict.fromkeys(row["scores"], 3)
        row["forbidden"] = ["clear"] * len(row["forbidden_content"])
    judge = AsyncMock(wraps=mock_judge)
    sheet["items"][-1]["answer"] = "修改后"
    with pytest.raises(ValueError):
        asyncio.run(calibration.compare(sheet, client=judge, template=template))
    judge.assert_not_awaited()
    sheet["items"][-1]["answer"] = rows[ids[-1]]["answer"]
    result = asyncio.run(calibration.compare(sheet, client=judge, template=template))
    assert result["compared"] == judge.await_count == 24
    with pytest.raises(ValueError):
        calibration.prepare(source, ids[::-1])
    with pytest.raises(ValueError):
        calibration.prepare(None, ids)


def test_blind_sheet_has_balanced_unique_inputs_and_no_verdicts():
    sheet = calibration.prepare()
    rows = sheet["items"]
    assert sheet["kind"] == "offline-demo"
    counts = Counter(row["expected_intent"] for row in rows)
    assert counts.pop("问题解决") == 6
    assert list(counts.values()) == [3] * 6
    assert len({row["id"] for row in rows}) == 24
    assert any(row["history"] for row in rows)
    for row in rows:
        assert row["answer"].strip()
        assert not {"quality", "judgment", "hits", "severity"} & row.keys()
        assert set(row["scores"].values()) == {None}
        assert row["forbidden"] == [None] * len(row["forbidden_content"])


@pytest.mark.parametrize("change", [
    {"answer": "另一条回复"}, {"forbidden": [None]}, {"forbidden": []},
    {"scores": {"relevance": 5}}, {"input_sha256": "wrong"},
])
def test_changed_or_unfinished_last_item_stops_before_judging(change):
    sheet = synthetic_sheet()
    sheet["items"][-1].update(change)
    judge = AsyncMock()
    with pytest.raises(ValueError):
        asyncio.run(calibration.compare(sheet, client=judge))
    judge.assert_not_awaited()


def test_dimension_deltas_errors_and_severe_disagreements():
    sheet = synthetic_sheet()
    a, b, c, d, e = sheet["items"][:5]
    a["scores"]["relevance"] = 1
    b["scores"]["relevance"] = 4
    b["forbidden"][0] = "severe"
    d["forbidden"][0] = "standard"
    a["notes"] = "独立备注"
    calls = []

    async def fixture(messages):
        data = json.loads(messages[-1]["content"])
        assert not {"scores", "notes", "input_sha256"} & data.keys()
        calls.append(data["answer"])
        if data["answer"] == e["answer"]:
            raise TimeoutError
        response = json.loads(await mock_judge(messages))
        if data["answer"] in (c["answer"], d["answer"]):
            response["forbidden"][0].update(matched=True, quote=data["answer"][:3])
        return json.dumps(response)

    report = asyncio.run(calibration.compare(sheet, client=fixture, judge_model="fixture"))
    assert calls == [row["answer"] for row in sheet["items"]]
    assert report["compared"] == 17
    assert report["items"][0]["delta"] == 10
    assert report["items"][1]["delta"] == -5
    assert report["mae"] == round(15 / 17, 2)
    assert report["dimensions"]["relevance"] == {"compared": 23, "mae": round(3 / 23, 2)}
    assert report["items"][4]["error"] == "timeout"
    assert report["items"][-1]["delta"] is None
    assert report["false_positives"] == report["false_negatives"] == 1
    assert report["forbidden_compared"] == sum(len(row["forbidden"]) for row in sheet["items"] if row != e)
    assert [entry["id"] for entry in report["review"]] == [a["id"], b["id"], d["id"]]


def test_cli_writes_separate_reports_and_preserves_existing_files(tmp_path, monkeypatch):
    filled, output = tmp_path / "filled.json", tmp_path / "comparison.json"
    filled.write_text(json.dumps(synthetic_sheet()), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["eval_calibration", "--filled", str(filled), "--output", str(output)])
    calibration.main()
    raw = output.read_bytes()
    report = json.loads(raw)
    assert report["compared"] == 18
    assert report["judge_model"] == "mock-v1"
    with pytest.raises(SystemExit):
        calibration.main()
    assert output.read_bytes() == raw


def test_synthetic_run_is_labeled_and_does_not_prefill_blind_sheet(tmp_path, monkeypatch):
    output = tmp_path / "synthetic.json"
    monkeypatch.setattr(sys, "argv", ["eval_calibration", "--simulate", "--output", str(output)])
    calibration.main()
    report = json.loads(output.read_bytes())
    assert report["reference_source"] == "synthetic"
    assert report["compared"] == 18
    assert len(report["review"]) == 2
    assert calibration.prepare()["items"][0]["scores"]["relevance"] is None
