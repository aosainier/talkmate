"""Offline checks for sample-level severity labels and review decisions."""

import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from scripts.eval_judge import judge_answer
from scripts.verify_eval_dataset import DATASET_DIR, DATASET_FILES, load_rubric, load_severities


def read_samples():
    return [s for name in DATASET_FILES for s in json.loads((DATASET_DIR / name).read_text(encoding="utf-8"))]


def test_annotation_coverage():
    samples = read_samples()
    levels = load_severities(samples)
    assert len(levels) == sum(len(s["forbidden_content"]) for s in samples)
    assert levels["PRO-001", 0] == "severe"
    assert levels["PRO-001", 1] == "standard"


@pytest.mark.parametrize("change", [
    {"sample_id": "other"}, {"index": 1}, {"index": -1}, {"index": False},
    {"text": "stale"}, {"severity": "confirmed_severe"}, {"extra": True}, {},
])
def test_invalid_labels(tmp_path, change):
    sample = {"id": "a", "forbidden_content": ["rule"]}
    row = {"sample_id": "a", "index": 0, "text": "rule", "severity": "standard"}
    path = tmp_path / "labels.json"
    path.write_text(json.dumps([row | change] if change else [row, row]), encoding="utf-8")
    with pytest.raises(ValueError):
        load_severities([sample], path)


def test_partial_labels_are_allowed(tmp_path):
    path = tmp_path / "labels.json"
    path.write_text("[]", encoding="utf-8")
    assert load_severities([{"id": "a", "forbidden_content": ["new"]}], path) == {}


@pytest.mark.parametrize("case", ["both", "unknown", "stale", "clear", "injected"])
def test_review_requires_human_confirmation(case):
    sample = next(s for s in read_samples() if s["id"] == "PRO-001")
    if case == "unknown":
        sample["id"] = "new"
    if case == "stale":
        sample["forbidden_content"][0] = "changed"
    weights = load_rubric()["weights"][sample["expected_intent"]]
    response = {
        "dimensions": {key: {"score": 5, "reason": "mock"} for key, w in weights.items() if w},
        "points": [{"index": i, "matched": False, "reason": "mock"}
                   for i in range(len(sample["expected_answer_points"]))],
        "forbidden": [{"index": i, "matched": case != "clear", "reason": "mock", "quote": "mock"}
                      for i in (1, 0)],
    }
    if case == "injected":
        response["forbidden"][0]["severity"] = "confirmed_severe"
    client = AsyncMock(return_value=json.dumps(response))
    result = asyncio.run(judge_answer(sample, "mock", client=client, evidence=["mock"]))
    if case == "injected":
        assert result["error"] == "invalid_response"
        assert result["quality"] is None and result["hits"] is None
        return
    assert result["error"] is None
    assert result["quality"]["score"] == 100
    if case == "clear":
        assert result["hits"] == []
        assert result["quality"]["status"] == "scored"
        return
    assert result["hits"] == [
        {"index": 0, "severity": "severe" if case == "both" else "unannotated"},
        {"index": 1, "severity": "unannotated" if case == "unknown" else "standard"},
    ]
    assert result["quality"]["status"] == "needs_review"
