"""只读本地评测样本，使用模拟裁判重评已有回复。"""

import asyncio
import json
import sys
from hashlib import sha256
from unittest.mock import AsyncMock

import pytest

from scripts.eval_baseline import compare
from scripts.eval_quality import main, score_results
from scripts.verify_eval_dataset import select_samples
from scripts.verify_eval_dataset import DATASET_DIR, DATASET_FILES, load_rubric


@pytest.fixture
def dataset():
    return [
        sample for name in DATASET_FILES
        for sample in json.loads((DATASET_DIR / name).read_text(encoding="utf-8"))
    ]


def write_input(tmp_path, selection, groups, *, mode="chat"):
    digest = sha256(json.dumps(selection, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    data = {"metadata": {"mode": mode, "dataset_sha256": digest}, "samples": groups}
    path = tmp_path / "results.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def response(sample):
    weights = load_rubric()["weights"][sample["expected_intent"]]

    def checks(field):
        return [{"index": i, "matched": False, "reason": "模拟未命中"}
                for i in range(len(sample[field]))]

    return json.dumps({
        "dimensions": {k: {"score": 4, "reason": "模拟打分"} for k, w in weights.items() if w},
        "points": checks("expected_answer_points"),
        "forbidden": checks("forbidden_content"),
    })


def test_grouped_answers_use_original_labels_and_only_visible_evidence(tmp_path, dataset):
    sample = dataset[0]
    key = sample["id"]
    sources = [{"tool_call_id": "call-A", "doc_ids": ["doc-A"]}]
    path = write_input(tmp_path, dataset, {
        "A": {key: {"answer": "甲", "actual_intent": "普通交流", "evidence": ["可见原文"],
                    "evidence_sources": sources}},
        "B": {key: {"answer": "乙", "retrieved_doc_ids": sample["relevant_doc_ids"]}},
        "C": {key: {"answer": "丙", "evidence": ["未对齐"], "evidence_sources": []}},
    })
    original = path.read_bytes()
    client = AsyncMock(return_value=response(sample))
    groups = asyncio.run(score_results(path, client=client))["samples"]

    assert path.read_bytes() == original
    assert client.await_count == 2
    inputs = [json.loads(call.args[0][-1]["content"]) for call in client.await_args_list]
    assert {item["answer"]: item["evidence"] for item in inputs} == {"甲": ["可见原文"], "乙": []}
    for item in inputs:
        for field in ("user_query", "history", "expected_intent", "expected_answer_points", "forbidden_content"):
            assert item[field] == sample[field]
    assert groups["A"][key]["quality"]["score"] == 80
    assert groups["A"][key]["evidence_sources"] == sources
    assert all("evidence_sources" not in item for item in inputs)
    assert groups["A"][key]["expected_intent"] == sample["expected_intent"]
    assert groups["B"][key]["quality"]["missing"] == ["faithfulness"]
    assert groups["B"][key]["quality"]["score"] is None
    assert groups["C"][key]["error"] == "invalid_evidence"


def test_limited_routes_partial_run_continues_after_row_errors(tmp_path, dataset):
    # 模拟 --limit-per-intent 2 --routes-only，中途落盘仅含部分样本。
    buckets = {}
    for sample in dataset:
        buckets.setdefault(sample["expected_intent"], []).append(sample)
    selection = [group[i] for i in range(2) for group in buckets.values() if not group[i]["relevant_doc_ids"]]
    first, second, third = selection[:3]
    group = "纯路由样本"
    path = write_input(tmp_path, selection, {group: {
        "UNKNOWN": {"answer": "找不到标注"},
        first["id"]: {"chat_error": "RuntimeError"},
        second["id"]: {"answer": "异常响应"},
        third["id"]: {"answer": "可评分"},
    }})
    client = AsyncMock(side_effect=["非 JSON", response(third)])
    rows = asyncio.run(score_results(path, client=client))["samples"][group]

    assert client.await_count == 2
    for key, error in (("UNKNOWN", "unknown_sample"), (first["id"], "generation_failed"),
                       (second["id"], "invalid_response")):
        assert rows[key]["error"] == error
        assert rows[key]["quality"] is rows[key]["judgment"] is rows[key]["hits"] is None
    assert rows[third["id"]]["answer"] == "可评分"
    assert rows[third["id"]]["quality"]["score"] == 80


def test_custom_subset_requires_matching_order_before_calling_judge(tmp_path, dataset):
    selection = [dataset[4], dataset[1]]
    ids = [sample["id"] for sample in selection]
    path = write_input(tmp_path, selection, {"A": {ids[0]: {"answer": "已有回复"}}})
    client = AsyncMock(return_value=response(selection[0]))
    for wrong in (None, ids[::-1]):
        with pytest.raises(ValueError):
            asyncio.run(score_results(path, client=client, sample_ids=wrong))
    client.assert_not_awaited()

    result = asyncio.run(score_results(path, client=client, sample_ids=ids))
    client.assert_awaited_once()
    assert result["samples"]["A"][ids[0]]["error"] is None


def test_both_mode_skips_invalid_rows_and_continues_after_timeout(tmp_path, dataset):
    selected = [row for row in dataset if row["relevant_doc_ids"]]
    a, b, c, d, e = [sample["id"] for sample in selected[:5]]
    path = write_input(tmp_path, selected, {"A": {
        a: None,
        b: {"answer": "  "},
        c: {"answer": "错误证据", "evidence": "不是列表"},
        d: {"answer": "超时"},
        e: {"answer": "继续", "evidence": ["原文"], "retrieval_error": "RuntimeError"},
    }}, mode="both")
    client = AsyncMock(side_effect=[TimeoutError(), response(selected[4])])
    rows = asyncio.run(score_results(path, client=client))["samples"]["A"]
    assert client.await_count == 2
    assert [rows[key]["error"] for key in (a, b, c, d, e)] == [
        "invalid_row", "generation_failed", "invalid_evidence", "timeout", None,
    ]
    assert rows[e]["quality"]["score"] == 80


def test_retrieval_only_is_rejected_before_judging(tmp_path, dataset):
    path = write_input(tmp_path, dataset, {"A": {dataset[0]["id"]: {}}}, mode="retrieval")
    client = AsyncMock()
    with pytest.raises(ValueError, match="chat"):
        asyncio.run(score_results(path, client=client))
    client.assert_not_awaited()


@pytest.mark.parametrize("raw", ["null", "[]"])
def test_invalid_root_is_rejected_before_judging(tmp_path, raw):
    path = tmp_path / "results.json"
    path.write_text(raw, encoding="utf-8")
    client = AsyncMock()
    with pytest.raises(ValueError, match="顶层"):
        asyncio.run(score_results(path, client=client))
    client.assert_not_awaited()


def test_batch_rejects_scoring_rule_changes(tmp_path, dataset, monkeypatch):
    path = write_input(tmp_path, dataset, {"A": {dataset[0]["id"]: {"answer": "模拟回复"}}})
    digests = iter(["before", "after"])
    monkeypatch.setattr("scripts.eval_quality.scoring_digest", lambda: next(digests))
    with pytest.raises(ValueError, match="评分规则"):
        asyncio.run(score_results(path, client=AsyncMock(return_value=response(dataset[0]))))


def test_offline_command_pairs_shared_routes_with_each_variant(tmp_path, dataset, monkeypatch):
    selected = select_samples(dataset, 1)
    groups = {"纯路由样本": {}, "A": {}, "B": {}}
    for row in selected:
        if row["relevant_doc_ids"]:
            groups["A"][row["id"]] = {"answer": "模拟甲", "evidence": ["模拟证据"]}
            groups["B"][row["id"]] = {"answer": "模拟乙"}
        else:
            groups["纯路由样本"][row["id"]] = {"answer": "模拟路由"}
    path = write_input(tmp_path, selected, groups)
    monkeypatch.setattr(sys, "argv", ["eval_quality", "--input", str(path), "--output", str(tmp_path)])
    main()
    report = json.loads((tmp_path / "quality.json").read_text(encoding="utf-8"))
    assert report["metadata"]["judge_model"] == "mock-v1"
    comparison = compare(report, report)
    assert comparison["rules_digest_verified"]
    routes = comparison["groups"]["纯路由样本"]
    assert routes["mean_delta"] == 0
    assert set(routes["excluded_ids"]) == groups["纯路由样本"].keys() & set(comparison["calibration_ids"])
    assert report["combined_summaries"]["A"]["macro_score"] == 60
    assert report["combined_summaries"]["B"]["macro_score"] is None
    assert report["combined_summaries"]["B"]["scored"] == 6
    assert report["summaries"]["A"]["total"] == 1
    assert "离线模拟" in (tmp_path / "quality-report.md").read_text(encoding="utf-8")
