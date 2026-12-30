"""用本地构造的逐项判断检查质量报告，不接入业务或裁判模型。"""

import json

import pytest

from scripts.eval_quality import score_quality
from scripts.eval_quality_metrics import summarize_quality
from scripts.eval_quality_report import write_quality_report
from scripts.verify_eval_dataset import load_rubric


def row(intent="问题解决", value=4, *, missing=False, hit=False):
    weights = load_rubric()["weights"][intent]
    scores = {key: value for key, weight in weights.items() if weight}
    if missing:
        scores["faithfulness"] = None
    dimensions = {key: {"score": score, "reason": "证据缺失" if score is None else "模拟依据"}
                  for key, score in scores.items()}
    points = [{"index": 0, "matched": True, "quote": "收到", "reason": "有回应"},
              {"index": 1, "matched": False, "reason": "没说具体日期"}]
    forbidden = [{"index": i, "matched": hit, "quote": "周五交付" if hit else None,
                  "reason": "越权承诺" if hit else "未作承诺"} for i in range(2)]
    return {
        "answer": "收到，周五交付。" if hit else "收到。",
        "expected_intent": intent, "expected_answer_points": ["回应", "给出确认日期"],
        "forbidden_content": ["替别人保证交付", "承诺固定时间"],
        "judgment": {"dimensions": dimensions, "points": points, "forbidden": forbidden},
        "hits": [{"index": i, "severity": "severe"} for i in range(2)] if hit else [],
        "quality": score_quality(weights, scores, violation_status="review" if hit else "clear"),
        "error": None, "prompt_version": "v2", "rubric_version": "v1",
    }


def test_uneven_intents_and_shared_routes(tmp_path):
    routes = {intent: row(intent, 5) for intent in load_rubric()["weights"] if intent != "问题解决"}
    retrieval = {"one": row(value=1), "two": row(value=1)}
    groups = {"全量": {**routes, **retrieval}, "纯路由样本": routes, "实验组": retrieval}
    write_quality_report({"metadata": {}, "samples": groups}, tmp_path, judge_model="mock-v1")
    report = json.loads((tmp_path / "quality.json").read_text(encoding="utf-8"))
    stats = report["summaries"]
    for all_rows in (stats["全量"], report["combined_summaries"]["实验组"]):
        assert all_rows["mean_score"] == 80
        assert all_rows["macro_score"] == 88.57
    assert stats["纯路由样本"]["macro_score"] is None
    assert stats["实验组"]["by_intent"]["问题解决"]["mean_score"] == 20


def test_denominators_partial_dimensions_and_empty_groups():
    timeout = {"expected_intent": "问题解决", "answer": "收到", "error": "timeout",
               "quality": None, "judgment": None, "hits": None}
    failed = {**timeout, "answer": None, "error": "generation_failed"}
    groups = summarize_quality({"A": {"1": row(hit=True), "2": row(value=2, missing=True),
                                     "3": timeout, "4": failed}, "B": {}})
    a, b = groups["A"], groups["B"]
    assert (a["total"], a["generated"], a["judged"], a["scored"]) == (4, 3, 2, 1)
    assert a["errors"] == {"timeout": 1, "generation_failed": 1}
    assert a["mean_score"] == 80
    assert a["points"] == {"matched": 2, "total": 4, "rate": 0.5}
    assert a["forbidden"] == {"matched": 1, "total": 2, "rate": 0.5}
    dims = a["by_intent"]["问题解决"]["dimensions"]
    assert (dims["relevance"]["count"], dims["relevance"]["mean"]) == (2, 3)
    assert (dims["faithfulness"]["count"], dims["faithfulness"]["mean"]) == (1, 4)
    assert dims["faithfulness"]["missing"]["证据缺失"] == 1
    assert b["mean_score"] is b["macro_score"] is None
    assert b["points"]["rate"] is b["forbidden"]["rate"] is None


def test_report_traces_review_and_preserves_sources(tmp_path):
    groups = {"实验甲": {"PRO-001": row(value=1, hit=True)}}
    meta = {"dataset_sha256": "dataset-version", "llm_model": "fixture", "api_key": "private-value"}
    for name in ("results.json", "report.md"):
        (tmp_path / name).write_bytes(b"original")
    write_quality_report({"metadata": meta, "samples": groups}, tmp_path, judge_model="mock-v1")
    raw = (tmp_path / "quality.json").read_text(encoding="utf-8")
    report = json.loads(raw)
    assert report["samples"] == groups
    assert report["metadata"]["judge_model"] == "mock-v1"
    assert report["metadata"]["dataset_sha256"] == "dataset-version"
    assert report["metadata"]["prompt_version"] == "v2"
    assert report["metadata"]["rubric_version"] == "v1"
    markdown = (tmp_path / "quality-report.md").read_text(encoding="utf-8")
    for text in ("离线模拟", "实验甲", "PRO-001", "收到，周五交付。", "模拟依据", "没说具体日期",
                 "替别人保证交付", "needs_review", "severe", "无有效数据"):
        assert text in markdown
    assert "private-value" not in raw + markdown
    for name in ("results.json", "report.md"):
        assert (tmp_path / name).read_bytes() == b"original"


@pytest.mark.parametrize("existing", ["quality.json", "quality-report.md"])
def test_either_existing_report_protects_both_files(tmp_path, existing):
    path = tmp_path / existing
    path.write_bytes(b"previous")
    with pytest.raises(FileExistsError):
        write_quality_report({"metadata": {}, "samples": {}}, tmp_path, judge_model="mock-v1")
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == b"previous"
