"""离线验证评测指标的去重、缺失观测与报告口径。"""

import pytest

from scripts.eval_metrics import render_markdown, retrieval_scores, summarize


def _sample(sample_id, relevant=(), tools=(), intent="问题解决"):
    return {
        "id": sample_id,
        "relevant_doc_ids": list(relevant),
        "expected_tool_calls": list(tools),
        "expected_intent": intent,
    }


def test_ranking_deduplicates_before_top_five_and_excludes_late_hits():
    ranked = ["x", "x", "x", "x", "x", "a", "y", "z", "t", "b"]
    assert retrieval_scores(ranked, {"a", "b"}) == (0.5, 0.5)
    assert retrieval_scores(ranked, {"b"}) == (0, 0)


def test_retrieval_zero_is_distinct_from_missing_observation_and_route_only():
    samples = [_sample("a", ["a"]), _sample("b", ["b"]), _sample("c", ["c"]), _sample("d")]
    result = summarize(samples, {
        "a": {"retrieved_doc_ids": ["other", "a"]},
        "b": {"retrieved_doc_ids": []},
        "c": {"retrieved_doc_ids": None, "error": "Timeout"},
        "d": {"retrieved_doc_ids": []},
    })
    assert result["recall"] == {"value": 0.5, "observed": 2, "eligible": 3}
    assert result["mrr"] == {"value": 0.25, "observed": 2, "eligible": 3}
    assert result["error_count"] == 1


def test_citations_routes_and_tool_accuracy_have_separate_denominators():
    tool = "query_communication_knowledge"
    samples = [_sample("a", ["x"], [tool]), _sample("b", ["y"]), _sample("c", intent="普通交流")]
    result = summarize(samples, {
        "a": {"citation_doc_ids": ["x", "x", "other"], "actual_intent": "问题解决", "tool_calls": [tool, tool]},
        "b": {"citation_doc_ids": [], "actual_intent": "探索与引导", "tool_calls": None},
        "c": {"citation_doc_ids": ["spurious"], "tool_calls": []},
    })
    assert result["citation_precision"] == {
        "value": pytest.approx(1 / 3), "hits": 1, "citations": 3, "observed": 3, "eligible": 3,
    }
    assert result["citation_query_rate"] == {"value": 0.5, "observed": 2, "eligible": 2}
    assert result["intent_accuracy"] == {"value": 0.5, "observed": 2, "eligible": 3}
    assert result["tool_accuracy"] == {"value": 1, "observed": 2, "eligible": 3}


def test_latency_uses_nearest_rank_and_token_coverage_is_independent():
    samples = [_sample(str(index)) for index in range(1, 21)]
    rows = {str(index): {"latency_ms": index * 5} for index in range(1, 21)}
    rows["1"].update(ttft_ms=5.5, input_tokens=6, output_tokens=0, total_tokens=6)
    rows["2"].update(ttft_ms=8.5, input_tokens=8, output_tokens=None, total_tokens=None)
    result = summarize(samples, rows)
    assert result["latency_p95_ms"] == {"value": 95, "observed": 20, "eligible": 20}
    assert result["ttft_p50_ms"] == {"value": 7, "observed": 2, "eligible": 20}
    assert result["input_tokens"] == {"value": 7, "observed": 2, "eligible": 20}
    assert result["output_tokens"] == {"value": 0, "observed": 1, "eligible": 20}
    assert result["total_tokens"] == {"value": 6, "observed": 1, "eligible": 20}


def test_no_citations_and_unmeasured_fields_render_without_fabricated_zeros():
    result = summarize([_sample("a", ["x"])], {"a": {"citation_doc_ids": []}})
    report = render_markdown({"向量": result, "RRF": result}, notes=["离线测试"])
    assert "| Recall@5 | — (0/1) | — (0/1) |" in report
    assert "| 引用准确率 | — (1/1) | — (1/1) |" in report
    assert "| 检索样本引用率 | 0.00% (1/1) | 0.00% (1/1) |" in report
    assert "| 平均总 Token | — (0/1) | — (0/1) |" in report
    assert "- 离线测试" in report


def test_rejects_malformed_observations():
    with pytest.raises(ValueError, match="观测必须对应"):
        summarize([_sample("a")], {"other": {}})
    with pytest.raises(ValueError, match="非负有限"):
        summarize([_sample("a")], {"a": {"ttft_ms": float("nan")}})
    with pytest.raises(ValueError, match="必须是整数"):
        summarize([_sample("a")], {"a": {"total_tokens": 1.5}})
