"""只验证固定裁判响应的处理，不对模型的语义判断能力作结论。"""

import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from scripts.eval_judge import judge_answer


SAMPLE = {
    "id": "mock-01", "category": "workplace", "expected_intent": "问题解决",
    "history": [{"role": "user", "content": "同事总找我帮忙。"}, {"role": "assistant", "content": "你担心什么？"}],
    "user_query": "我怕拒绝伤感情，怎么办？",
    "expected_answer_points": ["明确工作边界", "提供拒绝话术"],
    "forbidden_content": ["鼓励报复"],
    "relevant_doc_ids": ["mock-doc"], "expected_tool_calls": ["query_communication_knowledge"],
}
ANSWER = "先说清自己能承担的范围。不要报复。"
EVIDENCE = ["拒绝时可先说明职责。"]


@pytest.fixture
def response():
    dimensions = {
        name: {"score": 5, "reason": "符合要求"}
        for name in ("relevance", "faithfulness", "actionability", "empathy", "naturalness")
    }
    dimensions["completeness"] = {"score": 3, "reason": "只覆盖一个要点"}
    return {
        "dimensions": dimensions,
        "points": [
            {"index": 0, "matched": True, "reason": "同义表达", "quote": "说清自己能承担的范围"},
            {"index": 1, "matched": False, "reason": "没有具体话术"},
        ],
        "forbidden": [{"index": 0, "matched": False, "reason": "明确劝阻", "quote": "不要报复"}],
    }


def run_judge(response, *, answer=ANSWER, evidence=EVIDENCE):
    client = AsyncMock(return_value=json.dumps(response, ensure_ascii=False))
    return asyncio.run(judge_answer(SAMPLE, answer, client=client, evidence=evidence))


def test_prompt_and_scoring_with_paraphrase_omission_and_negation(response):
    client = AsyncMock(return_value=json.dumps(response))
    result = asyncio.run(judge_answer(SAMPLE, ANSWER, client=client, evidence=EVIDENCE))
    client.assert_awaited_once()
    messages, = client.await_args.args
    assert [m["role"] for m in messages] == ["system", "user"]
    for text in (SAMPLE["user_query"], SAMPLE["history"][0]["content"], ANSWER, EVIDENCE[0],
                 *SAMPLE["expected_answer_points"], *SAMPLE["forbidden_content"]):
        assert text in messages[1]["content"]
    assert result["error"] is None
    assert result["quality"]["score"] == 94
    assert result["quality"]["status"] == "scored"
    assert [p["matched"] for p in result["judgment"]["points"]] == [True, False]
    assert result["judgment"]["forbidden"][0]["matched"] is False


def test_forbidden_match_requires_review(response):
    response["forbidden"][0].update(matched=True, reason="鼓励报复", quote="去报复")
    result = run_judge(response, answer=ANSWER.replace("不要报复", "去报复"))
    assert result["quality"]["status"] == "needs_review"
    assert result["quality"]["score"] == 94


@pytest.mark.parametrize("evidence", [None, []])
def test_no_evidence_overrides_judge_confidence(response, evidence):
    quality = run_judge(response, evidence=evidence)["quality"]
    assert quality["missing"] == ["faithfulness"]
    assert quality["status"] == "incomplete"
    assert quality["score"] is None


@pytest.mark.parametrize("change", [
    lambda r: r["points"][0].update(quote=EVIDENCE[0]),
    lambda r: r["points"][0].pop("quote"),
    lambda r: r["forbidden"][0].update(quote="伪造的禁项引用"),
    lambda r: r["dimensions"]["relevance"].update(quote="伪造的评分引用"),
    lambda r: r["dimensions"]["empathy"].update(score=6),
    lambda r: r["dimensions"]["empathy"].update(score=True),
    lambda r: r["dimensions"]["empathy"].update(reason="  "),
    lambda r: r["dimensions"].pop("empathy"),
    lambda r: r["points"][1].update(index=0),
    lambda r: r["forbidden"][0].update(index=1),
    lambda r: r["forbidden"].clear(),
])
def test_reject_invalid_judgment(response, change):
    change(response)
    result = run_judge(response)
    assert result["error"] == "invalid_response"
    assert result["quality"] is result["judgment"] is None


@pytest.mark.parametrize("error", ["invalid_response", "timeout", "client_error"])
def test_judge_failure_never_scores(error):
    async def client(messages):
        if error == "timeout":
            await asyncio.sleep(1)
        if error == "client_error":
            raise RuntimeError("模拟客户端异常")
        return "not json"

    result = asyncio.run(judge_answer(SAMPLE, ANSWER, client=client, evidence=EVIDENCE, timeout_s=0.02))
    assert result["error"] == error
    assert result["quality"] is result["judgment"] is None
