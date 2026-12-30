import asyncio
import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import HumanMessage, ToolMessage

from scripts import eval_chat, evaluate_talkmate


def test_route_only_misclassification_cannot_query_live_index(monkeypatch):
    """误路由到检索时，纯路由评测仍必须使用空索引。"""
    def unexpected_retrieval(*args, **kwargs):
        raise AssertionError("纯路由评测尝试访问知识索引")

    async def simulate_misclassification(sample, search, *, rewrite):
        assert not rewrite
        assert search("随意输入") == []
        return {"intent": "问题解决", "tool_errors": []}

    monkeypatch.setattr(evaluate_talkmate, "retrieve", unexpected_retrieval)
    monkeypatch.setattr(evaluate_talkmate, "evaluate_chat", simulate_misclassification)

    result = asyncio.run(evaluate_talkmate.run_chat({}, evaluate_talkmate.ROUTES))
    assert result["actual_intent"] == "问题解决"


def test_callback_keeps_only_current_turn_knowledge_from_last_request():
    capture = eval_chat.UsageCapture()

    def hit(call_id, **updates):
        message = ToolMessage(
            name="query_communication_knowledge", tool_call_id=call_id, content=f"原文 {call_id}",
            artifact={"status": "hit", "citations": [
                {"doc_id": "a", "snippet": "截断"}, {"doc_id": "a"}, {"doc_id": "b"},
            ]},
        )
        return message.model_copy(update=updates)

    user = HumanMessage(content="本轮问题")
    capture.on_chat_model_start({}, [[user, hit("planning")]], run_id="plan")
    messages = [
        hit("history"), user, hit("first"), hit("web", name="search_web_resources"),
        hit("failed", status="error"), hit("miss", artifact={"status": "miss"}), hit("second"),
    ]
    capture.on_chat_model_start({}, [messages], run_id="answer")
    result = capture.summary()
    assert result["llm_calls"] == 2
    assert result["evidence"] == ["原文 first", "原文 second"]
    assert result["evidence_sources"] == [
        {"tool_call_id": key, "doc_ids": ["a", "b"]} for key in ("first", "second")
    ]
    capture.on_chat_model_start({}, [[user]], run_id="empty")
    assert capture.summary()["evidence"] == capture.summary()["evidence_sources"] == []


@pytest.mark.parametrize(("mode", "enabled"), [("chat", False), ("both", False), ("chat", True), ("both", True)])
def test_judge_only_runs_once_after_final_results(tmp_path, monkeypatch, mode, enabled):
    cli = evaluate_talkmate
    argv = ["evaluate_talkmate", "--mode", mode, "--output", str(tmp_path), "--limit-per-intent", "1"]
    argv += ["--routes-only"] if mode == "chat" else ["--variant", cli.VARIANTS[0]]
    monkeypatch.setattr(sys, "argv", argv + (["--judge"] if enabled else []))
    monkeypatch.setattr(cli, "get_settings", lambda: SimpleNamespace(active_model="fixture"))
    monkeypatch.setattr(cli, "isolated_index", lambda: nullcontext({"vector_backend": None, "embedding_model": None}))
    monkeypatch.setattr(cli, "run_retrieval", lambda sample, variant: {"retrieved_doc_ids": []})
    chat = AsyncMock(return_value={"answer": "模拟回复", "evidence": ["模拟知识片段"]})
    judge = AsyncMock(wraps=cli.mock_judge)
    monkeypatch.setattr(cli, "run_chat", chat)
    monkeypatch.setattr(cli, "mock_judge", judge)
    original = cli.score_results
    snapshots = []

    async def score(path, **kwargs):
        snapshots.append((path.read_bytes(), (tmp_path / "report.md").read_bytes()))
        return await original(path, **kwargs)

    monkeypatch.setattr(cli, "score_results", score)
    assert cli.main() == 0
    count = 6 if mode == "chat" else 7
    assert chat.await_count == count
    results, report = (tmp_path / "results.json").read_bytes(), (tmp_path / "report.md").read_bytes()
    assert snapshots == ([(results, report)] if enabled else [])
    assert judge.await_count == (count if enabled else 0)
    assert (tmp_path / "quality-report.md").is_file() == enabled
    quality = tmp_path / "quality.json"
    assert quality.is_file() == enabled
    if enabled:
        data = json.loads(quality.read_bytes())
        assert data["metadata"]["judge_model"] == "mock-v1"
        assert sum(len(rows) for rows in data["samples"].values()) == count


@pytest.mark.parametrize("fail_generation", [False, True])
def test_judge_continues_after_individual_failures(tmp_path, monkeypatch, fail_generation):
    cli = evaluate_talkmate
    monkeypatch.setattr(sys, "argv", [
        "evaluate_talkmate", "--mode", "chat", "--routes-only", "--limit-per-intent", "1",
        "--judge", "--output", str(tmp_path),
    ])
    monkeypatch.setattr(cli, "get_settings", lambda: SimpleNamespace(active_model="fixture"))
    attempted, judged = [], []
    mock_judge = cli.mock_judge

    async def chat(sample, group):
        attempted.append(sample["id"])
        if fail_generation and len(attempted) == 2:
            raise RuntimeError("模拟生成失败")
        return {"answer": f"回复 {sample['id']}"}

    async def judge(messages):
        answer = json.loads(messages[-1]["content"])["answer"]
        judged.append(answer)
        if answer == f"回复 {attempted[2]}":
            return "无效 JSON"
        return await mock_judge(messages)

    monkeypatch.setattr(cli, "run_chat", chat)
    monkeypatch.setattr(cli, "mock_judge", judge)
    assert cli.main() == 1
    raw = json.loads((tmp_path / "results.json").read_bytes())["samples"][cli.ROUTES]
    quality = json.loads((tmp_path / "quality.json").read_bytes())
    rows = quality["samples"][cli.ROUTES]
    assert len(set(attempted)) == 6
    assert list(raw) == list(rows) == attempted
    assert judged == [f"回复 {key}" for key in attempted if not (fail_generation and key == attempted[1])]
    if fail_generation:
        assert raw[attempted[1]]["chat_error"] == "RuntimeError"
        assert rows[attempted[1]]["error"] == "generation_failed"
    assert raw[attempted[2]] == {"answer": f"回复 {attempted[2]}"}
    assert rows[attempted[2]]["error"] == "invalid_response"
    assert rows[attempted[2]]["quality"] is None
    assert rows[attempted[-1]]["quality"]["status"] == "scored"
    assert quality["summaries"][cli.ROUTES]["scored"] == len(judged) - 1
    assert "invalid_response" in (tmp_path / "quality-report.md").read_text(encoding="utf-8")
    assert "invalid_response" not in (tmp_path / "report.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("existing", [None, "quality.json", "quality-report.md"])
def test_judge_rejects_retrieval_and_existing_reports_before_run(tmp_path, monkeypatch, existing):
    if existing:
        (tmp_path / existing).write_bytes(b"original")
    mode = "chat" if existing else "retrieval"
    monkeypatch.setattr(sys, "argv", ["evaluate_talkmate", "--mode", mode, "--judge", "--output", str(tmp_path)])
    run = AsyncMock()
    monkeypatch.setattr(evaluate_talkmate, "run", run)
    with pytest.raises(SystemExit) as exc:
        evaluate_talkmate.main()
    assert exc.value.code == 2
    run.assert_not_called()
    assert not (tmp_path / "results.json").exists()
    if existing:
        assert (tmp_path / existing).read_bytes() == b"original"
