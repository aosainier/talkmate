"""Exercise the streaming route with an isolated DB and cancellable, offline model."""
import asyncio
import json
from uuid import UUID, uuid4

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk

from app.agent.intent import INTENT_CHAT_ANALYSIS, INTENT_CHAT_REVIEW, INTENT_NORMAL, INTENT_PROBLEM_SOLVING, INTENT_SIMULATION, IntentResult
from app.agent.memory import CandidateObservation
from app.agent.review import ChatReview
from app.memory.store import apply_review, find_proposal, get_memory
from app.chat import store
from app.core import auth
from app.main import app


class StreamModel:
    def __init__(self):
        self.release = None
        self.completed = False
        self.closed = False
        self.fail = False
        self.reply = "第二段"
        self.intent = INTENT_NORMAL
        self.tool_plan = False

    def with_structured_output(self, schema):
        assert schema is IntentResult
        return self

    async def ainvoke(self, _):
        if self.tool_plan:
            self.tool_plan = False
            return AIMessage(
                content="private tool plan",
                tool_calls=[{"id": "test-tool", "name": "get_current_time", "args": {}}],
            )
        return IntentResult(intent=self.intent, confidence=1, reason="离线测试")

    def bind_tools(self, tools, **options):
        assert options["tool_choice"] == "required"
        self.tool_plan = True
        return self

    async def astream(self, _):
        self.release = asyncio.Event()
        try:
            yield AIMessageChunk(content=[{"type": "reasoning", "reasoning": "private reasoning"}])
            yield AIMessageChunk(content="第一段，")
            await self.release.wait()
            if self.fail:
                raise RuntimeError("private provider error")
            yield AIMessageChunk(content=self.reply)
            self.completed = True
        finally:
            self.closed = True


@pytest.fixture
def streaming_app(monkeypatch, chat_db):
    model = StreamModel()
    monkeypatch.setattr("app.agent.nodes.get_llm", lambda: model)
    monkeypatch.setattr("app.agent.intent.get_llm", lambda: model)
    monkeypatch.setattr("app.agent.mcp_client.mcp_enabled", lambda: False)
    monkeypatch.setattr(
        auth, "find_session",
        lambda token: auth.Account("stream-owner", "stream-owner") if token == "a" * 43 else None,
    )
    return model


def post_stream(model, body, *, cookie=True, header=True, disconnect=False):
    """Call the actual ASGI route with transport back-pressure and an optional disconnect."""
    async def call():
        incoming = asyncio.Queue()
        await incoming.put({"type": "http.request", "body": json.dumps(body).encode()})
        headers = [(b"content-type", b"application/json")]
        if cookie:
            headers.append((b"cookie", b"talkmate_session=" + b"a" * 43))
        if header:
            headers.append((b"x-talkmate-request", b"1"))
        scope = {
            "type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"}, "http_version": "1.1",
            "scheme": "http", "method": "POST", "path": "/api/chat/stream",
            "query_string": b"", "headers": headers, "client": ("127.0.0.1", 7000),
        }
        response = []
        events = []

        async def send(message):
            response.append(message)
            chunk = message.get("body", b"").decode()
            if not chunk.startswith("event: "):
                return
            event, data = chunk.splitlines()[:2]
            data = json.loads(data.removeprefix("data: "))
            events.append((event.removeprefix("event: "), data))
            if data == {"delta": "第一段，"}:
                assert not model.completed and not model.closed
                if disconnect:
                    await incoming.put({"type": "http.disconnect"})
                else:
                    model.release.set()

        model.closed = model.completed = False
        await asyncio.wait_for(app(scope, incoming.get, send), timeout=8)
        return response[0], events

    return asyncio.run(call())


def turn():
    return {"thread_id": str(uuid4()), "turn_id": str(uuid4()), "message": "虚构练习问题"}


def test_stream_yields_before_completion_and_replaces_one_persisted_pair(streaming_app):
    model = streaming_app
    body = turn()
    response, events = post_stream(model, body)
    assert response["status"] == 200
    headers = dict(response["headers"])
    assert headers[b"content-type"].startswith(b"text/event-stream")
    assert headers[b"x-accel-buffering"] == b"no"
    assert events == [
        ("token", {"delta": "第一段，"}),
        ("token", {"delta": "第二段"}),
        ("done", {"intent": INTENT_NORMAL, "review": None, "memory_candidate": None, "can_regenerate": True}),
    ]
    assert model.completed and model.closed

    model.reply = "重新生成"
    _, events = post_stream(model, body)
    assert events[-1][0] == "done"
    saved = store.read_history(body["thread_id"], "stream-owner")
    assert saved.regenerate_turn_id == UUID(body["turn_id"])
    assert saved.revision == 2
    assert saved.messages == [
        store.StoredMessage("user", body["message"]),
        store.StoredMessage("assistant", "第一段，重新生成"),
    ]


def test_disconnected_or_failed_stream_leaves_no_partial_turn(streaming_app):
    model = streaming_app
    body = turn()
    _, events = post_stream(model, body, disconnect=True)
    assert events == [("token", {"delta": "第一段，"})]
    assert model.closed and not model.completed
    assert not store.read_history(body["thread_id"], "stream-owner").messages

    model.fail = True
    _, events = post_stream(model, body)
    assert events[-1] == ("error", {"detail": "AI 服务暂时不可用，请稍后再试"})
    assert model.closed and not store.read_history(body["thread_id"], "stream-owner").messages
    model.fail = False
    _, events = post_stream(model, body)
    assert events[-1][0] == "done"
    assert len(store.read_history(body["thread_id"], "stream-owner").messages) == 2


def test_stream_authentication_required_and_preserves_resource_scope(streaming_app):
    model = streaming_app
    body = turn()
    assert post_stream(model, body, cookie=False)[0]["status"] == 401
    assert post_stream(model, body, header=False)[0]["status"] == 403
    store.append_turn(body["thread_id"], "another-account", 0, "虚构的历史", "虚构的回答")
    assert post_stream(model, body)[0]["status"] == 404
    assert not model.closed and not model.completed


def test_concurrent_stream_snapshot_cannot_overwrite_later_turn(streaming_app):
    body = turn()
    assert post_stream(streaming_app, body)[1][-1][0] == "done"
    thread_id = body["thread_id"]
    store.append_turn(thread_id, "stream-owner", 1, "后续提问", "后续回答")
    assert post_stream(streaming_app, body)[0]["status"] == 409
    assert len(store.read_history(thread_id, "stream-owner").messages) == 4


def test_stream_does_not_emit_tool_plan_or_tool_results(streaming_app):
    streaming_app.intent = INTENT_PROBLEM_SOLVING
    _, events = post_stream(streaming_app, turn())
    assert events[:2] == [("token", {"delta": "第一段，"}), ("token", {"delta": "第二段"})]
    assert events[-1][0] == "done"
    assert events[-1][1]["intent"] == INTENT_PROBLEM_SOLVING


def test_review_done_has_archive_and_candidate_without_duplicate_replay(streaming_app, monkeypatch):
    streaming_app.intent = INTENT_CHAT_REVIEW
    monkeypatch.setattr(
        "app.agent.nodes.generate_chat_review", lambda _: ChatReview(summary="虚构复盘结论")
    )
    monkeypatch.setattr(
        "app.api.chat.extract_observation",
        lambda _: CandidateObservation(topic="交接", observation="先交代截止时间再约定交接内容。", evidence="虚构提问"),
    )
    body = turn()
    thread_id = body["thread_id"]
    store.append_turn(thread_id, "stream-owner", 0, "虚构提问", "虚构回答")
    _, events = post_stream(streaming_app, body)
    assert "虚构复盘结论" in events[0][1]["delta"]
    name, done = events[-1]
    assert name == "done" and done["can_regenerate"]
    assert done["review"]["id"] == store.list_reviews(thread_id, "stream-owner")[0].id
    candidate = find_proposal("stream-owner", thread_id, 2)
    assert done["memory_candidate"]["memory_id"] == str(candidate.id)
    confirmed = apply_review(
        "stream-owner", candidate, status="confirmed", kind=candidate.kind,
        topic=candidate.topic, observation=candidate.observation, action="confirm", reason=None,
    )
    assert post_stream(streaming_app, body)[0]["status"] == 409
    streaming_app.reply = "复盘改写"
    _, rewritten = post_stream(streaming_app, {**body, "regenerate": True})
    assert rewritten[-1] == ("done", {
        "intent": None, "review": None, "memory_candidate": None, "can_regenerate": True,
    })
    history = store.read_history(thread_id, "stream-owner")
    assert history.regenerate_turn_id == UUID(body["turn_id"])
    assert history.messages[-1].content == "第一段，复盘改写"
    assert get_memory("stream-owner", candidate.id) == confirmed
    assert len(store.list_reviews(thread_id, "stream-owner")) == 1
    assert len(store.read_history(thread_id, "stream-owner").messages) == 4

def test_stream_simulation_start_cannot_be_replayed(streaming_app, monkeypatch):
    streaming_app.intent = INTENT_SIMULATION
    monkeypatch.setattr(
        "app.agent.nodes.simulation_node",
        lambda _: {
            "messages": [AIMessage(content="虚构模拟练习开始。")],
            "simulation": {
                "event": "started", "scenario_type": "work", "scenario": "交接演练",
                "persona": "虚构同事", "user_role": "交接人", "goal": "明确时间",
                "mode": "immersive",
            },
            "next_action": "simulation_started",
        },
    )
    body = turn()
    _, events = post_stream(streaming_app, body)
    assert events[-1][0] == "done" and events[-1][1]["can_regenerate"]
    thread_id = body["thread_id"]
    assert post_stream(streaming_app, body)[0]["status"] == 409
    streaming_app.reply = "练习开场改写"
    _, rewritten = post_stream(streaming_app, {**body, "regenerate": True})
    assert rewritten[-1][0] == "done"
    assert rewritten[-1][1]["review"] is None
    assert store.read_history(thread_id, "stream-owner").messages[-1].content == "第一段，练习开场改写"
    simulations = store.list_simulations(thread_id, "stream-owner")
    assert len(simulations) == 1 and simulations[0].status == "active"
    assert len(store.read_history(thread_id, "stream-owner").messages) == 2

def test_private_analysis_regenerates_without_persisting_pasted_material(streaming_app, monkeypatch):
    from app.agent.graph import get_stream_graph

    body = {**turn(), "message": "私密合成原文，不得持久化"}
    streaming_app.intent = INTENT_CHAT_ANALYSIS
    monkeypatch.setattr("app.agent.graph.chat_analysis_node", lambda _: {
        "messages": [AIMessage(content="分析结论")],
        "next_action": "chat_analysis",
        "analysis": {"conclusion": "分析结论"},
    })
    get_stream_graph.cache_clear()
    try:
        _, original = post_stream(streaming_app, body)
        assert original[-1][1]["can_regenerate"]
        _, updated = post_stream(streaming_app, {**body, "regenerate": True})
        assert updated[-1][0] == "done"
        assert updated[-1][1]["intent"] == INTENT_CHAT_ANALYSIS
        assert not store.read_history(body["thread_id"], "stream-owner").messages
        assert post_stream(streaming_app, {**body, "message": "改了原文", "regenerate": True})[0]["status"] == 409
        store.append_turn(body["thread_id"], "stream-owner", 0, "后来提问", "后来回复")
        assert post_stream(streaming_app, {**body, "regenerate": True})[0]["status"] == 409
    finally:
        get_stream_graph.cache_clear()


def test_first_simple_greeting_skips_remote_classification_but_streams_reply(streaming_app, monkeypatch):
    async def unexpected_classifier(*_):
        raise AssertionError("Simple first greeting does not need a separate model request")

    monkeypatch.setattr("app.agent.streaming.classify_intent_result_async", unexpected_classifier)
    _, events = post_stream(streaming_app, {**turn(), "message": "你好！"})
    assert events[0] == ("token", {"delta": "第一段，"})
    assert events[-1][1]["intent"] == INTENT_NORMAL


def test_against_old_or_unknown_turn_never_creates_a_new_reply(streaming_app):
    body = turn()
    assert post_stream(streaming_app, {**body, "regenerate": True})[0]["status"] == 409
    assert not store.read_history(body["thread_id"], "stream-owner").messages



def test_latest_legacy_reply_can_be_regenerated_without_appending_a_turn(streaming_app):
    thread_id = str(uuid4())
    store.append_turn(thread_id, "stream-owner", 0, "旧提问", "旧回复")
    before = store.read_history(thread_id, "stream-owner")
    body = {"thread_id": thread_id, "turn_id": str(before.regenerate_turn_id), "message": "旧提问", "regenerate": True}
    assert post_stream(streaming_app, {**body, "message": "另一个提问"})[0]["status"] == 409
    _, events = post_stream(streaming_app, body)
    assert events[-1][0] == "done"
    after = store.read_history(thread_id, "stream-owner")
    assert after.regenerate_turn_id == before.regenerate_turn_id
    assert after.revision == 2 and len(after.messages) == 2
    assert after.messages[-1].content == "第一段，第二段"


def test_explicit_simulation_menu_skips_remote_calls(streaming_app, monkeypatch):
    async def unexpected_classifier(*_):
        raise AssertionError("Explicit simulation menu request does not need classifier model")

    async def unexpected_astream(*_):
        raise AssertionError("Explicit simulation menu request does not need chat model")

    monkeypatch.setattr("app.agent.streaming.classify_intent_result_async", unexpected_classifier)
    monkeypatch.setattr(streaming_app, "astream", unexpected_astream)
    response, events = post_stream(
        streaming_app,
        {**turn(), "message": "我想开始模拟聊天练习，先向我介绍可以选择的场景。"},
    )
    headers = dict(response["headers"])
    assert b"no-transform" in headers[b"cache-control"]
    assert "初次认识女生" in events[0][1]["delta"]
    assert events[-1] == (
        "done",
        {"intent": INTENT_SIMULATION, "review": None, "memory_candidate": None, "can_regenerate": True},
    )
