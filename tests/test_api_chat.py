"""用假模型和内存会话存储验证聊天、历史与会话归属。"""

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app.agent.graph import build_graph
from app.agent.intent import INTENT_CHAT_ANALYSIS, INTENT_PROBLEM_SOLVING, IntentResult
from app.api import chat as chat_api
from app.chat.store import (
    ChatStorageUnavailable,
    SessionChanged,
    SessionHistory,
    SessionNotFound,
    StoredMessage,
)
from app.main import app


@pytest.fixture
def client(monkeypatch, account_client):
    sessions: dict[str, tuple[str | None, SessionHistory]] = {}

    def read_history(thread_id, user_id, *, limit=None, require_existing=False):
        if thread_id not in sessions:
            if require_existing:
                raise SessionNotFound
            return SessionHistory(revision=0, messages=[])
        owner, history = sessions[thread_id]
        if owner != user_id:
            raise SessionNotFound
        return history

    def append_turn(thread_id, user_id, expected_revision, user_message, assistant_message):
        history = read_history(thread_id, user_id)
        if history.revision != expected_revision:
            raise SessionChanged
        messages = [
            *history.messages,
            StoredMessage("user", user_message),
            StoredMessage("assistant", assistant_message),
        ]
        sessions[thread_id] = (user_id, SessionHistory(history.revision + 1, messages))
        return history.revision + 1

    monkeypatch.setattr(chat_api, "read_history", read_history)
    monkeypatch.setattr(chat_api, "append_turn", append_turn)
    monkeypatch.setattr(chat_api, "relevant_observations", lambda *_: [])
    monkeypatch.setattr(chat_api, "load_score_digest", lambda *_: [])
    return account_client(app, "owner")


def _chat(client, message: str, thread_id: str, user_id: str | None = None):
    payload = {"message": message, "thread_id": thread_id}
    if user_id is not None:
        payload["user_id"] = user_id
    return client.post("/api/chat", json=payload)


def test_chat_happy_path(make_fake_llm, client):
    make_fake_llm()  # 默认意图：普通交流

    resp = _chat(client, "你好呀", "api-1", "unused-legacy-label")

    assert resp.status_code == 200
    body = resp.json()
    assert body["reply"] == "fake-reply"
    assert body["thread_id"] == "api-1"
    assert client.get("/api/chat/api-1/history").status_code == 200
    assert body["intent"] == "普通交流"


def test_chat_empty_message_rejected(make_fake_llm, client):
    make_fake_llm()
    resp = _chat(client, "", "api-1")
    assert resp.status_code == 422


def test_history_only_contains_visible_messages(make_fake_llm, client):
    make_fake_llm(
        structured={
            IntentResult: IntentResult(intent=INTENT_PROBLEM_SOLVING, confidence=0.99, reason="需要工具"),
        },
        replies=[
            AIMessage(content="", tool_calls=[{"name": "get_current_time", "args": {}, "id": "time-1"}]),
            AIMessage(content="fake-reply"),
        ],
    )
    assert _chat(client, "第一句话", "api-h").status_code == 200
    resp = client.get("/api/chat/api-h/history")

    assert resp.status_code == 200
    assert resp.json()["messages"] == [
        {"role": "user", "content": "第一句话"},
        {"role": "assistant", "content": "fake-reply"},
    ]


def test_threads_are_isolated_via_api(make_fake_llm, client):
    make_fake_llm()

    assert _chat(client, "A线程的话", "api-a").status_code == 200
    assert _chat(client, "B线程的话", "api-b").status_code == 200
    history_a = client.get("/api/chat/api-a/history").json()
    assert [m["content"] for m in history_a["messages"]] == ["A线程的话", "fake-reply"]


def test_llm_failure_maps_to_502(make_fake_llm, client):
    make_fake_llm(chat_error=RuntimeError("模拟模型服务宕机"))
    resp = _chat(client, "你好", "api-e")

    assert resp.status_code == 502
    assert "暂时不可用" in resp.json()["detail"]
    assert "RuntimeError" not in resp.json()["detail"]
    assert client.get("/api/chat/api-e/history").status_code == 404


def test_chat_recovers_history_with_a_fresh_graph(make_fake_llm, client, monkeypatch):
    fake = make_fake_llm()
    graph = build_graph()
    monkeypatch.setattr(chat_api, "get_chat_graph", lambda: graph)
    history_url = "/api/chat/api-restart/history"

    empty_history = client.get(history_url)
    assert empty_history.status_code == 404
    assert _chat(client, "重启前的问题", "api-restart").status_code == 200

    graph = build_graph()
    history = client.get(history_url)
    assert history.status_code == 200
    assert [m["content"] for m in history.json()["messages"]] == ["重启前的问题", "fake-reply"]

    assert _chat(client, "重启后的追问", "api-restart").status_code == 200
    assert [m.content for m in fake.chat_inputs[-1][1:]] == [
        "重启前的问题",
        "fake-reply",
        "重启后的追问",
    ]


@pytest.mark.parametrize("other_user_id", ["visitor", None])
def test_wrong_owner_cannot_read_or_append_to_a_session(make_fake_llm, client, other_user_id, account_client):
    fake = make_fake_llm()
    assert _chat(client, "私人消息", "api-owner", "owner").status_code == 200

    history_url = "/api/chat/api-owner/history"
    other_client = TestClient(app) if other_user_id is None else account_client(app, other_user_id)
    expected = 401 if other_user_id is None else 404
    assert other_client.get(history_url).status_code == expected
    assert _chat(other_client, "越权追加", "api-owner").status_code == expected
    assert len(fake.chat_inputs) == 1

    owner_history = client.get(history_url, params={"user_id": "owner"})
    assert owner_history.status_code == 200
    assert [m["content"] for m in owner_history.json()["messages"]] == ["私人消息", "fake-reply"]


def test_storage_read_error_returns_503_without_calling_model(make_fake_llm, client, monkeypatch):
    fake = make_fake_llm()

    def unavailable(*args, **kwargs):
        raise ChatStorageUnavailable("数据库内部信息")

    monkeypatch.setattr(chat_api, "read_history", unavailable)
    responses = [
        _chat(client, "消息", "api-db-read-error"),
        client.get("/api/chat/api-db-read-error/history"),
    ]

    assert [resp.status_code for resp in responses] == [503, 503]
    assert all("数据库内部信息" not in resp.text for resp in responses)
    assert fake.chat_inputs == []


@pytest.mark.parametrize("error_type, status_code", [(ChatStorageUnavailable, 503), (SessionChanged, 409)])
def test_failed_commit_does_not_reach_history_or_next_turn(
    make_fake_llm, client, monkeypatch, error_type, status_code
):
    fake = make_fake_llm()
    assert _chat(client, "已保存的问题", "api-db-write-error").status_code == 200

    def reject_write(*args):
        raise error_type

    with monkeypatch.context() as failing_store:
        failing_store.setattr(chat_api, "append_turn", reject_write)
        assert _chat(client, "保存失败的问题", "api-db-write-error").status_code == status_code

    history = client.get("/api/chat/api-db-write-error/history").json()["messages"]
    assert [m["content"] for m in history] == ["已保存的问题", "fake-reply"]

    assert _chat(client, "第三次提问", "api-db-write-error").status_code == 200
    assert [m.content for m in fake.chat_inputs[-1][1:]] == ["已保存的问题", "fake-reply", "第三次提问"]


def test_external_chat_analysis_is_not_archived(make_fake_llm, client):
    make_fake_llm(
        structured={
            IntentResult: IntentResult(intent=INTENT_CHAT_ANALYSIS, confidence=0.99, reason="分析外部对话"),
        },
    )
    response = _chat(client, "请分析这个外部聊天片段：一段待分析的原文", "api-analysis", "owner")

    assert response.status_code == 200
    assert response.json()["intent"] == INTENT_CHAT_ANALYSIS
    assert client.get("/api/chat/api-analysis/history").status_code == 404
