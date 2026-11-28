"""聊天接口测试（离线、零 API 成本）。

覆盖第一阶段的用户入口：
1. 正常聊天：返回回复、意图、thread_id 回显；
2. 参数校验：空消息 422；
3. 会话历史：对话后可查历史，中间消息被过滤；
4. 会话隔离：不同 thread_id 互不可见；
5. 统一异常出口：模型层故障 -> 502 友好文案，堆栈不外泄。
"""

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client():
    return TestClient(app)


def _chat(client, message: str, thread_id: str):
    return client.post(
        "/api/chat", json={"message": message, "thread_id": thread_id}
    )


def test_chat_happy_path(make_fake_llm, client):
    make_fake_llm()  # 默认意图：普通交流

    resp = _chat(client, "你好呀", "api-1")

    assert resp.status_code == 200
    body = resp.json()
    assert body["reply"] == "fake-reply"
    assert body["thread_id"] == "api-1"
    assert body["intent"] == "普通交流"


def test_chat_empty_message_rejected(make_fake_llm, client):
    make_fake_llm()
    resp = _chat(client, "", "api-1")
    assert resp.status_code == 422


def test_history_after_chat(make_fake_llm, client):
    make_fake_llm()

    _chat(client, "第一句话", "api-h")
    resp = client.get("/api/chat/api-h/history")

    assert resp.status_code == 200
    messages = resp.json()["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[0]["content"] == "第一句话"
    assert messages[1]["content"] == "fake-reply"


def test_threads_are_isolated_via_api(make_fake_llm, client):
    make_fake_llm()

    _chat(client, "A线程的话", "api-a")
    _chat(client, "B线程的话", "api-b")

    history_a = client.get("/api/chat/api-a/history").json()
    contents = [m["content"] for m in history_a["messages"]]
    assert contents == ["A线程的话", "fake-reply"]
    assert all("B线程" not in c for c in contents)


def test_llm_failure_maps_to_502(make_fake_llm, client):
    make_fake_llm(chat_error=RuntimeError("模拟模型服务宕机"))

    resp = _chat(client, "你好", "api-e")

    assert resp.status_code == 502
    assert "暂时不可用" in resp.json()["detail"]
    # 内部异常信息不外泄
    assert "RuntimeError" not in resp.json()["detail"]
