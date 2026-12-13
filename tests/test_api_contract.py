"""验证部署仍依赖的请求校验、跨域与故障响应约定。"""

from unittest.mock import Mock
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.memory.store import MemoryStorageUnavailable


@pytest.fixture
def client(account_client):
    with account_client(create_app(), "owner") as api:
        yield api


@pytest.mark.parametrize(
    ("method", "path", "options", "field"),
    [
        ("GET", "/api/memory/not-a-uuid", {}, "memory_id"),
        ("POST", "/api/memory/00000000-0000-0000-0000-000000000001/confirm", {
            "json": {"revision": -1},
        }, "revision"),
    ],
)
def test_memory_bad_inputs_return_validation_details(client, method, path, options, field):
    response = client.request(method, path, **options)

    assert response.status_code == 422
    assert any(detail["loc"][-1] == field for detail in response.json()["detail"])
    assert UUID(response.headers["X-Request-ID"])


def test_memory_storage_failure_has_safe_503_detail(client, monkeypatch):
    unavailable = Mock(side_effect=MemoryStorageUnavailable("数据库驱动内部异常"))
    monkeypatch.setattr("app.api.memory.store.list_confirmed_memories", unavailable)

    response = client.get("/api/memory")

    unavailable.assert_called_once_with("owner")
    assert response.status_code == 503
    assert response.json() == {"detail": "个人记忆暂时不可用"}
    assert UUID(response.headers["X-Request-ID"])


def test_cors_preflight_matches_configured_origin_and_keeps_request_id(monkeypatch):
    origin = "http://127.0.0.1:8080"
    monkeypatch.setattr("app.main.get_settings", lambda: Settings(cors_origins=origin))

    with TestClient(create_app()) as client:
        allow = client.options("/api/chat", headers={
            "Origin": origin, "Access-Control-Request-Method": "POST",
        })
        deny = client.options("/api/chat", headers={
            "Origin": "http://127.0.0.1:8081", "Access-Control-Request-Method": "POST",
        })
        health = client.get("/health", headers={"Origin": origin})

    assert allow.status_code == 200 and allow.headers["Access-Control-Allow-Origin"] == origin
    assert deny.status_code == 400 and "Access-Control-Allow-Origin" not in deny.headers
    assert health.status_code == 200
    assert "x-request-id" in health.headers["Access-Control-Expose-Headers"].lower()
    assert all(UUID(response.headers["X-Request-ID"]) for response in (allow, deny, health))


def test_chat_rate_limit_blocks_excess_requests(client, make_fake_llm, monkeypatch):
    make_fake_llm()
    monkeypatch.setattr("app.api.chat.get_settings", lambda: Settings(chat_rate_limit_max_requests=1))
    monkeypatch.setattr(
        "app.api.chat._prepare_chat",
        lambda req, uid: (type("Snap", (), {"revision": 0, "messages": []})(), None, [], [], [], None, []),
    )
    monkeypatch.setattr(
        "app.api.chat._finish_chat",
        lambda req, uid, snap, result, reply, pending: {
            "reply": reply,
            "thread_id": req.thread_id,
        },
    )

    first = client.post("/api/chat", json={"thread_id": "t-rate", "message": "你好"})
    second = client.post("/api/chat", json={"thread_id": "t-rate", "message": "你好"})
    assert first.status_code == 200
    assert second.status_code == 429


def test_docs_disabled_when_expose_docs_is_false(monkeypatch):
    monkeypatch.setattr("app.main.get_settings", lambda: Settings(expose_docs=False))
    with TestClient(create_app()) as client:
        assert client.get("/docs").status_code == 404
        assert client.get("/openapi.json").status_code == 404
