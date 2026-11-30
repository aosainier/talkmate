"""验证部署仍依赖的请求校验、跨域与故障响应约定。"""

from unittest.mock import Mock
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.memory.store import MemoryStorageUnavailable


@pytest.fixture
def client():
    with TestClient(create_app()) as api:
        yield api


@pytest.mark.parametrize(
    ("method", "path", "options", "field"),
    [
        ("GET", "/api/memory", {}, "user_id"),
        ("GET", "/api/memory/not-a-uuid", {"params": {"user_id": "owner"}}, "memory_id"),
        ("POST", "/api/memory/00000000-0000-0000-0000-000000000001/confirm", {
            "json": {"user_id": "owner", "revision": -1},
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

    response = client.get("/api/memory", params={"user_id": "owner"})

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
