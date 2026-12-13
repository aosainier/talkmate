"""验证登录会话和跨账号的数据库隔离。"""

from collections import OrderedDict
from uuid import uuid4

from fastapi.testclient import TestClient
import pytest

from app.api import auth as auth_api
from app.chat import store as chat_store
from app.core.config import Settings
from app.main import create_app
from app.memory import store as memory_store
from scripts.migrate_workspace import migrate_workspace


HEADERS = {"X-TalkMate-Request": "1"}
PASSWORD = "demo-password-for-tests"


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setattr(auth_api, "get_settings", lambda: Settings(allow_legacy_demo=False))
    monkeypatch.setattr(auth_api, "_attempts", OrderedDict())
    return create_app()


def register(client, username):
    return client.post("/api/auth/register", json={"username": username, "password": PASSWORD}, headers=HEADERS)


def test_private_api_requires_login_and_auth_validation_hides_input(app):
    with TestClient(app) as client:
        assert client.get("/api/chat/sessions").status_code == 401
        assert client.get("/api/memory", params={"user_id": "old-owner"}).status_code == 401
        assert client.post("/api/auth/logout").status_code == 403
        invalid = register(client, "invalid-name")
        assert invalid.status_code == 422
        assert PASSWORD not in invalid.text


def test_registration_login_expiry_and_logout(app, chat_db):
    with TestClient(app, base_url="https://testserver") as client:
        registered = register(client, "First_User")
        assert registered.status_code == 201
        assert registered.json()["username"] == "first_user"
        cookie = registered.headers["set-cookie"].lower()
        assert "httponly" in cookie and "secure" in cookie and "samesite=strict" in cookie
        assert client.get("/api/auth/me").json() == registered.json()
        assert register(client, "FIRST_USER").status_code == 409

        with chat_db() as connection:
            saved = connection.execute("SELECT password_hash FROM accounts").fetchone()[0]
            assert saved != PASSWORD.encode()
            connection.execute("UPDATE auth_sessions SET expires_at = now() - interval '1 second'")

        assert client.get("/api/auth/me").status_code == 401
        wrong = client.post("/api/auth/login", json={"username": "first_user", "password": "wrong-password"}, headers=HEADERS)
        assert wrong.status_code == 401
        login = client.post("/api/auth/login", json={"username": "FIRST_USER", "password": PASSWORD}, headers=HEADERS)
        assert login.status_code == 200 and login.json() == registered.json()
        token = client.cookies.get(auth_api.SESSION_COOKIE)
        logout = client.post("/api/auth/logout", headers=HEADERS)
        assert logout.status_code == 204
        assert "secure" in logout.headers["set-cookie"].lower()
        client.cookies.set(auth_api.SESSION_COOKIE, token)
        assert client.get("/api/auth/me").status_code == 401


def test_login_rate_limit_respects_trusted_proxy_only(chat_db, monkeypatch):
    monkeypatch.setattr(auth_api, "_attempts", OrderedDict())
    monkeypatch.setattr(auth_api, "_ATTEMPT_LIMIT", 2)

    monkeypatch.setattr(auth_api, "get_settings", lambda: Settings(allow_legacy_demo=False, trusted_proxy_ips=""))
    with TestClient(create_app(), client=("198.51.100.10", 50000)) as client:
        for ip in ("203.0.113.1", "203.0.113.2"):
            r = client.post(
                "/api/auth/login",
                json={"username": "nobody", "password": PASSWORD},
                headers={**HEADERS, "X-Forwarded-For": ip},
            )
            assert r.status_code == 401
        blocked = client.post(
            "/api/auth/login",
            json={"username": "nobody", "password": PASSWORD},
            headers={**HEADERS, "X-Forwarded-For": "203.0.113.3"},
        )
        assert blocked.status_code == 429

    monkeypatch.setattr(auth_api, "_attempts", OrderedDict())
    monkeypatch.setattr(auth_api, "get_settings", lambda: Settings(allow_legacy_demo=False, trusted_proxy_ips="127.0.0.1"))
    with TestClient(create_app(), client=("127.0.0.1", 50000)) as proxied:
        for ip in ("203.0.113.1", "203.0.113.1", "203.0.113.2"):
            r = proxied.post(
                "/api/auth/login",
                json={"username": "nobody", "password": PASSWORD},
                headers={**HEADERS, "X-Forwarded-For": ip},
            )
            assert r.status_code == 401
        same_ip_blocked = proxied.post(
            "/api/auth/login",
            json={"username": "nobody", "password": PASSWORD},
            headers={**HEADERS, "X-Forwarded-For": "203.0.113.1"},
        )
        assert same_ip_blocked.status_code == 429


def test_authenticated_resources_are_scoped_to_current_account(app, chat_db, make_fake_llm, monkeypatch):
    make_fake_llm()
    with TestClient(app) as first, TestClient(app) as second, TestClient(app) as anonymous:
        first_id = register(first, "first_user").json()["user_id"]
        second_id = register(second, "second_user").json()["user_id"]
        payload = {"thread_id": "first-thread", "message": "你好"}

        assert first.post("/api/chat", json=payload).status_code == 403
        assert first.post("/api/chat", json=payload, headers=HEADERS).status_code == 200
        assert [item["id"] for item in first.get("/api/chat/sessions").json()] == ["first-thread"]
        assert second.get("/api/chat/sessions").json() == []
        assert second.get("/api/chat/first-thread/history").status_code == 404
        assert second.get("/api/chat/first-thread/reviews", params={"user_id": first_id}).status_code == 404
        assert second.post("/api/chat", json={**payload, "user_id": first_id}, headers=HEADERS).status_code == 404
        assert first.get("/api/chat/first-thread/history").json()["messages"][0]["content"] == "你好"

        memory = memory_store.create_proposal(first_id, "first-thread", 1, "话题", "沟通观察")
        assert second.get(f"/api/memory/{memory.id}", params={"user_id": second_id}).status_code == 404
        assert second.get("/api/memory", params={"user_id": first_id}).json() == []
        assert first.get(f"/api/memory/{memory.id}", params={"user_id": first_id}).status_code == 200
        assert first.get("/api/chat/sessions").json()[0]["candidate_id"] == str(memory.id)

        monkeypatch.setattr(auth_api, "get_settings", lambda: Settings(allow_legacy_demo=True))
        assert anonymous.get("/api/chat/first-thread/history", params={"user_id": first_id}).status_code == 401


def test_migration_reconnects_legacy_conversation_and_memory(app, chat_db):
    old_id = "local-" + uuid4().hex
    chat_store.append_turn("legacy-thread", old_id, 0, "旧对话", "旧回复")
    memory = memory_store.create_proposal(old_id, "legacy-thread", 1, "旧话题", "旧观察")
    with TestClient(app) as client:
        account = register(client, "new_owner").json()
        assert migrate_workspace(old_id, "new_owner")["chat_sessions"] == 1
        assert client.get("/api/chat/sessions").json() == []

        migrated = migrate_workspace(old_id, "new_owner", apply=True)
        assert migrated["chat_sessions"] == migrated["user_memory"] == 1
        assert migrate_workspace(old_id, "new_owner", apply=True)["chat_sessions"] == 0
        assert client.get("/api/chat/sessions").json()[0]["id"] == "legacy-thread"
        assert client.get("/api/chat/legacy-thread/history").json()["messages"][0]["content"] == "旧对话"
        response = client.get(f"/api/memory/{memory.id}", params={"user_id": account["user_id"]})
        assert response.json()["memory"]["observation"] == "旧观察"
