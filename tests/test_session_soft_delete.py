from time import monotonic
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.api import chat as chat_api
from app.chat import store
from app.core import db
from app.main import app
from app.memory import store as memory


def test_delete_session_route_uses_only_the_signed_in_account(monkeypatch, account_client):
    calls = []

    def delete(thread_id, user_id):
        calls.append((thread_id, user_id))
        if user_id != "owner":
            raise store.SessionNotFound

    monkeypatch.setattr(chat_api, "soft_delete_session", delete)
    path = "/api/chat/session"
    with TestClient(app) as anonymous:
        assert anonymous.delete(path).status_code == 401
    with account_client(app, "owner") as owner, account_client(app, "viewer") as viewer:
        assert owner.delete(path, headers={"X-TalkMate-Request": "0"}).status_code == 403
        forbidden = viewer.delete(path, params={"user_id": "owner"})
        assert forbidden.status_code == 404
        assert forbidden.json()["detail"] == "会话不存在"
        deleted = owner.delete(path, params={"user_id": "viewer"})
        assert deleted.status_code == 204
        assert deleted.content == b""
        assert deleted.headers["Cache-Control"] == "no-store"
    assert calls == [("session", "viewer"), ("session", "owner")]


def test_delete_hides_owned_session_but_keeps_original_rows(chat_db, account_client):
    turn_id = uuid4()
    revision = store.append_turn("session", "owner", 0, "原问题", "原回复", stream_turn_id=turn_id)
    store.append_turn("other", "owner", 0, "仍可用", "回复")
    store.store_review("session", "owner", revision, {"mode": "standard", "summary": "复盘"})
    store.store_analysis("session", "owner", revision, {"subject": "talkmate_session"})
    store.store_score("session", "owner", revision, {"scope": "single"})
    store.store_simulation("session", "owner", revision, {
        "mode": "coach", "scenario_type": "沟通", "scenario": "说明", "persona": "同事", "goal": "交流",
    })
    candidate = memory.create_proposal("owner", "session", revision, "主题", "观察")
    memory.apply_review(
        "owner", candidate, status="confirmed", kind="observation", topic="主题", observation="观察",
        action="confirm", reason=None,
    )

    with account_client(app, "owner") as owner, account_client(app, "viewer") as viewer:
        assert viewer.delete("/api/chat/session").status_code == 404
        assert {item["id"] for item in owner.get("/api/chat/sessions").json()} == {"session", "other"}
        assert owner.delete("/api/chat/session").status_code == 204
        assert owner.delete("/api/chat/session").status_code == 204
        assert viewer.delete("/api/chat/session").status_code == 404
        assert [item["id"] for item in owner.get("/api/chat/sessions").json()] == ["other"]
        for kind in ("history", "reviews", "analyses", "scores", "simulations"):
            assert owner.get(f"/api/chat/session/{kind}").status_code == 404
        assert owner.post("/api/chat/session/memory/candidates").status_code == 404
        request = {"thread_id": "session", "message": "原问题"}
        assert owner.post("/api/chat", json=request).status_code == 404
        assert owner.post("/api/chat/stream", json={**request, "turn_id": str(turn_id)}).status_code == 404
        assert owner.get("/api/memory").json()[0]["id"] == str(candidate.id)

    with pytest.raises(store.SessionNotFound):
        store.append_turn("session", "owner", revision, "迟到的请求", "迟到的回复")
    with pytest.raises(store.SessionNotFound):
        store.store_analysis("session", "owner", revision, {"subject": "external_chat"})
    with pytest.raises(memory.MemoryNotFound):
        memory.create_proposal("owner", "session", revision, "迟到的候选", "观察")
    store.update_simulation_mode("session", "owner", "immersive")
    store.finish_simulation("session", "owner", None)
    assert store.load_active_simulation("session", "owner") is None
    assert store.load_score_digest("owner") == []
    assert [item["kind"] for item in store.load_growth_timeline("owner")] == ["memory"]

    with chat_db() as connection:
        row = connection.execute(
            "SELECT revision, deleted_at FROM chat_sessions WHERE thread_id = 'session'"
        ).fetchone()
        assert row[0] == revision
        assert row[1] is not None
        assert connection.execute(
            "SELECT content FROM chat_messages WHERE thread_id = 'session' ORDER BY id"
        ).fetchall() == [("原问题",), ("原回复",)]
        assert connection.execute(
            "SELECT summary FROM chat_reviews WHERE thread_id = 'session'"
        ).fetchone() == ("复盘",)
        assert connection.execute(
            "SELECT status, mode FROM simulations WHERE thread_id = 'session'"
        ).fetchone() == ("active", "coach")


def test_delete_reserves_unsaved_thread_and_discards_private_context(chat_db, account_client, monkeypatch):
    with chat_db() as connection:
        connection.execute("INSERT INTO users (id) VALUES ('draft-owner')")

    thread_id = "unsaved"
    key = (thread_id, "draft-owner")
    request = chat_api.StreamChatRequest(thread_id=thread_id, message="草稿", turn_id=uuid4())
    monkeypatch.setattr(chat_api, "_PENDING_ANALYSIS_MATERIAL", {})
    monkeypatch.setattr(chat_api, "_PRIVATE_REPLIES", {})
    chat_api._save_analysis_material(key, (monotonic(), request.message))
    chat_api._remember_private_reply(key, request, 0, "仅在内存的分析")

    with account_client(app, "draft-owner") as owner, account_client(app, "viewer") as viewer:
        assert owner.delete(f"/api/chat/{thread_id}").status_code == 204
        assert owner.delete(f"/api/chat/{thread_id}").status_code == 204
        assert viewer.delete(f"/api/chat/{thread_id}").status_code == 404
        assert owner.get("/api/chat/sessions").json() == []
        assert owner.post("/api/chat/stream", json={
            **request.model_dump(mode="json"), "regenerate": True,
        }).status_code == 404

    assert key not in chat_api._PENDING_ANALYSIS_MATERIAL
    assert key not in chat_api._PRIVATE_REPLIES
    with pytest.raises(store.SessionNotFound):
        store.append_turn(thread_id, "draft-owner", 0, "迟到的第一条消息", "回复")
    with pytest.raises(store.SessionNotFound):
        store.store_analysis(thread_id, "draft-owner", 0, {"subject": "external_chat"})
    with chat_db() as connection:
        assert connection.execute(
            "SELECT user_id, revision, deleted_at IS NOT NULL FROM chat_sessions WHERE thread_id = %s",
            (thread_id,),
        ).fetchone() == ("draft-owner", 0, True)
        assert connection.execute(
            "SELECT count(*) FROM chat_messages WHERE thread_id = %s", (thread_id,),
        ).fetchone() == (0,)


def test_schema_upgrade_adds_deleted_at_and_preserves_existing_rows(fresh_schema_db):
    with fresh_schema_db() as connection:
        connection.execute(
            """
            CREATE TABLE chat_sessions (
                thread_id TEXT PRIMARY KEY,
                user_id TEXT,
                revision BIGINT NOT NULL DEFAULT 0,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            """
        )
        connection.execute("INSERT INTO chat_sessions (thread_id) VALUES ('legacy')")

    db.init_db()
    db.init_db()

    with fresh_schema_db() as connection:
        row = connection.execute("SELECT deleted_at FROM chat_sessions WHERE thread_id = 'legacy'").fetchone()
        assert row == (None,)
