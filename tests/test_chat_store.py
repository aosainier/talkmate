"""用本机 PostgreSQL 验证会话归属、并发写入拒绝和完整问答回滚。"""

import pytest
from psycopg import sql

from app.agent.graph import build_graph
from app.chat import store
from app.main import create_app


def test_store_rejects_wrong_owner_and_anonymous_takeover(chat_db):
    assert store.read_history("named", "owner") == store.SessionHistory(0, [])
    store.append_turn("named", "owner", 0, "第一问", "第一答")
    store.append_turn("anonymous", None, 0, "匿名问", "匿名答")

    with pytest.raises(store.SessionNotFound):
        store.read_history("named", "other")
    with pytest.raises(store.SessionNotFound):
        store.read_history("named", None)
    with pytest.raises(store.SessionNotFound):
        store.append_turn("named", "other", 0, "不应写入", "不应保存")
    with pytest.raises(store.SessionNotFound):
        store.append_turn("anonymous", "owner", 1, "不应写入", "不应保存")

    history = store.read_history("named", "owner")
    assert history.revision == 1
    assert history.messages == [store.StoredMessage("user", "第一问"), store.StoredMessage("assistant", "第一答")]
    assert history.regenerate_turn_id is not None
    assert store.read_history("anonymous", None).messages[0].content == "匿名问"
    with chat_db() as connection:
        assert connection.execute("SELECT id FROM users").fetchall() == [("owner",)]


def test_stale_chat_versions_do_not_append_out_of_order(chat_db):
    store.append_turn("thread", "user", 0, "开场", "回应")
    first = store.read_history("thread", "user")
    second = store.read_history("thread", "user")

    store.append_turn("thread", "user", first.revision, "先保存的提问", "先保存的回复")
    with pytest.raises(store.SessionChanged):
        store.append_turn("thread", "user", second.revision, "迟到的提问", "迟到的回复")

    updated = store.read_history("thread", "user")
    assert updated.revision == 2
    assert [message.content for message in updated.messages] == ["开场", "回应", "先保存的提问", "先保存的回复"]


def test_database_failure_rolls_back_the_new_user_session_and_turn(chat_db):
    with chat_db() as connection:
        connection.execute("ALTER TABLE chat_messages ADD CHECK (content <> 'test-rejected')")

    with pytest.raises(store.ChatStorageUnavailable):
        store.append_turn("thread", "user", 0, "这个问题也不能留下", "test-rejected")

    with chat_db() as connection:
        counts = connection.execute(
            "SELECT (SELECT count(*) FROM users), (SELECT count(*) FROM chat_sessions), "
            "(SELECT count(*) FROM chat_messages)"
        ).fetchone()
        assert counts == (0, 0, 0)


def test_http_chat_restores_context_from_postgres_after_a_fresh_graph(chat_db, make_fake_llm, monkeypatch, account_client):
    fake = make_fake_llm()
    graph = build_graph()
    monkeypatch.setattr("app.api.chat.get_chat_graph", lambda: graph)
    request = {"thread_id": "restart"}
    with account_client(create_app(), "owner") as client:
        assert client.post("/api/chat", json={**request, "message": "初次聊天"}).status_code == 200

    graph = build_graph()
    with account_client(create_app(), "owner") as restarted:
        history = restarted.get("/api/chat/restart/history")
        assert history.status_code == 200
        assert [message["content"] for message in history.json()["messages"]] == ["初次聊天", "fake-reply"]
        assert restarted.post("/api/chat", json={**request, "message": "接着聊"}).status_code == 200

    assert [message.content for message in fake.chat_inputs[-1][1:]] == ["初次聊天", "fake-reply", "接着聊"]


def test_long_history_keeps_model_context_bounded_and_api_history_complete(chat_db, make_fake_llm, account_client):
    fake = make_fake_llm()
    with chat_db() as connection:
        connection.execute("INSERT INTO users (id) VALUES ('owner')")
        connection.execute("INSERT INTO chat_sessions (thread_id, user_id, revision) VALUES ('long', 'owner', 50)")
        connection.execute(
            """
            INSERT INTO chat_messages (thread_id, role, content)
            SELECT 'long', CASE WHEN i % 2 = 1 THEN 'user' ELSE 'assistant' END, '历史-' || i
            FROM generate_series(1, 100) AS i ORDER BY i
            """
        )

    recent = store.read_history("long", "owner")
    assert recent.revision == 50
    assert [message.content for message in recent.messages] == [f"历史-{i}" for i in range(71, 101)]

    with account_client(create_app(), "owner") as client:
        response = client.post("/api/chat", json={"thread_id": "long", "message": "接着聊"})
        assert response.status_code == 200
        history = client.get("/api/chat/long/history")
        assert history.status_code == 200
        assert [message["content"] for message in history.json()["messages"]] == [
            *(f"历史-{i}" for i in range(1, 101)), "接着聊", "fake-reply",
        ]

    prompt = fake.chat_inputs[-1]
    assert len(prompt) == 31
    assert [message.content for message in prompt[1:]] == [
        *(f"历史-{i}" for i in range(72, 101)), "接着聊",
    ]


def test_archive_endpoints_page_in_newest_order_and_keep_owner_checks(chat_db, account_client):
    with chat_db() as connection:
        connection.execute("INSERT INTO users (id) VALUES ('owner')")
        connection.execute("INSERT INTO chat_sessions (thread_id, user_id, revision) VALUES ('archive', 'owner', 53)")
        connection.execute(
            """
            INSERT INTO chat_reviews (thread_id, user_id, source_revision, mode, summary, detail)
            SELECT 'archive', 'owner', i, 'standard', '复盘', '{}' FROM generate_series(1, 53) AS i
            """
        )
        connection.execute(
            """
            INSERT INTO chat_analyses (thread_id, user_id, source_revision, source, conclusion)
            SELECT 'archive', 'owner', i, 'external_chat', '{}' FROM generate_series(1, 53) AS i
            """
        )
        connection.execute(
            """
            INSERT INTO chat_scores (thread_id, user_id, source_revision, scope, conclusion)
            SELECT 'archive', 'owner', i, 'single', '{}' FROM generate_series(1, 53) AS i
            """
        )
        connection.execute(
            """
            INSERT INTO simulations (thread_id, user_id, source_revision, scenario_type, scenario, persona, mode, status)
            SELECT 'archive', 'owner', i, '自定义', '练习场景', '角色', 'coach', 'finished'
            FROM generate_series(1, 53) AS i
            """
        )
        tables = {
            "reviews": "chat_reviews",
            "analyses": "chat_analyses",
            "scores": "chat_scores",
            "simulations": "simulations",
        }
        expected_ids = {}
        for endpoint, table in tables.items():
            rows = connection.execute(
                sql.SQL("SELECT id FROM {} WHERE thread_id = 'archive' ORDER BY id DESC").format(
                    sql.Identifier(table)
                )
            ).fetchall()
            expected_ids[endpoint] = [row[0] for row in rows]

    with account_client(create_app(), "owner") as client:
        other = account_client(client.app, "other")
        for endpoint, ids in expected_ids.items():
            assert len(ids) == 53
            path = f"/api/chat/archive/{endpoint}"
            first = client.get(path)
            assert first.status_code == 200
            assert [item["id"] for item in first.json()] == ids[:50]

            second = client.get(path, params={"offset": 50})
            assert second.status_code == 200
            assert [item["id"] for item in second.json()] == ids[50:]

            custom = client.get(path, params={"limit": 2, "offset": 1})
            assert custom.status_code == 200
            assert [item["id"] for item in custom.json()] == ids[1:3]
            assert client.get(path, params={"offset": 53}).json() == []
            assert other.get(path, params={"offset": 53}).status_code == 404
            assert client.get(f"/api/chat/missing/{endpoint}").status_code == 404

            for invalid in ({"limit": 0}, {"limit": 101}, {"offset": -1}, {"offset": 2**63}):
                assert client.get(path, params=invalid).status_code == 422
