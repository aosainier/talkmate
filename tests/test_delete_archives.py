"""用本机 PostgreSQL 测试事务验证存档清理的范围、回滚和确认。"""

import pytest
from fastapi.testclient import TestClient

from app.chat import store
from app.main import create_app
from app.memory import store as memory_store
from scripts import delete_archives


def _add_review(thread_id, owner, revision, summary="验收复盘"):
    return store.store_review(
        thread_id, owner, revision, {"mode": "standard", "summary": summary}
    ).id


def _start_simulation(thread_id, owner, revision):
    return store.store_simulation(thread_id, owner, revision, {
        "scenario_type": "自定义", "scenario": "会议表达", "persona": "同事", "mode": "coach",
    }).id


def _seed_archives(thread_id, owner):
    revision = store.append_turn(thread_id, owner, 0, "验收问题", "验收回复")
    review_id = _add_review(thread_id, owner, revision)
    analysis = store.store_analysis(thread_id, owner, revision, {"subject": "talkmate_session"})
    score = store.store_score(thread_id, owner, revision, {"scope": "single", "overall": 4})
    simulation_id = _start_simulation(thread_id, owner, revision)
    store.finish_simulation(thread_id, owner, {"goal_assessment": "验收模拟复盘"})
    return {
        "reviews": [review_id], "analyses": [analysis.id],
        "scores": [score.id], "simulations": [simulation_id],
    }


def test_delete_previewed_archives_preserves_history_memory_and_other_sessions(chat_db):
    owner, thread_id = "archive-owner", "target-thread"
    expected = _seed_archives(thread_id, owner)
    same_owner_ids = _seed_archives("other-thread", owner)
    other_owner_ids = _seed_archives("foreign-thread", "other-owner")
    active_simulation = _start_simulation(thread_id, owner, 1)
    memory = memory_store.create_proposal(owner, thread_id, 1, "会议", "先梳理发言要点。")

    preview = store.preview_archives(thread_id, owner)
    assert preview == expected
    with pytest.raises(store.SessionNotFound):
        store.preview_archives(thread_id, "other-owner")
    with pytest.raises(store.SessionNotFound):
        store.delete_archives(thread_id, "other-owner", preview)
    with pytest.raises(store.SessionNotFound):
        store.preview_archives("missing-thread", owner)
    with pytest.raises(store.SessionNotFound):
        store.delete_archives("missing-thread", owner, {})

    late_review = _add_review(thread_id, owner, 1, summary="确认后新增的存档")
    selected = {
        kind: ids + same_owner_ids[kind] + other_owner_ids[kind]
        for kind, ids in preview.items()
    }
    selected["simulations"].append(active_simulation)
    assert store.delete_archives(thread_id, owner, selected) == dict.fromkeys(expected, 1)
    assert store.delete_archives(thread_id, owner, selected) == dict.fromkeys(expected, 0)

    with TestClient(create_app()) as client:
        denied = client.delete(f"/api/chat/{thread_id}/reviews", params={"user_id": owner})
        assert denied.status_code == 405
        for kind, remaining_ids in (
            ("reviews", [late_review]), ("analyses", []),
            ("scores", []), ("simulations", [active_simulation]),
        ):
            response = client.get(f"/api/chat/{thread_id}/{kind}", params={"user_id": owner})
            assert response.status_code == 200
            assert [row["id"] for row in response.json()] == remaining_ids

        history = client.get(f"/api/chat/{thread_id}/history", params={"user_id": owner})
        assert history.status_code == 200
        assert [row["content"] for row in history.json()["messages"]] == ["验收问题", "验收回复"]
        retained = client.get(f"/api/memory/{memory.id}", params={"user_id": owner})
        assert retained.status_code == 200
        assert retained.json()["memory"]["observation"] == "先梳理发言要点。"

    assert store.preview_archives("other-thread", owner) == same_owner_ids
    assert store.preview_archives("foreign-thread", "other-owner") == other_owner_ids


def test_archive_delete_rolls_back_if_database_rejects_one_archive(chat_db):
    owner, thread_id = "archive-owner", "rollback-thread"
    expected = _seed_archives(thread_id, owner)
    with chat_db() as connection:
        connection.execute(
            "CREATE TABLE retained_simulation (id BIGINT REFERENCES simulations (id))"
        )
        connection.execute(
            "INSERT INTO retained_simulation (id) VALUES (%s)", (expected["simulations"][0],)
        )

    with pytest.raises(store.ChatStorageUnavailable):
        store.delete_archives(thread_id, owner, expected)

    assert store.preview_archives(thread_id, owner) == expected


def test_cli_preview_and_confirmation_apply_only_after_exact_input(chat_db, monkeypatch, capsys):
    owner, thread_id = "Anne O'Neil", "team's-notes"
    expected = _seed_archives(thread_id, owner)
    args = ["--thread-id", thread_id, "--user-id", owner]
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("仅预览时不应提示删除确认"))

    assert delete_archives.main(args) == 0
    assert store.preview_archives(thread_id, owner) == expected
    assert "验收复盘" not in capsys.readouterr().out

    monkeypatch.setattr("builtins.input", lambda _: "delete")
    assert delete_archives.main([*args, "--apply"]) == 1
    assert store.preview_archives(thread_id, owner) == expected

    monkeypatch.setattr("builtins.input", lambda _: "DELETE")
    assert delete_archives.main([*args, "--apply"]) == 0
    assert store.preview_archives(thread_id, owner) == {kind: [] for kind in expected}
