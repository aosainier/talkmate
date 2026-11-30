"""离线验证个人观察提取、LangGraph 暂停恢复与 PostgreSQL 审核流程。"""

from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.agent.memory import CandidateObservation, MemoryExtraction, extract_observation, get_memory_review_graph
from app.chat import store as chat_store
from app.chat.store import StoredMessage
from app.core import db
from app.main import app
from app.memory import store


def test_extraction_requires_a_real_quote_from_the_user(make_fake_llm):
    observation = CandidateObservation(
        topic="开场", observation="用户已经尝试主动提问。", evidence="主动提问这个方法",
    )
    make_fake_llm(structured={MemoryExtraction: MemoryExtraction(candidate=observation)})
    messages = [
        StoredMessage("user", "开场有点难。"),
        StoredMessage("assistant", "可以试试主动提问这个方法。"),
    ]

    assert extract_observation(messages) is None


def test_extraction_failure_leaves_no_candidate(make_fake_llm):
    make_fake_llm(structured_error={MemoryExtraction: RuntimeError("模拟模型故障")})

    assert extract_observation([StoredMessage("user", "我习惯在会议前先列要点。")]) is None


@pytest.fixture
def memory_db(isolated_db, monkeypatch):
    monkeypatch.setattr(chat_store, "get_connection", isolated_db)
    monkeypatch.setattr(store, "get_connection", isolated_db)
    return isolated_db


def test_confirmed_memory_index_covers_owner_and_topic_order(memory_db):
    with memory_db() as connection:
        row = connection.execute(
            """
            SELECT pg_get_indexdef(indexrelid), pg_get_expr(indpred, indrelid)
            FROM pg_index
            WHERE indexrelid = to_regclass('user_memory_confirmed_owner_topic_updated')
            """
        ).fetchone()
    assert row is not None
    definition, predicate = row
    assert "(user_id, lower(topic), updated_at DESC, id DESC)" in definition
    assert "status = 'confirmed'" in predicate


def test_memory_review_persists_only_confirmed_context(memory_db, make_fake_llm):
    user_id = "owner"
    source = "feedback"
    phrase = "我在会议前习惯先列要点。"
    original = "每次会议前都会先列要点。"
    correction = "主持会议时会预先列两条讨论重点。"
    candidate = CandidateObservation(topic="会议", observation=original, evidence=phrase)
    fake = make_fake_llm(structured={MemoryExtraction: MemoryExtraction(candidate=candidate)})
    chat_store.append_turn(source, user_id, 0, phrase, "这样可以帮助你理清表达顺序。")
    proposal_url = f"/api/chat/{source}/memory/candidates"
    owner = {"user_id": user_id}
    other = {"user_id": "another"}

    with TestClient(app) as client:
        assert client.post(proposal_url, json=other).status_code == 404
        assert fake.structured_calls.get(MemoryExtraction, 0) == 0
        response = client.post(proposal_url, json=owner)
        assert response.status_code == 200
        proposed = response.json()
        record = proposed["memory"]
        assert record["status"] == "candidate"
        assert "请确认" in proposed["prompt"]
        assert client.post(proposal_url, json=owner).json()["memory"]["id"] == record["id"]
        assert fake.structured_calls[MemoryExtraction] == 1
        assert client.get("/api/memory", params=owner).json() == []
        address = f"/api/memory/{record['id']}"

        get_memory_review_graph.cache_clear()
        assert client.get(address, params=owner).json() == proposed
        assert client.get(address, params=other).status_code == 404
        assert client.post(f"{address}/confirm", json={**other, "revision": 0}).status_code == 404

        rejected = client.post(f"{address}/reject", json={
            **owner, "revision": 0, "reason": "我只在主持时这么做。",
        })
        assert rejected.status_code == 200
        assert rejected.json()["memory"]["status"] == "rejected"
        assert "真实想法" in rejected.json()["prompt"]
        assert client.post(f"{address}/confirm", json={**owner, "revision": 1}).status_code == 409
        assert client.get("/api/memory", params=owner).json() == []

        edited = client.post(f"{address}/modify", json={
            **owner, "revision": 1, "observation": correction, "topic": "主持会议",
            "reason": "当时我是会议主持人。",
        })
        assert edited.status_code == 200
        assert edited.json()["memory"]["status"] == "candidate"
        assert edited.json()["memory"]["kind"] == "learning_case"
        assert "个人学习案例" in edited.json()["prompt"]
        assert client.get("/api/memory", params=owner).json() == []
        assert client.post(f"{address}/confirm", json={**owner, "revision": 0}).status_code == 409
        edited_version = edited.json()["memory"]["revision"]

        confirmed = client.post(f"{address}/confirm", json={**owner, "revision": edited_version})
        assert confirmed.status_code == 200
        saved = confirmed.json()["memory"]
        assert saved["status"] == "confirmed"
        assert saved["observation"] == correction
        assert saved["topic"] == "主持会议"
        assert [entry["action"] for entry in saved["revision_history"]] == ["reject", "modify", "confirm"]
        assert saved["revision_history"][0]["observation"] == original
        assert saved["revision_history"][1]["topic"] == "会议"
        assert saved["revision_history"][1]["reason"] == "当时我是会议主持人。"
        assert client.get("/api/memory", params=owner).json() == [saved]
        assert client.get("/api/memory", params=other).json() == []

        def say(thread, speaker, message):
            return client.post("/api/chat", json={
                "thread_id": thread, "user_id": speaker, "message": message,
            })

        assert say("next", user_id, "我下周要主持会议").status_code == 200
        assert correction in fake.chat_inputs[-1][0].content
        assert original not in fake.chat_inputs[-1][0].content
        assert say("different-topic", user_id, "怎么练习开场？").status_code == 200
        assert correction not in fake.chat_inputs[-1][0].content
        assert say("other-thread", other["user_id"], "我下周要主持会议").status_code == 200
        assert correction not in fake.chat_inputs[-1][0].content


def test_memory_reviews_reject_concurrent_updates_and_use_the_latest_observation(fresh_schema_db, monkeypatch):
    # PostgreSQL 的 now() 固定在事务开始时，这里需要各次审核独立提交。
    monkeypatch.setattr(chat_store, "get_connection", fresh_schema_db)
    monkeypatch.setattr(store, "get_connection", fresh_schema_db)
    db.init_db()
    user_id = "owner"

    def new_candidate(observation):
        thread_id = uuid4().hex
        chat_store.append_turn(thread_id, user_id, 0, observation, "明白。")
        return store.create_proposal(user_id, thread_id, 1, "会议", observation)

    def confirm(record):
        return store.apply_review(
            user_id, record, status="confirmed", kind="observation",
            topic=record.topic, observation=record.observation, action="confirm", reason=None,
        )

    first = new_candidate("旧的已确认观察。")
    confirm(first)
    with pytest.raises(store.MemoryConflict, match="已更新"):
        confirm(first)
    second = new_candidate("新的待确认观察。")
    assert store.relevant_observations(user_id, "下周有会议") == [first.observation]
    confirm(second)
    assert store.relevant_observations(user_id, "下周有会议") == [second.observation]
