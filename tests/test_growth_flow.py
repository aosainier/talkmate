"""步骤 22 成长轨迹的行为测试（离线；API 层内存桩，存档层本机 PG schema）。

覆盖 REQ-08 的关键规则：
- 默认文字时间线：纯程序渲染（零模型生成），三类记录统一呈现、按时间排序；
- 评分仍需主动索要：时间线只展示既有记录，尾部仅附引导，不给新评分；
- 空记录时的礼貌引导；
- API 层注入成长记录；
- 删除自己的记录（删除权）：归属校验、立即生效，归属不符按不存在处理；
- 轨迹汇总只含已确认 Memory（未确认候选不出现），按 user_id 隔离。
"""

from datetime import datetime, timezone
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import HumanMessage

from app.agent.analysis import AnalysisFeasibility
from app.agent.intent import INTENT_CHAT_ANALYSIS, IntentResult
from app.chat import store as chat_store
from app.core import db
from app.main import app
from app.memory import store as memory_store


def _cfg(thread: str) -> dict:
    return {"configurable": {"thread_id": thread}}


def _analysis_intent() -> dict:
    return {
        IntentResult: IntentResult(
            intent=INTENT_CHAT_ANALYSIS, confidence=0.95, reason="想看成长轨迹"
        )
    }


def _trajectory_feasible() -> dict:
    return {
        AnalysisFeasibility: AnalysisFeasibility(
            subject="talkmate_session", request="trajectory", sufficient=True
        )
    }


def _growth_records() -> list[dict]:
    return [
        {
            "date": "2026-11-25",
            "kind": "score",
            "title": "单次评分 综合 3.5/5",
            "detail": "表达清晰度 4分；话题延续能力 3分",
        },
        {
            "date": "2026-11-20",
            "kind": "memory",
            "title": "聚会开口",
            "detail": "用户在聚会中不敢先开口，曾提前准备话题仍没说出口",
        },
        {
            "date": "2026-11-28",
            "kind": "simulation",
            "title": "《初次认识女生》（沉浸模式）",
            "detail": "开场自然，达成了练习目标",
        },
    ]


# ---------- 节点级行为 ----------


def test_trajectory_renders_program_timeline(make_graph):
    graph, fake = make_graph(
        structured={**_analysis_intent(), **_trajectory_feasible()}
    )

    result = graph.invoke(
        {
            "messages": [HumanMessage(content="看看我的成长轨迹")],
            "growth_records": _growth_records(),
        },
        _cfg("t1"),
    )

    assert result["next_action"] == "growth_trajectory"
    reply = result["messages"][-1].content
    assert "【成长轨迹】" in reply
    # 三类记录统一呈现（kind 标签 + 内容），按时间升序
    assert "2026-11-20 【个人记录】聚会开口" in reply
    assert "2026-11-25 【沟通评分】单次评分 综合 3.5/5" in reply
    assert "2026-11-28 【模拟练习】《初次认识女生》（沉浸模式）" in reply
    # 评分仍需主动索要：只附引导，不主动评分
    assert "给这次聊天打个分" in reply
    # 纯程序渲染：除意图与可行性判断外零模型调用
    assert fake.chat_inputs == []


def test_trajectory_without_records_is_polite(make_graph):
    graph, fake = make_graph(
        structured={**_analysis_intent(), **_trajectory_feasible()}
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="看看我的成长轨迹")]}, _cfg("t1")
    )

    assert result["next_action"] == "growth_trajectory"
    assert "还没有可展示的成长记录" in result["messages"][-1].content
    assert fake.chat_inputs == []


# ---------- API 层（内存桩） ----------


def test_api_injects_growth_records_for_trajectory(make_fake_llm, monkeypatch):
    make_fake_llm(structured={**_analysis_intent(), **_trajectory_feasible()})
    client = _api_client(monkeypatch)

    response = client.post(
        "/api/chat",
        json={
            "message": "看看我的成长轨迹",
            "thread_id": "gr-1",
            "user_id": "u1",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["next_action"] == "growth_trajectory"
    assert "2026-11-25 【沟通评分】单次评分 综合 3.5/5" in body["reply"]


def _api_client(monkeypatch):
    from app.api import chat as chat_api
    from app.main import app

    monkeypatch.setattr(
        chat_api,
        "read_history",
        lambda *_: chat_store.SessionHistory(revision=0, messages=[]),
    )
    monkeypatch.setattr(chat_api, "append_turn", lambda *args: 1)
    monkeypatch.setattr(chat_api, "relevant_observations", lambda *_: [])
    monkeypatch.setattr(chat_api, "load_score_digest", lambda *_: [])
    monkeypatch.setattr(chat_api, "load_active_simulation", lambda *_: None)
    monkeypatch.setattr(chat_api, "load_growth_timeline", lambda *_: _growth_records())
    return TestClient(app)


# ---------- 存档层（本机 PostgreSQL 独立 schema） ----------


@pytest.fixture
def chat_db(isolated_db, monkeypatch):
    monkeypatch.setattr(chat_store, "get_connection", isolated_db)
    monkeypatch.setattr(memory_store, "get_connection", isolated_db)
    db.init_db()
    return isolated_db


def test_growth_timeline_indexes_cover_user_and_recency(chat_db):
    with chat_db() as connection:
        rows = connection.execute(
            """
            SELECT tablename, indexdef FROM pg_indexes
            WHERE schemaname = current_schema()
              AND indexname IN ('user_memory_owner_updated', 'chat_scores_user_created_at',
                                'simulations_user_created_at')
            """
        ).fetchall()

    definitions = dict(rows)
    assert set(definitions) == {"user_memory", "chat_scores", "simulations"}
    assert "(user_id, updated_at DESC)" in definitions["user_memory"]
    assert "(user_id, created_at DESC)" in definitions["chat_scores"]
    assert "(user_id, created_at DESC)" in definitions["simulations"]


def _confirmed_memory(user: str, thread: str, topic: str, observation: str):
    chat_store.append_turn(thread, user, 0, "问", "答")
    record = memory_store.create_proposal(user, thread, 1, topic, observation)
    return memory_store.apply_review(
        user, record, status="confirmed", kind="observation",
        topic=topic, observation=observation, action="confirm", reason=None,
    )


def test_growth_timeline_merges_three_kinds_and_filters(chat_db):
    chat_store.append_turn("g-t", "u1", 0, "问", "答")
    chat_store.store_score("g-t", "u1", 1, {
        "scope": "single", "overall": 3.5,
        "items": [{"dimension": "表达清晰度", "score": 4, "evidence": "e", "comment": "c"}],
        "standards": ["s"], "limitations": ["l"],
    })
    chat_store.store_score("g-t", "u1", 1, {
        "scope": "long_term", "overall": 3.6,
        "items": [{"dimension": "表达清晰度", "score": 4, "evidence": "e", "comment": "c"}],
        "standards": ["s"], "limitations": ["l"],
    })
    chat_store.store_simulation("g-t", "u1", 1, {
        "event": "started", "scenario_type": "初次认识女生",
        "scenario": "聚会", "persona": "小雅", "user_role": "自己",
        "goal": "开启对话", "mode": "immersive",
    })
    _confirmed_memory("u1", "g-mem", "聚会开口", "用户在聚会中不敢先开口")
    # 未确认候选不进轨迹
    chat_store.append_turn("g-t2", "u1", 0, "问", "答")
    memory_store.create_proposal("u1", "g-t2", 1, "候选主题", "候选观察")
    # 其他用户的数据不进 u1 的轨迹
    chat_store.append_turn("g-u2", "u2", 0, "问", "答")
    chat_store.store_score("g-u2", "u2", 1, {
        "scope": "single", "overall": 2.0,
        "items": [{"dimension": "表达清晰度", "score": 2, "evidence": "e", "comment": "c"}],
        "standards": ["s"], "limitations": ["l"],
    })

    timeline = chat_store.load_growth_timeline("u1")
    assert len(timeline) == 4
    assert {record["kind"] for record in timeline} == {"memory", "score", "simulation"}
    assert any(record["title"] == "聚会开口" for record in timeline)
    assert any("长期评分" in record["title"] for record in timeline)
    # 最新在前（供 API 注入后由渲染层按时间升序展示）
    dates = [record["date"] for record in timeline]
    assert dates == sorted(dates, reverse=True)
    assert "候选主题" not in "".join(record["title"] for record in timeline)

    assert len(chat_store.load_growth_timeline("u2")) == 1
    assert chat_store.load_growth_timeline("ghost") == []


def test_delete_memory_requires_ownership(chat_db):
    record = _confirmed_memory("u1", "g-del", "话题A", "观察A")

    memory_store.delete_memory("u1", record.id)
    with pytest.raises(memory_store.MemoryNotFound):
        memory_store.get_memory("u1", record.id)


def test_delete_memory_hides_existence_from_others(chat_db):
    record = _confirmed_memory("u1", "g-del2", "话题B", "观察B")

    with pytest.raises(memory_store.MemoryNotFound):
        memory_store.delete_memory("u2", record.id)
    # 归属不符的删除不生效，本人仍可读取与删除
    assert memory_store.get_memory("u1", record.id).topic == "话题B"
    memory_store.delete_memory("u1", record.id)

    with pytest.raises(memory_store.MemoryNotFound):
        memory_store.delete_memory("u1", uuid4())


def test_delete_memory_via_api(chat_db):
    record = _confirmed_memory("u1", "g-api", "话题C", "观察C")
    client = TestClient(app)

    # 归属不符 -> 404（不泄露记录存在性）
    resp = client.delete(f"/api/memory/{record.id}", params={"user_id": "intruder"})
    assert resp.status_code == 404

    resp = client.delete(f"/api/memory/{record.id}", params={"user_id": "u1"})
    assert resp.status_code == 200
    assert resp.json() == {"deleted": True}

    resp = client.get(f"/api/memory/{record.id}", params={"user_id": "u1"})
    assert resp.status_code == 404
