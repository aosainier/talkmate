"""步骤 18 沟通表现分析的行为测试（离线；API 层内存桩，存档层本机 PG schema）。

覆盖 REQ-04 的关键规则：
- 双来源分析（外部粘贴 / 本会话），渲染标注来源；
- 材料不足 -> 先追问背景（固定标记），追问过仍不补充 -> 有限分析；
- 客观与主观分离：无依据的发现被程序剔除、同维度去重、主观推测单独标注；
- 可行性判断故障 -> 降级为普通文本分析；
- API 层：分析轮不写入会话历史（外部原文不落库），结论按归属存档与读回。
"""

import uuid
from datetime import datetime, timezone
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.agent import nodes
from app.agent.analysis import (
    AnalysisTurn,
    ChatAnalysis,
    CLARIFICATION_MARKER,
    DimensionFinding,
)
from app.agent.intent import INTENT_CHAT_ANALYSIS, IntentResult
from app.chat import store as chat_store
from app.chat.store import StoredAnalysis


def _cfg(thread: str) -> dict:
    return {"configurable": {"thread_id": thread}}


def _analysis_intent() -> dict:
    return {
        IntentResult: IntentResult(
            intent=INTENT_CHAT_ANALYSIS, confidence=0.95, reason="要求分析"
        )
    }


def _feasible(subject="external_chat", sufficient=True, **overrides) -> dict:
    base = dict(
        subject=subject, sufficient=sufficient,
        missing_background=[], clarification_question=None,
    )
    base.update(overrides)
    return {AnalysisTurn: AnalysisTurn(**base)}


def _analysis(**overrides) -> dict:
    base = dict(
        subject="external_chat", limited=False,
        findings=[
            DimensionFinding(
                dimension="表达清晰度", evidence="用户说'就那样聊'",
                observation="表达省略了关键背景，对方难以接话",
            ),
            DimensionFinding(
                dimension="话题延续能力", evidence="三句话后没有再提出新话题",
                observation="话题抛出后缺少延续动作",
            ),
        ],
        strengths=["敢于主动开启话题"],
        improvements=["表达时先交代背景"],
        other_party_notes="对方回复较短，参与度有限",
        subjective_inferences=["对方可能当时在忙"],
        limitations=[],
    )
    base.update(overrides)
    return ChatAnalysis(**base)


# ---------- 节点级行为 ----------


def test_external_sufficient_renders_full_analysis(make_graph, monkeypatch):
    build_transcript = Mock(wraps=nodes.build_chat_transcript)
    monkeypatch.setattr(nodes, "build_chat_transcript", build_transcript)
    graph, fake = make_graph(
        structured={
            **_analysis_intent(),
            **_feasible(analysis=_analysis()),
        }
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="帮我分析这段微信聊天：我：就那样聊……她：嗯。")]},
        _cfg("t1"),
    )

    assert result["next_action"] == "chat_analysis"
    reply = result["messages"][-1].content
    assert "来源：外部聊天记录" in reply
    assert "【表达清晰度】" in reply and "依据：用户说'就那样聊'" in reply
    # 客观与主观分离
    assert "【主观推测·仅供参考】" in reply and "对方可能当时在忙" in reply
    assert "不代表对方的真实想法" in reply
    # 可行性和生成合并为一次结构化调用，首轮意图另算。
    assert result["analysis"]["subject"] == "external_chat"
    assert fake.structured_calls == {IntentResult: 1, AnalysisTurn: 1}
    assert fake.chat_inputs == []
    build_transcript.assert_called_once()
    material = fake.structured_inputs[AnalysisTurn][0][-1].content
    assert material == "对话材料：\n用户: 帮我分析这段微信聊天：我：就那样聊……她：嗯。"


def test_talkmate_session_source_is_labeled(make_graph):
    graph, _ = make_graph(
        structured={
            **_analysis_intent(),
            **_feasible(subject="talkmate_session", analysis=_analysis(subject="talkmate_session")),
        }
    )

    result = graph.invoke(
        {
            "messages": [
                HumanMessage(content="我总是不敢先开口"),
                AIMessage(content="可以试着从眼前的事物聊起。"),
                HumanMessage(content="分析一下我们刚才的聊天表现"),
            ]
        },
        _cfg("t1"),
    )

    assert "来源：本次会话" in result["messages"][-1].content


def test_fresh_thread_session_subject_corrected_to_external(make_graph):
    """程序事实修正（步骤 23 验收发现）：会话无任何已提交回复时，
    "本次会话"没有可分析内容，模型误判的 talkmate_session 来源被程序改为外部来源。"""
    graph, fake = make_graph(
        structured={
            **_analysis_intent(),
            **_feasible(subject="talkmate_session", analysis=_analysis(subject="talkmate_session")),
            ChatAnalysis: _analysis(),
        }
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="帮我分析这段微信聊天：我：……她：……")]},
        _cfg("t1"),
    )

    assert result["analysis"]["subject"] == "external_chat"
    assert "来源：外部聊天记录" in result["messages"][-1].content
    assert fake.structured_calls == {IntentResult: 1, AnalysisTurn: 1, ChatAnalysis: 1}
    assert "判定来源：external_chat" in fake.structured_inputs[ChatAnalysis][0][-1].content


@pytest.mark.parametrize("retry_fails", [False, True])
def test_sufficient_without_conclusion_retries_once(make_graph, retry_fails):
    graph, fake = make_graph(
        structured={**_analysis_intent(), **_feasible(), ChatAnalysis: _analysis()},
        structured_error={ChatAnalysis: RuntimeError("补生成失败")} if retry_fails else None,
    )
    result = graph.invoke(
        {"messages": [HumanMessage(content="帮我分析这段微信聊天")]}, _cfg("t1")
    )

    assert fake.structured_calls == {IntentResult: 1, AnalysisTurn: 1, ChatAnalysis: 1}
    if retry_fails:
        assert result["next_action"] == "chat_analysis_degraded"
        assert len(fake.chat_inputs) == 1
    else:
        assert result["next_action"] == "chat_analysis"
        assert result["analysis"]["findings"]
        assert fake.chat_inputs == []


def test_insufficient_material_asks_background_once(make_graph):
    graph, fake = make_graph(
        structured={
            **_analysis_intent(),
            **_feasible(
                sufficient=False,
                missing_background=["哪一方是用户", "双方关系"],
                clarification_question="材料里哪一位是你？你们是什么关系？",
                analysis=_analysis(),
            ),
        }
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="帮我分析这段聊天：A：在吗？B：嗯。")]},
        _cfg("t1"),
    )

    # 只追问，不做分析（REQ-04：关键信息不足先问）
    assert result["next_action"] == "analysis_need_background"
    assert result["messages"][-1].content.startswith(CLARIFICATION_MARKER)
    assert "哪一位是你" in result["messages"][-1].content
    assert result.get("analysis") is None
    assert fake.structured_calls.get(ChatAnalysis, 0) == 0  # 没有生成分析


def test_insistence_after_clarification_yields_limited_analysis(make_graph):
    graph, _ = make_graph(
        structured={
            **_analysis_intent(),
            **_feasible(sufficient=False),
            ChatAnalysis: _analysis(limited=True, limitations=[]),  # 模型没写局限，程序应兜底
        }
    )

    result = graph.invoke(
        {
            "messages": [
                HumanMessage(content="帮我分析这段聊天：A：在吗？B：嗯。"),
                AIMessage(content=f"{CLARIFICATION_MARKER}材料里哪一位是你？你们是什么关系？"),
                HumanMessage(content="不用管，直接分析就行"),
            ]
        },
        _cfg("t1"),
    )

    # 追问过仍不补充 -> 有限分析，且局限由程序兜底补齐
    assert result["next_action"] == "chat_analysis"
    assert result["analysis"]["limited"] is True
    assert result["analysis"]["limitations"] != []
    assert "本次分析的局限" in result["messages"][-1].content


def test_findings_without_evidence_are_dropped_and_deduplicated(make_graph):
    graph, _ = make_graph(
        structured={
            **_analysis_intent(),
            **_feasible(analysis=_analysis(
                findings=[
                    DimensionFinding(dimension="沟通分寸", evidence="  ", observation="无依据"),
                    DimensionFinding(dimension="表达清晰度", evidence="用户引用了原话", observation="正常"),
                    DimensionFinding(dimension="表达清晰度", evidence="重复维度", observation="应被去重"),
                ],
            )),
        }
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="帮我分析这段微信聊天内容")]}, _cfg("t1")
    )

    dimensions = [f["dimension"] for f in result["analysis"]["findings"]]
    assert dimensions == ["表达清晰度"]  # 空依据被剔除、同维度去重


def test_feasibility_failure_degrades_to_prose(make_graph):
    graph, fake = make_graph(
        structured={**_analysis_intent()},
        structured_error={AnalysisTurn: RuntimeError("结构化不可用")},
        replies=[AIMessage(content="初步观察：你开启话题很主动，但背景交代不足。")],
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="帮我分析这段聊天")]}, _cfg("t1")
    )

    assert result["next_action"] == "chat_analysis_degraded"
    assert result["analysis"]["mode"] == "degraded"
    assert "初步观察" in result["messages"][-1].content
    assert len(fake.chat_inputs) == 1
    assert fake.chat_inputs[0][-1].content == fake.structured_inputs[AnalysisTurn][0][-1].content


# ---------- API 层（内存桩：存档隔离，历史不落外部原文） ----------


def _api_client(monkeypatch, account_client, user_id="u1"):
    """与 test_review_flow 相同的内存会话桩。"""
    from app.api import chat as chat_api
    from app.chat.store import SessionHistory, SessionNotFound, StoredMessage
    from app.main import app

    sessions = {}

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
            from app.chat.store import SessionChanged

            raise SessionChanged
        new_revision = history.revision + 1
        sessions[thread_id] = (
            user_id,
            SessionHistory(
                new_revision,
                [
                    *history.messages,
                    StoredMessage("user", user_message),
                    StoredMessage("assistant", assistant_message),
                ],
            ),
        )
        return new_revision

    monkeypatch.setattr(chat_api, "read_history", read_history)
    monkeypatch.setattr(chat_api, "append_turn", append_turn)
    monkeypatch.setattr(chat_api, "relevant_observations", lambda *_: [])
    monkeypatch.setattr(chat_api, "load_score_digest", lambda *_: [])
    return account_client(app, user_id), sessions


def test_analysis_archives_conclusion_but_not_history(make_fake_llm, monkeypatch, account_client):
    make_fake_llm(
        structured={**_analysis_intent(), **_feasible(analysis=_analysis())}
    )
    client, sessions = _api_client(monkeypatch, account_client)
    stored = []

    import app.api.chat as chat_api

    def fake_store_analysis(thread_id, user_id, revision, analysis):
        from app.chat.store import SessionHistory

        sessions[thread_id] = (user_id, SessionHistory(revision, []))
        stored.append((thread_id, user_id, revision, analysis))
        return StoredAnalysis(
            id=3, thread_id=thread_id, source=analysis["subject"],
            limited=analysis.get("limited", False), conclusion=analysis,
            created_at=datetime.now(timezone.utc),
        )

    monkeypatch.setattr(chat_api, "store_analysis", fake_store_analysis)
    monkeypatch.setattr(chat_api, "list_analyses", lambda *_, **page: [])

    response = client.post(
        "/api/chat",
        json={
            "message": "帮我分析这段微信聊天：我：就那样聊。她：嗯。",
            "thread_id": "an-1",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["analysis"]["subject"] == "external_chat" and body["analysis"]["id"] == 3
    # REQ-04：分析轮不写入会话记录（外部原文不落库）
    history = client.get("/api/chat/an-1/history").json()
    assert history["messages"] == []
    # 结论已存档（含来源与结构化内容），存档版本即分析时的会话版本
    assert stored[0][0] == "an-1" and stored[0][1] == "u1" and stored[0][2] == 0
    assert stored[0][3]["findings"] != []


def test_anonymous_analysis_replies_without_archiving(make_fake_llm, monkeypatch):
    make_fake_llm(structured={**_analysis_intent(), **_feasible(analysis=_analysis())})
    from fastapi.testclient import TestClient

    from app.main import app

    client = TestClient(app)

    import app.api.chat as chat_api

    def fail_store(*args):
        raise AssertionError("匿名会话不应存档")

    monkeypatch.setattr(chat_api, "store_analysis", fail_store)

    response = client.post(
        "/api/chat",
        json={"message": "帮我分析这段微信聊天：我：在吗。她：嗯。", "thread_id": "an-2"},
    )

    assert response.status_code == 401



def test_insistence_flow_across_turns_uses_stashed_material(make_fake_llm, monkeypatch, account_client):
    """追问 -> 坚持：材料经内存暂存注入第二轮，有限分析有料可用且原文不落库。"""
    fake = make_fake_llm(
        structured={
            IntentResult: [
                IntentResult(intent=INTENT_CHAT_ANALYSIS, confidence=0.95, reason="分析"),
                IntentResult(intent=INTENT_CHAT_ANALYSIS, confidence=0.95, reason="坚持分析"),
            ],
            AnalysisTurn: [
                AnalysisTurn(
                    subject="external_chat", sufficient=False,
                    missing_background=["哪一方是用户"],
                    clarification_question="材料里哪一位是你？你们是什么关系？",
                ),
                AnalysisTurn(
                    subject="external_chat", sufficient=False,
                    missing_background=["哪一方是用户"],
                ),
            ],
            ChatAnalysis: _analysis(limited=True, limitations=[]),
        }
    )
    client, sessions = _api_client(monkeypatch, account_client)
    stored = []

    import app.api.chat as chat_api

    def fake_store_analysis(thread_id, user_id, revision, analysis):
        from app.chat.store import SessionHistory

        sessions[thread_id] = (user_id, SessionHistory(revision, []))
        stored.append(analysis)
        return StoredAnalysis(
            id=5, thread_id=thread_id, source=analysis["subject"],
            limited=True, conclusion=analysis,
            created_at=datetime.now(timezone.utc),
        )

    monkeypatch.setattr(chat_api, "store_analysis", fake_store_analysis)

    r1 = client.post(
        "/api/chat",
        json={
            "message": "帮我分析这段微信聊天：我：就那样聊。她：嗯。后来没聊了。",
            "thread_id": "an-3",
        },
    )
    assert r1.status_code == 200
    assert r1.json()["next_action"] == "analysis_need_background"

    r2 = client.post(
        "/api/chat",
        json={"message": "不用管这些，你直接分析就行", "thread_id": "an-3"},
    )

    # 坚持 -> 有限分析（不再追问），局限由程序兜底
    body = r2.json()
    assert body.get("next_action") == "chat_analysis", f"r2={r2.status_code} body={body}"
    assert body["analysis"]["limited"] is True
    assert body["analysis"]["limitations"] != []
    # 暂存的原文注入了生成调用（有限分析有料可用）：检查结构化生成的输入材料
    generation_input = fake.structured_inputs[ChatAnalysis][-1][1].content
    assert "就那样聊" in generation_input
    # 但原文不落库：两轮分析请求都没有写入会话历史
    history = client.get("/api/chat/an-3/history").json()
    assert history["messages"] == []
    assert len(stored) == 1


@pytest.mark.parametrize("later, followup_owner", [(1800, "owner"), (1, "other")])
def test_expired_or_other_users_material_is_not_used(make_fake_llm, monkeypatch, later, followup_owner, account_client):
    from app.api import chat as chat_api

    clock = [100.0]
    monkeypatch.setattr(chat_api, "monotonic", lambda: clock[0])
    monkeypatch.setattr(chat_api, "_PENDING_ANALYSIS_MATERIAL", {})
    fake = make_fake_llm(structured={**_analysis_intent(), **_feasible(sufficient=False)})
    client, _ = _api_client(monkeypatch, account_client, "owner")
    body = {"thread_id": "unclaimed", "message": "私人材料：她说提前到了。"}
    first = client.post("/api/chat", json=body)
    assert first.json()["next_action"] == "analysis_need_background"

    clock[0] += later
    followup = account_client(client.app, followup_owner).post("/api/chat", json={**body, "message": "直接分析吧"})
    assert followup.json()["next_action"] == "analysis_need_background"
    assert "她说提前到了" not in fake.structured_inputs[AnalysisTurn][-1][-1].content


def test_regular_chat_restores_pending_material_without_resending_or_extending_it(make_fake_llm, monkeypatch, account_client):
    from app.api import chat as chat_api
    from app.agent.intent import INTENT_NORMAL

    pending = {("interrupt", "owner"): (100.0, "私人材料：她说提前到了。")}
    monkeypatch.setattr(chat_api, "monotonic", lambda: 101.0)
    monkeypatch.setattr(chat_api, "_PENDING_ANALYSIS_MATERIAL", pending)
    fake = make_fake_llm(structured={
        IntentResult: IntentResult(intent=INTENT_NORMAL, confidence=0.95, reason="闲聊"),
    })
    client, _ = _api_client(monkeypatch, account_client, "owner")
    response = client.post("/api/chat", json={
        "thread_id": "interrupt", "message": "在吗？",
    })

    assert response.status_code == 200
    assert pending == {("interrupt", "owner"): (100.0, "私人材料：她说提前到了。")}
    for call in (fake.structured_inputs[IntentResult][-1], fake.chat_inputs[-1]):
        assert all("她说提前到了" not in message.content for message in call)


def test_pending_material_capacity_evicts_oldest_and_write_purges_expired(monkeypatch):
    from app.api import chat as chat_api

    clock = [0.0]
    pending = {}
    monkeypatch.setattr(chat_api, "monotonic", lambda: clock[0])
    monkeypatch.setattr(chat_api, "_PENDING_ANALYSIS_MATERIAL", pending)
    for index in range(1001):
        clock[0] = float(index)
        chat_api._save_analysis_material((str(index), None), (clock[0], str(index)))

    assert len(pending) == 1000
    assert ("0", None) not in pending
    assert pending[("1", None)] == (1.0, "1")
    clock[0] += 1800
    chat_api._save_analysis_material(("latest", None), (clock[0], "新材料"))
    assert list(pending) == [("latest", None)]


# ---------- 存档层（本机 PostgreSQL 独立 schema） ----------


def test_analysis_store_round_trip_and_ownership(chat_db):
    chat_store.append_turn("t-an", "u1", 0, "问", "答")
    analysis = {"subject": "external_chat", "limited": True, "findings": []}

    stored = chat_store.store_analysis("t-an", "u1", 1, analysis)
    assert stored.source == "external_chat" and stored.limited is True

    listed = chat_store.list_analyses("t-an", "u1")
    assert [item.id for item in listed] == [stored.id]
    assert listed[0].conclusion["limited"] is True

    with pytest.raises(chat_store.SessionNotFound):
        chat_store.list_analyses("t-an", "intruder")
    with pytest.raises(chat_store.SessionNotFound):
        chat_store.store_analysis("t-an", "intruder", 1, analysis)
    with pytest.raises(ValueError):
        chat_store.store_analysis("t-an", "u1", 1, {"subject": "未知来源"})
    with pytest.raises(chat_store.SessionNotFound):
        chat_store.list_analyses("missing", None)


def test_analysis_only_session_creates_skeleton_for_archiving(chat_db):
    """纯分析会话（无任何聊天消息）也能存档：按需补建用户与会话骨架。"""
    analysis = {"subject": "external_chat", "limited": True, "findings": []}

    stored = chat_store.store_analysis("an-only", "solo-user", 0, analysis)

    assert stored.id > 0
    listed = chat_store.list_analyses("an-only", "solo-user")
    assert [item.id for item in listed] == [stored.id]
    # 骨架会话没有任何消息（外部原文不在库里），归属校验对其他用户仍拒绝
    history = chat_store.read_history("an-only", "solo-user")
    assert history.messages == []
    with pytest.raises(chat_store.SessionNotFound):
        chat_store.list_analyses("an-only", "intruder")
