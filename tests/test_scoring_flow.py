"""步骤 19 沟通评分的行为测试（离线；API 层内存桩，存档层本机 PG schema）。

覆盖 REQ-05 的关键规则：
- 默认不主动评分：评分只经聊天分析入口的 request=scoring 分流进入；
- 单次评分：材料不足先邀请补充；带证据、程序计算综合分；
- 长期评分：历史数据不足由程序拒绝（不调模型），足够时以注入摘要为材料；
- 评分规则：越界分数截断、重复/无依据维度剔除、人格类维度被程序剔除、
  综合分由程序计算；
- 结构化评分不可用 -> 降级为文字点评（不给分数、不入档）；
- API 层：评分轮不写会话历史，结论按归属存档并可通过 GET 读回；
- 存档层：chat_scores 按 user_id 隔离，摘要只取 scope='single'。
"""

from datetime import datetime, timezone
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.agent import nodes
from app.agent.analysis import AnalysisFeasibility
from app.agent.intent import INTENT_CHAT_ANALYSIS, IntentResult
from app.agent.scoring import ChatScore, DimensionScore
from app.chat import store as chat_store
from app.chat.store import StoredScore
from app.core import db
from app.memory import store as memory_store


def _cfg(thread: str) -> dict:
    return {"configurable": {"thread_id": thread}}


def _analysis_intent() -> dict:
    return {
        IntentResult: IntentResult(
            intent=INTENT_CHAT_ANALYSIS, confidence=0.95, reason="要求评分"
        )
    }


def _scoring_feasible(mode="single", sufficient=True, **overrides) -> dict:
    base = dict(
        subject="talkmate_session", request="scoring", score_mode=mode,
        sufficient=sufficient, missing_background=[], clarification_question=None,
    )
    base.update(overrides)
    return {AnalysisFeasibility: AnalysisFeasibility(**base)}


def _single_score(**overrides) -> dict:
    base = dict(
        scope="single",
        items=[
            DimensionScore(
                dimension="表达清晰度", score=4,
                evidence="主动交代了活动背景", comment="信息完整，对方能接住话",
            ),
            DimensionScore(
                dimension="话题延续能力", score=3,
                evidence="对方停顿后才提出新话题", comment="有延续但主要依赖对方",
            ),
        ],
        standards=["5=该场景下做法明显有效，1=明显妨碍对话"],
        limitations=["仅基于本次对话样本"],
    )
    base.update(overrides)
    return {ChatScore: ChatScore(**base)}


def _long_term_score(**overrides) -> dict:
    base = dict(
        scope="long_term",
        items=[
            DimensionScore(
                dimension="表达清晰度", score=4,
                evidence="11-25 的单次评分为 4 分", comment="较 11-20 的 3 分有提升",
            ),
        ],
        standards=["5=该场景下做法明显有效，1=明显妨碍对话"],
        limitations=["历史样本仍较少"],
    )
    base.update(overrides)
    return {ChatScore: ChatScore(**base)}


def _digest_record(date="2026-11-20", overall=3.5) -> dict:
    return {
        "date": date,
        "overall": overall,
        "items": [
            {"dimension": "表达清晰度", "score": 4, "evidence": "主动交代了活动背景"}
        ],
    }


def _score_dict(scope="single", overall=3.5) -> dict:
    """绕开图的简化评分 dict，供存档层测试直接写入。"""
    return {
        "scope": scope,
        "overall": overall,
        "items": [
            {"dimension": "表达清晰度", "score": 4, "evidence": "依据", "comment": "标准"}
        ],
        "standards": ["标准"],
        "limitations": ["局限"],
    }


# ---------- 节点级行为 ----------


def test_single_score_renders_items_and_program_overall(make_graph):
    graph, fake = make_graph(
        structured={**_analysis_intent(), **_scoring_feasible(), **_single_score()}
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="给这次聊天打个分")]}, _cfg("t1")
    )

    assert result["next_action"] == "chat_scoring"
    reply = result["messages"][-1].content
    assert "【单次聊天评分】" in reply
    assert "【表达清晰度】4/5" in reply and "依据：主动交代了活动背景" in reply
    # 综合分由程序计算：(4+3)/2 = 3.5
    assert "【综合评分】3.5/5" in reply
    assert "【评分标准】" in reply and "【本次评分的局限】" in reply
    assert result["score"]["scope"] == "single"
    assert result["score"]["overall"] == 3.5
    # 两次结构化调用（分流判断 + 评分），无普通生成
    assert fake.structured_calls.get(AnalysisFeasibility, 0) == 1
    assert fake.structured_calls.get(ChatScore, 0) == 1
    assert fake.chat_inputs == []


def test_out_of_range_scores_clamped_and_bad_items_dropped(make_graph):
    graph, _ = make_graph(
        structured={
            **_analysis_intent(),
            **_scoring_feasible(),
            **_single_score(
                items=[
                    DimensionScore(dimension="表达清晰度", score=8, evidence="原话引用", comment="标准"),
                    DimensionScore(dimension="表达清晰度", score=3, evidence="重复维度", comment="应去重"),
                    DimensionScore(dimension="话题延续能力", score=0, evidence="具体行为", comment="标准"),
                    DimensionScore(dimension="情绪理解与回应", score=3, evidence="   ", comment="无证据"),
                ],
            ),
        }
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="打个分")]}, _cfg("t1")
    )

    items = result["score"]["items"]
    assert [(i["dimension"], i["score"]) for i in items] == [
        ("表达清晰度", 5),  # 越界截断到 5，首项保留
        ("话题延续能力", 1),  # 越界截断到 1
    ]
    assert result["score"]["overall"] == 3.0
    # 程序兜底的标准与局限说明生效
    assert result["score"]["standards"] != [] and result["score"]["limitations"] != []


def test_loose_model_output_is_normalized(make_graph):
    """放宽 schema 后的真实模型输出形态：维度带附加描述、分数为小数。

    白名单匹配负责归一维度名，程序负责取整截断——解析从宽、收紧交给程序。
    """
    graph, _ = make_graph(
        structured={
            **_analysis_intent(),
            **_scoring_feasible(),
            **_single_score(
                items=[
                    DimensionScore(
                        dimension="表达清晰度方面做得不错", score=3.6,
                        evidence="引用了原话", comment="标准说明",
                    ),
                ],
            ),
        }
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="打个分")]}, _cfg("t1")
    )

    item = result["score"]["items"][0]
    assert item["dimension"] == "表达清晰度"
    assert item["score"] == 4  # 3.6 -> 4
    assert result["score"]["overall"] == 4.0
    assert result["score"]["scope"] == "single"


def test_personality_dimension_is_dropped_and_empty_score_degrades(make_graph):
    """人格/情商类维度被程序剔除（REQ-05 红线）；全部无效时降级为文字点评。

    用 model_construct 绕开 schema 校验，模拟"维度池被放宽后"的最坏情况，
    确保程序层兜底仍然有效。
    """
    rogue = ChatScore.model_construct(
        scope="single",
        focused_topic=None,
        items=[
            DimensionScore.model_construct(
                dimension="情商", score=5, evidence="他是个内向的人", comment="按内向程度打分"
            )
        ],
        standards=[],
        limitations=[],
        overall=None,
    )
    graph, fake = make_graph(
        structured={**_analysis_intent(), **_scoring_feasible(), ChatScore: rogue},
        replies=[AIMessage(content="点评：这次对话里你主动交代了背景，表达清楚。")],
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="给我的情商打个分")]}, _cfg("t1")
    )

    # 人格类维度剔除后无有效评分项 -> 降级为文字点评，不给任何分数
    assert result["next_action"] == "score_degraded"
    assert result["score"]["mode"] == "degraded"
    assert "主动交代了背景" in result["messages"][-1].content
    assert len(fake.chat_inputs) == 1


@pytest.mark.parametrize(
    ("prior_count", "pending", "expected_builds"),
    [(0, None, 1), (0, "仅供分析的材料", 2), (30, None, 2)],
)
def test_structured_failure_degrades_to_prose(
    make_graph, monkeypatch, prior_count, pending, expected_builds
):
    build_transcript = Mock(wraps=nodes.build_chat_transcript)
    monkeypatch.setattr(nodes, "build_chat_transcript", build_transcript)
    graph, fake = make_graph(
        structured={**_analysis_intent(), **_scoring_feasible()},
        structured_error={ChatScore: RuntimeError("结构化不可用")},
        replies=[AIMessage(content="点评：你这次提问很主动，暂时无法生成结构化评分。")],
    )

    messages = [HumanMessage(content=f"历史消息 {i}") for i in range(prior_count)]
    messages.append(HumanMessage(content="打个分"))
    result = graph.invoke(
        {"messages": messages, "analysis_pending_material": pending}, _cfg("t1")
    )

    assert result["next_action"] == "score_degraded"
    assert "暂时无法生成结构化评分" in result["messages"][-1].content
    assert len(fake.chat_inputs) == 1
    assert build_transcript.call_count == expected_builds
    feasibility_prompt = fake.structured_inputs[AnalysisFeasibility][0][-1].content
    if pending:
        assert pending in feasibility_prompt
    if prior_count:
        assert "历史消息 0" not in feasibility_prompt
    score_transcript = "\n".join(f"用户: {message.content}" for message in messages)
    score_prompt = fake.structured_inputs[ChatScore][0][-1].content
    assert score_prompt.startswith(f"评分材料：\n{score_transcript}\n\n")
    assert fake.chat_inputs[0][-1].content == f"对话材料：\n{score_transcript}"


def test_single_insufficient_material_asks_first(make_graph):
    graph, fake = make_graph(
        structured={
            **_analysis_intent(),
            **_scoring_feasible(
                sufficient=False,
                clarification_question="我们还没聊什么实质内容，先聊几句再评分？",
            ),
        }
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="打个分")]}, _cfg("t1")
    )

    assert result["next_action"] == "score_need_material"
    assert result["messages"][-1].content == "我们还没聊什么实质内容，先聊几句再评分？"
    assert "score" not in result
    assert fake.structured_calls.get(ChatScore, 0) == 0


def test_score_mode_defaults_to_single_when_missing(make_graph):
    graph, _ = make_graph(
        structured={
            **_analysis_intent(),
            **_scoring_feasible(mode=None),
            **_single_score(),
        }
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="打个分")]}, _cfg("t1")
    )

    # 模型没填 mode -> 保守回落单次，不臆测历史数据
    assert result["next_action"] == "chat_scoring"
    assert result["score"]["scope"] == "single"


@pytest.mark.parametrize("count", [0, 2])
def test_long_term_refuses_below_threshold(make_graph, count):
    graph, fake = make_graph(
        structured={**_analysis_intent(), **_scoring_feasible(mode="long_term")}
    )

    result = graph.invoke(
        {
            "messages": [HumanMessage(content="给我最近的沟通能力打个长期分")],
            "score_history": [_digest_record() for _ in range(count)],
        },
        _cfg("t1"),
    )

    # 程序闸门：数据不足直接拒绝，不调模型编分数
    assert result["next_action"] == "score_need_history"
    reply = result["messages"][-1].content
    assert "暂不具备长期评分条件" in reply and "3 次" in reply
    assert "score" not in result
    assert fake.structured_calls.get(ChatScore, 0) == 0


def test_long_term_scores_from_injected_digest(make_graph):
    digest = [
        _digest_record("2026-11-25", 4.0),
        _digest_record("2026-11-20", 3.5),
        _digest_record("2026-11-15", 3.0),
    ]
    graph, fake = make_graph(
        structured={
            **_analysis_intent(),
            **_scoring_feasible(mode="long_term"),
            **_long_term_score(),
        }
    )

    result = graph.invoke(
        {
            "messages": [HumanMessage(content="给我最近的沟通能力打个长期分")],
            "score_history": digest,
        },
        _cfg("t1"),
    )

    assert result["next_action"] == "chat_scoring"
    assert result["messages"][-1].content.startswith("【长期沟通能力评分】")
    assert result["score"]["scope"] == "long_term"
    # 摘要材料注入了评分调用（证据可引用具体记录）
    material = fake.structured_inputs[ChatScore][-1][-1].content
    assert "2026-11-25" in material and "主动交代了活动背景" in material


# ---------- API 层（内存桩：存档隔离，历史不落评分材料） ----------


def _api_client(monkeypatch):
    """与 test_analysis_flow 相同的内存会话桩。"""
    from fastapi.testclient import TestClient

    from app.api import chat as chat_api
    from app.chat.store import SessionHistory, SessionNotFound, StoredMessage
    from app.main import app

    sessions = {}

    def read_history(thread_id, user_id, *, limit=None):
        if thread_id not in sessions:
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
    return TestClient(app)


def test_score_archives_conclusion_but_not_history(make_fake_llm, monkeypatch):
    make_fake_llm(
        structured={**_analysis_intent(), **_scoring_feasible(), **_single_score()}
    )
    client = _api_client(monkeypatch)
    stored = []

    import app.api.chat as chat_api

    def fake_store_score(thread_id, user_id, revision, score):
        stored.append((thread_id, user_id, revision, score))
        return StoredScore(
            id=7, thread_id=thread_id, scope=score["scope"], conclusion=score,
            created_at=datetime.now(timezone.utc),
        )

    monkeypatch.setattr(chat_api, "store_score", fake_store_score)
    monkeypatch.setattr(
        chat_api,
        "list_scores",
        lambda *_, **page: [
            StoredScore(
                id=7, thread_id="sc-1", scope="single",
                conclusion={**_single_score()[ChatScore].model_dump(), "overall": 3.5},
                created_at=datetime.now(timezone.utc),
            )
        ],
    )

    response = client.post(
        "/api/chat",
        json={"message": "给这次聊天打个分", "thread_id": "sc-1", "user_id": "u1"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["score"]["scope"] == "single" and body["score"]["id"] == 7
    # 评分轮不写入会话历史
    history = client.get("/api/chat/sc-1/history", params={"user_id": "u1"}).json()
    assert history["messages"] == []
    # 结论按归属存档；评分轮不落库所以存档版本仍是当前会话版本
    assert stored[0][0] == "sc-1" and stored[0][1] == "u1" and stored[0][2] == 0
    # GET 读回存档评分
    listed = client.get("/api/chat/sc-1/scores", params={"user_id": "u1"}).json()
    assert [item["id"] for item in listed] == [7]
    assert listed[0]["scope"] == "single" and listed[0]["overall"] == 3.5


def test_anonymous_score_replies_without_archiving(make_fake_llm, monkeypatch):
    make_fake_llm(
        structured={**_analysis_intent(), **_scoring_feasible(), **_single_score()}
    )
    client = _api_client(monkeypatch)

    import app.api.chat as chat_api

    def fail_store(*args):
        raise AssertionError("匿名会话不应存档")

    monkeypatch.setattr(chat_api, "store_score", fail_store)

    response = client.post(
        "/api/chat", json={"message": "给这次聊天打个分", "thread_id": "sc-2"}
    )

    assert response.status_code == 200
    assert response.json()["score"]["scope"] == "single"
    assert response.json()["score"].get("id") is None


def test_long_term_uses_api_digest_and_archives(make_fake_llm, monkeypatch):
    fake = make_fake_llm(
        structured={
            **_analysis_intent(),
            **_scoring_feasible(mode="long_term"),
            **_long_term_score(),
        }
    )
    client = _api_client(monkeypatch)
    digest = [_digest_record("2026-11-25", 4.0) for _ in range(3)]

    import app.api.chat as chat_api

    monkeypatch.setattr(
        chat_api, "load_score_digest", lambda user_id: digest if user_id == "u1" else []
    )
    monkeypatch.setattr(
        chat_api,
        "store_score",
        lambda thread_id, user_id, revision, score: StoredScore(
            id=9, thread_id=thread_id, scope=score["scope"], conclusion=score,
            created_at=datetime.now(timezone.utc),
        ),
    )

    response = client.post(
        "/api/chat",
        json={
            "message": "给我最近的沟通能力打个长期分",
            "thread_id": "sc-3", "user_id": "u1",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["score"]["scope"] == "long_term" and body["score"]["id"] == 9
    # API 注入的摘要进入了评分材料（长期评分有真实历史可引用）
    material = fake.structured_inputs[ChatScore][-1][-1].content
    assert "2026-11-25" in material


def test_long_term_refusal_via_api_without_records(make_fake_llm, monkeypatch):
    make_fake_llm(
        structured={**_analysis_intent(), **_scoring_feasible(mode="long_term")}
    )
    client = _api_client(monkeypatch)

    import app.api.chat as chat_api

    def fail_store(*args):
        raise AssertionError("数据不足时不应有评分可存档")

    monkeypatch.setattr(chat_api, "store_score", fail_store)

    response = client.post(
        "/api/chat",
        json={
            "message": "给我最近的沟通能力打个长期分",
            "thread_id": "sc-4", "user_id": "u1",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["next_action"] == "score_need_history"
    assert body["score"] is None
    assert "暂不具备长期评分条件" in body["reply"]


# ---------- 存档层（本机 PostgreSQL 独立 schema） ----------


@pytest.fixture
def chat_db(isolated_db, monkeypatch):
    monkeypatch.setattr(chat_store, "get_connection", isolated_db)
    monkeypatch.setattr(memory_store, "get_connection", isolated_db)
    db.init_db()
    return isolated_db


def test_score_store_round_trip_and_ownership(chat_db):
    chat_store.append_turn("t-sc", "u1", 0, "问", "答")
    score = _score_dict()

    stored = chat_store.store_score("t-sc", "u1", 1, score)
    assert stored.scope == "single"

    listed = chat_store.list_scores("t-sc", "u1")
    assert [item.id for item in listed] == [stored.id]
    assert listed[0].conclusion["overall"] == 3.5

    with pytest.raises(chat_store.SessionNotFound):
        chat_store.list_scores("t-sc", "intruder")
    with pytest.raises(chat_store.SessionNotFound):
        chat_store.store_score("t-sc", "intruder", 1, score)
    with pytest.raises(ValueError):
        chat_store.store_score("t-sc", "u1", 1, {"scope": "未知范围"})
    assert chat_store.list_scores("missing", None) == []


def test_score_only_session_creates_skeleton_for_archiving(chat_db):
    """纯评分会话（无任何聊天消息）也能存档：按需补建用户与会话骨架。"""
    stored = chat_store.store_score("sc-only", "solo-user", 0, _score_dict())

    assert stored.id > 0
    listed = chat_store.list_scores("sc-only", "solo-user")
    assert [item.id for item in listed] == [stored.id]
    # 骨架会话没有任何消息，归属校验对其他用户仍拒绝
    history = chat_store.read_history("sc-only", "solo-user")
    assert history.messages == []
    with pytest.raises(chat_store.SessionNotFound):
        chat_store.list_scores("sc-only", "intruder")


def test_load_score_digest_filters_scope_and_owner(chat_db):
    chat_store.append_turn("dg-a", "u1", 0, "问", "答")
    chat_store.store_score("dg-a", "u1", 1, _score_dict(overall=3.0))
    chat_store.store_score("dg-a", "u1", 1, _score_dict(overall=4.0))
    chat_store.store_score("dg-b", "u1", 0, _score_dict(overall=5.0))  # 骨架会话
    chat_store.store_score("dg-a", "u1", 1, _score_dict(scope="long_term"))  # 不入摘要
    chat_store.store_score("dg-c", "u2", 0, _score_dict(overall=2.0))

    digest = chat_store.load_score_digest("u1")
    assert [record["overall"] for record in digest] == [5.0, 4.0, 3.0]  # 最新在前
    assert all(record["items"] and isinstance(record["date"], str) for record in digest)

    assert [record["overall"] for record in chat_store.load_score_digest("u2")] == [2.0]
    assert chat_store.load_score_digest("ghost") == []
