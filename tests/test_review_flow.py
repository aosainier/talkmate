"""步骤 17 聊天复盘的离线测试，含 API 到本机 PostgreSQL 的存档集成。

覆盖：
- 复盘节点的路由与渲染（standard 模式五段式回复）；
- 程序强制规则：content_only 清空评价字段、suggestions 截断到 2、非 deep 清空深度分析；
- 结构化失败降级为普通文本复盘（degraded）；
- 材料不足时不调模型，直接礼貌说明；
- API 层：复盘存档 + 自动提取候选（三条护栏：匿名跳过、情绪会话跳过、版本去重）；
- 存档层的归属校验，以及聊天写入的版本号是否传入存档。
"""

import uuid
from datetime import datetime, timezone

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.agent.intent import INTENT_CHAT_REVIEW, IntentResult
from app.agent.memory import CandidateObservation
from app.agent.review import ChatReview
from app.chat import store as chat_store
from app.chat.store import StoredReview
from app.core import db
from app.memory import store as memory_store
from app.memory.store import MemoryRecord


@pytest.fixture
def chat_db(isolated_db, monkeypatch):
    """与 test_chat_store 相同的隔离库环境：独立 schema + 建表。"""
    monkeypatch.setattr(chat_store, "get_connection", isolated_db)
    monkeypatch.setattr(memory_store, "get_connection", isolated_db)
    db.init_db()
    return isolated_db


def _cfg(thread: str) -> dict:
    return {"configurable": {"thread_id": thread}}


def _review_intent() -> dict:
    return {
        IntentResult: IntentResult(
            intent=INTENT_CHAT_REVIEW, confidence=0.95, reason="用户要求复盘"
        )
    }


def _review(**overrides) -> dict:
    base = dict(
        mode="standard",
        summary="这次主要聊了约会冷场怎么应对。",
        strengths=["主动复盘的意识很好"],
        improvements=["提问可以更开放"],
        suggestions=["下次先接住对方话里的情绪"],
        follow_ups=["观察开放式问题的效果"],
        primarily_emotional=False,
    )
    base.update(overrides)
    return {ChatReview: ChatReview(**base)}


_CONVERSATION = [
    HumanMessage(content="约会的时候冷场了怎么办"),
    AIMessage(content="可以先从共同话题切入。"),
    HumanMessage(content="帮我复盘一下这次聊天"),
]


# ---------- 节点级行为（make_graph：离线 FakeLLM） ----------


def test_review_routes_and_renders_standard_sections(make_graph):
    graph, fake = make_graph(structured={**_review_intent(), **_review()})

    result = graph.invoke({"messages": list(_CONVERSATION)}, _cfg("t1"))

    assert result["next_action"] == "chat_review"
    reply = result["messages"][-1].content
    assert "【聊天总结】" in reply and "【改善建议】" in reply and "【值得后续关注】" in reply
    # 结构化复盘进入 State，供 API 层存档与触发自动提取
    assert result["review"]["mode"] == "standard"
    assert result["review"]["summary"].startswith("这次主要聊了")
    # 复盘走结构化输出通道（不经过普通生成），且没有多余的工具/澄清调用
    assert fake.structured_calls == {IntentResult: 1, ChatReview: 1}
    assert fake.chat_inputs == []


def test_content_only_strips_evaluation_fields_programmatically(make_graph):
    # 模拟模型不守规矩：content_only 模式却填了评价字段
    graph, _ = make_graph(
        structured={
            **_review_intent(),
            **_review(
                mode="content_only",
                strengths=["用户很棒"],
                suggestions=["应该去报个班"],
                expression_habits="口头禅很多",
            ),
        }
    )

    result = graph.invoke({"messages": list(_CONVERSATION)}, _cfg("t1"))

    review = result["review"]
    # 程序强制清空（约束 #6：不依赖模型自觉）
    assert review["strengths"] == [] and review["improvements"] == []
    assert review["suggestions"] == [] and review["follow_ups"] == []
    assert review["expression_habits"] is None
    assert "不做沟通能力评价" in result["messages"][-1].content


def test_suggestions_clamped_to_two(make_graph):
    graph, _ = make_graph(
        structured={
            **_review_intent(),
            **_review(suggestions=["建议一", "建议二", "建议三", "建议四"]),
        }
    )

    result = graph.invoke({"messages": list(_CONVERSATION)}, _cfg("t1"))

    assert len(result["review"]["suggestions"]) == 2
    assert "4. 建议四" not in result["messages"][-1].content


def test_standard_mode_clears_deep_fields(make_graph):
    graph, _ = make_graph(
        structured={
            **_review_intent(),
            **_review(
                mode="standard",
                expression_habits="句子偏短",
                emotion_trajectory="从紧张到放松",
                logic_flow="话题跳跃",
            ),
        }
    )

    result = graph.invoke({"messages": list(_CONVERSATION)}, _cfg("t1"))

    review = result["review"]
    assert review["expression_habits"] is None
    assert review["emotion_trajectory"] is None
    assert review["logic_flow"] is None


def test_deep_mode_keeps_deep_fields(make_graph):
    graph, _ = make_graph(
        structured={
            **_review_intent(),
            **_review(
                mode="deep",
                expression_habits="句子偏短",
                emotion_trajectory="从紧张到放松",
                logic_flow="话题跳跃",
            ),
        }
    )

    result = graph.invoke({"messages": list(_CONVERSATION)}, _cfg("t1"))

    assert result["review"]["expression_habits"] == "句子偏短"
    assert "【情绪变化】" in result["messages"][-1].content


def test_structured_failure_degrades_to_prose_review(make_graph):
    graph, fake = make_graph(
        structured={**_review_intent()},
        structured_error={ChatReview: RuntimeError("结构化输出不可用")},
        replies=[AIMessage(content="这次你们主要聊了冷场，下次试试开放式提问。")],
    )

    result = graph.invoke({"messages": list(_CONVERSATION)}, _cfg("t1"))

    # 降级复盘：用户仍得到文字版，模式标记为 degraded；正文经统一渲染
    assert result["review"]["mode"] == "degraded"
    reply = result["messages"][-1].content
    assert "这次你们主要聊了冷场，下次试试开放式提问。" in reply
    assert "【聊天总结】" in reply
    assert len(fake.chat_inputs) == 1  # 降级只做一次普通生成


def test_insufficient_history_skips_review_without_llm(make_graph):
    graph, fake = make_graph(structured={**_review_intent()})

    result = graph.invoke(
        {"messages": [HumanMessage(content="帮我复盘")]}, _cfg("t1")
    )

    assert result["next_action"] == "review_skipped"
    assert "还没有足够的内容" in result["messages"][-1].content
    assert result.get("review") is None
    assert fake.structured_calls == {IntentResult: 1}
    assert fake.chat_inputs == []  # 不值得调模型


# ---------- API 层（内存桩：存档与提取全部隔离） ----------


class _RecordingStores:
    """把 chat_api 依赖的存档/提取函数替换为内存记录器。"""

    def __init__(self, monkeypatch, observation=None, existing=None):
        import app.api.chat as chat_api

        self.stored_reviews = []
        self.extract_materials = []
        self.observation = observation
        self.existing = existing

        def store_review(thread_id, user_id, revision, review):
            self.stored_reviews.append((thread_id, user_id, revision, review))
            return StoredReview(
                id=1, thread_id=thread_id, mode=review["mode"],
                focused_topic=review.get("focused_topic"), summary=review["summary"],
                detail=review, created_at=datetime.now(timezone.utc),
            )

        def find_proposal(user_id, thread_id, revision):
            return self.existing

        def extract_observation(messages):
            self.extract_materials.append(list(messages))
            return self.observation

        def create_proposal(user_id, thread_id, revision, topic, observation_text):
            return self._record(status="candidate")

        monkeypatch.setattr(chat_api, "store_review", store_review)
        monkeypatch.setattr(chat_api, "find_proposal", find_proposal)
        monkeypatch.setattr(chat_api, "extract_observation", extract_observation)
        monkeypatch.setattr(chat_api, "create_proposal", create_proposal)

    def _record(self, **overrides):
        fields = dict(
            id=uuid.uuid4(), thread_id="t", topic="冷场",
            observation="用户在约会场景容易冷场", kind="observation",
            status="candidate", revision=0, revision_history=[],
            updated_at=datetime.now(timezone.utc),
        )
        fields.update(overrides)
        return MemoryRecord(**fields)


def _api_client(monkeypatch):
    """与 test_api_chat 相同的内存会话桩，避免依赖真实数据库。"""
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
    return TestClient(app)


def test_review_flow_archives_and_proposes_memory(make_fake_llm, monkeypatch):
    # 第一轮按普通交流回应，第二轮才是复盘请求（结构化结果按序列逐轮弹出）
    make_fake_llm(
        structured={
            IntentResult: [
                IntentResult(intent="普通交流", confidence=0.9, reason="首轮闲聊"),
                IntentResult(intent=INTENT_CHAT_REVIEW, confidence=0.95, reason="用户要求复盘"),
            ],
            **_review(primarily_emotional=False),
        }
    )
    client = _api_client(monkeypatch)
    recorder = _RecordingStores(
        monkeypatch,
        observation=CandidateObservation(
            topic="冷场", observation="用户在约会场景容易冷场",
            evidence="约会的时候冷场了怎么办",
        ),
    )

    assert client.post(
        "/api/chat", json={"message": "约会的时候冷场了怎么办", "thread_id": "rv-1", "user_id": "u1"}
    ).status_code == 200
    response = client.post(
        "/api/chat", json={"message": "帮我复盘一下这次聊天", "thread_id": "rv-1", "user_id": "u1"}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["intent"] == INTENT_CHAT_REVIEW
    assert body["review"]["mode"] == "standard" and "id" in body["review"]
    # 自动提取：候选进入待确认状态
    assert body["memory_candidate"]["status"] == "candidate"
    assert body["memory_candidate"]["topic"] == "冷场"
    # 提取材料 = 本轮之前的已提交消息（不含复盘请求本身）
    assert [m.content for m in recorder.extract_materials[0]] == [
        "约会的时候冷场了怎么办", "fake-reply",
    ]
    # 存档发生在复盘轮（revision 2：第一轮 0->1，复盘轮 1->2）
    assert recorder.stored_reviews[0][2] == 2


def test_emotional_review_skips_auto_extraction(make_fake_llm, monkeypatch):
    make_fake_llm(
        structured={**_review_intent(), **_review(primarily_emotional=True)}
    )
    client = _api_client(monkeypatch)
    recorder = _RecordingStores(monkeypatch)

    client.post(
        "/api/chat", json={"message": "我好难受", "thread_id": "rv-2", "user_id": "u1"}
    )
    response = client.post(
        "/api/chat", json={"message": "帮我复盘一下", "thread_id": "rv-2", "user_id": "u1"}
    )

    assert response.status_code == 200
    # 护栏：情绪倾诉为主的会话不自动提取
    assert response.json()["memory_candidate"] is None
    assert recorder.extract_materials == []


def test_anonymous_review_has_no_archive_and_no_memory(make_fake_llm, monkeypatch):
    make_fake_llm(structured={**_review_intent(), **_review()})
    client = _api_client(monkeypatch)
    recorder = _RecordingStores(monkeypatch)

    client.post("/api/chat", json={"message": "第一次聊天", "thread_id": "rv-3"})
    response = client.post("/api/chat", json={"message": "帮我复盘", "thread_id": "rv-3"})

    assert response.status_code == 200
    assert response.json()["review"] is not None
    assert response.json()["review"].get("id") is None  # 未存档
    assert response.json()["memory_candidate"] is None
    assert recorder.stored_reviews == []


def test_reviews_listing_requires_ownership(make_fake_llm, monkeypatch):
    make_fake_llm(structured={**_review_intent(), **_review()})
    client = _api_client(monkeypatch)

    def list_reviews(thread_id, user_id, *, limit, offset):
        if thread_id == "rv-4" and user_id != "owner":
            from app.chat.store import SessionNotFound

            raise SessionNotFound
        return [
            StoredReview(
                id=7, thread_id=thread_id, mode="standard", focused_topic=None,
                summary="总结", detail={"mode": "standard"},
                created_at=datetime.now(timezone.utc),
            )
        ]

    import app.api.chat as chat_api

    monkeypatch.setattr(chat_api, "store_review", lambda *a: None)
    monkeypatch.setattr(chat_api, "list_reviews", list_reviews)

    client.post(
        "/api/chat", json={"message": "第一句", "thread_id": "rv-4", "user_id": "owner"}
    )
    client.post(
        "/api/chat", json={"message": "帮我复盘", "thread_id": "rv-4", "user_id": "owner"}
    )

    ok = client.get("/api/chat/rv-4/reviews", params={"user_id": "owner"})
    denied = client.get("/api/chat/rv-4/reviews", params={"user_id": "intruder"})

    assert ok.status_code == 200
    assert [r["id"] for r in ok.json()] == [7]
    assert denied.status_code == 404


# ---------- 存档层（本机 PostgreSQL 独立 schema） ----------


def test_review_store_round_trip_and_ownership(chat_db):
    revision = chat_store.append_turn("t-rev", "u1", 0, "问", "答")
    assert revision == 1
    review = {"mode": "standard", "summary": "总结", "focused_topic": None, "detail": True}

    stored = chat_store.store_review("t-rev", "u1", revision, review)
    assert stored.mode == "standard" and stored.summary == "总结"

    listed = chat_store.list_reviews("t-rev", "u1")
    assert [item.id for item in listed] == [stored.id]
    assert listed[0].detail["mode"] == "standard"

    with pytest.raises(chat_store.SessionNotFound):
        chat_store.list_reviews("t-rev", "intruder")
    with pytest.raises(chat_store.SessionNotFound):
        chat_store.store_review("t-rev", "intruder", 1, review)
    assert chat_store.list_reviews("missing-thread", None) == []


def test_chat_api_archives_at_committed_revision(chat_db, make_fake_llm):
    from fastapi.testclient import TestClient

    from app.main import app

    make_fake_llm(structured={**_review_intent(), **_review(primarily_emotional=True)})
    thread_id = "revision-review"
    user_id = "owner"
    chat_store.append_turn(thread_id, user_id, 0, "如何应对冷场？", "先聊共同话题。")

    with TestClient(app) as client:
        response = client.post("/api/chat", json={
            "thread_id": thread_id, "user_id": user_id, "message": "帮我复盘一下这次聊天",
        })
        assert response.status_code == 200
        review_id = response.json()["review"]["id"]
        archived = client.get(f"/api/chat/{thread_id}/reviews", params={"user_id": user_id})
        assert archived.status_code == 200
        assert [review["id"] for review in archived.json()] == [review_id]

    with chat_db() as connection:
        stored_revision = connection.execute(
            "SELECT source_revision FROM chat_reviews WHERE id = %s", (review_id,),
        ).fetchone()
    assert stored_revision == (2,)
    assert chat_store.read_history(thread_id, user_id).revision == 2
