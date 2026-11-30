"""从 HTTP 请求进入实际 Agent 和 PostgreSQL，验证结果可以通过接口读回。"""

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, ToolMessage

from app.agent.analysis import AnalysisTurn, ChatAnalysis, DimensionFinding
from app.agent.intent import (
    INTENT_CHAT_ANALYSIS,
    INTENT_CHAT_REVIEW,
    INTENT_NORMAL,
    INTENT_PROBLEM_SOLVING,
    INTENT_SIMULATION,
    IntentResult,
)
from app.agent.memory import CandidateObservation, MemoryExtraction
from app.agent.review import ChatReview
from app.agent.scoring import ChatScore, DimensionScore
from app.agent.simulation import SimulationPlan, SimulationReview
from app.main import create_app
from app.rag import store as knowledge_store
from app.rag.loader import LoadedDocument


def _intents(*intents):
    return [IntentResult(intent=intent, confidence=0.95, reason="离线验收预设") for intent in intents]


def _chat(client, owner, thread_id, message, *, action):
    response = client.post(
        "/api/chat", json={"user_id": owner, "thread_id": thread_id, "message": message}
    )
    assert response.status_code == 200, response.text
    assert response.headers["X-Request-ID"]
    body = response.json()
    assert body["next_action"] == action, body
    return body


def _read(client, path, *, owner):
    response = client.get(path, params={"user_id": owner})
    assert response.status_code == 200, response.text
    return response.json()


def test_review_archive_and_confirmed_memory_reach_next_chat(chat_db, make_fake_llm):
    owner, thread = "e2e-owner", "e2e-review"
    opening = "我在会议发言前先列三点，讲的时候更从容。"
    observation = "会议发言前列提纲有助于用户保持条理。"
    summary = "这次聊了会议发言前的准备方法。"
    fake = make_fake_llm(
        structured={
            IntentResult: _intents(INTENT_NORMAL, INTENT_CHAT_REVIEW, INTENT_NORMAL),
            ChatReview: ChatReview(summary=summary),
            MemoryExtraction: MemoryExtraction(candidate=CandidateObservation(
                topic="会议", observation=observation, evidence=opening,
            )),
        },
        reply="可以把这种准备方法用到下次发言。",
    )

    with TestClient(create_app()) as client:
        first = _chat(client, owner, thread, opening, action="casual_chat")
        review = _chat(client, owner, thread, "帮我复盘这次聊天", action="chat_review")
        (archive,) = _read(client, f"/api/chat/{thread}/reviews", owner=owner)
        assert archive["id"] == review["review"]["id"]
        assert archive["summary"] == summary
        history = _read(client, f"/api/chat/{thread}/history", owner=owner)["messages"]
        assert [row["content"] for row in history] == [
            opening, first["reply"], "帮我复盘这次聊天", review["reply"],
        ]

        candidate = review["memory_candidate"]
        assert candidate["status"] == "candidate"
        memory_url = f"/api/memory/{candidate['memory_id']}"
        assert _read(client, "/api/memory", owner=owner) == []
        draft = _read(client, memory_url, owner=owner)["memory"]
        checked = client.post(
            f"{memory_url}/confirm", json={"user_id": owner, "revision": draft["revision"]}
        )
        assert checked.status_code == 200, checked.text
        saved = checked.json()["memory"]
        assert saved["status"] == "confirmed" and saved["observation"] == observation
        assert _read(client, "/api/memory", owner=owner) == [saved]
        assert client.get(memory_url, params={"user_id": "e2e-other"}).status_code == 404

        _chat(client, owner, "e2e-follow-up", "下周开会议时我还要发言。", action="casual_chat")

    assert fake.structured_calls[MemoryExtraction] == 1
    assert observation in fake.chat_inputs[-1][0].content


def test_analysis_scoring_and_simulation_archives_feed_growth(chat_db, make_fake_llm):
    owner, scoring_thread, practice_thread = "e2e-owner", "e2e-score", "e2e-practice"
    external_thread = "e2e-external"
    external_text = "帮我分析这段外部对话。我：先确定讨论议程。对方：可以。"
    scenario = "会议开场练习"
    assessment = "交代了会议目标，开场方向清楚。"
    fake = make_fake_llm(
        structured={
            IntentResult: _intents(
                INTENT_CHAT_ANALYSIS, INTENT_NORMAL, INTENT_CHAT_ANALYSIS,
                INTENT_SIMULATION, INTENT_SIMULATION, INTENT_SIMULATION, INTENT_SIMULATION,
                INTENT_CHAT_ANALYSIS,
            ),
            AnalysisTurn: [
                AnalysisTurn(
                    subject="external_chat", sufficient=True,
                    analysis=ChatAnalysis(subject="external_chat", findings=[DimensionFinding(
                        dimension="表达清晰度", evidence="先确定讨论议程", observation="先给出了讨论方向",
                    )]),
                ),
                AnalysisTurn(subject="talkmate_session", request="scoring", score_mode="single", sufficient=True),
                AnalysisTurn(subject="talkmate_session", request="trajectory", sufficient=True),
            ],
            ChatScore: ChatScore(items=[DimensionScore(
                dimension="表达清晰度", score=4, evidence="主动提出讨论目的", comment="方向清楚",
            )]),
            SimulationPlan: SimulationPlan(
                scenario=scenario, persona="同事", goal="说明会议目标", opening_line="今天主要聊什么？",
            ),
            SimulationReview: SimulationReview(goal_assessment=assessment),
        },
        reply="好的，我们先确定目标。",
    )

    with TestClient(create_app()) as client:
        analysis = _chat(client, owner, external_thread, external_text, action="chat_analysis")["analysis"]
        (archive,) = _read(client, f"/api/chat/{external_thread}/analyses", owner=owner)
        assert (archive["id"], archive["source"]) == (analysis["id"], "external_chat")
        assert _read(client, f"/api/chat/{external_thread}/history", owner=owner)["messages"] == []

        _chat(client, owner, scoring_thread, "我先说明今天的讨论目的。", action="casual_chat")
        scored = _chat(client, owner, scoring_thread, "给这次聊天打个分", action="chat_scoring")["score"]
        (score,) = _read(client, f"/api/chat/{scoring_thread}/scores", owner=owner)
        assert score["id"] == scored["id"]
        assert score["overall"] == scored["overall"] == 4.0

        started = _chat(client, owner, practice_thread, "开始模拟会议开场", action="simulation_started")
        _chat(client, owner, practice_thread, "今天先确定本周交付范围。", action="simulation_continue")
        _chat(client, owner, practice_thread, "切换教练", action="simulation_mode_switched")
        finished = _chat(client, owner, practice_thread, "结束练习", action="simulation_finished")
        (practice,) = _read(client, f"/api/chat/{practice_thread}/simulations", owner=owner)
        assert practice["id"] == started["simulation"]["id"]
        assert (practice["mode"], practice["status"]) == ("coach", "finished")
        assert practice["scenario"] == scenario
        assert practice["review"] == finished["simulation"]["review"]

        calls_before_timeline = len(fake.chat_inputs)
        timeline = _chat(client, owner, "e2e-timeline", "看看我的成长轨迹", action="growth_trajectory")
        assert all(text in timeline["reply"] for text in ("沟通评分", "4.0/5", "模拟练习", "教练模式", assessment))

    assert len(fake.chat_inputs) == calls_before_timeline


def test_chat_uses_postgres_knowledge_and_keeps_tool_messages_out_of_history(
    chat_db, make_fake_llm, fake_embedder, fake_web_search, monkeypatch,
):
    monkeypatch.setattr(knowledge_store, "get_connection", chat_db)
    owner, thread = "e2e-owner", "e2e-knowledge"
    topic = "会议开场"
    title = "会议开场指南"
    content = "先确认每位参会者关注的议题，再说明会议目标。"
    with chat_db() as connection:
        knowledge_store.write_document(
            connection, LoadedDocument("e2e-opening", title, "沟通技巧", content),
            [content], fake_embedder.embed_texts([topic]), knowledge_store.get_settings().embedding_model,
        )

    fake = make_fake_llm(
        structured={IntentResult: _intents(INTENT_PROBLEM_SOLVING)},
        replies=[
            AIMessage(content="", tool_calls=[{
                "name": "query_communication_knowledge", "args": {"topic": topic}, "id": "e2e-lookup",
            }]),
            AIMessage(content="可以先收集大家最关心的问题，再概括这次会议的目标。"),
        ],
    )

    message = "会议开场怎样引出讨论目标？"
    with TestClient(create_app()) as client:
        result = _chat(client, owner, thread, message, action="ps_generate:standard")
        history = _read(client, f"/api/chat/{thread}/history", owner=owner)["messages"]

    (tool_result,) = [item for item in fake.chat_inputs[-1] if isinstance(item, ToolMessage)]
    assert tool_result.artifact["status"] == "hit"
    assert title in tool_result.content and content in tool_result.content
    fake_web_search.assert_not_called()
    assert history == [
        {"role": "user", "content": message},
        {"role": "assistant", "content": result["reply"]},
    ]
