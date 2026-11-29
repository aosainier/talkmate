"""步骤 21 改善建议与跟进的行为测试（离线，REQ-07）。

覆盖：
- 程序前置条件：没有历史观察时不做跟进判断（新用户零额外模型调用）；
- 三种反复问题的跟进策略（换方式/了解原因/拆小目标）写入生成提示词；
- 策略自由文本由程序白名单归一（中文别名、未知值回落 standard）；
- 跟进判断故障降级为普通建议路径，图不崩；
- 不归咎基调始终在提示词中；
- API 层把主题相关观察注入跟进判断的输入。
"""

from langchain_core.messages import AIMessage, HumanMessage
from fastapi.testclient import TestClient

from app.agent.coaching import FollowupPlan
from app.agent.intent import INTENT_PROBLEM_SOLVING, IntentResult
from app.agent.judgments import ProblemAnswerability
from app.chat.store import SessionHistory


def _cfg(thread: str) -> dict:
    return {"configurable": {"thread_id": thread}}


def _problem_intent() -> dict:
    return {
        IntentResult: IntentResult(
            intent=INTENT_PROBLEM_SOLVING, confidence=0.95, reason="具体沟通问题"
        )
    }


def _answerable() -> dict:
    return {
        ProblemAnswerability: ProblemAnswerability(
            answerable=True, reason="信息充分"
        )
    }


_OBSERVATIONS = ["用户之前提到不敢先开口，试过先列要点但没坚持下来"]


def _invoke(graph, message: str, *, observations=None):
    payload = {"messages": [HumanMessage(content=message)]}
    if observations is not None:
        payload["confirmed_memory"] = observations
    return graph.invoke(payload, _cfg("t1"))


# ---------- 节点级行为 ----------


def test_no_memory_skips_followup_judgment(make_graph):
    graph, fake = make_graph(
        structured={**_problem_intent(), **_answerable()},
        replies=[AIMessage(content="先聊聊具体场合")],
    )

    result = _invoke(graph, "冷场了怎么办")

    # 程序前置条件：无历史观察 -> 不调用跟进判断
    assert fake.structured_calls.get(FollowupPlan, 0) == 0
    assert result["next_action"] == "ps_generate:standard"
    # REQ-07 基调始终在生成提示词中
    assert "不归咎于不努力" in fake.chat_inputs[-1][0].content


def test_adjust_strategy_prompted_when_problem_recurs(make_graph):
    graph, fake = make_graph(
        structured={
            **_problem_intent(),
            **_answerable(),
            FollowupPlan: FollowupPlan(
                recurring=True, strategy="adjust", related_history="不敢先开口"
            ),
        },
        replies=[AIMessage(content="这次试试从旁观的话题切入")],
    )

    result = _invoke(graph, "聚会还是不敢开口", observations=_OBSERVATIONS)

    assert result["next_action"] == "ps_generate:adjust"
    prompt = fake.chat_inputs[-1][0].content
    # 换方式指令与历史观察一并进入生成提示词
    assert "换一种与之前不同类型" in prompt
    assert "不敢先开口" in prompt
    assert fake.structured_calls.get(FollowupPlan, 0) == 1


def test_explore_strategy_asks_for_cause_gently(make_graph):
    graph, fake = make_graph(
        structured={
            **_problem_intent(),
            **_answerable(),
            FollowupPlan: FollowupPlan(recurring=True, strategy="explore"),
        },
        replies=[AIMessage(content="哪一步最难？")],
    )

    result = _invoke(graph, "又没敢开口", observations=_OBSERVATIONS)

    assert result["next_action"] == "ps_generate:explore"
    prompt = fake.chat_inputs[-1][0].content
    assert "了解原因" in prompt and "只问一个" in prompt
    assert "不归咎于不努力" in prompt


def test_break_down_strategy_splits_goal(make_graph):
    graph, fake = make_graph(
        structured={
            **_problem_intent(),
            **_answerable(),
            FollowupPlan: FollowupPlan(recurring=True, strategy="break_down"),
        },
        replies=[AIMessage(content="先从一句话开始")],
    )

    result = _invoke(graph, "我想变得会聊天", observations=_OBSERVATIONS)

    assert result["next_action"] == "ps_generate:break_down"
    assert "小练习" in fake.chat_inputs[-1][0].content


def test_chinese_strategy_alias_is_normalized(make_graph):
    graph, _ = make_graph(
        structured={
            **_problem_intent(),
            **_answerable(),
            FollowupPlan: FollowupPlan(recurring=True, strategy="换一种方式"),
        },
        replies=[AIMessage(content="换个思路试试")],
    )

    result = _invoke(graph, "还是老问题", observations=_OBSERVATIONS)

    assert result["next_action"] == "ps_generate:adjust"


def test_unknown_strategy_falls_back_to_standard(make_graph):
    graph, fake = make_graph(
        structured={
            **_problem_intent(),
            **_answerable(),
            FollowupPlan: FollowupPlan(recurring=True, strategy="随便说说"),
        },
        replies=[AIMessage(content="先给你一个通用建议")],
    )

    result = _invoke(graph, "帮我看看怎么办", observations=_OBSERVATIONS)

    assert result["next_action"] == "ps_generate:standard"
    assert "跟进策略" not in fake.chat_inputs[-1][0].content


def test_followup_failure_degrades_to_standard(make_graph):
    graph, fake = make_graph(
        structured={**_problem_intent(), **_answerable()},
        structured_error={FollowupPlan: RuntimeError("判断服务不可用")},
        replies=[AIMessage(content="先聊聊具体场合")],
    )

    result = _invoke(graph, "聚会还是不敢开口", observations=_OBSERVATIONS)

    # 跟进判断不可用 -> 降级普通建议路径，图不崩、回复照常
    assert result["next_action"] == "ps_generate:standard"
    assert result["messages"][-1].content == "先聊聊具体场合"
    assert len(fake.chat_inputs) == 1


# ---------- API 层（内存桩：观察注入链路） ----------


def test_api_injects_observations_into_followup(make_fake_llm, monkeypatch):
    fake = make_fake_llm(
        structured={
            IntentResult: IntentResult(
                intent=INTENT_PROBLEM_SOLVING, confidence=0.95, reason="具体问题"
            ),
            ProblemAnswerability: ProblemAnswerability(answerable=True, reason="充分"),
            FollowupPlan: FollowupPlan(
                recurring=True, strategy="adjust", related_history="不敢先开口"
            ),
        },
        replies=[AIMessage(content="这次换个切入点试试")],
    )

    from app.api import chat as chat_api
    from app.main import app

    monkeypatch.setattr(
        chat_api, "read_history", lambda *_: SessionHistory(revision=0, messages=[])
    )
    monkeypatch.setattr(chat_api, "append_turn", lambda *args: 1)
    monkeypatch.setattr(chat_api, "relevant_observations", lambda *_: _OBSERVATIONS)
    monkeypatch.setattr(chat_api, "load_score_digest", lambda *_: [])
    monkeypatch.setattr(chat_api, "load_active_simulation", lambda *_: None)
    client = TestClient(app)

    response = client.post(
        "/api/chat",
        json={"message": "聚会还是不敢开口", "thread_id": "coach-1", "user_id": "u1"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["next_action"] == "ps_generate:adjust"
    # API 注入的主题相关观察进入了跟进判断的输入
    followup_input = fake.structured_inputs[FollowupPlan][-1][-1].content
    assert "不敢先开口" in followup_input
