"""四个工作流节点内部决策的行为测试（离线、零 API 成本）。

验证第 5 步升级的核心逻辑：
- 问题解决：信息不足 -> 只回澄清问题（不做生成式回答）；
            信息足够 -> 直接回答；判断失败 -> 降级直接回答；
- 情绪倾诉：强烈情绪 -> 纯共情提示词；平缓 -> 共情+轻建议；
            判断失败 -> 降级纯共情（宁可少给建议，不强行给建议）；
- 探索引导 / 普通交流：提示词约束到位。
"""

from langchain_core.messages import HumanMessage

from app.agent.intent import (
    INTENT_EMOTIONAL,
    INTENT_EXPLORE_GUIDE,
    INTENT_NORMAL,
    INTENT_PROBLEM_SOLVING,
    IntentResult,
)
from app.agent.judgments import EmotionalSupportPlan, ProblemAnswerability

# 复用 conftest 的 make_graph；指定意图走固定分支的辅助


def _intent_of(intent: str) -> dict:
    return {
        IntentResult: IntentResult(intent=intent, confidence=0.95, reason="测试")
    }


def _cfg(thread: str) -> dict:
    return {"configurable": {"thread_id": thread}}


# ---------- 问题解决 ----------


def test_problem_insufficient_info_asks_clarification_only(make_graph):
    graph, fake = make_graph(
        structured={
            **_intent_of(INTENT_PROBLEM_SOLVING),
            ProblemAnswerability: ProblemAnswerability(
                answerable=False,
                clarification_question="能说说是什么场合、聊到什么话题时冷场的吗？",
                reason="缺少场景信息",
            ),
        }
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="冷场了怎么办")]}, _cfg("t1")
    )

    # 本轮回复就是澄清问题本身；没有做生成式回答（聊天调用为 0 次）
    assert result["next_action"] == "need_clarification"
    assert result["messages"][-1].content.startswith("能说说")
    assert fake.chat_inputs == []


def test_problem_sufficient_info_answers_directly(make_graph):
    graph, fake = make_graph(
        structured={
            **_intent_of(INTENT_PROBLEM_SOLVING),
            ProblemAnswerability: ProblemAnswerability(
                answerable=True, reason="信息充分"
            ),
        }
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="第一次约会聊什么？她是同事，喜欢电影")]},
        _cfg("t1"),
    )

    assert result["next_action"] == "ps_generate:standard"
    assert result["messages"][-1].content == "fake-reply"
    # 生成节点使用了带 REQ-07 约束的系统提示词
    assert "不刻意夸奖" in fake.chat_inputs[-1][0].content


def test_problem_judgment_failure_degrades_to_direct_answer(make_graph):
    graph, fake = make_graph(
        structured={**_intent_of(INTENT_PROBLEM_SOLVING)},
        # 只让"信息充分性判断"失败，意图识别正常
        structured_error={ProblemAnswerability: RuntimeError("判断服务不可用")},
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="冷场了怎么办")]}, _cfg("t1")
    )

    # 判断失败 -> 保守降级为直接进入生成，图不崩、用户仍得到回复
    assert result["next_action"] == "ps_generate:standard"
    assert len(fake.chat_inputs) == 1


# ---------- 情绪倾诉 ----------


def test_emotional_strong_feelings_get_pure_empathy(make_graph):
    graph, fake = make_graph(
        structured={
            **_intent_of(INTENT_EMOTIONAL),
            EmotionalSupportPlan: EmotionalSupportPlan(
                support_type="pure_empathy", detected_emotion="沮丧"
            ),
        }
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="我好难受，感觉没救了")]}, _cfg("t1")
    )

    assert result["next_action"] == "emotion:pure_empathy"
    system_prompt = fake.chat_inputs[-1][0].content
    # 纯共情模式：明确禁止给建议
    assert "绝对不要给建议" in system_prompt


def test_emotional_calm_gets_light_advice(make_graph):
    graph, fake = make_graph(
        structured={
            **_intent_of(INTENT_EMOTIONAL),
            EmotionalSupportPlan: EmotionalSupportPlan(
                support_type="empathy_plus_light_advice", detected_emotion="平静"
            ),
        }
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="好一点了，但不知道下次怎么办")]},
        _cfg("t1"),
    )

    assert result["next_action"] == "emotion:empathy_plus_light_advice"
    assert "至多一个" in fake.chat_inputs[-1][0].content


def test_emotional_plan_failure_defaults_to_pure_empathy(make_graph):
    graph, fake = make_graph(
        structured={**_intent_of(INTENT_EMOTIONAL)},
        # 只让"情绪支持计划"失败，意图识别正常
        structured_error={EmotionalSupportPlan: RuntimeError("判断不可用")},
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="唉")]}, _cfg("t1")
    )

    # 宁可少给建议：降级为纯共情
    assert result["next_action"] == "emotion:pure_empathy"
    assert "绝对不要给建议" in fake.chat_inputs[-1][0].content


# ---------- 探索引导 / 普通交流 ----------


def test_explore_prompt_has_questioning_strategy(make_graph):
    graph, fake = make_graph(structured=_intent_of(INTENT_EXPLORE_GUIDE))

    result = graph.invoke(
        {"messages": [HumanMessage(content="就……随便聊聊吧")]}, _cfg("t1")
    )

    assert result["next_action"] == "guide_question"
    assert "一次只问一个问题" in fake.chat_inputs[-1][0].content


def test_normal_chat_prompt_stays_casual(make_graph):
    graph, fake = make_graph(structured=_intent_of(INTENT_NORMAL))

    result = graph.invoke(
        {"messages": [HumanMessage(content="今天天气不错")]}, _cfg("t1")
    )

    assert result["next_action"] == "casual_chat"
    assert "不要主动分析" in fake.chat_inputs[-1][0].content
