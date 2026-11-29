"""意图识别 + 条件路由的行为测试（离线、零 API 成本）。

验证 REQ-02 的核心逻辑：
1. 不同意图路由到不同节点（以情绪倾诉为例）；
2. 低置信度 -> 探索引导（REQ-01 模糊表达规则）；
3. 结构化输出异常 -> 兜底到普通交流（图不崩）；
4. 模拟练习意图路由到 simulation 节点（REQ-06，开始流程由 simulation 模块负责）；
5. 路由函数本身的防御性（缺失/未知意图 -> 普通交流）。
"""

from langchain_core.messages import HumanMessage

from app.agent.intent import (
    INTENT_EMOTIONAL,
    INTENT_EXPLORE_GUIDE,
    INTENT_NORMAL,
    INTENT_SIMULATION,
    IntentResult,
)
from app.agent.nodes import route_by_intent


def _cfg(thread: str) -> dict:
    return {"configurable": {"thread_id": thread}}


def test_emotional_sharing_routes_to_its_node(make_graph):
    graph, fake = make_graph(
        structured={
            IntentResult: IntentResult(
                intent=INTENT_EMOTIONAL, confidence=0.9, reason="用户在倾诉"
            )
        }
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="我今天好难受")]}, _cfg("t1")
    )

    # intent 被写入 State；回复由情绪倾诉工作流生成（带系统提示词）
    assert result["intent"] == INTENT_EMOTIONAL
    assert len(fake.chat_inputs) == 1
    assert isinstance(fake.chat_inputs[-1][0].content, str)


def test_low_confidence_routes_to_explore_guide(make_graph):
    graph, fake = make_graph(
        structured={
            IntentResult: IntentResult(
                intent=INTENT_NORMAL, confidence=0.3, reason="不太确定"
            )
        }
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="那个……就随便说说")]}, _cfg("t1")
    )

    # 置信度不足 -> 改走探索引导（REQ-01 模糊表达流程）
    assert result["intent"] == INTENT_EXPLORE_GUIDE
    assert "一次只问一个问题" in fake.chat_inputs[-1][0].content


def test_intent_error_falls_back_to_normal(make_graph):
    graph, fake = make_graph(
        structured_error={IntentResult: RuntimeError("模拟结构化输出失败")}
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="随便聊点啥")]}, _cfg("t1")
    )

    # 模型层出错也不能让图崩：兜底普通交流，且聊天照常完成
    assert result["intent"] == INTENT_NORMAL
    assert len(fake.chat_inputs) == 1
    assert result["messages"][-1].content == "fake-reply"


def test_simulation_intent_routes_to_simulation_node(make_graph):
    graph, fake = make_graph(
        structured={
            IntentResult: IntentResult(
                intent=INTENT_SIMULATION, confidence=0.95, reason="用户要求练习"
            )
        }
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="我们来模拟练习吧")]}, _cfg("t1")
    )

    # 配置提案不可用（未预设）且无预设关键字命中 -> 程序场景菜单，回复零聊天调用
    assert result["next_action"] == "simulation_menu"
    assert "初次认识女生" in result["messages"][-1].content
    assert fake.structured_calls.get(IntentResult, 0) == 1
    assert fake.chat_inputs == []


def test_route_by_intent_is_defensive():
    # 已知意图原样返回（节点映射由 graph 的 path_map 承担）
    assert route_by_intent({"intent": INTENT_EMOTIONAL}) == INTENT_EMOTIONAL
    # 未知意图串 -> 普通交流
    assert route_by_intent({"intent": "外星语言"}) == INTENT_NORMAL
    # 意图缺失（首轮异常路径）-> 普通交流
    assert route_by_intent({}) == INTENT_NORMAL
