"""Function Calling 工具循环的行为测试（离线、零 API 成本）。

验证第 6 步的核心机制：
1. 工具本体可用（知识命中/未命中、时间工具）；
2. 完整工具循环：模型请求工具 -> ToolNode 执行 -> 结果回填 -> 模型继续 -> 结束；
3. 查询未命中时循环依然正常走完（工具返回"暂无"，不炸图）；
4. 模型不请求工具时一步结束（循环零开销）。
"""

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.agent.intent import INTENT_PROBLEM_SOLVING, IntentResult
from app.agent.tools import get_current_time, query_communication_knowledge
from app.rag.store import MIN_KNOWLEDGE_SCORE, KnowledgeSearchError, SearchHit


@pytest.fixture(autouse=True)
def fixed_knowledge_search(monkeypatch):
    """工具循环使用固定检索结果，不访问本机数据库或百炼。"""
    def search(query):
        if "冷场" in query:
            return [SearchHit("opening", "开场与破冰", "沟通技巧", 1, "冷场时可提开放式问题。", 0.8)]
        return [SearchHit("opening", "开场与破冰", "沟通技巧", 1, "低分片段", MIN_KNOWLEDGE_SCORE - 0.01)]

    monkeypatch.setattr("app.agent.tools.search_knowledge", search)


def _cfg(thread: str) -> dict:
    return {"configurable": {"thread_id": thread}}


def _ps_intent() -> dict:
    """显式把意图预设为问题解决，确保路由进工具循环所在的分支。

    不预设的话 FakeLLM 默认意图是普通交流，测试会走错分支（且难以察觉）。
    """
    return {
        IntentResult: IntentResult(
            intent=INTENT_PROBLEM_SOLVING, confidence=0.95, reason="测试"
        )
    }


def _tool_call_msg(name: str = "query_communication_knowledge",
                   args: dict | None = None) -> AIMessage:
    """构造一条带工具调用请求的 AI 消息（模拟模型的返回）。"""
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": name,
                "args": args if args is not None else {"topic": "冷场"},
                "id": "call_1",
                "type": "tool_call",
            }
        ],
    )


# ---------- 工具本体 ----------


def test_tool_query_knowledge_hit():
    result = query_communication_knowledge.invoke({"topic": "聊天冷场了"})
    assert "冷场" in result
    assert "开放式问题" in result


def test_tool_query_knowledge_miss():
    result = query_communication_knowledge.invoke({"topic": "量子力学"})
    assert "暂无" in result
    assert "低分片段" not in result


def test_tool_query_knowledge_distinguishes_service_failure(monkeypatch):
    def fail(query):
        raise KnowledgeSearchError("无法读取本机沟通知识库。")

    monkeypatch.setattr("app.agent.tools.search_knowledge", fail)
    result = query_communication_knowledge.invoke(_tool_call_msg().tool_calls[0])

    assert isinstance(result, ToolMessage)
    assert "暂不可用" in result.content
    assert result.artifact == {"status": "unavailable"}


def test_tool_get_current_time():
    result = get_current_time.invoke({})
    assert "现在是" in result


# ---------- 图中的工具循环 ----------


def test_full_tool_loop(make_graph):
    graph, fake = make_graph(
        structured=_ps_intent(),
        replies=[
            _tool_call_msg(),  # 第一次生成：模型请求查询知识库
            AIMessage(content="最终回答：用开放式问题接住冷场。"),  # 第二次：给出回答
        ]
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="冷场怎么办")]}, _cfg("t1")
    )

    # 消息序列：Human -> AI(tool_calls) -> ToolMessage -> AI(最终回答)
    assert len(result["messages"]) == 4
    tool_msg = result["messages"][2]
    assert isinstance(tool_msg, ToolMessage)
    assert "开放式问题" in tool_msg.content
    assert "《开场与破冰》" in tool_msg.content
    assert tool_msg.artifact == {"status": "hit"}
    assert result["messages"][-1].content == "最终回答：用开放式问题接住冷场。"

    # LLM 被调用两次；第二次调用时模型看到了工具结果（回填生效）
    assert len(fake.chat_inputs) == 2
    second_call = fake.chat_inputs[-1]  # [System, Human, AI(tool_calls), Tool]
    assert len(second_call) == 4
    assert isinstance(second_call[3], ToolMessage)


def test_tool_miss_still_completes_loop(make_graph):
    graph, fake = make_graph(
        structured=_ps_intent(),
        replies=[
            _tool_call_msg(args={"topic": "量子力学"}),
            AIMessage(content="知识库没查到，我按通用经验回答。"),
        ]
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="怎么聊量子力学")]}, _cfg("t1")
    )

    # 工具未命中返回明确的"暂无"提示，循环照常走完，图不炸
    assert "暂无" in result["messages"][2].content
    assert result["messages"][2].artifact == {"status": "miss"}
    assert result["messages"][-1].content == "知识库没查到，我按通用经验回答。"
    assert len(fake.chat_inputs) == 2


def test_no_tool_call_ends_immediately(make_graph):
    graph, fake = make_graph(
        structured=_ps_intent(),
        replies=[AIMessage(content="直接回答，不需要工具")],
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="冷场怎么办")]}, _cfg("t1")
    )

    # 无工具调用：一条生成即结束，循环零开销
    assert len(result["messages"]) == 2
    assert len(fake.chat_inputs) == 1
    assert result["messages"][-1].content == "直接回答，不需要工具"
