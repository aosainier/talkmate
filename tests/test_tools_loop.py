"""Function Calling 工具循环的行为测试（离线、零 API 成本）。

验证第 6 步的核心机制：
1. 工具本体可用（知识命中/未命中、时间工具）；
2. 完整工具循环：模型请求工具 -> ToolNode 执行 -> 结果回填 -> 模型继续 -> 结束；
3. 查询未命中时循环依然正常走完（工具返回"暂无"，不炸图）；
4. 模型不请求工具时一步结束（循环零开销）。
"""

from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.agent.intent import INTENT_PROBLEM_SOLVING, IntentResult
from app.agent.tools import get_current_time, query_communication_knowledge
from app.rag.store import MIN_KNOWLEDGE_SCORE, KnowledgeGapStoreError, KnowledgeSearchError, SearchHit
from app.rag.web_search import WebSearchHit, WebSearchUnavailable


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


def _tool_call_msg(
    name: str = "query_communication_knowledge", args: dict | None = None, *, call_id: str = "call_1",
) -> AIMessage:
    """构造一条带工具调用请求的 AI 消息（模拟模型的返回）。"""
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": name,
                "args": args if args is not None else {"topic": "冷场"},
                "id": call_id,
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
    assert result.artifact == {"status": "unavailable", "query": "冷场"}


def test_tool_get_current_time():
    result = get_current_time.invoke({})
    assert "现在是" in result


# ---------- 图中的工具循环 ----------


def test_full_tool_loop(make_graph, fake_web_search):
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
    assert tool_msg.artifact["status"] == "hit"
    assert tool_msg.artifact["citations"][0]["title"] == "开场与破冰"
    assert tool_msg.artifact["citations"][0]["parent_id"] == "opening#c1"
    assert result["messages"][-1].content == "最终回答：用开放式问题接住冷场。"

    # LLM 被调用两次；第二次调用时模型看到了工具结果（回填生效）
    assert len(fake.chat_inputs) == 2
    second_call = fake.chat_inputs[-1]  # [System, Human, AI(tool_calls), Tool]
    assert len(second_call) == 4
    assert isinstance(second_call[3], ToolMessage)
    fake_web_search.assert_not_called()


def test_tool_miss_searches_web_before_final_answer(make_graph, fake_web_search, fake_gap_recorder, monkeypatch):
    fake_web_search.return_value = [WebSearchHit("公开指南", "https://example.org/guide", "先确认字幕需求。")]
    graph, fake = make_graph(
        structured=_ps_intent(),
        replies=[
            _tool_call_msg(args={"topic": "视频会议实时字幕"}),
            AIMessage(content="可以参考 https://example.org/guide 。"),
        ]
    )
    bind_tools = Mock(return_value=fake)
    monkeypatch.setattr(fake, "bind_tools", bind_tools)

    result = graph.invoke(
        {"messages": [HumanMessage(content="视频会议实时字幕怎么安排？")]}, _cfg("t1")
    )

    # 工具未命中返回明确的"暂无"提示，循环照常走完，图不炸
    assert "暂无" in result["messages"][2].content
    assert result["messages"][2].artifact == {"status": "miss", "query": "视频会议实时字幕"}
    assert result["messages"][4].artifact == {"status": "hit"}
    assert "https://example.org/guide" in result["messages"][4].content
    assert "https://example.org/guide" in result["messages"][-1].content
    fake_web_search.assert_called_once_with("视频会议实时字幕", raise_unavailable=True)
    fake_gap_recorder.assert_not_called()
    assert len(fake.chat_inputs) == 2
    assert [tool.name for tool in bind_tools.call_args.args[0]] == [
        "query_communication_knowledge", "get_current_time",
    ]


def test_model_cannot_search_web_before_internal_lookup(make_graph, fake_web_search):
    graph, _ = make_graph(
        structured=_ps_intent(),
        replies=[
            _tool_call_msg("search_web_resources", {"query": "普通沟通话题"}),
            AIMessage(content="通用建议。"),
        ],
    )
    result = graph.invoke({"messages": [HumanMessage(content="沟通问题")]}, _cfg("t1"))

    assert result["messages"][2].artifact == {"status": "blocked"}
    fake_web_search.assert_not_called()


@pytest.mark.parametrize(("name", "arguments"), [
    ("unregistered_tool", {}),
    ("query_communication_knowledge", {"topic": "冷场", "unexpected_field": "example"}),
    ("query_communication_knowledge", {"topic": "冷" * 401}),
    ("query_communication_knowledge", {"topic": "会议\n开场"}),
    ("query_communication_knowledge", {"topic": 123}),
])
def test_invalid_tool_names_and_arguments_are_rejected(
    name, arguments, make_graph, monkeypatch, fake_web_search, fake_gap_recorder,
):
    search = Mock()
    monkeypatch.setattr("app.agent.tools.search_knowledge", search)
    graph, _ = make_graph(
        structured=_ps_intent(),
        replies=[_tool_call_msg(name, arguments), AIMessage(content="继续提供通用建议。")],
    )

    result = graph.invoke({"messages": [HumanMessage(content="怎么沟通？")]}, _cfg("invalid"))

    (tool_result,) = [message for message in result["messages"] if isinstance(message, ToolMessage)]
    assert tool_result.status == "error" and tool_result.tool_call_id == "call_1"
    assert tool_result.content == "工具或参数不符合本轮调用要求。请使用已声明的工具及其指定参数。"
    assert result["messages"][-1].content == "继续提供通用建议。"
    search.assert_not_called()
    fake_web_search.assert_not_called()
    fake_gap_recorder.assert_not_called()


def test_tool_runtime_error_is_replaced_by_generic_feedback(make_graph, monkeypatch, caplog):
    search = Mock(side_effect=RuntimeError("internal datastore detail"))
    monkeypatch.setattr("app.agent.tools.search_knowledge", search)
    graph, fake = make_graph(
        structured=_ps_intent(),
        replies=[_tool_call_msg(), AIMessage(content="继续提供通用建议。")],
    )

    result = graph.invoke({"messages": [HumanMessage(content="冷场怎么办？")]}, _cfg("safe-error"))

    (tool_result,) = [message for message in fake.chat_inputs[-1] if isinstance(message, ToolMessage)]
    assert tool_result.status == "error"
    assert tool_result.content == "工具暂不可用，请根据现有信息继续。"
    assert "internal datastore detail" not in caplog.text
    assert result["messages"][-1].content == "继续提供通用建议。"


def test_time_lookup_can_be_followed_by_knowledge_search(make_graph, fake_web_search):
    graph, _ = make_graph(
        structured=_ps_intent(),
        replies=[
            _tool_call_msg("get_current_time", {}),
            _tool_call_msg(call_id="call_2"),
            AIMessage(content="可以用开放式问题接住冷场。"),
        ],
    )

    result = graph.invoke({"messages": [HumanMessage(content="现在几点？冷场怎么办？")]}, _cfg("two-tools"))

    tools = [message for message in result["messages"] if isinstance(message, ToolMessage)]
    assert [message.name for message in tools] == ["get_current_time", "query_communication_knowledge"]
    assert all(message.status == "success" for message in tools)
    fake_web_search.assert_not_called()


def test_web_outage_returns_control_to_the_model(make_graph, fake_web_search, fake_gap_recorder):
    fake_web_search.side_effect = WebSearchUnavailable("搜索暂不可用")
    graph, _ = make_graph(
        structured=_ps_intent(),
        replies=[_tool_call_msg(args={"topic": "字幕设置"}), AIMessage(content="这是通用建议。")],
    )
    result = graph.invoke({"messages": [HumanMessage(content="会议字幕怎么设置？")]}, _cfg("t1"))

    assert result["messages"][4].artifact == {"status": "unavailable"}
    assert result["messages"][-1].content == "这是通用建议。"
    fake_gap_recorder.assert_not_called()


def test_two_definite_misses_record_one_gap(make_graph, fake_gap_recorder):
    graph, _ = make_graph(
        structured=_ps_intent(),
        replies=[_tool_call_msg(args={"topic": "罕见会议主题"}), AIMessage(content="暂无可引用资料。")],
    )
    result = graph.invoke({"messages": [HumanMessage(content="怎么沟通？")]}, _cfg("t1"))

    assert result["messages"][2].artifact == {"status": "miss", "query": "罕见会议主题"}
    assert result["messages"][4].artifact == {"status": "miss"}
    fake_gap_recorder.assert_called_once_with("罕见会议主题", source="web_fallback")


def test_internal_search_outage_is_not_a_gap(make_graph, fake_gap_recorder, monkeypatch):
    def fail(query):
        raise KnowledgeSearchError("无法读取沟通知识库。")

    monkeypatch.setattr("app.agent.tools.search_knowledge", fail)
    graph, _ = make_graph(
        structured=_ps_intent(),
        replies=[_tool_call_msg(args={"topic": "字幕设置"}), AIMessage(content="暂无可引用资料。")],
    )
    result = graph.invoke({"messages": [HumanMessage(content="怎么沟通？")]}, _cfg("t1"))

    assert result["messages"][2].artifact["status"] == "unavailable"
    assert result["messages"][4].artifact == {"status": "miss"}
    fake_gap_recorder.assert_not_called()


def test_gap_write_failure_keeps_the_chat_available(make_graph, fake_gap_recorder):
    fake_gap_recorder.side_effect = KnowledgeGapStoreError("无法写入知识缺口。")
    graph, _ = make_graph(
        structured=_ps_intent(),
        replies=[_tool_call_msg(args={"topic": "罕见会议主题"}), AIMessage(content="这是通用建议。")],
    )
    result = graph.invoke({"messages": [HumanMessage(content="怎么沟通？")]}, _cfg("t1"))

    assert result["messages"][-1].content == "这是通用建议。"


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
