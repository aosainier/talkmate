"""LangGraph 图（Graph）的组装。

第 6 步：问题解决分支升级为"判断 -> 带工具生成 -> 工具循环"：

    START -> intent --(条件边: 意图路由)--> explore_guide    -> END
                                     |-> emotional_sharing -> END
                                     |-> normal_chat       -> END
                                     |-> simulation        -> END（REQ-06 模拟练习）
                                     `-> problem_check --(信息不足: 直接回澄清问题)--> END
                                                        `--(信息足够)--> problem_solving
                                                                            ^    |
                                                                            |    (有 tool_calls)
                                                                            |    v
                                                                         ps_tools (ToolNode)
                                                                            |
        problem_solving --(无 tool_calls)--> END

Function Calling 循环：
模型返回带 tool_calls 的消息 -> 条件边导向 ps_tools（ToolNode 真正执行工具）->
工具结果作为 ToolMessage 回填 -> 无条件边回到 problem_solving 让模型继续 ->
直到某次生成不再请求工具 -> END。
本机知识不足时，problem_solving 先把一次外部搜索请求发回同一个 ps_tools 节点。
循环的退出条件由模型决定（不再请求工具），边界由程序兜底
（ToolNode 异常会转成错误 ToolMessage 回填，不会抛出中断图）。
"""

from functools import lru_cache

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from app.agent.intent import INTENT_TO_NODE
from app.agent.nodes import (
    chat_analysis_node,
    chat_review_node,
    emotional_sharing_node,
    explore_guide_node,
    intent_node,
    normal_chat_node,
    problem_check_node,
    problem_solving_node,
    route_after_problem_check,
    route_after_problem_solving,
    route_by_intent,
    simulation_node,
)
from app.agent.state import ChatState
from app.agent import streaming
from app.agent.tools import PS_TOOLS, tool_failure_message, validate_tool_call, validate_tool_call_async

# 无条件连向 END 的工作流节点（problem_check/problem_solving 有自己的条件边）
_TERMINAL_NODES = (
    "chat_analysis",
    "chat_review",
    "explore_guide",
    "emotional_sharing",
    "normal_chat",
    "simulation",
)


def build_graph(*, streaming_reply: bool = False):
    """组装并编译带工具循环的意图路由聊天图。"""
    builder = StateGraph(ChatState)

    builder.add_node("intent", streaming.stream_intent if streaming_reply else intent_node)
    builder.add_node("chat_analysis", chat_analysis_node)
    builder.add_node("chat_review", chat_review_node)
    builder.add_node("problem_check", problem_check_node)
    builder.add_node("problem_solving", streaming.stream_problem if streaming_reply else problem_solving_node)
    builder.add_node("explore_guide", streaming.stream_explore if streaming_reply else explore_guide_node)
    builder.add_node("emotional_sharing", streaming.stream_emotional if streaming_reply else emotional_sharing_node)
    builder.add_node("normal_chat", streaming.stream_normal if streaming_reply else normal_chat_node)
    builder.add_node("simulation", streaming.stream_simulation if streaming_reply else simulation_node)
    # ToolNode：LangGraph 预置节点，执行上一条消息里的全部 tool_calls，
    # 并把结果包装成 ToolMessage 回填 State（工具抛异常也会转为错误消息，不炸图）
    builder.add_node(
        "ps_tools",
        ToolNode(
            PS_TOOLS,
            handle_tool_errors=tool_failure_message,
            wrap_tool_call=validate_tool_call,
            awrap_tool_call=validate_tool_call_async,
        ),
    )

    builder.add_edge(START, "intent")
    builder.add_conditional_edges("intent", route_by_intent, INTENT_TO_NODE)
    builder.add_conditional_edges(
        "problem_check",
        route_after_problem_check,
        {"problem_solving": "problem_solving", END: END},
    )
    builder.add_conditional_edges(
        "problem_solving",
        route_after_problem_solving,
        {"ps_tools": "ps_tools", END: END},
    )
    builder.add_edge("ps_tools", "problem_solving")  # 工具结果回填后回去继续生成
    for name in _TERMINAL_NODES:
        builder.add_edge(name, END)

    return builder.compile(checkpointer=None if streaming_reply else MemorySaver())


@lru_cache
def get_chat_graph():
    """进程级单例：FastAPI 应用与测试共用同一个编译后的图。

    编译只做一次；节点内部调用 get_llm() 是在执行时才解析的，
    所以测试可以通过 monkeypatch 替换模型客户端而不影响本单例。
    """
    return build_graph()


@lru_cache
def get_stream_graph():
    return build_graph(streaming_reply=True)
