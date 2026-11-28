"""第一个 LangGraph 图的行为测试（离线、零 API 成本）。

第 4 步图已升级为意图路由结构，这些测试随之更新：
1. 图能编译，包含全部 6 个节点；
2. invoke 后回复被 add_messages 合并进 State（reducer 生效）；
3. 同一 thread_id 的两次 invoke 共享历史（checkpointer 生效）；
4. 不同 thread_id 互相隔离（会话隔离）。

注意：现在工作流节点发给 LLM 的消息以系统提示词开头，
所以"看到的历史"比第 3 步多一条 SystemMessage。
"""

from langchain_core.messages import HumanMessage

from app.agent.graph import build_graph
from app.agent.intent import INTENT_NORMAL, IntentResult


def test_graph_compiles_with_all_nodes():
    graph = build_graph()
    expected = {"intent", "chat_review", "problem_check", "problem_solving", "ps_tools",
                "explore_guide", "emotional_sharing", "normal_chat", "not_available"}
    # graph.nodes 还包含框架内部的 __start__ 伪节点，用子集断言
    assert expected.issubset(graph.nodes.keys())


def test_invoke_appends_reply(make_graph):
    graph, fake = make_graph()  # 默认意图：普通交流
    config = {"configurable": {"thread_id": "t1"}}

    result = graph.invoke(
        {"messages": [HumanMessage(content="你好")]}, config
    )

    # Human 提问 + AI 回复
    assert len(result["messages"]) == 2
    assert result["messages"][-1].content == "fake-reply"
    # 意图识别调用过一次结构化输出；工作流调用过一次聊天
    assert fake.structured_calls.get(IntentResult, 0) == 1
    assert len(fake.chat_inputs) == 1


def test_same_thread_remembers_history(make_graph):
    graph, fake = make_graph()
    config = {"configurable": {"thread_id": "t1"}}

    graph.invoke({"messages": [HumanMessage(content="第一句")]}, config)
    graph.invoke({"messages": [HumanMessage(content="第二句")]}, config)

    # 第二次回复时 LLM 看到：系统提示词 + Human + AI + Human = 4 条
    assert len(fake.chat_inputs[-1]) == 4
    assert fake.chat_inputs[-1][1].content == "第一句"
    assert fake.chat_inputs[-1][2].content == "fake-reply"


def test_different_threads_are_isolated(make_graph):
    graph, fake = make_graph()

    graph.invoke(
        {"messages": [HumanMessage(content="线程A的话")]},
        {"configurable": {"thread_id": "t1"}},
    )
    graph.invoke(
        {"messages": [HumanMessage(content="线程B的话")]},
        {"configurable": {"thread_id": "t2"}},
    )

    # t2 只看到：系统提示词 + 自己那 1 条 = 2 条，无 t1 痕迹
    assert len(fake.chat_inputs[-1]) == 2
    assert fake.chat_inputs[-1][1].content == "线程B的话"
