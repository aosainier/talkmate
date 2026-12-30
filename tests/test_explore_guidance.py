"""离线检查发送给模型的引导要求，不对模拟回复打分。"""

import asyncio
import json
from pathlib import Path
from unittest.mock import Mock

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage

from app.agent import nodes, streaming


def test_explore_requests_share_one_low_pressure_entry(monkeypatch):
    routes = json.loads((Path(__file__).parents[1] / "data/eval/routes.json").read_text("utf-8"))
    queries = [row["user_query"] for row in routes if row["expected_intent"] == "探索与引导"]
    assert queries
    model = Mock()
    model.invoke.return_value = AIMessage(content="模拟回复")
    streamed = []

    async def capture(messages):
        streamed.append(messages)
        yield AIMessageChunk(content="模拟回复")

    model.astream = capture
    monkeypatch.setattr(nodes, "get_llm", lambda: model)
    monkeypatch.setattr(streaming, "_reply_model", lambda **kwargs: model)
    for query in queries:
        state = {"messages": [HumanMessage(content=query)]}
        nodes.explore_guide_node(state)
        asyncio.run(streaming.stream_explore(state, lambda _: None))
        messages = model.invoke.call_args.args[0]
        assert messages == streamed[-1]
        assert messages[1:] == state["messages"]
        prompt = messages[0].content
        assert "不预设" in prompt and "困扰" in prompt
        assert "一个词" in prompt and "一个入口" in prompt and "不再追问" in prompt


def test_explore_follows_user_context_without_changing_casual_chat(monkeypatch):
    model = Mock()
    monkeypatch.setattr(nodes, "get_llm", lambda: model)
    history = [HumanMessage(content="想聊聊新社团"), AIMessage(content="好啊。"),
               HumanMessage(content="排练时有个小细节，怎么说呢……")]
    nodes.explore_guide_node({"messages": history})
    messages = model.invoke.call_args.args[0]
    assert messages[1:] == history
    assert "已有线索" in messages[0].content
    nodes.normal_chat_node({"messages": history})
    assert model.invoke.call_args.args[0][0].content == nodes._NORMAL_PROMPT
