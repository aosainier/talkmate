"""离线执行聊天图，以 HTTP 模拟端实际收到的最终请求核对知识证据。"""

import asyncio
import json
import socket

import httpx
from langchain_core.messages import ToolMessage
from langchain_openai import ChatOpenAI
from test_eval_offline_integration import mock_completion

from app.rag.store import SearchHit
from scripts import eval_chat


def _run(monkeypatch, hits):
    requests = []

    def capture(request):
        requests.append(json.loads(request.content))
        return mock_completion(request)

    def no_network(*args):
        raise AssertionError("离线证据测试禁止连接网络或数据库")

    transport = httpx.MockTransport(capture)

    async def exercise():
        # Windows 的 asyncio 在创建事件循环时需要一对本地唤醒套接字。
        monkeypatch.setattr(socket.socket, "connect", no_network)
        async with httpx.AsyncClient(transport=transport) as async_client:
            with httpx.Client(transport=transport) as client:
                model = ChatOpenAI(model="fixture", api_key="dummy", base_url="https://offline.invalid/v1",
                                   http_client=client, http_async_client=async_client, max_retries=0)
                monkeypatch.setattr(eval_chat, "get_llm", lambda: model)
                sample = {"user_query": "项目延期应该怎样跟同事沟通？", "history": []}
                return await eval_chat.evaluate_chat(sample, lambda topic: hits)

    turn = asyncio.run(exercise())
    assert turn["answer"] == "模拟回复。"
    assert turn["llm_calls"] == len(requests)
    assert turn["total_tokens"] == len(requests) * 15
    final, = [request for request in requests if request.get("stream")]
    return turn, [msg for msg in final["messages"] if msg["role"] == "tool"]


def test_evidence_matches_final_request_after_score_filter_and_parent_expansion(monkeypatch):
    parent = "完整父块。" * 100 + "不应被引用摘要截断的末尾。"
    turn, sent = _run(monkeypatch, [
        SearchHit("doc-a", "沟通", None, 0, "子块", 0.90, parent_content=parent),
        SearchHit("doc-b", "延期", None, 1, "阈值边界", 0.60),
        SearchHit("doc-c", "隐藏", None, 2, "低分结果", 0.59),
    ])
    tool, = sent
    assert tool["content"] == f"来源：《沟通》\n{parent}\n\n来源：《延期》\n阈值边界"
    assert turn["citation_doc_ids"] == ["doc-a", "doc-b"]
    assert turn["evidence"] == [tool["content"]]
    assert turn["evidence_sources"] == [{"tool_call_id": tool["tool_call_id"], "doc_ids": ["doc-a", "doc-b"]}]


def test_evidence_uses_model_input_instead_of_graph_state(monkeypatch):
    original = eval_chat.nodes.problem_messages

    def shorten(state, strategy):
        return [msg.model_copy(update={"content": msg.content[:12]}) if isinstance(msg, ToolMessage) else msg
                for msg in original(state, strategy)]

    monkeypatch.setattr(eval_chat.nodes, "problem_messages", shorten)
    turn, sent = _run(monkeypatch, [SearchHit("doc", "示例", None, 0, "可见部分。后半段仅存在于图状态", 0.8)])
    tool, = sent
    assert "后半段" not in tool["content"]
    assert turn["evidence"] == [tool["content"]]
    assert turn["evidence_sources"] == [{"tool_call_id": "offline-tool", "doc_ids": ["doc"]}]


def test_miss_and_unavailable_web_fallback_are_not_evidence(monkeypatch):
    turn, sent = _run(monkeypatch, [])
    assert turn["tool_calls"] == ["query_communication_knowledge", "search_web_resources"]
    assert len(sent) == 2
    assert turn["citation_doc_ids"] == []
    assert turn["evidence"] == []
    assert turn["evidence_sources"] == []
