"""离线验证 MCP 协议、个人记忆归属和知识缺口的写入条件。"""

import asyncio
import sys
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path
from unittest.mock import Mock

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.shared.memory import create_connected_server_and_client_session

from app.chat import store as chat_store
from app.core import db
from app.rag.web_search import WebSearchHit
from mcp_server import server


@asynccontextmanager
async def _client(user_id=None):
    """使用真实 MCP 协议交换消息，在本进程复用 pytest 的隔离补丁。"""
    async with create_connected_server_and_client_session(
        server.create_server(user_id=user_id), read_timeout_seconds=timedelta(seconds=3),
    ) as client:
        yield client


def test_stdio_child_registers_tools_and_refuses_unbound_memory():
    async def check():
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "mcp_server"],
            cwd=Path(__file__).resolve().parents[1],
        )
        async with stdio_client(params) as (reader, writer):
            async with ClientSession(reader, writer, read_timeout_seconds=timedelta(seconds=15)) as client:
                initialized = await client.initialize()
                assert initialized.serverInfo.name == "TalkMate"
                tools = {tool.name: tool for tool in (await client.list_tools()).tools}
                assert set(tools) == {
                    "query_communication_knowledge", "query_confirmed_memory", "record_knowledge_gap",
                }
                assert set(tools["query_confirmed_memory"].inputSchema["properties"]) == {"utterance"}
                denied = await client.call_tool("query_confirmed_memory", {"utterance": "如何开场"})
                assert denied.isError and "绑定用户" in denied.content[0].text

    asyncio.run(check())


def test_knowledge_tool_returns_relevant_hits_and_rejects_blank_topics(monkeypatch):
    hit = server.knowledge_store.SearchHit("opening", "开场", "沟通技巧", 0, "先打招呼。", 0.9)
    low = server.knowledge_store.SearchHit("others", "其他", None, 0, "其他内容。", 0.2)
    search = Mock(side_effect=[[hit, low], [low]])
    monkeypatch.setattr(server.knowledge_store, "search_knowledge", search)

    async def check():
        async with _client() as client:
            result = await client.call_tool("query_communication_knowledge", {"topic": "  开场  "})
            assert not result.isError
            assert result.structuredContent["status"] == "hit"
            assert [item["doc_id"] for item in result.structuredContent["hits"]] == ["opening"]
            search.assert_called_once_with("开场")

            result = await client.call_tool("query_communication_knowledge", {"topic": "别的主题"})
            assert result.structuredContent == {"status": "miss", "hits": []}
            invalid = await client.call_tool("query_communication_knowledge", {"topic": " "})
            assert invalid.isError
            assert search.call_count == 2

    asyncio.run(check())


@pytest.mark.parametrize("failure", ["knowledge", "web", "write", None])
def test_gap_tool_never_treats_a_service_failure_as_a_miss(
    failure, monkeypatch, fake_web_search, fake_gap_recorder,
):
    store = server.knowledge_store
    search = Mock(return_value=[])
    monkeypatch.setattr(store, "search_knowledge", search)
    if failure == "knowledge":
        search.side_effect = store.KnowledgeSearchError
    elif failure == "web":
        fake_web_search.side_effect = server.WebSearchUnavailable
    elif failure == "write":
        fake_gap_recorder.side_effect = store.KnowledgeGapStoreError

    async def check():
        async with _client() as client:
            result = await client.call_tool("record_knowledge_gap", {"topic": "  会议   开场  "})
            assert result.isError == (failure is not None)
            if not failure:
                assert result.structuredContent == {"result": "recorded"}

    asyncio.run(check())
    search.assert_called_once_with("会议 开场")
    if failure == "knowledge":
        fake_web_search.assert_not_called()
    else:
        fake_web_search.assert_called_once_with("会议 开场", raise_unavailable=True)
    if failure in {"knowledge", "web"}:
        fake_gap_recorder.assert_not_called()
    else:
        fake_gap_recorder.assert_called_once_with("会议 开场", source="web_fallback")


def test_gap_tool_skips_writing_when_either_source_hits(monkeypatch, fake_web_search, fake_gap_recorder):
    store = server.knowledge_store
    hit = store.SearchHit("opening", "开场", None, 0, "先打招呼。", 0.9)
    monkeypatch.setattr(store, "search_knowledge", Mock(side_effect=[[hit], []]))
    fake_web_search.return_value = [WebSearchHit("开场练习", "https://example.com", "练习方法")]

    async def check():
        async with _client() as client:
            for expected in ("knowledge_hit", "web_hit"):
                result = await client.call_tool("record_knowledge_gap", {"topic": "开场"})
                assert not result.isError
                assert result.structuredContent == {"result": expected}

    asyncio.run(check())
    fake_web_search.assert_called_once()
    fake_gap_recorder.assert_not_called()


def test_bound_memory_and_gap_round_trip(isolated_db, monkeypatch):
    memory = server.memory_store
    knowledge = server.knowledge_store
    for module in (memory, knowledge, chat_store):
        monkeypatch.setattr(module, "get_connection", isolated_db)
    monkeypatch.setattr(server, "save_knowledge_gap", knowledge.record_knowledge_gap)
    db.init_db()

    for user, thread, text, confirm in [
        ("owner", "first", "我的会议观察", True),
        ("owner", "second", "未确认观察", False),
        ("other", "third", "其他人的观察", True),
    ]:
        chat_store.append_turn(thread, user, 0, text, "收到。")
        candidate = memory.create_proposal(user, thread, 1, "会议", text)
        if confirm:
            memory.apply_review(
                user, candidate, status="confirmed", kind="observation", topic="会议",
                observation=text, action="confirm", reason=None,
            )

    async def check():
        async with _client(user_id="owner") as client:
            result = await client.call_tool("query_confirmed_memory", {"utterance": "会议"})
            assert result.structuredContent == {"result": ["我的会议观察"]}
            forged = await client.call_tool("query_confirmed_memory", {"utterance": "会议", "user_id": "other"})
            assert forged.isError or forged.structuredContent == result.structuredContent
            for expected in ("recorded", "duplicate"):
                gap = await client.call_tool("record_knowledge_gap", {"topic": "自定义公开主题"})
                assert gap.structuredContent == {"result": expected}

    asyncio.run(check())
    row, = knowledge.list_knowledge_gaps()
    assert (row.question, row.status) == ("自定义公开主题", "open")
