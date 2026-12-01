"""对照验证聊天工具的本地和 MCP 路径，外部模型与搜索均使用离线替身。"""

from contextlib import asynccontextmanager
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from mcp.shared.memory import create_connected_server_and_client_session
from psycopg.conninfo import make_conninfo

from app.agent import mcp_client
from app.agent.intent import INTENT_PROBLEM_SOLVING, IntentResult
from app.agent.mcp_client import mcp_enabled
from app.api import chat as chat_api
from app.chat import store as chat_store
from app.core import db
from app.core.config import Settings
from app.main import app
from app.memory import store as memory_store
from app.rag import store as knowledge_store
from app.rag.web_search import WebSearchHit
from mcp_server.server import create_server


def test_mcp_subprocess_can_receive_compose_postgres_password(monkeypatch):
    monkeypatch.setenv("PGPASSWORD", "synthetic-postgres-password")
    monkeypatch.setenv("UNRELATED_PRIVATE_ENV", "synthetic-unrelated-value")
    launch = Mock(side_effect=OSError("模拟子进程不可用。"))
    monkeypatch.setattr(mcp_client, "stdio_client", launch)

    with pytest.raises(mcp_client.McpUnavailable):
        mcp_client.call_tool("query_confirmed_memory", {"utterance": "安排会议"}, user_id="owner")

    passed_env = launch.call_args.args[0].env
    assert passed_env["PGPASSWORD"] == "synthetic-postgres-password"
    assert "UNRELATED_PRIVATE_ENV" not in passed_env


@pytest.mark.parametrize("lookup_outcome", ["hit", "miss", "web_hit", "unavailable", "transport_error"])
def test_graph_tool_results_match_in_both_modes(
    lookup_outcome, make_graph, monkeypatch, fake_gap_recorder, fake_web_search,
):
    hit = knowledge_store.SearchHit("opening", "开场", None, 0, "先打招呼。", 0.9)
    search = Mock(return_value=[hit] if lookup_outcome in {"hit", "transport_error"} else [])
    if lookup_outcome == "unavailable":
        search.side_effect = knowledge_store.KnowledgeSearchError
    if lookup_outcome == "web_hit":
        fake_web_search.return_value = [WebSearchHit("开场练习", "https://example.org/opening", "练习方法")]
    monkeypatch.setattr("app.agent.tools.search_knowledge", search)
    monkeypatch.setattr(knowledge_store, "search_knowledge", search)
    sessions = []

    @asynccontextmanager
    async def connect(user_id):
        sessions.append(user_id)
        if lookup_outcome == "transport_error":
            raise OSError("模拟子进程不可用。")
        async with create_connected_server_and_client_session(create_server()) as client:
            yield client

    monkeypatch.setattr(mcp_client, "_open_session", connect)
    # 这里恢复真实开关，验证 Settings 的默认值可以避开 stdio 子进程。
    monkeypatch.setattr(mcp_client, "mcp_enabled", mcp_enabled)
    monkeypatch.delenv("TOOL_BACKEND", raising=False)

    def run(mode):
        settings = Settings(_env_file=None)
        if mode == "mcp":
            settings = settings.model_copy(update={"tool_backend": "mcp"})
        monkeypatch.setattr(mcp_client, "get_settings", lambda: settings)
        graph, _ = make_graph(
            structured={IntentResult: IntentResult(
                intent=INTENT_PROBLEM_SOLVING, confidence=0.95, reason="测试",
            )},
            replies=[
                AIMessage(content="", tool_calls=[{
                    "name": "query_communication_knowledge", "args": {"topic": "开场"}, "id": "lookup",
                }]),
                AIMessage(content="这是最终回复。"),
            ],
        )
        result = graph.invoke(
            {"messages": [HumanMessage(content="怎么开场？")]},
            {"configurable": {"thread_id": mode}},
        )
        assert result["messages"][-1].content == "这是最终回复。"
        return [(m.name, m.content, m.artifact) for m in result["messages"] if isinstance(m, ToolMessage)]

    local = run("internal")
    assert not sessions
    assert fake_gap_recorder.call_count == (1 if lookup_outcome == "miss" else 0)
    assert fake_web_search.call_count == (1 if lookup_outcome in {"miss", "web_hit", "unavailable"} else 0)
    fake_gap_recorder.reset_mock()
    fake_web_search.reset_mock()

    remote = run("mcp")
    assert remote == local
    assert sessions == ([None, None] if lookup_outcome == "miss" else [None])
    assert fake_gap_recorder.call_count == (1 if lookup_outcome == "miss" else 0)
    if lookup_outcome == "miss":
        assert fake_web_search.call_count == 2
        fake_gap_recorder.assert_called_once_with("开场", source="web_fallback")
    if lookup_outcome == "web_hit":
        fake_web_search.assert_called_once_with("开场", raise_unavailable=True)
        assert "https://example.org/opening" in remote[-1][1]
    if lookup_outcome == "unavailable":
        assert remote[0][2] == {"status": "unavailable", "query": "开场"}


def test_mcp_stdio_memory_matches_local_chat_and_keeps_owner_scope(fresh_schema_db, monkeypatch, make_fake_llm):
    for module in (memory_store, chat_store):
        monkeypatch.setattr(module, "get_connection", fresh_schema_db)
    db.init_db()
    with fresh_schema_db() as connection:
        schema = connection.execute("SELECT current_schema()").fetchone()[0]
    connection_string = db.get_settings().database_url.get_secret_value()
    monkeypatch.setenv("DATABASE_URL", make_conninfo(connection_string, options=f"-c search_path={schema}"))
    for owner in ("local-owner", "other-owner"):
        chat_store.append_turn(owner, owner, 0, "会议前会列大纲。", "收到。")
        record = memory_store.create_proposal(owner, owner, 1, "会议", f"{owner} 的个人观察")
        memory_store.apply_review(
            owner, record, status="confirmed", kind="observation",
            topic=record.topic, observation=record.observation, action="confirm", reason=None,
        )

    fake = make_fake_llm(reply="收到。")
    body = {"user_id": "local-owner", "message": "我要开会议。"}
    with TestClient(app) as client:
        assert client.post("/api/chat", json=dict(body, thread_id="local-chat")).status_code == 200
        local_prompt = fake.chat_inputs[-1][0].content
        assert "local-owner 的个人观察" in local_prompt and "other-owner" not in local_prompt

        monkeypatch.setattr(mcp_client, "mcp_enabled", lambda: True)
        local_query = Mock(side_effect=AssertionError("MCP 模式不应执行本地 Memory 查询"))
        monkeypatch.setattr(chat_api, "relevant_observations", local_query)
        assert client.post("/api/chat", json=dict(body, thread_id="mcp-chat")).status_code == 200
        assert fake.chat_inputs[-1][0].content == local_prompt
        assert client.post("/api/chat", json=dict(body, thread_id="other-owner")).status_code == 404
        local_query.assert_not_called()
