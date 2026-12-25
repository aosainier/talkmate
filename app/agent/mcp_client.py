"""通过本地 MCP 子进程调用远程工具，为同步的聊天工作流保留统一入口。"""

import asyncio
import os
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path
from typing import Literal

from langchain_core.messages import ToolMessage
from langchain_mcp_adapters.tools import load_mcp_tools
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from app.core.config import get_settings


ToolName = Literal["query_communication_knowledge", "query_confirmed_memory", "record_knowledge_gap"]
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_TOOL_ENV = {
    "DATABASE_URL", "PGPASSWORD", "EMBEDDING_MODEL", "TAVILY_API_KEY",
    "LLM_PROVIDER", "LLM_TIMEOUT_SECONDS", "LLM_USE_SYSTEM_PROXY",
    "DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL", "OPENAI_API_KEY", "OPENAI_BASE_URL",
    "RAG_RETRIEVAL_MODE", "RAG_RERANK_PROVIDER", "RAG_RERANK_MODEL",
    "RAG_RERANK_CACHE_DIR", "RAG_RERANK_LOCAL_FILES_ONLY",
    "RAG_RERANK_API_URL", "RAG_RERANK_API_KEY",
}


class McpUnavailable(RuntimeError):
    """子进程、传输或工具结果格式不可用，可回退到进程内调用。"""


class McpToolRejected(RuntimeError):
    """远程工具已运行并返回业务错误。"""


def mcp_enabled() -> bool:
    """仅在配置明确选择 MCP 时启动工具子进程。"""
    return get_settings().tool_backend == "mcp"


@asynccontextmanager
async def _open_session(user_id: str | None) -> AsyncIterator[ClientSession]:
    # 每次调用使用独立会话，个人记忆的用户归属只通过进程启动参数绑定。
    args = ["-m", "mcp_server"]
    if user_id is not None:
        args.append(f"--user-id={user_id}")
    params = StdioServerParameters(
        command=sys.executable,
        args=args,
        cwd=_PROJECT_ROOT,
        env={key: value for key, value in os.environ.items() if key.upper() in _TOOL_ENV},
    )
    timeout = timedelta(seconds=max(15, get_settings().llm_timeout_seconds + 10))
    async with stdio_client(params) as (reader, writer):
        async with ClientSession(reader, writer, read_timeout_seconds=timeout) as session:
            await session.initialize()
            yield session


async def _invoke_tool(name: ToolName, arguments: dict[str, str], user_id: str | None) -> ToolMessage:
    async with _open_session(user_id) as session:
        tools = await load_mcp_tools(session)
        tool = next((item for item in tools if item.name == name), None)
        if tool is None:
            raise McpUnavailable("MCP 服务缺少所需工具。")
        return await tool.ainvoke({
            "type": "tool_call", "id": "talkmate-mcp", "name": name, "args": arguments,
        })


def call_tool(name: ToolName, arguments: dict[str, str], *, user_id: str | None = None) -> dict:
    """通过 LangChain 适配器执行工具，读取结构化结果并统一异常类型。"""
    try:
        result = asyncio.run(_invoke_tool(name, arguments, user_id))
    except Exception as exc:
        raise McpUnavailable("MCP 工具连接失败。") from exc

    if not isinstance(result, ToolMessage):
        raise McpUnavailable("MCP 工具未返回有效消息。")
    if result.status == "error":
        raise McpToolRejected("MCP 工具报告执行失败。")
    artifact = result.artifact
    structured = artifact.get("structured_content") if isinstance(artifact, dict) else None
    if not isinstance(structured, dict):
        raise McpUnavailable("MCP 工具未返回结构化结果。")
    return structured
