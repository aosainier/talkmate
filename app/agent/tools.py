"""TalkMate 的工具集 —— Function Calling 的程序侧实现（REQ-10 机制地基）。

核心机制（必须理解的分工）：
- @tool 装饰器把普通 Python 函数变成 LLM 可"请求调用"的工具：
    函数名   = 工具名（模型据此选择工具）
    docstring = 工具说明（模型据此判断"什么时候该用"，所以要写给模型看）
    类型注解  = 参数 schema（模型据此填参数）
- 模型只能产出"调用请求"（工具名 + 参数），**真正的执行永远发生在 Python 侧**
  （由 LangGraph 的 ToolNode 执行），执行结果再回填给模型继续生成。
- 这条"请求 -> 程序执行 -> 结果回填"的循环，就是 Function Calling 的全部。

知识查询从本机向量库取候选并做相关性筛选，给模型返回带出处的片段。
"""

import logging
from datetime import datetime

from langchain_core.messages import AnyMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.prebuilt import ToolRuntime
from pydantic import TypeAdapter, ValidationError

from app.agent import mcp_client
from app.rag.public_cases import PublicCaseUnavailable, search_public_cases
from app.rag.store import (
    MIN_KNOWLEDGE_SCORE,
    KnowledgeGapStoreError,
    KnowledgeSearchError,
    SearchHit,
    record_knowledge_gap,
    search_knowledge,
)
from app.rag.web_search import WebSearchUnavailable, search_web

logger = logging.getLogger(__name__)
_SEARCH_HITS = TypeAdapter(list[SearchHit])


def _search_relevant_knowledge(topic: str) -> list[SearchHit]:
    """使用配置的工具调用方式，保持现有的相关性与业务错误语义。"""
    if mcp_client.mcp_enabled() and len(topic) <= 400 and "\x00" not in topic:
        try:
            result = mcp_client.call_tool("query_communication_knowledge", {"topic": topic})
            hits = _SEARCH_HITS.validate_python(result.get("hits"))
            if result.get("status") != ("hit" if hits else "miss"):
                raise mcp_client.McpUnavailable("MCP 知识检索状态与片段不一致。")
            return hits
        except mcp_client.McpToolRejected as exc:
            raise KnowledgeSearchError("MCP 知识检索暂不可用。") from exc
        except (mcp_client.McpUnavailable, ValidationError):
            logger.warning("MCP 知识检索连接或结果不可用，改用进程内检索。")
    return [hit for hit in search_knowledge(topic) if hit.score >= MIN_KNOWLEDGE_SCORE]


def _record_verified_gap(query: str) -> None:
    """只在工作流已获得双未命中后调用，传输故障时复用原有幂等写入。"""
    if mcp_client.mcp_enabled() and len(query) <= 400 and "\x00" not in query:
        try:
            result = mcp_client.call_tool("record_knowledge_gap", {"topic": query})
            if result.get("result") not in ("recorded", "duplicate", "knowledge_hit", "web_hit"):
                raise mcp_client.McpUnavailable("MCP 缺口记录状态无效。")
            return
        except mcp_client.McpToolRejected as exc:
            raise KnowledgeGapStoreError("MCP 缺口记录暂不可用。") from exc
        except mcp_client.McpUnavailable:
            logger.warning("MCP 缺口记录连接或结果不可用，改用进程内写入。")
    record_knowledge_gap(query, source="web_fallback")


@tool(response_format="content_and_artifact")
def query_communication_knowledge(topic: str) -> tuple[str, dict[str, str | list[str]]]:
    """查询内置沟通知识库，返回与主题相关的沟通知识条目。

    topic 传简短中文关键词，例如：冷场、开场、接话、表达好感、情绪回应。
    若没有匹配条目，会明确告知"暂无相关条目"。
    """
    if not topic or not topic.strip():
        return "未提供主题，无法查询知识库。", {"status": "invalid"}

    cleaned = topic.strip()
    try:
        hits = _search_relevant_knowledge(cleaned)
    except KnowledgeSearchError as exc:
        logger.warning("沟通知识检索失败", extra={"error_type": type(exc).__name__})
        return "沟通知识库暂不可用。", {"status": "unavailable", "query": cleaned}

    artifact: dict[str, str | list[str]] = {"status": "hit"} if hits else {"status": "miss", "query": cleaned}
    try:
        case_hints = search_public_cases(cleaned)
    except PublicCaseUnavailable:
        logger.warning("公共案例检索暂不可用，继续使用本轮知识检索结果。")
    else:
        if case_hints:
            artifact["public_case_hints"] = case_hints
    if not hits:
        return f"知识库中暂无『{cleaned}』相关条目。", artifact
    content = "\n\n".join(f"来源：《{hit.title}》\n{hit.content}" for hit in hits)
    return content, artifact


def web_fallback_request(messages: list[AnyMessage]) -> tuple[str, str] | None:
    """从本轮工具记录确定待搜索的主题及内部检索状态。"""
    fallback = None
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            break
        if not isinstance(message, ToolMessage) or not isinstance(message.artifact, dict):
            continue
        status = message.artifact.get("status")
        if message.name == "search_web_resources" and status in {"hit", "miss", "unavailable"}:
            return None
        if message.name == "query_communication_knowledge":
            if status == "hit":
                return None
            query = message.artifact.get("query")
            if fallback is None and status in {"miss", "unavailable"} and isinstance(query, str):
                fallback = (query, status)
    return fallback


@tool(response_format="content_and_artifact")
def search_web_resources(query: str, runtime: ToolRuntime) -> tuple[str, dict[str, str]]:
    """内部沟通知识不足时，搜索公开资料，返回可引用的标题、链接和摘要。"""
    query = query.strip()
    request = web_fallback_request(runtime.state["messages"])
    if request is None or query != request[0]:
        return "请先查本轮沟通知识库，公开搜索只用于同一主题的查询兜底。", {"status": "blocked"}

    try:
        hits = search_web(query, raise_unavailable=True)
    except WebSearchUnavailable:
        return "公开资料搜索暂不可用。", {"status": "unavailable"}
    if not hits:
        if request[1] == "miss":
            try:
                _record_verified_gap(query)
            except KnowledgeGapStoreError as exc:
                logger.warning("知识缺口记录失败", extra={"error_type": type(exc).__name__})
        return "公开搜索暂无可引用的相关结果。", {"status": "miss"}

    content = "\n\n".join(f"标题：{hit.title}\n来源：{hit.url}\n摘要：{hit.summary}" for hit in hits)
    return content, {"status": "hit"}


@tool
def get_current_time() -> str:
    """获取当前的日期、时间和星期几。"""
    now = datetime.now()
    weekdays = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]
    return f"现在是 {now:%Y-%m-%d %H:%M}，{weekdays[now.weekday()]}。"


# 问题解决工作流可用的工具集合（bind_tools 时传入）
PS_TOOLS = [query_communication_knowledge, search_web_resources, get_current_time]
