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

import json
import logging
from contextvars import ContextVar
from datetime import datetime

from langchain_core.messages import AnyMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.prebuilt import ToolRuntime
from langgraph.prebuilt.tool_node import ToolCallRequest
from pydantic import TypeAdapter, ValidationError

from app.agent import mcp_client
from app.rag.public_cases import PublicCaseUnavailable, search_public_cases
from app.rag.query_rewrite import rewrite_query
from app.rag.store import (
    MIN_KNOWLEDGE_SCORE,
    KnowledgeGapStoreError,
    KnowledgeSearchError,
    SearchHit,
    build_citations,
    record_knowledge_gap,
    search_knowledge,
)
from app.rag.web_search import WebSearchUnavailable, search_web

logger = logging.getLogger(__name__)
_SEARCH_HITS = TypeAdapter(list[SearchHit])
_TOOL_CALL_MESSAGES: ContextVar[list[AnyMessage] | None] = ContextVar(
    "talkmate_tool_call_messages", default=None
)
_MAX_TOPIC_LENGTH = 400
_TOOL_ARGUMENTS = {
    "query_communication_knowledge": {"topic"},
    "search_web_resources": {"query"},
    "get_current_time": set(),
}


def _clean_topic(value: str) -> str | None:
    """工具接收有长度限制的单行主题词。"""
    if len(value) > _MAX_TOPIC_LENGTH or not value.isprintable():
        return None
    return value.strip() or None


def _state_messages(request: ToolCallRequest) -> list[AnyMessage] | None:
    state = getattr(request, "state", None)
    if isinstance(state, dict):
        msgs = state.get("messages")
        if isinstance(msgs, list):
            return msgs
    return None


def validate_tool_call(request: ToolCallRequest, execute):
    """按工具名和参数白名单执行，拒绝信息只反馈给模型继续生成。"""
    call = request.tool_call
    expected = _TOOL_ARGUMENTS.get(call["name"])
    arguments = call["args"]
    if expected is not None and arguments.keys() == expected and all(
        isinstance(value, str) and _clean_topic(value) is not None for value in arguments.values()
    ):
        token = _TOOL_CALL_MESSAGES.set(_state_messages(request))
        try:
            return execute(request)
        finally:
            _TOOL_CALL_MESSAGES.reset(token)
    return ToolMessage(
        content="工具或参数不符合本轮调用要求。请使用已声明的工具及其指定参数。",
        name=call["name"], tool_call_id=call["id"], status="error",
    )


async def validate_tool_call_async(request: ToolCallRequest, execute):
    call = request.tool_call
    expected = _TOOL_ARGUMENTS.get(call["name"])
    arguments = call["args"]
    if not (
        expected is not None and arguments.keys() == expected and all(
            isinstance(value, str) and _clean_topic(value) is not None for value in arguments.values()
        )
    ):
        return ToolMessage(
            content="工具或参数不符合本轮调用要求。请使用已声明的工具及其指定参数。",
            name=call["name"], tool_call_id=call["id"], status="error",
        )
    token = _TOOL_CALL_MESSAGES.set(_state_messages(request))
    try:
        return await execute(request)
    finally:
        _TOOL_CALL_MESSAGES.reset(token)


def tool_failure_message(error: Exception) -> str:
    """只把通用故障信息送回模型，诊断日志保留异常类型。"""
    logger.warning("工具执行失败", extra={"error_type": type(error).__name__})
    return "工具暂不可用，请根据现有信息继续。"


def _search_relevant_knowledge(topic: str) -> list[SearchHit]:
    """使用配置的工具调用方式，保持现有的相关性与业务错误语义。"""
    if mcp_client.mcp_enabled():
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
    if mcp_client.mcp_enabled():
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
def query_communication_knowledge(topic: str) -> tuple[str, dict]:
    """查询内置沟通知识库，返回与主题相关的沟通知识条目。

    topic 传简短中文关键词，例如：冷场、开场、接话、表达好感、情绪回应。
    若没有匹配条目，会明确告知"暂无相关条目"。
    """
    cleaned = _clean_topic(topic)
    if cleaned is None:
        return "请提供简短的单行主题。", {"status": "invalid"}

    effective_query = rewrite_query(cleaned, _TOOL_CALL_MESSAGES.get()) or cleaned
    try:
        hits = _search_relevant_knowledge(effective_query)
    except KnowledgeSearchError as exc:
        logger.warning("沟通知识检索失败", extra={"error_type": type(exc).__name__})
        return "沟通知识库暂不可用。", {"status": "unavailable", "query": effective_query}

    if hits:
        artifact: dict = {
            "status": "hit",
            "citations": build_citations(hits),
        }
        if effective_query != cleaned:
            artifact["rewritten_query"] = effective_query
    else:
        artifact = {"status": "miss", "query": effective_query}
        if effective_query != cleaned:
            artifact["rewritten_query"] = effective_query

    try:
        case_hints = search_public_cases(effective_query)
    except PublicCaseUnavailable:
        logger.warning("公共案例检索暂不可用，继续使用本轮知识检索结果。")
        case_hints = []
    if hits:
        content = "\n\n".join(f"来源：《{hit.title}》\n{hit.context}" for hit in hits)
    else:
        content = f"知识库中暂无『{effective_query}』相关条目。"
    if case_hints:
        artifact["public_case_hints"] = case_hints
        content += "\n\n通用沟通思路（备用参考）\n" + json.dumps(case_hints, ensure_ascii=False)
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
    query = _clean_topic(query)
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


# 网页补查由工作流在知识检索之后发起。
MODEL_TOOLS = [query_communication_knowledge, get_current_time]
PS_TOOLS = [*MODEL_TOOLS, search_web_resources]
