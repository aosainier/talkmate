"""运行隔离的生产聊天流图，采集路由、引用、延迟与模型用量。"""

from collections.abc import Callable
from contextlib import ExitStack, aclosing
from functools import lru_cache
from threading import Lock
from time import perf_counter
from unittest.mock import patch

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.agent import analysis, coaching, intent, judgments, nodes, review, scoring, simulation, tools
from app.agent.graph import get_stream_graph
from app.agent.streaming import visible_text
from app.api.chat import _extract_turn_citations, _graph_input
from app.chat import CHAT_CONTEXT_LIMIT
from app.core.config import get_settings
from app.core.llm import _token_counts, get_llm
from app.rag import query_rewrite
from app.rag.store import SearchHit
from app.rag.web_search import WebSearchUnavailable


_MODEL_MODULES = (analysis, coaching, intent, judgments, nodes, review, scoring, simulation, query_rewrite)
_RUN_LOCK = Lock()
_TOKEN_FIELDS = ("input_tokens", "output_tokens", "total_tokens")


def _knowledge_evidence(messages) -> list[tuple[str, dict]]:
    """以本轮模型输入为准。引用摘要可能截断，不能据此还原工具正文。"""
    evidence = []
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            break
        if not isinstance(message, ToolMessage) or message.name != "query_communication_knowledge":
            continue
        artifact = message.artifact
        if message.status == "error" or not isinstance(artifact, dict) or artifact.get("status") != "hit":
            continue
        text = visible_text(message)
        if not text.strip():
            continue
        doc_ids = dict.fromkeys(
            citation["doc_id"] for citation in artifact.get("citations", [])
            if isinstance(citation, dict) and citation.get("doc_id")
        )
        evidence.append((text, {"tool_call_id": message.tool_call_id, "doc_ids": list(doc_ids)}))
    return evidence[::-1]


class UsageCapture(BaseCallbackHandler):
    """按实际模型调用收集供应商用量，缺失或中断时保留空值。"""

    run_inline = True

    def __init__(self):
        self._lock = Lock()
        self._calls = {}
        self._evidence = []

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        with self._lock:
            self._calls[run_id] = dict.fromkeys(_TOKEN_FIELDS)
            # 串行单轮图最终生成后直接结束。每次替换，避免混入规划或改写阶段的输入。
            self._evidence = _knowledge_evidence(messages[0]) if len(messages) == 1 else []

    def on_llm_end(self, response, *, run_id, **kwargs):
        counts = _token_counts(response)
        if counts["total_tokens"] is None and all(
            type(counts[key]) is int for key in ("input_tokens", "output_tokens")
        ):
            counts["total_tokens"] = counts["input_tokens"] + counts["output_tokens"]
        with self._lock:
            self._calls[run_id] = counts

    def summary(self) -> dict:
        with self._lock:
            calls = list(self._calls.values())
            evidence = self._evidence
        result = {
            "llm_calls": len(calls),
            "evidence": [text for text, _ in evidence],
            "evidence_sources": [source for _, source in evidence],
        }
        for key in _TOKEN_FIELDS:
            values = [call[key] for call in calls]
            result[key] = sum(values) if all(type(value) is int and value >= 0 for value in values) else None
        return result


def _disable_web_search(*args, **kwargs):
    """保留降级工具链路，固定离线网页来源以隔离检索对照。"""
    raise WebSearchUnavailable("评测仅使用内置知识库")


def _input(sample: dict) -> dict:
    message_type = {"user": HumanMessage, "assistant": AIMessage}
    history = [
        message_type[turn["role"]](content=turn["content"])
        for turn in sample["history"][-(CHAT_CONTEXT_LIMIT - 1):]
    ]
    messages = [*history, HumanMessage(content=sample["user_query"])]
    return _graph_input(messages, [], None, [], None, [])


async def evaluate_chat(
    sample: dict, search: Callable[[str], list[SearchHit]], *, rewrite: bool = False,
) -> dict:
    """测量一轮流图，可注入任意检索组。调用方应在独立评测进程中串行执行。"""
    if not _RUN_LOCK.acquire(blocking=False):
        raise RuntimeError("聊天流图评测需串行执行")
    try:
        return await _evaluate_chat(sample, search, rewrite=rewrite)
    finally:
        _RUN_LOCK.release()


async def _evaluate_chat(sample, search, *, rewrite):
    graph = get_stream_graph()
    inputs = _input(sample)
    usage = UsageCapture()
    retrieval_queries = []
    rewrite_settings = get_settings().model_copy(update={"rag_query_rewrite_enabled": rewrite})

    @lru_cache(maxsize=1)
    def instrumented_model():
        # 共享生产客户端的连接池，复制配置以免修改原实例的 callbacks。
        model = get_llm()
        return model.model_copy(update={
            "callbacks": [*(model.callbacks or []), usage],
            "stream_usage": True,
        })

    def tracked_search(topic: str) -> list[SearchHit]:
        retrieval_queries.append(topic)
        return search(topic)

    with ExitStack() as patches:
        for module in _MODEL_MODULES:
            patches.enter_context(patch.object(module, "get_llm", instrumented_model))
        patches.enter_context(patch.object(query_rewrite, "get_settings", lambda: rewrite_settings))
        patches.enter_context(patch.object(tools.mcp_client, "mcp_enabled", lambda: False))
        patches.enter_context(patch.object(tools, "search_knowledge", tracked_search))
        patches.enter_context(patch.object(tools, "search_public_cases", lambda topic: []))
        patches.enter_context(patch.object(tools, "search_web", _disable_web_search))

        started = perf_counter()
        first_visible = None
        result = None
        emitted = []
        async with aclosing(graph.astream(inputs, stream_mode=["values", "custom"])) as updates:
            async for kind, update in updates:
                if kind == "values":
                    result = update
                else:
                    emitted.append(update)
                    if first_visible is None and update.strip():
                        first_visible = perf_counter()
        finished = perf_counter()

    last = result["messages"][-1] if result else None
    if not isinstance(last, AIMessage) or last.tool_calls:
        raise RuntimeError("聊天图未生成可见的助手回复")
    answer = visible_text(last)
    if not answer.strip() or (emitted and "".join(emitted) != answer):
        raise RuntimeError("聊天图未生成有效且一致的流式回复")

    tool_messages = [
        message for message in result["messages"][len(inputs["messages"]):]
        if isinstance(message, ToolMessage)
    ]
    citations = _extract_turn_citations(result["messages"])
    return {
        "intent": result.get("intent"),
        "next_action": result.get("next_action"),
        "answer": answer,
        "citation_doc_ids": list(dict.fromkeys(item["doc_id"] for item in citations if item["doc_id"])),
        "tool_calls": [message.name for message in tool_messages],
        "tool_errors": [
            message.name for message in tool_messages
            if message.status == "error"
            or (
                message.name == "query_communication_knowledge"
                and isinstance(message.artifact, dict)
                and message.artifact.get("status") in {"invalid", "unavailable"}
            )
        ],
        "retrieval_queries": retrieval_queries,
        "ttft_ms": ((first_visible if first_visible is not None else finished) - started) * 1000,
        "latency_ms": (finished - started) * 1000,
        **usage.summary(),
    }
