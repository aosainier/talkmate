"""提供聊天和历史接口，以已提交的会话消息恢复多轮对话。"""

import inspect
import json
import logging
from collections import OrderedDict
from contextlib import aclosing, contextmanager
from dataclasses import dataclass
from hashlib import sha256
from threading import Lock
from time import monotonic
from typing import Annotated
from uuid import UUID, uuid4

import anyio
from fastapi import APIRouter, HTTPException, Path, Query, Response
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.types import Receive, Scope, Send

from app.agent import mcp_client
from app.agent.graph import get_chat_graph, get_stream_graph
from app.agent.streaming import reword_reply, visible_text
from app.api.auth import RequiredAccount
from app.core.config import get_settings
from app.core.db import connection_scope
from app.core.observability import exception_metadata
from app.agent.intent import INTENT_CHAT_ANALYSIS
from app.agent.memory import extract_observation
from app.chat import ARCHIVE_PAGE_SIZE, CHAT_CONTEXT_LIMIT
from app.chat.store import (
    ChatStorageUnavailable,
    SessionChanged,
    SessionNotFound,
    SessionSummary,
    append_turn,
    finish_simulation,
    list_analyses,
    list_reviews,
    list_scores,
    list_sessions,
    list_simulations,
    load_active_simulation,
    load_growth_timeline,
    load_score_digest,
    read_history,
    soft_delete_session,
    store_analysis,
    store_review,
    store_score,
    store_simulation,
    stream_turn,
    update_simulation_mode,
)
from app.memory.store import (
    MemoryConflict,
    MemoryNotFound,
    MemoryStorageUnavailable,
    create_proposal,
    find_proposal,
    relevant_observations,
)

router = APIRouter(prefix="/api", tags=["chat"])
logger = logging.getLogger(__name__)
_POSTGRES_TEXT = r"^[^\x00]+$"
ArchiveLimit = Annotated[int, Query(ge=1, le=100, description="每页条数")]
ArchiveOffset = Annotated[int, Query(ge=0, le=2**63 - 1, description="跳过的记录数")]

# 外部材料只在进程内按会话和归属暂存，超时或超量时清理。
_ANALYSIS_MATERIAL_TTL_SECONDS = 30 * 60
_ANALYSIS_MATERIAL_LIMIT = 1000
_AnalysisKey = tuple[str, str]
_AnalysisMaterial = tuple[float, str]
_PENDING_ANALYSIS_MATERIAL: dict[_AnalysisKey, _AnalysisMaterial] = {}
_ANALYSIS_MATERIAL_LOCK = Lock()

# 聊天与流式接口按用户执行滑动窗口限流，防止模型与搜索额度被滥用。
_CHAT_RATE_LIMIT_CAPACITY = 4096
_chat_attempts: OrderedDict[str, tuple[float, int]] = OrderedDict()
_chat_attempt_lock = Lock()


def _enforce_chat_rate_limit(user_id: str) -> None:
    """按用户 ID 校验聊天调用频率；max_requests <= 0 时跳过。"""
    settings = get_settings()
    window = settings.chat_rate_limit_window_seconds
    max_requests = settings.chat_rate_limit_max_requests
    if max_requests <= 0 or window <= 0:
        return
    now = monotonic()
    with _chat_attempt_lock:
        started, count = _chat_attempts.get(user_id, (now, 0))
        if now - started >= window:
            started, count = now, 0
        if count >= max_requests:
            raise HTTPException(status_code=429, detail="请求过于频繁，请稍后再试")
        _chat_attempts[user_id] = (started, count + 1)
        _chat_attempts.move_to_end(user_id)
        if len(_chat_attempts) > _CHAT_RATE_LIMIT_CAPACITY:
            _chat_attempts.popitem(last=False)


def _take_analysis_material(key: _AnalysisKey) -> _AnalysisMaterial | None:
    """取走本轮材料，防止并发请求重复消费，并忽略已过期内容。"""
    with _ANALYSIS_MATERIAL_LOCK:
        entry = _PENDING_ANALYSIS_MATERIAL.pop(key, None)
        if entry is not None and monotonic() - entry[0] < _ANALYSIS_MATERIAL_TTL_SECONDS:
            return entry
    return None


def _save_analysis_material(key: _AnalysisKey, entry: _AnalysisMaterial) -> None:
    """清理过期材料并保留最近的记录，恢复旧条目时沿用原始时间。"""
    with _ANALYSIS_MATERIAL_LOCK:
        cutoff = monotonic() - _ANALYSIS_MATERIAL_TTL_SECONDS
        expired = [item for item, (created, _) in _PENDING_ANALYSIS_MATERIAL.items() if created <= cutoff]
        for item in expired:
            del _PENDING_ANALYSIS_MATERIAL[item]
        current = _PENDING_ANALYSIS_MATERIAL.get(key)
        if entry[0] <= cutoff or (current is not None and current[0] >= entry[0]):
            return
        _PENDING_ANALYSIS_MATERIAL[key] = entry
        if len(_PENDING_ANALYSIS_MATERIAL) > _ANALYSIS_MATERIAL_LIMIT:
            oldest = min(_PENDING_ANALYSIS_MATERIAL, key=lambda item: _PENDING_ANALYSIS_MATERIAL[item][0])
            del _PENDING_ANALYSIS_MATERIAL[oldest]


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000, pattern=_POSTGRES_TEXT, description="用户消息")
    thread_id: str = Field(
        min_length=1,
        max_length=128,
        pattern=_POSTGRES_TEXT,
        description="会话ID（前端生成，如 UUID）；同一ID的多次请求共享上下文",
    )


class StreamChatRequest(ChatRequest):
    turn_id: UUID = Field(default_factory=uuid4, description="本轮请求和重新生成使用同一个标识")
    regenerate: bool = False


class CitationItem(BaseModel):
    parent_id: int | str
    doc_id: str
    title: str
    category: str | None = None
    section_heading: str | None = None
    snippet: str = ""
    score: float | None = None


class ChatResponse(BaseModel):
    reply: str
    thread_id: str
    intent: str | None = None  # 识别出的意图（调试/前端展示用）
    next_action: str | None = None  # 工作流内部决策（调试用）
    review: dict | None = None  # 聊天复盘（REQ-03），已存档时附带 id 与 created_at
    memory_candidate: dict | None = None  # 复盘后自动提取的待确认观察（REQ-08）
    analysis: dict | None = None  # 沟通表现分析（REQ-04），已存档时附带 id 与 created_at
    score: dict | None = None  # 沟通评分（REQ-05），已存档时附带 id 与 created_at
    simulation: dict | None = None  # 模拟练习事件（REQ-06：started/mode_switched/finished）
    citations: list[CitationItem] | None = None  # 本轮知识检索命中的父块引用溯源


class HistoryMessage(BaseModel):
    role: str  # "user" / "assistant"
    content: str
    citations: list[CitationItem] | None = None


class HistoryResponse(BaseModel):
    thread_id: str
    messages: list[HistoryMessage]
    regenerate_turn_id: UUID | None = None


def _as_text(content) -> str:
    """消息 content 兼容处理：正常是字符串，多模态时是分块列表。"""
    return content if isinstance(content, str) else str(content)


def _read_confirmed_memory(user_id: str, utterance: str) -> list[str]:
    """按本轮会话归属选择记忆工具，连接失败时使用原有查询。"""
    if mcp_client.mcp_enabled() and user_id.strip() and utterance.strip():
        try:
            payload = mcp_client.call_tool("query_confirmed_memory", {"utterance": utterance}, user_id=user_id)
            result = payload.get("result")
            if not isinstance(result, list) or any(not isinstance(item, str) for item in result):
                raise mcp_client.McpUnavailable("MCP 个人记忆结果无效。")
            return result
        except mcp_client.McpToolRejected as exc:
            raise MemoryStorageUnavailable from exc
        except mcp_client.McpUnavailable:
            logger.warning("MCP 个人记忆连接或结果不可用，改用进程内查询。")
    return relevant_observations(user_id, utterance)


@contextmanager
def _translate_storage_errors():
    """把会话数据层的可预期异常转为 HTTP 响应。"""
    try:
        yield
    except SessionNotFound as exc:
        raise HTTPException(status_code=404, detail="会话不存在") from exc
    except SessionChanged as exc:
        raise HTTPException(status_code=409, detail="会话已更新，请重发本轮消息") from exc
    except ChatStorageUnavailable as exc:
        raise HTTPException(status_code=503, detail="聊天记录暂时不可用，请稍后再试") from exc


def _prepare_chat(req: ChatRequest, user_id: str):
    # 读阶段共享一次池连接获取：历史/记忆/摘要/轨迹/进行中练习
    # 在 connection_scope 内复用同一条连接，数据库不可用时逐查询自行降级。
    observations = []
    score_history = []
    growth_records = []
    with _translate_storage_errors(), connection_scope():
        snapshot = read_history(req.thread_id, user_id)
        previous = None
        if isinstance(req, StreamChatRequest):
            previous = stream_turn(
                req.thread_id, user_id, snapshot.revision, req.turn_id, req.message,
                allow_protected=req.regenerate,
            )
            # Protected repeats only need the ownership check above, not re-loading memory or practice context.
            if previous is not None and not previous.replayable:
                return snapshot, previous, [], [], [], None, []
        try:
            observations = _read_confirmed_memory(user_id, req.message)
        except MemoryStorageUnavailable:
            logger.warning("本轮个人记忆读取失败。")
        try:
            score_history = load_score_digest(user_id)
        except ChatStorageUnavailable:
            # 摘要读取失败只影响本轮长期评分的可用性，不影响普通聊天
            logger.warning("本轮评分历史读取失败。")
        try:
            growth_records = load_growth_timeline(user_id)
        except ChatStorageUnavailable:
            # 成长记录读取失败只影响轨迹展示，不影响普通聊天
            logger.warning("本轮成长记录读取失败。")
        try:
            active_simulation = load_active_simulation(req.thread_id, user_id)
        except ChatStorageUnavailable:
            logger.warning("本轮模拟练习状态读取失败。")
            active_simulation = None
    history = snapshot.messages[:-2] if previous is not None else snapshot.messages
    messages = [
        HumanMessage(content=message.content) if message.role == "user" else AIMessage(content=message.content)
        for message in history[-(CHAT_CONTEXT_LIMIT - 1):]
    ]
    messages.append(HumanMessage(content=req.message))

    return snapshot, previous, messages, observations, score_history, active_simulation, growth_records


def _graph_input(messages, observations, pending_material, score_history, active_simulation, growth_records):
    return {
        "messages": messages,
        "confirmed_memory": observations,
        "analysis_prior_asked": pending_material is not None,
        "analysis_pending_material": pending_material[1] if pending_material else None,
        "score_history": score_history,
        "active_simulation": active_simulation,
        "growth_records": growth_records,
    }


@router.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, account: RequiredAccount) -> ChatResponse:
    """用已提交的聊天历史生成回复，随后保存完整的问答对。"""
    user_id = account.user_id
    _enforce_chat_rate_limit(user_id)
    snapshot, _, messages, observations, score_history, active_simulation, growth_records = _prepare_chat(
        req, user_id
    )
    graph = get_chat_graph()
    run_id = uuid4().hex
    config = {"configurable": {"thread_id": run_id}}
    material_key = (req.thread_id, user_id)
    pending_material = _take_analysis_material(material_key)
    try:
        result = graph.invoke(
            _graph_input(messages, observations, pending_material, score_history, active_simulation, growth_records),
            config,
        )
        last = result["messages"][-1]
        if not isinstance(last, AIMessage) or last.tool_calls:
            raise RuntimeError("图未生成可见的助手回复")
        reply = _as_text(last.content)
    except Exception as exc:
        # 返回固定的 502 文案，日志记录异常类型和发生位置。
        logger.error("聊天生成失败", extra=exception_metadata(exc))
        if pending_material is not None:
            _save_analysis_material(material_key, pending_material)
        raise HTTPException(
            status_code=502, detail="AI 服务暂时不可用，请稍后再试"
        ) from exc
    finally:
        # 临时检查点只供本轮图内工具循环使用；下轮从 PostgreSQL 恢复已提交消息。
        graph.checkpointer.delete_thread(run_id)

    return _finish_chat(req, user_id, snapshot, result, reply, pending_material)


def _may_rerun_graph(result: dict) -> bool:
    # Structured turns are reworded via a separate path that cannot write archives or practice state.
    return result.get("intent") != INTENT_CHAT_ANALYSIS and not any(
        result.get(key) is not None for key in ("review", "analysis", "score", "simulation")
    )


def _extract_turn_citations(messages: list) -> list[dict]:
    """从本轮图的 ToolMessage.artifact 提取最终命中的知识库父块引用，按排名去重。"""
    collected: list[dict] = []
    seen: set[tuple[str, str]] = set()
    turn_tool_batches: list[list[dict]] = []
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            break
        if (
            isinstance(msg, ToolMessage)
            and msg.name == "query_communication_knowledge"
            and isinstance(msg.artifact, dict)
        ):
            items = msg.artifact.get("citations")
            if isinstance(items, list) and items:
                turn_tool_batches.append(items)

    for batch in reversed(turn_tool_batches):
        for item in batch:
            if not isinstance(item, dict):
                continue
            doc_id = str(item.get("doc_id") or "")
            parent_id = item.get("parent_id")
            title = str(item.get("title") or "")
            if not title or parent_id is None:
                continue
            key = (doc_id, str(parent_id))
            if key in seen:
                continue
            seen.add(key)
            collected.append(item)
    return collected


def _finish_chat(req, user_id, snapshot, result, reply, pending_material, previous=None) -> ChatResponse:
    material_key = (req.thread_id, user_id)
    intent = result.get("intent")
    citations = _extract_turn_citations(result.get("messages") or [])
    # 聊天分析入口可能包含用户粘贴的外部对话，暂不写入普通会话记录。
    new_revision = snapshot.revision
    if intent != INTENT_CHAT_ANALYSIS:
        if pending_material is not None:
            _save_analysis_material(material_key, pending_material)
        with _translate_storage_errors():
            options: dict = {}
            if citations and "citations" in inspect.signature(append_turn).parameters:
                options["citations"] = citations
            if isinstance(req, StreamChatRequest):
                options.update({
                    "stream_turn_id": req.turn_id,
                    "stream_replaceable": _may_rerun_graph(result),
                    "replace_assistant_id": previous,
                })
            new_revision = append_turn(req.thread_id, user_id, snapshot.revision, req.message, reply, **options)
    elif result.get("next_action") == "analysis_need_background":
        # 追问背景：暂存当轮用户消息（可能含粘贴原文），供下一轮有限分析使用
        _save_analysis_material(material_key, (monotonic(), req.message))

    with _translate_storage_errors():
        review_payload = result.get("review")
        memory_candidate = None
        if review_payload is not None:
            review_payload = _archive_review(req, user_id, new_revision, review_payload)
            memory_candidate = _auto_extract_memory(
                req, user_id, new_revision, review_payload, snapshot.messages
            )

        analysis_payload = result.get("analysis")
        if analysis_payload is not None:
            analysis_payload = _archive_analysis(req, user_id, new_revision, analysis_payload)

        score_payload = result.get("score")
        if score_payload is not None:
            score_payload = _archive_score(req, user_id, new_revision, score_payload)

        simulation_payload = result.get("simulation")
        if simulation_payload is not None:
            simulation_payload = _persist_simulation_event(req, user_id, new_revision, simulation_payload)

    return ChatResponse(
        reply=reply,
        thread_id=req.thread_id,
        intent=intent,
        next_action=result.get("next_action"),
        review=review_payload,
        memory_candidate=memory_candidate,
        analysis=analysis_payload,
        score=score_payload,
        simulation=simulation_payload,
        citations=[CitationItem(**item) for item in citations] if citations else None,
    )



class ChatStreamResponse(StreamingResponse):
    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        # Watch disconnects even on ASGI servers that only notice a closed socket
        # at the next send. There may be no sends while the model is thinking.
        async with anyio.create_task_group() as group:
            async def close_on_disconnect():
                await self.listen_for_disconnect(receive)
                group.cancel_scope.cancel()

            group.start_soon(close_on_disconnect)
            try:
                await self.stream_response(send)
            except OSError:
                pass  # Transport closed while writing an event.
            finally:
                with anyio.CancelScope(shield=True):
                    await self.body_iterator.aclose()
                group.cancel_scope.cancel()


def _chat_event(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


# Analysis replies intentionally are not stored with pasted chat history. Retain only
# the assistant output and a fingerprint of the input in this bounded process cache.
@dataclass(frozen=True)
class _PrivateReplay:
    turn_id: UUID
    revision: int
    digest: bytes
    reply: str
    expires: float


_PRIVATE_REPLIES: dict[_AnalysisKey, _PrivateReplay] = {}
_PRIVATE_REPLAY_LOCK = Lock()


def _private_replay(key, req, revision):
    with _PRIVATE_REPLAY_LOCK:
        entry = _PRIVATE_REPLIES.get(key)
        if entry is None or entry.turn_id != req.turn_id:
            return None
        if entry.expires <= monotonic() or entry.revision != revision:
            del _PRIVATE_REPLIES[key]
            raise HTTPException(409, "回复已过期或会话已更新，请刷新后重试")
        if not req.regenerate or entry.digest != sha256(req.message.encode()).digest():
            raise HTTPException(409, "请从最新助手回复重新生成")
        return entry


def _remember_private_reply(key, req, revision, reply, *, expected=None):
    now = monotonic()
    with _PRIVATE_REPLAY_LOCK:
        if expected is not None and _PRIVATE_REPLIES.get(key) is not expected:
            raise SessionChanged
        expires = expected.expires if expected is not None else now + 30 * 60
        _PRIVATE_REPLIES.pop(key, None)
        _PRIVATE_REPLIES[key] = _PrivateReplay(req.turn_id, revision, sha256(req.message.encode()).digest(), reply, expires)
        while len(_PRIVATE_REPLIES) > 128:
            del _PRIVATE_REPLIES[next(iter(_PRIVATE_REPLIES))]


@router.post("/chat/stream", response_class=StreamingResponse)
async def chat_stream(req: StreamChatRequest, account: RequiredAccount) -> StreamingResponse:
    user_id = account.user_id
    _enforce_chat_rate_limit(user_id)
    snapshot, previous, messages, observations, score_history, active_simulation, growth_records = (
        await run_in_threadpool(_prepare_chat, req, user_id)
    )

    material_key = (req.thread_id, user_id)
    private = _private_replay(material_key, req, snapshot.revision)
    if req.regenerate and previous is None and private is None:
        raise HTTPException(409, "回复无法重新生成，请刷新后重试")

    async def events():
        yield ": ping\n\n"
        if private is not None or (previous is not None and not previous.replayable):
            try:
                parts = []
                async with aclosing(reword_reply(private.reply if private is not None else previous.reply)) as updates:
                    async for delta in updates:
                        parts.append(delta)
                        yield _chat_event("token", {"delta": delta})
                reply = "".join(parts)
                if not reply.strip():
                    raise RuntimeError("Empty rewritten reply")
                await anyio.lowlevel.checkpoint()
                with _translate_storage_errors():
                    if private is not None:
                        latest = await run_in_threadpool(read_history, req.thread_id, user_id)
                        if latest.revision != snapshot.revision:
                            raise SessionChanged
                        _remember_private_reply(material_key, req, latest.revision, reply, expected=private)
                    else:
                        await run_in_threadpool(
                            append_turn, req.thread_id, user_id, snapshot.revision, req.message, reply,
                            stream_turn_id=req.turn_id, replace_assistant_id=previous.assistant_id,
                            replace_legacy=previous.legacy, update_citations=False,
                        )
                yield _chat_event("done", {
                    "intent": INTENT_CHAT_ANALYSIS if private is not None else None,
                    "review": None, "memory_candidate": None, "can_regenerate": True,
                })
            except HTTPException as exc:
                yield _chat_event("error", {"detail": exc.detail})
            except Exception as exc:
                logger.error("重新生成回复失败", extra=exception_metadata(exc))
                yield _chat_event("error", {"detail": "AI 服务暂时不可用，请稍后再试"})
            return

        pending = _take_analysis_material(material_key)
        committed = False
        try:
            result = None
            streamed = []
            inputs = _graph_input(messages, observations, pending, score_history, active_simulation, growth_records)
            async with aclosing(get_stream_graph().astream(inputs, stream_mode=["values", "custom"])) as updates:
                async for kind, update in updates:
                    if kind == "custom":
                        streamed.append(update)
                        yield _chat_event("token", {"delta": update})
                    else:
                        result = update

            last = result["messages"][-1] if result else None
            if not isinstance(last, AIMessage) or last.tool_calls:
                raise RuntimeError("图未生成可见的助手回复")
            reply = visible_text(last)
            if streamed and "".join(streamed) != reply:
                raise RuntimeError("流式回复与最终消息不一致")
            if not streamed:
                # Structured reviews and program-generated replies become
                # visible only after their full structure has been validated.
                yield _chat_event("token", {"delta": reply})

            if previous is not None and not _may_rerun_graph(result):
                raise HTTPException(409, "重新生成改变了会话流程，请刷新后查看原回复")
            await anyio.lowlevel.checkpoint()
            saved = await run_in_threadpool(
                _finish_chat, req, user_id, snapshot, result, reply, pending,
                previous.assistant_id if previous is not None else None,
            )
            if saved.intent == INTENT_CHAT_ANALYSIS:
                _remember_private_reply(material_key, req, snapshot.revision, reply)
            committed = True
            done_payload: dict = {
                "intent": saved.intent,
                "review": saved.review,
                "memory_candidate": saved.memory_candidate,
                "can_regenerate": True,
            }
            if saved.citations:
                done_payload["citations"] = [
                    item.model_dump(mode="json") if hasattr(item, "model_dump") else item
                    for item in saved.citations
                ]
            yield _chat_event("done", done_payload)
        except HTTPException as exc:
            yield _chat_event("error", {"detail": exc.detail})
        except Exception as exc:
            logger.error("聊天流生成失败", extra=exception_metadata(exc))
            yield _chat_event("error", {"detail": "AI 服务暂时不可用，请稍后再试"})
        finally:
            if not committed and pending is not None:
                _save_analysis_material(material_key, pending)

    return ChatStreamResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-store, no-transform", "X-Accel-Buffering": "no"},
    )


def _persist_simulation_event(req: ChatRequest, user_id: str, revision: int, event: dict) -> dict:
    """按事件类型维护 simulations 表；失败只记日志，不影响本轮回复。

    started -> 建立进行中的练习并附带 id；mode_switched -> 更新模式；
    finished -> 结束并写入场景化复盘（review 可为 None）。
    """
    try:
        kind = event.get("event")
        if kind == "started":
            stored = store_simulation(req.thread_id, user_id, revision, event)
            return {**event, "id": stored.id}
        if kind == "mode_switched":
            update_simulation_mode(req.thread_id, user_id, event["mode"])
            return event
        if kind == "finished":
            finish_simulation(req.thread_id, user_id, event.get("review"))
            return event
    except SessionNotFound:
        raise
    except Exception as exc:
        logger.warning("模拟练习状态更新失败", extra=exception_metadata(exc))
    return event


def _archive_analysis(req: ChatRequest, user_id: str, revision: int, analysis: dict) -> dict:
    """把分析结论存档到会话名下；普通存档故障不影响回复返回。

    REQ-04：外部聊天原文不落库——本函数只写结构化结论（conclusion），
    用户粘贴的原文仅存在于本轮临时图状态中，随请求结束丢弃。
    """
    try:
        stored = store_analysis(req.thread_id, user_id, revision, analysis)
        return {**analysis, "id": stored.id, "created_at": stored.created_at.isoformat()}
    except SessionNotFound:
        raise
    except Exception as exc:
        cause = exc.__cause__ or exc
        logger.warning(
            "分析存档失败",
            extra={**exception_metadata(cause), "sqlstate": getattr(cause, "sqlstate", None)},
        )
        return analysis


def _archive_score(req: ChatRequest, user_id: str, revision: int, score: dict) -> dict:
    """把结构化评分存档到会话名下；普通存档故障不影响回复返回。

    REQ-05：只存评分结论（含分项证据），评分材料不额外落库；
    评分轮不写会话消息（聊天分析意图的既有行为），纯评分会话由存档层补建骨架。
    """
    if score.get("mode") == "degraded" or not score.get("scope"):
        return score  # 降级点评没有结构化结论可存档（设计行为，不算故障）
    try:
        stored = store_score(req.thread_id, user_id, revision, score)
        return {**score, "id": stored.id, "created_at": stored.created_at.isoformat()}
    except SessionNotFound:
        raise
    except Exception as exc:
        cause = exc.__cause__ or exc
        logger.warning(
            "评分存档失败",
            extra={**exception_metadata(cause), "sqlstate": getattr(cause, "sqlstate", None)},
        )
        return score


def _archive_review(req: ChatRequest, user_id: str, revision: int, review: dict) -> dict:
    """把结构化复盘存档到会话名下；普通存档故障不影响回复返回。"""
    try:
        stored = store_review(req.thread_id, user_id, revision, review)
        return {**review, "id": stored.id, "created_at": stored.created_at.isoformat()}
    except SessionNotFound:
        raise
    except Exception as exc:
        cause = exc.__cause__ or exc
        logger.warning(
            "复盘存档失败",
            extra={**exception_metadata(cause), "sqlstate": getattr(cause, "sqlstate", None)},
        )
        return review


def _auto_extract_memory(
    req: ChatRequest, user_id: str, revision: int, review: dict, history
) -> dict | None:
    """复盘后自动提取 Memory 候选（REQ-08）。

    两条护栏：
    - 情绪倾诉为主的会话不提取（复盘结果 primarily_emotional）；
    - 同一会话版本去重（find_proposal），不重复创建候选。
    提取材料是本轮之前的已提交消息（snapshot.messages），
    避免把复盘文本本身当作素材。失败只记日志，不影响复盘回复。
    """
    if review.get("primarily_emotional", False):
        return None
    try:
        existing = find_proposal(user_id, req.thread_id, revision)
        if existing is None:
            observation = extract_observation(history)
            if observation is None:
                return None
            existing = create_proposal(
                user_id,
                req.thread_id,
                revision,
                observation.topic,
                observation.observation,
            )
        return {
            "memory_id": str(existing.id),
            "topic": existing.topic,
            "observation": existing.observation,
            "kind": existing.kind,
            "status": existing.status,
            "revision": existing.revision,
        }
    except (MemoryStorageUnavailable, MemoryConflict, MemoryNotFound) as exc:
        logger.warning("自动提取候选观察失败", extra=exception_metadata(exc))
        return None


@router.get("/chat/sessions", response_model=list[SessionSummary])
def sessions(account: RequiredAccount) -> list[SessionSummary]:
    with _translate_storage_errors():
        return list_sessions(account.user_id)


@router.delete("/chat/{thread_id}", status_code=204, response_class=Response)
def delete_session(
    thread_id: Annotated[str, Path(min_length=1, max_length=128, pattern=_POSTGRES_TEXT)],
    account: RequiredAccount,
    response: Response,
) -> Response:
    """从本人可见的会话中移除该会话。"""
    with _translate_storage_errors():
        soft_delete_session(thread_id, account.user_id)
    # 丢弃当前进程里的临时上下文。会话墓碑同时阻止其他进程再读取。
    key = (thread_id, account.user_id)
    with _ANALYSIS_MATERIAL_LOCK:
        _PENDING_ANALYSIS_MATERIAL.pop(key, None)
    with _PRIVATE_REPLAY_LOCK:
        _PRIVATE_REPLIES.pop(key, None)
    response.status_code = 204
    return response


@router.get("/chat/{thread_id}/history", response_model=HistoryResponse, response_model_exclude_none=True)
def history(
    thread_id: Annotated[str, Path(min_length=1, max_length=128, pattern=_POSTGRES_TEXT)],
    account: RequiredAccount,
) -> HistoryResponse:
    """按会话及归属读取已提交、可在前端展示的聊天消息。"""
    with _translate_storage_errors():
        snapshot = read_history(thread_id, account.user_id, limit=None, require_existing=True)
    return HistoryResponse(
        thread_id=thread_id,
        messages=[
            HistoryMessage(
                role=message.role,
                content=message.content,
                citations=[CitationItem(**item) for item in message.citations] if message.citations else None,
            )
            for message in snapshot.messages
        ],
        regenerate_turn_id=snapshot.regenerate_turn_id,
    )


class ReviewResponse(BaseModel):
    id: int
    thread_id: str
    mode: str
    focused_topic: str | None
    summary: str
    detail: dict
    created_at: str


@router.get("/chat/{thread_id}/reviews", response_model=list[ReviewResponse])
def reviews(
    thread_id: Annotated[str, Path(min_length=1, max_length=128, pattern=_POSTGRES_TEXT)],
    account: RequiredAccount,
    limit: ArchiveLimit = ARCHIVE_PAGE_SIZE,
    offset: ArchiveOffset = 0,
) -> list[ReviewResponse]:
    """按会话和归属分页读取存档复盘，最新在前。"""
    with _translate_storage_errors():
        stored = list_reviews(thread_id, account.user_id, limit=limit, offset=offset)
    return [
        ReviewResponse(
            id=review.id,
            thread_id=review.thread_id,
            mode=review.mode,
            focused_topic=review.focused_topic,
            summary=review.summary,
            detail=review.detail,
            created_at=review.created_at.isoformat(),
        )
        for review in stored
    ]


class AnalysisResponse(BaseModel):
    id: int
    thread_id: str
    source: str
    limited: bool
    conclusion: dict
    created_at: str


@router.get("/chat/{thread_id}/analyses", response_model=list[AnalysisResponse])
def analyses(
    thread_id: Annotated[str, Path(min_length=1, max_length=128, pattern=_POSTGRES_TEXT)],
    account: RequiredAccount,
    limit: ArchiveLimit = ARCHIVE_PAGE_SIZE,
    offset: ArchiveOffset = 0,
) -> list[AnalysisResponse]:
    """按会话和归属分页读取存档分析，最新在前。"""
    with _translate_storage_errors():
        stored = list_analyses(thread_id, account.user_id, limit=limit, offset=offset)
    return [
        AnalysisResponse(
            id=analysis.id,
            thread_id=analysis.thread_id,
            source=analysis.source,
            limited=analysis.limited,
            conclusion=analysis.conclusion,
            created_at=analysis.created_at.isoformat(),
        )
        for analysis in stored
    ]


class ScoreResponse(BaseModel):
    id: int
    thread_id: str
    scope: str
    overall: float | None
    conclusion: dict
    created_at: str


@router.get("/chat/{thread_id}/scores", response_model=list[ScoreResponse])
def scores(
    thread_id: Annotated[str, Path(min_length=1, max_length=128, pattern=_POSTGRES_TEXT)],
    account: RequiredAccount,
    limit: ArchiveLimit = ARCHIVE_PAGE_SIZE,
    offset: ArchiveOffset = 0,
) -> list[ScoreResponse]:
    """按会话和归属分页读取存档评分，最新在前。"""
    with _translate_storage_errors():
        stored = list_scores(thread_id, account.user_id, limit=limit, offset=offset)
    return [
        ScoreResponse(
            id=score.id,
            thread_id=score.thread_id,
            scope=score.scope,
            overall=score.conclusion.get("overall"),
            conclusion=score.conclusion,
            created_at=score.created_at.isoformat(),
        )
        for score in stored
    ]


class SimulationResponse(BaseModel):
    id: int
    thread_id: str
    scenario_type: str
    scenario: str
    persona: str
    user_role: str
    goal: str
    mode: str
    status: str
    review: dict | None
    created_at: str
    finished_at: str | None


@router.get("/chat/{thread_id}/simulations", response_model=list[SimulationResponse])
def simulations(
    thread_id: Annotated[str, Path(min_length=1, max_length=128, pattern=_POSTGRES_TEXT)],
    account: RequiredAccount,
    limit: ArchiveLimit = ARCHIVE_PAGE_SIZE,
    offset: ArchiveOffset = 0,
) -> list[SimulationResponse]:
    """按会话和归属分页读取模拟练习及复盘，最新在前。"""
    with _translate_storage_errors():
        stored = list_simulations(thread_id, account.user_id, limit=limit, offset=offset)
    return [
        SimulationResponse(
            id=simulation.id,
            thread_id=simulation.thread_id,
            scenario_type=simulation.scenario_type,
            scenario=simulation.scenario,
            persona=simulation.persona,
            user_role=simulation.user_role,
            goal=simulation.goal,
            mode=simulation.mode,
            status=simulation.status,
            review=simulation.review,
            created_at=simulation.created_at.isoformat(),
            finished_at=(
                simulation.finished_at.isoformat() if simulation.finished_at else None
            ),
        )
        for simulation in stored
    ]
