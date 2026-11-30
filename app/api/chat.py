"""提供聊天和历史接口，以已提交的会话消息恢复多轮对话。"""

import logging
from contextlib import contextmanager
from threading import Lock
from time import monotonic
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Path, Query
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel, Field

from app.agent import mcp_client
from app.agent.graph import get_chat_graph
from app.core.db import connection_scope
from app.agent.intent import INTENT_CHAT_ANALYSIS
from app.agent.memory import extract_observation
from app.chat import ARCHIVE_PAGE_SIZE, CHAT_CONTEXT_LIMIT
from app.chat.store import (
    ChatStorageUnavailable,
    SessionChanged,
    SessionNotFound,
    append_turn,
    finish_simulation,
    list_analyses,
    list_reviews,
    list_scores,
    list_simulations,
    load_active_simulation,
    load_growth_timeline,
    load_score_digest,
    read_history,
    store_analysis,
    store_review,
    store_score,
    store_simulation,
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
_AnalysisKey = tuple[str, str | None]
_AnalysisMaterial = tuple[float, str]
_PENDING_ANALYSIS_MATERIAL: dict[_AnalysisKey, _AnalysisMaterial] = {}
_ANALYSIS_MATERIAL_LOCK = Lock()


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
    user_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        pattern=_POSTGRES_TEXT,
        description="本地演示用的会话归属标识；可省略进行匿名聊天",
    )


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


class HistoryMessage(BaseModel):
    role: str  # "user" / "assistant"
    content: str


class HistoryResponse(BaseModel):
    thread_id: str
    messages: list[HistoryMessage]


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


@router.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    """用已提交的聊天历史生成回复，随后保存完整的问答对。"""
    # 读阶段共享一次池连接获取（性能任务 3）：历史/记忆/摘要/轨迹/进行中练习
    # 在 connection_scope 内复用同一条连接，数据库不可用时逐查询自行降级。
    observations = []
    score_history = []
    growth_records = []
    with _translate_storage_errors(), connection_scope():
        snapshot = read_history(req.thread_id, req.user_id)
        if req.user_id is not None:
            try:
                observations = _read_confirmed_memory(req.user_id, req.message)
            except MemoryStorageUnavailable:
                logger.warning("本轮个人记忆读取失败。")
            try:
                score_history = load_score_digest(req.user_id)
            except ChatStorageUnavailable:
                # 摘要读取失败只影响本轮长期评分的可用性，不影响普通聊天
                logger.warning("本轮评分历史读取失败。")
            try:
                growth_records = load_growth_timeline(req.user_id)
            except ChatStorageUnavailable:
                # 成长记录读取失败只影响轨迹展示，不影响普通聊天
                logger.warning("本轮成长记录读取失败。")
        try:
            # 进行中的模拟练习按会话注入（调用前归属已由 read_history 校验）
            active_simulation = load_active_simulation(req.thread_id)
        except ChatStorageUnavailable:
            logger.warning("本轮模拟练习状态读取失败。")
            active_simulation = None
    messages = [
        HumanMessage(content=message.content) if message.role == "user" else AIMessage(content=message.content)
        for message in snapshot.messages[-(CHAT_CONTEXT_LIMIT - 1):]
    ]
    messages.append(HumanMessage(content=req.message))

    graph = get_chat_graph()
    run_id = uuid4().hex
    config = {"configurable": {"thread_id": run_id}}
    material_key = (req.thread_id, req.user_id)
    pending_material = _take_analysis_material(material_key)
    try:
        result = graph.invoke(
            {
                "messages": messages,
                "confirmed_memory": observations,
                "analysis_prior_asked": pending_material is not None,
                "analysis_pending_material": pending_material[1] if pending_material else None,
                "score_history": score_history,
                "active_simulation": active_simulation,
                "growth_records": growth_records,
            },
            config,
        )
        last = result["messages"][-1]
        if not isinstance(last, AIMessage) or last.tool_calls:
            raise RuntimeError("图未生成可见的助手回复")
        reply = _as_text(last.content)
    except Exception as exc:
        # 统一异常出口：模型/网络错误转 502，内部细节不暴露给客户端；
        # 但服务端必须留痕（logger.exception 打印完整堆栈）以便排查。
        logger.exception("聊天生成失败（thread_id=%s）", req.thread_id)
        if pending_material is not None:
            _save_analysis_material(material_key, pending_material)
        raise HTTPException(
            status_code=502, detail="AI 服务暂时不可用，请稍后再试"
        ) from exc
    finally:
        # 临时检查点只供本轮图内工具循环使用；下轮从 PostgreSQL 恢复已提交消息。
        graph.checkpointer.delete_thread(run_id)

    intent = result.get("intent")
    # 聊天分析入口可能包含用户粘贴的外部对话，暂不写入普通会话记录。
    new_revision = snapshot.revision
    if intent != INTENT_CHAT_ANALYSIS:
        if pending_material is not None:
            _save_analysis_material(material_key, pending_material)
        with _translate_storage_errors():
            new_revision = append_turn(
                req.thread_id, req.user_id, snapshot.revision, req.message, reply
            )
    elif result.get("next_action") == "analysis_need_background":
        # 追问背景：暂存当轮用户消息（可能含粘贴原文），供下一轮有限分析使用
        _save_analysis_material(material_key, (monotonic(), req.message))

    review_payload = result.get("review")
    memory_candidate = None
    if review_payload is not None:
        review_payload = _archive_review(req, new_revision, review_payload)
        memory_candidate = _auto_extract_memory(
            req, new_revision, review_payload, snapshot.messages
        )

    analysis_payload = result.get("analysis")
    if analysis_payload is not None:
        analysis_payload = _archive_analysis(req, new_revision, analysis_payload)

    score_payload = result.get("score")
    if score_payload is not None:
        score_payload = _archive_score(req, new_revision, score_payload)

    simulation_payload = result.get("simulation")
    if simulation_payload is not None:
        simulation_payload = _persist_simulation_event(req, new_revision, simulation_payload)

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
    )


def _persist_simulation_event(req: ChatRequest, revision: int, event: dict) -> dict:
    """按事件类型维护 simulations 表；失败只记日志，不影响本轮回复。

    started -> 建立进行中的练习并附带 id；mode_switched -> 更新模式；
    finished -> 结束并写入场景化复盘（review 可为 None）。
    """
    try:
        kind = event.get("event")
        if kind == "started":
            stored = store_simulation(req.thread_id, req.user_id, revision, event)
            return {**event, "id": stored.id}
        if kind == "mode_switched":
            update_simulation_mode(req.thread_id, event["mode"])
            return event
        if kind == "finished":
            finish_simulation(req.thread_id, req.user_id, event.get("review"))
            return event
    except Exception as exc:
        logger.warning(
            "模拟练习状态更新失败（thread_id=%s, event=%s, error=%s）。",
            req.thread_id,
            event.get("event"),
            type(exc).__name__,
        )
    return event


def _archive_analysis(req: ChatRequest, revision: int, analysis: dict) -> dict:
    """把分析结论存档到会话名下；匿名会话不存档，失败不影响回复返回。

    REQ-04：外部聊天原文不落库——本函数只写结构化结论（conclusion），
    用户粘贴的原文仅存在于本轮临时图状态中，随请求结束丢弃。
    """
    if req.user_id is None:
        return analysis
    try:
        stored = store_analysis(req.thread_id, req.user_id, revision, analysis)
        return {**analysis, "id": stored.id, "created_at": stored.created_at.isoformat()}
    except Exception as exc:
        cause = exc.__cause__ or exc
        logger.warning(
            "分析存档失败（thread_id=%s, error=%s, sqlstate=%s）。",
            req.thread_id,
            type(cause).__name__,
            getattr(cause, "sqlstate", None),
        )
        return analysis


def _archive_score(req: ChatRequest, revision: int, score: dict) -> dict:
    """把结构化评分存档到会话名下；匿名会话不存档，失败不影响回复返回。

    REQ-05：只存评分结论（含分项证据），评分材料不额外落库；
    评分轮不写会话消息（聊天分析意图的既有行为），纯评分会话由存档层补建骨架。
    """
    if req.user_id is None:
        return score
    if score.get("mode") == "degraded" or not score.get("scope"):
        return score  # 降级点评没有结构化结论可存档（设计行为，不算故障）
    try:
        stored = store_score(req.thread_id, req.user_id, revision, score)
        return {**score, "id": stored.id, "created_at": stored.created_at.isoformat()}
    except Exception as exc:
        cause = exc.__cause__ or exc
        logger.warning(
            "评分存档失败（thread_id=%s, error=%s, sqlstate=%s）。",
            req.thread_id,
            type(cause).__name__,
            getattr(cause, "sqlstate", None),
        )
        return score


def _archive_review(req: ChatRequest, revision: int, review: dict) -> dict:
    """把结构化复盘存档到会话名下；匿名会话不存档，失败不影响回复返回。"""
    if req.user_id is None:
        return review
    try:
        stored = store_review(req.thread_id, req.user_id, revision, review)
        return {**review, "id": stored.id, "created_at": stored.created_at.isoformat()}
    except Exception as exc:
        cause = exc.__cause__ or exc
        logger.warning(
            "复盘存档失败（thread_id=%s, error=%s, sqlstate=%s）。",
            req.thread_id,
            type(cause).__name__,
            getattr(cause, "sqlstate", None),
        )
        return review


def _auto_extract_memory(
    req: ChatRequest, revision: int, review: dict, history
) -> dict | None:
    """复盘后自动提取 Memory 候选（REQ-08；触发点见交接文档决策记录第 2 条）。

    三条护栏：
    - 匿名会话无法归属用户，不提取；
    - 情绪倾诉为主的会话不提取（复盘结果 primarily_emotional）；
    - 同一会话版本去重（find_proposal），不重复创建候选。
    提取材料是本轮之前的已提交消息（snapshot.messages），
    避免把复盘文本本身当作素材。失败只记日志，不影响复盘回复。
    """
    if req.user_id is None or review.get("primarily_emotional", False):
        return None
    try:
        existing = find_proposal(req.user_id, req.thread_id, revision)
        if existing is None:
            observation = extract_observation(history)
            if observation is None:
                return None
            existing = create_proposal(
                req.user_id,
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
        logger.warning("自动提取候选观察失败：%s", exc)
        return None


@router.get("/chat/{thread_id}/history", response_model=HistoryResponse)
def history(
    thread_id: Annotated[str, Path(min_length=1, max_length=128, pattern=_POSTGRES_TEXT)],
    user_id: Annotated[str | None, Query(min_length=1, max_length=128, pattern=_POSTGRES_TEXT)] = None,
) -> HistoryResponse:
    """按会话及归属读取已提交、可在前端展示的聊天消息。"""
    with _translate_storage_errors():
        snapshot = read_history(thread_id, user_id, limit=None)
    return HistoryResponse(
        thread_id=thread_id,
        messages=[HistoryMessage(role=message.role, content=message.content) for message in snapshot.messages],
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
    user_id: Annotated[str | None, Query(min_length=1, max_length=128, pattern=_POSTGRES_TEXT)] = None,
    limit: ArchiveLimit = ARCHIVE_PAGE_SIZE,
    offset: ArchiveOffset = 0,
) -> list[ReviewResponse]:
    """按会话和归属分页读取存档复盘，最新在前。"""
    with _translate_storage_errors():
        stored = list_reviews(thread_id, user_id, limit=limit, offset=offset)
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
    user_id: Annotated[str | None, Query(min_length=1, max_length=128, pattern=_POSTGRES_TEXT)] = None,
    limit: ArchiveLimit = ARCHIVE_PAGE_SIZE,
    offset: ArchiveOffset = 0,
) -> list[AnalysisResponse]:
    """按会话和归属分页读取存档分析，最新在前。"""
    with _translate_storage_errors():
        stored = list_analyses(thread_id, user_id, limit=limit, offset=offset)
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
    user_id: Annotated[str | None, Query(min_length=1, max_length=128, pattern=_POSTGRES_TEXT)] = None,
    limit: ArchiveLimit = ARCHIVE_PAGE_SIZE,
    offset: ArchiveOffset = 0,
) -> list[ScoreResponse]:
    """按会话和归属分页读取存档评分，最新在前。"""
    with _translate_storage_errors():
        stored = list_scores(thread_id, user_id, limit=limit, offset=offset)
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
    user_id: Annotated[str | None, Query(min_length=1, max_length=128, pattern=_POSTGRES_TEXT)] = None,
    limit: ArchiveLimit = ARCHIVE_PAGE_SIZE,
    offset: ArchiveOffset = 0,
) -> list[SimulationResponse]:
    """按会话和归属分页读取模拟练习及复盘，最新在前。"""
    with _translate_storage_errors():
        stored = list_simulations(thread_id, user_id, limit=limit, offset=offset)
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
