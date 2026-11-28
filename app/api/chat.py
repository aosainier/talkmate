"""提供聊天和历史接口，以已提交的会话消息恢复多轮对话。"""

import logging
from contextlib import contextmanager
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Path, Query
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel, Field

from app.agent.graph import get_chat_graph
from app.agent.intent import INTENT_CHAT_ANALYSIS
from app.agent.memory import extract_observation
from app.chat.store import (
    ChatStorageUnavailable,
    SessionChanged,
    SessionNotFound,
    append_turn,
    list_analyses,
    list_reviews,
    list_scores,
    load_score_digest,
    read_history,
    store_analysis,
    store_review,
    store_score,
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

# 沟通分析追问状态机的暂存区（仅内存，进程重启即丢）：
# 追问背景时记录当轮用户消息（可能含粘贴的外部原文），下一轮分析请求时注入回图，
# 使"追问后仍不补充 -> 有限分析"有材料可用。原文永不进数据库或检查点——
# 这正是 REQ-04"外部聊天原文不默认保存"的落地方式。
_PENDING_ANALYSIS_MATERIAL: dict[str, str] = {}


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


class HistoryMessage(BaseModel):
    role: str  # "user" / "assistant"
    content: str


class HistoryResponse(BaseModel):
    thread_id: str
    messages: list[HistoryMessage]


def _as_text(content) -> str:
    """消息 content 兼容处理：正常是字符串，多模态时是分块列表。"""
    return content if isinstance(content, str) else str(content)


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
    with _translate_storage_errors():
        snapshot = read_history(req.thread_id, req.user_id)
    observations = []
    score_history = []
    if req.user_id is not None:
        try:
            observations = relevant_observations(req.user_id, req.message)
        except MemoryStorageUnavailable:
            logger.warning("本轮个人记忆读取失败。")
        try:
            score_history = load_score_digest(req.user_id)
        except ChatStorageUnavailable:
            # 摘要读取失败只影响本轮长期评分的可用性，不影响普通聊天
            logger.warning("本轮评分历史读取失败。")
    messages = [
        HumanMessage(content=message.content) if message.role == "user" else AIMessage(content=message.content)
        for message in snapshot.messages
    ]
    messages.append(HumanMessage(content=req.message))

    # 注入上一轮追问时暂存的分析材料（用后即弃；本轮不是分析请求则原样退回）
    prior_asked = False
    pending_material = _PENDING_ANALYSIS_MATERIAL.pop(req.thread_id, None)
    if pending_material is not None:
        messages.insert(
            -1,
            HumanMessage(content=f"[此前提交的分析材料（未存档）]\n{pending_material}"),
        )
        prior_asked = True

    graph = get_chat_graph()
    run_id = uuid4().hex
    config = {"configurable": {"thread_id": run_id}}
    try:
        result = graph.invoke(
            {
                "messages": messages,
                "confirmed_memory": observations,
                "analysis_prior_asked": prior_asked,
                "score_history": score_history,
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
        with _translate_storage_errors():
            new_revision = append_turn(
                req.thread_id, req.user_id, snapshot.revision, req.message, reply
            )
        if pending_material is not None:
            # 本轮不是分析请求，暂存材料原样退回，等待下一次分析
            _PENDING_ANALYSIS_MATERIAL[req.thread_id] = pending_material
    elif result.get("next_action") == "analysis_need_background":
        # 追问背景：暂存当轮用户消息（可能含粘贴原文），供下一轮有限分析使用
        _PENDING_ANALYSIS_MATERIAL[req.thread_id] = req.message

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

    return ChatResponse(
        reply=reply,
        thread_id=req.thread_id,
        intent=intent,
        next_action=result.get("next_action"),
        review=review_payload,
        memory_candidate=memory_candidate,
        analysis=analysis_payload,
        score=score_payload,
    )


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
        snapshot = read_history(thread_id, user_id)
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
) -> list[ReviewResponse]:
    """按会话与归属列出全部存档复盘，最新在前（REQ-03 存档的读取端）。"""
    with _translate_storage_errors():
        stored = list_reviews(thread_id, user_id)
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
) -> list[AnalysisResponse]:
    """按会话与归属列出全部存档分析，最新在前（REQ-04 结论存档的读取端）。"""
    with _translate_storage_errors():
        stored = list_analyses(thread_id, user_id)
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
) -> list[ScoreResponse]:
    """按会话与归属列出全部存档评分，最新在前（REQ-05 结论存档的读取端）。"""
    with _translate_storage_errors():
        stored = list_scores(thread_id, user_id)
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
