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
from app.chat.store import (
    ChatStorageUnavailable,
    SessionChanged,
    SessionNotFound,
    append_turn,
    read_history,
)
from app.memory.store import MemoryStorageUnavailable, relevant_observations

router = APIRouter(prefix="/api", tags=["chat"])
logger = logging.getLogger(__name__)
_POSTGRES_TEXT = r"^[^\x00]+$"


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
    if req.user_id is not None:
        try:
            observations = relevant_observations(req.user_id, req.message)
        except MemoryStorageUnavailable:
            logger.warning("本轮个人记忆读取失败。")
    messages = [
        HumanMessage(content=message.content) if message.role == "user" else AIMessage(content=message.content)
        for message in snapshot.messages
    ]
    messages.append(HumanMessage(content=req.message))

    graph = get_chat_graph()
    run_id = uuid4().hex
    config = {"configurable": {"thread_id": run_id}}
    try:
        result = graph.invoke({"messages": messages, "confirmed_memory": observations}, config)
        last = result["messages"][-1]
        if not isinstance(last, AIMessage) or last.tool_calls:
            raise RuntimeError("图未生成可见的助手回复")
        reply = _as_text(last.content)
    except Exception as exc:
        # 统一异常出口：模型/网络错误转 502，内部细节不暴露给客户端
        raise HTTPException(
            status_code=502, detail="AI 服务暂时不可用，请稍后再试"
        ) from exc
    finally:
        # 临时检查点只供本轮图内工具循环使用；下轮从 PostgreSQL 恢复已提交消息。
        graph.checkpointer.delete_thread(run_id)

    intent = result.get("intent")
    # 聊天分析入口可能包含用户粘贴的外部对话，暂不写入普通会话记录。
    if intent != INTENT_CHAT_ANALYSIS:
        with _translate_storage_errors():
            append_turn(req.thread_id, req.user_id, snapshot.revision, req.message, reply)
    return ChatResponse(
        reply=reply,
        thread_id=req.thread_id,
        intent=intent,
        next_action=result.get("next_action"),
    )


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
