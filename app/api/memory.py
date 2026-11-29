"""通过独立的 HTTP 流程展示、确认、拒绝或修订个人 Memory。"""

from contextlib import contextmanager
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, HTTPException, Path, Query
from pydantic import BaseModel, Field, StringConstraints

from app.agent.memory import MemoryText, ReviewDecision, Topic, extract_observation, resume_review, review_prompt
from app.chat.store import ChatStorageUnavailable, SessionNotFound, read_history
from app.memory import store


router = APIRouter(prefix="/api", tags=["memory"])
OwnerId = Annotated[str, StringConstraints(min_length=1, max_length=128, pattern=r"^[^\x00]+$")]


class MemoryOwner(BaseModel):
    """本地 Demo 的命名会话归属标识；个人记忆需要明确的用户。"""

    user_id: OwnerId


class ReviewRequest(MemoryOwner):
    """提交用户看到的草稿版本，防止新修订被过期操作确认。"""

    revision: int = Field(ge=0)


class RejectRequest(ReviewRequest):
    reason: MemoryText | None = None


class ModifyRequest(ReviewRequest):
    observation: MemoryText
    topic: Topic | None = None
    reason: MemoryText | None = None


class MemoryResponse(BaseModel):
    """当前记录及下一次审核可用的提示。"""

    memory: store.MemoryRecord | None
    prompt: str | None = None


@contextmanager
def _memory_errors():
    """把可预期的数据库、归属和版本问题转换为 API 错误。"""
    try:
        yield
    except (store.MemoryNotFound, SessionNotFound) as exc:
        raise HTTPException(status_code=404, detail="会话或记忆不存在") from exc
    except store.MemoryConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (store.MemoryStorageUnavailable, ChatStorageUnavailable) as exc:
        raise HTTPException(status_code=503, detail="个人记忆暂时不可用") from exc


def _response(record: store.MemoryRecord) -> MemoryResponse:
    return MemoryResponse(memory=record, prompt=review_prompt(record))


@router.post("/chat/{thread_id}/memory/candidates")
def propose_memory(
    thread_id: Annotated[str, Path(min_length=1, max_length=128, pattern=r"^[^\x00]+$")],
    request: MemoryOwner,
) -> MemoryResponse:
    """从某个已保存的命名会话提取一条待确认观察。"""
    with _memory_errors():
        history = read_history(thread_id, request.user_id)
        if not history.messages:
            raise store.MemoryNotFound
        existing = store.find_proposal(request.user_id, thread_id, history.revision)
        if existing is not None:
            return _response(existing)
        observation = extract_observation(history.messages)
        if observation is None:
            return MemoryResponse(memory=None, prompt="暂时没有足够依据提取值得保存的个人观察。")
        record = store.create_proposal(
            request.user_id, thread_id, history.revision, observation.topic, observation.observation,
        )
    return _response(record)


def _review(memory_id: UUID, request: ReviewRequest, decision: ReviewDecision) -> MemoryResponse:
    with _memory_errors():
        record = store.get_memory(request.user_id, memory_id)
        if record.revision != request.revision:
            raise store.MemoryConflict("记忆候选已更新，请重新读取后再决定。")
        update = resume_review(record, decision)
        saved = store.apply_review(
            request.user_id, record, **update, action=decision.action, reason=decision.reason,
        )
    return _response(saved)


@router.post("/memory/{memory_id}/confirm")
def confirm_memory(memory_id: UUID, request: ReviewRequest) -> MemoryResponse:
    """确认所见版本，使它可供后续聊天参考。"""
    return _review(memory_id, request, ReviewDecision(action="confirm"))


@router.post("/memory/{memory_id}/reject")
def reject_memory(memory_id: UUID, request: RejectRequest) -> MemoryResponse:
    """拒绝一条候选，也可记录用户解释。"""
    return _review(memory_id, request, ReviewDecision(action="reject", reason=request.reason))


@router.post("/memory/{memory_id}/modify")
def modify_memory(memory_id: UUID, request: ModifyRequest) -> MemoryResponse:
    """用用户给出的更正生成个人学习候选，再等待一次确认。"""
    decision = ReviewDecision(
        action="modify", observation=request.observation, topic=request.topic, reason=request.reason,
    )
    return _review(memory_id, request, decision)


@router.get("/memory/{memory_id}")
def read_memory(memory_id: UUID, user_id: Annotated[OwnerId, Query()]) -> MemoryResponse:
    """查看自己的候选或已审核记录，便于重启或重试后继续。"""
    with _memory_errors():
        return _response(store.get_memory(user_id, memory_id))


@router.get("/memory")
def confirmed_memories(user_id: Annotated[OwnerId, Query()]) -> list[store.MemoryRecord]:
    """查看已确认的个人记录及修订历史。"""
    with _memory_errors():
        return store.list_confirmed_memories(user_id)


class DeleteResponse(BaseModel):
    """删除操作的确认回执。"""

    deleted: bool


@router.delete("/memory/{memory_id}")
def delete_memory(memory_id: UUID, user_id: Annotated[OwnerId, Query()]) -> DeleteResponse:
    """删除自己的一条个人记录（REQ-08 删除权），立即生效、不可恢复。"""
    with _memory_errors():
        store.delete_memory(user_id, memory_id)
    return DeleteResponse(deleted=True)
