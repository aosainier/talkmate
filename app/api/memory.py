"""通过独立的 HTTP 流程展示、确认、拒绝或修订个人 Memory。"""

from contextlib import contextmanager
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, HTTPException, Path
from pydantic import BaseModel, Field

from app.agent.memory import MemoryText, ReviewDecision, Topic, extract_observation, resume_review, review_prompt
from app.api.auth import RequiredAccount
from app.chat.store import ChatStorageUnavailable, SessionNotFound, read_history
from app.memory import store
from app.memory.lifecycle import compute_time_decay_weight


router = APIRouter(prefix="/api", tags=["memory"])


class ReviewRequest(BaseModel):
    """提交用户看到的草稿版本，防止新修订被过期操作确认。"""

    revision: int = Field(ge=0)


class RejectRequest(ReviewRequest):
    reason: MemoryText | None = None


class ModifyRequest(ReviewRequest):
    observation: MemoryText
    topic: Topic | None = None
    reason: MemoryText | None = None


class UpdateConfirmedMemoryRequest(ReviewRequest):
    topic: Topic
    observation: MemoryText
    reason: MemoryText | None = None


class MemoryView(BaseModel):
    """对外展示的个人记忆视图，附带基于更新时间的衰减权重。"""

    id: UUID
    thread_id: str
    topic: str
    observation: str
    kind: store.MemoryKind
    status: store.MemoryStatus
    revision: int
    revision_history: list[dict[str, str | int | None]]
    updated_at: store.datetime
    decay_weight: float = 1.0


class MemoryResponse(BaseModel):
    """当前记录、被自动覆盖的冲突旧记忆 ID 及下一步提示。"""

    memory: MemoryView | None
    prompt: str | None = None
    superseded_ids: list[UUID] = Field(default_factory=list)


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


def _to_view(record: store.MemoryRecord) -> MemoryView:
    weight = round(compute_time_decay_weight(record.updated_at), 2)
    return MemoryView(
        id=record.id,
        thread_id=record.thread_id,
        topic=record.topic,
        observation=record.observation,
        kind=record.kind,
        status=record.status,
        revision=record.revision,
        revision_history=record.revision_history,
        updated_at=record.updated_at,
        decay_weight=weight,
    )


def _response(
    record: store.MemoryRecord,
    *,
    prompt: str | None = None,
    superseded_ids: list[UUID] | None = None,
) -> MemoryResponse:
    return MemoryResponse(
        memory=_to_view(record),
        prompt=prompt if prompt is not None else review_prompt(record),
        superseded_ids=superseded_ids or [],
    )


@router.post("/chat/{thread_id}/memory/candidates")
def propose_memory(
    thread_id: Annotated[str, Path(min_length=1, max_length=128, pattern=r"^[^\x00]+$")],
    account: RequiredAccount,
) -> MemoryResponse:
    """从某个已保存的命名会话提取一条待确认观察。"""
    user_id = account.user_id
    with _memory_errors():
        history = read_history(thread_id, user_id, require_existing=True)
        if not history.messages:
            raise store.MemoryNotFound
        existing = store.find_proposal(user_id, thread_id, history.revision)
        if existing is not None:
            return _response(existing)
        observation = extract_observation(history.messages)
        if observation is None:
            return MemoryResponse(memory=None, prompt="暂时没有足够依据提取值得保存的个人观察。")
        record = store.create_proposal(
            user_id, thread_id, history.revision, observation.topic, observation.observation,
        )
    return _response(record)


def _review(memory_id: UUID, user_id: str, request: ReviewRequest, decision: ReviewDecision) -> MemoryResponse:
    with _memory_errors():
        record = store.get_memory(user_id, memory_id)
        if record.revision != request.revision:
            raise store.MemoryConflict("记忆候选已更新，请重新读取后再决定。")
        update = resume_review(record, decision)
        saved = store.apply_review(
            user_id, record, **update, action=decision.action, reason=decision.reason,
        )
    return _response(saved)


@router.post("/memory/{memory_id}/confirm")
def confirm_memory(memory_id: UUID, request: ReviewRequest, account: RequiredAccount) -> MemoryResponse:
    """确认所见版本并自动覆盖冲突旧记忆，使最新记忆供后续聊天参考。"""
    with _memory_errors():
        record = store.get_memory(account.user_id, memory_id)
        if record.revision != request.revision:
            raise store.MemoryConflict("记忆候选已更新，请重新读取后再决定。")
        update = resume_review(record, ReviewDecision(action="confirm"))
        saved = store.apply_review(
            account.user_id, record, **update, action="confirm", reason=None,
        )
        superseded_ids = store.supersede_conflicting_memories(account.user_id, saved)
        prompt = review_prompt(saved)
        if superseded_ids:
            prompt = f"已确认保存，并自动覆盖 {len(superseded_ids)} 条冲突旧记忆。"
    return _response(saved, prompt=prompt, superseded_ids=superseded_ids)


@router.post("/memory/{memory_id}/update")
def update_memory(
    memory_id: UUID, request: UpdateConfirmedMemoryRequest, account: RequiredAccount
) -> MemoryResponse:
    """直接编辑已确认的长期记忆（含乐观锁版本校验与冲突旧记忆覆盖）。"""
    with _memory_errors():
        record = store.get_memory(account.user_id, memory_id)
        if record.revision != request.revision:
            raise store.MemoryConflict("记忆已更新，请刷新后再编辑。")
        saved, superseded_ids = store.update_confirmed_memory(
            account.user_id,
            record,
            topic=request.topic,
            observation=request.observation,
            reason=request.reason,
        )
        prompt = "已更新该条长期记忆。"
        if superseded_ids:
            prompt = f"已更新该条记忆，并自动覆盖 {len(superseded_ids)} 条冲突旧记忆。"
    return _response(saved, prompt=prompt, superseded_ids=superseded_ids)


@router.post("/memory/{memory_id}/reject")
def reject_memory(memory_id: UUID, request: RejectRequest, account: RequiredAccount) -> MemoryResponse:
    """拒绝一条候选，也可记录用户解释。"""
    return _review(memory_id, account.user_id, request, ReviewDecision(action="reject", reason=request.reason))


@router.post("/memory/{memory_id}/modify")
def modify_memory(memory_id: UUID, request: ModifyRequest, account: RequiredAccount) -> MemoryResponse:
    """用用户给出的更正生成个人学习候选，再等待一次确认。"""
    decision = ReviewDecision(
        action="modify", observation=request.observation, topic=request.topic, reason=request.reason,
    )
    return _review(memory_id, account.user_id, request, decision)


@router.get("/memory/{memory_id}")
def read_memory(memory_id: UUID, account: RequiredAccount) -> MemoryResponse:
    """查看自己的候选或已审核记录，便于重启或重试后继续。"""
    with _memory_errors():
        return _response(store.get_memory(account.user_id, memory_id))


@router.get("/memory")
def confirmed_memories(account: RequiredAccount) -> list[MemoryView]:
    """查看已确认的个人记录、时间衰减权重及修订历史。"""
    with _memory_errors():
        return [_to_view(record) for record in store.list_confirmed_memories(account.user_id)]


class DeleteResponse(BaseModel):
    """删除操作的确认回执。"""

    deleted: bool


@router.delete("/memory/{memory_id}")
def delete_memory(memory_id: UUID, account: RequiredAccount) -> DeleteResponse:
    """删除自己的一条个人记录（REQ-08 删除权），立即生效、不可恢复。"""
    with _memory_errors():
        store.delete_memory(account.user_id, memory_id)
    return DeleteResponse(deleted=True)
