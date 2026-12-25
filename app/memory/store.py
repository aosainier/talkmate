"""按用户隔离保存个人 Memory，用记录版本保护审批和修订。"""

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Literal
from uuid import UUID, uuid4

import psycopg
from psycopg.types.json import Jsonb

from app.core.db import DatabaseNotConfiguredError, get_connection
from app.memory.lifecycle import detect_conflicting_memories, rank_observations_with_decay


MemoryStatus = Literal["candidate", "confirmed", "rejected"]
MemoryKind = Literal["observation", "learning_case"]

# 这些列与 MemoryRecord 的字段顺序一致，SQL 中只插入固定列名。
_COLUMNS = "id, thread_id, topic, observation, kind, status, revision, revision_history, updated_at"


@dataclass(frozen=True)
class MemoryRecord:
    """一条个人记忆及它此前的确认、拒绝或修订记录。"""

    id: UUID
    thread_id: str
    topic: str
    observation: str
    kind: MemoryKind
    status: MemoryStatus
    revision: int
    revision_history: list[dict[str, str | int | None]]
    updated_at: datetime


class MemoryNotFound(RuntimeError):
    """当前用户看不到指定会话或 Memory 记录。"""


class MemoryConflict(RuntimeError):
    """客户看到的版本已经变化，或所请求的状态转换不成立。"""


class MemoryStorageUnavailable(RuntimeError):
    """个人 Memory 当前无法读写。"""


@contextmanager
def _connection():
    """使用项目的事务连接，将数据库故障统一转换成 Memory 存储错误。"""
    try:
        with get_connection() as connection:
            yield connection
    except (DatabaseNotConfiguredError, psycopg.Error) as exc:
        raise MemoryStorageUnavailable from exc


def find_proposal(user_id: str, thread_id: str, source_revision: int) -> MemoryRecord | None:
    """按已审阅的会话版本查找既有记录，重试时可复用。"""
    with _connection() as connection:
        row = connection.execute(
            f"""
            SELECT {_COLUMNS} FROM user_memory
            WHERE user_id = %s AND thread_id = %s AND source_revision = %s
              AND EXISTS (
                  SELECT 1 FROM chat_sessions s
                  WHERE s.thread_id = user_memory.thread_id AND s.deleted_at IS NULL
              )
            """,
            (user_id, thread_id, source_revision),
        ).fetchone()
    return MemoryRecord(*row) if row else None


def create_proposal(
    user_id: str, thread_id: str, source_revision: int, topic: str, observation: str,
) -> MemoryRecord:
    """在命名会话仍属于该用户且版本未变时，保存待审核候选。"""
    with _connection() as connection:
        session = connection.execute(
            """
            SELECT revision FROM chat_sessions
            WHERE thread_id = %s AND user_id = %s AND deleted_at IS NULL FOR UPDATE
            """,
            (thread_id, user_id),
        ).fetchone()
        if session is None:
            raise MemoryNotFound
        if session[0] != source_revision:
            raise MemoryConflict("聊天已更新，请重新提取候选观察。")
        row = connection.execute(
            f"""
            INSERT INTO user_memory (id, user_id, thread_id, source_revision, topic, observation)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (thread_id, source_revision) DO NOTHING
            RETURNING {_COLUMNS}
            """,
            (uuid4(), user_id, thread_id, source_revision, topic, observation),
        ).fetchone()
        if row is None:
            row = connection.execute(
                f"""
                SELECT {_COLUMNS} FROM user_memory
                WHERE user_id = %s AND thread_id = %s AND source_revision = %s
                """,
                (user_id, thread_id, source_revision),
            ).fetchone()
        if row is None:
            raise MemoryNotFound
    return MemoryRecord(*row)


def get_memory(user_id: str, memory_id: UUID) -> MemoryRecord:
    """读取属于当前用户的指定记录，包括尚待审核的候选。"""
    with _connection() as connection:
        row = connection.execute(
            f"SELECT {_COLUMNS} FROM user_memory WHERE id = %s AND user_id = %s",
            (memory_id, user_id),
        ).fetchone()
    if row is None:
        raise MemoryNotFound
    return MemoryRecord(*row)


def apply_review(
    user_id: str, current: MemoryRecord, *, status: MemoryStatus, kind: MemoryKind,
    topic: str, observation: str, action: str, reason: str | None,
) -> MemoryRecord:
    """有条件地提交审核决定，并在同一事务保留审阅前的内容。"""
    previous = {
        "revision": current.revision,
        "status": current.status,
        "kind": current.kind,
        "topic": current.topic,
        "observation": current.observation,
        "action": action,
        "reason": reason,
        "updated_at": current.updated_at.isoformat(),
    }
    with _connection() as connection:
        row = connection.execute(
            f"""
            UPDATE user_memory
            SET status = %s, kind = %s, topic = %s, observation = %s,
                revision = revision + 1, updated_at = now(),
                revision_history = revision_history || %s
            WHERE id = %s AND user_id = %s AND revision = %s
            RETURNING {_COLUMNS}
            """,
            (status, kind, topic, observation, Jsonb([previous]), current.id, user_id, current.revision),
        ).fetchone()
        if row is None:
            owned = connection.execute(
                "SELECT 1 FROM user_memory WHERE id = %s AND user_id = %s",
                (current.id, user_id),
            ).fetchone()
            if owned is None:
                raise MemoryNotFound
            raise MemoryConflict("记忆候选已更新，请重新读取后再决定。")
    return MemoryRecord(*row)


def list_confirmed_memories(user_id: str) -> list[MemoryRecord]:
    """列出已确认、可供该用户查看的记录，最新在前。"""
    with _connection() as connection:
        rows = connection.execute(
            f"""
            SELECT {_COLUMNS} FROM user_memory
            WHERE user_id = %s AND status = 'confirmed'
            ORDER BY updated_at DESC, id DESC
            """,
            (user_id,),
        ).fetchall()
    return [MemoryRecord(*row) for row in rows]


def delete_memory(user_id: str, memory_id: UUID) -> None:
    """删除本人的指定记录（REQ-08 删除权），立即生效且不可恢复。

    归属不符或记录不存在一律按未找到处理，不向其他用户泄露记录是否存在。
    """
    with _connection() as connection:
        row = connection.execute(
            "DELETE FROM user_memory WHERE id = %s AND user_id = %s RETURNING id",
            (memory_id, user_id),
        ).fetchone()
        if row is None:
            raise MemoryNotFound


def supersede_conflicting_memories(user_id: str, keeper: MemoryRecord) -> list[UUID]:
    """在确认新记忆后自动识别冲突的旧记忆并标记覆盖，保留完整的审计修订历史。"""
    with _connection() as connection:
        rows = connection.execute(
            f"""
            SELECT {_COLUMNS} FROM user_memory
            WHERE user_id = %s AND status = 'confirmed' AND id <> %s
            ORDER BY updated_at DESC, id DESC
            """,
            (user_id, keeper.id),
        ).fetchall()
        existing = [MemoryRecord(*row) for row in rows]
        conflicts = detect_conflicting_memories(
            keeper.topic, keeper.observation, existing, exclude_id=keeper.id
        )
        superseded_ids: list[UUID] = []
        for conflict in conflicts:
            audit_entry = {
                "revision": conflict.revision,
                "status": conflict.status,
                "kind": conflict.kind,
                "topic": conflict.topic,
                "observation": conflict.observation,
                "action": "superseded",
                "reason": f"被新记忆覆盖：{keeper.topic}",
                "updated_at": conflict.updated_at.isoformat(),
            }
            updated = connection.execute(
                """
                UPDATE user_memory
                SET status = 'rejected', revision = revision + 1, updated_at = now(),
                    revision_history = revision_history || %s
                WHERE id = %s AND user_id = %s AND status = 'confirmed' AND revision = %s
                RETURNING id
                """,
                (Jsonb([audit_entry]), conflict.id, user_id, conflict.revision),
            ).fetchone()
            if updated is not None:
                superseded_ids.append(updated[0])
    return superseded_ids


def update_confirmed_memory(
    user_id: str,
    current: MemoryRecord,
    *,
    topic: str,
    observation: str,
    reason: str | None,
) -> tuple[MemoryRecord, list[UUID]]:
    """直接编辑一条已确认的长期记忆（乐观锁校验），并同步覆盖与之冲突的旧记忆。"""
    if current.status != "confirmed":
        raise MemoryConflict("仅支持直接编辑已确认的个人记忆。")
    previous = {
        "revision": current.revision,
        "status": current.status,
        "kind": current.kind,
        "topic": current.topic,
        "observation": current.observation,
        "action": "edit",
        "reason": reason,
        "updated_at": current.updated_at.isoformat(),
    }
    with _connection() as connection:
        row = connection.execute(
            f"""
            UPDATE user_memory
            SET topic = %s, observation = %s, revision = revision + 1, updated_at = now(),
                revision_history = revision_history || %s
            WHERE id = %s AND user_id = %s AND status = 'confirmed' AND revision = %s
            RETURNING {_COLUMNS}
            """,
            (topic, observation, Jsonb([previous]), current.id, user_id, current.revision),
        ).fetchone()
        if row is None:
            owned = connection.execute(
                "SELECT 1 FROM user_memory WHERE id = %s AND user_id = %s",
                (current.id, user_id),
            ).fetchone()
            if owned is None:
                raise MemoryNotFound
            raise MemoryConflict("记忆已更新，请刷新后再编辑。")
        saved = MemoryRecord(*row)

        other_rows = connection.execute(
            f"""
            SELECT {_COLUMNS} FROM user_memory
            WHERE user_id = %s AND status = 'confirmed' AND id <> %s
            ORDER BY updated_at DESC, id DESC
            """,
            (user_id, saved.id),
        ).fetchall()
        conflicts = detect_conflicting_memories(
            saved.topic, saved.observation, [MemoryRecord(*r) for r in other_rows], exclude_id=saved.id
        )
        superseded_ids: list[UUID] = []
        for conflict in conflicts:
            audit_entry = {
                "revision": conflict.revision,
                "status": conflict.status,
                "kind": conflict.kind,
                "topic": conflict.topic,
                "observation": conflict.observation,
                "action": "superseded",
                "reason": f"被编辑后的记忆覆盖：{saved.topic}",
                "updated_at": conflict.updated_at.isoformat(),
            }
            updated = connection.execute(
                """
                UPDATE user_memory
                SET status = 'rejected', revision = revision + 1, updated_at = now(),
                    revision_history = revision_history || %s
                WHERE id = %s AND user_id = %s AND status = 'confirmed' AND revision = %s
                RETURNING id
                """,
                (Jsonb([audit_entry]), conflict.id, user_id, conflict.revision),
            ).fetchone()
            if updated is not None:
                superseded_ids.append(updated[0])
    return saved, superseded_ids


def relevant_observations(user_id: str, utterance: str) -> list[str]:
    """按本次发言命中的主题词与时间衰减权重，选取最相关的已确认记录。"""
    with _connection() as connection:
        rows = connection.execute(
            f"""
            SELECT {_COLUMNS} FROM user_memory
            WHERE user_id = %s AND status = 'confirmed'
                AND strpos(lower(%s), lower(topic)) > 0
            ORDER BY lower(topic), updated_at DESC, id DESC
            """,
            (user_id, utterance),
        ).fetchall()
    return rank_observations_with_decay([MemoryRecord(*row) for row in rows], utterance, limit=3)
