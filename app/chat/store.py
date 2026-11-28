"""在 PostgreSQL 中读取会话快照，按归属和版本提交一轮聊天。"""

from dataclasses import dataclass
from typing import Literal

import psycopg

from app.core.db import DatabaseNotConfiguredError, get_connection


@dataclass(frozen=True)
class StoredMessage:
    """一条可在历史接口展示，也可用于还原对话上下文的消息。"""

    role: Literal["user", "assistant"]
    content: str


@dataclass(frozen=True)
class SessionHistory:
    """同一数据库快照中的历史消息和已提交的轮次版本。"""

    revision: int
    messages: list[StoredMessage]


class SessionNotFound(RuntimeError):
    """请求用户与该会话的归属不符。"""


class SessionChanged(RuntimeError):
    """另一轮聊天在当前回复生成期间先提交了会话。"""


class ChatStorageUnavailable(RuntimeError):
    """PostgreSQL 暂时无法读写会话。"""


def read_history(thread_id: str, user_id: str | None) -> SessionHistory:
    """同一条查询读取会话版本和当前用户可见的全部消息。"""
    try:
        with get_connection() as connection:
            rows = connection.execute(
                """
                SELECT s.user_id, s.revision, m.role, m.content
                FROM chat_sessions s
                LEFT JOIN chat_messages m
                    ON m.thread_id = s.thread_id AND s.user_id IS NOT DISTINCT FROM %s
                WHERE s.thread_id = %s
                ORDER BY m.id
                """,
                (user_id, thread_id),
            ).fetchall()
    except (DatabaseNotConfiguredError, psycopg.Error) as exc:
        raise ChatStorageUnavailable from exc

    if not rows:
        return SessionHistory(revision=0, messages=[])
    owner, revision, _, _ = rows[0]
    if owner != user_id:
        raise SessionNotFound
    return SessionHistory(
        revision=revision,
        messages=[StoredMessage(role, content) for _, _, role, content in rows if role is not None],
    )


def append_turn(
    thread_id: str,
    user_id: str | None,
    expected_revision: int,
    user_message: str,
    assistant_message: str,
) -> None:
    """校验归属和会话版本后，在一个短事务内保存一问一答。"""
    try:
        with get_connection() as connection:
            if user_id is not None:
                connection.execute(
                    "INSERT INTO users (id) VALUES (%s) ON CONFLICT (id) DO NOTHING",
                    (user_id,),
                )
            connection.execute(
                """
                INSERT INTO chat_sessions (thread_id, user_id)
                VALUES (%s, %s) ON CONFLICT (thread_id) DO NOTHING
                """,
                (thread_id, user_id),
            )
            owner, revision = connection.execute(
                "SELECT user_id, revision FROM chat_sessions WHERE thread_id = %s FOR UPDATE",
                (thread_id,),
            ).fetchone()
            if owner != user_id:
                raise SessionNotFound
            if revision != expected_revision:
                raise SessionChanged

            connection.execute(
                """
                INSERT INTO chat_messages (thread_id, role, content)
                VALUES (%s, 'user', %s), (%s, 'assistant', %s)
                """,
                (thread_id, user_message, thread_id, assistant_message),
            )
            connection.execute(
                "UPDATE chat_sessions SET revision = revision + 1 WHERE thread_id = %s",
                (thread_id,),
            )
    except (DatabaseNotConfiguredError, psycopg.Error) as exc:
        raise ChatStorageUnavailable from exc
