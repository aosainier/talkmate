"""在 PostgreSQL 中读取会话快照，按归属和版本提交一轮聊天，并管理复盘、分析、评分与模拟练习存档。"""

from dataclasses import dataclass
from datetime import datetime
from typing import Literal
from uuid import NAMESPACE_OID, UUID, uuid5

import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb

from app.chat import ARCHIVE_PAGE_SIZE, CHAT_CONTEXT_LIMIT
from app.core.db import DatabaseNotConfiguredError, get_connection


@dataclass(frozen=True)
class StoredMessage:
    """一条可在历史接口展示，也可用于还原对话上下文的消息。"""

    role: Literal["user", "assistant"]
    content: str
    citations: list[dict] | None = None


@dataclass(frozen=True)
class SessionHistory:
    """同一数据库快照中的历史消息和已提交的轮次版本。"""

    revision: int
    messages: list[StoredMessage]
    regenerate_turn_id: UUID | None = None


@dataclass(frozen=True)
class StreamTurn:
    assistant_id: int
    replayable: bool
    reply: str
    legacy: bool = False


def _legacy_turn_id(thread_id: str, assistant_id: int) -> UUID:
    return uuid5(NAMESPACE_OID, f"talkmate:{thread_id}:{assistant_id}")


@dataclass(frozen=True)
class SessionSummary:
    id: str
    title: str
    updated_at: datetime
    candidate_id: UUID | None


class SessionNotFound(RuntimeError):
    """当前用户无法访问指定会话。"""


class SessionChanged(RuntimeError):
    """另一轮聊天在当前回复生成期间先提交了会话。"""


class ChatStorageUnavailable(RuntimeError):
    """PostgreSQL 暂时无法读写会话。"""


def list_sessions(user_id: str) -> list[SessionSummary]:
    """查询当前账号的会话目录，以便从其他设备恢复。"""
    try:
        with get_connection() as connection:
            rows = connection.execute(
                """
                SELECT s.thread_id, first_message.title,
                       COALESCE(last_message.created_at, s.created_at) AS updated_at,
                       candidate.id
                FROM chat_sessions s
                LEFT JOIN LATERAL (
                    SELECT left(content, 120) AS title FROM chat_messages
                    WHERE thread_id = s.thread_id AND role = 'user' ORDER BY id LIMIT 1
                ) first_message ON TRUE
                LEFT JOIN LATERAL (
                    SELECT created_at FROM chat_messages
                    WHERE thread_id = s.thread_id ORDER BY id DESC LIMIT 1
                ) last_message ON TRUE
                LEFT JOIN LATERAL (
                    SELECT id FROM user_memory WHERE user_id = s.user_id AND thread_id = s.thread_id
                      AND status = 'candidate' ORDER BY updated_at DESC, id DESC LIMIT 1
                ) candidate ON TRUE
                WHERE s.user_id = %s AND s.deleted_at IS NULL
                ORDER BY updated_at DESC, s.thread_id
                """,
                (user_id,),
            ).fetchall()
    except (DatabaseNotConfiguredError, psycopg.Error) as exc:
        raise ChatStorageUnavailable from exc
    return [
        SessionSummary(thread_id, " ".join((title or "").split())[:24] or "新会话", updated_at, candidate_id)
        for thread_id, title, updated_at, candidate_id in rows
    ]


def soft_delete_session(thread_id: str, user_id: str) -> None:
    """标记本人的会话已删除，即使它的首轮消息尚未提交。"""
    try:
        with get_connection() as connection:
            row = connection.execute(
                """
                INSERT INTO chat_sessions (thread_id, user_id, deleted_at)
                VALUES (%s, %s, now())
                ON CONFLICT (thread_id) DO UPDATE
                    SET deleted_at = COALESCE(chat_sessions.deleted_at, EXCLUDED.deleted_at)
                    WHERE chat_sessions.user_id = EXCLUDED.user_id
                RETURNING thread_id
                """,
                (thread_id, user_id),
            ).fetchone()
            if row is None:
                raise SessionNotFound
    except (DatabaseNotConfiguredError, psycopg.Error) as exc:
        raise ChatStorageUnavailable from exc


def _lock_live_session(
    connection: psycopg.Connection, thread_id: str, user_id: str | None, *, create: bool = False,
) -> int:
    """串行化会话写入和软删除，可按需建立尚未保存的会话。"""
    select = """
        SELECT revision FROM chat_sessions
        WHERE thread_id = %s AND user_id IS NOT DISTINCT FROM %s AND deleted_at IS NULL
        FOR UPDATE
    """
    row = connection.execute(select, (thread_id, user_id)).fetchone()
    if row is None and create:
        if user_id is not None:
            connection.execute("INSERT INTO users (id) VALUES (%s) ON CONFLICT (id) DO NOTHING", (user_id,))
        connection.execute(
            """
            INSERT INTO chat_sessions (thread_id, user_id)
            VALUES (%s, %s) ON CONFLICT (thread_id) DO NOTHING
            """,
            (thread_id, user_id),
        )
        row = connection.execute(select, (thread_id, user_id)).fetchone()
    if row is None:
        raise SessionNotFound
    return row[0]


def read_history(
    thread_id: str,
    user_id: str | None,
    *,
    limit: int | None = CHAT_CONTEXT_LIMIT,
    require_existing: bool = False,
) -> SessionHistory:
    """在同一快照读取会话版本和最近消息，显式传 None 时读取完整历史。"""
    try:
        with get_connection() as connection:
            rows = connection.execute(
                """
                SELECT s.user_id, s.revision, m.role, m.content, m.stream_turn_id, m.id, s.deleted_at, m.citations
                FROM chat_sessions s
                LEFT JOIN LATERAL (
                    SELECT id, role, content, stream_turn_id, citations FROM chat_messages
                    WHERE thread_id = s.thread_id AND s.user_id IS NOT DISTINCT FROM %s
                      AND s.deleted_at IS NULL
                    ORDER BY id DESC LIMIT %s
                ) m ON TRUE
                WHERE s.thread_id = %s
                ORDER BY m.id
                """,
                (user_id, limit, thread_id),
            ).fetchall()
    except (DatabaseNotConfiguredError, psycopg.Error) as exc:
        raise ChatStorageUnavailable from exc

    if not rows:
        if require_existing:
            raise SessionNotFound
        return SessionHistory(revision=0, messages=[])
    owner, revision, *_ = rows[0]
    if owner != user_id or rows[0][6] is not None:
        raise SessionNotFound
    turn_id = None
    if user_id is not None and len(rows) >= 2 and rows[-2][2] == "user" and rows[-1][2] == "assistant":
        turn_id = rows[-1][4] or _legacy_turn_id(thread_id, rows[-1][5])
    return SessionHistory(
        revision=revision,
        messages=[
            StoredMessage(
                role,
                content,
                citations if isinstance(citations, list) and citations else None,
            )
            for _, _, role, content, _, _, _, citations in rows
            if role is not None
        ],
        regenerate_turn_id=turn_id,
    )


def append_turn(
    thread_id: str,
    user_id: str | None,
    expected_revision: int,
    user_message: str,
    assistant_message: str,
    *,
    stream_turn_id: UUID | None = None,
    stream_replaceable: bool = False,
    replace_assistant_id: int | None = None,
    replace_legacy: bool = False,
    citations: list[dict] | None = None,
    update_citations: bool = True,
) -> int:
    """校验归属和会话版本后，在一个短事务内保存一问一答，返回新的会话版本号。"""
    citations_json = Jsonb(citations) if citations else None
    try:
        with get_connection() as connection:
            revision = _lock_live_session(connection, thread_id, user_id, create=True)
            if revision != expected_revision:
                raise SessionChanged

            if replace_assistant_id is None:
                connection.execute(
                    """
                    INSERT INTO chat_messages (thread_id, role, content, stream_turn_id, stream_replaceable, citations)
                    VALUES (%s, 'user', %s, NULL, FALSE, NULL), (%s, 'assistant', %s, %s, %s, %s)
                    """,
                    (
                        thread_id,
                        user_message,
                        thread_id,
                        assistant_message,
                        stream_turn_id,
                        stream_replaceable,
                        citations_json,
                    ),
                )
            else:
                updated = connection.execute(
                    """
                    UPDATE chat_messages
                    SET content = %s,
                        stream_turn_id = %s,
                        created_at = now(),
                        citations = CASE WHEN %s THEN %s ELSE citations END
                    WHERE thread_id = %s AND id = %s AND stream_turn_id IS NOT DISTINCT FROM %s
                      AND role = 'assistant' AND stream_replaceable = %s
                      AND id = (SELECT max(id) FROM chat_messages WHERE thread_id = %s)
                    """,
                    (
                        assistant_message,
                        stream_turn_id,
                        update_citations,
                        citations_json,
                        thread_id,
                        replace_assistant_id,
                        None if replace_legacy else stream_turn_id,
                        stream_replaceable,
                        thread_id,
                    ),
                )
                if updated.rowcount != 1:
                    raise SessionChanged
            new_revision = connection.execute(
                """
                UPDATE chat_sessions SET revision = revision + 1
                WHERE thread_id = %s RETURNING revision
                """,
                (thread_id,),
            ).fetchone()
    except (DatabaseNotConfiguredError, psycopg.Error) as exc:
        raise ChatStorageUnavailable from exc
    return new_revision[0]


def stream_turn(
    thread_id: str, user_id: str, revision: int, turn_id: UUID, message: str, *, allow_protected: bool = False
) -> StreamTurn | None:
    """Check the logical turn ID against the owned session and its last committed pair."""
    try:
        with get_connection() as connection:
            row = connection.execute(
                """
                SELECT s.revision, a.id, a.stream_replaceable,
                       a.id = (SELECT max(id) FROM chat_messages WHERE thread_id = s.thread_id),
                       previous.content, a.content, s.deleted_at
                FROM chat_sessions s
                LEFT JOIN chat_messages a ON a.thread_id = s.thread_id AND a.stream_turn_id = %s
                    AND s.deleted_at IS NULL
                LEFT JOIN LATERAL (
                    SELECT content FROM chat_messages WHERE thread_id = s.thread_id
                    AND id < a.id AND role = 'user' ORDER BY id DESC LIMIT 1
                ) previous ON TRUE
                WHERE s.thread_id = %s AND s.user_id = %s
                """,
                (turn_id, thread_id, user_id),
            ).fetchone()
            if row is not None and row[6] is not None:
                raise SessionNotFound
            if row is not None and row[0] == revision and row[1] is None and allow_protected:
                # Older JSON replies have no turn id. Resolve only the latest owned pair.
                legacy = connection.execute(
                    """
                    SELECT m.id, m.role, m.content, m.stream_turn_id
                    FROM chat_sessions s JOIN chat_messages m ON m.thread_id = s.thread_id
                    WHERE s.thread_id = %s AND s.user_id = %s AND s.revision = %s
                      AND s.deleted_at IS NULL
                    ORDER BY m.id DESC LIMIT 2
                    """,
                    (thread_id, user_id, revision),
                ).fetchall()
                if len(legacy) == 2:
                    (last_id, last_role, last_reply, last_turn), (_, prior_role, prior_text, _) = legacy
                    if (last_role == "assistant" and prior_role == "user" and last_turn is None
                            and prior_text == message and turn_id == _legacy_turn_id(thread_id, last_id)):
                        return StreamTurn(last_id, False, last_reply, legacy=True)
    except (DatabaseNotConfiguredError, psycopg.Error) as exc:
        raise ChatStorageUnavailable from exc

    if row is None:
        if revision != 0:
            raise SessionChanged
        return None
    current_revision, assistant_id, replaceable, latest, original, reply, _ = row
    if current_revision != revision:
        raise SessionChanged
    if assistant_id is None:
        return None
    if not latest or original != message or (not replaceable and not allow_protected):
        raise SessionChanged
    return StreamTurn(assistant_id, replaceable, reply)


@dataclass(frozen=True)
class StoredReview:
    """一条已存档的聊天复盘。"""

    id: int
    thread_id: str
    mode: str
    focused_topic: str | None
    summary: str
    detail: dict
    created_at: datetime


def store_review(
    thread_id: str,
    user_id: str,
    source_revision: int,
    review: dict,
) -> StoredReview:
    """把结构化复盘存档到会话名下（REQ-03"复盘结果可存档"）。"""
    try:
        with get_connection() as connection:
            _lock_live_session(connection, thread_id, user_id)
            row = connection.execute(
                """
                INSERT INTO chat_reviews
                    (thread_id, user_id, source_revision, mode, focused_topic, summary, detail)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                RETURNING id, thread_id, mode, focused_topic, summary, detail, created_at
                """,
                (
                    thread_id,
                    user_id,
                    source_revision,
                    review["mode"],
                    review.get("focused_topic"),
                    review["summary"],
                    Jsonb(review),
                ),
            ).fetchone()
    except (DatabaseNotConfiguredError, psycopg.Error) as exc:
        raise ChatStorageUnavailable from exc
    return StoredReview(*row)


def _list_archive_rows(
    table: str, columns: tuple[str, ...], thread_id: str, user_id: str | None, limit: int, offset: int,
) -> list[tuple]:
    """在同一快照校验会话归属并读取一页，页为空时仍能判定归属。"""
    statement = sql.SQL("""
        SELECT s.user_id, page.*
        FROM chat_sessions s
        LEFT JOIN LATERAL (
            SELECT {columns}
            FROM {table} a
            WHERE a.thread_id = s.thread_id AND s.user_id IS NOT DISTINCT FROM %s
              AND a.user_id IS NOT DISTINCT FROM s.user_id
            ORDER BY a.id DESC
            LIMIT %s OFFSET %s
        ) page ON TRUE
        WHERE s.thread_id = %s AND s.deleted_at IS NULL
        ORDER BY page.id DESC
    """).format(
        columns=sql.SQL(", ").join(sql.Identifier(column) for column in columns),
        table=sql.Identifier(table),
    )
    try:
        with get_connection() as connection:
            rows = connection.execute(statement, (user_id, limit, offset, thread_id)).fetchall()
    except (DatabaseNotConfiguredError, psycopg.Error) as exc:
        raise ChatStorageUnavailable from exc
    if not rows or rows[0][0] != user_id:
        raise SessionNotFound
    return [row[1:] for row in rows if row[1] is not None]


def list_reviews(
    thread_id: str, user_id: str | None, *, limit: int = ARCHIVE_PAGE_SIZE, offset: int = 0,
) -> list[StoredReview]:
    """按归属分页列出会话的存档复盘，最新在前。"""
    rows = _list_archive_rows(
        "chat_reviews", ("id", "thread_id", "mode", "focused_topic", "summary", "detail", "created_at"),
        thread_id, user_id, limit, offset,
    )
    return [StoredReview(*row) for row in rows]


@dataclass(frozen=True)
class StoredAnalysis:
    """一条已存档的沟通分析结论（REQ-04：不含外部聊天原文）。"""

    id: int
    thread_id: str
    source: str
    limited: bool
    conclusion: dict
    created_at: datetime


def store_analysis(
    thread_id: str,
    user_id: str,
    source_revision: int,
    analysis: dict,
) -> StoredAnalysis:
    """把结构化分析结论存档到会话名下；只存结论，外部聊天原文不落库。

    分析轮不写会话消息（REQ-04），因此纯分析的会话可能还没有会话骨架——
    这里按需补建（用户 + 会话行，消息仍为空），再校验归属。
    """
    source = analysis.get("subject")
    if source not in ("talkmate_session", "external_chat"):
        raise ValueError(f"未知的分析来源：{source}")
    try:
        with get_connection() as connection:
            _lock_live_session(connection, thread_id, user_id, create=True)
            row = connection.execute(
                """
                INSERT INTO chat_analyses
                    (thread_id, user_id, source_revision, source, limited, conclusion)
                VALUES (%s, %s, %s, %s, %s, %s)
                RETURNING id, thread_id, source, limited, conclusion, created_at
                """,
                (
                    thread_id,
                    user_id,
                    source_revision,
                    source,
                    bool(analysis.get("limited", False)),
                    Jsonb(analysis),
                ),
            ).fetchone()
    except (DatabaseNotConfiguredError, psycopg.Error) as exc:
        raise ChatStorageUnavailable from exc
    return StoredAnalysis(*row)


def list_analyses(
    thread_id: str, user_id: str | None, *, limit: int = ARCHIVE_PAGE_SIZE, offset: int = 0,
) -> list[StoredAnalysis]:
    """按归属分页列出会话的存档分析，最新在前。"""
    rows = _list_archive_rows(
        "chat_analyses", ("id", "thread_id", "source", "limited", "conclusion", "created_at"),
        thread_id, user_id, limit, offset,
    )
    return [StoredAnalysis(*row) for row in rows]


@dataclass(frozen=True)
class StoredScore:
    """一条已存档的沟通评分结论（REQ-05：只存结论，不含原始材料）。"""

    id: int
    thread_id: str
    scope: str
    conclusion: dict
    created_at: datetime


def store_score(
    thread_id: str,
    user_id: str,
    source_revision: int,
    score: dict,
) -> StoredScore:
    """把结构化评分存档到会话名下；只存结论，评分材料不落库。

    评分轮不写会话消息（与聊天分析同属聊天分析意图），因此纯评分的会话
    可能还没有会话骨架——按需补建（用户 + 会话行，消息仍为空）。
    """
    scope = score.get("scope")
    if scope not in ("single", "long_term"):
        raise ValueError(f"未知的评分范围：{scope}")
    try:
        with get_connection() as connection:
            _lock_live_session(connection, thread_id, user_id, create=True)
            row = connection.execute(
                """
                INSERT INTO chat_scores
                    (thread_id, user_id, source_revision, scope, conclusion)
                VALUES (%s, %s, %s, %s, %s)
                RETURNING id, thread_id, scope, conclusion, created_at
                """,
                (
                    thread_id,
                    user_id,
                    source_revision,
                    scope,
                    Jsonb(score),
                ),
            ).fetchone()
    except (DatabaseNotConfiguredError, psycopg.Error) as exc:
        raise ChatStorageUnavailable from exc
    return StoredScore(*row)


def list_scores(
    thread_id: str, user_id: str | None, *, limit: int = ARCHIVE_PAGE_SIZE, offset: int = 0,
) -> list[StoredScore]:
    """按归属分页列出会话的存档评分，最新在前。"""
    rows = _list_archive_rows(
        "chat_scores", ("id", "thread_id", "scope", "conclusion", "created_at"),
        thread_id, user_id, limit, offset,
    )
    return [StoredScore(*row) for row in rows]


# 长期评分摘要的上限与证据截断长度：控制注入图的 token 体量。
_SCORE_DIGEST_LIMIT = 10
_SCORE_EVIDENCE_SNIPPET = 80


def load_score_digest(user_id: str) -> list[dict]:
    """跨会话读取该用户最近的已存档单次评分摘要，供长期评分使用（REQ-05）。

    只取 scope='single' 的记录（可比口径），最新优先；每条含日期、程序计算的
    综合分和分项（维度/分数/证据摘要）。归属即 user_id，天然按用户隔离。
    """
    try:
        with get_connection() as connection:
            rows = connection.execute(
                """
                SELECT a.conclusion, a.created_at
                FROM chat_scores a JOIN chat_sessions s USING (thread_id)
                WHERE a.user_id = %s AND a.scope = 'single' AND s.deleted_at IS NULL
                ORDER BY a.id DESC
                LIMIT %s
                """,
                (user_id, _SCORE_DIGEST_LIMIT),
            ).fetchall()
    except (DatabaseNotConfiguredError, psycopg.Error) as exc:
        raise ChatStorageUnavailable from exc
    digest = []
    for conclusion, created_at in rows:
        items = [
            {
                "dimension": item.get("dimension"),
                "score": item.get("score"),
                "evidence": str(item.get("evidence") or "")[:_SCORE_EVIDENCE_SNIPPET],
            }
            for item in conclusion.get("items") or []
        ]
        digest.append(
            {
                "date": created_at.date().isoformat(),
                "overall": conclusion.get("overall"),
                "items": items,
            }
        )
    return digest


class SimulationExists(RuntimeError):
    """该会话已有一个进行中的模拟练习。"""


@dataclass(frozen=True)
class StoredSimulation:
    """一次模拟练习的配置与状态（REQ-06；review 仅结束时存在）。"""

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
    created_at: datetime
    finished_at: datetime | None


def store_simulation(
    thread_id: str,
    user_id: str | None,
    source_revision: int,
    event: dict,
) -> StoredSimulation:
    """把开始事件中的模拟配置存档为进行中的练习（每个会话仅一个）。

    前置检查 + 库层 partial unique index 双保险（并发时后者兜底）。
    """
    mode = event.get("mode")
    if mode not in ("immersive", "coach"):
        raise ValueError(f"未知的模拟模式：{mode}")
    try:
        with get_connection() as connection:
            _lock_live_session(connection, thread_id, user_id)
            active = connection.execute(
                """
                SELECT id FROM simulations
                WHERE thread_id = %s AND status = 'active'
                """,
                (thread_id,),
            ).fetchone()
            if active is not None:
                raise SimulationExists
            row = connection.execute(
                """
                INSERT INTO simulations
                    (thread_id, user_id, source_revision, scenario_type,
                     scenario, persona, user_role, goal, mode, status)
                SELECT thread_id, user_id, %s, %s, %s, %s, %s, %s, %s, 'active'
                FROM chat_sessions
                WHERE thread_id = %s AND user_id IS NOT DISTINCT FROM %s
                RETURNING id, thread_id, scenario_type, scenario, persona,
                          user_role, goal, mode, status, review, created_at, finished_at
                """,
                (
                    source_revision,
                    event["scenario_type"],
                    event["scenario"],
                    event["persona"],
                    event.get("user_role", ""),
                    event.get("goal", ""),
                    mode,
                    thread_id,
                    user_id,
                ),
            ).fetchone()
            if row is None:
                raise SessionNotFound
    except (DatabaseNotConfiguredError, psycopg.Error) as exc:
        raise ChatStorageUnavailable from exc
    return StoredSimulation(*row)


def load_active_simulation(thread_id: str, user_id: str | None) -> dict | None:
    """读取当前用户会话进行中的模拟配置。"""
    try:
        with get_connection() as connection:
            row = connection.execute(
                """
                SELECT a.id, a.scenario_type, a.scenario, a.persona, a.user_role, a.goal, a.mode
                FROM simulations a JOIN chat_sessions s USING (thread_id)
                WHERE a.thread_id = %s AND a.user_id IS NOT DISTINCT FROM %s
                  AND a.status = 'active' AND s.deleted_at IS NULL
                ORDER BY a.id DESC
                LIMIT 1
                """,
                (thread_id, user_id),
            ).fetchone()
    except (DatabaseNotConfiguredError, psycopg.Error) as exc:
        raise ChatStorageUnavailable from exc
    if row is None:
        return None
    keys = ("id", "scenario_type", "scenario", "persona", "user_role", "goal", "mode")
    return dict(zip(keys, row))


def update_simulation_mode(thread_id: str, user_id: str | None, mode: str) -> None:
    """切换进行中练习的模式（immersive <-> coach）。"""
    if mode not in ("immersive", "coach"):
        raise ValueError(f"未知的模拟模式：{mode}")
    try:
        with get_connection() as connection:
            connection.execute(
                """
                UPDATE simulations a SET mode = %s
                WHERE a.thread_id = %s AND a.user_id IS NOT DISTINCT FROM %s AND a.status = 'active'
                  AND EXISTS (
                      SELECT 1 FROM chat_sessions s
                      WHERE s.thread_id = a.thread_id AND s.deleted_at IS NULL FOR UPDATE
                  )
                """,
                (mode, thread_id, user_id),
            )
    except (DatabaseNotConfiguredError, psycopg.Error) as exc:
        raise ChatStorageUnavailable from exc


def finish_simulation(thread_id: str, user_id: str | None, review: dict | None) -> None:
    """结束进行中的练习并写入场景化复盘；没有进行中练习时静默返回。"""
    try:
        with get_connection() as connection:
            connection.execute(
                """
                UPDATE simulations a
                SET status = 'finished', review = %s, finished_at = now()
                WHERE a.thread_id = %s AND a.user_id IS NOT DISTINCT FROM %s AND a.status = 'active'
                  AND EXISTS (
                      SELECT 1 FROM chat_sessions s
                      WHERE s.thread_id = a.thread_id AND s.deleted_at IS NULL FOR UPDATE
                  )
                """,
                (Jsonb(review) if review is not None else None, thread_id, user_id),
            )
    except (DatabaseNotConfiguredError, psycopg.Error) as exc:
        raise ChatStorageUnavailable from exc


def list_simulations(
    thread_id: str, user_id: str | None, *, limit: int = ARCHIVE_PAGE_SIZE, offset: int = 0,
) -> list[StoredSimulation]:
    """按归属分页列出会话的模拟练习及复盘，最新在前。"""
    rows = _list_archive_rows(
        "simulations",
        (
            "id", "thread_id", "scenario_type", "scenario", "persona", "user_role", "goal",
            "mode", "status", "review", "created_at", "finished_at",
        ),
        thread_id, user_id, limit, offset,
    )
    return [StoredSimulation(*row) for row in rows]


# 成长时间线（REQ-08）每类记录的取数上限与汇总条数上限。
_GROWTH_PER_KIND = 30


def load_growth_timeline(user_id: str) -> list[dict]:
    """按用户汇总三类成长记录（已确认 Memory/评分/模拟练习），供文字时间线。

    只读、跨会话、按 user_id 隔离；未确认的候选观察不出现在轨迹里。
    返回统一形状的 dict 列表（date/kind/title/detail），最新在前。
    """
    try:
        with get_connection() as connection:
            memory_rows = connection.execute(
                """
                SELECT updated_at, topic, observation FROM user_memory
                WHERE user_id = %s AND status = 'confirmed'
                ORDER BY updated_at DESC LIMIT %s
                """,
                (user_id, _GROWTH_PER_KIND),
            ).fetchall()
            score_rows = connection.execute(
                """
                SELECT a.created_at, a.scope, a.conclusion
                FROM chat_scores a JOIN chat_sessions s USING (thread_id)
                WHERE a.user_id = %s AND s.deleted_at IS NULL ORDER BY a.created_at DESC LIMIT %s
                """,
                (user_id, _GROWTH_PER_KIND),
            ).fetchall()
            simulation_rows = connection.execute(
                """
                SELECT a.created_at, a.scenario_type, a.mode, a.status, a.review
                FROM simulations a JOIN chat_sessions s USING (thread_id)
                WHERE a.user_id = %s AND s.deleted_at IS NULL ORDER BY a.created_at DESC LIMIT %s
                """,
                (user_id, _GROWTH_PER_KIND),
            ).fetchall()
    except (DatabaseNotConfiguredError, psycopg.Error) as exc:
        raise ChatStorageUnavailable from exc

    records: list[dict] = []
    for updated_at, topic, observation in memory_rows:
        records.append(
            {
                "date": updated_at.date().isoformat(),
                "kind": "memory",
                "title": topic,
                "detail": observation,
            }
        )
    for created_at, scope, conclusion in score_rows:
        label = "单次评分" if scope == "single" else "长期评分"
        overall = conclusion.get("overall")
        items = "；".join(
            f"{item.get('dimension')} {item.get('score')}分"
            for item in conclusion.get("items") or []
        )
        overall_text = f" 综合 {overall}/5" if isinstance(overall, (int, float)) else ""
        records.append(
            {
                "date": created_at.date().isoformat(),
                "kind": "score",
                "title": f"{label}{overall_text}",
                "detail": items or "（无分项）",
            }
        )
    for created_at, scenario_type, mode, status, review in simulation_rows:
        mode_label = "教练模式" if mode == "coach" else "沉浸模式"
        detail = ""
        if review:
            detail = str(review.get("goal_assessment") or review.get("summary") or "")
        elif status == "active":
            detail = "进行中"
        records.append(
            {
                "date": created_at.date().isoformat(),
                "kind": "simulation",
                "title": f"《{scenario_type}》（{mode_label}）",
                "detail": detail,
            }
        )
    records.sort(key=lambda item: item["date"], reverse=True)
    return records[:_GROWTH_PER_KIND]


_ARCHIVE_TABLES = (
    ("reviews", "chat_reviews"),
    ("analyses", "chat_analyses"),
    ("scores", "chat_scores"),
    ("simulations", "simulations"),
)


def _archive_target(table: str) -> sql.Composed:
    target = sql.SQL("{} WHERE user_id = %s AND thread_id = %s").format(sql.Identifier(table))
    if table == "simulations":
        target += sql.SQL(" AND status = 'finished'")
    return target


def _require_archive_owner(connection: psycopg.Connection, thread_id: str, user_id: str) -> None:
    owned = connection.execute(
        "SELECT 1 FROM chat_sessions WHERE thread_id = %s AND user_id = %s",
        (thread_id, user_id),
    ).fetchone()
    if owned is None:
        raise SessionNotFound


def preview_archives(thread_id: str, user_id: str) -> dict[str, list[int]]:
    """为受信任操作者选出这次可确认删除的会话存档 ID。"""
    try:
        with get_connection() as connection:
            _require_archive_owner(connection, thread_id, user_id)
            return {
                kind: [row[0] for row in connection.execute(
                    sql.SQL("SELECT id FROM ") + _archive_target(table) + sql.SQL(" ORDER BY id"),
                    (user_id, thread_id),
                ).fetchall()]
                for kind, table in _ARCHIVE_TABLES
            }
    except (DatabaseNotConfiguredError, psycopg.Error) as exc:
        raise ChatStorageUnavailable from exc


def delete_archives(thread_id: str, user_id: str, archive_ids: dict[str, list[int]]) -> dict[str, int]:
    """在同一事务中删除已确认的记录，保留预览后新增的记录和进行中练习。"""
    try:
        with get_connection() as connection:
            _require_archive_owner(connection, thread_id, user_id)
            deleted = {}
            for kind, table in _ARCHIVE_TABLES:
                ids = archive_ids.get(kind, [])
                deleted[kind] = 0
                if ids:
                    deleted[kind] = connection.execute(
                        sql.SQL("DELETE FROM ") + _archive_target(table) + sql.SQL(" AND id = ANY(%s)"),
                        (user_id, thread_id, ids),
                    ).rowcount
            return deleted
    except (DatabaseNotConfiguredError, psycopg.Error) as exc:
        raise ChatStorageUnavailable from exc
