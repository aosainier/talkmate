"""管理公共案例的独立授权、人工审核和脱敏思路检索。"""

import re
from contextlib import contextmanager
from dataclasses import dataclass
from math import fsum
from typing import Literal
from uuid import UUID, uuid4

import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb

from app.core.config import get_settings
from app.core.db import DatabaseNotConfiguredError, get_connection
from app.rag.embedder import EMBEDDING_DIMENSIONS, EmbeddingError, embed_query, get_embedder
from app.rag.store import MIN_KNOWLEDGE_SCORE, candidate_rows, has_candidates, unit_vector


CaseStatus = Literal["pending", "approved", "rejected"]
_DIRECT_IDENTIFIERS = re.compile(
    r"[@＠]|(?:https?://|www\.)|(?:\d[\s().\-]*){7,}|"
    r"(?:微信号|手机号|身份证号|QQ号)\s*[:：]",
    re.IGNORECASE,
)
_CASE_CANDIDATES = sql.SQL("""
    SELECT p.summary, p.embedding, p.embedding_normalized
    FROM public_cases p JOIN user_memory m ON m.id = p.memory_id
    WHERE p.status = 'approved' AND p.dim = %s AND p.embed_model = %s
      AND p.memory_revision = m.revision AND m.kind = 'learning_case' AND m.status = 'confirmed'
""")


class PublicCaseNotFound(RuntimeError):
    """指定案例或本人记忆不存在。"""


class PublicCaseConflict(RuntimeError):
    """当前授权、隐私或审核状态不允许本次操作。"""


class PublicCaseUnavailable(RuntimeError):
    """案例库或向量服务暂不可用。"""


@dataclass(frozen=True)
class PublicCase:
    """供人工审核的独立摘要，不包含用户信息和个人记忆原文。"""

    id: UUID
    summary: str
    status: CaseStatus


@contextmanager
def _connection():
    """复用项目数据库连接并隐藏底层驱动细节。"""
    try:
        with get_connection() as connection:
            yield connection
    except (DatabaseNotConfiguredError, psycopg.Error) as exc:
        raise PublicCaseUnavailable("公共案例库暂不可用。") from exc


def submit_case(
    user_id: str, memory_id: UUID, revision: int, summary: str, *, consent: bool, deidentified: bool,
) -> PublicCase:
    """仅接受本人已确认学习案例的单独授权和脱敏摘要。"""
    if not consent or not deidentified:
        raise PublicCaseConflict("提交前需要单独授权公开使用这份摘要，并确认已完成脱敏。")
    summary = " ".join(summary.split())
    if not summary.isprintable() or not 12 <= len(summary) <= 400 or _DIRECT_IDENTIFIERS.search(summary):
        raise PublicCaseConflict("请提供 12～400 字的脱敏沟通思路，并移除联系方式、证件号和链接。")

    with _connection() as connection:
        memory = connection.execute(
            """
            SELECT revision, kind, status, observation FROM user_memory
            WHERE id = %s AND user_id = %s FOR SHARE
            """,
            (memory_id, user_id),
        ).fetchone()
        if memory is None:
            raise PublicCaseNotFound("找不到这条本人记忆。")
        seen_revision, kind, status, observation = memory
        if (seen_revision, kind, status) != (revision, "learning_case", "confirmed"):
            raise PublicCaseConflict("仅能提交本人已确认的学习案例，并使用当前确认版本。")
        if " ".join(observation.split()) in summary:
            raise PublicCaseConflict("请将私人观察改写为可独立理解的沟通方法。")
        submitted = connection.execute(
            """
            INSERT INTO public_cases (id, memory_id, memory_revision, summary, author_deidentified)
            VALUES (%s, %s, %s, %s, TRUE)
            ON CONFLICT (memory_id) DO NOTHING
            RETURNING id, summary, status
            """,
            (uuid4(), memory_id, revision, summary),
        ).fetchone()
        if submitted is not None:
            return PublicCase(*submitted)
        existing = connection.execute(
            "SELECT id, summary, status FROM public_cases WHERE memory_id = %s AND memory_revision = %s",
            (memory_id, revision),
        ).fetchone()
        if existing is None or existing[1] != summary:
            raise PublicCaseConflict("已有提交记录，请核对或先撤回后再提交。")
        return PublicCase(*existing)


def list_pending_cases(limit: int = 50) -> list[PublicCase]:
    """为人工审核列出待处理的脱敏摘要。"""
    with _connection() as connection:
        rows = connection.execute(
            """
            SELECT id, summary, status FROM public_cases WHERE status = 'pending'
            ORDER BY authorized_at, id LIMIT %s
            """,
            (limit,),
        ).fetchall()
    return [PublicCase(*row) for row in rows]


def _embed(text: str) -> list[float]:
    """为经授权的摘要或检索词生成一条有效向量。"""
    try:
        vectors = get_embedder().embed_texts([text])
    except EmbeddingError as exc:
        raise PublicCaseUnavailable("公共案例向量服务暂不可用。") from exc
    normalized = unit_vector(vectors[0]) if len(vectors) == 1 else None
    if normalized is None:
        raise PublicCaseUnavailable("公共案例向量的维度或数值无效。")
    return normalized


def review_case(case_id: UUID, *, approve: bool, verified_deidentified: bool = False) -> PublicCase:
    """人工确认脱敏后向量化，并原子地完成仍有效的待审记录。"""
    if approve and not verified_deidentified:
        raise PublicCaseConflict("批准前请人工检查内容及脱敏情况。")
    with _connection() as connection:
        candidate = connection.execute(
            """
            SELECT p.summary FROM public_cases p JOIN user_memory m ON m.id = p.memory_id
            WHERE p.id = %s AND p.status = 'pending' AND p.memory_revision = m.revision
              AND m.kind = 'learning_case' AND m.status = 'confirmed'
            """,
            (case_id,),
        ).fetchone()
    if candidate is None:
        raise PublicCaseConflict("没有可处理的待审案例。")

    status = "approved" if approve else "rejected"
    model = get_settings().embedding_model if approve else None
    embedding = _embed(candidate[0]) if approve else None
    with _connection() as connection:
        reviewed = connection.execute(
            """
            UPDATE public_cases p SET status = %s, reviewed_at = now(),
                embedding = %s, dim = %s, embed_model = %s, embedding_normalized = %s
            FROM user_memory m
            WHERE p.id = %s AND p.status = 'pending' AND p.memory_id = m.id
              AND p.memory_revision = m.revision AND m.kind = 'learning_case' AND m.status = 'confirmed'
            RETURNING p.id, p.summary, p.status
            """,
            (
                status, Jsonb(embedding) if embedding else None,
                EMBEDDING_DIMENSIONS if embedding else None, model, embedding is not None, case_id,
            ),
        ).fetchone()
    if reviewed is None:
        raise PublicCaseConflict("案例已被审核、撤回或删除。")
    return PublicCase(*reviewed)


def withdraw_case(user_id: str, case_id: UUID) -> None:
    """由本人撤回授权，使案例不再能被审核或检索。"""
    with _connection() as connection:
        removed = connection.execute(
            """
            DELETE FROM public_cases p USING user_memory m
            WHERE p.id = %s AND p.memory_id = m.id AND m.user_id = %s
            """,
            (case_id, user_id),
        )
        if not removed.rowcount:
            raise PublicCaseNotFound("找不到这条本人提交的案例。")


def search_public_cases(query: str) -> list[str]:
    """分批匹配已批准摘要，最多保留两条不重复的相关思路。"""
    query = query.strip()
    if not query:
        return []
    params = (EMBEDDING_DIMENSIONS, get_settings().embedding_model)
    with _connection() as connection:
        if not has_candidates(connection, _CASE_CANDIDATES, params):
            return []
    try:
        query_vector = unit_vector(embed_query(query))
    except EmbeddingError as exc:
        raise PublicCaseUnavailable("公共案例向量服务暂不可用。") from exc
    if query_vector is None:
        raise PublicCaseUnavailable("公共案例向量的维度或数值无效。")
    best: dict[str, float] = {}
    with _connection() as connection, candidate_rows(connection, _CASE_CANDIDATES, params) as rows:
        for summary, embedding, normalized in rows:
            vector = unit_vector(embedding, already_normalized=normalized)
            if vector is None:
                continue
            score = fsum(a * b for a, b in zip(query_vector, vector))
            if score >= MIN_KNOWLEDGE_SCORE:
                rank = -score
                best[summary] = min(best.get(summary, rank), rank)
                if len(best) > 2:
                    del best[max(best, key=lambda item: (best[item], item))]
    return sorted(best, key=lambda item: (best[item], item))
