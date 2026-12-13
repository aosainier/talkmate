"""将缺口对应的资料固定为草稿，经人工审核后发布至基础知识库。"""

import json
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from typing import Literal
from urllib.parse import urlsplit

import psycopg

from app.core.config import get_settings
from app.core.db import DatabaseNotConfiguredError, get_connection
from app.rag.embedder import Embedder, get_embedder
from app.rag.loader import LoadedDocument
from app.rag.store import SUPPLEMENT_DOC_PREFIX, embed_document, write_document


SourceKind = Literal["local", "external"]
_COLUMNS = "id, gap_id, title, category, content, source_kind, source_ref, reviewed_by, published_document_pk"


class SupplementError(RuntimeError):
    """缺口、资料来源、审核或写入条件不满足。"""


@dataclass(frozen=True)
class Supplement:
    """记录一份独立审核的资料版本及其发布去向。"""

    id: int
    gap_id: int
    title: str
    category: str
    content: str
    source_kind: SourceKind
    source_ref: str
    reviewed_by: str | None
    published_document_pk: int | None

    @property
    def status(self) -> str:
        if self.published_document_pk is not None:
            return "published"
        return "approved" if self.reviewed_by is not None else "pending"

    @property
    def doc_id(self) -> str:
        return f"{SUPPLEMENT_DOC_PREFIX}{self.gap_id}"


@contextmanager
def _connection():
    """复用项目事务连接，并将数据库异常转成补充流程可读错误。"""
    try:
        with get_connection() as connection:
            yield connection
    except (DatabaseNotConfiguredError, psycopg.Error) as exc:
        raise SupplementError("无法操作知识补充记录，请检查数据库和初始化状态。") from exc


def _gap_status(connection: psycopg.Connection, gap_id: int) -> str:
    """锁定缺口，为同一缺口的暂存、审核和发布排序。"""
    row = connection.execute(
        "SELECT status FROM knowledge_gaps WHERE id = %s FOR UPDATE", (gap_id,),
    ).fetchone()
    if row is None:
        raise SupplementError("找不到指定缺口。")
    return row[0]


def _read(connection: psycopg.Connection, supplement_id: int) -> Supplement:
    row = connection.execute(
        f"SELECT {_COLUMNS} FROM knowledge_supplements WHERE id = %s", (supplement_id,),
    ).fetchone()
    if row is None:
        raise SupplementError("找不到指定的补充资料。")
    return Supplement(*row)


def get_supplement(supplement_id: int) -> Supplement:
    """查看待审核的原样资料和关联来源。"""
    with _connection() as connection:
        return _read(connection, supplement_id)


def _validate_document(document: LoadedDocument, source_kind: SourceKind, source_ref: str) -> None:
    """校验来源可追溯、文字可显示，并要求正文包含实际内容。"""
    if (
        not document.title.strip() or not document.title.isprintable()
        or (document.category and not document.category.isprintable())
        or not any(char.isalnum() for char in document.content)
        or not all(char.isprintable() or char in "\r\n\t" for char in document.content)
    ):
        raise SupplementError("请提供有效标题及可阅读的正文，移除不可显示字符。")
    if not source_ref or not source_ref.isprintable():
        raise SupplementError("请填写可追溯的资料来源。")
    if document.source is not None and document.source != source_ref:
        raise SupplementError("命令指定的来源与文档元数据不一致。")
    if source_kind == "external":
        try:
            url = urlsplit(source_ref)
            valid = (
                url.scheme in {"http", "https"} and url.hostname
                and url.username is None and not any(char.isspace() for char in source_ref)
            )
            _ = url.port
        except ValueError:
            valid = False
        if not valid:
            raise SupplementError("外部资料须提供有效的 HTTP(S) 来源链接。")
    elif source_kind != "local" or "://" in source_ref:
        raise SupplementError("外部链接请使用外部资料来源选项。")


def stage_supplement(
    gap_id: int, document: LoadedDocument, *, source_kind: SourceKind, source_ref: str,
) -> Supplement:
    """保存待审快照。同一缺口重复提交相同内容和来源时复用原记录。"""
    source_ref = source_ref.strip()
    _validate_document(document, source_kind, source_ref)
    snapshot = (document.title, document.category, document.content, source_kind, source_ref)
    digest = sha256(json.dumps(snapshot, ensure_ascii=False).encode("utf-8")).hexdigest()
    with _connection() as connection:
        if _gap_status(connection, gap_id) != "open":
            raise SupplementError("该缺口已解决。")
        row = connection.execute(
            f"""
            INSERT INTO knowledge_supplements (gap_id, title, category, content, source_kind, source_ref, content_hash)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (gap_id, content_hash) DO UPDATE SET content_hash = EXCLUDED.content_hash
            RETURNING {_COLUMNS}
            """,
            (gap_id, *snapshot, digest),
        ).fetchone()
    return Supplement(*row)


def approve_supplement(supplement_id: int, *, reviewer: str) -> Supplement:
    """为审核员实际核对的资料快照写入审核标记。"""
    reviewer = reviewer.strip()
    if not reviewer or not reviewer.isprintable():
        raise SupplementError("请填写人工审核人。")
    with _connection() as connection:
        record = _read(connection, supplement_id)
        status = _gap_status(connection, record.gap_id)
        record = _read(connection, supplement_id)
        if record.reviewed_by is not None:
            return record
        if status != "open":
            raise SupplementError("该缺口已解决。")
        row = connection.execute(
            f"""
            UPDATE knowledge_supplements SET reviewed_by = %s, reviewed_at = now()
            WHERE id = %s RETURNING {_COLUMNS}
            """,
            (reviewer, supplement_id),
        ).fetchone()
    return Supplement(*row)


def publish_supplement(supplement_id: int, embedder: Embedder | None = None) -> Supplement:
    """向量化已通过的资料，将发布记录和缺口关闭一并提交。"""
    record = get_supplement(supplement_id)
    if record.published_document_pk is not None:
        return record
    if record.reviewed_by is None:
        raise SupplementError("发布前须由人工审核通过该份资料。")

    # 向量服务在数据库事务外执行。写入时再次核对缺口状态，避免覆盖其他审核结果。
    with _connection() as connection:
        status, = connection.execute(
            "SELECT status FROM knowledge_gaps WHERE id = %s", (record.gap_id,),
        ).fetchone()
    if status != "open":
        # 前次读快照后，也可能是同一资料已被另一进程发布。
        current = get_supplement(supplement_id)
        if current.published_document_pk is not None:
            return current
        raise SupplementError("该缺口已由其他补充资料解决。")

    document = LoadedDocument(record.doc_id, record.title, record.category, record.content)
    embed_model = get_settings().embedding_model
    chunks, vectors = embed_document(document, embedder if embedder is not None else get_embedder())
    if not chunks:
        raise SupplementError("补充资料需要包含可检索的正文。")
    with _connection() as connection:
        status = _gap_status(connection, record.gap_id)
        current = _read(connection, supplement_id)
        if current.published_document_pk is not None:
            return current
        if status != "open":
            raise SupplementError("该缺口已由其他补充资料解决。")
        document_pk = write_document(connection, document, chunks, vectors, embed_model, replace_existing=False)
        row = connection.execute(
            f"""
            UPDATE knowledge_supplements SET published_document_pk = %s, published_at = now()
            WHERE id = %s RETURNING {_COLUMNS}
            """,
            (document_pk, supplement_id),
        ).fetchone()
        connection.execute("UPDATE knowledge_gaps SET status = 'resolved' WHERE id = %s", (record.gap_id,))
    return Supplement(*row)
