"""将知识文档切块并向量化，以文档为单位写入 PostgreSQL。"""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import psycopg
from psycopg.types.json import Jsonb

from app.core.config import get_settings
from app.core.db import DatabaseNotConfiguredError, get_connection, init_db
from app.rag.chunker import chunk_document
from app.rag.embedder import EMBEDDING_DIMENSIONS, Embedder, EmbeddingError
from app.rag.loader import LoadedDocument, load_directory


@dataclass(frozen=True)
class IngestReport:
    """统计本次成功导入的文档数、片段数，以及因空内容被跳过的文档数。"""

    documents: int
    chunks: int
    skipped: int


class IngestError(RuntimeError):
    """知识库初始化、文档向量校验或写入失败。"""


def ingest_directory(path: str | Path, embedder: Embedder) -> IngestReport:
    """读取目录并逐篇导入，每篇文档在向量全部有效后才开始写库。"""
    skipped = []
    documents = load_directory(path, on_skip=skipped.append)
    if not documents:
        return IngestReport(0, 0, len(skipped))

    try:
        init_db()
    except (DatabaseNotConfiguredError, psycopg.OperationalError) as exc:
        raise IngestError("无法连接 PostgreSQL，请检查服务状态及 .env 中的 DATABASE_URL。") from exc
    except psycopg.Error as exc:
        raise IngestError("初始化知识库表失败，请检查数据库配置和建表权限。") from exc

    embed_model = get_settings().embedding_model
    chunk_count = 0
    for document in documents:
        chunks = chunk_document(document)
        try:
            vectors = embedder.embed_texts(chunks)
        except EmbeddingError as exc:
            raise IngestError(f"文档「{document.doc_id}」向量化失败。{exc}") from exc

        _validate_vectors(document.doc_id, chunks, vectors)
        try:
            _write_document(document, chunks, vectors, embed_model)
        except psycopg.Error as exc:
            raise IngestError(f"文档「{document.doc_id}」写入 PostgreSQL 失败。") from exc

        chunk_count += len(chunks)

    return IngestReport(len(documents), chunk_count, len(skipped))


def _validate_vectors(doc_id: str, chunks: list[str], vectors: list[list[float]]) -> None:
    if len(vectors) != len(chunks):
        raise IngestError(f"文档「{doc_id}」的向量数与片段数不一致。")
    for index, vector in enumerate(vectors):
        if len(vector) != EMBEDDING_DIMENSIONS:
            raise IngestError(
                f"文档「{doc_id}」片段 {index} 的向量维度不一致，"
                f"预期 {EMBEDDING_DIMENSIONS}，实际 {len(vector)}。"
            )
        if not all(isfinite(value) for value in vector):
            raise IngestError(f"文档「{doc_id}」片段 {index} 的向量含无效数值。")


def _write_document(
    document: LoadedDocument,
    chunks: list[str],
    vectors: list[list[float]],
    embed_model: str,
) -> None:
    with get_connection() as connection, connection.cursor() as cursor:
        cursor.execute(
            """
            INSERT INTO knowledge_documents (doc_id, title, category)
            VALUES (%s, %s, %s)
            ON CONFLICT (doc_id) DO UPDATE
            SET title = EXCLUDED.title, category = EXCLUDED.category
            RETURNING id
            """,
            (document.doc_id, document.title, document.category),
        )
        document_pk = cursor.fetchone()[0]

        cursor.executemany(
            """
            INSERT INTO knowledge_chunks (document_pk, chunk_index, content, embedding, dim, embed_model)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (document_pk, chunk_index) DO UPDATE
            SET content = EXCLUDED.content, embedding = EXCLUDED.embedding,
                dim = EXCLUDED.dim, embed_model = EXCLUDED.embed_model
            """,
            (
                (document_pk, index, content, Jsonb(vector), len(vector), embed_model)
                for index, (content, vector) in enumerate(zip(chunks, vectors))
            ),
        )

        # 文档缩短时一并移除旧尾块，确保一次导入对应文档的完整当前版本。
        cursor.execute(
            "DELETE FROM knowledge_chunks WHERE document_pk = %s AND chunk_index >= %s",
            (document_pk, len(chunks)),
        )
