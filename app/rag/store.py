"""管理知识文档入库，并在 Python 中按余弦相似度检索 PostgreSQL 向量。"""

from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from itertools import chain
from math import fsum, hypot, isfinite
from pathlib import Path

import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb

from app.core.config import get_settings
from app.core.db import DatabaseNotConfiguredError, get_connection, init_db
from app.rag.chunker import SectionedChunk, chunk_document_with_parents
from app.rag.embedder import EMBEDDING_DIMENSIONS, Embedder, EmbeddingError, embed_query
from app.rag.loader import LoadedDocument, load_directory


# 当前种子库中，三个已知主题的首位命中约 0.69～0.72，三个库外问题最高约 0.49。
# 先用 0.60 作为采纳阈值，后续随知识库扩大再用更多样本校准。
MIN_KNOWLEDGE_SCORE = 0.60
SUPPLEMENT_DOC_PREFIX = "gap-supplement-"
_CANDIDATE_BATCH_SIZE = 500
_KNOWLEDGE_CANDIDATES = sql.SQL("""
    SELECT d.doc_id, d.title, d.category, c.chunk_index, c.content, c.embedding, c.embedding_normalized,
           p.id, p.content
    FROM knowledge_chunks c JOIN knowledge_documents d ON c.document_pk = d.id
    LEFT JOIN knowledge_sections p ON p.id = c.parent_section_id AND p.document_pk = d.id
    WHERE c.embed_model = %s AND c.dim = %s
""")


@dataclass(frozen=True)
class IngestReport:
    """统计本次成功导入的文档数、片段数，以及因空内容被跳过的文档数。"""

    documents: int
    chunks: int
    skipped: int


class IngestError(RuntimeError):
    """知识库初始化、文档向量校验或写入失败。"""


@dataclass(frozen=True)
class SearchHit:
    """一次语义检索命中的片段及其来源和余弦分数。"""

    doc_id: str
    title: str
    category: str | None
    chunk_index: int
    content: str
    score: float
    parent_content: str | None = None

    @property
    def context(self) -> str:
        """生成时使用父块正文，旧知识片段沿用原文。"""
        return self.parent_content or self.content


class KnowledgeSearchError(RuntimeError):
    """数据库或向量服务故障导致无法判断知识库是否命中。"""


@dataclass(frozen=True)
class KnowledgeGap:
    """一次内外检索都无结果后留下的待补充主题。"""

    id: int
    question: str
    source: str
    status: str
    created_at: datetime


class KnowledgeGapStoreError(RuntimeError):
    """无法保存或读取知识缺口。"""


def record_knowledge_gap(question: str, *, source: str) -> bool:
    """保存一条待处理的检索缺口；同一来源和主题的在途记录去重。"""
    cleaned = " ".join(question.split())[:400]
    if not cleaned:
        return False
    try:
        with get_connection() as connection:
            cursor = connection.execute(
                """
                INSERT INTO knowledge_gaps (question, source) VALUES (%s, %s)
                ON CONFLICT (question, source) WHERE status = 'open' DO NOTHING
                """,
                (cleaned, source),
            )
            return cursor.rowcount == 1
    except (DatabaseNotConfiguredError, psycopg.Error) as exc:
        raise KnowledgeGapStoreError("无法写入知识缺口。") from exc


def list_knowledge_gaps(limit: int = 50, *, only_open: bool = False) -> list[KnowledgeGap]:
    """按新增顺序倒序查看最近的知识缺口和处理状态。"""
    if limit <= 0:
        return []
    try:
        with get_connection() as connection:
            rows = connection.execute(
                """
                SELECT id, question, source, status, created_at
                FROM knowledge_gaps WHERE (NOT %s OR status = 'open')
                ORDER BY id DESC LIMIT %s
                """,
                (only_open, limit),
            ).fetchall()
    except (DatabaseNotConfiguredError, psycopg.Error) as exc:
        raise KnowledgeGapStoreError("无法读取知识缺口。") from exc
    return [KnowledgeGap(*row) for row in rows]


def search_knowledge(query: str, top_k: int = 4) -> list[SearchHit]:
    """分批按子块向量排序，每个父块只保留分数最高的命中。"""
    query = query.strip()
    if not query or top_k <= 0:
        return []

    params = (get_settings().embedding_model, EMBEDDING_DIMENSIONS)
    try:
        with get_connection() as connection:
            if not has_candidates(connection, _KNOWLEDGE_CANDIDATES, params):
                return []
        # 向量服务调用在数据库连接之外，以免占用连接池等待 API。
        query_vector = unit_vector(embed_query(query))
        if query_vector is None:
            raise KnowledgeSearchError("查询向量的维度或数值无效。")
        with get_connection() as connection, candidate_rows(connection, _KNOWLEDGE_CANDIDATES, params) as rows:
            return _best_knowledge_contexts(rows, query_vector, top_k)
    except EmbeddingError as exc:
        raise KnowledgeSearchError("无法生成查询向量。") from exc
    except (DatabaseNotConfiguredError, psycopg.Error) as exc:
        raise KnowledgeSearchError("无法读取本机沟通知识库。") from exc


def has_candidates(connection, statement: sql.SQL, params: tuple) -> bool:
    """用存在性查询检查空库，避免为无候选的检索调用向量服务。"""
    return connection.execute(sql.SQL("SELECT EXISTS ({})").format(statement), params).fetchone()[0]


@contextmanager
def candidate_rows(connection, statement: sql.SQL, params: tuple):
    """通过服务端游标每次只向 Python 传输一批候选，完整遍历同一查询结果。"""
    with connection.cursor(name="talkmate_vector_candidates") as cursor:
        cursor.execute(statement, params)
        yield chain.from_iterable(iter(lambda: cursor.fetchmany(_CANDIDATE_BATCH_SIZE), []))


def _knowledge_rank(hit: SearchHit) -> tuple[float, str, int]:
    return -hit.score, hit.doc_id, hit.chunk_index


def _best_knowledge_contexts(rows, query_vector, top_k: int) -> list[SearchHit]:
    best: dict[int | tuple[str, int], SearchHit] = {}
    for doc_id, title, category, chunk_index, content, vector, normalized, parent_id, parent_content in rows:
        candidate_vector = unit_vector(vector, already_normalized=normalized)
        if candidate_vector is None:
            continue
        score = fsum(a * b for a, b in zip(query_vector, candidate_vector))
        hit = SearchHit(doc_id, title, category, chunk_index, content, score, parent_content)
        group = parent_id if parent_id is not None else (doc_id, chunk_index)
        previous = best.get(group)
        if previous is None or _knowledge_rank(hit) < _knowledge_rank(previous):
            best[group] = hit
            if len(best) > top_k:
                worst = max(best, key=lambda key: _knowledge_rank(best[key]))
                del best[worst]
    return sorted(best.values(), key=_knowledge_rank)


def unit_vector(vector: object, *, already_normalized: bool = False) -> list[float] | None:
    """校验向量维度和数值，旧向量在读取时补做归一化。"""
    if not isinstance(vector, list) or len(vector) != EMBEDDING_DIMENSIONS:
        return None
    if not all(type(value) in (float, int) and isfinite(value) for value in vector):
        return None
    if already_normalized:
        return vector
    magnitude = hypot(*vector)
    if not isfinite(magnitude) or magnitude == 0:
        return None
    return [value / magnitude for value in vector]


def ingest_directory(path: str | Path, embedder: Embedder) -> IngestReport:
    """读取目录并逐篇导入，每篇文档在向量全部有效后才开始写库。"""
    skipped = []
    documents = load_directory(path, on_skip=skipped.append)
    if not documents:
        return IngestReport(0, 0, len(skipped))
    for document in documents:
        if document.source or document.doc_id.lower().startswith(SUPPLEMENT_DOC_PREFIX):
            raise IngestError(f"文档「{document.doc_id}」须通过公共知识补充流程审核后发布。")

    try:
        init_db()
    except (DatabaseNotConfiguredError, psycopg.OperationalError) as exc:
        raise IngestError("无法连接 PostgreSQL，请检查服务状态及 .env 中的 DATABASE_URL。") from exc
    except psycopg.Error as exc:
        raise IngestError("初始化知识库表失败，请检查数据库配置和建表权限。") from exc

    embed_model = get_settings().embedding_model
    chunk_count = 0
    for document in documents:
        chunks, vectors = embed_document(document, embedder)
        try:
            with get_connection() as connection:
                write_document(connection, document, chunks, vectors, embed_model)
        except psycopg.Error as exc:
            raise IngestError(f"文档「{document.doc_id}」写入 PostgreSQL 失败。") from exc

        chunk_count += len(chunks)

    return IngestReport(len(documents), chunk_count, len(skipped))


def embed_document(document: LoadedDocument, embedder: Embedder) -> tuple[list[SectionedChunk], list[list[float]]]:
    """切分文档，只对子块生成向量，写入前验证所有向量。"""
    chunks = chunk_document_with_parents(document)
    if not chunks:
        return [], []
    try:
        vectors = embedder.embed_texts([chunk.content for chunk in chunks])
    except EmbeddingError as exc:
        raise IngestError(f"文档「{document.doc_id}」向量化失败。{exc}") from exc
    _validate_vectors(document.doc_id, chunks, vectors)
    return chunks, vectors


def _validate_vectors(doc_id: str, chunks: list[SectionedChunk], vectors: list[list[float]]) -> None:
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


def write_document(
    connection: psycopg.Connection,
    document: LoadedDocument,
    chunks: Sequence[str | SectionedChunk],
    vectors: list[list[float]],
    embed_model: str,
    *,
    replace_existing: bool = True,
) -> int:
    """在调用方的事务中写入父块和子块，同时兼容无父块的旧调用方。"""
    upsert = (
        "ON CONFLICT (doc_id) DO UPDATE SET title = EXCLUDED.title, category = EXCLUDED.category"
        if replace_existing else ""
    )
    normalized_vectors = [unit_vector(vector) for vector in vectors]
    parents = {chunk.parent_index: chunk.parent_content for chunk in chunks if isinstance(chunk, SectionedChunk)}
    with connection.cursor() as cursor:
        cursor.execute(
            f"""
            INSERT INTO knowledge_documents (doc_id, title, category)
            VALUES (%s, %s, %s)
            {upsert}
            RETURNING id
            """,
            (document.doc_id, document.title, document.category),
        )
        document_pk = cursor.fetchone()[0]

        parent_ids = {}
        if parents:
            cursor.execute(
                """
                INSERT INTO knowledge_sections (document_pk, section_index, content)
                SELECT %s, parent.section_index, parent.content
                FROM unnest(%s::integer[], %s::text[]) AS parent(section_index, content)
                ON CONFLICT (document_pk, section_index) DO UPDATE SET content = EXCLUDED.content
                RETURNING section_index, id
                """,
                (document_pk, list(parents), list(parents.values())),
            )
            parent_ids = dict(cursor.fetchall())
        cursor.executemany(
            """
            INSERT INTO knowledge_chunks (
                document_pk, chunk_index, content, embedding, dim, embed_model, embedding_normalized,
                parent_section_id
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (document_pk, chunk_index) DO UPDATE
            SET content = EXCLUDED.content, embedding = EXCLUDED.embedding,
                dim = EXCLUDED.dim, embed_model = EXCLUDED.embed_model,
                embedding_normalized = EXCLUDED.embedding_normalized, parent_section_id = EXCLUDED.parent_section_id
            """,
            (
                (
                    document_pk, index, chunk if isinstance(chunk, str) else chunk.content,
                    Jsonb(normalized if normalized is not None else vector),
                    len(vector), embed_model, normalized is not None,
                    None if isinstance(chunk, str) else parent_ids[chunk.parent_index],
                )
                for index, (chunk, vector, normalized) in enumerate(zip(chunks, vectors, normalized_vectors, strict=True))
            ),
        )

        # 文档缩短时一并移除旧尾块，确保一次导入对应文档的完整当前版本。
        cursor.execute(
            "DELETE FROM knowledge_chunks WHERE document_pk = %s AND chunk_index >= %s",
            (document_pk, len(chunks)),
        )
        cursor.execute(
            "DELETE FROM knowledge_sections WHERE document_pk = %s AND section_index <> ALL(%s)",
            (document_pk, list(parents)),
        )
        return document_pk
