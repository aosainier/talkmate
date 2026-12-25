"""管理知识文档入库，支持 pgvector HNSW 向量召回 + BM25 关键词召回 + RRF 融合 + BGE-Reranker 重排序与引用溯源。"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime
from itertools import chain
from math import fsum, hypot, isfinite
from pathlib import Path

import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb

from app.core.config import get_settings
from app.core.db import (
    DatabaseNotConfiguredError,
    get_connection,
    init_db,
    pgvector_extension_schema,
)
from app.rag.bm25 import (
    build_bm25_index_fields,
    normalize_bm25_score,
    score_okapi_bm25,
    unique_query_terms,
)
from app.rag.chunker import SectionedChunk, chunk_document_with_parents
from app.rag.embedder import EMBEDDING_DIMENSIONS, Embedder, EmbeddingError, embed_query
from app.rag.loader import LoadedDocument, load_directory
from app.rag.reranker import rerank_texts


# 相关性采纳阈值：低于该值的候选不作为可靠内部知识命中。
MIN_KNOWLEDGE_SCORE = 0.60
SUPPLEMENT_DOC_PREFIX = "gap-supplement-"
_CANDIDATE_BATCH_SIZE = 500
_CITATION_SNIPPET_LIMIT = 220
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
    """一次检索命中的片段、所属父块及多阶段分数明细。"""

    doc_id: str
    title: str
    category: str | None
    chunk_index: int
    content: str
    score: float
    parent_content: str | None = None
    parent_id: int | None = None
    section_index: int | None = None
    vector_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    retrieval_source: str | None = None

    @property
    def context(self) -> str:
        """生成与重排时使用父块正文，旧知识片段沿用原文。"""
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


def _extract_section_heading_and_snippet(context: str) -> tuple[str | None, str]:
    """从父块 Markdown 文本中提取最具体的小标题与干净的正文摘要。"""
    lines = [line.strip() for line in (context or "").splitlines() if line.strip()]
    headings: list[str] = []
    body_lines: list[str] = []
    for line in lines:
        if line.startswith("#"):
            cleaned_heading = line.lstrip("#").strip()
            if cleaned_heading:
                headings.append(cleaned_heading)
        else:
            body_lines.append(line)

    section_heading = headings[-1] if headings else None
    raw_body = " ".join(body_lines) if body_lines else " ".join(lines)
    raw_body = " ".join(raw_body.split())
    if len(raw_body) > _CITATION_SNIPPET_LIMIT:
        snippet = raw_body[:_CITATION_SNIPPET_LIMIT].rstrip() + "…"
    else:
        snippet = raw_body
    return section_heading, snippet


def build_citations(hits: Sequence[SearchHit]) -> list[dict]:
    """将最终命中的父块 ID、来源标题、章节名与摘要构造为前端可展示的引用溯源列表。"""
    citations: list[dict] = []
    seen: set[tuple[str, int | str]] = set()
    for hit in hits:
        parent_identifier: int | str
        if hit.parent_id is not None:
            parent_identifier = hit.parent_id
        elif hit.section_index is not None:
            parent_identifier = f"{hit.doc_id}#p{hit.section_index}"
        else:
            parent_identifier = f"{hit.doc_id}#c{hit.chunk_index}"

        dedup_key = (hit.doc_id, parent_identifier)
        if dedup_key in seen:
            continue
        seen.add(dedup_key)

        section_heading, snippet = _extract_section_heading_and_snippet(hit.context)
        citations.append({
            "parent_id": parent_identifier,
            "doc_id": hit.doc_id,
            "title": hit.title,
            "category": hit.category,
            "section_heading": section_heading,
            "snippet": snippet,
            "score": round(float(hit.score), 4),
        })
    return citations


def _format_vector_literal(vector: Sequence[float]) -> str:
    return "[" + ",".join(f"{float(val):.9g}" for val in vector) + "]"


def _embed_query_vector(query: str) -> list[float]:
    query_vector = unit_vector(embed_query(query))
    if query_vector is None:
        raise KnowledgeSearchError("查询向量的维度或数值无效。")
    return query_vector


def search_knowledge(
    query: str,
    top_k: int = 4,
    *,
    mode: str | None = None,
) -> list[SearchHit]:
    """执行知识库检索（支持 vector / hybrid / hybrid_rerank 三种模式），按父块去重返回 Top-K。"""
    query = query.strip()
    if not query or top_k <= 0:
        return []

    settings = get_settings()
    active_mode = mode or settings.rag_retrieval_mode
    params = (settings.embedding_model, EMBEDDING_DIMENSIONS)
    recall_k = max(top_k, settings.rag_recall_top_k)

    try:
        with get_connection() as connection:
            is_real_pg = isinstance(connection, psycopg.Connection)
            if not has_candidates(connection, _KNOWLEDGE_CANDIDATES, params):
                return []

        # 单元测试使用 MagicMock 替身连接时保持原有游标路径不变。
        if not is_real_pg:
            query_vector = unit_vector(embed_query(query))
            if query_vector is None:
                raise KnowledgeSearchError("查询向量的维度或数值无效。")
            with get_connection() as connection, candidate_rows(connection, _KNOWLEDGE_CANDIDATES, params) as rows:
                return _best_knowledge_contexts(rows, query_vector, top_k)

        if active_mode == "vector":
            query_vector = _embed_query_vector(query)
            return _recall_vector_by_embedding(query_vector, top_k, params)[:top_k]

        # 双路并行召回：后台线程请求查询向量（HTTP/CPU）的同时，当前线程并行执行 PostgreSQL BM25 倒排检索，
        # 既消除串行等待，又避免两条线程同时借用同一条数据库事务连接。
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="talkmate-embed") as executor:
            vec_future = executor.submit(_embed_query_vector, query)
            bm25_hits = _recall_bm25(query, recall_k, params)
            query_vector = vec_future.result()
        vector_hits = _recall_vector_by_embedding(query_vector, recall_k, params)

        fused = fuse_rrf(vector_hits, bm25_hits, rrf_k=settings.rag_rrf_k)
        if not fused:
            return []

        if active_mode == "hybrid_rerank":
            pool_size = min(len(fused), max(top_k * 3, 12))
            pool = fused[:pool_size]
            rerank_scores = rerank_texts(query, [hit.context for hit in pool])
            if rerank_scores is not None:
                reranked = [
                    replace(
                        hit,
                        score=r_score,
                        rerank_score=r_score,
                        retrieval_source=f"{hit.retrieval_source or 'hybrid'}+rerank",
                    )
                    for hit, r_score in zip(pool, rerank_scores, strict=True)
                ]
                reranked.sort(
                    key=lambda h: (
                        -(h.rerank_score or 0.0),
                        -(h.rrf_score or 0.0),
                        h.doc_id,
                        h.chunk_index,
                    )
                )
                return reranked[:top_k]

        return fused[:top_k]
    except EmbeddingError as exc:
        raise KnowledgeSearchError("无法生成查询向量。") from exc
    except (DatabaseNotConfiguredError, psycopg.Error) as exc:
        raise KnowledgeSearchError("无法读取本机沟通知识库。") from exc


def _recall_vector_by_embedding(
    query_vector: list[float], limit: int, params: tuple[str, int],
) -> list[SearchHit]:
    """优先使用 pgvector HNSW 索引做向量近似召回，无 pgvector 环境自动回退游标精确检索。"""
    with get_connection() as connection:
        vec_schema = pgvector_extension_schema(connection)
        if vec_schema is not None and _has_column(connection, "knowledge_chunks", "embedding_vec"):
            return _search_vector_pgvector(connection, vec_schema, query_vector, params, limit)
        with candidate_rows(connection, _KNOWLEDGE_CANDIDATES, params) as rows:
            return _best_knowledge_contexts(rows, query_vector, limit)


def _has_column(connection: psycopg.Connection, table_name: str, column_name: str) -> bool:
    row = connection.execute(
        """
        SELECT EXISTS (
            SELECT 1 FROM pg_attribute
            WHERE attrelid = to_regclass(%s)
              AND attname = %s
              AND NOT attisdropped
        )
        """,
        (table_name, column_name),
    ).fetchone()
    return bool(row and row[0])


def _search_vector_pgvector(
    connection: psycopg.Connection,
    vec_schema: str,
    query_vector: list[float],
    params: tuple[str, int],
    top_k: int,
) -> list[SearchHit]:
    """利用 pgvector HNSW 索引按余弦距离排序取回候选子块，再按父块聚合保留最优分。"""
    schema_id = sql.Identifier(vec_schema)
    vec_literal = _format_vector_literal(query_vector)
    candidate_limit = max(top_k * 6, 24)
    if candidate_limit > 40:
        connection.execute(
            sql.SQL("SET LOCAL hnsw.ef_search = {}").format(sql.Literal(min(candidate_limit, 200)))
        )

    query_sql = sql.SQL(
        """
        SELECT d.doc_id, d.title, d.category, c.chunk_index, c.content,
               1 - (c.embedding_vec OPERATOR({schema}.<=>) %s::{schema}.vector(1024)) AS score,
               c.parent_section_id, p.section_index, p.content
        FROM knowledge_chunks c
        JOIN knowledge_documents d ON c.document_pk = d.id
        LEFT JOIN knowledge_sections p ON p.id = c.parent_section_id AND p.document_pk = d.id
        WHERE c.embed_model = %s AND c.dim = %s AND c.embedding_vec IS NOT NULL
        ORDER BY c.embedding_vec OPERATOR({schema}.<=>) %s::{schema}.vector(1024)
        LIMIT %s
        """
    ).format(schema=schema_id)

    rows = connection.execute(
        query_sql,
        (vec_literal, params[0], params[1], vec_literal, candidate_limit),
    ).fetchall()

    best: dict[int | tuple[str, int], SearchHit] = {}
    for doc_id, title, category, chunk_index, content, raw_score, parent_id, section_index, parent_content in rows:
        if raw_score is None or not isfinite(float(raw_score)):
            continue
        score = float(raw_score)
        hit = SearchHit(
            doc_id=doc_id,
            title=title,
            category=category,
            chunk_index=chunk_index,
            content=content,
            score=score,
            parent_content=parent_content,
            parent_id=parent_id,
            section_index=section_index,
            vector_score=score,
            retrieval_source="vector",
        )
        group: int | tuple[str, int] = parent_id if parent_id is not None else (doc_id, chunk_index)
        previous = best.get(group)
        if previous is None or _knowledge_rank(hit) < _knowledge_rank(previous):
            best[group] = hit
    return sorted(best.values(), key=_knowledge_rank)[:top_k]


def _recall_bm25(query: str, limit: int, params: tuple[str, int]) -> list[SearchHit]:
    """利用 PostgreSQL GIN 倒排索引筛选词项命中子块，并计算精确 Okapi BM25 得分。"""
    query_terms = unique_query_terms(query)
    if not query_terms:
        return []

    with get_connection() as connection:
        if not _has_column(connection, "knowledge_chunks", "search_tsv"):
            return []
        stats = connection.execute(
            """
            SELECT count(*), COALESCE(avg(bm25_dl), 1.0)
            FROM knowledge_chunks
            WHERE embed_model = %s AND dim = %s
            """,
            params,
        ).fetchone()
        total_docs = int(stats[0]) if stats else 0
        avg_dl = float(stats[1]) if stats else 1.0
        if total_docs <= 0:
            return []

        tsquery_expr = " | ".join(query_terms)
        rows = connection.execute(
            """
            SELECT d.doc_id, d.title, d.category, c.chunk_index, c.content,
                   c.bm25_tf, c.bm25_dl, c.parent_section_id, p.section_index, p.content
            FROM knowledge_chunks c
            JOIN knowledge_documents d ON c.document_pk = d.id
            LEFT JOIN knowledge_sections p ON p.id = c.parent_section_id AND p.document_pk = d.id
            WHERE c.embed_model = %s AND c.dim = %s
              AND c.search_tsv @@ to_tsquery('simple', %s)
            """,
            (params[0], params[1], tsquery_expr),
        ).fetchall()

    if not rows:
        return []

    # OR 联合查询已覆盖语料库中所有至少包含一个查询词的子块，因此各词的文档频率精确等于此处统计值。
    doc_freqs: dict[str, int] = {term: 0 for term in query_terms}
    parsed_rows = []
    for row in rows:
        doc_id, title, category, chunk_index, content, tf_json, dl_val, parent_id, section_index, parent_content = row
        if isinstance(tf_json, dict):
            tf_map = tf_json
            dl = int(dl_val or sum(tf_map.values()) or 1)
        else:
            _, tf_map, dl = build_bm25_index_fields(title, category, content)
        for term in query_terms:
            if tf_map.get(term, 0) > 0:
                doc_freqs[term] += 1
        parsed_rows.append((doc_id, title, category, chunk_index, content, tf_map, dl, parent_id, section_index, parent_content))

    best: dict[int | tuple[str, int], tuple[float, SearchHit]] = {}
    for doc_id, title, category, chunk_index, content, tf_map, dl, parent_id, section_index, parent_content in parsed_rows:
        raw_bm25, matched_count, idf_ratio = score_okapi_bm25(
            query_terms,
            tf_map,
            dl,
            total_docs=total_docs,
            avg_doc_len=avg_dl,
            doc_freqs=doc_freqs,
        )
        if raw_bm25 <= 0.0:
            continue
        norm_conf = normalize_bm25_score(raw_bm25, matched_count, len(query_terms), idf_ratio)
        hit = SearchHit(
            doc_id=doc_id,
            title=title,
            category=category,
            chunk_index=chunk_index,
            content=content,
            score=norm_conf,
            parent_content=parent_content,
            parent_id=parent_id,
            section_index=section_index,
            bm25_score=raw_bm25,
            retrieval_source="bm25",
        )
        group: int | tuple[str, int] = parent_id if parent_id is not None else (doc_id, chunk_index)
        previous = best.get(group)
        if previous is None or (-raw_bm25, doc_id, chunk_index) < (-previous[0], previous[1].doc_id, previous[1].chunk_index):
            best[group] = (raw_bm25, hit)

    ordered = sorted(best.values(), key=lambda item: (-item[0], item[1].doc_id, item[1].chunk_index))
    return [item[1] for item in ordered[:limit]]


def _fusion_group_key(hit: SearchHit) -> tuple:
    if hit.parent_id is not None:
        return ("parent", hit.parent_id)
    return ("chunk", hit.doc_id, hit.chunk_index)


def fuse_rrf(
    vector_hits: Sequence[SearchHit],
    bm25_hits: Sequence[SearchHit],
    *,
    rrf_k: int = 60,
) -> list[SearchHit]:
    """使用倒数排名融合（Reciprocal Rank Fusion）合并向量召回与 BM25 关键词召回结果。"""
    safe_k = max(1, int(rrf_k))
    vec_map: dict[tuple, tuple[int, SearchHit]] = {}
    for rank, hit in enumerate(vector_hits, start=1):
        key = _fusion_group_key(hit)
        if key not in vec_map:
            vec_map[key] = (rank, hit)

    bm25_map: dict[tuple, tuple[int, SearchHit]] = {}
    for rank, hit in enumerate(bm25_hits, start=1):
        key = _fusion_group_key(hit)
        if key not in bm25_map:
            bm25_map[key] = (rank, hit)

    all_keys = list(dict.fromkeys([*vec_map.keys(), *bm25_map.keys()]))
    fused: list[SearchHit] = []
    for key in all_keys:
        vec_entry = vec_map.get(key)
        bm25_entry = bm25_map.get(key)
        rrf_val = 0.0
        if vec_entry is not None:
            rrf_val += 1.0 / (safe_k + vec_entry[0])
        if bm25_entry is not None:
            rrf_val += 1.0 / (safe_k + bm25_entry[0])

        if vec_entry is not None and bm25_entry is not None:
            v_hit = vec_entry[1]
            b_hit = bm25_entry[1]
            base = v_hit if v_hit.score >= b_hit.score else b_hit
            merged = replace(
                base,
                score=max(v_hit.score, b_hit.score),
                vector_score=v_hit.vector_score if v_hit.vector_score is not None else v_hit.score,
                bm25_score=b_hit.bm25_score,
                rrf_score=rrf_val,
                retrieval_source="hybrid",
            )
        elif vec_entry is not None:
            v_hit = vec_entry[1]
            merged = replace(
                v_hit,
                vector_score=v_hit.vector_score if v_hit.vector_score is not None else v_hit.score,
                rrf_score=rrf_val,
                retrieval_source="vector",
            )
        else:
            assert bm25_entry is not None
            b_hit = bm25_entry[1]
            merged = replace(
                b_hit,
                rrf_score=rrf_val,
                retrieval_source="bm25",
            )
        fused.append(merged)

    fused.sort(
        key=lambda h: (
            -(h.rrf_score or 0.0),
            -(h.vector_score if h.vector_score is not None else -1.0),
            -(h.bm25_score if h.bm25_score is not None else -1.0),
            h.doc_id,
            h.chunk_index,
        )
    )
    return fused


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
        hit = SearchHit(
            doc_id,
            title,
            category,
            chunk_index,
            content,
            score,
            parent_content,
            parent_id=parent_id,
            vector_score=score,
            retrieval_source="vector",
        )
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
    """在调用方的事务中写入父块、子块向量与 BM25 倒排索引字段，同时兼容无父块的旧调用方。"""
    upsert = (
        "ON CONFLICT (doc_id) DO UPDATE SET title = EXCLUDED.title, category = EXCLUDED.category"
        if replace_existing else ""
    )
    normalized_vectors = [unit_vector(vector) for vector in vectors]
    parents = {chunk.parent_index: chunk.parent_content for chunk in chunks if isinstance(chunk, SectionedChunk)}
    has_bm25 = isinstance(connection, psycopg.Connection) and _has_column(connection, "knowledge_chunks", "search_tsv")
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

        if has_bm25:
            rows_to_insert = []
            for index, (chunk, vector, normalized) in enumerate(zip(chunks, vectors, normalized_vectors, strict=True)):
                chunk_text = chunk if isinstance(chunk, str) else chunk.content
                tsv_text, tf_map, doc_len = build_bm25_index_fields(document.title, document.category, chunk_text)
                rows_to_insert.append((
                    document_pk,
                    index,
                    chunk_text,
                    Jsonb(normalized if normalized is not None else vector),
                    len(vector),
                    embed_model,
                    normalized is not None,
                    None if isinstance(chunk, str) else parent_ids[chunk.parent_index],
                    tsv_text,
                    Jsonb(tf_map),
                    doc_len,
                ))
            cursor.executemany(
                """
                INSERT INTO knowledge_chunks (
                    document_pk, chunk_index, content, embedding, dim, embed_model, embedding_normalized,
                    parent_section_id, search_tsv, bm25_tf, bm25_dl
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, to_tsvector('simple', %s), %s, %s)
                ON CONFLICT (document_pk, chunk_index) DO UPDATE
                SET content = EXCLUDED.content,
                    embedding = EXCLUDED.embedding,
                    dim = EXCLUDED.dim,
                    embed_model = EXCLUDED.embed_model,
                    embedding_normalized = EXCLUDED.embedding_normalized,
                    parent_section_id = EXCLUDED.parent_section_id,
                    search_tsv = EXCLUDED.search_tsv,
                    bm25_tf = EXCLUDED.bm25_tf,
                    bm25_dl = EXCLUDED.bm25_dl
                """,
                rows_to_insert,
            )
        else:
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
