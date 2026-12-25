"""在同一份隔离语料上比较四种 TalkMate 检索配置。"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import psycopg
from langchain_core.messages import BaseMessage
from psycopg import sql
from psycopg_pool import ConnectionPool

from app.core import db
from app.core.config import get_settings
from app.rag import store
from app.rag.chunker import chunk_document_with_parents
from app.rag.embedder import EMBEDDING_DIMENSIONS, Embedder, EmbeddingError, get_embedder
from app.rag.loader import KNOWLEDGE_DIR, load_directory
from app.rag.query_rewrite import rewrite_query


VARIANTS = ("baseline", "parent_child", "hybrid", "hybrid_rerank_rewrite")
_PRODUCTION_MODES = {
    "parent_child": "vector",
    "hybrid": "hybrid",
    "hybrid_rerank_rewrite": "hybrid_rerank",
}
_CHILD_CANDIDATES = sql.SQL("""
    SELECT d.doc_id, d.title, d.category, c.chunk_index, c.content,
           c.embedding, c.embedding_normalized, NULL, NULL
    FROM knowledge_chunks c JOIN knowledge_documents d ON c.document_pk = d.id
    WHERE c.embed_model = %s AND c.dim = %s
""")


@dataclass(frozen=True)
class RetrievalResult:
    hits: list[store.SearchHit]
    query: str
    rewritten: bool
    reranked: bool


def _plain_vector(query: str, top_k: int) -> list[store.SearchHit]:
    """对相同子块做向量召回，直接返回子块正文。"""
    query_vector = store._embed_query_vector(query)
    params = (get_settings().embedding_model, EMBEDDING_DIMENSIONS)
    with db.get_connection() as connection:
        vector_schema = db.pgvector_extension_schema(connection)
        if vector_schema is None or not store._has_column(connection, "knowledge_chunks", "embedding_vec"):
            with store.candidate_rows(connection, _CHILD_CANDIDATES, params) as rows:
                return store._best_knowledge_contexts(rows, query_vector, top_k)

        # 采用和生产 pgvector 路径相同的候选预算及查询深度。
        candidate_limit = max(top_k * 6, 24)
        if candidate_limit > 40:
            connection.execute(
                sql.SQL("SET LOCAL hnsw.ef_search = {}").format(sql.Literal(min(candidate_limit, 200)))
            )
        vector_type = sql.SQL("{}.vector(1024)").format(sql.Identifier(vector_schema))
        distance = sql.SQL("c.embedding_vec OPERATOR({}.<=>) %s::{}").format(
            sql.Identifier(vector_schema), vector_type,
        )
        query_sql = sql.SQL("""
            SELECT d.doc_id, d.title, d.category, c.chunk_index, c.content, 1 - ({distance})
            FROM knowledge_chunks c JOIN knowledge_documents d ON c.document_pk = d.id
            WHERE c.embed_model = %s AND c.dim = %s AND c.embedding_vec IS NOT NULL
            ORDER BY {distance}
            LIMIT %s
        """).format(distance=distance)
        vec_literal = store._format_vector_literal(query_vector)
        rows = connection.execute(query_sql, (vec_literal, *params, vec_literal, candidate_limit)).fetchall()
    hits = [
        store.SearchHit(doc_id, title, category, index, content, float(score), vector_score=float(score),
                        retrieval_source="vector")
        for doc_id, title, category, index, content, score in rows
        if score is not None and isfinite(float(score))
    ]
    return sorted(hits, key=store._knowledge_rank)[:top_k]


def retrieve(
    query: str,
    variant: str,
    messages: Sequence[BaseMessage] | None = None,
    *,
    top_k: int = 5,
    apply_rewrite: bool = True,
) -> RetrievalResult:
    """执行一种检索配置，并公开改写或精排是否实际生效。"""
    if variant not in VARIANTS:
        raise ValueError(f"未知检索配置：{variant}")
    if top_k <= 0:
        raise ValueError("top_k 必须大于零")
    query = " ".join(query.split())
    effective_query = query
    if variant == "hybrid_rerank_rewrite" and apply_rewrite:
        effective_query = rewrite_query(query, messages)
    try:
        if not effective_query:
            hits = []
        elif variant == "baseline":
            hits = _plain_vector(effective_query, top_k)
        else:
            hits = store.search_knowledge(effective_query, top_k, mode=_PRODUCTION_MODES[variant])
    except EmbeddingError as exc:
        raise store.KnowledgeSearchError("无法生成查询向量。") from exc
    except (db.DatabaseNotConfiguredError, psycopg.Error) as exc:
        raise store.KnowledgeSearchError("无法读取评测沟通知识库。") from exc
    return RetrievalResult(
        hits=hits,
        query=effective_query,
        rewritten=effective_query != query,
        reranked=any(hit.rerank_score is not None for hit in hits),
    )


@contextmanager
def isolated_index(
    embedder: Embedder | None = None,
    *,
    database_url: str | None = None,
    corpus: Path = KNOWLEDGE_DIR,
) -> Iterator[dict]:
    """创建专用 schema 和连接池，退出时释放连接并删除本次生成的 schema。

    复用数据库上已经启用的 pgvector 扩展。若扩展未启用，各向量组使用精确余弦检索。
    调用方须在同一评测进程中顺序运行各组。
    """
    settings = get_settings()
    url = database_url or settings.database_url.get_secret_value().strip()
    if not url:
        raise db.DatabaseNotConfiguredError("请配置 DATABASE_URL 以建立隔离评测索引。")
    documents = load_directory(corpus)
    if not documents or any(
        doc.source or doc.doc_id.lower().startswith(store.SUPPLEMENT_DOC_PREFIX) for doc in documents
    ):
        raise ValueError("评测语料必须是非空内置知识库。")
    # 所有变体对相同子块、相同嵌入模型输出排序。入库耗时单独处理。
    document_chunks = [chunk_document_with_parents(doc) for doc in documents]
    texts = [chunk.content for chunks in document_chunks for chunk in chunks]
    if not texts:
        raise ValueError("评测知识库没有可索引的子块。")

    schema = sql.Identifier(f"eval_talkmate_{uuid4().hex}")
    with psycopg.connect(url, connect_timeout=3, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE SCHEMA {}").format(schema))
        try:
            def configure(connection: psycopg.Connection) -> None:
                connection.execute(sql.SQL("SET search_path TO {}").format(schema))
                connection.commit()

            with ConnectionPool(
                url, min_size=1, max_size=4, timeout=5, open=False, configure=configure,
                kwargs={"connect_timeout": 3},
            ) as pool, ExitStack() as overrides:
                overrides.enter_context(patch.object(db, "_database_url", lambda: url))
                overrides.enter_context(patch.object(db, "_open_pooled_connection", pool.connection))
                overrides.enter_context(patch.object(db, "_ensure_pgvector", db.pgvector_extension_schema))
                db.init_db()

                model = embedder if embedder is not None else get_embedder()
                vectors = model.embed_texts(texts)
                if len(vectors) != len(texts) or any(store.unit_vector(vector) is None for vector in vectors):
                    raise ValueError("评测子块向量的数量、维度或数值无效。")
                if embedder is not None:
                    def embed_standalone_query(query: str) -> list[float]:
                        results = embedder.embed_texts([query])
                        if len(results) != 1:
                            raise EmbeddingError("查询向量数量无效。")
                        return results[0]

                    overrides.enter_context(patch.object(store, "embed_query", embed_standalone_query))
                with db.get_connection() as connection:
                    offset = 0
                    for document, chunks in zip(documents, document_chunks, strict=True):
                        end = offset + len(chunks)
                        store.write_document(connection, document, chunks, vectors[offset:end], settings.embedding_model)
                        offset = end
                    vector_backend = (
                        "pgvector_cosine" if store._has_column(connection, "knowledge_chunks", "embedding_vec")
                        else "exact_cosine"
                    )
                    connection.execute("ANALYZE knowledge_chunks")

                digest_data = [(doc.doc_id, doc.title, doc.category, doc.content) for doc in documents]
                digest = sha256(json.dumps(digest_data, ensure_ascii=False).encode("utf-8")).hexdigest()
                yield {
                    "documents": len(documents),
                    "chunks": len(texts),
                    "vector_backend": vector_backend,
                    "embedding_model": settings.embedding_model if embedder is None else type(embedder).__name__,
                    "corpus_sha256": digest,
                    "rrf_k": settings.rag_rrf_k,
                    "recall_top_k": settings.rag_recall_top_k,
                }
        finally:
            admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(schema))
