"""管理 PostgreSQL 连接，初始化知识库、会话、个人记忆和公共案例等业务表。"""

import logging
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from app.core.config import get_settings
from app.rag.bm25 import build_bm25_index_fields

logger = logging.getLogger(__name__)
_PGVECTOR_WARNED = False


# 串行化 TalkMate 的建表和旧表升级，避免并发初始化同时修改表结构。
_SCHEMA_LOCK = 4_841_097_685_522_120_014

# 进程级连接池单例：一轮聊天复用池连接以降低短连接握手开销。
# 懒创建，首次使用时才连库。
_POOL: ConnectionPool | None = None
_POOL_LOCK = threading.Lock()

# 读阶段作用域：作用域内的 get_connection 复用同一条池连接，
# 一轮聊天因此只发生 2 次连接获取（读阶段 1 次 + 提交 1 次）。
_SHARED_CONNECTION: ContextVar[psycopg.Connection | None] = ContextVar(
    "talkmate_shared_connection", default=None
)


class DatabaseNotConfiguredError(RuntimeError):
    """调用数据库功能前需要配置 DATABASE_URL。"""


def _database_url() -> str:
    return get_settings().database_url.get_secret_value().strip()


def _reset_connection_state(connection: psycopg.Connection) -> None:
    """归还连接前恢复默认会话状态，避免借用方遗留设置影响下一个使用者。"""
    connection.autocommit = False


def _get_pool() -> ConnectionPool:
    """返回进程级连接池（懒创建）；DATABASE_URL 未配置时保持既有错误语义。"""
    global _POOL
    if _POOL is None:
        database_url = _database_url()
        if not database_url:
            raise DatabaseNotConfiguredError("请先在 .env 中配置 DATABASE_URL。")
        with _POOL_LOCK:
            if _POOL is None:
                _POOL = ConnectionPool(
                    database_url,
                    min_size=1,
                    max_size=8,
                    name="talkmate",
                    open=False,
                    kwargs={"connect_timeout": 3},
                    check=ConnectionPool.check_connection,
                    reset=_reset_connection_state,
                )
                _POOL.open()
    return _POOL


def _open_pooled_connection():
    """从池中取一条连接的统一入口（测试的连接获取计数桩替换点）。"""
    return _get_pool().connection(timeout=3)


@contextmanager
def get_connection() -> Iterator[psycopg.Connection]:
    """从进程级连接池取连接（读阶段作用域内复用同一连接），用完归还。

    事务语义与原短连接一致：正常退出提交、出错回滚
    （psycopg_pool 的 connection 上下文提供相同保证）。
    """
    if not _database_url():
        raise DatabaseNotConfiguredError("请先在 .env 中配置 DATABASE_URL。")
    shared = _SHARED_CONNECTION.get()
    if shared is not None:
        yield shared
        return
    with _open_pooled_connection() as connection:
        yield connection


@contextmanager
def connection_scope() -> Iterator[None]:
    """读阶段作用域：内部的多次 get_connection 共享一次连接获取。

    数据库不可用（未配置或池获取失败）时退化为各查询自行获取，
    由各 store 函数的既有错误翻译兜底，不改变调用方可见的行为。
    """
    if _SHARED_CONNECTION.get() is not None:
        yield  # 已处于作用域内（嵌套调用），不再重复设置
        return
    try:
        pooled = _open_pooled_connection()
        connection = pooled.__enter__()
    except Exception:
        yield
        return
    token = _SHARED_CONNECTION.set(connection)
    try:
        yield
    finally:
        _SHARED_CONNECTION.reset(token)
        pooled.__exit__(*sys.exc_info())


def init_db() -> None:
    """创建项目表，并兼容旧版知识片段表的平滑升级。"""
    with get_connection() as connection:
        connection.execute("SELECT pg_advisory_xact_lock(%s)", (_SCHEMA_LOCK,))
        legacy_table = connection.execute(
            """
            SELECT EXISTS (
                SELECT 1 FROM pg_attribute
                WHERE attrelid = to_regclass('knowledge_chunks')
                  AND attname = 'document_id' AND NOT attisdropped
            )
            """
        ).fetchone()
        if legacy_table and legacy_table[0]:
            connection.execute("ALTER TABLE knowledge_chunks RENAME TO knowledge_chunks_step8")
        # 种子数据已迁至新表结构，清理历史备份表。
        connection.execute("DROP TABLE IF EXISTS knowledge_chunks_step8")

        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS knowledge_documents (
                id SERIAL PRIMARY KEY,
                doc_id TEXT UNIQUE NOT NULL,
                title TEXT NOT NULL,
                category TEXT,
                created_at TIMESTAMPTZ DEFAULT now()
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS knowledge_sections (
                id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                document_pk INTEGER NOT NULL REFERENCES knowledge_documents(id) ON DELETE CASCADE,
                section_index INTEGER NOT NULL,
                content TEXT NOT NULL,
                UNIQUE (document_pk, section_index)
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS knowledge_chunks (
                id SERIAL PRIMARY KEY,
                document_pk INTEGER NOT NULL REFERENCES knowledge_documents(id) ON DELETE CASCADE,
                chunk_index INTEGER NOT NULL,
                content TEXT NOT NULL,
                embedding JSONB NOT NULL,
                dim INTEGER NOT NULL,
                embed_model TEXT NOT NULL,
                created_at TIMESTAMPTZ DEFAULT now(),
                UNIQUE (document_pk, chunk_index)
            )
            """
        )
        connection.execute(
            "ALTER TABLE knowledge_chunks ADD COLUMN IF NOT EXISTS embedding_normalized BOOLEAN NOT NULL DEFAULT FALSE"
        )
        connection.execute(
            """
            ALTER TABLE knowledge_chunks ADD COLUMN IF NOT EXISTS parent_section_id BIGINT
            REFERENCES knowledge_sections(id) ON DELETE SET NULL
            """
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS knowledge_chunks_model_dim ON knowledge_chunks (embed_model, dim)"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS knowledge_chunks_parent_section ON knowledge_chunks (parent_section_id)"
            " WHERE parent_section_id IS NOT NULL"
        )
        connection.execute(
            "ALTER TABLE knowledge_chunks ADD COLUMN IF NOT EXISTS search_tsv TSVECTOR"
        )
        connection.execute(
            "ALTER TABLE knowledge_chunks ADD COLUMN IF NOT EXISTS bm25_tf JSONB"
        )
        connection.execute(
            "ALTER TABLE knowledge_chunks ADD COLUMN IF NOT EXISTS bm25_dl INTEGER"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS knowledge_chunks_search_tsv_gin ON knowledge_chunks USING gin (search_tsv)"
        )
        _backfill_knowledge_bm25(connection)
        _init_pgvector_schema(connection)
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS knowledge_gaps (
                id BIGSERIAL PRIMARY KEY,
                question TEXT NOT NULL,
                source TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'resolved')),
                created_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            """
        )
        connection.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS knowledge_gaps_open_question_source
            ON knowledge_gaps (question, source) WHERE status = 'open'
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS knowledge_supplements (
                id BIGSERIAL PRIMARY KEY,
                gap_id BIGINT NOT NULL REFERENCES knowledge_gaps(id),
                title TEXT NOT NULL,
                category TEXT NOT NULL,
                content TEXT NOT NULL,
                source_kind TEXT NOT NULL CHECK (source_kind IN ('local', 'external')),
                source_ref TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                reviewed_by TEXT,
                reviewed_at TIMESTAMPTZ,
                published_document_pk INTEGER UNIQUE REFERENCES knowledge_documents(id),
                published_at TIMESTAMPTZ,
                UNIQUE (gap_id, content_hash),
                CHECK ((reviewed_by IS NULL) = (reviewed_at IS NULL)),
                CHECK ((published_document_pk IS NULL) = (published_at IS NULL)),
                CHECK (published_at IS NULL OR reviewed_at IS NOT NULL)
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS accounts (
                user_id TEXT PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
                username TEXT UNIQUE NOT NULL,
                password_salt BYTEA NOT NULL,
                password_hash BYTEA NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS auth_sessions (
                token_hash BYTEA PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES accounts(user_id) ON DELETE CASCADE,
                expires_at TIMESTAMPTZ NOT NULL
            )
            """
        )
        connection.execute("CREATE INDEX IF NOT EXISTS auth_sessions_expiry ON auth_sessions (expires_at)")
        # user_id 为空表示旧客户端发起的匿名会话；revision 用于校验并发写入。
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_sessions (
                thread_id TEXT PRIMARY KEY,
                user_id TEXT REFERENCES users(id) ON DELETE CASCADE,
                revision BIGINT NOT NULL DEFAULT 0 CHECK (revision >= 0),
                created_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            """
        )
        connection.execute("CREATE INDEX IF NOT EXISTS chat_sessions_user_id ON chat_sessions (user_id)")
        connection.execute("ALTER TABLE chat_sessions ADD COLUMN IF NOT EXISTS deleted_at TIMESTAMPTZ")
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_messages (
                id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                thread_id TEXT NOT NULL REFERENCES chat_sessions(thread_id) ON DELETE CASCADE,
                role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            """
        )
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS chat_messages_thread_id_id
            ON chat_messages (thread_id, id)
            """
        )
        connection.execute(
            "ALTER TABLE chat_messages ADD COLUMN IF NOT EXISTS stream_turn_id UUID"
        )
        connection.execute(
            "ALTER TABLE chat_messages ADD COLUMN IF NOT EXISTS stream_replaceable BOOLEAN NOT NULL DEFAULT FALSE"
        )
        connection.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS chat_messages_stream_turn
            ON chat_messages (thread_id, stream_turn_id) WHERE stream_turn_id IS NOT NULL
            """
        )
        connection.execute(
            "ALTER TABLE chat_messages ADD COLUMN IF NOT EXISTS citations JSONB"
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS user_memory (
                id UUID PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users (id) ON DELETE CASCADE,
                thread_id TEXT NOT NULL REFERENCES chat_sessions (thread_id) ON DELETE CASCADE,
                source_revision BIGINT NOT NULL CHECK (source_revision > 0),
                topic TEXT NOT NULL,
                observation TEXT NOT NULL,
                kind TEXT NOT NULL DEFAULT 'observation' CHECK (kind IN ('observation', 'learning_case')),
                status TEXT NOT NULL DEFAULT 'candidate' CHECK (status IN ('candidate', 'confirmed', 'rejected')),
                revision BIGINT NOT NULL DEFAULT 0 CHECK (revision >= 0),
                revision_history JSONB NOT NULL DEFAULT '[]'::jsonb,
                updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                UNIQUE (thread_id, source_revision)
            )
            """
        )
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS user_memory_owner_updated
            ON user_memory (user_id, updated_at DESC)
            """
        )
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS user_memory_confirmed_owner_topic_updated
            ON user_memory (user_id, lower(topic), updated_at DESC, id DESC)
            WHERE status = 'confirmed'
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS public_cases (
                id UUID PRIMARY KEY,
                memory_id UUID UNIQUE NOT NULL REFERENCES user_memory(id) ON DELETE CASCADE,
                memory_revision BIGINT NOT NULL,
                summary TEXT NOT NULL CHECK (char_length(summary) BETWEEN 12 AND 400),
                authorized_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                author_deidentified BOOLEAN NOT NULL CHECK (author_deidentified),
                status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'approved', 'rejected')),
                reviewed_at TIMESTAMPTZ,
                embedding JSONB,
                dim INTEGER,
                embed_model TEXT,
                CHECK ((status = 'pending') = (reviewed_at IS NULL)),
                CHECK (
                    (status = 'approved' AND embedding IS NOT NULL AND dim IS NOT NULL
                        AND dim > 0 AND embed_model IS NOT NULL)
                    OR
                    (status IN ('pending', 'rejected') AND embedding IS NULL AND dim IS NULL AND embed_model IS NULL)
                )
            )
            """
        )
        connection.execute(
            "ALTER TABLE public_cases ADD COLUMN IF NOT EXISTS embedding_normalized BOOLEAN NOT NULL DEFAULT FALSE"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS public_cases_status_dim_model ON public_cases (status, dim, embed_model)"
        )
        # 聊天复盘存档（REQ-03"复盘结果可存档"）；detail 存结构化复盘全文。
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_reviews (
                id BIGSERIAL PRIMARY KEY,
                thread_id TEXT NOT NULL REFERENCES chat_sessions(thread_id) ON DELETE CASCADE,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                source_revision BIGINT NOT NULL,
                mode TEXT NOT NULL CHECK (mode IN ('standard', 'deep', 'content_only', 'degraded')),
                focused_topic TEXT,
                summary TEXT NOT NULL,
                detail JSONB NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            """
        )
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS chat_reviews_thread_id_id
            ON chat_reviews (thread_id, id)
            """
        )
        # 沟通表现分析存档（REQ-04）：只存结论，不存外部聊天原文。
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_analyses (
                id BIGSERIAL PRIMARY KEY,
                thread_id TEXT NOT NULL REFERENCES chat_sessions(thread_id) ON DELETE CASCADE,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                source_revision BIGINT NOT NULL,
                source TEXT NOT NULL CHECK (source IN ('talkmate_session', 'external_chat')),
                limited BOOLEAN NOT NULL DEFAULT FALSE,
                conclusion JSONB NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            """
        )
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS chat_analyses_thread_id_id
            ON chat_analyses (thread_id, id)
            """
        )
        # 沟通评分存档（REQ-05）：单次/长期两种 scope；长期评分的可比数据
        # 来自 scope='single' 的历史记录，(user_id, scope, id) 索引服务于跨会话摘要查询。
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_scores (
                id BIGSERIAL PRIMARY KEY,
                thread_id TEXT NOT NULL REFERENCES chat_sessions(thread_id) ON DELETE CASCADE,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                source_revision BIGINT NOT NULL,
                scope TEXT NOT NULL CHECK (scope IN ('single', 'long_term')),
                conclusion JSONB NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            """
        )
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS chat_scores_thread_id_id
            ON chat_scores (thread_id, id)
            """
        )
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS chat_scores_user_scope_id
            ON chat_scores (user_id, scope, id)
            """
        )
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS chat_scores_user_created_at
            ON chat_scores (user_id, created_at DESC)
            """
        )
        # 模拟练习（REQ-06）：配置 + 进行状态 + 结束后的场景化复盘。
        # user_id 可空与 chat_sessions 一致（匿名会话按 thread_id 归属）；
        # 每个会话同一时间只允许一个进行中的练习（partial unique index 兜底）。
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS simulations (
                id BIGSERIAL PRIMARY KEY,
                thread_id TEXT NOT NULL REFERENCES chat_sessions(thread_id) ON DELETE CASCADE,
                user_id TEXT REFERENCES users(id) ON DELETE CASCADE,
                source_revision BIGINT NOT NULL,
                scenario_type TEXT NOT NULL,
                scenario TEXT NOT NULL,
                persona TEXT NOT NULL,
                user_role TEXT NOT NULL DEFAULT '',
                goal TEXT NOT NULL DEFAULT '',
                mode TEXT NOT NULL CHECK (mode IN ('immersive', 'coach')),
                status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'finished')),
                review JSONB,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                finished_at TIMESTAMPTZ
            )
            """
        )
        connection.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS simulations_one_active_per_thread
            ON simulations (thread_id) WHERE status = 'active'
            """
        )
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS simulations_thread_id_id
            ON simulations (thread_id, id)
            """
        )
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS simulations_user_id_id
            ON simulations (user_id, id)
            """
        )
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS simulations_user_created_at
            ON simulations (user_id, created_at DESC)
            """
        )
        # 面试准备：简历解析存档与岗位匹配/代码仓深挖分析报告。
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS interview_resumes (
                id UUID PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                filename TEXT NOT NULL,
                file_type TEXT NOT NULL CHECK (file_type IN ('pdf', 'docx')),
                raw_text TEXT NOT NULL,
                parsed JSONB NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            """
        )
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS interview_resumes_user_created
            ON interview_resumes (user_id, created_at DESC)
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS interview_prep_reports (
                id UUID PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                resume_id UUID REFERENCES interview_resumes(id) ON DELETE SET NULL,
                kind TEXT NOT NULL CHECK (kind IN ('jd_match', 'repo_deep_dive')),
                title TEXT NOT NULL,
                input_payload JSONB NOT NULL,
                result JSONB NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            """
        )
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS interview_prep_reports_user_kind_created
            ON interview_prep_reports (user_id, kind, created_at DESC)
            """
        )
        # 模拟面试工作流：LangGraph Checkpoint 持久化表与会话业务表。
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS interview_checkpoints (
                thread_id TEXT NOT NULL,
                checkpoint_ns TEXT NOT NULL DEFAULT '',
                checkpoint_id TEXT NOT NULL,
                parent_checkpoint_id TEXT,
                type TEXT NOT NULL,
                checkpoint BYTEA NOT NULL,
                metadata_type TEXT NOT NULL,
                metadata BYTEA NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
            )
            """
        )
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS interview_checkpoints_thread_ns_id
            ON interview_checkpoints (thread_id, checkpoint_ns, checkpoint_id DESC)
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS interview_checkpoint_writes (
                thread_id TEXT NOT NULL,
                checkpoint_ns TEXT NOT NULL DEFAULT '',
                checkpoint_id TEXT NOT NULL,
                task_id TEXT NOT NULL,
                idx INTEGER NOT NULL,
                channel TEXT NOT NULL,
                type TEXT NOT NULL,
                blob BYTEA NOT NULL,
                task_path TEXT NOT NULL DEFAULT '',
                PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS interview_sessions (
                id UUID PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                thread_id TEXT UNIQUE NOT NULL,
                resume_id UUID REFERENCES interview_resumes(id) ON DELETE SET NULL,
                repo_report_id UUID REFERENCES interview_prep_reports(id) ON DELETE SET NULL,
                title TEXT NOT NULL,
                mode TEXT NOT NULL CHECK (mode IN ('baguwen', 'project_deep_dive', 'hr_star')),
                status TEXT NOT NULL CHECK (status IN ('in_progress', 'completed')),
                max_questions INTEGER NOT NULL,
                max_followups INTEGER NOT NULL,
                token_budget INTEGER NOT NULL,
                token_used INTEGER NOT NULL DEFAULT 0,
                current_question_index INTEGER NOT NULL DEFAULT 0,
                overall_score INTEGER,
                state_snapshot JSONB NOT NULL DEFAULT '{}'::jsonb,
                final_report JSONB,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            """
        )
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS interview_sessions_user_updated
            ON interview_sessions (user_id, updated_at DESC)
            """
        )
        # 面试错题本：自动归档模拟面试低分题目与薄弱知识点，支持状态追踪与复习备注。
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS interview_mistake_book (
                id UUID PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                session_id UUID REFERENCES interview_sessions(id) ON DELETE SET NULL,
                question_index INTEGER NOT NULL DEFAULT 1,
                mode TEXT NOT NULL CHECK (mode IN ('baguwen', 'project_deep_dive', 'hr_star')),
                topic TEXT NOT NULL,
                question TEXT NOT NULL,
                score INTEGER NOT NULL CHECK (score BETWEEN 1 AND 5),
                weak_points JSONB NOT NULL DEFAULT '[]'::jsonb,
                improvements JSONB NOT NULL DEFAULT '[]'::jsonb,
                reference_points JSONB NOT NULL DEFAULT '[]'::jsonb,
                status TEXT NOT NULL DEFAULT 'todo' CHECK (status IN ('todo', 'mastered')),
                review_note TEXT NOT NULL DEFAULT '',
                created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                UNIQUE (user_id, session_id, question_index)
            )
            """
        )
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS interview_mistake_book_user_status_updated
            ON interview_mistake_book (user_id, status, updated_at DESC)
            """
        )


def pgvector_extension_schema(connection: psycopg.Connection) -> str | None:
    """查询当前数据库已启用 pgvector 扩展所在的 schema 名称；未启用或为测试桩时返回 None。"""
    try:
        row = connection.execute(
            """
            SELECT n.nspname
            FROM pg_extension e
            JOIN pg_namespace n ON n.oid = e.extnamespace
            WHERE e.extname = 'vector'
            """
        ).fetchone()
    except Exception:
        return None
    if isinstance(row, tuple) and len(row) == 1 and isinstance(row[0], str) and row[0]:
        return row[0]
    return None


def _ensure_pgvector(connection: psycopg.Connection) -> str | None:
    """启用 pgvector 扩展（固定安装在 public schema，避免临时测试 schema 销毁时级联卸载）。"""
    global _PGVECTOR_WARNED
    existing = pgvector_extension_schema(connection)
    if existing is not None:
        return existing
    try:
        avail = connection.execute(
            "SELECT EXISTS (SELECT 1 FROM pg_available_extensions WHERE name = 'vector')"
        ).fetchone()
    except Exception:
        return None
    if not (isinstance(avail, tuple) and len(avail) == 1 and avail[0] is True):
        if not _PGVECTOR_WARNED:
            _PGVECTOR_WARNED = True
            logger.info("当前 PostgreSQL 实例未安装 pgvector 扩展，向量召回将自动回退至游标检索模式。")
        return None
    try:
        with connection.transaction():
            connection.execute("CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public")
    except psycopg.Error:
        if not _PGVECTOR_WARNED:
            _PGVECTOR_WARNED = True
            logger.warning("无法启用 pgvector 扩展，向量召回回退至游标检索模式。")
        return pgvector_extension_schema(connection)
    return pgvector_extension_schema(connection)


def _init_pgvector_schema(connection: psycopg.Connection) -> None:
    """为 knowledge_chunks 增加 vector(1024) 列、JSONB 自动同步触发器及 HNSW 索引。"""
    vec_schema = _ensure_pgvector(connection)
    if vec_schema is None:
        return
    schema_id = sql.Identifier(vec_schema)
    connection.execute(
        sql.SQL("ALTER TABLE knowledge_chunks ADD COLUMN IF NOT EXISTS embedding_vec {}.vector(1024)").format(
            schema_id
        )
    )
    connection.execute(
        sql.SQL(
            """
            CREATE OR REPLACE FUNCTION sync_knowledge_chunk_embedding_vec()
            RETURNS trigger AS $$
            BEGIN
                IF (
                    TG_OP = 'INSERT' AND NEW.embedding_vec IS NULL
                ) OR (
                    TG_OP = 'UPDATE'
                    AND NEW.embedding IS DISTINCT FROM OLD.embedding
                    AND NEW.embedding_vec IS NOT DISTINCT FROM OLD.embedding_vec
                ) THEN
                    IF NEW.dim = 1024
                       AND jsonb_typeof(NEW.embedding) = 'array'
                       AND jsonb_array_length(NEW.embedding) = 1024 THEN
                        BEGIN
                            NEW.embedding_vec := (NEW.embedding::text)::{schema}.vector(1024);
                        EXCEPTION WHEN OTHERS THEN
                            NEW.embedding_vec := NULL;
                        END;
                    ELSE
                        NEW.embedding_vec := NULL;
                    END IF;
                END IF;
                RETURN NEW;
            END;
            $$ LANGUAGE plpgsql
            """
        ).format(schema=schema_id)
    )
    connection.execute(
        "DROP TRIGGER IF EXISTS trg_sync_knowledge_chunk_embedding_vec ON knowledge_chunks"
    )
    connection.execute(
        """
        CREATE TRIGGER trg_sync_knowledge_chunk_embedding_vec
        BEFORE INSERT OR UPDATE ON knowledge_chunks
        FOR EACH ROW EXECUTE FUNCTION sync_knowledge_chunk_embedding_vec()
        """
    )
    connection.execute(
        sql.SQL(
            """
            UPDATE knowledge_chunks
            SET embedding_vec = (embedding::text)::{schema}.vector(1024)
            WHERE embedding_vec IS NULL
              AND dim = 1024
              AND jsonb_typeof(embedding) = 'array'
              AND jsonb_array_length(embedding) = 1024
            """
        ).format(schema=schema_id)
    )
    connection.execute(
        sql.SQL(
            """
            CREATE INDEX IF NOT EXISTS knowledge_chunks_embedding_hnsw
            ON knowledge_chunks
            USING hnsw (embedding_vec {schema}.vector_cosine_ops)
            WITH (m = 16, ef_construction = 64)
            """
        ).format(schema=schema_id)
    )


def _backfill_knowledge_bm25(connection: psycopg.Connection) -> None:
    """为升级前的历史知识子块补齐 BM25 词频与倒排索引字段。"""
    missing = connection.execute(
        """
        SELECT c.id, d.title, d.category, c.content
        FROM knowledge_chunks c
        JOIN knowledge_documents d ON c.document_pk = d.id
        WHERE c.bm25_tf IS NULL
        """
    ).fetchall()
    if not missing:
        return
    updates = []
    for chunk_id, title, category, content in missing:
        tsv_text, tf_map, doc_len = build_bm25_index_fields(title, category, content)
        updates.append((tsv_text, Jsonb(tf_map), doc_len, chunk_id))
    with connection.cursor() as cursor:
        cursor.executemany(
            """
            UPDATE knowledge_chunks
            SET search_tsv = to_tsvector('simple', %s),
                bm25_tf = %s,
                bm25_dl = %s
            WHERE id = %s
            """,
            updates,
        )


def check_connection() -> str:
    """执行 SELECT 1，返回可直接展示的结果，避免输出连接串或驱动异常详情。"""
    try:
        with get_connection() as connection:
            connection.execute("SELECT 1").fetchone()
    except DatabaseNotConfiguredError as exc:
        return str(exc)
    except psycopg.Error:
        return "PostgreSQL 连接检查失败，请检查服务状态和 DATABASE_URL 配置。"
    return "OK"
