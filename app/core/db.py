"""管理 PostgreSQL 连接，初始化知识库、会话、个人记忆和公共案例等业务表。"""

from collections.abc import Iterator
from contextlib import contextmanager

import psycopg

from app.core.config import get_settings


# 串行化 TalkMate 的建表和旧表升级，避免并发初始化同时修改表结构。
_SCHEMA_LOCK = 4_841_097_685_522_120_014


class DatabaseNotConfiguredError(RuntimeError):
    """调用数据库功能前需要配置 DATABASE_URL。"""


@contextmanager
def get_connection() -> Iterator[psycopg.Connection]:
    """按需连接 PostgreSQL，正常退出时提交，出错则回滚，最后关闭连接。"""
    database_url = get_settings().database_url.get_secret_value().strip()
    if not database_url:
        raise DatabaseNotConfiguredError("请先在 .env 中配置 DATABASE_URL。")

    with psycopg.connect(database_url, connect_timeout=3) as connection:
        yield connection


def init_db() -> None:
    """创建项目表，保留从步骤 8 升级时的旧知识片段表。"""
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
        # 二阶段验收后清理：旧结构备份表不再需要（种子数据已在新表重建）。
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
