"""管理 PostgreSQL 连接，为后续知识库提供基础表和独立的连通性检查。"""

from collections.abc import Iterator
from contextlib import contextmanager

import psycopg

from app.core.config import get_settings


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
    """初始化知识片段基础表，向量字段在接入 Embedding 时再添加。"""
    with get_connection() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS knowledge_chunks (
                document_id TEXT NOT NULL,
                chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
                content TEXT NOT NULL,
                metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
                PRIMARY KEY (document_id, chunk_index)
            )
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
