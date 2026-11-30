"""离线验证数据库连接行为；连接池路径按需对本机 PostgreSQL 做集成验证。"""

import os
from unittest.mock import MagicMock
from uuid import uuid4

import psycopg
import pytest
from psycopg import sql
from psycopg_pool import ConnectionPool

from app.core import db
from app.core.config import Settings


def test_check_connection_without_database_url(monkeypatch):
    monkeypatch.setattr(db, "get_settings", lambda: Settings(database_url=""))
    open_pooled = MagicMock()
    monkeypatch.setattr(db, "_open_pooled_connection", open_pooled)

    assert "配置 DATABASE_URL" in db.check_connection()
    open_pooled.assert_not_called()


def test_check_connection_executes_select(monkeypatch):
    monkeypatch.setattr(
        db, "get_settings", lambda: Settings(database_url="postgresql://localhost/talkmate")
    )
    pooled = MagicMock()
    monkeypatch.setattr(db, "_open_pooled_connection", lambda: pooled)

    assert db.check_connection() == "OK"
    pooled.__enter__.return_value.execute.assert_called_once_with("SELECT 1")
    pooled.__exit__.assert_called_once_with(None, None, None)


def test_check_connection_hides_driver_error(monkeypatch):
    monkeypatch.setattr(
        db, "get_settings", lambda: Settings(database_url="postgresql://localhost/talkmate")
    )
    driver_error = "driver error details"
    pooled = MagicMock()
    pooled.__enter__.side_effect = psycopg.OperationalError(driver_error)
    monkeypatch.setattr(db, "_open_pooled_connection", lambda: pooled)

    result = db.check_connection()
    assert "连接检查失败" in result
    assert driver_error not in result


def test_scope_shares_one_connection_and_restores_outside(monkeypatch):
    """读阶段作用域内的多次 get_connection 只获取一次连接，作用域外恢复独立获取。"""
    monkeypatch.setattr(
        db, "get_settings", lambda: Settings(database_url="postgresql://localhost/talkmate")
    )
    pooled = MagicMock()
    shared = pooled.__enter__.return_value
    acquired = []

    def counting_open():
        acquired.append(1)
        return pooled

    monkeypatch.setattr(db, "_open_pooled_connection", counting_open)

    with db.connection_scope():
        with db.get_connection() as first:
            with db.get_connection() as second:
                assert first is second is shared
        assert acquired == [1]

    with db.get_connection():
        pass
    assert acquired == [1, 1]


def test_scope_degrades_to_per_query_when_pool_unavailable(monkeypatch):
    """池不可用时作用域退化为透传，查询按既有错误语义自行处理。"""
    monkeypatch.setattr(
        db, "get_settings", lambda: Settings(database_url="postgresql://localhost/talkmate")
    )

    def no_pool():
        raise db.DatabaseNotConfiguredError("单元测试不使用连接池。")

    monkeypatch.setattr(db, "_open_pooled_connection", no_pool)
    with db.connection_scope():
        with pytest.raises(db.DatabaseNotConfiguredError):
            with db.get_connection():
                pass


@pytest.mark.skipif(
    os.getenv("TALKMATE_TEST_LOCAL_POSTGRES") != "1",
    reason="本机 PostgreSQL 连通性测试需设置 TALKMATE_TEST_LOCAL_POSTGRES=1",
)
def test_local_postgresql_connection(local_db_connection):
    assert local_db_connection.execute("SELECT 1").fetchone() == (1,)


@pytest.mark.parametrize("run", ["first", "second"])
def test_shared_db_rolls_back_each_test(isolated_db, run):
    """两个独立用例插入同一个主键，确认上一用例的记录已回滚。"""
    with isolated_db() as connection:
        row = connection.execute(
            "INSERT INTO users (id) VALUES ('rollback-fixture-probe') RETURNING id"
        ).fetchone()
    assert row == ("rollback-fixture-probe",), run


# ---------- 连接池集成（本机 PostgreSQL 独立 schema） ----------


@pytest.fixture
def pooled_schema_db(local_db_connection, offline_db_pool, monkeypatch):
    """独立 schema + 测试专属连接池：端到端验证池路径且不污染开发者库。"""
    schema = f"test_talkmate_pool_{uuid4().hex}"
    local_db_connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    url = db.get_settings().database_url.get_secret_value()
    pool = ConnectionPool(
        url,
        min_size=1,
        max_size=2,
        name="talkmate-test",
        open=False,
        kwargs={"options": f"-c search_path={schema}"},
        check=ConnectionPool.check_connection,
        reset=db._reset_connection_state,
    )
    pool.open()
    monkeypatch.setattr(db, "_get_pool", lambda: pool)
    db.init_db()
    try:
        yield pool, schema
    finally:
        pool.close()
        local_db_connection.execute(
            sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema))
        )


def test_chat_round_acquires_two_pool_connections(
    pooled_schema_db, local_db_connection, make_fake_llm, monkeypatch
):
    """一轮普通聊天恰好 2 次连接获取：读阶段作用域 1 次 + 提交 1 次（性能任务 3）。"""
    acquired = []
    real_open = db._open_pooled_connection

    def counting_open():
        acquired.append(1)
        return real_open()

    monkeypatch.setattr(db, "_open_pooled_connection", counting_open)

    make_fake_llm()  # 默认意图：普通交流；回复 fake-reply
    from fastapi.testclient import TestClient

    from app.main import app

    thread_id = f"pool-{uuid4().hex}"
    client = TestClient(app)
    response = client.post(
        "/api/chat",
        json={
            "message": "今天有点累，随便聊聊",
            "thread_id": thread_id,
            "user_id": "pool-user",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["reply"] == "fake-reply"
    assert body["next_action"] == "casual_chat"
    # 历史/记忆/评分摘要/成长轨迹/进行中练习共享 1 次，append_turn 另占 1 次
    assert acquired == [1, 1]

    # 读写确实经过连接池落在独立 schema（防计数断言恒真）
    _, schema = pooled_schema_db
    rows = local_db_connection.execute(
        sql.SQL("SELECT role, content FROM {}.chat_messages WHERE thread_id = %s ORDER BY id")
        .format(sql.Identifier(schema)),
        (thread_id,),
    ).fetchall()
    assert [(role, content) for role, content in rows] == [
        ("user", "今天有点累，随便聊聊"),
        ("assistant", "fake-reply"),
    ]
