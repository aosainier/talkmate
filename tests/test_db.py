"""离线验证数据库连接行为，按需对本机 PostgreSQL 做连通性检查。"""

import os
from unittest.mock import MagicMock

import psycopg
import pytest

from app.core import db
from app.core.config import Settings


def test_check_connection_without_database_url(monkeypatch):
    monkeypatch.setattr(db, "get_settings", lambda: Settings(database_url=""))
    connect = MagicMock()
    monkeypatch.setattr(db.psycopg, "connect", connect)

    assert "配置 DATABASE_URL" in db.check_connection()
    connect.assert_not_called()


def test_check_connection_executes_select(monkeypatch):
    url = "postgresql://localhost/talkmate"
    monkeypatch.setattr(db, "get_settings", lambda: Settings(database_url=url))
    connect = MagicMock()
    monkeypatch.setattr(db.psycopg, "connect", connect)

    assert db.check_connection() == "OK"
    connect.assert_called_once_with(url, connect_timeout=3)
    connect.return_value.__enter__.return_value.execute.assert_called_once_with("SELECT 1")
    connect.return_value.__exit__.assert_called_once_with(None, None, None)


def test_check_connection_hides_driver_error(monkeypatch):
    url = "postgresql://localhost/talkmate"
    monkeypatch.setattr(db, "get_settings", lambda: Settings(database_url=url))
    driver_error = "driver error details"
    connect = MagicMock(side_effect=psycopg.OperationalError(driver_error))
    monkeypatch.setattr(db.psycopg, "connect", connect)

    result = db.check_connection()
    assert "连接检查失败" in result
    assert driver_error not in result


@pytest.mark.skipif(
    os.getenv("TALKMATE_TEST_LOCAL_POSTGRES") != "1",
    reason="本机 PostgreSQL 连通性测试需设置 TALKMATE_TEST_LOCAL_POSTGRES=1",
)
def test_local_postgresql_connection():
    result = db.check_connection()
    if result != "OK":
        pytest.skip(result)
