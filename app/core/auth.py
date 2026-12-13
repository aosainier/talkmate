"""存储账号、验证密码，并管理可撤销的登录会话。"""

from dataclasses import dataclass
from datetime import timedelta
from hashlib import scrypt, sha256
from secrets import compare_digest, token_bytes, token_urlsafe
from uuid import uuid4

from app.core import db


ACCOUNT_ID_PREFIX = "account-"
SESSION_LIFETIME = timedelta(days=7)


@dataclass(frozen=True)
class Account:
    user_id: str
    username: str


class UsernameTaken(Exception):
    """同名账号已经存在。"""


def _password_hash(password: str, salt: bytes) -> bytes:
    return scrypt(password.encode("utf-8"), salt=salt, n=2**15, r=8, p=3, maxmem=64 * 1024**2, dklen=32)


def register(username: str, password: str, previous_token: str | None) -> tuple[Account, str]:
    user_id = ACCOUNT_ID_PREFIX + uuid4().hex
    account = Account(user_id, username)
    salt = token_bytes(16)
    password_hash = _password_hash(password, salt)
    with db.get_connection() as connection:
        connection.execute("INSERT INTO users (id) VALUES (%s)", (user_id,))
        inserted = connection.execute(
            """
            INSERT INTO accounts (user_id, username, password_salt, password_hash)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (username) DO NOTHING RETURNING user_id
            """,
            (user_id, username, salt, password_hash),
        ).fetchone()
        if inserted is None:
            raise UsernameTaken
        token = _issue_session(connection, account, previous_token)
    return account, token


def authenticate(username: str, password: str) -> Account | None:
    with db.get_connection() as connection:
        row = connection.execute(
            "SELECT user_id, password_salt, password_hash FROM accounts WHERE username = %s",
            (username,),
        ).fetchone()
    # 同样计算不存在的用户名，以缩小响应时间差异。
    user_id, salt, expected = row or (None, bytes(16), bytes(32))
    matches = compare_digest(_password_hash(password, salt), expected)
    return Account(user_id, username) if matches and user_id is not None else None


def _token_hash(token: str) -> bytes:
    return sha256(token.encode("utf-8")).digest()


def _issue_session(connection, account: Account, previous_token: str | None) -> str:
    token = token_urlsafe(32)
    connection.execute("DELETE FROM auth_sessions WHERE expires_at <= now()")
    if previous_token:
        connection.execute("DELETE FROM auth_sessions WHERE token_hash = %s", (_token_hash(previous_token),))
    connection.execute(
        "INSERT INTO auth_sessions (token_hash, user_id, expires_at) VALUES (%s, %s, now() + %s)",
        (_token_hash(token), account.user_id, SESSION_LIFETIME),
    )
    return token


def start_session(account: Account, previous_token: str | None) -> str:
    with db.get_connection() as connection:
        return _issue_session(connection, account, previous_token)


def find_session(token: str) -> Account | None:
    with db.get_connection() as connection:
        row = connection.execute(
            """
            SELECT a.user_id, a.username FROM auth_sessions s JOIN accounts a USING (user_id)
            WHERE s.token_hash = %s AND s.expires_at > now()
            """,
            (_token_hash(token),),
        ).fetchone()
    return Account(*row) if row else None


def end_session(token: str) -> None:
    with db.get_connection() as connection:
        connection.execute("DELETE FROM auth_sessions WHERE token_hash = %s", (_token_hash(token),))
