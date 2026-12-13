"""账号 API 与私人资源的登录身份校验。"""

from collections import OrderedDict
from contextlib import contextmanager
from ipaddress import ip_address, ip_network
from re import fullmatch
from threading import Lock
from time import monotonic
from typing import Annotated

import psycopg
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field, SecretStr

from app.core import auth
from app.core.config import get_settings
from app.core.db import DatabaseNotConfiguredError


router = APIRouter(prefix="/api/auth", tags=["auth"])
SESSION_COOKIE = "talkmate_session"
_REQUEST_HEADER = "X-TalkMate-Request"
_ATTEMPT_WINDOW = 60
_ATTEMPT_LIMIT = 20
_attempts: OrderedDict[str, tuple[float, int]] = OrderedDict()
_attempt_lock = Lock()


class Credentials(BaseModel):
    username: str = Field(min_length=3, max_length=32, pattern=r"^[A-Za-z0-9_]+$")
    password: SecretStr


class AccountResponse(BaseModel):
    user_id: str
    username: str


@contextmanager
def _auth_storage():
    try:
        yield
    except (DatabaseNotConfiguredError, psycopg.Error) as exc:
        raise HTTPException(status_code=503, detail="账号服务暂时不可用，请稍后再试") from exc


def _require_request_header(request: Request) -> None:
    if request.headers.get(_REQUEST_HEADER) != "1":
        raise HTTPException(status_code=403, detail="请求来源验证失败")


def _is_trusted_proxy(host: str, raw_entries: str) -> bool:
    """判断直接对端 IP 是否属于显式配置的可信反向代理。"""
    try:
        addr = ip_address(host)
    except ValueError:
        return False
    for item in raw_entries.split(","):
        entry = item.strip()
        if not entry:
            continue
        try:
            network = ip_network(entry, strict=False)
        except ValueError:
            continue
        if addr in network:
            return True
    return False


def _client_ip(request: Request) -> str:
    """仅当直连对端为可信代理时解析 X-Forwarded-For，否则忽略以防伪造。"""
    peer = request.client.host if request.client else "unknown"
    trusted = get_settings().trusted_proxy_ips.strip()
    if not trusted or not _is_trusted_proxy(peer, trusted):
        return peer
    forwarded = request.headers.get("X-Forwarded-For", "")
    candidates = [item.strip() for item in forwarded.split(",") if item.strip()]
    valid_ips: list[str] = []
    for candidate in candidates:
        try:
            valid_ips.append(str(ip_address(candidate)))
        except ValueError:
            continue
    for candidate in reversed(valid_ips):
        if not _is_trusted_proxy(candidate, trusted):
            return candidate
    return valid_ips[0] if valid_ips else peer


def _limit_credentials(request: Request) -> None:
    _require_request_header(request)
    client = _client_ip(request)
    now = monotonic()
    with _attempt_lock:
        started, count = _attempts.get(client, (now, 0))
        if now - started >= _ATTEMPT_WINDOW:
            started, count = now, 0
        if count >= _ATTEMPT_LIMIT:
            raise HTTPException(status_code=429, detail="尝试次数过多，请稍后再试")
        _attempts[client] = (started, count + 1)
        _attempts.move_to_end(client)
        if len(_attempts) > 1024:
            _attempts.popitem(last=False)


def _request_token(request: Request) -> str | None:
    token = request.cookies.get(SESSION_COOKIE, "")
    return token if fullmatch(r"[A-Za-z0-9_-]{43}", token) else None


def _find_account(request: Request, response: Response) -> auth.Account | None:
    response.headers["Cache-Control"] = "no-store"
    token = _request_token(request)
    if token is not None:
        with _auth_storage():
            account = auth.find_session(token)
        if account is not None:
            if request.method not in {"GET", "HEAD", "OPTIONS"}:
                _require_request_header(request)
            return account
    return None


def require_account(request: Request, response: Response) -> auth.Account:
    account = _find_account(request, response)
    if account is None:
        raise HTTPException(status_code=401, detail="请先登录")
    return account


def account_or_demo(request: Request, response: Response) -> auth.Account | None:
    account = _find_account(request, response)
    if account is None and (SESSION_COOKIE in request.cookies or not get_settings().allow_legacy_demo):
        raise HTTPException(status_code=401, detail="请先登录")
    return account


RequiredAccount = Annotated[auth.Account, Depends(require_account)]
AccountOrDemo = Annotated[auth.Account | None, Depends(account_or_demo)]


def owner_id(account: auth.Account | None, supplied_id: str | None) -> str | None:
    if account is not None:
        if supplied_id is not None and supplied_id != account.user_id:
            raise HTTPException(status_code=403, detail="无权访问其他账号的数据")
        return account.user_id
    if supplied_id and supplied_id.startswith(auth.ACCOUNT_ID_PREFIX):
        raise HTTPException(status_code=401, detail="请先登录")
    return supplied_id


def _set_session_cookie(request: Request, response: Response, token: str) -> None:
    response.headers["Cache-Control"] = "no-store"
    response.set_cookie(
        SESSION_COOKIE, token, max_age=int(auth.SESSION_LIFETIME.total_seconds()),
        httponly=True, samesite="strict", secure=get_settings().auth_cookie_secure or request.url.scheme == "https",
    )


@router.post("/register", status_code=201, response_model=AccountResponse, dependencies=[Depends(_limit_credentials)])
def register(credentials: Credentials, request: Request, response: Response) -> auth.Account:
    password = credentials.password.get_secret_value()
    if not 8 <= len(password) <= 128:
        raise HTTPException(status_code=422, detail="密码需包含 8 至 128 个字符")
    try:
        with _auth_storage():
            account, token = auth.register(credentials.username.lower(), password, _request_token(request))
    except auth.UsernameTaken as exc:
        raise HTTPException(status_code=409, detail="该用户名已被使用") from exc
    _set_session_cookie(request, response, token)
    return account


@router.post("/login", response_model=AccountResponse, dependencies=[Depends(_limit_credentials)])
def login(credentials: Credentials, request: Request, response: Response) -> auth.Account:
    password = credentials.password.get_secret_value()
    if not 8 <= len(password) <= 128:
        raise HTTPException(status_code=401, detail="用户名或密码错误")
    with _auth_storage():
        account = auth.authenticate(credentials.username.lower(), password)
        if account is None:
            raise HTTPException(status_code=401, detail="用户名或密码错误")
        token = auth.start_session(account, _request_token(request))
    _set_session_cookie(request, response, token)
    return account


@router.get("/me", response_model=AccountResponse)
def me(account: RequiredAccount) -> auth.Account:
    return account


@router.post("/logout", status_code=204, dependencies=[Depends(_require_request_header)])
def logout(request: Request) -> Response:
    token = _request_token(request)
    if token is not None:
        with _auth_storage():
            auth.end_session(token)
    response = Response(status_code=204, headers={"Cache-Control": "no-store"})
    response.delete_cookie(
        SESSION_COOKIE,
        httponly=True,
        samesite="strict",
        secure=get_settings().auth_cookie_secure or request.url.scheme == "https",
    )
    return response
