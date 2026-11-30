"""用请求编号关联 HTTP、模型调用和业务日志，便于在容器中排查故障。"""

import json
import logging
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from starlette.datastructures import MutableHeaders
from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send


logger = logging.getLogger(__name__)
REQUEST_ID_HEADER = "X-Request-ID"
request_id_context: ContextVar[str | None] = ContextVar("talkmate_request_id", default=None)
_LOG_FIELDS = (
    "method", "route", "status_code", "duration_ms", "provider", "model", "outcome",
    "input_tokens", "output_tokens", "total_tokens", "error_type", "error_location", "sqlstate",
)


class JsonLogFormatter(logging.Formatter):
    """每条应用日志占一行，输出预先约定的诊断字段。"""

    def format(self, record: logging.LogRecord) -> str:
        data = {
            "timestamp": datetime.fromtimestamp(record.created, timezone.utc).isoformat(
                timespec="milliseconds"
            ),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
            "request_id": getattr(record, "request_id", request_id_context.get()),
        }
        data.update({field: record.__dict__[field] for field in _LOG_FIELDS if field in record.__dict__})
        return json.dumps(data, ensure_ascii=False)


def configure_app_logging() -> None:
    """为独立运行的 TalkMate 安装应用日志处理器，兼容外部日志配置。"""
    app_logger = logging.getLogger("app")
    if app_logger.hasHandlers():
        return
    handler = logging.StreamHandler()
    handler.setFormatter(JsonLogFormatter())
    app_logger.addHandler(handler)
    app_logger.setLevel(logging.INFO)


def exception_metadata(exc: BaseException) -> dict[str, str]:
    """保留异常类型和发生位置，避免输出异常内容或局部变量。"""
    details = {"error_type": type(exc).__name__}
    trace = exc.__traceback__
    if trace is not None:
        while trace.tb_next is not None:
            trace = trace.tb_next
        filename = Path(trace.tb_frame.f_code.co_filename).name
        details["error_location"] = f"{filename}:{trace.tb_lineno}"
    return details


class RequestLoggingMiddleware:
    """给 HTTP 响应加请求编号，并在处理结束时记录路由和耗时。"""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = uuid4().hex
        context_token = request_id_context.set(request_id)
        started = perf_counter()
        status_code = 500
        response_started = False
        error: dict[str, str] = {}

        async def send_with_id(message: Message) -> None:
            nonlocal status_code, response_started
            if message["type"] == "http.response.start":
                status_code = message["status"]
                response_started = True
                MutableHeaders(scope=message)[REQUEST_ID_HEADER] = request_id
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        except Exception as exc:
            error = exception_metadata(exc)
            if response_started:
                raise
            response = PlainTextResponse("Internal Server Error", status_code=500)
            await response(scope, receive, send_with_id)
        finally:
            try:
                logger.log(
                    logging.ERROR if status_code >= 500 or error else logging.INFO,
                    "http_request",
                    extra={
                        "request_id": request_id,
                        "method": scope["method"],
                        "route": getattr(scope.get("route"), "path", None),
                        "status_code": status_code,
                        "duration_ms": round((perf_counter() - started) * 1000, 2),
                        **error,
                    },
                )
            finally:
                request_id_context.reset(context_token)
