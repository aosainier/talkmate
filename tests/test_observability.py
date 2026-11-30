"""离线验证请求编号、路由耗时和异常日志的隐私边界。"""

import json
import logging
from uuid import UUID

from fastapi.testclient import TestClient

from app.core.observability import JsonLogFormatter, request_id_context
from app.main import create_app


def test_request_log_uses_route_template_and_generated_id(caplog):
    app = create_app()

    @app.get("/probe/{identifier}")
    def probe(identifier: str):
        return {"request_id": request_id_context.get()}

    caplog.set_level(logging.INFO, logger="app.core.observability")
    with TestClient(app) as client:
        first = client.get(
            "/probe/private-path?user_id=private-query",
            headers={"X-Request-ID": "untrusted-request-id"},
        )
        second = client.get("/health")

    request_id = first.headers["X-Request-ID"]
    assert UUID(request_id).hex == request_id
    assert request_id == first.json()["request_id"]
    assert request_id not in {"untrusted-request-id", second.headers["X-Request-ID"]}
    assert request_id_context.get() is None

    record = next(record for record in caplog.records if getattr(record, "request_id", None) == request_id)
    line = JsonLogFormatter().format(record)
    data = json.loads(line)
    assert data["event"] == "http_request"
    assert (data["method"], data["route"], data["status_code"]) == ("GET", "/probe/{identifier}", 200)
    assert data["duration_ms"] >= 0
    assert len(line.splitlines()) == 1
    assert all(text not in line for text in ("private-path", "private-query", "untrusted-request-id"))


def test_unhandled_error_keeps_safe_500_and_request_id(caplog):
    app = create_app()

    @app.get("/broken")
    def broken():
        raise RuntimeError("private-error-body")

    with TestClient(app) as client:
        response = client.get("/broken")

    assert response.status_code == 500
    assert response.text == "Internal Server Error"
    record = next(record for record in caplog.records if record.getMessage() == "http_request")
    line = JsonLogFormatter().format(record)
    data = json.loads(line)
    assert data["request_id"] == response.headers["X-Request-ID"]
    assert data["status_code"] == 500
    assert data["error_type"] == "RuntimeError"
    assert data["error_location"].startswith("test_observability.py:")
    assert "private-error-body" not in line
