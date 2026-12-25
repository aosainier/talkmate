"""FastAPI 应用入口。

业务目的：
- 统一装配账号认证、会话聊天、个人记忆与面试准备等 API 路由；
- 应用工厂模式：测试与正式启动走同一条创建路径；
- CORS 按部署配置允许前端来源，HTTP 日志使用统一的请求编号和耗时字段。
"""

from fastapi import FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.auth import router as auth_router
from app.api.chat import router as chat_router
from app.api.interview import router as interview_router
from app.api.memory import router as memory_router
from app.core.config import get_settings
from app.core.observability import REQUEST_ID_HEADER, RequestLoggingMiddleware, configure_app_logging


def create_app() -> FastAPI:
    configure_app_logging()
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        docs_url="/docs" if settings.expose_docs else None,
        redoc_url="/redoc" if settings.expose_docs else None,
        openapi_url="/openapi.json" if settings.expose_docs else None,
    )

    origins = [origin for item in settings.cors_origins.split(",") if (origin := item.strip()) and origin != "*"]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "X-TalkMate-Request", "Accept"],
        expose_headers=[REQUEST_ID_HEADER],
    )
    app.add_middleware(RequestLoggingMiddleware)
    app.include_router(auth_router)
    app.include_router(chat_router)
    app.include_router(memory_router)
    app.include_router(interview_router)

    @app.exception_handler(RequestValidationError)
    async def validate_request(request: Request, exc: RequestValidationError):
        if request.url.path in {"/api/auth/login", "/api/auth/register"}:
            return JSONResponse(status_code=422, content={"detail": "请输入 3 至 32 位字母、数字或下划线组成的用户名和有效密码"})
        return await request_validation_exception_handler(request, exc)

    @app.get("/health")
    def health() -> dict:
        """健康检查：回显当前 LLM 供应商，方便确认 .env 是否生效。"""
        return {
            "status": "ok",
            "app": settings.app_name,
            "llm_provider": settings.llm_provider,
        }

    return app


app = create_app()
