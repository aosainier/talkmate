"""FastAPI 应用入口。

业务目的：
- 第一阶段提供 /health 健康检查 + /api/chat 聊天接口 + /api/chat/{id}/history；
- 应用工厂模式：测试与正式启动走同一条创建路径；
- CORS 按部署配置允许前端来源，HTTP 日志使用统一的请求编号和耗时字段。
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.chat import router as chat_router
from app.api.memory import router as memory_router
from app.core.config import get_settings
from app.core.observability import REQUEST_ID_HEADER, RequestLoggingMiddleware, configure_app_logging


def create_app() -> FastAPI:
    configure_app_logging()
    settings = get_settings()
    app = FastAPI(title=settings.app_name, version="0.1.0")

    origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=[REQUEST_ID_HEADER],
    )
    app.add_middleware(RequestLoggingMiddleware)
    app.include_router(chat_router)
    app.include_router(memory_router)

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
