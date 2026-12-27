# 依赖构建阶段：基于 uv.lock 锁定安装运行时依赖，避免构建层漂移。
ARG PYTHON_IMAGE=python:3.12-slim-bookworm
FROM ghcr.io/astral-sh/uv:0.13.10 AS uv

FROM ${PYTHON_IMAGE} AS dependencies
WORKDIR /app
ENV UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy
COPY --from=uv /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock ./
ARG UV_HTTP_TIMEOUT=180
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev --no-install-project

# 运行时镜像阶段：仅拷贝虚拟环境、后端源码、MCP 服务、内置知识库与运维脚本，以非 root 用户隔离运行。
FROM ${PYTHON_IMAGE} AS runtime
LABEL org.opencontainers.image.title="TalkMate Backend" \
      org.opencontainers.image.description="FastAPI + LangGraph AI 沟通教练与面试准备后端服务" \
      org.opencontainers.image.licenses="MIT"
WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN useradd --system --user-group --no-create-home --home-dir /app talkmate
COPY --from=dependencies /app/.venv /app/.venv
COPY app/ ./app/
COPY mcp_server/ ./mcp_server/
COPY data/knowledge/ ./data/knowledge/
COPY scripts/ ./scripts/

USER talkmate
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "from urllib.request import ProxyHandler, build_opener; build_opener(ProxyHandler({})).open('http://127.0.0.1:8000/health', timeout=3).close()"]
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
