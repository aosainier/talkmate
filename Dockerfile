# 构建阶段按锁文件安装 Python 运行依赖。
ARG PYTHON_IMAGE=python:3.12-slim-bookworm
FROM ghcr.io/astral-sh/uv:0.13.10 AS uv

FROM ${PYTHON_IMAGE} AS dependencies
WORKDIR /app
ENV UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy
COPY --from=uv /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project --no-cache

# 运行阶段保留虚拟环境、后端源码和本地知识维护所需的文件。
FROM ${PYTHON_IMAGE} AS runtime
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
