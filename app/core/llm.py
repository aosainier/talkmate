"""LLM 客户端工厂 —— 全项目唯一创建大模型客户端的入口。

业务目的：
- TalkMate 后续所有节点（意图识别、聊天回复、复盘……）都通过 get_llm()
  获取客户端，不允许各处自己 new。换供应商 = 改 .env 一行，业务代码零改动，
  这就是需求里"预留模型替换接口"的落点。
- 在创建客户端时就把"没配 key / 填了占位符"挡下来，报清晰中文错误，
  而不是等到第一次真正调用时才收到一条晦涩的 401。

为什么用 ChatOpenAI 一个类通吃：
DeepSeek 和 OpenAI 都提供 OpenAI 兼容接口，只需不同的 base_url + model，
不需要为每家供应商写适配代码。切换供应商仅需修改 .env 配置，业务代码零改动。
"""

import logging
from functools import lru_cache
from threading import Lock
from time import perf_counter
from uuid import UUID

import httpx
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langchain_openai import ChatOpenAI

from app.core.config import get_settings
from app.core.observability import request_id_context

# .env.example 里的占位符片段，用于识别"忘了填真实 key"
_PLACEHOLDER_MARK = "在这里填入"
logger = logging.getLogger(__name__)


def _token_counts(result: LLMResult | None) -> dict[str, int | None]:
    if result is not None:
        usage = (result.llm_output or {}).get("token_usage")
        if isinstance(usage, dict) and usage:
            return {
                "input_tokens": usage.get("prompt_tokens"),
                "output_tokens": usage.get("completion_tokens"),
                "total_tokens": usage.get("total_tokens"),
            }
        for generations in result.generations:
            for generation in generations:
                if isinstance(generation, ChatGeneration) and isinstance(generation.message, AIMessage):
                    metadata = generation.message.usage_metadata
                    if metadata:
                        return {
                            "input_tokens": metadata.get("input_tokens"),
                            "output_tokens": metadata.get("output_tokens"),
                            "total_tokens": metadata.get("total_tokens"),
                        }
    return {"input_tokens": None, "output_tokens": None, "total_tokens": None}


class _LLMLoggingCallback(BaseCallbackHandler):
    """在模型层计时，覆盖普通聊天、工具调用和结构化输出。"""

    run_inline = True

    def __init__(self, provider: str, model: str) -> None:
        self.provider = provider
        self.model = model
        self._lock = Lock()
        self._active: dict[UUID, tuple[float, str | None]] = {}

    def on_chat_model_start(self, serialized, messages, *, run_id: UUID, **kwargs) -> None:
        with self._lock:
            self._active[run_id] = (perf_counter(), request_id_context.get())

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs) -> None:
        self._record_call(run_id, result=response)

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs) -> None:
        self._record_call(run_id, error=error)

    def _record_call(
        self, run_id: UUID, *, result: LLMResult | None = None, error: BaseException | None = None
    ) -> None:
        with self._lock:
            call = self._active.pop(run_id, None)
        if call is None:
            return
        started, request_id = call
        logger.log(
            logging.WARNING if error is not None else logging.INFO,
            "llm_call",
            extra={
                "request_id": request_id,
                "provider": self.provider,
                "model": self.model,
                "duration_ms": round((perf_counter() - started) * 1000, 2),
                "outcome": "error" if error is not None else "ok",
                "error_type": type(error).__name__ if error is not None else None,
                **_token_counts(result),
            },
        )


@lru_cache
def get_llm() -> ChatOpenAI:
    """创建（并缓存）当前供应商的聊天模型客户端。

    lru_cache：整个进程共享同一个客户端实例。
    ChatOpenAI 内部维护连接池，重复创建既浪费又可能触发供应商限流。
    """
    settings = get_settings()

    api_key = settings.active_api_key
    if not api_key.strip():
        raise RuntimeError(
            f"LLM_PROVIDER={settings.llm_provider} 但对应的 API Key 为空。"
            "请在项目根目录的 .env 中填入密钥后重启服务。"
        )
    if _PLACEHOLDER_MARK in api_key:
        raise RuntimeError(
            "API Key 仍是 .env.example 的占位符，请复制 .env.example 为 "
            ".env 并填入真实密钥。"
        )

    common_kwargs = {
        "model": settings.active_model,
        "api_key": api_key,
        "base_url": settings.active_base_url,
        "temperature": settings.llm_temperature,
        "max_retries": 2,  # 网络抖动时自动重试 2 次，提高 Demo 稳定性
        "callbacks": [_LLMLoggingCallback(settings.llm_provider, settings.active_model)],
    }

    if settings.llm_use_system_proxy:
        # 显式要求走系统代理（如切到 OpenAI 官方源），由 SDK 自行读取代理配置
        return ChatOpenAI(timeout=settings.llm_timeout_seconds, **common_kwargs)

    # 默认绕过系统/环境代理直连：
    # Windows 注册表里残留的代理（如已退出的代理工具）会让 httpx 握手超时，
    # 而 curl 等工具不受影响，问题非常隐蔽，这里显式禁用以求行为可预期。
    # 超时直接配置在 httpx 客户端上（自定义 http_client 时不能再传 timeout 参数）。
    http_client = httpx.Client(
        trust_env=False,
        timeout=settings.llm_timeout_seconds,
    )
    http_async_client = httpx.AsyncClient(trust_env=False, timeout=settings.llm_timeout_seconds)
    return ChatOpenAI(http_client=http_client, http_async_client=http_async_client, **common_kwargs)



_LOW_LATENCY_DASH_SCOPE_PREFIXES = (
    "deepseek-v4",
    "deepseek-v3.2",
    "qwen3",
    "qwen-plus",
    "qwen-turbo",
    "qwen-flash",
)


def without_thinking_for_simple_request(model):
    """Keep the configured provider/model; opt out of thinking for hybrid DashScope models."""
    from urllib.parse import urlsplit

    if not isinstance(model, ChatOpenAI):
        return model
    if (model.extra_body or {}).get("enable_thinking") is False:
        return model

    settings = get_settings()
    host = (urlsplit(settings.active_base_url).hostname or "").lower()
    is_dashscope = host == "dashscope.aliyuncs.com" or (host.endswith(".aliyuncs.com") and "dashscope" in host)
    model_name = settings.active_model.strip().lower()
    if is_dashscope and model_name.startswith(_LOW_LATENCY_DASH_SCOPE_PREFIXES):
        return model.model_copy(update={"extra_body": {**(model.extra_body or {}), "enable_thinking": False}})
    return model
