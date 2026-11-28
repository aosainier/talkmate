"""LLM 客户端工厂 —— 全项目唯一创建大模型客户端的入口。

业务目的：
- TalkMate 后续所有节点（意图识别、聊天回复、复盘……）都通过 get_llm()
  获取客户端，不允许各处自己 new。换供应商 = 改 .env 一行，业务代码零改动，
  这就是需求里"预留模型替换接口"的落点。
- 在创建客户端时就把"没配 key / 填了占位符"挡下来，报清晰中文错误，
  而不是等到第一次真正调用时才收到一条晦涩的 401。

为什么用 ChatOpenAI 一个类通吃：
DeepSeek 和 OpenAI 都提供 OpenAI 兼容接口，只需不同的 base_url + model，
不需要为每家供应商写适配代码。这也是第一版坚持"单模型 + 兼容接口"的原因。
"""

from functools import lru_cache

import httpx
from langchain_openai import ChatOpenAI

from app.core.config import get_settings

# .env.example 里的占位符片段，用于识别"忘了填真实 key"
_PLACEHOLDER_MARK = "在这里填入"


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
    return ChatOpenAI(http_client=http_client, **common_kwargs)
