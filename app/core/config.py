"""全局配置模块。

业务目的：
- 把 LLM 和数据库的配置集中到一处管理；
- 敏感信息只放在 .env 文件里，.env 已被 .gitignore 排除，不会进仓库；
- 通过 LLM_PROVIDER 字段实现"模型替换接口"：换供应商只改 .env，不改代码。
"""

from functools import lru_cache
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # env_file: 从项目根目录的 .env 读取；extra="ignore": 忽略 .env 里的无关变量
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # ---- LLM 供应商配置（基于 OpenAI 兼容协议统一接入，切换供应商仅需修改 .env） ----
    llm_provider: Literal["deepseek"] | Literal["openai"] = "deepseek"

    # SecretStr: 密钥类型。直接 print(settings) 时显示为 **********，防止日志泄露
    deepseek_api_key: SecretStr = SecretStr("")
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-chat"

    openai_api_key: SecretStr = SecretStr("")
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"

    # ---- LLM 行为参数 ----
    llm_temperature: float = 0.7
    llm_timeout_seconds: int = 60
    # 是否走系统/环境代理（Windows 会把代理写进注册表，httpx 默认会读）。
    # 国内直连 DeepSeek/百炼不需要代理，默认 False；切 OpenAI 官方源时改 True。
    llm_use_system_proxy: bool = False

    # 百炼向量模型复用当前供应商的兼容端点和 API Key。
    embedding_model: str = "text-embedding-v3"
    tavily_api_key: SecretStr = SecretStr("")
    tool_backend: Literal["internal", "mcp"] = "internal"

    # ---- RAG 检索升级配置（双路混合召回 + RRF + Query Rewrite + BGE-Reranker） ----
    rag_retrieval_mode: Literal["vector", "hybrid", "hybrid_rerank"] = "hybrid_rerank"
    rag_query_rewrite_enabled: bool = True
    rag_rrf_k: int = 60
    rag_recall_top_k: int = 16
    rag_rerank_provider: Literal["local_bge", "api", "none"] = "local_bge"
    rag_rerank_model: str = "BAAI/bge-reranker-v2-m3-int8"
    rag_rerank_cache_dir: str = ""
    rag_rerank_local_files_only: bool = False
    rag_rerank_api_url: str = ""
    rag_rerank_api_key: SecretStr = SecretStr("")

    # ---- GitHub 公开代码仓解析配置 ----
    github_api_token: SecretStr = SecretStr("")
    github_timeout_seconds: float = 15.0
    github_use_system_proxy: bool = True

    # ---- 面试准备接口按用户限流配置 ----
    interview_rate_limit_window_seconds: int = 60
    interview_rate_limit_max_requests: int = 20

    # PostgreSQL 连接串可能包含密码，只有实际连接时才解包。
    database_url: SecretStr = SecretStr("")

    # 本机旧版脚本可显式启用演示身份，对外使用时保持关闭。
    allow_legacy_demo: bool = False
    auth_cookie_secure: bool = False
    # 仅在位于可信反向代理后时填写代理 IP 或 CIDR（逗号分隔）；为空时忽略 X-Forwarded-For。
    trusted_proxy_ips: str = ""
    # 聊天与流式接口按用户限流配置；max_requests <= 0 表示关闭。
    chat_rate_limit_window_seconds: int = 60
    chat_rate_limit_max_requests: int = 30
    # 对外生产环境可设为 false 关闭 /docs、/redoc 与 /openapi.json。
    expose_docs: bool = True

    # ---- 应用 ----
    app_name: str = "TalkMate"
    # 同源前端不需要 CORS；跨域使用时填写可信的具体来源，以逗号分隔。
    cors_origins: str = ""

    @property
    def active_api_key(self) -> str:
        """当前供应商对应的 API Key（已还原为普通字符串，供客户端使用）。"""
        if self.llm_provider == "deepseek":
            return self.deepseek_api_key.get_secret_value()
        return self.openai_api_key.get_secret_value()

    @property
    def active_base_url(self) -> str:
        """当前供应商的接口地址（OpenAI 兼容端点）。"""
        if self.llm_provider == "deepseek":
            return self.deepseek_base_url
        return self.openai_base_url

    @property
    def active_model(self) -> str:
        """当前供应商使用的模型名。"""
        if self.llm_provider == "deepseek":
            return self.deepseek_model
        return self.openai_model


@lru_cache
def get_settings() -> Settings:
    """进程内单例：配置只解析一次，后续直接复用。"""
    return Settings()
