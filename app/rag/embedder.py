"""通过百炼兼容接口把知识片段转成向量，并遵守每批 10 条的限制。"""

from functools import lru_cache
from typing import Protocol

import httpx
from langchain_openai import OpenAIEmbeddings
from openai import APIError

from app.core.config import get_settings


EMBEDDING_DIMENSIONS = 1024
_DASHSCOPE_BATCH_SIZE = 10


class Embedder(Protocol):
    """知识入库所依赖的向量化接口，支持在测试中注入离线实现。"""

    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...


class EmbeddingError(RuntimeError):
    """向量化配置无效、调用失败或响应与请求不匹配。"""


class DashScopeEmbedder:
    """将字符串分批发送给百炼，并按输入顺序合并批次结果。"""

    def __init__(self, client: OpenAIEmbeddings) -> None:
        self._client = client

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for start in range(0, len(texts), _DASHSCOPE_BATCH_SIZE):
            batch = texts[start : start + _DASHSCOPE_BATCH_SIZE]
            try:
                result = self._client.embed_documents(batch)
            except APIError as exc:
                status = getattr(exc, "status_code", None)
                detail = f"HTTP {status}" if status is not None else type(exc).__name__
                batch_number = start // _DASHSCOPE_BATCH_SIZE + 1
                raise EmbeddingError(f"百炼 Embedding 第 {batch_number} 批调用失败（{detail}）。") from exc

            if len(result) != len(batch):
                raise EmbeddingError(
                    f"百炼返回的向量数与本批文本数不一致（{len(result)} / {len(batch)}）。"
                )
            vectors.extend(result)

        return vectors


@lru_cache(maxsize=256)
def embed_query(text: str) -> list[float]:
    """带缓存的查询向量：同一文本在缓存容量内只向量化一次。

    知识检索与公共案例检索共用此入口，同一轮对同一主题不再重复调用
    Embedding API。返回的列表为缓存共享，调用方不得原地修改。
    """
    vectors = get_embedder().embed_texts([text])
    if len(vectors) != 1:
        raise EmbeddingError("百炼返回的向量数与请求数不一致。")
    return vectors[0]


@lru_cache
def get_embedder() -> DashScopeEmbedder:
    """在首次使用时创建百炼客户端，进程内复用其 HTTP 连接。"""
    settings = get_settings()
    api_key = settings.active_api_key.strip()
    if not api_key or "在这里填入" in api_key:
        raise EmbeddingError("请在 .env 中配置当前百炼端点使用的 API Key。")

    client = OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=api_key,
        base_url=settings.active_base_url,
        dimensions=EMBEDDING_DIMENSIONS,
        check_embedding_ctx_length=False,  # 百炼接收原始字符串，切分已在本地完成。
        model_kwargs={"encoding_format": "float"},
        max_retries=2,
        timeout=settings.llm_timeout_seconds,
        http_client=httpx.Client(
            timeout=settings.llm_timeout_seconds,
            trust_env=settings.llm_use_system_proxy,
        ),
    )
    return DashScopeEmbedder(client)
