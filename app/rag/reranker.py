"""基于 BGE-Reranker（本地 FastEmbed ONNX 或兼容 HTTP API）的候选重排序器。"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from functools import lru_cache
from typing import Protocol

import httpx

from app.core.config import get_settings

logger = logging.getLogger(__name__)


class Reranker(Protocol):
    """对同一查询下的多个候选片段打相关性分数（0~1 概率区间），按输入顺序返回。"""

    def score(self, query: str, documents: Sequence[str]) -> list[float]: ...


def sigmoid(logit: float) -> float:
    """将 Cross-Encoder 原始 logit 映射为 (0, 1) 相关性概率，防止极端数值溢出。"""
    if not math.isfinite(logit):
        return 0.0
    if logit >= 0:
        z = math.exp(-min(logit, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(logit, -60.0))
    return z / (1.0 + z)


class LocalBgeOnnxReranker:
    """使用 FastEmbed CPU ONNX 运行 BGE Cross-Encoder（默认 BAAI/bge-reranker-v2-m3-int8）。"""

    def __init__(
        self,
        model_name: str,
        *,
        cache_dir: str | None = None,
        local_files_only: bool = False,
        threads: int | None = None,
        batch_size: int | None = None,
    ) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        kwargs: dict = {}
        if cache_dir:
            kwargs["cache_dir"] = cache_dir
        if local_files_only:
            kwargs["local_files_only"] = True
        if threads is not None:
            kwargs["threads"] = threads
        self._batch_size = batch_size
        self._encoder = TextCrossEncoder(model_name=model_name, **kwargs)

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []
        kwargs = {"batch_size": self._batch_size} if self._batch_size is not None else {}
        logits = list(self._encoder.rerank(query, list(documents), **kwargs))
        return [sigmoid(float(val)) for val in logits]


class ApiReranker:
    """兼容标准 /rerank（SiliconFlow / vLLM / Jina / Cohere）及百炼 gte-rerank 的 HTTP 重排器。"""

    def __init__(self, api_url: str, api_key: str, model_name: str, *, timeout: float = 15.0) -> None:
        self._url = api_url.strip()
        self._model = model_name
        self._client = httpx.Client(
            timeout=timeout,
            trust_env=get_settings().llm_use_system_proxy,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
        )

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []
        payload = {
            "model": self._model,
            "query": query,
            "documents": list(documents),
            "top_n": len(documents),
        }
        response = self._client.post(self._url, json=payload)
        response.raise_for_status()
        body = response.json()
        results = body.get("results") or body.get("output", {}).get("results") or []
        scores = [0.0] * len(documents)
        for item in results:
            idx = item.get("index")
            raw = item.get("relevance_score", item.get("score", 0.0))
            if isinstance(idx, int) and 0 <= idx < len(documents):
                val = float(raw)
                scores[idx] = val if 0.0 <= val <= 1.0 else sigmoid(val)
        return scores


@lru_cache(maxsize=4)
def _build_reranker(
    provider: str,
    model_name: str,
    cache_dir: str,
    local_files_only: bool,
    api_url: str,
    api_key: str,
) -> Reranker | None:
    if provider == "none":
        return None
    if provider == "api":
        if not api_url or not api_key:
            logger.warning("RAG_RERANK_PROVIDER=api 但未配置 URL 或 API Key，跳过重排序。")
            return None
        return ApiReranker(api_url, api_key, model_name)
    return LocalBgeOnnxReranker(
        model_name,
        cache_dir=cache_dir or None,
        local_files_only=local_files_only,
    )


def get_reranker() -> Reranker | None:
    """获取当前配置的重排器实例；测试可通过 monkeypatch 替换本函数注入离线桩。"""
    settings = get_settings()
    return _build_reranker(
        settings.rag_rerank_provider,
        settings.rag_rerank_model,
        settings.rag_rerank_cache_dir.strip(),
        settings.rag_rerank_local_files_only,
        settings.rag_rerank_api_url.strip(),
        (
            settings.rag_rerank_api_key.get_secret_value().strip()
            or settings.active_api_key.strip()
        ),
    )


def rerank_texts(query: str, documents: Sequence[str]) -> list[float] | None:
    """对候选文档列表做精排打分；禁用或异常时返回 None，由调用方安全降级至 RRF 顺序。"""
    if not query.strip() or not documents:
        return None
    try:
        reranker = get_reranker()
        if reranker is None:
            return None
        scores = reranker.score(query, documents)
        if len(scores) != len(documents):
            logger.warning("重排返回分数数量与候选数不一致，降级使用 RRF 排序。")
            return None
        return [float(s) if math.isfinite(float(s)) else 0.0 for s in scores]
    except Exception as exc:
        logger.warning("BGE-Reranker 调用不可用，自动降级为 RRF 融合排序", extra={"error_type": type(exc).__name__})
        return None
