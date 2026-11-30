"""通过 Tavily 搜索公开资料，并过滤掉不可引用或相关度过低的结果。"""

import logging
from atexit import register
from dataclasses import dataclass
from http.cookiejar import CookieJar, DefaultCookiePolicy
from threading import Lock
from urllib.parse import urlsplit

import httpx

from app.core.config import get_settings


logger = logging.getLogger(__name__)
_TAVILY_ENDPOINT = "https://api.tavily.com/search"
_MIN_WEB_SCORE = 0.50
_MAX_RESULTS = 5
_client: httpx.Client | None = None
_client_lock = Lock()


@dataclass(frozen=True)
class WebSearchHit:
    """一份可供 Agent 核对和引用的网页资料。"""

    title: str
    url: str
    summary: str


class WebSearchUnavailable(RuntimeError):
    """搜索服务未配置、调用失败或响应不可用。"""


def _get_client() -> httpx.Client:
    global _client
    with _client_lock:
        if _client is None:
            # 复用连接时仍保持各次搜索独立，丢弃服务端返回的 Cookie。
            _client = httpx.Client(
                timeout=8.0,
                trust_env=False,
                cookies=CookieJar(policy=DefaultCookiePolicy(allowed_domains=())),
            )
        return _client


@register
def _close_client() -> None:
    global _client
    with _client_lock:
        if _client is not None:
            _client.close()
            _client = None


def search_web(
    query: str, max_results: int = 5, *, raise_unavailable: bool = False
) -> list[WebSearchHit]:
    """执行一次公开资料搜索，默认在服务故障时返回空列表。"""
    query = query.strip()
    if not query or max_results <= 0:
        return []

    settings = get_settings()
    api_key = settings.tavily_api_key.get_secret_value().strip()
    try:
        if not api_key:
            raise WebSearchUnavailable("请配置 TAVILY_API_KEY。")
        limit = min(max_results, _MAX_RESULTS)
        response = _get_client().post(
            _TAVILY_ENDPOINT,
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "query": query,
                "max_results": limit,
                "search_depth": "basic",
                "include_answer": False,
                "include_raw_content": False,
                "safe_search": True,
            },
        )
        response.raise_for_status()
        payload = response.json()
        results = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(results, list):
            raise WebSearchUnavailable("Tavily 响应缺少结果列表。")
        return _usable_hits(results)[:limit]
    except (httpx.HTTPError, ValueError, WebSearchUnavailable) as exc:
        logger.warning("Tavily 搜索不可用（%s）。", type(exc).__name__)
        if raise_unavailable:
            raise WebSearchUnavailable("公开资料搜索暂不可用。") from exc
        return []


def _usable_hits(results: list) -> list[WebSearchHit]:
    hits = []
    seen_urls = set()
    for result in results:
        if not isinstance(result, dict):
            continue
        title, url, summary = (result.get(key) for key in ("title", "url", "content"))
        score = result.get("score")
        if not all(isinstance(value, str) and value.strip() for value in (title, url, summary)):
            continue
        if type(score) not in (int, float) or not _MIN_WEB_SCORE <= score <= 1:
            continue
        try:
            address = urlsplit(url)
        except ValueError:
            continue
        if address.scheme not in {"http", "https"} or not address.hostname or address.username is not None:
            continue
        if url not in seen_urls:
            hits.append(WebSearchHit(title.strip(), url, summary.strip()[:700]))
            seen_urls.add(url)
    return hits
