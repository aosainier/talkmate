"""用 HTTP MockTransport 验证 Tavily 请求、结果过滤和故障降级。"""

import json

import httpx
import pytest

from app.core.config import Settings
from app.rag import web_search


@pytest.fixture
def mock_tavily(monkeypatch):
    client_class = httpx.Client

    def install(handler, key="fake-tavily-key"):
        monkeypatch.setattr(web_search, "get_settings", lambda: Settings(tavily_api_key=key))
        monkeypatch.setattr(
            web_search.httpx,
            "Client",
            lambda **kwargs: client_class(transport=httpx.MockTransport(handler), **kwargs),
        )

    return install


def test_tavily_request_and_response_filtering(mock_tavily):
    valid = {"title": "公开指南", "url": "https://example.org/guide", "content": "摘要", "score": 0.9}

    def handler(request):
        assert str(request.url) == "https://api.tavily.com/search"
        assert request.headers["Authorization"] == "Bearer fake-tavily-key"
        body = json.loads(request.content)
        assert body["query"] == "倾听技巧"
        assert body["max_results"] == 5
        assert body["include_raw_content"] is False
        return httpx.Response(200, json={"results": [
            valid, valid, {**valid, "url": "https://example.org/low", "score": 0.2},
            {**valid, "url": "file:///not-a-web-source"},
        ]})

    mock_tavily(handler)
    assert web_search.search_web(" 倾听技巧 ", max_results=20) == [
        web_search.WebSearchHit("公开指南", "https://example.org/guide", "摘要")
    ]


def test_tavily_timeout_and_missing_key_do_not_crash(mock_tavily, caplog):
    def handler(request):
        raise httpx.ReadTimeout("timeout", request=request)

    mock_tavily(handler)
    assert web_search.search_web("倾听技巧") == []
    with pytest.raises(web_search.WebSearchUnavailable, match="搜索暂不可用"):
        web_search.search_web("倾听技巧", raise_unavailable=True)
    assert "ReadTimeout" in caplog.text

    mock_tavily(lambda _request: pytest.fail("缺少密钥时不应搜索"), key="")
    assert web_search.search_web("倾听技巧") == []
