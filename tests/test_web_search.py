"""用 HTTP MockTransport 验证 Tavily 请求、结果过滤和故障降级。"""

import json
from unittest.mock import Mock

import httpx
import pytest

from app.core.config import Settings
from app.rag import web_search


@pytest.fixture
def mock_tavily(monkeypatch):
    client_class = httpx.Client
    monkeypatch.setattr(web_search, "_client", None)

    def install(handler, key="fake-tavily-key"):
        monkeypatch.setattr(web_search, "get_settings", lambda: Settings(tavily_api_key=key))
        factory = Mock(
            side_effect=lambda **kwargs: client_class(transport=httpx.MockTransport(handler), **kwargs)
        )
        monkeypatch.setattr(web_search.httpx, "Client", factory)
        return factory

    yield install
    web_search._close_client()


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


def test_tavily_reuses_client_without_sharing_cookies(mock_tavily):
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(
            200, json={"results": []}, headers={"Set-Cookie": "session=first; Path=/"}
        )

    factory = mock_tavily(handler)
    web_search.search_web("倾听技巧")
    web_search.search_web("如何提问")

    factory.assert_called_once()
    assert [json.loads(request.content)["query"] for request in requests] == [
        "倾听技巧", "如何提问"
    ]
    assert all("Cookie" not in request.headers for request in requests)
    client = web_search._client
    assert client is not None and not client.is_closed
    web_search._close_client()
    assert client.is_closed


def test_tavily_timeout_does_not_crash(mock_tavily, caplog):
    def handler(request):
        raise httpx.ReadTimeout("timeout", request=request)

    mock_tavily(handler)
    assert web_search.search_web("倾听技巧") == []
    with pytest.raises(web_search.WebSearchUnavailable, match="搜索暂不可用"):
        web_search.search_web("倾听技巧", raise_unavailable=True)
    assert "ReadTimeout" in caplog.text


def test_tavily_missing_key_does_not_open_client(mock_tavily):
    factory = mock_tavily(lambda _request: pytest.fail("缺少密钥时不应搜索"), key="")
    assert web_search.search_web("倾听技巧") == []
    factory.assert_not_called()
