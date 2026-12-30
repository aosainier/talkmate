"""显式启用的 DeepSeek 裁判。复用项目密钥与兼容端点，不重试、不回退。"""

from urllib.parse import urlsplit

import httpx

from app.core.config import Settings


class DeepSeekJudge:
    def __init__(self, settings: Settings, *, transport=None):
        self._key = settings.deepseek_api_key
        key = self._key.get_secret_value().strip()
        if not key or "在这里填入" in key:
            raise ValueError("请在本地配置 DEEPSEEK_API_KEY")
        base = settings.deepseek_base_url.rstrip("/")
        url = urlsplit(base)
        if url.scheme != "https" or not url.hostname or url.username is not None or url.query or url.fragment:
            raise ValueError("DEEPSEEK_BASE_URL 需要不含凭证和查询参数的 HTTPS 地址")
        self.model = settings.deepseek_model.strip()
        if not self.model or key in self.model or key in base:
            raise ValueError("请检查 DeepSeek 模型名称与端点配置")
        self._url = base + "/chat/completions"
        self._dashscope = url.hostname == "dashscope.aliyuncs.com" or url.hostname.endswith(".dashscope.aliyuncs.com")
        self._proxy = settings.llm_use_system_proxy
        self._transport = transport
        self.calls = 0
        self.tokens = 0
        self.observed = 0
        self.last_error = None

    async def __call__(self, messages: list[dict[str, str]]) -> str:
        payload = {
            "model": self.model, "messages": messages, "temperature": 0,
            "response_format": {"type": "json_object"}, "max_tokens": 1800,
        }
        if self._dashscope:
            payload["enable_thinking"] = False
        headers = {"Authorization": "Bearer " + self._key.get_secret_value().strip()}
        self.calls += 1
        try:
            async with httpx.AsyncClient(transport=self._transport, trust_env=self._proxy, timeout=30) as client:
                response = await client.post(self._url, headers=headers, json=payload)
                response.raise_for_status()
                data = response.json()
        except httpx.HTTPStatusError as exc:
            self.last_error = f"HTTP {exc.response.status_code}"
            raise RuntimeError(self.last_error) from None
        except httpx.TimeoutException:
            self.last_error = "timeout"
            raise TimeoutError from None
        except httpx.RequestError as exc:
            self.last_error = type(exc).__name__
            raise RuntimeError(self.last_error) from None
        tokens = (data.get("usage") or {}).get("total_tokens")
        if type(tokens) is int and tokens >= 0:
            self.tokens += tokens
            self.observed += 1
        return data["choices"][0]["message"]["content"]

    def summary(self):
        return {"calls": self.calls, "usage_observed": self.observed,
                "total_tokens": self.tokens if self.observed else None, "last_error": self.last_error}
