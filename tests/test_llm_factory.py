"""LLM 工厂测试（离线、零成本：不产生任何真实 API 调用）。

验证目标：
1. 没配 key 时，报清晰错误而不是晦涩的 401。
2. 填了 .env.example 占位符时被拒绝。
3. key 正常时能创建出客户端，且参数来自配置。

测试通过环境变量 + 清缓存来模拟不同配置，
不会碰你 .env 里的真实 key（环境变量优先级高于 .env 文件）。
"""

import asyncio
import json
import logging
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel

from app.core import llm as llm_module
from app.core.config import get_settings
from app.core.observability import JsonLogFormatter
from app.main import create_app


@pytest.fixture(autouse=True)
def _reset_caches():
    """每个测试结束后清空两个缓存，避免测试配置污染其他测试。"""
    yield
    get_settings.cache_clear()
    llm_module.get_llm.cache_clear()


def _use_config(monkeypatch, key: str):
    """临时改环境变量并清缓存，让 Settings 按测试需要重新读取。"""
    monkeypatch.setenv("LLM_PROVIDER", "deepseek")
    monkeypatch.setenv("DEEPSEEK_API_KEY", key)
    get_settings.cache_clear()
    llm_module.get_llm.cache_clear()


def test_missing_key_raises_clear_error(monkeypatch):
    _use_config(monkeypatch, "")
    with pytest.raises(RuntimeError, match="API Key 为空"):
        llm_module.get_llm()


def test_placeholder_key_rejected(monkeypatch):
    _use_config(monkeypatch, "sk-在这里填入你的key")
    with pytest.raises(RuntimeError, match="占位符"):
        llm_module.get_llm()


def test_valid_key_creates_client(monkeypatch):
    _use_config(monkeypatch, "sk-test-dummy-not-a-real-key")
    client = llm_module.get_llm()
    # 客户端模型名应与当前配置一致（断言跟随配置，而不是硬编码模型名）
    assert client.model_name == get_settings().active_model
    # 同一进程内第二次获取应复用同一个实例（lru_cache 生效）
    assert llm_module.get_llm() is client


class Decision(BaseModel):
    accepted: bool


@pytest.mark.parametrize("mode", ["plain", "structured", "tool", "error", "no_usage"])
def test_model_call_logs_usage_and_request_id_offline(monkeypatch, caplog, mode):
    _use_config(monkeypatch, "sk-observability-example")
    monkeypatch.setenv("LLM_USE_SYSTEM_PROXY", "false")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://provider.invalid/v1")
    caplog.set_level(logging.INFO, logger="app.core.llm")

    def respond(request):
        assert request.url.host == "provider.invalid"
        if mode == "error":
            return httpx.Response(401, json={"error": {"message": "private-provider-error"}})
        message = {"role": "assistant", "content": '{"accepted": true}'}
        if mode == "tool":
            message["content"] = None
            message["tool_calls"] = [{
                "id": "call-test", "type": "function",
                "function": {"name": "Decision", "arguments": '{"accepted": true}'},
            }]
        completion = {
            "id": "chatcmpl-test", "object": "chat.completion", "created": 1,
            "model": "test-model", "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        }
        if mode != "no_usage":
            completion["usage"] = {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}
        return httpx.Response(200, json=completion)

    with httpx.Client(transport=httpx.MockTransport(respond)) as transport:
        async_transport = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        monkeypatch.setattr(
            llm_module,
            "httpx",
            SimpleNamespace(Client=lambda **kwargs: transport, AsyncClient=lambda **kwargs: async_transport),
        )
        app = create_app()

        @app.get("/probe-model")
        def probe_model():
            model = llm_module.get_llm()
            prompt = "private-model-prompt"
            if mode == "structured":
                return {"accepted": model.with_structured_output(Decision).invoke(prompt).accepted}
            if mode == "tool":
                message = model.bind_tools([Decision]).invoke(prompt)
                return message.tool_calls[0]["args"]
            model.invoke(prompt)
            return {"accepted": True}

        with TestClient(app) as client:
            response = client.get("/probe-model")
        asyncio.run(async_transport.aclose())

    records = [record for record in caplog.records if record.getMessage() == "llm_call"]
    assert len(records) == 1
    line = JsonLogFormatter().format(records[0])
    data = json.loads(line)
    assert data["request_id"] == response.headers["X-Request-ID"]
    assert data["provider"] == "deepseek" and data["model"] == get_settings().active_model
    assert data["duration_ms"] >= 0
    tokens = data["input_tokens"], data["output_tokens"], data["total_tokens"]
    assert tokens == ((None, None, None) if mode in {"no_usage", "error"} else (7, 3, 10))
    if mode == "error":
        assert response.status_code == 500
        assert data["outcome"] == "error"
        assert data["error_type"].endswith("AuthenticationError")
    else:
        assert response.json() == {"accepted": True}
        assert data["outcome"] == "ok"
    assert all(text not in line for text in (
        "private-model-prompt", "private-provider-error", "sk-observability-example",
    ))
