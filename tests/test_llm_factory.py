"""LLM 工厂测试（离线、零成本：不产生任何真实 API 调用）。

验证目标：
1. 没配 key 时，报清晰错误而不是晦涩的 401。
2. 填了 .env.example 占位符时被拒绝。
3. key 正常时能创建出客户端，且参数来自配置。

测试通过环境变量 + 清缓存来模拟不同配置，
不会碰你 .env 里的真实 key（环境变量优先级高于 .env 文件）。
"""

import pytest

from app.core import llm as llm_module
from app.core.config import get_settings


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
