"""DeepSeek 裁判协议测试。只使用假凭证和内存 HTTP 响应。"""

import asyncio
import json
import sys
from unittest.mock import Mock

import httpx
import pytest

from app.core.config import Settings
from scripts.eval_deepseek import DeepSeekJudge


KEY = "offline-test-key"
BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"
MESSAGES = [{"role": "system", "content": "请输出 JSON"}, {"role": "user", "content": "模拟回答"}]


def settings(**overrides):
    config = dict(deepseek_api_key=KEY, deepseek_base_url=BASE, deepseek_model="deepseek-v4.1-flash",
                  llm_use_system_proxy=False, llm_temperature=0.7)
    return Settings(_env_file=None, **{**config, **overrides})


@pytest.mark.parametrize("base", [BASE + "/", "https://api.deepseek.com"])
def test_judge_uses_configured_endpoint_and_json_mode(base):
    requests = []

    def complete(request):
        requests.append(request)
        return httpx.Response(200, json={
            "choices": [{"message": {"content": '{"result":"ok"}'}}],
            "usage": {"total_tokens": 53},
        })

    judge = DeepSeekJudge(settings(deepseek_base_url=base), transport=httpx.MockTransport(complete))
    assert asyncio.run(judge(MESSAGES)) == '{"result":"ok"}'
    request, = requests
    assert request.method == "POST"
    assert str(request.url) == base.rstrip("/") + "/chat/completions"
    assert request.headers["authorization"] == "Bearer " + KEY
    assert KEY.encode() not in request.content
    payload = json.loads(request.content)
    assert payload["model"] == "deepseek-v4.1-flash"
    assert payload["temperature"] == 0
    assert payload["messages"] == MESSAGES
    assert payload["response_format"] == {"type": "json_object"}
    if base.startswith(BASE):
        assert payload["enable_thinking"] is False
    else:
        assert "enable_thinking" not in payload
    summary = judge.summary()
    assert (summary["calls"], summary["usage_observed"], summary["total_tokens"]) == (1, 1, 53)
    assert KEY not in json.dumps(summary)


@pytest.mark.parametrize("failure", [401, 429, 503, "timeout", "connection"])
def test_client_failures_never_retry_or_expose_credentials(failure, caplog):
    requests = []

    def fail(request):
        requests.append(request)
        if failure == "timeout":
            raise httpx.ReadTimeout(KEY, request=request)
        if failure == "connection":
            raise httpx.ConnectError(KEY, request=request)
        return httpx.Response(failure, json={"error": {"message": KEY}})

    judge = DeepSeekJudge(settings(), transport=httpx.MockTransport(fail))
    with pytest.raises(TimeoutError if failure == "timeout" else RuntimeError) as exc:
        asyncio.run(judge(MESSAGES))
    summary = judge.summary()
    assert len(requests) == summary["calls"] == 1
    assert summary["usage_observed"] == 0 and summary["total_tokens"] is None
    assert summary["last_error"]
    assert KEY not in str(exc.value) + json.dumps(summary) + caplog.text


@pytest.mark.parametrize("overrides", [
    {"deepseek_api_key": "  "},
    {"deepseek_base_url": "http://api.deepseek.com"},
    {"deepseek_base_url": f"https://user:{KEY}@api.deepseek.com"},
    {"deepseek_base_url": f"{BASE}?key={KEY}"},
    {"deepseek_base_url": f"{BASE}/{KEY}"},
    {"deepseek_model": KEY},
])
def test_unsafe_settings_are_rejected_before_requests(overrides):
    with pytest.raises(ValueError) as exc:
        DeepSeekJudge(settings(**overrides), transport=httpx.MockTransport(lambda _: pytest.fail("unexpected HTTP")))
    assert KEY not in str(exc.value)


def test_real_flag_scores_once_and_rejects_existing_report_before_call(tmp_path, monkeypatch):
    from scripts import eval_deepseek, eval_quality
    from scripts.eval_quality_report import mock_judge
    from scripts.verify_eval_dataset import DATASET_DIR, dataset_sha256

    sample = json.loads((DATASET_DIR / "routes.json").read_bytes())[0]
    source, ids = tmp_path / "results.json", tmp_path / "ids.json"
    ids.write_text(json.dumps([sample["id"]]), encoding="utf-8")
    source.write_text(json.dumps({
        "metadata": {"mode": "chat", "dataset_sha256": dataset_sha256([sample])},
        "samples": {"纯路由样本": {sample["id"]: {"answer": "模拟回复"}}},
    }), encoding="utf-8")

    async def complete(request):
        response = await mock_judge(json.loads(request.content)["messages"])
        return httpx.Response(200, json={"choices": [{"message": {"content": response}}],
                                         "usage": {"total_tokens": 71}})

    client = DeepSeekJudge(settings(), transport=httpx.MockTransport(complete))
    factory = Mock(return_value=client)
    monkeypatch.setattr(eval_deepseek, "DeepSeekJudge", factory)
    monkeypatch.setattr("app.core.config.get_settings", settings)
    argv = ["eval_quality", "--judge", "deepseek", "--input", str(source),
            "--sample-ids", str(ids), "--output"]
    monkeypatch.setattr(sys, "argv", [*argv, str(source)])
    with pytest.raises(SystemExit):
        eval_quality.main()
    factory.assert_not_called()
    monkeypatch.setattr(sys, "argv", [*argv, str(tmp_path)])
    eval_quality.main()
    meta = json.loads((tmp_path / "quality.json").read_bytes())["metadata"]
    assert meta["judge_model"] == client.model
    assert meta["judge_usage"]["total_tokens"] == 71
    assert KEY not in (tmp_path / "quality-report.md").read_text(encoding="utf-8")
    with pytest.raises(SystemExit):
        eval_quality.main()
    factory.assert_called_once()
    assert client.calls == 1
