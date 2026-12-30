"""离线验证对话、检索和评分。仅四组检索对照需要隔离的本机 PostgreSQL。"""

import asyncio
import json
import socket
import sys
from contextlib import nullcontext
from hashlib import blake2b
from ipaddress import ip_address

import httpx
import pytest
from langchain_openai import ChatOpenAI

from app.rag import bm25, query_rewrite, reranker
from app.rag.embedder import EMBEDDING_DIMENSIONS
from app.rag.loader import load_directory
from app.rag.store import SearchHit
from scripts import eval_chat, eval_quality, eval_quality_report, evaluate_talkmate
from scripts.eval_metrics import summarize
from scripts.eval_retrieval import VARIANTS, RetrievalResult, isolated_index
from scripts.verify_eval_dataset import DATASET_DIR, verify


class FixtureEmbedder:
    """将分词后的词项映射到固定维度，用于检索流程测试。"""

    def embed_texts(self, texts):
        vectors = []
        for text in texts:
            vector = [0.0] * EMBEDDING_DIMENSIONS
            vector[0] = 12.0
            for token in bm25.tokenize_for_bm25(text):
                value = int.from_bytes(blake2b(token.encode(), digest_size=4).digest())
                vector[1 + value % (EMBEDDING_DIMENSIONS - 1)] += 1.0
            vectors.append(vector)
        return vectors


class FixtureReranker:
    def score(self, query, documents):
        query_terms = set(bm25.tokenize_for_bm25(query))
        return [0.7 + 0.3 * len(query_terms.intersection(bm25.tokenize_for_bm25(doc))) / max(1, len(query_terms))
                for doc in documents]


def mock_completion(request):
    payload = json.loads(request.content)
    tools = payload.get("tools") or []
    usage = {"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15}
    base = {"id": "offline-mock", "model": "fixture", "created": 1}
    if payload.get("stream"):
        chunks = [
            {**base, "object": "chat.completion.chunk",
             "choices": [{"index": 0, "delta": {"role": "assistant", "content": "模拟回复。"}, "finish_reason": "stop"}]},
            {**base, "object": "chat.completion.chunk", "choices": [], "usage": usage},
        ]
        stream = "".join("data: " + json.dumps(chunk) + "\n\n" for chunk in chunks)
        return httpx.Response(200, text=stream + "data: [DONE]\n\n", headers={"Content-Type": "text/event-stream"})
    schema = (payload.get("response_format") or {}).get("json_schema") or {}
    name = tools[0]["function"]["name"] if tools else schema["name"]
    args = {
        "IntentResult": {"intent": "问题解决", "confidence": 1, "reason": "离线夹具", "answerable": True},
        "QueryRewriteResult": {"rewritten_query": "项目延期和新交付时间"},
        "query_communication_knowledge": {"topic": "项目延期"},
    }[name]
    message = {"role": "assistant", "content": json.dumps(args)}
    if tools:
        message.update(content=None, tool_calls=[
            {"id": "offline-tool", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}},
        ])
    return httpx.Response(200, json={
        **base, "object": "chat.completion", "usage": usage,
        "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if tools else "stop"}],
    })


@pytest.fixture(autouse=True)
def _local_only(monkeypatch):
    # Windows 的 asyncio 事件循环需要本地套接字。
    connect = socket.socket.connect

    def local_only(sock, address):
        if sock.family in (socket.AF_INET, socket.AF_INET6) and not ip_address(address[0]).is_loopback:
            raise AssertionError("离线评测试图访问外部服务")
        return connect(sock, address)

    monkeypatch.setattr(socket.socket, "connect", local_only)


@pytest.mark.parametrize("enabled", [False, True])
def test_chat_and_rejudge_offline(tmp_path, monkeypatch, enabled):
    """同一 ID 在两组中生成相同回复，用不同的实际证据区分两个评分输入。"""
    variants = VARIANTS[:2]
    requests = []
    judged = []

    def complete(request):
        requests.append(json.loads(request.content))
        return mock_completion(request)

    def retrieve(query, variant, **kwargs):
        hit = SearchHit("fixture", "示例", None, 0, variant, 0.9)
        return RetrievalResult([hit], query, False, False)

    mock = eval_quality_report.mock_judge

    async def judge(messages):
        judged.append(json.loads(messages[-1]["content"]))
        return await mock(messages)

    monkeypatch.setattr(evaluate_talkmate, "mock_judge", judge)
    monkeypatch.setattr(eval_quality_report, "mock_judge", judge)
    monkeypatch.setattr(evaluate_talkmate, "retrieve", retrieve)
    monkeypatch.setattr(evaluate_talkmate, "isolated_index",
                        lambda: nullcontext({"vector_backend": "fixture", "embedding_model": "fixture"}))
    output = tmp_path / "chat"
    argv = ["evaluate_talkmate", "--mode", "chat", "--retrieval-samples-only", "--limit-per-intent", "1",
            "--variant", variants[0], "--variant", variants[1], "--output", str(output)]
    monkeypatch.setattr(sys, "argv", argv + (["--judge"] if enabled else []))
    transport = httpx.MockTransport(complete)
    with httpx.Client(transport=transport) as client:
        async_client = httpx.AsyncClient(transport=transport)
        try:
            model = ChatOpenAI(model="fixture", api_key="dummy", base_url="https://offline.invalid/v1",
                               http_client=client, http_async_client=async_client, max_retries=0)
            monkeypatch.setattr(eval_chat, "get_llm", lambda: model)
            assert evaluate_talkmate.main() == 0
        finally:
            asyncio.run(async_client.aclose())

    originals = {path: path.read_bytes() for path in output.iterdir()}
    source = output / "results.json"
    groups = json.loads(originals[source])["samples"]
    sample_id, = groups[variants[0]]
    rows = [groups[group][sample_id] for group in variants]
    assert sum(bool(req.get("stream")) for req in requests) == len(rows)
    assert len(requests) == sum(row["llm_calls"] for row in rows)
    expected = [(row["answer"], row["evidence"]) for row in rows]
    assert expected == [("模拟回复。", [f"来源：《示例》\n{variant}"]) for variant in variants]
    assert [(item["answer"], item["evidence"]) for item in judged] == (expected if enabled else [])
    assert (output / "quality.json").exists() == enabled

    def unexpected(*args, **kwargs):
        pytest.fail("重评不应调用业务模型、检索或建索引")

    monkeypatch.setattr(eval_chat, "get_llm", unexpected)
    for name in ("run_chat", "retrieve", "isolated_index"):
        monkeypatch.setattr(evaluate_talkmate, name, unexpected)
    judged.clear()
    replay = tmp_path / "replay"
    monkeypatch.setattr(sys, "argv", ["eval_quality", "--input", str(source), "--output", str(replay)])
    eval_quality.main()
    assert [(item["answer"], item["evidence"]) for item in judged] == expected
    assert {path: path.read_bytes() for path in output.iterdir()} == originals
    quality = json.loads((replay / "quality.json").read_bytes())
    assert all(quality["samples"][group][sample_id]["quality"]["status"] == "scored" for group in variants)
    if enabled:
        assert quality == json.loads(originals[output / "quality.json"])


def test_four_variants_and_chat_metrics_offline(local_db_connection, monkeypatch):
    from app.core.config import get_settings

    db_url = get_settings().database_url.get_secret_value()
    transport = httpx.MockTransport(mock_completion)
    monkeypatch.setattr(reranker, "get_reranker", lambda: FixtureReranker())
    docs = {doc.doc_id for doc in load_directory()}
    samples = [sample for sample in verify(DATASET_DIR, docs) if sample["relevant_doc_ids"]]
    observations = {name: {} for name in VARIANTS}

    async def exercise():
        async with httpx.AsyncClient(transport=transport) as async_client:
            with httpx.Client(transport=transport) as client:
                model = ChatOpenAI(model="fixture", api_key="dummy", base_url="https://offline.invalid/v1",
                                   http_client=client, http_async_client=async_client, max_retries=0)
                monkeypatch.setattr(eval_chat, "get_llm", lambda: model)
                monkeypatch.setattr(query_rewrite, "get_llm", lambda: model)
                for group in VARIANTS:
                    for sample in samples:
                        observations[group][sample["id"]] = evaluate_talkmate.run_retrieval(sample, group)
                    case = {"user_query": "项目延期应该怎样跟同事沟通？", "history": []}
                    turn = await evaluate_talkmate.run_chat(case, group)
                    assert turn["answer"] == "模拟回复。"
                    assert turn["actual_intent"] == "问题解决"
                    assert "query_communication_knowledge" in turn["tool_calls"]
                    assert turn["citation_doc_ids"]
                    assert 0 <= turn["ttft_ms"] <= turn["latency_ms"]
                    assert turn["input_tokens"] + turn["output_tokens"] == turn["total_tokens"]

    with isolated_index(FixtureEmbedder(), database_url=db_url):
        asyncio.run(exercise())
    for group, seen in observations.items():
        results = summarize(samples, seen)
        assert results["recall"]["observed"] == len(samples)
        assert results["mrr"]["observed"] == len(samples)
        assert all(row["reranked"] == (group == VARIANTS[-1]) for row in seen.values())
    assert any(row["rewritten"] for row in observations[VARIANTS[-1]].values())
