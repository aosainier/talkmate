"""四组检索和流式指标的离线集成测试，只连接隔离的本机 PostgreSQL。"""

import asyncio
import json
import socket
from hashlib import blake2b
from ipaddress import ip_address

import httpx
from langchain_openai import ChatOpenAI

from app.rag import bm25, query_rewrite, reranker
from app.rag.embedder import EMBEDDING_DIMENSIONS
from app.rag.loader import load_directory
from scripts import eval_chat, evaluate_talkmate
from scripts.eval_metrics import summarize
from scripts.eval_retrieval import VARIANTS, isolated_index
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


def test_four_variants_and_chat_metrics_offline(local_db_connection, monkeypatch):
    from app.core.config import get_settings

    db_url = get_settings().database_url.get_secret_value()
    transport = httpx.MockTransport(mock_completion)
    connect = socket.socket.connect

    def local_only(sock, address):
        if sock.family in (socket.AF_INET, socket.AF_INET6) and not ip_address(address[0]).is_loopback:
            raise AssertionError("离线评测试图访问外部服务")
        return connect(sock, address)

    monkeypatch.setattr(socket.socket, "connect", local_only)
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
