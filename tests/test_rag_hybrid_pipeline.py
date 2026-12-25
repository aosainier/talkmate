"""验证模块 1.2 检索技术链路升级：pgvector HNSW、BM25+RRF 双路召回、Query Rewrite、BGE-Reranker 与引用溯源。"""

from __future__ import annotations

import asyncio
import json
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage

from app.agent.intent import INTENT_PROBLEM_SOLVING, IntentResult
from app.chat import store as chat_store
from app.core import auth, db
from app.main import app, create_app
from app.rag import reranker, store
from app.rag.chunker import SectionedChunk
from app.rag.embedder import EMBEDDING_DIMENSIONS
from app.rag.loader import LoadedDocument
from app.rag.query_rewrite import QueryRewriteResult, rewrite_query


def _vec(x: float, y: float, z: float = 0.0) -> list[float]:
    return [x, y, z] + [0.0] * (EMBEDDING_DIMENSIONS - 3)


@pytest.fixture
def rag_db(isolated_db, monkeypatch):
    monkeypatch.setattr(store, "get_connection", isolated_db)
    monkeypatch.setattr(store, "init_db", lambda: None)
    return isolated_db


def test_bm25_rescues_exact_keyword_hit_and_rrf_boosts_consensus(rag_db, monkeypatch):
    """向量相似度偏低的专有词汇可由 BM25 召回，双路同时命中的父块在 RRF 中排到单路候选之前。"""
    model = store.get_settings().embedding_model
    parent_a = "## STAR 追问拆解\n面试深挖项目时按情境、任务、行动、量化结果四步回答技术追问。"
    parent_b = "## 泛化职场表达\n保持语气礼貌平和，注意倾听。"
    parent_c = "## STAR 谈薪衔接\n用过往量化产出支撑期望薪资区间。"

    with rag_db() as conn:
        store.write_document(
            conn,
            LoadedDocument("interview-star", "面试项目深挖指南", "面试沟通", parent_a),
            [SectionedChunk("按 STAR 拆解项目行动与量化结果。", 0, parent_a)],
            # 与查询向量 (1, 0, 0) 余弦为 0.75（向量排第 2，但 BM25 精确命中 STAR + 项目深挖 排第 1）
            [_vec(0.75, 0.6614378)],
            model,
        )
        store.write_document(
            conn,
            LoadedDocument("generic-politeness", "日常礼貌沟通", "职场沟通", parent_b),
            [SectionedChunk("保持语气礼貌平和。", 0, parent_b)],
            # 与查询向量余弦为 0.82（向量排第 1，但与查询无任何关键词重合）
            [_vec(0.82, 0.5723635)],
            model,
        )
        store.write_document(
            conn,
            LoadedDocument("salary-star", "面试谈薪策略", "面试沟通", parent_c),
            [SectionedChunk("在 STAR 基础上补充量化产出谈薪。", 0, parent_c)],
            # 向量余弦仅 0.30（纯向量检索会被 0.60 阈值过滤，但 BM25 关键词精确命中可召回）
            [_vec(0.30, 0.9539392)],
            model,
        )

    monkeypatch.setattr(store, "embed_query", lambda _: _vec(1.0, 0.0))

    hits = store.search_knowledge("STAR 面试谈薪量化产出", top_k=3, mode="hybrid")
    assert [h.doc_id for h in hits] == ["salary-star", "interview-star", "generic-politeness"]
    assert hits[0].vector_score == pytest.approx(0.30)
    assert hits[0].bm25_score > hits[1].bm25_score > 0
    assert hits[0].score >= store.MIN_KNOWLEDGE_SCORE
    assert hits[0].rrf_score >= hits[1].rrf_score > hits[2].rrf_score


def test_bge_reranker_reorders_rrf_pool_and_degrades_safely(rag_db, monkeypatch):
    """BGE-Reranker 对 RRF 候选池按父块全文重排，异常时自动回退 RRF 顺序。"""
    model = store.get_settings().embedding_model
    p_noise = "## 延期通知模板\n一句话通知延期。"
    p_deep = "## 跨部门延期对齐\n先给出新交付日期与当前可先联调的接口清单，再解释阻塞原因。"

    with rag_db() as conn:
        store.write_document(
            conn,
            LoadedDocument("doc-short", "简短通知", "职场沟通", p_noise),
            [SectionedChunk("项目延期通知。", 0, p_noise)],
            [_vec(0.95, 0.31225)],
            model,
        )
        store.write_document(
            conn,
            LoadedDocument("doc-deep", "项目延期与联调对齐", "职场沟通", p_deep),
            [SectionedChunk("先给新日期与接口清单。", 0, p_deep)],
            [_vec(0.70, 0.71414)],
            model,
        )

    monkeypatch.setattr(store, "embed_query", lambda _: _vec(1.0, 0.0))

    class FakeCrossEncoderReranker:
        def score(self, query, documents):
            return [0.94 if "接口清单" in doc else 0.42 for doc in documents]

    monkeypatch.setattr(reranker, "get_reranker", lambda: FakeCrossEncoderReranker())
    reranked = store.search_knowledge("项目延期怎么跟联调同事说", top_k=2, mode="hybrid_rerank")
    assert [h.doc_id for h in reranked] == ["doc-deep", "doc-short"]
    assert reranked[0].rerank_score == pytest.approx(0.94)
    assert reranked[0].score == pytest.approx(0.94)
    assert reranked[0].retrieval_source.endswith("+rerank")
    assert reranked[1].score == pytest.approx(0.42)

    class FailingReranker:
        def score(self, query, documents):
            raise RuntimeError("ONNX runtime unavailable")

    monkeypatch.setattr(reranker, "get_reranker", lambda: FailingReranker())
    degraded = store.search_knowledge("项目延期通知", top_k=2, mode="hybrid_rerank")
    assert len(degraded) == 2
    assert degraded[0].rerank_score is None


def test_sigmoid_handles_extreme_and_non_finite_logits():
    assert reranker.sigmoid(0.0) == pytest.approx(0.5)
    assert reranker.sigmoid(1000.0) == pytest.approx(1.0)
    assert reranker.sigmoid(-1000.0) == pytest.approx(0.0)
    assert reranker.sigmoid(float("nan")) == 0.0


def test_query_rewrite_skips_single_turn_and_resolves_multi_turn_pronouns(make_graph, monkeypatch):
    """单轮提问零改写调用；多轮指代追问自动结合上下文改写检索词并透传至检索入口。"""
    single_messages = [HumanMessage(content="怎么跟同事同步项目延期？")]
    fake_single = make_graph()[1]
    assert rewrite_query("项目延期沟通", single_messages) == "项目延期沟通"
    assert QueryRewriteResult not in fake_single.structured_calls

    searched_queries: list[str] = []

    def capture_search(q: str):
        searched_queries.append(q)
        return [
            store.SearchHit(
                doc_id="upward-delay",
                title="向上汇报项目风险与延期",
                category="职场沟通",
                chunk_index=0,
                content="先报新节点与备选方案。",
                score=0.88,
                parent_content="## 向上同步延期\n先报风险影响、备选方案与需要领导拍板的资源决策。",
                parent_id=77,
                section_index=1,
            )
        ]

    monkeypatch.setattr("app.agent.tools.search_knowledge", capture_search)
    graph, fake = make_graph(
        structured={
            IntentResult: IntentResult(intent=INTENT_PROBLEM_SOLVING, confidence=0.95, reason="测试"),
            QueryRewriteResult: QueryRewriteResult(rewritten_query="向直属领导汇报项目延期与备选方案"),
        },
        replies=[
            AIMessage(
                content="",
                tool_calls=[{"name": "query_communication_knowledge", "args": {"topic": "跟他说这个事"}, "id": "c1"}],
            ),
            AIMessage(content="向直属领导汇报延期时，先说明新节点和两个备选方案。"),
        ],
    )

    multi_turn = [
        HumanMessage(content="原定周三交付的接口要推迟到周五，怎么跟同事说？"),
        AIMessage(content="可以先告诉同事周五交付，并确认周三能先给哪部分接口清单。"),
        HumanMessage(content="那如果是跟直属领导说这个事呢？他最讨厌临时变卦。"),
    ]
    result = graph.invoke({"messages": multi_turn}, {"configurable": {"thread_id": "rewrite-test"}})

    assert fake.structured_calls.get(QueryRewriteResult) == 1
    assert searched_queries == ["向直属领导汇报项目延期与备选方案"]
    tool_msg = result["messages"][-2]
    assert tool_msg.artifact["rewritten_query"] == "向直属领导汇报项目延期与备选方案"
    assert tool_msg.artifact["citations"][0]["parent_id"] == 77
    assert tool_msg.artifact["citations"][0]["title"] == "向上汇报项目风险与延期"


def test_citations_persist_in_history_and_stream_done_event(
    chat_db, make_fake_llm, fake_embedder, monkeypatch, account_client,
):
    """最终命中的真实 PostgreSQL 父块 ID 与来源标题经 /api/chat、/api/chat/stream 与 /history 全链路可读。"""
    monkeypatch.setattr(store, "get_connection", chat_db)
    topic = "跨部门需求变更边界"
    parent_body = "## 明确排期置换条件\n接新需求前先列出当前排期影响，请提出方确认置换哪项既有任务。"
    model = store.get_settings().embedding_model

    with chat_db() as conn:
        store.write_document(
            conn,
            LoadedDocument("workplace-change", "需求变更与排期谈判", "职场沟通", parent_body),
            [SectionedChunk("接新需求前先列出排期影响。", 0, parent_body)],
            fake_embedder.embed_texts([topic]),
            model,
        )
        section_id = conn.execute(
            "SELECT id FROM knowledge_sections ORDER BY id DESC LIMIT 1"
        ).fetchone()[0]

    # 1. 验证同步 POST /api/chat + GET /api/chat/{id}/history
    make_fake_llm(
        structured={IntentResult: IntentResult(intent=INTENT_PROBLEM_SOLVING, confidence=0.95, reason="测试")},
        replies=[
            AIMessage(
                content="",
                tool_calls=[{"name": "query_communication_knowledge", "args": {"topic": topic}, "id": "sync-1"}],
            ),
            AIMessage(content="可以先列出排期影响，请对方确认优先级置换。"),
        ],
    )
    with account_client(create_app(), "cite-owner") as client:
        resp = client.post("/api/chat", json={"thread_id": "cite-sync", "message": "临时改需求怎么谈排期？"})
        assert resp.status_code == 200
        body = resp.json()
        assert len(body["citations"]) == 1
        citation = body["citations"][0]
        assert citation["parent_id"] == section_id
        assert citation["title"] == "需求变更与排期谈判"
        assert citation["category"] == "职场沟通"
        assert citation["section_heading"] == "明确排期置换条件"
        assert "置换" in citation["snippet"]

        hist = client.get("/api/chat/cite-sync/history").json()
        assert "citations" not in hist["messages"][0]
        assert hist["messages"][1]["citations"][0]["parent_id"] == section_id
        assert hist["messages"][1]["citations"][0]["title"] == "需求变更与排期谈判"

    # 2. 验证流式 POST /api/chat/stream 的 done 事件携带同一父块引用并落库
    class StreamProblemStub:
        def __init__(self):
            self.tool_phase = False

        def with_structured_output(self, schema):
            return self

        async def ainvoke(self, _):
            if self.tool_phase:
                self.tool_phase = False
                return AIMessage(
                    content="",
                    tool_calls=[{"id": "st-1", "name": "query_communication_knowledge", "args": {"topic": topic}}],
                )
            return IntentResult(intent=INTENT_PROBLEM_SOLVING, confidence=0.95, reason="流式测试")

        def bind_tools(self, tools, **kwargs):
            self.tool_phase = True
            return self

        async def astream(self, _):
            yield AIMessageChunk(content="流式回复：先对齐排期置换。")

    stub = StreamProblemStub()
    monkeypatch.setattr("app.agent.nodes.get_llm", lambda: stub)
    monkeypatch.setattr("app.agent.intent.get_llm", lambda: stub)
    monkeypatch.setattr(
        auth,
        "find_session",
        lambda token: auth.Account("cite-owner", "cite-owner") if token == "b" * 43 else None,
    )

    stream_thread = f"cite-stream-{uuid4().hex[:8]}"

    async def run_stream():
        incoming = asyncio.Queue()
        payload = {"thread_id": stream_thread, "turn_id": str(uuid4()), "message": "需求变更怎么回应？"}
        await incoming.put({"type": "http.request", "body": json.dumps(payload).encode()})
        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1",
            "scheme": "http",
            "method": "POST",
            "path": "/api/chat/stream",
            "query_string": b"",
            "headers": [
                (b"content-type", b"application/json"),
                (b"cookie", b"talkmate_session=" + b"b" * 43),
                (b"x-talkmate-request", b"1"),
            ],
            "client": ("127.0.0.1", 7001),
        }
        events = []

        async def send(msg):
            chunk = msg.get("body", b"").decode()
            if chunk.startswith("event: "):
                ev, data_line = chunk.splitlines()[:2]
                events.append((ev.removeprefix("event: "), json.loads(data_line.removeprefix("data: "))))

        await asyncio.wait_for(app(scope, incoming.get, send), timeout=8)
        return events

    events = asyncio.run(run_stream())
    done_name, done_data = events[-1]
    assert done_name == "done"
    assert done_data["citations"][0]["parent_id"] == section_id
    assert done_data["citations"][0]["title"] == "需求变更与排期谈判"

    saved_stream = chat_store.read_history(stream_thread, "cite-owner")
    assert saved_stream.messages[-1].citations[0]["parent_id"] == section_id


def test_pgvector_hnsw_index_created_and_used_when_extension_available(fresh_schema_db, monkeypatch):
    """在支持 pgvector 的 PostgreSQL 实例（如 Docker / CI pgvector:pg17）上验证 HNSW 索引构建与查询计划。"""
    monkeypatch.setattr(store, "get_connection", fresh_schema_db)
    db.init_db()

    with fresh_schema_db() as conn:
        vec_schema = db.pgvector_extension_schema(conn)
        if vec_schema is None:
            # 本机未安装 pgvector 二进制时验证回退路径仍可正常写入与检索。
            store.write_document(
                conn,
                LoadedDocument("fallback-doc", "回退验证文档", "职场沟通", "## 小节\n回退正文"),
                [SectionedChunk("回退正文", 0, "## 小节\n回退正文")],
                [_vec(1.0, 0.0)],
                store.get_settings().embedding_model,
            )
            monkeypatch.setattr(store, "embed_query", lambda _: _vec(1.0, 0.0))
            hits = store.search_knowledge("回退正文", top_k=1, mode="vector")
            assert len(hits) == 1 and hits[0].doc_id == "fallback-doc"
            return

        hnsw_idx = conn.execute(
            """
            SELECT indexdef
            FROM pg_indexes
            WHERE schemaname = current_schema()
              AND tablename = 'knowledge_chunks'
              AND indexname = 'knowledge_chunks_embedding_hnsw'
            """
        ).fetchone()
        assert hnsw_idx is not None and "USING hnsw" in hnsw_idx[0]

        model = store.get_settings().embedding_model
        store.write_document(
            conn,
            LoadedDocument("hnsw-doc", "HNSW 检索验证", "职场沟通", "## 标题\n完整父块内容"),
            [SectionedChunk("子块内容", 0, "## 标题\n完整父块内容")],
            [_vec(0.6, 0.8)],
            model,
        )
        conn.execute("SET LOCAL enable_seqscan = off")
        q_lit = store._format_vector_literal(_vec(0.6, 0.8))
        plan_rows = conn.execute(
            db.sql.SQL(
                """
                EXPLAIN (COSTS OFF)
                SELECT id FROM knowledge_chunks
                WHERE embedding_vec IS NOT NULL
                ORDER BY embedding_vec OPERATOR({schema}.<=>) %s::{schema}.vector(1024)
                LIMIT 5
                """
            ).format(schema=db.sql.Identifier(vec_schema)),
            (q_lit,),
        ).fetchall()
        plan_text = "\n".join(r[0] for r in plan_rows)
        assert "knowledge_chunks_embedding_hnsw" in plan_text

    monkeypatch.setattr(store, "embed_query", lambda _: _vec(0.6, 0.8))
    hits = store.search_knowledge("子块内容", top_k=1, mode="vector")
    assert len(hits) == 1
    assert hits[0].doc_id == "hnsw-doc"
    assert hits[0].score == pytest.approx(1.0)
    assert hits[0].parent_id is not None


def test_pgvector_sql_builder_and_parent_dedup_on_hnsw_rows():
    """显式验证 pgvector HNSW 查询结果集按父块去重、过滤非有限分数并保留最优子块及父块 ID。"""
    executed: list[tuple[str, tuple]] = []

    class FakePgvectorConn:
        def execute(self, statement, params=()):
            sql_text = statement.as_string(None) if hasattr(statement, "as_string") else str(statement)
            executed.append((sql_text, params))

            class _Res:
                def fetchall(self_inner):
                    if "OPERATOR(" in sql_text:
                        return [
                            ("delay-doc", "项目延期沟通", "职场沟通", 1, "先给新节点与清单", 0.93, 12, 0, "## 先给新节点\n先给新节点与清单"),
                            ("delay-doc", "项目延期沟通", "职场沟通", 0, "次优同父块子块", 0.85, 12, 0, "## 先给新节点\n先给新节点与清单"),
                            ("bad-doc", "零向量异常", "职场沟通", 0, "零向量", float("nan"), 99, 0, "## 异常\n零向量"),
                            ("upward-doc", "向上汇报", "职场沟通", 0, "带上备选方案", 0.81, 25, 1, "## 备选方案\n带上备选方案"),
                        ]
                    return []

            return _Res()

    fake_conn = FakePgvectorConn()
    hits = store._search_vector_pgvector(
        fake_conn,  # type: ignore[arg-type]
        "public",
        _vec(1.0, 0.0),
        ("text-embedding-v3", EMBEDDING_DIMENSIONS),
        top_k=8,
    )

    assert len(executed) == 2
    assert "SET LOCAL hnsw.ef_search" in executed[0][0]
    assert 'ORDER BY c.embedding_vec OPERATOR("public".<=>)' in executed[1][0]
    assert [(h.doc_id, h.parent_id, h.chunk_index) for h in hits] == [
        ("delay-doc", 12, 1),
        ("upward-doc", 25, 0),
    ]
    assert [h.score for h in hits] == pytest.approx([0.93, 0.81])

