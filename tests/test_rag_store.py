"""用假向量验证入库流程以及本机 PostgreSQL 的幂等写入和事务回滚。"""

from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from psycopg.types.json import Jsonb

from app.agent.intent import INTENT_PROBLEM_SOLVING, IntentResult
from app.core import db
from app.rag import store
from app.rag.embedder import DashScopeEmbedder
from app.rag.loader import LoadedDocument


@pytest.fixture
def knowledge_db(isolated_db, monkeypatch):
    """把知识库读写限制在当前测试的回滚事务内。"""
    monkeypatch.setattr(store, "get_connection", isolated_db)
    # 空库建表和版本迁移由使用 fresh_schema_db 的用例单独覆盖。
    monkeypatch.setattr(store, "init_db", lambda: None)
    return isolated_db


def _read_chunks(get_connection, doc_id):
    with get_connection() as connection:
        return connection.execute(
            """
            SELECT d.title, d.category, c.chunk_index, c.content, c.embedding, c.dim, c.embed_model
            FROM knowledge_documents d JOIN knowledge_chunks c ON c.document_pk = d.id
            WHERE d.doc_id = %s ORDER BY c.chunk_index
            """,
            (doc_id,),
        ).fetchall()


def test_normalized_and_legacy_embeddings_rank_together(knowledge_db, monkeypatch):
    zeroes = [0.0] * 1022
    model = store.get_settings().embedding_model
    with knowledge_db() as connection:
        store.write_document(
            connection, LoadedDocument("new", "新文档", "", "新片段"),
            ["新片段"], [[3.0, 4.0, *zeroes]], model,
        )
        old_id, = connection.execute(
            "INSERT INTO knowledge_documents (doc_id, title) VALUES ('old', '旧文档') RETURNING id"
        ).fetchone()
        connection.execute(
            """
            INSERT INTO knowledge_chunks (document_pk, chunk_index, content, embedding, dim, embed_model)
            VALUES (%s, 0, '旧片段', %s, 1024, %s)
            """,
            (old_id, Jsonb([8.0, 0.0, *zeroes]), model),
        )
        normalized, flag = connection.execute(
            "SELECT embedding, embedding_normalized FROM knowledge_chunks WHERE content = '新片段'"
        ).fetchone()
        assert normalized == [0.6, 0.8, *zeroes]
        assert flag is True

    monkeypatch.setattr(store, "embed_query", lambda _: [1.0, 0.0, *zeroes])
    hits = store.search_knowledge("测试关键词")
    assert [hit.doc_id for hit in hits] == ["old", "new"]
    assert [hit.score for hit in hits] == pytest.approx([1.0, 0.6])


def test_parent_schema_upgrade_keeps_existing_knowledge(fresh_schema_db, monkeypatch):
    monkeypatch.setattr(store, "get_connection", fresh_schema_db)
    vector = [1.0] + [0.0] * 1023
    model = store.get_settings().embedding_model
    db.init_db()
    with fresh_schema_db() as connection:
        connection.execute("ALTER TABLE knowledge_chunks DROP COLUMN parent_section_id")
        connection.execute("DROP TABLE knowledge_sections")
        document_pk, = connection.execute(
            "INSERT INTO knowledge_documents (doc_id, title) VALUES ('legacy', '旧文档') RETURNING id"
        ).fetchone()
        connection.execute(
            """
            INSERT INTO knowledge_chunks (document_pk, chunk_index, content, embedding, dim, embed_model)
            VALUES (%s, 0, '旧正文', %s, 1024, %s)
            """,
            (document_pk, Jsonb(vector), model),
        )

    db.init_db()
    monkeypatch.setattr(store, "embed_query", lambda _: vector)
    hit, = store.search_knowledge("测试关键词")
    assert (hit.doc_id, hit.content, hit.context, hit.parent_content) == ("legacy", "旧正文", "旧正文", None)


def test_ingest_round_trip_and_replaces_existing_chunks(fresh_schema_db, tmp_path, fake_embedder, monkeypatch):
    monkeypatch.setattr(store, "get_connection", fresh_schema_db)
    file = tmp_path / "opening.md"
    file.write_text("---\ntitle: 开场\ncategory: 沟通技巧\n---\n原文。", encoding="utf-8")
    (tmp_path / "blank.txt").write_text("", encoding="utf-8")

    assert store.ingest_directory(tmp_path, fake_embedder) == store.IngestReport(1, 1, 1)
    first_vector = fake_embedder.embed_texts(["原文。"])[0]
    assert _read_chunks(fresh_schema_db, "opening") == [
        ("开场", "沟通技巧", 0, "原文。", first_vector, 1024, store.get_settings().embedding_model)
    ]

    settings = store.get_settings().model_copy(update={"embedding_model": "updated-embedding-model"})
    monkeypatch.setattr(store, "get_settings", lambda: settings)
    file.write_text("---\ntitle: 自然开场\ncategory: 开场技巧\n---\n更新正文。", encoding="utf-8")

    assert store.ingest_directory(tmp_path, fake_embedder) == store.IngestReport(1, 1, 1)
    updated_vector = fake_embedder.embed_texts(["更新正文。"])[0]
    assert _read_chunks(fresh_schema_db, "opening") == [
        ("自然开场", "开场技巧", 0, "更新正文。", updated_vector, 1024, "updated-embedding-model")
    ]
    with fresh_schema_db() as connection:
        assert connection.execute("SELECT count(*) FROM knowledge_documents").fetchone() == (1,)
        assert connection.execute("SELECT count(*) FROM knowledge_chunks").fetchone() == (1,)


def test_failed_document_write_keeps_previous_version(knowledge_db, tmp_path, fake_embedder):
    file = tmp_path / "opening.md"
    file.write_text("原文。", encoding="utf-8")
    store.ingest_directory(tmp_path, fake_embedder)
    original = _read_chunks(knowledge_db, "opening")
    with knowledge_db() as connection:
        connection.execute("ALTER TABLE knowledge_chunks ADD CHECK (chunk_index = 0)")

    file.write_text("## 开场\n内容更新。\n\n## 提问\n第二块触发约束。", encoding="utf-8")
    with pytest.raises(store.IngestError, match="文档「opening」写入 PostgreSQL 失败"):
        store.ingest_directory(tmp_path, fake_embedder)

    assert _read_chunks(knowledge_db, "opening") == original


def test_ingest_removes_old_tail_when_document_shrinks(knowledge_db, tmp_path, fake_embedder):
    file = tmp_path / "opening.md"
    file.write_text("## 开场\n正文。\n\n## 尾段\n旧内容。", encoding="utf-8")
    assert store.ingest_directory(tmp_path, fake_embedder).chunks == 2

    file.write_text("只保留当前正文。", encoding="utf-8")
    assert store.ingest_directory(tmp_path, fake_embedder).chunks == 1

    assert [row[3] for row in _read_chunks(knowledge_db, "opening")] == ["只保留当前正文。"]


def test_search_reads_actual_postgres_vectors(knowledge_db, tmp_path, fake_embedder):
    (tmp_path / "opening.md").write_text("开场先谈共同话题。", encoding="utf-8")
    (tmp_path / "listening.md").write_text("先回应对方的情绪。", encoding="utf-8")
    store.ingest_directory(tmp_path, fake_embedder)
    with knowledge_db() as connection:
        connection.execute(
            "UPDATE knowledge_chunks SET embed_model = 'old-model' WHERE content = %s",
            ("先回应对方的情绪。",),
        )

    hits = store.search_knowledge("开场先谈共同话题。")

    assert [hit.doc_id for hit in hits] == ["opening"]
    assert hits[0].score == pytest.approx(1.0)


def test_open_knowledge_gaps_are_written_and_deduplicated(knowledge_db):
    assert store.list_knowledge_gaps() == []

    assert store.record_knowledge_gap("会议  字幕", source="web_fallback")
    assert not store.record_knowledge_gap("会议 字幕", source="web_fallback")

    original, = store.list_knowledge_gaps()
    assert (original.question, original.source, original.status) == ("会议 字幕", "web_fallback", "open")
    with knowledge_db() as connection:
        connection.execute("UPDATE knowledge_gaps SET status = 'resolved' WHERE id = %s", (original.id,))
    assert store.record_knowledge_gap("会议 字幕", source="web_fallback")
    assert [gap.status for gap in store.list_knowledge_gaps()] == ["open", "resolved"]


def test_tool_loop_writes_a_gap_to_postgres(knowledge_db, make_graph, monkeypatch, fake_web_search):
    monkeypatch.setattr("app.agent.tools.record_knowledge_gap", store.record_knowledge_gap)
    topic = "远程会议字幕分工"
    graph, _ = make_graph(
        structured={
            IntentResult: IntentResult(intent=INTENT_PROBLEM_SOLVING, confidence=0.9, reason="测试"),
        },
        replies=[
            AIMessage(content="", tool_calls=[{
                "name": "query_communication_knowledge", "args": {"topic": topic}, "id": "lookup",
            }]),
            AIMessage(content="只有通用建议。"),
        ],
    )
    result = graph.invoke(
        {"messages": [HumanMessage(content="怎样安排远程会议字幕？")]},
        {"configurable": {"thread_id": "gap-check"}},
    )

    assert [message.artifact["status"] for message in result["messages"] if isinstance(message, ToolMessage)] == [
        "miss", "miss"
    ]
    fake_web_search.assert_called_once_with(topic, raise_unavailable=True)
    assert [gap.question for gap in store.list_knowledge_gaps()] == [topic]


def test_ingest_never_writes_if_a_later_embedding_batch_fails(tmp_path, monkeypatch, fake_embedder):
    # 需要超过十个子块才能触发第二次向量化请求。
    (tmp_path / "opening.md").write_text("甲" * 5500, encoding="utf-8")
    client = Mock()
    client.embed_documents.side_effect = [fake_embedder.embed_texts(["片段"] * 10), []]
    monkeypatch.setattr(store, "init_db", Mock())
    connect = Mock()
    monkeypatch.setattr(store, "get_connection", connect)

    with pytest.raises(store.IngestError, match="文档「opening」向量化失败"):
        store.ingest_directory(tmp_path, DashScopeEmbedder(client))

    assert client.embed_documents.call_count == 2
    connect.assert_not_called()


def test_ingest_rejects_wrong_dimensions_before_writing(tmp_path, monkeypatch):
    (tmp_path / "opening.md").write_text("原文。", encoding="utf-8")
    embedder = Mock()
    embedder.embed_texts.return_value = [[0.1, 0.2]]
    monkeypatch.setattr(store, "init_db", Mock())
    connect = Mock()
    monkeypatch.setattr(store, "get_connection", connect)

    with pytest.raises(store.IngestError, match="向量维度不一致，预期 1024，实际 2"):
        store.ingest_directory(tmp_path, embedder)

    connect.assert_not_called()


def test_init_db_rebuilds_legacy_table_and_removes_backup(fresh_schema_db):
    """二阶段验收决策：step8 旧结构重建为新表，备份表直接清理（数据可由种子重灌）。"""
    with fresh_schema_db() as connection:
        connection.execute(
            """
            CREATE TABLE knowledge_chunks (
                document_id TEXT NOT NULL, chunk_index INTEGER NOT NULL, content TEXT NOT NULL,
                metadata JSONB NOT NULL DEFAULT '{}'::jsonb, PRIMARY KEY (document_id, chunk_index)
            )
            """
        )
        connection.execute(
            "INSERT INTO knowledge_chunks (document_id, chunk_index, content) VALUES (%s, %s, %s)",
            ("legacy", 0, "旧内容。"),
        )

    db.init_db()
    db.init_db()

    with fresh_schema_db() as connection:
        assert connection.execute(
            "SELECT to_regclass('knowledge_chunks_step8')"
        ).fetchone()[0] is None
        assert connection.execute("SELECT embedding FROM knowledge_chunks").fetchall() == []
