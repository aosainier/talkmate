"""用假向量验证入库流程以及本机 PostgreSQL 的幂等写入和事务回滚。"""

from contextlib import ExitStack, contextmanager
from unittest.mock import Mock
from uuid import uuid4

import psycopg
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict

from app.agent.intent import INTENT_PROBLEM_SOLVING, IntentResult
from app.core import db
from app.rag import store
from app.rag.embedder import DashScopeEmbedder


@pytest.fixture(scope="module")
def local_db_connection():
    url = db.get_settings().database_url.get_secret_value()
    try:
        options = conninfo_to_dict(url)
    except psycopg.ProgrammingError:
        pytest.skip("DATABASE_URL 格式无效，跳过 PostgreSQL 入库测试。")

    loopback = {"localhost", "127.0.0.1", "::1"}
    if (
        options.get("host") not in loopback
        or options.get("hostaddr", "127.0.0.1") not in loopback
        or "service" in options
    ):
        pytest.skip("入库测试需要指向本机 PostgreSQL 的 DATABASE_URL。")

    with ExitStack() as stack:
        try:
            connection = stack.enter_context(db.get_connection())
        except psycopg.OperationalError:
            pytest.skip("无法连接本机 PostgreSQL，跳过入库集成测试。")
        connection.autocommit = True
        yield connection


@pytest.fixture
def knowledge_db(local_db_connection, monkeypatch):
    """给每项集成测试单独的 schema，业务表和真实种子数据不参与测试。"""
    schema = sql.Identifier(f"test_knowledge_{uuid4().hex}")
    local_db_connection.execute(sql.SQL("CREATE SCHEMA {}").format(schema))

    @contextmanager
    def isolated_connection():
        with local_db_connection.transaction():
            local_db_connection.execute(sql.SQL("SET LOCAL search_path TO {}").format(schema))
            yield local_db_connection

    monkeypatch.setattr(db, "get_connection", isolated_connection)
    monkeypatch.setattr(store, "get_connection", isolated_connection)
    try:
        yield isolated_connection
    finally:
        local_db_connection.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(schema))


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


def test_ingest_round_trip_and_replaces_existing_chunks(knowledge_db, tmp_path, fake_embedder, monkeypatch):
    file = tmp_path / "opening.md"
    file.write_text("---\ntitle: 开场\ncategory: 沟通技巧\n---\n原文。", encoding="utf-8")
    (tmp_path / "blank.txt").write_text("", encoding="utf-8")

    assert store.ingest_directory(tmp_path, fake_embedder) == store.IngestReport(1, 1, 1)
    first_vector = fake_embedder.embed_texts(["原文。"])[0]
    assert _read_chunks(knowledge_db, "opening") == [
        ("开场", "沟通技巧", 0, "原文。", first_vector, 1024, store.get_settings().embedding_model)
    ]

    settings = store.get_settings().model_copy(update={"embedding_model": "updated-embedding-model"})
    monkeypatch.setattr(store, "get_settings", lambda: settings)
    file.write_text("---\ntitle: 自然开场\ncategory: 开场技巧\n---\n更新正文。", encoding="utf-8")

    assert store.ingest_directory(tmp_path, fake_embedder) == store.IngestReport(1, 1, 1)
    updated_vector = fake_embedder.embed_texts(["更新正文。"])[0]
    assert _read_chunks(knowledge_db, "opening") == [
        ("自然开场", "开场技巧", 0, "更新正文。", updated_vector, 1024, "updated-embedding-model")
    ]
    with knowledge_db() as connection:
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
    db.init_db()
    assert store.list_knowledge_gaps() == []

    assert store.record_knowledge_gap("会议  字幕", source="tavily")
    assert not store.record_knowledge_gap("会议 字幕", source="tavily")

    original, = store.list_knowledge_gaps()
    assert (original.question, original.source, original.status) == ("会议 字幕", "tavily", "open")
    with knowledge_db() as connection:
        connection.execute("UPDATE knowledge_gaps SET status = 'resolved' WHERE id = %s", (original.id,))
    assert store.record_knowledge_gap("会议 字幕", source="tavily")
    assert [gap.status for gap in store.list_knowledge_gaps()] == ["open", "resolved"]


def test_tool_loop_writes_a_gap_to_postgres(knowledge_db, make_graph, monkeypatch, fake_web_search):
    db.init_db()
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
    (tmp_path / "opening.md").write_text("甲" * 5000, encoding="utf-8")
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


def test_init_db_preserves_step8_table(knowledge_db):
    with knowledge_db() as connection:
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

    with knowledge_db() as connection:
        assert connection.execute("SELECT content FROM knowledge_chunks_step8").fetchall() == [("旧内容。",)]
        assert connection.execute("SELECT embedding FROM knowledge_chunks").fetchall() == []
