"""父子切片覆盖入库、相关性排序、上下文回读与旧片段兼容。"""

from dataclasses import asdict
from unittest.mock import Mock

import pytest

from app.agent import tools
from app.rag import store
from app.rag.chunker import SectionedChunk
from app.rag.embedder import EMBEDDING_DIMENSIONS
from app.rag.loader import LoadedDocument


def _vector(first: float, second: float) -> list[float]:
    return [first, second] + [0.0] * (EMBEDDING_DIMENSIONS - 2)


@pytest.fixture
def knowledge_db(isolated_db, monkeypatch):
    monkeypatch.setattr(store, "get_connection", isolated_db)
    monkeypatch.setattr(store, "init_db", lambda: None)
    monkeypatch.setattr(store, "embed_query", lambda _: _vector(1.0, 0.0))
    return isolated_db


def test_embed_document_only_embeds_children(monkeypatch):
    document = LoadedDocument("opening", "开场", "", "完整正文")
    chunks = [
        SectionedChunk("从共同话题发问。", 0, "## 自然开场\n从共同话题发问。\n等待对方回应。"),
        SectionedChunk("等待对方回应。", 0, "## 自然开场\n从共同话题发问。\n等待对方回应。"),
    ]
    monkeypatch.setattr(store, "chunk_document_with_parents", lambda _: chunks)
    vectors = [_vector(1.0, 0.0), _vector(0.0, 1.0)]
    embedder = Mock()
    embedder.embed_texts.return_value = vectors

    assert store.embed_document(document, embedder) == (chunks, vectors)
    embedder.embed_texts.assert_called_once_with(["从共同话题发问。", "等待对方回应。"])


def test_search_keeps_best_child_in_each_parent_and_fills_top_k(knowledge_db):
    first_parent = "## 冷场\n从眼前的细节切入。用开放式问题接话。比如问对方最喜欢哪一道菜。"
    other_parent = "## 开场\n用共同经历打开话题。"
    second_document_parent = "## 倾听\n先回应对方的感受。比如说听起来你有点担心。"
    model = store.get_settings().embedding_model
    with knowledge_db() as connection:
        store.write_document(
            connection, LoadedDocument("conversation", "聊天技巧", "", first_parent + other_parent),
            [
                SectionedChunk("从眼前的细节切入。", 0, first_parent),
                SectionedChunk("用开放式问题接话。", 0, first_parent),
                SectionedChunk("用共同经历打开话题。", 1, other_parent),
            ],
            [_vector(0.96, 0.28), _vector(1.0, 0.0), _vector(0.6, 0.8)], model,
        )
        store.write_document(
            connection, LoadedDocument("listening", "倾听技巧", "", second_document_parent),
            [SectionedChunk("先回应对方的感受。", 0, second_document_parent)],
            [_vector(0.8, 0.6)], model,
        )

    hits = store.search_knowledge("冷场", top_k=3)

    assert [(hit.doc_id, hit.chunk_index, hit.content) for hit in hits] == [
        ("conversation", 1, "用开放式问题接话。"),
        ("listening", 0, "先回应对方的感受。"),
        ("conversation", 2, "用共同经历打开话题。"),
    ]
    assert [hit.score for hit in hits] == pytest.approx([1.0, 0.8, 0.6])
    assert [hit.context for hit in hits] == [first_parent, second_document_parent, other_parent]

    prompt = tools.query_communication_knowledge.invoke({"topic": "冷场"})
    assert prompt.count(first_parent) == 1
    assert "来源：《聊天技巧》" in prompt


def test_reingest_removes_old_children_and_parents_and_keeps_legacy_readable(
    knowledge_db, tmp_path, fake_embedder,
):
    file = tmp_path / "opening.md"
    file.write_text("## 开场\n第一版建议。\n\n## 尾段\n旧方案。", encoding="utf-8")
    assert store.ingest_directory(tmp_path, fake_embedder).chunks == 2

    revised = "## 开场\n保留修订过的完整建议。"
    file.write_text(revised, encoding="utf-8")
    assert store.ingest_directory(tmp_path, fake_embedder).chunks == 1

    legacy = "历史建议原文。"
    with knowledge_db() as connection:
        store.write_document(
            connection, LoadedDocument("legacy", "历史资料", "", legacy),
            [legacy], [_vector(1.0, 0.0)], store.get_settings().embedding_model,
        )
        assert connection.execute("SELECT content FROM knowledge_sections").fetchall() == [(revised,)]
        assert connection.execute("SELECT count(*) FROM knowledge_chunks").fetchone() == (2,)

    hits = {hit.doc_id: hit for hit in store.search_knowledge("开场", top_k=3)}
    assert hits.keys() == {"legacy", "opening"}
    assert hits["legacy"].parent_content is None
    assert hits["legacy"].context == legacy
    assert hits["opening"].context == revised


def test_mcp_knowledge_result_preserves_parent_context(monkeypatch):
    parent = "先回应对方的情绪，然后确认对方想要建议还是倾听。"
    hit = store.SearchHit("listening", "倾听技巧", None, 0, "先回应对方的情绪。", 1.0, parent_content=parent)
    monkeypatch.setattr(tools.mcp_client, "mcp_enabled", lambda: True)
    mcp_lookup = Mock(return_value={"status": "hit", "hits": [asdict(hit)]})
    monkeypatch.setattr(tools.mcp_client, "call_tool", mcp_lookup)

    prompt = tools.query_communication_knowledge.invoke({"topic": "倾听"})

    mcp_lookup.assert_called_once_with("query_communication_knowledge", {"topic": "倾听"})
    assert "来源：《倾听技巧》\n" + parent in prompt
