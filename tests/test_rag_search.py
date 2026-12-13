"""使用固定向量离线验证余弦排序、截断和故障处理。"""

from unittest.mock import MagicMock, Mock, call

import psycopg
import pytest

from app.rag import public_cases, store
from app.rag.embedder import EMBEDDING_DIMENSIONS


def _vector(first, second):
    return [first, second] + [0.0] * (EMBEDDING_DIMENSIONS - 2)


def _mock_candidates(monkeypatch, module, *batches):
    connect = MagicMock()
    monkeypatch.setattr(module, "get_connection", connect)
    conn = connect.return_value.__enter__.return_value
    conn.execute.return_value.fetchone.return_value = (True,)
    cursor = conn.cursor.return_value.__enter__.return_value
    cursor.fetchmany.side_effect = [*batches, []]
    return conn, cursor


def test_search_orders_by_cosine_and_filters_invalid_vectors(monkeypatch):
    conn, _ = _mock_candidates(monkeypatch, store, [
        ("long", "长向量", None, 0, "普通匹配", _vector(20.0, 20.0), False, None, None),
        ("zero", "零向量", None, 0, "无效", _vector(0.0, 0.0), False, None, None),
        ("aligned", "同向量", None, 0, "最佳匹配", _vector(1.0, 0.0), True, None, None),
        ("orthogonal", "正交向量", None, 0, "无关", _vector(0.0, 1.0), True, None, None),
    ])
    embedder = Mock()
    embedder.embed_texts.return_value = [_vector(2.0, 0.0)]
    monkeypatch.setattr("app.rag.embedder.get_embedder", lambda: embedder)

    hits = store.search_knowledge("  冷场  ", top_k=2)

    assert [hit.doc_id for hit in hits] == ["aligned", "long"]
    assert [hit.score for hit in hits] == pytest.approx([1.0, 0.70710678])
    assert conn.execute.call_args.args[1] == (store.get_settings().embedding_model, EMBEDDING_DIMENSIONS)
    embedder.embed_texts.assert_called_once_with(["冷场"])


def test_precise_knowledge_search_finds_best_hit_after_first_500_candidates(monkeypatch):
    lower = _vector(0.8, 0.6)
    first = [("older", "第一批", None, i, "片段", lower, True, 1, "父块正文") for i in range(500)]
    second = [
        ("older", "第一批", None, 500, "同父块更匹配的片段", _vector(0.9, 0.4), False, 1, "父块正文"),
        ("best", "第二批", None, 0, "最佳片段", _vector(3.0, 0.0), False, 2, "另一父块"),
    ]
    _, cursor = _mock_candidates(monkeypatch, store, first, second)
    monkeypatch.setattr(store, "embed_query", lambda _: _vector(1.0, 0.0))

    hits = store.search_knowledge("关键词", top_k=2)

    assert [(hit.doc_id, hit.chunk_index) for hit in hits] == [("best", 0), ("older", 500)]
    assert [hit.context for hit in hits] == ["另一父块", "父块正文"]
    assert cursor.fetchmany.call_args_list == [call(500)] * 3


def test_case_search_keeps_best_unique_summaries_across_batches(monkeypatch):
    first = [("第一批重复摘要", _vector(0.8, 0.6), True)] * 500
    second = [("第二批更相关的摘要", _vector(1.0, 0.0), True)]
    _, cursor = _mock_candidates(monkeypatch, public_cases, first, second)
    monkeypatch.setattr(public_cases, "embed_query", lambda _: _vector(1.0, 0.0))

    assert public_cases.search_public_cases("关键词") == ["第二批更相关的摘要", "第一批重复摘要"]
    assert cursor.fetchmany.call_args_list == [call(500)] * 3


def test_empty_query_and_missing_database_are_distinct(monkeypatch):
    connect = Mock(side_effect=psycopg.OperationalError)
    monkeypatch.setattr(store, "get_connection", connect)

    assert store.search_knowledge(" ") == []
    assert store.search_knowledge("冷场", top_k=0) == []
    connect.assert_not_called()
    with pytest.raises(store.KnowledgeSearchError, match="无法读取本机沟通知识库"):
        store.search_knowledge("冷场")


def test_same_topic_is_embedded_once_across_knowledge_and_case_search(fake_embedder, monkeypatch):
    """同一主题连续两次检索（知识库 + 公共案例）只发生 1 次向量化（性能任务 1 验收）。"""
    # 测试数据中的向量也来自 FakeEmbedder，先清空计数，只断言检索路径的向量化。
    case_embedding = fake_embedder.embed_texts(["冷场"])[0]
    fake_embedder.embedded_texts.clear()

    _mock_candidates(monkeypatch, store, [
        ("doc", "标题", None, 0, "知识片段", _vector(1.0, 0.0), True, None, None),
    ])
    assert len(store.search_knowledge("冷场")) == 1

    _mock_candidates(monkeypatch, public_cases, [("已批准案例摘要", case_embedding, True)])
    assert public_cases.search_public_cases("冷场") == ["已批准案例摘要"]

    # 知识检索已算出的查询向量被公共案例检索复用，不再向量化第二次。
    assert fake_embedder.embedded_texts == ["冷场"]
