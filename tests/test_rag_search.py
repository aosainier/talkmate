"""使用固定向量离线验证余弦排序、截断和故障处理。"""

from unittest.mock import MagicMock, Mock

import psycopg
import pytest

from app.rag import store
from app.rag.embedder import EMBEDDING_DIMENSIONS


def _vector(first, second):
    return [first, second] + [0.0] * (EMBEDDING_DIMENSIONS - 2)


def test_search_orders_by_cosine_and_filters_invalid_vectors(monkeypatch):
    connect = MagicMock()
    monkeypatch.setattr(store, "get_connection", connect)
    conn = connect.return_value.__enter__.return_value
    conn.execute.return_value.fetchall.return_value = [
        ("long", "长向量", None, 0, "普通匹配", _vector(20.0, 20.0)),
        ("zero", "零向量", None, 0, "无效", _vector(0.0, 0.0)),
        ("aligned", "同向量", None, 0, "最佳匹配", _vector(1.0, 0.0)),
        ("orthogonal", "正交向量", None, 0, "无关", _vector(0.0, 1.0)),
    ]
    embedder = Mock()
    embedder.embed_texts.return_value = [_vector(2.0, 0.0)]
    monkeypatch.setattr(store, "get_embedder", lambda: embedder)

    hits = store.search_knowledge("  冷场  ", top_k=2)

    assert [hit.doc_id for hit in hits] == ["aligned", "long"]
    assert [hit.score for hit in hits] == pytest.approx([1.0, 0.70710678])
    assert conn.execute.call_args.args[1] == (store.get_settings().embedding_model, EMBEDDING_DIMENSIONS)
    embedder.embed_texts.assert_called_once_with(["冷场"])


def test_empty_query_and_missing_database_are_distinct(monkeypatch):
    connect = Mock(side_effect=psycopg.OperationalError)
    monkeypatch.setattr(store, "get_connection", connect)

    assert store.search_knowledge(" ") == []
    assert store.search_knowledge("冷场", top_k=0) == []
    connect.assert_not_called()
    with pytest.raises(store.KnowledgeSearchError, match="无法读取本机沟通知识库"):
        store.search_knowledge("冷场")
