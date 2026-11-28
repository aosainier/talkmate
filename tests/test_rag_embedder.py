"""离线验证百炼分批、空输入以及假向量的稳定性。"""

from unittest.mock import Mock

import pytest

from app.rag.embedder import EMBEDDING_DIMENSIONS, DashScopeEmbedder, EmbeddingError


def test_dashscope_embedder_splits_into_batches_and_preserves_order(fake_embedder):
    texts = [f"片段 {index}" for index in range(23)]
    client = Mock()
    client.embed_documents.side_effect = fake_embedder.embed_texts

    assert DashScopeEmbedder(client).embed_texts(texts) == fake_embedder.embed_texts(texts)
    assert [call.args[0] for call in client.embed_documents.call_args_list] == [
        texts[:10], texts[10:20], texts[20:]
    ]


def test_dashscope_embedder_skips_empty_input():
    client = Mock()

    assert DashScopeEmbedder(client).embed_texts([]) == []
    client.embed_documents.assert_not_called()


def test_dashscope_embedder_rejects_wrong_batch_size():
    client = Mock()
    client.embed_documents.return_value = []

    with pytest.raises(EmbeddingError, match="向量数与本批文本数不一致"):
        DashScopeEmbedder(client).embed_texts(["片段"])


def test_fake_embedder_is_deterministic(fake_embedder):
    first, second, repeated = fake_embedder.embed_texts(["开场", "接话", "开场"])

    assert len(first) == len(second) == EMBEDDING_DIMENSIONS
    assert first == repeated == fake_embedder.embed_texts(["开场"])[0]
    assert first != second
