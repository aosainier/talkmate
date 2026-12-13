"""覆盖结构切片、父子关系和避免极短尾块的规则。"""

import pytest

from app.rag.chunker import chunk_document, chunk_document_with_parents, chunk_text
from app.rag.loader import LoadedDocument


def test_chunk_document_returns_no_chunks_for_blank_content():
    assert chunk_document(LoadedDocument("test", "标题", "", " \n\n\t")) == []


def test_chunk_document_keeps_a_short_section_whole():
    text = "## 开场\n\n先观察共同话题。\n\n再问一个开放问题。"
    assert chunk_document(LoadedDocument("test", "标题", "", text)) == [text]


def test_chunk_document_splits_long_paragraph_without_losing_content():
    paragraph = "甲" * 420 + "乙" * 81

    first, second = chunk_document(LoadedDocument("test", "标题", "", paragraph))

    assert len(first) <= 500 and 80 <= len(second) <= 500
    assert first + second == paragraph


def test_chunk_document_prefers_paragraph_boundary_without_crossing_headings():
    first_paragraph = "甲" * 320
    second_paragraph = "乙" * 240
    text = f"## 开场\n{first_paragraph}\n\n{second_paragraph}\n\n## 接话\n短文。"

    assert chunk_document(LoadedDocument("test", "标题", "", text)) == [
        f"## 开场\n{first_paragraph}",
        f"## 开场\n{second_paragraph}",
        "## 接话\n短文。",
    ]


def test_related_subheadings_share_a_parent_without_title_only_chunks():
    text = "# 沟通\n\n## 冷场\n### 方法\n观察后提问。\n### 例句\n你怎么看？\n## 开场\n先说你好。"
    method, example, greeting = chunk_document_with_parents(LoadedDocument("test", "标题", "", text))

    assert [item.parent_index for item in (method, example, greeting)] == [0, 0, 1]
    assert method.parent_content == example.parent_content
    assert "观察后提问。" in method.parent_content and "你怎么看？" in method.parent_content
    assert "先说你好。" not in method.parent_content
    assert method.content.startswith("# 沟通\n## 冷场\n### 方法\n")
    assert chunk_text("# 沟通\n\n## 冷场") == []


def test_markdown_separators_and_empty_fences_do_not_create_chunks():
    text = "# 沟通\n\n---\n\n## 冷场\n先观察再提问。"

    assert chunk_text(text) == ["# 沟通\n## 冷场\n先观察再提问。"]
    assert chunk_text("## 场景\n\n```\n```") == []
    assert chunk_text("## 场景\n\n```\n---\n```") == ["## 场景\n\n```\n---\n```"]


def test_sentence_boundaries_and_opt_in_overlap():
    first = "甲" * 13 + "。"
    bridge = "乙乙。"
    last = "丙" * 13 + "！"

    assert chunk_text(first + bridge + last, chunk_size=20, overlap=5) == [first + bridge, bridge + last]
    assert chunk_text(first + bridge + last, chunk_size=20) == [first + bridge, last]


@pytest.mark.parametrize(
    "body", ["例如。" + "甲" * 997, "例如。\n\n" + "甲" * 995, "例如。" + "甲" * 494 + "。" + "乙" * 6 + "。"],
)
def test_early_and_late_boundaries_do_not_create_tiny_fragments(body):
    chunks = chunk_text(body)

    assert len(chunks) == 2
    assert all(80 <= len(chunk) <= 500 for chunk in chunks)
    assert "".join(chunks) == body


def test_long_topic_has_bounded_parents_and_children():
    text = "## 开场\n" + "观察对方熟悉的场景，再问对方最想聊什么。" * 180
    chunks = chunk_document_with_parents(LoadedDocument("test", "标题", "", text))

    assert len({chunk.parent_index for chunk in chunks}) > 1
    assert all(len(chunk.content) <= 500 and len(chunk.parent_content) <= 1500 for chunk in chunks)
    assert all(chunk.content.endswith("。") for chunk in chunks)
