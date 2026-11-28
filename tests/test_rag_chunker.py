"""覆盖空白文档、超长段落以及按标题和段落切分的常见情况。"""

from app.rag.chunker import chunk_text


def test_chunk_text_returns_no_chunks_for_blank_content():
    assert chunk_text(" \n\n\t") == []


def test_chunk_text_splits_long_paragraph_without_losing_content():
    paragraph = "甲" * 450 + "乙" * 50 + "丙" * 400 + "丁" * 250

    first, second, third = chunk_text(paragraph)

    assert len(first) == len(second) == 500
    assert first[-50:] == second[:50] == "乙" * 50
    assert second[-50:] == third[:50]
    assert first + second[50:] + third[50:] == paragraph


def test_chunk_text_prefers_paragraph_boundary_without_crossing_headings():
    first_paragraph = "甲" * 320
    second_paragraph = "乙" * 240
    text = f"## 开场\n{first_paragraph}\n\n{second_paragraph}\n\n## 接话\n短文。"

    assert chunk_text(text) == [
        f"## 开场\n{first_paragraph}",
        f"{first_paragraph[-50:]}\n\n{second_paragraph}",
        "## 接话\n短文。",
    ]
