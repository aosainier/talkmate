"""验证知识文档的格式筛选、来源标识和元数据读取。"""

import pytest

from app.rag.loader import KnowledgeDocument, load_documents


def test_load_documents_reads_markdown_and_text(tmp_path):
    nested = tmp_path / "tips"
    nested.mkdir()
    (nested / "opening.md").write_text(
        "---\ntitle: 开场\ncategory: 话题交流\n---\n\n开场建议。\n", encoding="utf-8-sig"
    )
    (tmp_path / "notes.txt").write_text("普通文本。\n", encoding="utf-8")
    (tmp_path / "ignored.json").write_text("{}", encoding="utf-8")

    assert load_documents(tmp_path) == [
        KnowledgeDocument("notes.txt", "notes", "", "普通文本。"),
        KnowledgeDocument("tips/opening.md", "开场", "话题交流", "开场建议。"),
    ]


def test_load_documents_reports_unclosed_front_matter(tmp_path):
    (tmp_path / "broken.md").write_text("---\ntitle: 开场\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"缺少结束分隔线.*broken\.md"):
        load_documents(tmp_path)
