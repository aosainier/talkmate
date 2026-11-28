"""验证知识文档的格式筛选、来源标识和元数据读取。"""

import pytest

from app.rag.loader import LoadedDocument, load_directory


def test_load_documents_reads_markdown_and_text(tmp_path):
    nested = tmp_path / "tips"
    nested.mkdir()
    (nested / "opening.md").write_text(
        "---\ntitle: 开场\ncategory: 话题交流\n---\n\n开场建议。\n", encoding="utf-8-sig"
    )
    (tmp_path / "notes.txt").write_text("普通文本。\n", encoding="utf-8")
    (tmp_path / "ignored.json").write_text("{}", encoding="utf-8")

    assert load_directory(tmp_path) == [
        LoadedDocument("notes", "notes", "", "普通文本。"),
        LoadedDocument("opening", "开场", "话题交流", "开场建议。"),
    ]


def test_load_documents_reports_unclosed_front_matter(tmp_path):
    (tmp_path / "broken.md").write_text("---\ntitle: 开场\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"缺少结束分隔线.*broken\.md"):
        load_directory(tmp_path)


def test_load_directory_reports_missing_path(tmp_path):
    with pytest.raises(NotADirectoryError, match="知识目录不存在"):
        load_directory(tmp_path / "missing")


def test_load_directory_logs_and_skips_empty_files(tmp_path, caplog):
    (tmp_path / "no-metadata.md").write_text("---\n\n---\n正文。", encoding="utf-8")
    (tmp_path / "no-body.md").write_text("---\ntitle: 空文档\n---\n", encoding="utf-8")
    skipped = []

    assert load_directory(tmp_path, on_skip=skipped.append) == []
    assert {path.stem for path in skipped} == {"no-metadata", "no-body"}
    assert "元数据为空" in caplog.text
    assert "正文为空" in caplog.text


def test_load_directory_rejects_duplicate_document_ids(tmp_path):
    (tmp_path / "same.md").write_text("正文一。", encoding="utf-8")
    (tmp_path / "same.txt").write_text("正文二。", encoding="utf-8")

    with pytest.raises(ValueError, match="文档 ID 重复"):
        load_directory(tmp_path)
