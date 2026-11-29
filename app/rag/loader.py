"""读取本地 Markdown 和纯文本知识，保留来源、标题和分类供后续入库使用。"""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path


KNOWLEDGE_DIR = Path(__file__).resolve().parents[2] / "data" / "knowledge"
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LoadedDocument:
    """一份待切分的知识文档，使用不带扩展名的文件名作为文档 ID。"""

    doc_id: str
    title: str
    category: str
    content: str
    source: str | None = None


def load_directory(
    path: str | Path = KNOWLEDGE_DIR,
    *,
    on_skip: Callable[[Path], None] | None = None,
) -> list[LoadedDocument]:
    """读取 UTF-8 知识文档，可通过 on_skip 统计跳过的文件。"""
    directory = Path(path)
    if not directory.is_dir():
        raise NotADirectoryError(f"知识目录不存在或不可用：{directory}")

    documents = []
    doc_ids = set()
    for file in sorted(directory.rglob("*")):
        if file.suffix.lower() not in {".md", ".txt"} or not file.is_file():
            continue
        document = load_document(file)
        if document is None:
            if on_skip is not None:
                on_skip(file)
            continue
        if document.doc_id in doc_ids:
            raise ValueError(f"文档 ID 重复，请为知识文件使用不同的文件名：{file}")
        doc_ids.add(document.doc_id)
        documents.append(document)
    return documents


def load_document(path: Path) -> LoadedDocument | None:
    """读取一篇本地知识文档，保留声明的资料来源。"""
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    metadata = {}

    if lines[:1] == ["---"]:
        try:
            end = lines.index("---", 1)
        except ValueError:
            raise ValueError(f"文档元数据缺少结束分隔线：{path}") from None

        for line in lines[1:end]:
            if not line.strip():
                continue
            key, separator, value = line.partition(":")
            if not separator or not key.strip():
                raise ValueError(f"文档元数据应为单行 key: value：{path}")
            metadata[key.strip()] = value.strip()
        if not any(metadata.values()):
            logger.warning("跳过知识文档 %s：元数据为空。", path)
            return None
        lines = lines[end + 1:]

    content = "\n".join(lines).strip()
    if not content:
        logger.warning("跳过知识文档 %s：正文为空。", path)
        return None

    return LoadedDocument(
        doc_id=path.stem,
        title=metadata.get("title") or path.stem,
        category=metadata.get("category", ""),
        content=content,
        source=metadata.get("source_url") or metadata.get("source") or None,
    )
