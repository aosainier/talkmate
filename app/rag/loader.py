"""读取本地 Markdown 和纯文本知识，保留来源、标题和分类供后续入库使用。"""

from dataclasses import dataclass
from pathlib import Path


KNOWLEDGE_DIR = Path(__file__).resolve().parents[2] / "data" / "knowledge"


@dataclass(frozen=True)
class KnowledgeDocument:
    """一份原始知识文档，使用相对于知识目录的路径作为文档 ID。"""

    document_id: str
    title: str
    category: str
    content: str


def load_documents(directory: str | Path = KNOWLEDGE_DIR) -> list[KnowledgeDocument]:
    """按路径顺序读取目录里的 .md 和 .txt，支持 UTF-8 和 UTF-8 BOM。"""
    directory = Path(directory)
    if not directory.is_dir():
        raise NotADirectoryError(f"知识目录不可用：{directory}")

    return [
        _load_document(path, directory)
        for path in sorted(directory.rglob("*"))
        if path.suffix.lower() in {".md", ".txt"} and path.is_file()
    ]


def _load_document(path: Path, directory: Path) -> KnowledgeDocument:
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
        lines = lines[end + 1:]

    return KnowledgeDocument(
        document_id=path.relative_to(directory).as_posix(),
        title=metadata.get("title") or path.stem,
        category=metadata.get("category", ""),
        content="\n".join(lines).strip(),
    )
