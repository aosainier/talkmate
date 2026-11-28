"""按 Markdown 标题和段落切分知识正文，为后续 Embedding 准备文本。"""

import re
from bisect import bisect_right
from collections.abc import Iterator

from app.rag.loader import LoadedDocument


_HEADING = re.compile(r"(?m)(?=^ {0,3}#{1,6}[ \t]+)")
_PARAGRAPH_BREAK = re.compile(r"\n[ \t]*\n")


def chunk_document(doc: LoadedDocument) -> list[str]:
    """将已加载文档的正文切成知识片段。"""
    return chunk_text(doc.content)


def chunk_text(text: str, *, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """标题处另起一节，节内优先在段落边界切块，并保留相邻块的重叠。"""
    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("切分长度须大于 0，重叠长度须在 0 到切分长度之间且不含上限。")

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    return [
        chunk
        for section in _HEADING.split(normalized)
        for chunk in _chunk_section(section.strip(), chunk_size, overlap)
    ]


def _chunk_section(section: str, chunk_size: int, overlap: int) -> Iterator[str]:
    paragraph_ends = [match.start() for match in _PARAGRAPH_BREAK.finditer(section)]
    # 默认从 300 字起寻找段落边界。至少前进一字，避免重叠导致原地循环。
    min_size = max(chunk_size * 3 // 5, overlap + 1)
    start = 0
    while start < len(section):
        end = min(start + chunk_size, len(section))
        if end < len(section):
            index = bisect_right(paragraph_ends, end) - 1
            if index >= 0 and paragraph_ends[index] >= start + min_size:
                end = paragraph_ends[index]

        chunk = section[start:end].strip()
        if chunk:
            yield chunk
        if end == len(section):
            break
        start = end - overlap
