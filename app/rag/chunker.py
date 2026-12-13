"""按 Markdown 结构切分可检索的子块，并保留所在主题的父块。"""

import re
from bisect import bisect_left, bisect_right
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import groupby

from app.rag.loader import LoadedDocument


_HEADING = re.compile(r"^ {0,3}(#{1,6})(?:[ \t]|$)")
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_THEMATIC_BREAK = re.compile(r"^ {0,3}(?P<marker>[-*_])(?:[ \t]*(?P=marker)){2,}[ \t]*$")
_PARAGRAPH_BREAK = re.compile(r"\n[ \t]*\n")
_SENTENCE_END = re.compile(r"[。！？!?；;]+[”’」』）】》]*|[.]+[\"')\]]*(?=\s|$)")
_PARENT_SIZE = 1500


@dataclass(frozen=True)
class SectionedChunk:
    content: str
    parent_index: int
    parent_content: str


@dataclass(frozen=True)
class _Heading:
    level: int
    offset: int
    text: str


@dataclass(frozen=True)
class _Section:
    headings: tuple[_Heading, ...]
    separator: str
    body: str

    @property
    def topic(self) -> _Heading | None:
        return next((heading for heading in reversed(self.headings) if heading.level <= 2), None) or (
            self.headings[0] if self.headings else None
        )


def chunk_document_with_parents(doc: LoadedDocument) -> list[SectionedChunk]:
    """返回带父块关系的子块，父块编号在文档内从零开始。"""
    return list(_split(doc.content, chunk_size=500, overlap=0))


def chunk_document(doc: LoadedDocument) -> list[str]:
    """返回可直接用于向量化的子块正文。"""
    return [chunk.content for chunk in chunk_document_with_parents(doc)]


def chunk_text(text: str, *, chunk_size: int = 500, overlap: int = 0) -> list[str]:
    """用同一切片规则切分文本，可指定完整句子重叠的字符上限。"""
    return [chunk.content for chunk in _split(text, chunk_size, overlap)]


def _read_sections(text: str) -> Iterator[_Section]:
    headings: list[_Heading] = []
    body_lines: list[str] = []
    has_content = False
    fence = ""

    for offset, line in enumerate(text.splitlines(keepends=True)):
        marker = _FENCE.match(line)
        if marker:
            run, remainder = marker.groups()
            if not fence:
                fence = run
            elif run.startswith(fence) and not remainder.strip():
                fence = ""
            else:
                has_content = True
            body_lines.append(line)
            continue

        heading = _HEADING.match(line) if not fence else None
        if heading is None:
            body_lines.append(line)
            if line.strip() and (fence or not _THEMATIC_BREAK.match(line)):
                has_content = True
            continue

        if has_content:
            body = "".join(body_lines)
            separator = "\n\n" if body.startswith("\n") else "\n"
            yield _Section(tuple(headings), separator, body.strip())
        body_lines.clear()
        has_content = False
        level = len(heading[1])
        while headings and headings[-1].level >= level:
            headings.pop()
        headings.append(_Heading(level, offset, line.strip()))

    if has_content:
        body = "".join(body_lines)
        separator = "\n\n" if body.startswith("\n") else "\n"
        yield _Section(tuple(headings), separator, body.strip())


def _title_prefix(headings: tuple[_Heading, ...], separator: str, budget: int) -> str:
    if not headings or budget <= len(separator):
        return ""
    title = "\n".join(heading.text for heading in headings)
    if len(title) + len(separator) > budget:
        title = headings[-1].text[: budget - len(separator)].rstrip()
    return title + separator


def _last_at_most(boundaries: list[int], limit: int) -> int:
    index = bisect_right(boundaries, limit)
    return boundaries[index - 1] if index else 0


def _part_ranges(body: str, size: int, overlap: int) -> Iterator[tuple[int, int, int]]:
    paragraphs = [match.start() for match in _PARAGRAPH_BREAK.finditer(body)]
    sentences = [0, *(match.end() for match in _SENTENCE_END.finditer(body))]
    overlap = min(overlap, size // 3)
    min_new_text = min(80, max(1, size // 5))
    previous_start = start = 0

    while start < len(body):
        context_start = start
        if overlap and start:
            last_sentence = _last_at_most(sentences, start)
            if not body[last_sentence:start].strip():
                first = bisect_left(sentences, max(previous_start, start - overlap))
                if first < bisect_left(sentences, last_sentence):
                    context_start = sentences[first]

        end = min(context_start + size, len(body))
        if end < len(body):
            # 优先选择两侧都有足够正文的自然边界，必要时按长度切分。
            balanced_end = min(end, len(body) - min_new_text)
            paragraph = _last_at_most(paragraphs, balanced_end)
            sentence = _last_at_most(sentences, balanced_end)
            sentence_is_usable = sentence - start >= min_new_text
            if paragraph - start >= min_new_text and (
                paragraph >= context_start + size * 3 // 5 or not sentence_is_usable or sentence <= paragraph
            ):
                end = paragraph
            elif sentence_is_usable:
                end = sentence
            else:
                end = balanced_end

        yield context_start, start, end
        previous_start, start = start, end


def _split(text: str, chunk_size: int, overlap: int) -> Iterator[SectionedChunk]:
    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("切分长度须大于 0，重叠长度须在 0 到切分长度之间且不含上限。")

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    parent_size = max(_PARENT_SIZE, chunk_size)
    title_budget = min(160, chunk_size // 3)
    parent_index = 0

    for _, sections in groupby(_read_sections(normalized), key=lambda section: section.topic):
        parent = ""
        children: list[str] = []
        previous_headings: tuple[_Heading, ...] = ()
        for section in sections:
            title = _title_prefix(section.headings, section.separator, title_budget)
            for context_start, start, end in _part_ranges(section.body, chunk_size - len(title), overlap):
                new_text = section.body[start:end]
                if not new_text.strip():
                    continue
                child = title + section.body[context_start:end].strip()

                if not children:
                    addition = title + section.body[context_start:end]
                elif previous_headings == section.headings:
                    addition = new_text
                else:
                    shared = sum(a == b for a, b in zip(previous_headings, section.headings))
                    heading = _title_prefix(section.headings[shared:], section.separator, title_budget)
                    addition = "\n\n" + heading + new_text

                if len(parent) + len(addition) > parent_size:
                    yield from (SectionedChunk(content, parent_index, parent.strip()) for content in children)
                    parent_index += 1
                    children = []
                    parent = ""
                    addition = title + section.body[context_start:end]

                parent += addition
                children.append(child)
                previous_headings = section.headings

        if children:
            yield from (SectionedChunk(content, parent_index, parent.strip()) for content in children)
            parent_index += 1
