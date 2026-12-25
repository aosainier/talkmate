"""PDF / DOCX 简历文本提取与结构化解析。"""

from io import BytesIO
from pathlib import Path
import re
from typing import Literal

from docx import Document
from langchain_core.messages import HumanMessage, SystemMessage
from pypdf import PdfReader

from app.core.llm import get_llm, without_thinking_for_simple_request
from app.interview.schemas import EducationItem, ParsedResume, ProjectItem

MAX_RESUME_BYTES = 5 * 1024 * 1024
MAX_PDF_PAGES = 20
MIN_EXTRACTED_CHARS = 20
MAX_RESUME_TEXT_CHARS = 12_000

_RESUME_PARSE_PROMPT = """你是严谨的简历结构化解析助手。请根据提供的简历原文提取结构化信息。
要求：
1. 只能提取原文中明确出现的事实，严禁编造学校、公司、项目、时间或技术栈。
2. 教育背景填入 education（学校、学历、专业、时间段、补充亮点）。
3. 技术栈统一去重后填入 skills，尽量保留标准名称（如 Python、FastAPI、PostgreSQL、Vue 3）。
4. 项目经历填入 projects（项目名、角色、时间、技术栈、简介、关键成果或技术亮点）。
5. 实习/工作经历简要填入 work_experience。
6. 若某项信息未提及，留空字符串、空列表或 null。
7. candidate_summary 用 1~3 句概括候选人的背景与技术方向。"""

_COMMON_SKILL_PATTERN = re.compile(
    r"\b(Python|Java|Go|Golang|TypeScript|JavaScript|SQL|PostgreSQL|MySQL|Redis|"
    r"FastAPI|Spring\s*Boot|Django|Flask|Vue\s*3?|React|Docker|Kubernetes|Nginx|"
    r"LangGraph|LangChain|RAG|pgvector|RabbitMQ|Kafka|MinIO|Git|Linux|MCP|SSE|ONNX)\b",
    re.IGNORECASE,
)


class ResumeParseError(ValueError):
    """简历文件校验或文本提取失败。"""


class InterviewLLMError(RuntimeError):
    """调用大模型进行面试分析失败。"""


def _clean_text(text: str) -> str:
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _extract_pdf_text(content: bytes) -> str:
    if not content.startswith(b"%PDF-"):
        raise ResumeParseError("文件内容不是有效的 PDF 文档，请重新导出后上传。")
    try:
        reader = PdfReader(BytesIO(content))
        if reader.is_encrypted:
            raise ResumeParseError("不支持加密的 PDF 简历，请解除密码保护后重试。")
        pages = reader.pages[:MAX_PDF_PAGES]
        chunks = [page.extract_text() or "" for page in pages]
    except ResumeParseError:
        raise
    except Exception as exc:
        raise ResumeParseError("PDF 简历解析失败，请确认文件未损坏。") from exc
    return "\n\n".join(chunks)


def _extract_docx_text(content: bytes) -> str:
    if not content.startswith(b"PK\x03\x04"):
        raise ResumeParseError("文件内容不是有效的 DOCX 文档，请重新保存为 .docx 或导出 PDF 后上传。")
    try:
        doc = Document(BytesIO(content))
        lines: list[str] = []
        for paragraph in doc.paragraphs:
            text = paragraph.text.strip()
            if text:
                lines.append(text)
        for table in doc.tables:
            for row in table.rows:
                seen_cells: set[int] = set()
                cells: list[str] = []
                for cell in row.cells:
                    # 合并单元格在同一行会指向同一个底层 XML 对象，去重避免重复拼接。
                    marker = id(cell._tc)
                    if marker in seen_cells:
                        continue
                    seen_cells.add(marker)
                    cell_text = " ".join(p.text.strip() for p in cell.paragraphs if p.text.strip())
                    if cell_text:
                        cells.append(cell_text)
                if cells:
                    lines.append(" | ".join(cells))
    except ResumeParseError:
        raise
    except Exception as exc:
        raise ResumeParseError("DOCX 简历解析失败，请确认文件未损坏。") from exc
    return "\n".join(lines)


def extract_text_from_file(filename: str, content: bytes) -> tuple[Literal["pdf", "docx"], str]:
    """校验上传简历并提取纯文本内容。"""
    clean_name = Path(filename or "").name.strip()
    if not clean_name:
        raise ResumeParseError("请提供有效的文件名。")
    suffix = Path(clean_name).suffix.lower()
    if suffix == ".doc":
        raise ResumeParseError("暂不支持旧版 .doc 格式，请另存为 .docx 或导出为 PDF 后上传。")
    if suffix not in {".pdf", ".docx"}:
        raise ResumeParseError("仅支持上传 PDF 或 DOCX 格式的简历。")
    if not content:
        raise ResumeParseError("上传的文件为空，请检查后重试。")
    if len(content) > MAX_RESUME_BYTES:
        raise ResumeParseError("简历文件不能超过 5 MB。")

    file_type: Literal["pdf", "docx"] = "pdf" if suffix == ".pdf" else "docx"
    raw = _extract_pdf_text(content) if file_type == "pdf" else _extract_docx_text(content)
    cleaned = _clean_text(raw)
    if len(re.sub(r"\s+", "", cleaned)) < MIN_EXTRACTED_CHARS:
        raise ResumeParseError("未能从文件中提取到足够文字，若为扫描件/图片简历请先导出文字版 PDF 或 DOCX。")
    return file_type, cleaned[:MAX_RESUME_TEXT_CHARS]


def _dedupe_strings(items: list[str], *, limit: int) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for item in items:
        text = item.strip()
        if not text:
            continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        result.append(text)
        if len(result) >= limit:
            break
    return result


def _normalize_parsed_resume(parsed: ParsedResume) -> ParsedResume:
    education = [
        EducationItem(
            school=item.school.strip(),
            degree=item.degree.strip(),
            major=item.major.strip(),
            period=item.period.strip(),
            highlights=_dedupe_strings(item.highlights, limit=6),
        )
        for item in parsed.education[:8]
        if item.school.strip()
    ]
    projects = [
        ProjectItem(
            name=item.name.strip(),
            role=item.role.strip(),
            period=item.period.strip(),
            tech_stack=_dedupe_strings(item.tech_stack, limit=16),
            summary=item.summary.strip(),
            highlights=_dedupe_strings(item.highlights, limit=8),
        )
        for item in parsed.projects[:10]
        if item.name.strip()
    ]
    return ParsedResume(
        candidate_summary=parsed.candidate_summary.strip(),
        target_role=(parsed.target_role or "").strip() or None,
        years_of_experience=(parsed.years_of_experience or "").strip() or None,
        education=education,
        skills=_dedupe_strings(parsed.skills, limit=40),
        projects=projects,
        work_experience=_dedupe_strings(parsed.work_experience, limit=10),
    )


def _heuristic_parse_resume(raw_text: str) -> ParsedResume:
    """当结构化输出返回空值时的轻量保底解析，不编造不存在的内容。"""
    skills = _dedupe_strings([match.group(0).strip() for match in _COMMON_SKILL_PATTERN.finditer(raw_text)], limit=24)
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    summary = " ".join(lines[:3])[:300]
    return ParsedResume(
        candidate_summary=summary,
        skills=skills,
        education=[],
        projects=[],
        work_experience=[],
    )


def parse_resume_text(raw_text: str) -> ParsedResume:
    """调用大模型将简历原文解析为结构化对象。"""
    cleaned = _clean_text(raw_text)[:MAX_RESUME_TEXT_CHARS]
    if not cleaned:
        raise ResumeParseError("简历文本为空，无法解析。")
    try:
        result = without_thinking_for_simple_request(get_llm()).with_structured_output(ParsedResume).invoke(
            [
                SystemMessage(content=_RESUME_PARSE_PROMPT),
                HumanMessage(content=f"以下是简历原文：\n\n{cleaned}"),
            ]
        )
    except Exception as exc:
        raise InterviewLLMError("简历结构化解析服务暂时不可用，请稍后重试。") from exc
    if result is None:
        return _heuristic_parse_resume(cleaned)
    return _normalize_parsed_resume(result)
