"""面试准备 API：简历上传解析、岗位匹配分析与公开 GitHub 代码仓深挖。"""

from collections import OrderedDict
from contextlib import contextmanager
import logging
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, File, HTTPException, Query, Response, UploadFile
from pydantic import BaseModel, Field

from app.api.auth import RequiredAccount
from app.core.config import get_settings
from app.core.observability import exception_metadata
from app.interview import store
from app.interview.github_analyzer import (
    InvalidGitHubUrlError,
    RepoFetchError,
    RepoNotFoundError,
    RepoRateLimitError,
    fetch_github_repo_snapshot,
    generate_repo_deep_dive,
    parse_github_repo_url,
)
from app.interview.jd_matcher import analyze_job_match
from app.interview.resume_parser import (
    MAX_RESUME_BYTES,
    InterviewLLMError,
    ResumeParseError,
    extract_text_from_file,
    parse_resume_text,
)
from app.interview.schemas import PrepReportRecord, ResumeRecord, ResumeSummary

router = APIRouter(prefix="/api/interview", tags=["interview"])
logger = logging.getLogger(__name__)
_POSTGRES_TEXT = r"^[^\x00]+$"

_RATE_LIMIT_CAPACITY = 4096
_interview_attempts: OrderedDict[str, tuple[float, int]] = OrderedDict()
_interview_attempt_lock = Lock()


def _enforce_interview_rate_limit(user_id: str) -> None:
    """按用户 ID 对高成本的解析/匹配/拉仓请求做滑动窗口限流。"""
    settings = get_settings()
    window = settings.interview_rate_limit_window_seconds
    max_requests = settings.interview_rate_limit_max_requests
    if max_requests <= 0 or window <= 0:
        return
    now = monotonic()
    with _interview_attempt_lock:
        started, count = _interview_attempts.get(user_id, (now, 0))
        if now - started >= window:
            started, count = now, 0
        if count >= max_requests:
            raise HTTPException(status_code=429, detail="请求过于频繁，请稍后再试")
        _interview_attempts[user_id] = (started, count + 1)
        _interview_attempts.move_to_end(user_id)
        if len(_interview_attempts) > _RATE_LIMIT_CAPACITY:
            _interview_attempts.popitem(last=False)


@contextmanager
def _translate_errors():
    """将面试准备模块的可预期异常映射为安全的 HTTP 响应。"""
    try:
        yield
    except (ResumeParseError, InvalidGitHubUrlError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (store.InterviewResourceNotFound, RepoNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RepoRateLimitError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except (InterviewLLMError, RepoFetchError) as exc:
        logger.warning("面试准备服务调用失败", extra=exception_metadata(exc))
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except store.InterviewStorageUnavailable as exc:
        raise HTTPException(status_code=503, detail="面试准备数据暂时不可用，请稍后再试") from exc


class JobMatchRequest(BaseModel):
    resume_id: UUID
    jd_text: str = Field(min_length=20, max_length=8000, pattern=_POSTGRES_TEXT, description="目标岗位 JD 正文")
    target_position: str = Field(default="", max_length=120, pattern=r"^[^\x00]*$", description="可选的目标岗位名称")
    repo_report_id: UUID | None = Field(default=None, description="可选关联的代码仓深挖报告 ID")


class RepoDeepDiveRequest(BaseModel):
    repo_url: str = Field(min_length=1, max_length=300, pattern=_POSTGRES_TEXT, description="公开 GitHub 仓库地址")
    resume_id: UUID | None = None
    jd_text: str | None = Field(default=None, max_length=8000, pattern=r"^[^\x00]*$")


@router.post("/resumes/upload", status_code=201, response_model=ResumeRecord)
async def upload_resume(account: RequiredAccount, file: UploadFile = File(...)) -> ResumeRecord:
    """上传 PDF 或 DOCX 简历，提取正文并完成结构化解析与存档。"""
    _enforce_interview_rate_limit(account.user_id)
    filename = Path(file.filename or "").name.strip() or "resume"
    try:
        # 多读 1 字节即可在解析前拦截超限文件，避免无界内存占用。
        content = await file.read(MAX_RESUME_BYTES + 1)
    finally:
        await file.close()

    with _translate_errors():
        if len(content) > MAX_RESUME_BYTES:
            raise ResumeParseError("简历文件不能超过 5 MB。")
        file_type, raw_text = extract_text_from_file(filename, content)
        parsed = parse_resume_text(raw_text)
        return store.save_resume(account.user_id, filename, file_type, raw_text, parsed)


@router.get("/resumes", response_model=list[ResumeSummary])
def list_resumes(account: RequiredAccount) -> list[ResumeSummary]:
    """查询当前账号已解析的简历列表。"""
    with _translate_errors():
        return store.list_resumes(account.user_id)


@router.get("/resumes/{resume_id}", response_model=ResumeRecord)
def get_resume(resume_id: UUID, account: RequiredAccount) -> ResumeRecord:
    """查询单份简历的结构化解析详情。"""
    with _translate_errors():
        return store.get_resume(account.user_id, resume_id)


@router.delete("/resumes/{resume_id}", status_code=204, response_class=Response)
def delete_resume(resume_id: UUID, account: RequiredAccount) -> Response:
    """删除当前账号的指定简历。"""
    with _translate_errors():
        store.delete_resume(account.user_id, resume_id)
    return Response(status_code=204)


@router.post("/match", status_code=201, response_model=PrepReportRecord)
def match_job(req: JobMatchRequest, account: RequiredAccount) -> PrepReportRecord:
    """对照已解析简历（与可选代码仓摘要）分析目标岗位 JD 匹配度。"""
    _enforce_interview_rate_limit(account.user_id)
    with _translate_errors():
        resume_record = store.get_resume(account.user_id, req.resume_id)
        repo_context: dict | None = None
        if req.repo_report_id is not None:
            repo_report = store.get_report(account.user_id, req.repo_report_id)
            if repo_report.kind == "repo_deep_dive":
                repo_context = repo_report.result
        analysis = analyze_job_match(
            resume_record.parsed,
            req.jd_text,
            target_position=req.target_position,
            repo_context=repo_context,
        )
        title = req.target_position.strip() or f"{resume_record.filename} 岗位匹配分析"
        input_payload = {
            "resume_id": str(resume_record.id),
            "resume_filename": resume_record.filename,
            "target_position": req.target_position.strip(),
            "jd_text": req.jd_text.strip(),
            "repo_report_id": str(req.repo_report_id) if req.repo_report_id else None,
        }
        return store.save_report(
            account.user_id,
            resume_id=resume_record.id,
            kind="jd_match",
            title=title,
            input_payload=input_payload,
            result=analysis.model_dump(mode="json"),
        )


@router.post("/repo-dive", status_code=201, response_model=PrepReportRecord)
def repo_deep_dive(req: RepoDeepDiveRequest, account: RequiredAccount) -> PrepReportRecord:
    """拉取公开 GitHub 仓库的 README 与目录结构，生成架构深挖面试追问。"""
    _enforce_interview_rate_limit(account.user_id)
    with _translate_errors():
        parse_github_repo_url(req.repo_url)
        resume_record: ResumeRecord | None = None
        if req.resume_id is not None:
            resume_record = store.get_resume(account.user_id, req.resume_id)
        snapshot = fetch_github_repo_snapshot(req.repo_url)
        deep_dive = generate_repo_deep_dive(
            snapshot,
            jd_text=req.jd_text,
            resume=resume_record.parsed if resume_record else None,
        )
        input_payload = {
            "repo_url": snapshot.repo_url,
            "resume_id": str(resume_record.id) if resume_record else None,
            "has_jd_context": bool(req.jd_text and req.jd_text.strip()),
        }
        return store.save_report(
            account.user_id,
            resume_id=resume_record.id if resume_record else None,
            kind="repo_deep_dive",
            title=snapshot.full_name,
            input_payload=input_payload,
            result=deep_dive.model_dump(mode="json"),
        )


@router.get("/reports", response_model=list[PrepReportRecord])
def list_reports(
    account: RequiredAccount,
    kind: Annotated[Literal["jd_match", "repo_deep_dive"] | None, Query()] = None,
) -> list[PrepReportRecord]:
    """按账号查询已保存的岗位匹配或代码仓深挖报告。"""
    with _translate_errors():
        return store.list_reports(account.user_id, kind=kind)


@router.delete("/reports/{report_id}", status_code=204, response_class=Response)
def delete_report(report_id: UUID, account: RequiredAccount) -> Response:
    """删除当前账号的指定分析报告。"""
    with _translate_errors():
        store.delete_report(account.user_id, report_id)
    return Response(status_code=204)
