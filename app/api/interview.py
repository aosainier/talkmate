"""面试准备 API：简历上传解析、岗位匹配分析与公开 GitHub 代码仓深挖。"""

from collections import OrderedDict
from contextlib import contextmanager
import logging
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import Annotated, Literal
from uuid import UUID, uuid4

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
from app.interview.growth import build_interview_growth_summary
from app.interview.jd_matcher import analyze_job_match
from app.interview.resume_parser import (
    MAX_RESUME_BYTES,
    InterviewLLMError,
    ResumeParseError,
    extract_text_from_file,
    parse_resume_text,
)
from app.interview.schemas import (
    InterviewGrowthResponse,
    InterviewMode,
    InterviewSessionDetail,
    InterviewSessionSummary,
    MistakeRecord,
    MistakeStatus,
    PrepReportRecord,
    ResumeRecord,
    ResumeSummary,
)
from app.interview.workflow import (
    resume_interview_workflow,
    start_interview_workflow,
)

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


class CreateInterviewSessionRequest(BaseModel):
    mode: InterviewMode = "project_deep_dive"
    target_position: str = Field(default="", max_length=120, pattern=r"^[^\x00]*$")
    jd_text: str = Field(min_length=10, max_length=8000, pattern=_POSTGRES_TEXT)
    resume_id: UUID | None = None
    repo_report_id: UUID | None = None
    max_questions: int = Field(default=5, ge=2, le=8)
    max_followups: int = Field(default=2, ge=0, le=3)
    token_budget: int = Field(default=12000, ge=800, le=50000)


class SubmitAnswerRequest(BaseModel):
    answer: str = Field(min_length=1, max_length=6000, pattern=_POSTGRES_TEXT)


class SwitchModeRequest(BaseModel):
    mode: InterviewMode


@router.post("/sessions", status_code=201, response_model=InterviewSessionDetail)
def create_interview_session(req: CreateInterviewSessionRequest, account: RequiredAccount) -> InterviewSessionDetail:
    """启动新的 LangGraph 模拟面试工作流（并行分析简历、JD 与知识库），首题生成后持久化中断快照。"""
    _enforce_interview_rate_limit(account.user_id)
    with _translate_errors():
        resume_payload: dict | None = None
        if req.resume_id is not None:
            resume_payload = store.get_resume(account.user_id, req.resume_id).parsed.model_dump(mode="json")
        repo_payload: dict | None = None
        if req.repo_report_id is not None:
            repo_report = store.get_report(account.user_id, req.repo_report_id)
            if repo_report.kind == "repo_deep_dive":
                repo_payload = repo_report.result

        thread_id = f"interview-{uuid4().hex}"
        snapshot = start_interview_workflow(
            thread_id,
            mode=req.mode,
            target_position=req.target_position,
            jd_text=req.jd_text,
            resume_payload=resume_payload,
            repo_payload=repo_payload,
            max_questions=req.max_questions,
            max_followups=req.max_followups,
            token_budget=req.token_budget,
        )
        title = req.target_position.strip() or f"{req.mode} 模拟面试"
        return store.create_interview_session(
            account.user_id,
            thread_id=thread_id,
            resume_id=req.resume_id,
            repo_report_id=req.repo_report_id,
            title=title,
            mode=snapshot["mode"],
            status=snapshot["status"],
            max_questions=req.max_questions,
            max_followups=req.max_followups,
            token_budget=req.token_budget,
            token_used=snapshot["token_used"],
            current_question_index=snapshot["current_question_index"],
            overall_score=snapshot["overall_score"],
            state_snapshot=snapshot["state_snapshot"],
            final_report=snapshot["final_report"],
        )


@router.get("/sessions", response_model=list[InterviewSessionSummary])
def list_interview_sessions(account: RequiredAccount) -> list[InterviewSessionSummary]:
    """查询当前账号的全部模拟面试会话（支持中断后恢复）。"""
    with _translate_errors():
        return store.list_interview_sessions(account.user_id)


@router.get("/sessions/{session_id}", response_model=InterviewSessionDetail)
def get_interview_session(session_id: UUID, account: RequiredAccount) -> InterviewSessionDetail:
    """获取单次模拟面试的完整问答记录、进度与复盘报告。"""
    with _translate_errors():
        detail, _ = store.get_interview_session(account.user_id, session_id)
        return detail


def _archive_completed_mistakes(
    user_id: str,
    session_id: UUID,
    mode: InterviewMode,
    final_report: dict | None,
) -> None:
    """会话完成时自动归档低分题目至错题本；归档故障仅记录日志，不阻断主报告返回。"""
    try:
        store.archive_mistakes_from_report(user_id, session_id, mode, final_report)
    except store.InterviewStorageUnavailable as exc:
        logger.warning("面试错题自动归档失败", extra=exception_metadata(exc))


@router.post("/sessions/{session_id}/answer", response_model=InterviewSessionDetail)
def submit_interview_answer(
    session_id: UUID, req: SubmitAnswerRequest, account: RequiredAccount
) -> InterviewSessionDetail:
    """从 Checkpoint 恢复面试并提交候选人回答，由状态图路由至深入追问、下一题或综合复盘。"""
    _enforce_interview_rate_limit(account.user_id)
    with _translate_errors():
        detail, thread_id = store.get_interview_session(account.user_id, session_id)
        if detail.status == "completed":
            raise HTTPException(status_code=409, detail="本次模拟面试已结束，无法继续提交回答")
        snapshot = resume_interview_workflow(thread_id, {"action": "answer", "answer": req.answer.strip()})
        updated = store.update_interview_session(account.user_id, session_id, **snapshot)
        if updated.status == "completed":
            _archive_completed_mistakes(account.user_id, session_id, updated.mode, snapshot["final_report"])
        return updated


@router.post("/sessions/{session_id}/mode", response_model=InterviewSessionDetail)
def switch_interview_mode(
    session_id: UUID, req: SwitchModeRequest, account: RequiredAccount
) -> InterviewSessionDetail:
    """在面试进行中切换模式（八股文专项 / 项目深挖 / HR STAR 行为面）并重新出题。"""
    _enforce_interview_rate_limit(account.user_id)
    with _translate_errors():
        detail, thread_id = store.get_interview_session(account.user_id, session_id)
        if detail.status == "completed":
            raise HTTPException(status_code=409, detail="本次模拟面试已结束，无法切换模式")
        snapshot = resume_interview_workflow(thread_id, {"action": "switch_mode", "mode": req.mode})
        return store.update_interview_session(account.user_id, session_id, **snapshot)


@router.post("/sessions/{session_id}/finish", response_model=InterviewSessionDetail)
def finish_interview_session(session_id: UUID, account: RequiredAccount) -> InterviewSessionDetail:
    """提前结束模拟面试并生成综合复盘报告。"""
    _enforce_interview_rate_limit(account.user_id)
    with _translate_errors():
        detail, thread_id = store.get_interview_session(account.user_id, session_id)
        if detail.status == "completed":
            raise HTTPException(status_code=409, detail="本次模拟面试已结束")
        snapshot = resume_interview_workflow(thread_id, {"action": "finish"})
        updated = store.update_interview_session(account.user_id, session_id, **snapshot)
        if updated.status == "completed":
            _archive_completed_mistakes(account.user_id, session_id, updated.mode, snapshot["final_report"])
        return updated


@router.delete("/sessions/{session_id}", status_code=204, response_class=Response)
def delete_interview_session(session_id: UUID, account: RequiredAccount) -> Response:
    """删除当前账号的模拟面试会话及其对应的 Checkpoint 状态记录。"""
    with _translate_errors():
        store.delete_interview_session(account.user_id, session_id)
    return Response(status_code=204)


class UpdateMistakeRequest(BaseModel):
    status: MistakeStatus | None = None
    review_note: str | None = Field(default=None, max_length=1000, pattern=r"^[^\x00]*$")


@router.get("/mistakes", response_model=list[MistakeRecord])
def list_interview_mistakes(
    account: RequiredAccount,
    status: Annotated[MistakeStatus | None, Query()] = None,
    mode: Annotated[InterviewMode | None, Query()] = None,
) -> list[MistakeRecord]:
    """查询当前账号的模拟面试错题本与薄弱知识点清单。"""
    with _translate_errors():
        return store.list_mistakes(account.user_id, status=status, mode=mode)


@router.post("/mistakes/{mistake_id}/review", response_model=MistakeRecord)
def review_interview_mistake(
    mistake_id: UUID,
    req: UpdateMistakeRequest,
    account: RequiredAccount,
) -> MistakeRecord:
    """更新错题复习状态（待复习 / 已掌握）或保存个人复盘备注。"""
    if req.status is None and req.review_note is None:
        raise HTTPException(status_code=422, detail="请至少提供复习状态或备注内容")
    with _translate_errors():
        return store.update_mistake(
            account.user_id,
            mistake_id,
            status=req.status,
            review_note=req.review_note,
        )


@router.delete("/mistakes/{mistake_id}", status_code=204, response_class=Response)
def delete_interview_mistake(mistake_id: UUID, account: RequiredAccount) -> Response:
    """删除当前账号的指定错题记录。"""
    with _translate_errors():
        store.delete_mistake(account.user_id, mistake_id)
    return Response(status_code=204)


@router.get("/growth", response_model=InterviewGrowthResponse)
def get_interview_growth(account: RequiredAccount) -> InterviewGrowthResponse:
    """聚合多次模拟面试得分趋势、分模式均分与高频薄弱知识点。"""
    with _translate_errors():
        sessions = store.list_interview_sessions(account.user_id, limit=50)
        mistakes = store.list_mistakes(account.user_id, limit=200)
        return build_interview_growth_summary(sessions, mistakes)
