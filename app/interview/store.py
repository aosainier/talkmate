"""面试准备模块 PostgreSQL 存储层：简历解析存档与匹配/代码仓报告。"""

from typing import Literal
from uuid import UUID, uuid4

import psycopg
from psycopg.types.json import Jsonb

from app.core.db import DatabaseNotConfiguredError, get_connection
from app.interview.schemas import (
    FileType,
    ParsedResume,
    PrepReportRecord,
    ReportKind,
    ResumeRecord,
    ResumeSummary,
)


class InterviewStorageUnavailable(RuntimeError):
    """PostgreSQL 暂时无法读写面试准备数据。"""


class InterviewResourceNotFound(LookupError):
    """目标简历或分析报告不存在，或不属于当前账号。"""


def save_resume(
    user_id: str,
    filename: str,
    file_type: FileType,
    raw_text: str,
    parsed: ParsedResume,
) -> ResumeRecord:
    """持久化解析后的简历，按账号归属保存。"""
    resume_id = uuid4()
    parsed_payload = parsed.model_dump(mode="json")
    try:
        with get_connection() as connection:
            connection.execute("INSERT INTO users (id) VALUES (%s) ON CONFLICT (id) DO NOTHING", (user_id,))
            row = connection.execute(
                """
                INSERT INTO interview_resumes (id, user_id, filename, file_type, raw_text, parsed)
                VALUES (%s, %s, %s, %s, %s, %s)
                RETURNING created_at
                """,
                (resume_id, user_id, filename, file_type, raw_text, Jsonb(parsed_payload)),
            ).fetchone()
    except (DatabaseNotConfiguredError, psycopg.Error) as exc:
        raise InterviewStorageUnavailable from exc
    return ResumeRecord(
        id=resume_id,
        filename=filename,
        file_type=file_type,
        parsed=parsed,
        created_at=row[0],
    )


def list_resumes(user_id: str, *, limit: int = 20) -> list[ResumeSummary]:
    """查询当前账号上传的简历列表，最新在前。"""
    try:
        with get_connection() as connection:
            rows = connection.execute(
                """
                SELECT id, filename, file_type, parsed, created_at
                FROM interview_resumes
                WHERE user_id = %s
                ORDER BY created_at DESC, id DESC
                LIMIT %s
                """,
                (user_id, limit),
            ).fetchall()
    except (DatabaseNotConfiguredError, psycopg.Error) as exc:
        raise InterviewStorageUnavailable from exc

    summaries: list[ResumeSummary] = []
    for resume_id, filename, file_type, parsed, created_at in rows:
        data = parsed if isinstance(parsed, dict) else {}
        skills = data.get("skills") if isinstance(data.get("skills"), list) else []
        projects = data.get("projects") if isinstance(data.get("projects"), list) else []
        summaries.append(
            ResumeSummary(
                id=resume_id,
                filename=filename,
                file_type=file_type,
                candidate_summary=str(data.get("candidate_summary") or ""),
                target_role=data.get("target_role") if isinstance(data.get("target_role"), str) else None,
                skills_count=len(skills),
                projects_count=len(projects),
                created_at=created_at,
            )
        )
    return summaries


def get_resume(user_id: str, resume_id: UUID) -> ResumeRecord:
    """按账号归属读取单份简历详情。"""
    try:
        with get_connection() as connection:
            row = connection.execute(
                """
                SELECT id, filename, file_type, parsed, created_at
                FROM interview_resumes
                WHERE id = %s AND user_id = %s
                """,
                (resume_id, user_id),
            ).fetchone()
    except (DatabaseNotConfiguredError, psycopg.Error) as exc:
        raise InterviewStorageUnavailable from exc
    if row is None:
        raise InterviewResourceNotFound("简历不存在。")
    rid, filename, file_type, parsed, created_at = row
    return ResumeRecord(
        id=rid,
        filename=filename,
        file_type=file_type,
        parsed=ParsedResume.model_validate(parsed),
        created_at=created_at,
    )


def delete_resume(user_id: str, resume_id: UUID) -> None:
    """删除当前账号的指定简历。"""
    try:
        with get_connection() as connection:
            row = connection.execute(
                "DELETE FROM interview_resumes WHERE id = %s AND user_id = %s RETURNING id",
                (resume_id, user_id),
            ).fetchone()
    except (DatabaseNotConfiguredError, psycopg.Error) as exc:
        raise InterviewStorageUnavailable from exc
    if row is None:
        raise InterviewResourceNotFound("简历不存在。")


def save_report(
    user_id: str,
    *,
    resume_id: UUID | None,
    kind: ReportKind,
    title: str,
    input_payload: dict,
    result: dict,
) -> PrepReportRecord:
    """持久化岗位匹配分析或代码仓深挖报告。"""
    report_id = uuid4()
    try:
        with get_connection() as connection:
            connection.execute("INSERT INTO users (id) VALUES (%s) ON CONFLICT (id) DO NOTHING", (user_id,))
            row = connection.execute(
                """
                INSERT INTO interview_prep_reports (id, user_id, resume_id, kind, title, input_payload, result)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                RETURNING created_at
                """,
                (report_id, user_id, resume_id, kind, title[:160], Jsonb(input_payload), Jsonb(result)),
            ).fetchone()
    except (DatabaseNotConfiguredError, psycopg.Error) as exc:
        raise InterviewStorageUnavailable from exc
    return PrepReportRecord(
        id=report_id,
        resume_id=resume_id,
        kind=kind,
        title=title[:160],
        input_payload=input_payload,
        result=result,
        created_at=row[0],
    )


def list_reports(
    user_id: str,
    *,
    kind: Literal["jd_match", "repo_deep_dive"] | None = None,
    limit: int = 30,
) -> list[PrepReportRecord]:
    """查询当前账号的面试准备分析报告，最新在前。"""
    try:
        with get_connection() as connection:
            if kind is not None:
                rows = connection.execute(
                    """
                    SELECT id, resume_id, kind, title, input_payload, result, created_at
                    FROM interview_prep_reports
                    WHERE user_id = %s AND kind = %s
                    ORDER BY created_at DESC, id DESC
                    LIMIT %s
                    """,
                    (user_id, kind, limit),
                ).fetchall()
            else:
                rows = connection.execute(
                    """
                    SELECT id, resume_id, kind, title, input_payload, result, created_at
                    FROM interview_prep_reports
                    WHERE user_id = %s
                    ORDER BY created_at DESC, id DESC
                    LIMIT %s
                    """,
                    (user_id, limit),
                ).fetchall()
    except (DatabaseNotConfiguredError, psycopg.Error) as exc:
        raise InterviewStorageUnavailable from exc
    return [
        PrepReportRecord(
            id=report_id,
            resume_id=resume_id,
            kind=report_kind,
            title=title,
            input_payload=input_payload if isinstance(input_payload, dict) else {},
            result=result if isinstance(result, dict) else {},
            created_at=created_at,
        )
        for report_id, resume_id, report_kind, title, input_payload, result, created_at in rows
    ]


def get_report(user_id: str, report_id: UUID) -> PrepReportRecord:
    """按账号归属读取单份分析报告。"""
    try:
        with get_connection() as connection:
            row = connection.execute(
                """
                SELECT id, resume_id, kind, title, input_payload, result, created_at
                FROM interview_prep_reports
                WHERE id = %s AND user_id = %s
                """,
                (report_id, user_id),
            ).fetchone()
    except (DatabaseNotConfiguredError, psycopg.Error) as exc:
        raise InterviewStorageUnavailable from exc
    if row is None:
        raise InterviewResourceNotFound("分析报告不存在。")
    rid, resume_id, report_kind, title, input_payload, result, created_at = row
    return PrepReportRecord(
        id=rid,
        resume_id=resume_id,
        kind=report_kind,
        title=title,
        input_payload=input_payload if isinstance(input_payload, dict) else {},
        result=result if isinstance(result, dict) else {},
        created_at=created_at,
    )


def delete_report(user_id: str, report_id: UUID) -> None:
    """删除当前账号的指定分析报告。"""
    try:
        with get_connection() as connection:
            row = connection.execute(
                "DELETE FROM interview_prep_reports WHERE id = %s AND user_id = %s RETURNING id",
                (report_id, user_id),
            ).fetchone()
    except (DatabaseNotConfiguredError, psycopg.Error) as exc:
        raise InterviewStorageUnavailable from exc
    if row is None:
        raise InterviewResourceNotFound("分析报告不存在。")
