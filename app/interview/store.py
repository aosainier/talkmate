"""面试准备模块 PostgreSQL 存储层：简历解析存档与匹配/代码仓报告。"""

from typing import Literal
from uuid import UUID, uuid4

import psycopg
from psycopg.types.json import Jsonb

from app.core.db import DatabaseNotConfiguredError, get_connection
from app.interview.growth import extract_mistake_entries
from app.interview.schemas import (
    FileType,
    InterviewFinalReport,
    InterviewMode,
    InterviewQuestion,
    InterviewSessionDetail,
    InterviewSessionSummary,
    InterviewStatus,
    InterviewTranscriptItem,
    MistakeRecord,
    MistakeStatus,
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


def _build_session_detail(row: tuple) -> InterviewSessionDetail:
    (
        session_id,
        title,
        mode,
        status,
        max_questions,
        max_followups,
        token_budget,
        token_used,
        current_question_index,
        overall_score,
        state_snapshot,
        final_report,
        created_at,
        updated_at,
    ) = row
    snapshot = state_snapshot if isinstance(state_snapshot, dict) else {}
    current_q = snapshot.get("current_question")
    transcript_raw = snapshot.get("transcript") if isinstance(snapshot.get("transcript"), list) else []
    snippets_raw = snapshot.get("knowledge_snippets") if isinstance(snapshot.get("knowledge_snippets"), list) else []
    degraded_raw = snapshot.get("degraded_notes") if isinstance(snapshot.get("degraded_notes"), list) else []
    return InterviewSessionDetail(
        id=session_id,
        title=title,
        mode=mode,
        status=status,
        max_questions=max_questions,
        max_followups=max_followups,
        token_budget=token_budget,
        token_used=token_used,
        current_question_index=current_question_index,
        current_followup_count=int(snapshot.get("current_followup_count") or 0),
        overall_score=overall_score,
        resume_brief=str(snapshot.get("resume_brief") or ""),
        jd_brief=str(snapshot.get("jd_brief") or ""),
        knowledge_snippets=snippets_raw,
        current_question=InterviewQuestion.model_validate(current_q) if isinstance(current_q, dict) else None,
        transcript=[InterviewTranscriptItem.model_validate(item) for item in transcript_raw if isinstance(item, dict)],
        degraded_notes=[str(note) for note in degraded_raw],
        final_report=InterviewFinalReport.model_validate(final_report) if isinstance(final_report, dict) else None,
        created_at=created_at,
        updated_at=updated_at,
    )


def create_interview_session(
    user_id: str,
    *,
    thread_id: str,
    resume_id: UUID | None,
    repo_report_id: UUID | None,
    title: str,
    mode: InterviewMode,
    status: InterviewStatus,
    max_questions: int,
    max_followups: int,
    token_budget: int,
    token_used: int,
    current_question_index: int,
    overall_score: int | None,
    state_snapshot: dict,
    final_report: dict | None,
) -> InterviewSessionDetail:
    """持久化新建的模拟面试会话与首轮状态快照。"""
    session_id = uuid4()
    try:
        with get_connection() as connection:
            connection.execute("INSERT INTO users (id) VALUES (%s) ON CONFLICT (id) DO NOTHING", (user_id,))
            row = connection.execute(
                """
                INSERT INTO interview_sessions (
                    id, user_id, thread_id, resume_id, repo_report_id, title,
                    mode, status, max_questions, max_followups, token_budget,
                    token_used, current_question_index, overall_score, state_snapshot, final_report
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING
                    id, title, mode, status, max_questions, max_followups, token_budget,
                    token_used, current_question_index, overall_score, state_snapshot, final_report,
                    created_at, updated_at
                """,
                (
                    session_id,
                    user_id,
                    thread_id,
                    resume_id,
                    repo_report_id,
                    title[:160],
                    mode,
                    status,
                    max_questions,
                    max_followups,
                    token_budget,
                    token_used,
                    current_question_index,
                    overall_score,
                    Jsonb(state_snapshot),
                    Jsonb(final_report) if final_report is not None else None,
                ),
            ).fetchone()
    except (DatabaseNotConfiguredError, psycopg.Error) as exc:
        raise InterviewStorageUnavailable from exc
    return _build_session_detail(row)


def update_interview_session(
    user_id: str,
    session_id: UUID,
    *,
    mode: InterviewMode,
    status: InterviewStatus,
    token_used: int,
    current_question_index: int,
    overall_score: int | None,
    state_snapshot: dict,
    final_report: dict | None,
) -> InterviewSessionDetail:
    """更新模拟面试会话的进度快照、Token 用量与终局复盘报告。"""
    try:
        with get_connection() as connection:
            row = connection.execute(
                """
                UPDATE interview_sessions
                SET mode = %s,
                    status = %s,
                    token_used = %s,
                    current_question_index = %s,
                    overall_score = %s,
                    state_snapshot = %s,
                    final_report = %s,
                    updated_at = now()
                WHERE id = %s AND user_id = %s
                RETURNING
                    id, title, mode, status, max_questions, max_followups, token_budget,
                    token_used, current_question_index, overall_score, state_snapshot, final_report,
                    created_at, updated_at
                """,
                (
                    mode,
                    status,
                    token_used,
                    current_question_index,
                    overall_score,
                    Jsonb(state_snapshot),
                    Jsonb(final_report) if final_report is not None else None,
                    session_id,
                    user_id,
                ),
            ).fetchone()
    except (DatabaseNotConfiguredError, psycopg.Error) as exc:
        raise InterviewStorageUnavailable from exc
    if row is None:
        raise InterviewResourceNotFound("模拟面试会话不存在。")
    return _build_session_detail(row)


def list_interview_sessions(user_id: str, *, limit: int = 30) -> list[InterviewSessionSummary]:
    """查询当前账号的模拟面试会话列表，最近更新在前。"""
    try:
        with get_connection() as connection:
            rows = connection.execute(
                """
                SELECT id, title, mode, status, max_questions, max_followups, token_budget,
                       token_used, current_question_index, overall_score, created_at, updated_at
                FROM interview_sessions
                WHERE user_id = %s
                ORDER BY updated_at DESC, id DESC
                LIMIT %s
                """,
                (user_id, limit),
            ).fetchall()
    except (DatabaseNotConfiguredError, psycopg.Error) as exc:
        raise InterviewStorageUnavailable from exc
    return [
        InterviewSessionSummary(
            id=sid,
            title=title,
            mode=mode,
            status=status,
            max_questions=max_questions,
            max_followups=max_followups,
            token_budget=token_budget,
            token_used=token_used,
            current_question_index=current_question_index,
            overall_score=overall_score,
            created_at=created_at,
            updated_at=updated_at,
        )
        for (
            sid,
            title,
            mode,
            status,
            max_questions,
            max_followups,
            token_budget,
            token_used,
            current_question_index,
            overall_score,
            created_at,
            updated_at,
        ) in rows
    ]


def get_interview_session(user_id: str, session_id: UUID) -> tuple[InterviewSessionDetail, str]:
    """按账号归属读取会话详情及对应的 LangGraph thread_id。"""
    try:
        with get_connection() as connection:
            row = connection.execute(
                """
                SELECT id, title, mode, status, max_questions, max_followups, token_budget,
                       token_used, current_question_index, overall_score, state_snapshot, final_report,
                       created_at, updated_at, thread_id
                FROM interview_sessions
                WHERE id = %s AND user_id = %s
                """,
                (session_id, user_id),
            ).fetchone()
    except (DatabaseNotConfiguredError, psycopg.Error) as exc:
        raise InterviewStorageUnavailable from exc
    if row is None:
        raise InterviewResourceNotFound("模拟面试会话不存在。")
    return _build_session_detail(row[:-1]), row[-1]


def delete_interview_session(user_id: str, session_id: UUID) -> str:
    """在同一事务内删除模拟面试会话及其对应的 LangGraph Checkpoint 记录。"""
    try:
        with get_connection() as connection:
            row = connection.execute(
                "DELETE FROM interview_sessions WHERE id = %s AND user_id = %s RETURNING thread_id",
                (session_id, user_id),
            ).fetchone()
            if row is None:
                raise InterviewResourceNotFound("模拟面试会话不存在。")
            thread_id = row[0]
            connection.execute("DELETE FROM interview_checkpoint_writes WHERE thread_id = %s", (thread_id,))
            connection.execute("DELETE FROM interview_checkpoints WHERE thread_id = %s", (thread_id,))
    except (DatabaseNotConfiguredError, psycopg.Error) as exc:
        raise InterviewStorageUnavailable from exc
    return thread_id


def _build_mistake_record(row: tuple) -> MistakeRecord:
    (
        mistake_id,
        session_id,
        question_index,
        mode,
        topic,
        question,
        score,
        weak_points,
        improvements,
        reference_points,
        status,
        review_note,
        created_at,
        updated_at,
    ) = row
    return MistakeRecord(
        id=mistake_id,
        session_id=session_id,
        question_index=question_index,
        mode=mode,
        topic=topic,
        question=question,
        score=score,
        weak_points=weak_points if isinstance(weak_points, list) else [],
        improvements=improvements if isinstance(improvements, list) else [],
        reference_points=reference_points if isinstance(reference_points, list) else [],
        status=status,
        review_note=review_note or "",
        created_at=created_at,
        updated_at=updated_at,
    )


def archive_mistakes_from_report(
    user_id: str,
    session_id: UUID,
    mode: InterviewMode,
    final_report: dict | None,
) -> int:
    """将复盘报告中的低分题目幂等写入错题本，返回本次归档条数。"""
    drafts = extract_mistake_entries(final_report, fallback_mode=mode)
    if not drafts:
        return 0
    try:
        with get_connection() as connection:
            connection.execute("INSERT INTO users (id) VALUES (%s) ON CONFLICT (id) DO NOTHING", (user_id,))
            for draft in drafts:
                connection.execute(
                    """
                    INSERT INTO interview_mistake_book (
                        id, user_id, session_id, question_index, mode, topic, question,
                        score, weak_points, improvements, reference_points
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (user_id, session_id, question_index) DO UPDATE SET
                        mode = EXCLUDED.mode,
                        topic = EXCLUDED.topic,
                        question = EXCLUDED.question,
                        score = EXCLUDED.score,
                        weak_points = EXCLUDED.weak_points,
                        improvements = EXCLUDED.improvements,
                        reference_points = EXCLUDED.reference_points,
                        updated_at = now()
                    """,
                    (
                        uuid4(),
                        user_id,
                        session_id,
                        draft.question_index,
                        draft.mode,
                        draft.topic[:160],
                        draft.question,
                        draft.score,
                        Jsonb(draft.weak_points),
                        Jsonb(draft.improvements),
                        Jsonb(draft.reference_points),
                    ),
                )
    except (DatabaseNotConfiguredError, psycopg.Error) as exc:
        raise InterviewStorageUnavailable from exc
    return len(drafts)


def list_mistakes(
    user_id: str,
    *,
    status: MistakeStatus | None = None,
    mode: InterviewMode | None = None,
    limit: int = 100,
) -> list[MistakeRecord]:
    """按账号与可选筛选条件查询错题本条目，最近更新在前。"""
    conditions = ["user_id = %s"]
    params: list = [user_id]
    if status is not None:
        conditions.append("status = %s")
        params.append(status)
    if mode is not None:
        conditions.append("mode = %s")
        params.append(mode)
    params.append(limit)
    where_clause = " AND ".join(conditions)
    try:
        with get_connection() as connection:
            rows = connection.execute(
                f"""
                SELECT id, session_id, question_index, mode, topic, question, score,
                       weak_points, improvements, reference_points, status, review_note,
                       created_at, updated_at
                FROM interview_mistake_book
                WHERE {where_clause}
                ORDER BY updated_at DESC, id DESC
                LIMIT %s
                """,
                tuple(params),
            ).fetchall()
    except (DatabaseNotConfiguredError, psycopg.Error) as exc:
        raise InterviewStorageUnavailable from exc
    return [_build_mistake_record(row) for row in rows]


def update_mistake(
    user_id: str,
    mistake_id: UUID,
    *,
    status: MistakeStatus | None = None,
    review_note: str | None = None,
) -> MistakeRecord:
    """更新错题复习状态或个人复盘备注，严格按账号归属校验。"""
    assignments = ["updated_at = now()"]
    params: list = []
    if status is not None:
        assignments.append("status = %s")
        params.append(status)
    if review_note is not None:
        assignments.append("review_note = %s")
        params.append(review_note.strip()[:1000])
    params.extend([mistake_id, user_id])
    set_clause = ", ".join(assignments)
    try:
        with get_connection() as connection:
            row = connection.execute(
                f"""
                UPDATE interview_mistake_book
                SET {set_clause}
                WHERE id = %s AND user_id = %s
                RETURNING id, session_id, question_index, mode, topic, question, score,
                          weak_points, improvements, reference_points, status, review_note,
                          created_at, updated_at
                """,
                tuple(params),
            ).fetchone()
    except (DatabaseNotConfiguredError, psycopg.Error) as exc:
        raise InterviewStorageUnavailable from exc
    if row is None:
        raise InterviewResourceNotFound("错题记录不存在。")
    return _build_mistake_record(row)


def delete_mistake(user_id: str, mistake_id: UUID) -> None:
    """删除当前账号的指定错题本记录。"""
    try:
        with get_connection() as connection:
            row = connection.execute(
                "DELETE FROM interview_mistake_book WHERE id = %s AND user_id = %s RETURNING id",
                (mistake_id, user_id),
            ).fetchone()
    except (DatabaseNotConfiguredError, psycopg.Error) as exc:
        raise InterviewStorageUnavailable from exc
    if row is None:
        raise InterviewResourceNotFound("错题记录不存在。")
