"""验证模块 3.3：错题本自动归档与多次模拟面试得分趋势（全量模拟测试，无真实数据库或模型调用）。"""

from datetime import datetime, timedelta, timezone
from unittest.mock import Mock
from uuid import uuid4

from fastapi.testclient import TestClient

from app.interview.growth import build_interview_growth_summary, extract_mistake_entries
from app.interview.schemas import (
    InterviewSessionDetail,
    InterviewSessionSummary,
    MistakeRecord,
)
from app.main import create_app


def _ts(days_ago: int) -> datetime:
    return datetime(2026, 12, 25, 12, 0, 0, tzinfo=timezone.utc) - timedelta(days=days_ago)


def _summary(
    *,
    score: int | None,
    mode: str = "project_deep_dive",
    status: str = "completed",
    days_ago: int = 0,
    title: str = "模拟面试",
    question_count: int = 4,
) -> InterviewSessionSummary:
    ts = _ts(days_ago)
    return InterviewSessionSummary(
        id=uuid4(),
        title=title,
        mode=mode,  # type: ignore[arg-type]
        status=status,  # type: ignore[arg-type]
        max_questions=4,
        max_followups=2,
        token_budget=12000,
        token_used=1800,
        current_question_index=question_count,
        overall_score=score,
        created_at=ts,
        updated_at=ts,
    )


def _mistake(
    *,
    topic: str,
    score: int = 2,
    status: str = "todo",
    mode: str = "baguwen",
    weak_points: list[str] | None = None,
) -> MistakeRecord:
    now = _ts(0)
    return MistakeRecord(
        id=uuid4(),
        session_id=uuid4(),
        question_index=1,
        mode=mode,  # type: ignore[arg-type]
        topic=topic,
        question=f"请说明 {topic} 的核心原理与边界。",
        score=score,
        weak_points=weak_points or [topic],
        improvements=["补充权衡依据"],
        reference_points=["核心机制"],
        status=status,  # type: ignore[arg-type]
        review_note="",
        created_at=now,
        updated_at=now,
    )


# ---------- 纯函数领域测试 ----------


def test_extract_mistake_entries_filters_low_scores_and_deduplicates():
    report = {
        "weak_points": ["缓存一致性", "SSE 流式取消"],
        "question_reviews": [
            {
                "question_index": 1,
                "mode": "baguwen",
                "topic": "缓存一致性",
                "question": "先写库再删缓存为何仍可能脏读？",
                "score": 2,
                "improvements": ["补充异步重试", "补充异步重试"],
                "reference_points": ["Outbox/Binlog"],
            },
            {
                # 重复题号应跳过
                "question_index": 1,
                "mode": "baguwen",
                "topic": "缓存一致性（重复）",
                "question": "重复题",
                "score": 1,
            },
            {
                # 等于阈值 3 分应归档
                "question_index": 2,
                "mode": "invalid_mode",
                "topic": "SSE 流式取消",
                "question": "中断流式输出时如何回收资源？",
                "score": 3,
                "improvements": ["补充 disconnect 监听"],
                "reference_points": ["aclose"],
            },
            {
                # 高分题（>= 4 分）不应进入错题本
                "question_index": 3,
                "mode": "project_deep_dive",
                "topic": "连接池复用",
                "question": "为何需要连接池？",
                "score": 4,
            },
        ],
    }

    entries = extract_mistake_entries(report, fallback_mode="project_deep_dive")
    assert len(entries) == 2
    assert entries[0].question_index == 1
    assert entries[0].score == 2
    assert entries[0].improvements == ["补充异步重试"]
    assert "缓存一致性" in entries[0].weak_points
    assert entries[1].question_index == 2
    assert entries[1].mode == "project_deep_dive"


def test_build_interview_growth_summary_handles_empty_and_progression():
    empty = build_interview_growth_summary([], [])
    assert empty.total_completed == 0
    assert empty.average_score is None
    assert empty.best_score is None
    assert empty.latest_delta is None
    assert empty.trend_points == []

    sessions = [
        _summary(score=86, mode="hr_star", days_ago=1, title="第3轮"),
        _summary(score=None, mode="baguwen", status="in_progress", days_ago=0, title="进行中"),
        _summary(score=68, mode="baguwen", days_ago=7, title="第1轮"),
        _summary(score=76, mode="baguwen", days_ago=4, title="第2轮"),
    ]
    mistakes = [
        _mistake(topic="缓存一致性", status="todo", weak_points=["缓存一致性", "并发竞态"]),
        _mistake(topic="缓存一致性", status="todo", weak_points=["缓存一致性"]),
        _mistake(topic="SSE 取消", status="mastered"),
    ]

    summary = build_interview_growth_summary(sessions, mistakes)
    assert summary.total_completed == 3
    assert [p.overall_score for p in summary.trend_points] == [68, 76, 86]
    assert summary.average_score == 76.7
    assert summary.best_score == 86
    assert summary.latest_delta == 10
    assert summary.todo_mistakes_count == 2
    assert summary.mastered_mistakes_count == 1
    assert {stat.mode: stat.average_score for stat in summary.mode_averages} == {
        "baguwen": 72.0,
        "hr_star": 86.0,
    }
    assert summary.top_weak_topics[0].topic == "缓存一致性"
    assert summary.top_weak_topics[0].count == 2


# ---------- 全模拟 API 路由测试 ----------


def test_growth_and_mistakes_api_with_mocks(account_client, monkeypatch):
    session_id = uuid4()
    mistake_id = uuid4()
    now = _ts(0)

    in_progress = InterviewSessionDetail(
        id=session_id,
        title="AI 后端模拟面",
        mode="project_deep_dive",
        status="in_progress",
        max_questions=3,
        max_followups=1,
        token_budget=12000,
        token_used=600,
        current_question_index=1,
        created_at=now,
        updated_at=now,
    )
    completed = in_progress.model_copy(
        update={
            "status": "completed",
            "overall_score": 78,
        }
    )
    final_report = {
        "overall_score": 78,
        "summary": "已结束",
        "question_reviews": [
            {
                "question_index": 1,
                "mode": "project_deep_dive",
                "topic": "缓存一致性",
                "question": "如何避免缓存脏读？",
                "score": 2,
                "improvements": ["补充异步重试"],
                "reference_points": ["Outbox"],
            }
        ],
    }

    mock_get = Mock(return_value=(in_progress, "thread-mock-1"))
    mock_resume = Mock(
        return_value={
            "mode": "project_deep_dive",
            "status": "completed",
            "token_used": 1200,
            "current_question_index": 1,
            "overall_score": 78,
            "final_report": final_report,
            "state_snapshot": {},
        }
    )
    mock_update = Mock(return_value=completed)
    mock_archive = Mock(return_value=1)
    mock_list_sessions = Mock(
        return_value=[
            _summary(score=70, mode="baguwen", days_ago=3, title="轮次1"),
            _summary(score=78, mode="project_deep_dive", days_ago=0, title="轮次2"),
        ]
    )
    sample_mistake = _mistake(topic="缓存一致性", status="todo", mode="project_deep_dive").model_copy(
        update={"id": mistake_id}
    )
    mock_list_mistakes = Mock(return_value=[sample_mistake])
    mock_update_mistake = Mock(
        return_value=sample_mistake.model_copy(update={"status": "mastered", "review_note": "已掌握"})
    )
    mock_delete_mistake = Mock(return_value=None)

    monkeypatch.setattr("app.api.interview.store.get_interview_session", mock_get)
    monkeypatch.setattr("app.api.interview.resume_interview_workflow", mock_resume)
    monkeypatch.setattr("app.api.interview.store.update_interview_session", mock_update)
    monkeypatch.setattr("app.api.interview.store.archive_mistakes_from_report", mock_archive)
    monkeypatch.setattr("app.api.interview.store.list_interview_sessions", mock_list_sessions)
    monkeypatch.setattr("app.api.interview.store.list_mistakes", mock_list_mistakes)
    monkeypatch.setattr("app.api.interview.store.update_mistake", mock_update_mistake)
    monkeypatch.setattr("app.api.interview.store.delete_mistake", mock_delete_mistake)

    app = create_app()
    with TestClient(app) as anon:
        assert anon.get("/api/interview/growth").status_code == 401
        assert anon.get("/api/interview/mistakes").status_code == 401

    with account_client(app, "mock-user") as client:
        # 结束面试应自动触发低分错题归档
        finished = client.post(f"/api/interview/sessions/{session_id}/finish")
        assert finished.status_code == 200
        mock_archive.assert_called_once_with("mock-user", session_id, "project_deep_dive", final_report)

        # 回答导致面试完成也应自动归档
        mock_archive.reset_mock()
        answered = client.post(f"/api/interview/sessions/{session_id}/answer", json={"answer": "我先更新数据库再删除缓存。"})
        assert answered.status_code == 200
        mock_archive.assert_called_once()

        # 趋势接口
        growth = client.get("/api/interview/growth")
        assert growth.status_code == 200
        body = growth.json()
        assert body["total_completed"] == 2
        assert body["latest_delta"] == 8
        assert body["todo_mistakes_count"] == 1

        # 错题查询筛选透传
        mistakes_resp = client.get("/api/interview/mistakes?status=todo&mode=project_deep_dive")
        assert mistakes_resp.status_code == 200
        mock_list_mistakes.assert_called_with("mock-user", status="todo", mode="project_deep_dive")

        # 空请求体校验拦截
        empty_review = client.post(f"/api/interview/mistakes/{mistake_id}/review", json={})
        assert empty_review.status_code == 422

        # 正常更新状态与备注
        reviewed = client.post(
            f"/api/interview/mistakes/{mistake_id}/review",
            json={"status": "mastered", "review_note": "已掌握"},
        )
        assert reviewed.status_code == 200
        assert reviewed.json()["status"] == "mastered"

        # 删除错题
        deleted = client.delete(f"/api/interview/mistakes/{mistake_id}")
        assert deleted.status_code == 204
        mock_delete_mistake.assert_called_once_with("mock-user", mistake_id)
