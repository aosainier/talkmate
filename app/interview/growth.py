"""模拟面试错题本提取与成长趋势统计（纯函数领域模块）。"""

from collections import Counter

from app.interview.schemas import (
    InterviewGrowthResponse,
    InterviewMode,
    InterviewSessionSummary,
    InterviewTrendPoint,
    MistakeDraft,
    MistakeRecord,
    ModeScoreStat,
    WeakTopicStat,
)

# 逐题评分小于等于该阈值时，自动归档至错题本以便后续针对性复习。
LOW_SCORE_THRESHOLD = 3
_VALID_MODES = {"baguwen", "project_deep_dive", "hr_star"}


def _dedupe_strings(items: list, *, limit: int) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for raw in items:
        text = str(raw).strip()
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


def extract_mistake_entries(
    final_report: dict | None,
    *,
    fallback_mode: InterviewMode,
) -> list[MistakeDraft]:
    """从综合复盘报告中提取低分题目，按题号去重后生成错题归档草稿。"""
    if not isinstance(final_report, dict):
        return []
    reviews = final_report.get("question_reviews")
    if not isinstance(reviews, list) or not reviews:
        return []

    raw_weak_points = final_report.get("weak_points")
    report_weak_points = _dedupe_strings(raw_weak_points if isinstance(raw_weak_points, list) else [], limit=8)

    drafts: list[MistakeDraft] = []
    seen_indexes: set[int] = set()
    for idx, item in enumerate(reviews, start=1):
        if not isinstance(item, dict):
            continue
        try:
            score = max(1, min(5, int(item.get("score"))))
        except (TypeError, ValueError):
            continue
        if score > LOW_SCORE_THRESHOLD:
            continue

        try:
            question_index = max(1, int(item.get("question_index") or idx))
        except (TypeError, ValueError):
            question_index = idx
        if question_index in seen_indexes:
            continue

        topic = str(item.get("topic") or "").strip() or f"第 {question_index} 题"
        question = str(item.get("question") or "").strip()
        if not question:
            continue

        raw_mode = str(item.get("mode") or fallback_mode)
        mode: InterviewMode = raw_mode if raw_mode in _VALID_MODES else fallback_mode  # type: ignore[assignment]
        improvements = _dedupe_strings(
            item.get("improvements") if isinstance(item.get("improvements"), list) else [],
            limit=6,
        )
        reference_points = _dedupe_strings(
            item.get("reference_points") if isinstance(item.get("reference_points"), list) else [],
            limit=6,
        )
        # 优先关联包含当前主题关键词的全局薄弱点，避免把整份报告无关条目塞进每一题。
        matched_weak = [
            wp for wp in report_weak_points
            if topic.casefold() in wp.casefold() or wp.casefold() in topic.casefold()
        ]
        if not matched_weak and topic:
            matched_weak = [topic]

        seen_indexes.add(question_index)
        drafts.append(
            MistakeDraft(
                question_index=question_index,
                mode=mode,
                topic=topic,
                question=question,
                score=score,
                weak_points=_dedupe_strings(matched_weak, limit=5),
                improvements=improvements,
                reference_points=reference_points,
            )
        )
    return drafts


def build_interview_growth_summary(
    sessions: list[InterviewSessionSummary],
    mistakes: list[MistakeRecord],
) -> InterviewGrowthResponse:
    """聚合已完成模拟面试的得分趋势曲线、分模式均分与未掌握高频薄弱点。"""
    completed = [
        item for item in sessions
        if item.status == "completed" and item.overall_score is not None
    ]
    completed.sort(key=lambda item: (item.updated_at, item.created_at))

    trend_points = [
        InterviewTrendPoint(
            session_id=item.id,
            title=item.title,
            mode=item.mode,
            overall_score=max(0, min(100, int(item.overall_score or 0))),
            question_count=item.current_question_index,
            completed_at=item.updated_at,
        )
        for item in completed
    ]

    scores = [point.overall_score for point in trend_points]
    total_completed = len(scores)
    average_score = round(sum(scores) / total_completed, 1) if total_completed else None
    best_score = max(scores) if total_completed else None
    latest_delta = (scores[-1] - scores[-2]) if total_completed >= 2 else None

    mode_buckets: dict[InterviewMode, list[int]] = {}
    for point in trend_points:
        mode_buckets.setdefault(point.mode, []).append(point.overall_score)
    mode_averages = [
        ModeScoreStat(
            mode=mode,
            count=len(bucket),
            average_score=round(sum(bucket) / len(bucket), 1),
        )
        for mode, bucket in mode_buckets.items()
    ]

    todo_count = sum(1 for item in mistakes if item.status == "todo")
    mastered_count = sum(1 for item in mistakes if item.status == "mastered")

    weak_counter: Counter[str] = Counter()
    for item in mistakes:
        if item.status != "todo":
            continue
        labels = _dedupe_strings([item.topic, *item.weak_points], limit=6)
        for label in labels:
            weak_counter[label] += 1

    top_weak_topics = [
        WeakTopicStat(topic=topic, count=count)
        for topic, count in weak_counter.most_common(8)
    ]

    return InterviewGrowthResponse(
        total_completed=total_completed,
        average_score=average_score,
        best_score=best_score,
        latest_delta=latest_delta,
        todo_mistakes_count=todo_count,
        mastered_mistakes_count=mastered_count,
        trend_points=trend_points,
        mode_averages=mode_averages,
        top_weak_topics=top_weak_topics,
    )
