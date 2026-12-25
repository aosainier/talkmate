"""面试准备模块数据结构：简历解析、岗位匹配与 GitHub 代码仓深挖。"""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

FileType = Literal["pdf", "docx"]
ReportKind = Literal["jd_match", "repo_deep_dive"]


class EducationItem(BaseModel):
    school: str = Field(min_length=1)
    degree: str = ""
    major: str = ""
    period: str = ""
    highlights: list[str] = Field(default_factory=list)


class ProjectItem(BaseModel):
    name: str = Field(min_length=1)
    role: str = ""
    period: str = ""
    tech_stack: list[str] = Field(default_factory=list)
    summary: str = ""
    highlights: list[str] = Field(default_factory=list)


class ParsedResume(BaseModel):
    candidate_summary: str = ""
    target_role: str | None = None
    years_of_experience: str | None = None
    education: list[EducationItem] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    projects: list[ProjectItem] = Field(default_factory=list)
    work_experience: list[str] = Field(default_factory=list)


class InterviewOutlineTopic(BaseModel):
    category: str = ""
    topic: str = Field(min_length=1)
    focus_points: list[str] = Field(default_factory=list)
    sample_questions: list[str] = Field(default_factory=list)


class JobMatchAnalysis(BaseModel):
    match_score: int = Field(ge=0, le=100)
    match_summary: str = Field(min_length=1)
    strengths: list[str] = Field(default_factory=list)
    skill_gaps: list[str] = Field(default_factory=list)
    interview_outline: list[InterviewOutlineTopic] = Field(default_factory=list)


class RepoDeepDiveQuestion(BaseModel):
    question: str = Field(min_length=1)
    category: str = "架构设计"
    evidence_files: list[str] = Field(default_factory=list)
    rationale: str = ""
    expected_points: list[str] = Field(default_factory=list)


class RepoSnapshot(BaseModel):
    owner: str
    repo: str
    full_name: str
    repo_url: str
    default_branch: str
    description: str = ""
    primary_language: str | None = None
    topics: list[str] = Field(default_factory=list)
    readme_text: str = ""
    directory_tree: list[str] = Field(default_factory=list)
    key_files: dict[str, str] = Field(default_factory=dict)


class RepoDeepDiveResult(BaseModel):
    repo_full_name: str
    repo_url: str
    default_branch: str
    description: str = ""
    primary_language: str | None = None
    topics: list[str] = Field(default_factory=list)
    directory_tree: list[str] = Field(default_factory=list)
    architecture_summary: str
    detected_patterns: list[str] = Field(default_factory=list)
    questions: list[RepoDeepDiveQuestion] = Field(default_factory=list)


class ResumeSummary(BaseModel):
    id: UUID
    filename: str
    file_type: FileType
    candidate_summary: str = ""
    target_role: str | None = None
    skills_count: int = 0
    projects_count: int = 0
    created_at: datetime


class ResumeRecord(BaseModel):
    id: UUID
    filename: str
    file_type: FileType
    parsed: ParsedResume
    created_at: datetime


class PrepReportRecord(BaseModel):
    id: UUID
    resume_id: UUID | None = None
    kind: ReportKind
    title: str
    input_payload: dict
    result: dict
    created_at: datetime


InterviewMode = Literal["baguwen", "project_deep_dive", "hr_star"]
InterviewStatus = Literal["in_progress", "completed"]


class InterviewQuestion(BaseModel):
    """单道面试题或深入追问的结构化表示。"""

    question_index: int = Field(ge=1)
    mode: InterviewMode
    topic: str = Field(min_length=1)
    question: str = Field(min_length=1)
    expected_points: list[str] = Field(default_factory=list)
    is_followup: bool = False
    followup_round: int = 0


class AnswerEvaluation(BaseModel):
    """模型对单轮回答的深度评估与追问建议（由程序规则做追问上限与预算裁决）。"""

    depth_score: int = Field(ge=1, le=5)
    clarity_score: int = Field(ge=1, le=5)
    relevance_score: int = Field(ge=1, le=5)
    needs_followup: bool = False
    followup_question: str = ""
    brief_feedback: str = ""
    strengths: list[str] = Field(default_factory=list)
    improvements: list[str] = Field(default_factory=list)
    weak_topics: list[str] = Field(default_factory=list)


class InterviewDimensionScore(BaseModel):
    """综合复盘报告中的单维度评分。"""

    dimension: str = Field(min_length=1)
    score: int = Field(ge=1, le=5)
    comment: str = ""


class QuestionReviewItem(BaseModel):
    """逐题复盘与改进要点。"""

    question_index: int = Field(ge=1)
    mode: InterviewMode
    topic: str = Field(min_length=1)
    question: str = Field(min_length=1)
    score: int = Field(ge=1, le=5)
    strengths: list[str] = Field(default_factory=list)
    improvements: list[str] = Field(default_factory=list)
    reference_points: list[str] = Field(default_factory=list)


class InterviewFinalReport(BaseModel):
    """模拟面试综合复盘报告。"""

    overall_score: int = Field(ge=0, le=100)
    summary: str = Field(min_length=1)
    dimension_scores: list[InterviewDimensionScore] = Field(default_factory=list)
    highlights: list[str] = Field(default_factory=list)
    weak_points: list[str] = Field(default_factory=list)
    question_reviews: list[QuestionReviewItem] = Field(default_factory=list)
    degraded: bool = False
    degraded_notes: list[str] = Field(default_factory=list)


class InterviewTranscriptItem(BaseModel):
    """面向前端展示的面试过程时间线条目。"""

    kind: Literal["question", "followup", "answer", "evaluation", "system"]
    question_index: int = 0
    mode: InterviewMode
    content: str
    topic: str = ""
    followup_round: int = 0
    evaluation: dict | None = None
    route_decision: str | None = None
    route_reason: str | None = None


class InterviewSessionSummary(BaseModel):
    """模拟面试会话列表摘要。"""

    id: UUID
    title: str
    mode: InterviewMode
    status: InterviewStatus
    max_questions: int
    max_followups: int
    token_budget: int
    token_used: int
    current_question_index: int
    overall_score: int | None = None
    created_at: datetime
    updated_at: datetime


class InterviewSessionDetail(BaseModel):
    """模拟面试会话完整状态快照（支持前端断点恢复展示）。"""

    id: UUID
    title: str
    mode: InterviewMode
    status: InterviewStatus
    max_questions: int
    max_followups: int
    token_budget: int
    token_used: int
    current_question_index: int
    current_followup_count: int = 0
    overall_score: int | None = None
    resume_brief: str = ""
    jd_brief: str = ""
    knowledge_snippets: list[dict] = Field(default_factory=list)
    current_question: InterviewQuestion | None = None
    transcript: list[InterviewTranscriptItem] = Field(default_factory=list)
    degraded_notes: list[str] = Field(default_factory=list)
    final_report: InterviewFinalReport | None = None
    created_at: datetime
    updated_at: datetime


MistakeStatus = Literal["todo", "mastered"]


class MistakeDraft(BaseModel):
    """从单次模拟面试复盘报告中提取的低分错题归档草稿。"""

    question_index: int = Field(ge=1)
    mode: InterviewMode
    topic: str = Field(min_length=1)
    question: str = Field(min_length=1)
    score: int = Field(ge=1, le=5)
    weak_points: list[str] = Field(default_factory=list)
    improvements: list[str] = Field(default_factory=list)
    reference_points: list[str] = Field(default_factory=list)


class MistakeRecord(BaseModel):
    """已归档的错题本条目。"""

    id: UUID
    session_id: UUID | None = None
    question_index: int = Field(ge=1)
    mode: InterviewMode
    topic: str
    question: str
    score: int = Field(ge=1, le=5)
    weak_points: list[str] = Field(default_factory=list)
    improvements: list[str] = Field(default_factory=list)
    reference_points: list[str] = Field(default_factory=list)
    status: MistakeStatus = "todo"
    review_note: str = ""
    created_at: datetime
    updated_at: datetime


class InterviewTrendPoint(BaseModel):
    """得分趋势图中的单个已完成面试节点。"""

    session_id: UUID
    title: str
    mode: InterviewMode
    overall_score: int = Field(ge=0, le=100)
    question_count: int = Field(ge=0)
    completed_at: datetime


class ModeScoreStat(BaseModel):
    """按面试模式聚合的场次与平均分统计。"""

    mode: InterviewMode
    count: int = Field(ge=0)
    average_score: float = Field(ge=0, le=100)


class WeakTopicStat(BaseModel):
    """高频薄弱知识点出现次数统计。"""

    topic: str
    count: int = Field(ge=1)


class InterviewGrowthResponse(BaseModel):
    """模拟面试复盘与成长追踪聚合结果。"""

    total_completed: int = 0
    average_score: float | None = None
    best_score: int | None = None
    latest_delta: int | None = None
    todo_mistakes_count: int = 0
    mastered_mistakes_count: int = 0
    trend_points: list[InterviewTrendPoint] = Field(default_factory=list)
    mode_averages: list[ModeScoreStat] = Field(default_factory=list)
    top_weak_topics: list[WeakTopicStat] = Field(default_factory=list)
