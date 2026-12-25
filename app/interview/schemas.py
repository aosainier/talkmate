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
