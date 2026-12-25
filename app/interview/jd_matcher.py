"""岗位 JD 与简历匹配分析及定制面试提纲生成。"""

from langchain_core.messages import HumanMessage, SystemMessage

from app.core.llm import get_llm, without_thinking_for_simple_request
from app.interview.resume_parser import InterviewLLMError
from app.interview.schemas import InterviewOutlineTopic, JobMatchAnalysis, ParsedResume

_JD_MATCH_PROMPT = """你是资深技术面试官与招聘顾问。请对照候选人简历（以及可选的代码仓分析摘要）与目标岗位 JD，输出客观、可执行的岗位匹配分析。
要求：
1. match_score 为 0~100 的整数，综合考虑技术栈契合度、项目复杂度与岗位核心要求，不虚高、不刻意压分。
2. match_summary 用 2~4 句说明整体匹配情况及面试核心评估方向。
3. strengths 列出 2~6 条具体优势，必须锚定简历中的项目、技能或代码仓证据。
4. skill_gaps 列出 1~6 条技能缺口、经验不足或需要重点补齐的知识点。
5. interview_outline 给出 3~6 个定制化面试专题（如基础原理、项目深挖、系统设计、岗位缺口验证、行为沟通），每个专题含 2~4 条 focus_points 与 1~3 个可直接追问的 sample_questions。
6. 只基于给定材料分析，不编造候选人未提及的经历。"""


def _dedupe(items: list[str], limit: int) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        text = item.strip()
        if not text:
            continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(text)
        if len(out) >= limit:
            break
    return out


def _format_resume_context(resume: ParsedResume) -> str:
    parts: list[str] = []
    if resume.candidate_summary:
        parts.append(f"背景概述：{resume.candidate_summary}")
    if resume.target_role:
        parts.append(f"期望岗位：{resume.target_role}")
    if resume.years_of_experience:
        parts.append(f"经验年限：{resume.years_of_experience}")
    if resume.skills:
        parts.append("技能清单：" + "、".join(resume.skills))
    if resume.education:
        edu_lines = [
            f"- {e.school} {e.degree} {e.major} ({e.period})".strip()
            for e in resume.education
        ]
        parts.append("教育背景：\n" + "\n".join(edu_lines))
    if resume.projects:
        proj_lines = []
        for p in resume.projects:
            header = f"- {p.name}"
            if p.role:
                header += f"（{p.role}）"
            if p.period:
                header += f" [{p.period}]"
            if p.tech_stack:
                header += f" | 技术栈：{'、'.join(p.tech_stack)}"
            detail = "；".join([item for item in [p.summary, *p.highlights] if item])
            proj_lines.append(f"{header}\n  {detail}" if detail else header)
        parts.append("项目经历：\n" + "\n".join(proj_lines))
    if resume.work_experience:
        parts.append("工作/实习经历：\n" + "\n".join(f"- {item}" for item in resume.work_experience))
    return "\n\n".join(parts)


def _format_repo_context(repo_context: dict | None) -> str:
    if not repo_context:
        return ""
    lines = ["【关联 GitHub 代码仓分析摘要】"]
    if repo_context.get("repo_full_name"):
        lines.append(f"仓库：{repo_context['repo_full_name']}")
    if repo_context.get("architecture_summary"):
        lines.append(f"架构概述：{repo_context['architecture_summary']}")
    patterns = repo_context.get("detected_patterns")
    if isinstance(patterns, list) and patterns:
        lines.append("识别到的工程模式：" + "、".join(str(p) for p in patterns[:10]))
    return "\n".join(lines)


def _normalize_match_analysis(analysis: JobMatchAnalysis) -> JobMatchAnalysis:
    score = max(0, min(100, int(analysis.match_score)))
    outline: list[InterviewOutlineTopic] = []
    for topic in analysis.interview_outline[:8]:
        title = topic.topic.strip()
        if not title:
            continue
        outline.append(
            InterviewOutlineTopic(
                category=topic.category.strip() or "综合评估",
                topic=title,
                focus_points=_dedupe(topic.focus_points, 5),
                sample_questions=_dedupe(topic.sample_questions, 4),
            )
        )
    return JobMatchAnalysis(
        match_score=score,
        match_summary=analysis.match_summary.strip(),
        strengths=_dedupe(analysis.strengths, 8),
        skill_gaps=_dedupe(analysis.skill_gaps, 8),
        interview_outline=outline,
    )


def analyze_job_match(
    resume: ParsedResume,
    jd_text: str,
    *,
    target_position: str = "",
    repo_context: dict | None = None,
) -> JobMatchAnalysis:
    """分析简历与目标 JD 的匹配度并输出定制化面试提纲。"""
    clean_jd = jd_text.replace("\x00", "").strip()[:8000]
    sections = [
        "【候选人结构化简历】",
        _format_resume_context(resume),
    ]
    repo_summary = _format_repo_context(repo_context)
    if repo_summary:
        sections.append(repo_summary)
    if target_position.strip():
        sections.append(f"【目标岗位名称】{target_position.strip()}")
    sections.append(f"【目标岗位 JD】\n{clean_jd}")
    prompt_body = "\n\n".join(sections)

    try:
        result = without_thinking_for_simple_request(get_llm()).with_structured_output(JobMatchAnalysis).invoke(
            [
                SystemMessage(content=_JD_MATCH_PROMPT),
                HumanMessage(content=prompt_body),
            ]
        )
    except Exception as exc:
        raise InterviewLLMError("岗位匹配分析服务暂时不可用，请稍后重试。") from exc
    if result is None:
        raise InterviewLLMError("未能生成岗位匹配分析结果，请稍后重试。")
    return _normalize_match_analysis(result)
