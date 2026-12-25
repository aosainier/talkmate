"""基于 LangGraph 的模拟面试工作流：并行分析、三模式切换、追问上限、Token 预算控制与断点恢复。"""

from functools import lru_cache
import operator
import re
from statistics import mean
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

from app.core.llm import get_llm, without_thinking_for_simple_request
from app.interview.checkpointer import PostgresInterviewCheckpointer
from app.interview.schemas import (
    AnswerEvaluation,
    InterviewDimensionScore,
    InterviewFinalReport,
    InterviewMode,
    InterviewQuestion,
    QuestionReviewItem,
)
from app.rag.store import KnowledgeSearchError, search_knowledge

MODE_LABELS: dict[InterviewMode, str] = {
    "baguwen": "八股文专项",
    "project_deep_dive": "项目深挖",
    "hr_star": "HR STAR 行为面",
}

_FALLBACK_QUESTIONS: dict[InterviewMode, list[tuple[str, str, list[str]]]] = {
    "baguwen": [
        (
            "数据库与事务",
            "请解释 PostgreSQL / MySQL 中 MVCC 的实现思路，以及它如何避免读写互斥？",
            ["版本链或隐藏事务字段", "ReadView/快照隔离判定规则", "与锁机制的协作边界"],
        ),
        (
            "并发与可靠性",
            "在高并发写入场景下，如何防止缓存与数据库出现双写不一致或脏数据回填？",
            ["先更新库再删缓存及延迟双删权衡", "事务提交后失效缓存", "异常兜底与最终一致性"],
        ),
        (
            "检索与网络",
            "为什么流式 SSE 接口通常比普通轮询更适合大模型对话？代理层需要做哪些关键配置？",
            ["首字延迟与单向长连接复用", "关闭 proxy_buffering 与超时设置", "客户端断连后的资源回收"],
        ),
    ],
    "project_deep_dive": [
        (
            "架构选型权衡",
            "结合你的核心项目，讲一个你做过的关键技术选型权衡：为什么选择当前方案而不是另一种常见替代品？",
            ["业务规模与约束背景", "至少对比两个方案的优缺点", "迁移阈值或演进条件"],
        ),
        (
            "异常与一致性边界",
            "如果项目依赖的外部模型 API、队列或缓存突然抖动或超时，当前链路是如何降级和保证数据一致性的？",
            ["超时与重试边界", "幂等或乐观锁保护", "可观测性日志与用户兜底体验"],
        ),
        (
            "性能瓶颈定位",
            "你在项目中遇到过最耗时的链路或查询是什么？是如何定位瓶颈并验证优化收益的？",
            ["量化定位方法", "关键优化动作", "前后对比指标与测试条件"],
        ),
    ],
    "hr_star": [
        (
            "跨团队协作与分歧",
            "请用 STAR 结构分享一次你在项目中和他人意见不一致，最终推动问题解决的经历。",
            ["Situation/Task 背景清晰", "Action 突出本人沟通与权衡", "Result 有具体结果或复盘"],
        ),
        (
            "延期与风险沟通",
            "遇到需求临时变更或进度可能延期时，你通常如何向上或向协作方同步风险？请举一个真实例子。",
            ["提前同步而非临近截止", "给出可执行的取舍选项", "事后预防措施"],
        ),
        (
            "快速学习与复盘",
            "讲一次你面对完全不熟悉的技术或业务问题，在短时间内完成排查并落地的经历。",
            ["拆解未知问题的方法", "验证假设的过程", "沉淀的经验教训"],
        ),
    ],
}

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


class _GeneratedQuestionDraft(BaseModel):
    """模型生成的单道面试题草案。"""

    topic: str = Field(min_length=1)
    question: str = Field(min_length=1)
    expected_points: list[str] = Field(default_factory=list)


class InterviewWorkflowState(TypedDict):
    """模拟面试 StateGraph 状态总线：并行分支写入独立键，计数器与降级日志使用累加 reducer。"""

    mode: InterviewMode
    target_position: str
    jd_text: str
    resume_payload: dict | None
    repo_payload: dict | None
    max_questions: int
    max_followups: int
    token_budget: int

    # 并行分析阶段输出（各分支独占字段，无合并冲突）
    resume_brief: str
    jd_brief: str
    knowledge_snippets: list[dict]

    # 累加通道：保证并行节点与多轮循环中的用量与降级信息不会互相覆盖
    token_used: Annotated[int, operator.add]
    degraded_notes: Annotated[list[str], operator.add]

    # 面试进行态与路由控制
    question_index: int
    current_followup_count: int
    current_question: dict | None
    pending_followup_question: str
    transcript: list[dict]
    evaluations: list[dict]
    asked_topics: list[str]
    last_user_action: str
    last_user_answer: str
    routing_decision: str
    final_report: dict | None
    status: Literal["in_progress", "completed"]


def _estimate_tokens(text: str) -> int:
    """按中英文混排特征做保守 Token 估算，保证离线与真实模型下预算控制口径一致。"""
    if not text:
        return 0
    cjk_count = len(_CJK_RE.findall(text))
    non_cjk = _CJK_RE.sub(" ", text)
    latin_tokens = len(non_cjk.split())
    return max(1, int(cjk_count * 1.1 + latin_tokens * 1.3))


def _dedupe_text(items: list[str], limit: int) -> list[str]:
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


def _fallback_resume_brief(resume: dict | None, repo: dict | None) -> str:
    parts: list[str] = []
    if resume:
        if summary := str(resume.get("candidate_summary") or "").strip():
            parts.append(summary)
        skills = resume.get("skills") or []
        if skills:
            parts.append("核心技能：" + "、".join(str(s) for s in skills[:14]))
        projects = resume.get("projects") or []
        if projects:
            proj_names = [str(p.get("name") or "") for p in projects[:4] if isinstance(p, dict) and p.get("name")]
            if proj_names:
                parts.append("主要项目：" + "、".join(proj_names))
    if repo:
        name = str(repo.get("repo_full_name") or "").strip()
        arch = str(repo.get("architecture_summary") or "").strip()
        if name:
            parts.append(f"关联代码仓 {name}：{arch[:220]}" if arch else f"关联代码仓：{name}")
    return "\n".join(parts) if parts else "未上传简历，将依据目标岗位 JD 与面试模式展开提问。"


def _fallback_jd_brief(target_position: str, jd_text: str) -> str:
    header = f"目标岗位：{target_position}\n" if target_position.strip() else ""
    cleaned = " ".join(jd_text.split())[:420]
    return f"{header}核心要求摘要：{cleaned}"


def _fallback_question(mode: InterviewMode, next_index: int, asked_topics: list[str]) -> InterviewQuestion:
    bank = _FALLBACK_QUESTIONS[mode]
    asked_set = {topic.casefold() for topic in asked_topics}
    for topic, question, points in bank:
        if topic.casefold() not in asked_set:
            return InterviewQuestion(
                question_index=next_index,
                mode=mode,
                topic=topic,
                question=question,
                expected_points=points,
                is_followup=False,
                followup_round=0,
            )
    topic, question, points = bank[(next_index - 1) % len(bank)]
    return InterviewQuestion(
        question_index=next_index,
        mode=mode,
        topic=f"{topic}（拓展）",
        question=question,
        expected_points=points,
        is_followup=False,
        followup_round=0,
    )


def _fallback_evaluate_answer(answer: str, current_question: dict) -> AnswerEvaluation:
    """当评估模型异常或超时时使用的确定性启发式评估，防止面试流程中断。"""
    length = len(answer.strip())
    has_reasoning = any(k in answer for k in ("因为", "所以", "权衡", "对比", "指标", "方案", "监控", "降级", "结果", "复盘"))
    if length < 30:
        depth, clarity, relevance = 2, 2, 3
        needs_followup = True
        followup = f"你的回答比较简短，能否结合具体案例再补充一下「{current_question.get('topic', '该问题')}」的实施细节与结果？"
        feedback = "回答方向相关，但细节与支撑依据偏少。"
        improvements = ["补充具体场景、个人行动与量化结果"]
        strengths = ["回应切题"]
    elif has_reasoning:
        depth, clarity, relevance = 4, 4, 4
        needs_followup = length < 90
        followup = "如果流量或数据规模放大十倍，这个方案最先遇到的瓶颈会在哪里？" if needs_followup else ""
        feedback = "表达具备一定因果逻辑与工程权衡意识。"
        strengths = ["有因果推导或取舍分析", "贴合问题核心"]
        improvements = ["可进一步补充边界条件与验证数据"]
    else:
        depth, clarity, relevance = 3, 3, 4
        needs_followup = True
        followup = "在实际落地过程中，你是如何验证方案效果或处理异常边界的？"
        feedback = "主干思路清晰，建议补齐技术取舍与异常兜底细节。"
        strengths = ["结构清晰"]
        improvements = ["补充权衡原因与异常处理思路"]

    return AnswerEvaluation(
        depth_score=depth,
        clarity_score=clarity,
        relevance_score=relevance,
        needs_followup=needs_followup,
        followup_question=followup,
        brief_feedback=feedback,
        strengths=strengths,
        improvements=improvements,
        weak_topics=[str(current_question.get("topic") or "")] if depth <= 3 else [],
    )


def _build_fallback_report(state: InterviewWorkflowState, *, extra_note: str | None = None) -> InterviewFinalReport:
    evaluations = state.get("evaluations") or []
    notes = list(state.get("degraded_notes") or [])
    if extra_note and extra_note not in notes:
        notes.append(extra_note)

    if evaluations:
        depth_avg = mean(e["depth_score"] for e in evaluations)
        clarity_avg = mean(e["clarity_score"] for e in evaluations)
        relevance_avg = mean(e["relevance_score"] for e in evaluations)
        overall = max(0, min(100, round((depth_avg + clarity_avg + relevance_avg) / 15 * 100)))
    else:
        depth_avg = clarity_avg = relevance_avg = 3.0
        overall = 0

    highlights = _dedupe_text(
        [item for e in evaluations for item in (e.get("strengths") or [])],
        limit=6,
    ) or ["完成了面试交互流程，具备基础表达意愿。"]
    weak_points = _dedupe_text(
        [item for e in evaluations for item in (e.get("weak_topics") or [])]
        + [item for e in evaluations for item in (e.get("improvements") or [])],
        limit=8,
    )

    reviews: list[QuestionReviewItem] = []
    for idx, e in enumerate(evaluations, start=1):
        avg_score = max(1, min(5, round((e["depth_score"] + e["clarity_score"] + e["relevance_score"]) / 3)))
        reviews.append(
            QuestionReviewItem(
                question_index=int(e.get("question_index") or idx),
                mode=e.get("mode") or state["mode"],
                topic=str(e.get("topic") or f"第 {idx} 题"),
                question=str(e.get("question") or ""),
                score=avg_score,
                strengths=_dedupe_text(e.get("strengths") or [], 3),
                improvements=_dedupe_text(e.get("improvements") or [], 3),
                reference_points=_dedupe_text(e.get("expected_points") or [], 3),
            )
        )

    summary = (
        f"本次模拟面试共评估 {len(evaluations)} 轮回答，综合得分 {overall} 分。"
        if evaluations
        else "本次模拟面试已结束，暂无已评估回答。"
    )
    return InterviewFinalReport(
        overall_score=overall,
        summary=summary,
        dimension_scores=[
            InterviewDimensionScore(dimension="技术/内容深度", score=max(1, min(5, round(depth_avg))), comment="基于已回答轮次的平均深度评估"),
            InterviewDimensionScore(dimension="表达清晰度", score=max(1, min(5, round(clarity_avg))), comment="基于结构化表达与条理性评估"),
            InterviewDimensionScore(dimension="问题相关性", score=max(1, min(5, round(relevance_avg))), comment="基于是否紧扣核心考察点评估"),
        ],
        highlights=highlights,
        weak_points=weak_points,
        question_reviews=reviews,
        degraded=True,
        degraded_notes=notes,
    )


def analyze_resume_node(state: InterviewWorkflowState) -> dict:
    """并行分支一：提炼候选人简历与关联代码仓的核心考察点。"""
    resume = state.get("resume_payload")
    repo = state.get("repo_payload")
    fallback = _fallback_resume_brief(resume, repo)
    if not resume and not repo:
        return {"resume_brief": fallback, "token_used": 0, "degraded_notes": []}

    prompt = (
        "你是技术面试官助手。请将候选人简历与可选代码仓信息压缩为 4~6 句考察摘要，"
        "重点列出最值得追问的技术栈、项目亮点与工程决策。"
    )
    try:
        response = without_thinking_for_simple_request(get_llm()).invoke(
            [SystemMessage(content=prompt), HumanMessage(content=fallback)]
        )
        content = response.content if isinstance(response.content, str) else str(response.content)
        brief = content.strip() or fallback
        tokens = _estimate_tokens(prompt + fallback + brief)
        return {"resume_brief": brief, "token_used": tokens, "degraded_notes": []}
    except Exception:
        return {
            "resume_brief": fallback,
            "token_used": 0,
            "degraded_notes": ["简历摘要模型调用失败，已自动降级为结构化字段摘要"],
        }


def analyze_jd_node(state: InterviewWorkflowState) -> dict:
    """并行分支二：提炼目标岗位 JD 的核心考察能力与权重。"""
    fallback = _fallback_jd_brief(state.get("target_position", ""), state.get("jd_text", ""))
    prompt = "请从目标岗位 JD 中提炼 3~5 条最重要的面试考察维度（含技术栈、工程能力与软技能）。"
    body = f"岗位：{state.get('target_position', '')}\nJD：\n{state.get('jd_text', '')[:3000]}"
    try:
        response = without_thinking_for_simple_request(get_llm()).invoke(
            [SystemMessage(content=prompt), HumanMessage(content=body)]
        )
        content = response.content if isinstance(response.content, str) else str(response.content)
        brief = content.strip() or fallback
        tokens = _estimate_tokens(prompt + body + brief)
        return {"jd_brief": brief, "token_used": tokens, "degraded_notes": []}
    except Exception:
        return {
            "jd_brief": fallback,
            "token_used": 0,
            "degraded_notes": ["JD 摘要模型调用失败，已自动降级为原文摘要"],
        }


def retrieve_knowledge_node(state: InterviewWorkflowState) -> dict:
    """并行分支三：从内部沟通与面试知识库检索参考要点，故障时平滑降级。"""
    mode_label = MODE_LABELS[state["mode"]]
    query = " ".join(
        part for part in (state.get("target_position", "").strip(), mode_label, "面试 追问 表达") if part
    )
    try:
        hits = search_knowledge(query, top_k=3)
    except (KnowledgeSearchError, Exception):
        return {
            "knowledge_snippets": [],
            "token_used": 0,
            "degraded_notes": ["知识库检索暂不可用，已自动降级为基于简历与 JD 出题"],
        }
    snippets = [
        {
            "doc_id": hit.doc_id,
            "title": hit.title,
            "category": hit.category,
            "snippet": (hit.context or hit.content)[:220],
        }
        for hit in hits[:3]
    ]
    return {"knowledge_snippets": snippets, "token_used": 0, "degraded_notes": []}


def generate_question_node(state: InterviewWorkflowState) -> dict:
    """汇聚三路并行分析结果后生成当前模式下的面试题；支持切换模式时替换当前题号。"""
    mode = state["mode"]
    is_mode_switch = state.get("last_user_action") == "switch_mode"
    base_index = max(0, int(state.get("question_index") or 0) - (1 if is_mode_switch else 0))
    next_index = base_index + 1
    asked_topics = list(state.get("asked_topics") or [])
    transcript = list(state.get("transcript") or [])
    notes: list[str] = []
    tokens = 0

    budget_exhausted = int(state.get("token_used") or 0) >= int(state.get("token_budget") or 12000)
    question: InterviewQuestion | None = None

    if not budget_exhausted:
        mode_guidance = {
            "baguwen": "聚焦计算机基础、后端原理、数据库、缓存、并发与网络等核心八股文原理，提问精准具体。",
            "project_deep_dive": "围绕候选人简历项目与代码仓架构做深度追问，考察技术选型权衡、一致性、并发与故障降级。",
            "hr_star": "以 HR 行为面试官视角按 STAR 框架考察跨团队协作、风险同步、冲突处理与复盘成长。",
        }[mode]
        kb_text = "\n".join(
            f"- 《{s.get('title', '')}》：{s.get('snippet', '')}" for s in (state.get("knowledge_snippets") or [])
        )
        system_prompt = (
            f"你是 TalkMate 模拟面试官。当前模式：{MODE_LABELS[mode]}。{mode_guidance}\n"
            "一次只提出一个高质量问题，避免与已问主题重复。"
        )
        user_body = (
            f"简历摘要：\n{state.get('resume_brief', '')}\n\n"
            f"JD 摘要：\n{state.get('jd_brief', '')}\n\n"
            f"知识库参考：\n{kb_text or '无'}\n\n"
            f"已问主题：{'、'.join(asked_topics) if asked_topics else '无'}"
        )
        try:
            draft = (
                without_thinking_for_simple_request(get_llm())
                .with_structured_output(_GeneratedQuestionDraft)
                .invoke([SystemMessage(content=system_prompt), HumanMessage(content=user_body)])
            )
            if draft is not None and draft.question.strip():
                question = InterviewQuestion(
                    question_index=next_index,
                    mode=mode,
                    topic=draft.topic.strip(),
                    question=draft.question.strip(),
                    expected_points=_dedupe_text(draft.expected_points, 4),
                    is_followup=False,
                    followup_round=0,
                )
                tokens = _estimate_tokens(system_prompt + user_body + question.question + " ".join(question.expected_points))
        except Exception:
            notes.append("出题模型调用失败，已自动降级为内置题库出题")
    else:
        notes.append("已接近 Token 预算上限，切换为内置题库低消耗出题")

    if question is None:
        question = _fallback_question(mode, next_index, asked_topics)

    asked_topics.append(question.topic)
    transcript.append(
        {
            "kind": "question",
            "question_index": question.question_index,
            "mode": mode,
            "topic": question.topic,
            "content": question.question,
            "followup_round": 0,
        }
    )
    return {
        "question_index": next_index,
        "current_followup_count": 0,
        "current_question": question.model_dump(mode="json"),
        "pending_followup_question": "",
        "asked_topics": asked_topics,
        "transcript": transcript,
        "last_user_action": "answer",
        "token_used": tokens,
        "degraded_notes": notes,
        "status": "in_progress",
    }


def await_answer_node(state: InterviewWorkflowState) -> dict:
    """中断挂起点：等待候选人提交回答、切换模式或提前结束；恢复时零额外模型调用。"""
    payload = interrupt(
        {
            "question": state.get("current_question"),
            "question_index": state.get("question_index", 0),
            "followup_round": state.get("current_followup_count", 0),
            "mode": state["mode"],
        }
    )
    data = payload if isinstance(payload, dict) else {"action": "answer", "answer": str(payload)}
    action = str(data.get("action") or "answer")
    transcript = list(state.get("transcript") or [])

    if action == "finish":
        transcript.append(
            {
                "kind": "system",
                "question_index": state.get("question_index", 0),
                "mode": state["mode"],
                "content": "候选人请求提前结束模拟面试，正在生成综合复盘报告。",
            }
        )
        return {"last_user_action": "finish", "transcript": transcript}

    if action == "switch_mode":
        new_mode = str(data.get("mode") or state["mode"])
        if new_mode not in MODE_LABELS:
            new_mode = state["mode"]
        transcript.append(
            {
                "kind": "system",
                "question_index": state.get("question_index", 0),
                "mode": new_mode,
                "content": f"已切换面试模式为「{MODE_LABELS[new_mode]}」，正在生成新题目。",
            }
        )
        return {"mode": new_mode, "last_user_action": "switch_mode", "transcript": transcript}

    answer_text = str(data.get("answer") or "").strip()
    return {"last_user_action": "answer", "last_user_answer": answer_text}


def route_after_await(state: InterviewWorkflowState) -> str:
    action = state.get("last_user_action")
    if action == "finish":
        return "generate_report"
    if action == "switch_mode":
        return "generate_question"
    return "evaluate_answer"


def evaluate_answer_node(state: InterviewWorkflowState) -> dict:
    """评估候选人回答，并由程序硬性执行追问上限与 Token 预算路由规则。"""
    current_q = state.get("current_question") or {}
    answer = (state.get("last_user_answer") or "").strip()
    mode = state["mode"]
    q_index = int(state.get("question_index") or 1)
    followup_count = int(state.get("current_followup_count") or 0)
    max_followups = int(state.get("max_followups") or 0)
    max_questions = int(state.get("max_questions") or 1)
    token_budget = int(state.get("token_budget") or 12000)

    transcript = list(state.get("transcript") or [])
    transcript.append(
        {
            "kind": "answer",
            "question_index": q_index,
            "mode": mode,
            "topic": str(current_q.get("topic") or ""),
            "content": answer,
            "followup_round": followup_count,
        }
    )

    eval_result: AnswerEvaluation | None = None
    notes: list[str] = []
    tokens = 0
    prompt = (
        f"你是严格客观的面试官（当前模式：{MODE_LABELS[mode]}）。请评估候选人回答的深度、清晰度与相关性（各 1~5 分）。\n"
        "若回答存在明显缺漏或值得深挖的权衡点，可将 needs_followup 设为 true 并给出一个尖锐具体的 followup_question。"
    )
    body = (
        f"当前题目（主题：{current_q.get('topic', '')}）：{current_q.get('question', '')}\n"
        f"参考要点：{'、'.join(current_q.get('expected_points') or []) or '无'}\n"
        f"候选人回答：{answer}"
    )
    try:
        raw = (
            without_thinking_for_simple_request(get_llm())
            .with_structured_output(AnswerEvaluation)
            .invoke([SystemMessage(content=prompt), HumanMessage(content=body)])
        )
        if raw is not None:
            eval_result = AnswerEvaluation(
                depth_score=max(1, min(5, int(raw.depth_score))),
                clarity_score=max(1, min(5, int(raw.clarity_score))),
                relevance_score=max(1, min(5, int(raw.relevance_score))),
                needs_followup=bool(raw.needs_followup),
                followup_question=raw.followup_question.strip(),
                brief_feedback=raw.brief_feedback.strip(),
                strengths=_dedupe_text(raw.strengths, 4),
                improvements=_dedupe_text(raw.improvements, 4),
                weak_topics=_dedupe_text(raw.weak_topics, 4),
            )
            tokens = _estimate_tokens(prompt + body + eval_result.brief_feedback + eval_result.followup_question)
    except Exception:
        notes.append("回答评估模型调用失败，已自动降级为规则评估")

    if eval_result is None:
        eval_result = _fallback_evaluate_answer(answer, current_q)

    # 程序硬性路由闸门：Token 预算上限 > 单题追问上限 > 预设题目数量。
    projected_tokens = int(state.get("token_used") or 0) + tokens
    if projected_tokens >= token_budget:
        decision = "finish_report"
        route_reason = "已达到本次面试 Token 预算上限，自动进入综合复盘"
    elif eval_result.needs_followup and followup_count < max_followups and eval_result.followup_question:
        decision = "followup"
        route_reason = "回答存在可深挖细节，进入深入追问"
    elif q_index < max_questions:
        decision = "next_question"
        route_reason = (
            "单题追问次数已达上限，自动切换下一题"
            if eval_result.needs_followup and followup_count >= max_followups
            else "当前问题考察完成，进入下一题"
        )
    else:
        decision = "finish_report"
        route_reason = "已完成全部预设题目，进入综合复盘"

    eval_dict = eval_result.model_dump(mode="json")
    evaluations = list(state.get("evaluations") or [])
    evaluations.append(
        {
            **eval_dict,
            "question_index": q_index,
            "mode": mode,
            "topic": str(current_q.get("topic") or ""),
            "question": str(current_q.get("question") or ""),
            "expected_points": list(current_q.get("expected_points") or []),
            "followup_round": followup_count,
        }
    )
    transcript.append(
        {
            "kind": "evaluation",
            "question_index": q_index,
            "mode": mode,
            "topic": str(current_q.get("topic") or ""),
            "content": eval_result.brief_feedback or "已完成本轮回答评估。",
            "followup_round": followup_count,
            "evaluation": {
                "depth_score": eval_result.depth_score,
                "clarity_score": eval_result.clarity_score,
                "relevance_score": eval_result.relevance_score,
                "strengths": eval_result.strengths,
                "improvements": eval_result.improvements,
            },
            "route_decision": decision,
            "route_reason": route_reason,
        }
    )
    return {
        "transcript": transcript,
        "evaluations": evaluations,
        "pending_followup_question": eval_result.followup_question if decision == "followup" else "",
        "routing_decision": decision,
        "token_used": tokens,
        "degraded_notes": notes,
    }


def route_after_evaluation(state: InterviewWorkflowState) -> str:
    decision = state.get("routing_decision")
    if decision == "followup":
        return "ask_followup"
    if decision == "next_question":
        return "generate_question"
    return "generate_report"


def ask_followup_node(state: InterviewWorkflowState) -> dict:
    """在同一题号下发起深入追问，并递增追问轮次计数器。"""
    current_q = state.get("current_question") or {}
    next_round = int(state.get("current_followup_count") or 0) + 1
    followup_text = (state.get("pending_followup_question") or "").strip()
    updated_q = InterviewQuestion(
        question_index=int(state.get("question_index") or 1),
        mode=state["mode"],
        topic=str(current_q.get("topic") or "深入追问"),
        question=followup_text,
        expected_points=list(current_q.get("expected_points") or []),
        is_followup=True,
        followup_round=next_round,
    )
    transcript = list(state.get("transcript") or [])
    transcript.append(
        {
            "kind": "followup",
            "question_index": updated_q.question_index,
            "mode": updated_q.mode,
            "topic": updated_q.topic,
            "content": updated_q.question,
            "followup_round": next_round,
        }
    )
    return {
        "current_followup_count": next_round,
        "current_question": updated_q.model_dump(mode="json"),
        "pending_followup_question": "",
        "transcript": transcript,
    }


def generate_report_node(state: InterviewWorkflowState) -> dict:
    """汇总全部轮次评估，输出综合复盘报告并结束工作流。"""
    evaluations = state.get("evaluations") or []
    existing_notes = list(state.get("degraded_notes") or [])
    budget_exhausted = int(state.get("token_used") or 0) >= int(state.get("token_budget") or 12000)

    report: InterviewFinalReport | None = None
    tokens = 0
    if evaluations and not budget_exhausted:
        prompt = (
            "你是资深技术面试官。请基于本次模拟面试的逐轮评估记录生成综合复盘报告："
            "overall_score(0~100)、summary、dimension_scores(3~5 维, 1~5 分)、"
            "highlights(优势)、weak_points(薄弱点)、question_reviews(逐题改进建议)。"
        )
        summary_lines = [
            f"第{e['question_index']}题[{e.get('topic', '')}] 深度{e['depth_score']}/清晰{e['clarity_score']}/相关{e['relevance_score']}："
            f"{e.get('brief_feedback', '')}"
            for e in evaluations
        ]
        body = "\n".join(summary_lines)
        try:
            raw = (
                without_thinking_for_simple_request(get_llm())
                .with_structured_output(InterviewFinalReport)
                .invoke([SystemMessage(content=prompt), HumanMessage(content=body)])
            )
            if raw is not None:
                report = InterviewFinalReport(
                    overall_score=max(0, min(100, int(raw.overall_score))),
                    summary=raw.summary.strip(),
                    dimension_scores=raw.dimension_scores[:6],
                    highlights=_dedupe_text(raw.highlights, 6),
                    weak_points=_dedupe_text(raw.weak_points, 8),
                    question_reviews=raw.question_reviews[:10],
                    degraded=bool(existing_notes),
                    degraded_notes=existing_notes,
                )
                tokens = _estimate_tokens(prompt + body + report.summary)
        except Exception:
            report = _build_fallback_report(state, extra_note="复盘模型调用失败，已自动汇总各轮评估生成保底报告")

    if report is None:
        note = "已达 Token 预算上限，采用规则聚合生成综合复盘报告" if budget_exhausted and evaluations else None
        report = _build_fallback_report(state, extra_note=note)

    return {
        "final_report": report.model_dump(mode="json"),
        "current_question": None,
        "status": "completed",
        "token_used": tokens,
    }


def build_interview_graph(*, checkpointer: BaseCheckpointSaver | None = None):
    """组装并编译模拟面试状态图，默认接入 PostgreSQL Checkpointer。"""
    builder = StateGraph(InterviewWorkflowState)

    builder.add_node("analyze_resume", analyze_resume_node)
    builder.add_node("analyze_jd", analyze_jd_node)
    builder.add_node("retrieve_knowledge", retrieve_knowledge_node)
    builder.add_node("generate_question", generate_question_node)
    builder.add_node("await_answer", await_answer_node)
    builder.add_node("evaluate_answer", evaluate_answer_node)
    builder.add_node("ask_followup", ask_followup_node)
    builder.add_node("generate_report", generate_report_node)

    # 并行扇出：简历分析、JD 提炼、知识库检索同时执行，全部完成后汇聚出题。
    builder.add_edge(START, "analyze_resume")
    builder.add_edge(START, "analyze_jd")
    builder.add_edge(START, "retrieve_knowledge")
    builder.add_edge(["analyze_resume", "analyze_jd", "retrieve_knowledge"], "generate_question")

    builder.add_edge("generate_question", "await_answer")
    builder.add_conditional_edges(
        "await_answer",
        route_after_await,
        {
            "evaluate_answer": "evaluate_answer",
            "generate_question": "generate_question",
            "generate_report": "generate_report",
        },
    )
    builder.add_conditional_edges(
        "evaluate_answer",
        route_after_evaluation,
        {
            "ask_followup": "ask_followup",
            "generate_question": "generate_question",
            "generate_report": "generate_report",
        },
    )
    builder.add_edge("ask_followup", "await_answer")
    builder.add_edge("generate_report", END)

    return builder.compile(checkpointer=checkpointer or PostgresInterviewCheckpointer())


@lru_cache
def get_interview_graph():
    """进程级单例：FastAPI 路由复用同一编译图与 PostgreSQL Checkpointer。"""
    return build_interview_graph()


def _extract_snapshot(state: dict) -> dict:
    final_report = state.get("final_report")
    overall_score = int(final_report["overall_score"]) if isinstance(final_report, dict) and "overall_score" in final_report else None
    return {
        "mode": state["mode"],
        "status": state.get("status", "in_progress"),
        "token_used": int(state.get("token_used") or 0),
        "current_question_index": int(state.get("question_index") or 0),
        "overall_score": overall_score,
        "final_report": final_report,
        "state_snapshot": {
            "resume_brief": state.get("resume_brief", ""),
            "jd_brief": state.get("jd_brief", ""),
            "knowledge_snippets": state.get("knowledge_snippets") or [],
            "current_question": state.get("current_question"),
            "current_followup_count": int(state.get("current_followup_count") or 0),
            "transcript": state.get("transcript") or [],
            "degraded_notes": _dedupe_text(state.get("degraded_notes") or [], 12),
        },
    }


def start_interview_workflow(
    thread_id: str,
    *,
    mode: InterviewMode,
    target_position: str,
    jd_text: str,
    resume_payload: dict | None,
    repo_payload: dict | None,
    max_questions: int,
    max_followups: int,
    token_budget: int,
    graph=None,
) -> dict:
    """启动新的模拟面试线程并执行至首个挂起提问点。"""
    active_graph = graph or get_interview_graph()
    config = {"configurable": {"thread_id": thread_id}}
    initial_state: InterviewWorkflowState = {
        "mode": mode,
        "target_position": target_position.strip(),
        "jd_text": jd_text.strip(),
        "resume_payload": resume_payload,
        "repo_payload": repo_payload,
        "max_questions": max_questions,
        "max_followups": max_followups,
        "token_budget": token_budget,
        "resume_brief": "",
        "jd_brief": "",
        "knowledge_snippets": [],
        "token_used": 0,
        "degraded_notes": [],
        "question_index": 0,
        "current_followup_count": 0,
        "current_question": None,
        "pending_followup_question": "",
        "transcript": [],
        "evaluations": [],
        "asked_topics": [],
        "last_user_action": "answer",
        "last_user_answer": "",
        "routing_decision": "",
        "final_report": None,
        "status": "in_progress",
    }
    result = active_graph.invoke(initial_state, config)
    return _extract_snapshot(result)


def resume_interview_workflow(thread_id: str, payload: dict, *, graph=None) -> dict:
    """从 PostgreSQL Checkpoint 恢复指定面试线程并推进到下一挂起点或终局报告。"""
    active_graph = graph or get_interview_graph()
    config = {"configurable": {"thread_id": thread_id}}
    result = active_graph.invoke(Command(resume=payload), config)
    return _extract_snapshot(result)
