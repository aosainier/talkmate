"""验证模块 3.2：LangGraph 模拟面试工作流、并行分析、追问上限、预算控制与 PostgreSQL Checkpoint 断点恢复。"""

from langgraph.checkpoint.memory import MemorySaver
import pytest

from app.interview.checkpointer import PostgresInterviewCheckpointer
from app.interview.schemas import (
    AnswerEvaluation,
    InterviewDimensionScore,
    InterviewFinalReport,
    QuestionReviewItem,
)
from app.interview.workflow import (
    _GeneratedQuestionDraft,
    build_interview_graph,
    resume_interview_workflow,
    start_interview_workflow,
)
from app.main import create_app
from app.rag.store import KnowledgeSearchError, SearchHit


def _make_sample_draft(topic: str = "混合检索权衡", question: str = "为什么使用 RRF 融合？") -> _GeneratedQuestionDraft:
    return _GeneratedQuestionDraft(
        topic=topic,
        question=question,
        expected_points=["无需分数归一化", "兼顾词项精确匹配与语义召回"],
    )


def _make_sample_eval(*, needs_followup: bool = False, followup: str = "如果规模放大十倍怎么办？") -> AnswerEvaluation:
    return AnswerEvaluation(
        depth_score=3 if needs_followup else 4,
        clarity_score=4,
        relevance_score=4,
        needs_followup=needs_followup,
        followup_question=followup,
        brief_feedback="核心思路清晰，可补充边界处理细节。" if needs_followup else "回答完整且具备权衡意识。",
        strengths=["紧扣核心问题"],
        improvements=["补充异常降级与量化指标"],
        weak_topics=["容量估算"] if needs_followup else [],
    )


def _make_sample_report(score: int = 84) -> InterviewFinalReport:
    return InterviewFinalReport(
        overall_score=score,
        summary="整体表现稳健，架构权衡表达清晰。",
        dimension_scores=[
            InterviewDimensionScore(dimension="技术深度", score=4, comment="原理准确"),
            InterviewDimensionScore(dimension="表达清晰度", score=4, comment="层次分明"),
        ],
        highlights=["能够结合真实代码仓作答"],
        weak_points=["需要补充高并发压测指标"],
        question_reviews=[
            QuestionReviewItem(
                question_index=1,
                mode="project_deep_dive",
                topic="混合检索权衡",
                question="为什么使用 RRF 融合？",
                score=4,
                strengths=["思路清晰"],
                improvements=["补充性能基准"],
                reference_points=["k=60 平滑排名"],
            )
        ],
    )


def test_parallel_analysis_fanout_and_mode_switch(make_fake_llm, monkeypatch):
    fake = make_fake_llm(
        reply="已提炼的关键摘要内容",
        structured={
            _GeneratedQuestionDraft: [
                _make_sample_draft("RAG 混合检索", "为什么选择 pgvector + BM25？"),
                _make_sample_draft("MVCC 原理", "请解释 PostgreSQL MVCC 的快照隔离机制。"),
            ],
        },
    )
    search_calls = []

    def fake_search(query: str, top_k: int = 3):
        search_calls.append((query, top_k))
        return [SearchHit("doc-1", "项目深挖指南", "面试沟通", 0, "先陈述业务约束。", 0.88)]

    monkeypatch.setattr("app.interview.workflow.search_knowledge", fake_search)
    graph = build_interview_graph(checkpointer=MemorySaver())

    started = start_interview_workflow(
        "t-parallel",
        mode="project_deep_dive",
        target_position="后端工程师",
        jd_text="负责 FastAPI 后端服务与 PostgreSQL/RAG 混合检索链路开发。",
        resume_payload={"candidate_summary": "熟悉 FastAPI 和 pgvector", "skills": ["Python", "PostgreSQL"]},
        repo_payload=None,
        max_questions=3,
        max_followups=1,
        token_budget=12000,
        graph=graph,
    )
    assert started["status"] == "in_progress"
    assert started["current_question_index"] == 1
    assert started["state_snapshot"]["resume_brief"] == "已提炼的关键摘要内容"
    assert started["state_snapshot"]["jd_brief"] == "已提炼的关键摘要内容"
    assert len(started["state_snapshot"]["knowledge_snippets"]) == 1
    assert len(search_calls) == 1
    assert fake.structured_calls[_GeneratedQuestionDraft] == 1
    assert started["token_used"] > 0

    switched = resume_interview_workflow(
        "t-parallel",
        {"action": "switch_mode", "mode": "baguwen"},
        graph=graph,
    )
    assert switched["mode"] == "baguwen"
    # 切换模式应替换当前题号，避免浪费预设总题数
    assert switched["current_question_index"] == 1
    assert switched["state_snapshot"]["current_question"]["topic"] == "MVCC 原理"


def test_knowledge_and_llm_failures_degrade_gracefully(make_fake_llm, monkeypatch):
    make_fake_llm(
        chat_error=RuntimeError("llm timeout"),
        structured_error=RuntimeError("structured parse error"),
    )

    def failing_search(query: str, top_k: int = 3):
        raise KnowledgeSearchError("pgvector offline")

    monkeypatch.setattr("app.interview.workflow.search_knowledge", failing_search)
    graph = build_interview_graph(checkpointer=MemorySaver())

    started = start_interview_workflow(
        "t-degrade",
        mode="hr_star",
        target_position="后端工程师",
        jd_text="需要跨团队协作能力与良好的问题排查复盘习惯。",
        resume_payload={"candidate_summary": "具备全栈开发经验", "skills": ["Python", "Vue 3"]},
        repo_payload=None,
        max_questions=2,
        max_followups=1,
        token_budget=12000,
        graph=graph,
    )
    assert started["status"] == "in_progress"
    assert started["state_snapshot"]["knowledge_snippets"] == []
    assert started["state_snapshot"]["current_question"]["question"]
    assert len(started["state_snapshot"]["degraded_notes"]) >= 3

    finished = resume_interview_workflow(
        "t-degrade",
        {"action": "answer", "answer": "我当时先同步风险，因为排期有冲突所以给出了两个选项。"},
        graph=graph,
    )
    assert any(item["kind"] == "evaluation" for item in finished["state_snapshot"]["transcript"])
    end_state = resume_interview_workflow("t-degrade", {"action": "finish"}, graph=graph)
    assert end_state["status"] == "completed"
    assert end_state["final_report"]["degraded"] is True
    assert end_state["final_report"]["degraded_notes"]


def test_followup_limit_and_next_question_guardrail(make_fake_llm, monkeypatch):
    make_fake_llm(
        reply="摘要",
        structured={
            _GeneratedQuestionDraft: [
                _make_sample_draft("题一", "第一题问题"),
                _make_sample_draft("题二", "第二题问题"),
            ],
            AnswerEvaluation: [
                _make_sample_eval(needs_followup=True, followup="追问一"),
                _make_sample_eval(needs_followup=True, followup="不应触发的追问二"),
            ],
        },
    )
    monkeypatch.setattr("app.interview.workflow.search_knowledge", lambda q, top_k=3: [])
    graph = build_interview_graph(checkpointer=MemorySaver())

    start_interview_workflow(
        "t-followup",
        mode="project_deep_dive",
        target_position="后端工程师",
        jd_text="负责后端架构设计、性能优化与稳定性保障工作。",
        resume_payload=None,
        repo_payload=None,
        max_questions=2,
        max_followups=1,
        token_budget=12000,
        graph=graph,
    )

    after_first = resume_interview_workflow(
        "t-followup", {"action": "answer", "answer": "回答一"}, graph=graph
    )
    assert after_first["current_question_index"] == 1
    assert after_first["state_snapshot"]["current_followup_count"] == 1
    assert after_first["state_snapshot"]["current_question"]["is_followup"] is True
    assert after_first["state_snapshot"]["current_question"]["question"] == "追问一"

    # 第二次即使模型仍要求追问，程序闸门也必须强制进入下一题
    after_second = resume_interview_workflow(
        "t-followup", {"action": "answer", "answer": "回答追问一"}, graph=graph
    )
    assert after_second["current_question_index"] == 2
    assert after_second["state_snapshot"]["current_followup_count"] == 0
    assert after_second["state_snapshot"]["current_question"]["question"] == "第二题问题"
    last_eval = [t for t in after_second["state_snapshot"]["transcript"] if t["kind"] == "evaluation"][-1]
    assert last_eval["route_decision"] == "next_question"
    assert "追问次数已达上限" in last_eval["route_reason"]


def test_token_budget_guardrail_finishes_interview(make_fake_llm, monkeypatch):
    make_fake_llm(
        reply="非常详细的摘要内容" * 10,
        structured={
            _GeneratedQuestionDraft: _make_sample_draft("题一", "请详细解释分布式事务与一致性权衡。"),
            AnswerEvaluation: _make_sample_eval(needs_followup=True, followup="继续追问"),
            InterviewFinalReport: _make_sample_report(81),
        },
    )
    monkeypatch.setattr("app.interview.workflow.search_knowledge", lambda q, top_k=3: [])
    graph = build_interview_graph(checkpointer=MemorySaver())

    started = start_interview_workflow(
        "t-budget",
        mode="project_deep_dive",
        target_position="后端工程师",
        jd_text="负责后端核心交易服务设计与高可用治理。" * 5,
        resume_payload={"candidate_summary": "后端经验丰富" * 10},
        repo_payload=None,
        max_questions=5,
        max_followups=2,
        token_budget=400,
        graph=graph,
    )
    assert started["token_used"] >= 200

    after = resume_interview_workflow(
        "t-budget", {"action": "answer", "answer": "我使用本地消息表加幂等键确保最终一致。"}, graph=graph
    )
    assert after["status"] == "completed"
    assert after["final_report"] is not None
    last_eval = [t for t in after["state_snapshot"]["transcript"] if t["kind"] == "evaluation"][-1]
    assert last_eval["route_decision"] == "finish_report"
    assert "Token 预算上限" in last_eval["route_reason"]


def test_postgres_checkpoint_persists_across_graph_recreation(chat_db, make_fake_llm, monkeypatch):
    make_fake_llm(
        reply="核心考察摘要",
        structured={
            _GeneratedQuestionDraft: _make_sample_draft("连接池设计", "为什么要使用连接池复用而不是短连接？"),
            AnswerEvaluation: _make_sample_eval(needs_followup=False),
            InterviewFinalReport: _make_sample_report(89),
        },
    )
    monkeypatch.setattr("app.interview.workflow.search_knowledge", lambda q, top_k=3: [])

    # 图实例 1：启动面试并停在第一题等待回答（interrupt 写入 PostgreSQL）
    graph_one = build_interview_graph(checkpointer=PostgresInterviewCheckpointer())
    started = start_interview_workflow(
        "t-pg-recover",
        mode="project_deep_dive",
        target_position="后端工程师",
        jd_text="负责 FastAPI 与 PostgreSQL 核心链路开发。",
        resume_payload={"candidate_summary": "熟悉 PostgreSQL 连接池"},
        repo_payload=None,
        max_questions=1,
        max_followups=1,
        token_budget=12000,
        graph=graph_one,
    )
    assert started["status"] == "in_progress"
    with chat_db() as conn:
        cp_count = conn.execute(
            "SELECT count(*) FROM interview_checkpoints WHERE thread_id = %s",
            ("t-pg-recover",),
        ).fetchone()[0]
    assert cp_count >= 1

    # 丢弃图实例 1，重建全新图实例 2 模拟进程重启后恢复面试
    del graph_one
    graph_two = build_interview_graph(checkpointer=PostgresInterviewCheckpointer())
    finished = resume_interview_workflow(
        "t-pg-recover",
        {"action": "answer", "answer": "连接池可以避免反复 TCP 握手与认证开销，并用作用域复用降低借还频率。"},
        graph=graph_two,
    )
    assert finished["status"] == "completed"
    assert finished["overall_score"] == 89
    assert finished["final_report"]["overall_score"] == 89


def test_interview_sessions_api_lifecycle_and_isolation(account_client, chat_db, make_fake_llm, monkeypatch):
    make_fake_llm(
        reply="简历与 JD 摘要",
        structured={
            _GeneratedQuestionDraft: [
                _make_sample_draft("题一", "请解释 SSE 流式输出的配置要点。"),
                _make_sample_draft("题二", "如何用 STAR 阐述一次延期沟通？"),
            ],
            AnswerEvaluation: _make_sample_eval(needs_followup=False),
            InterviewFinalReport: _make_sample_report(85),
        },
    )
    monkeypatch.setattr("app.interview.workflow.search_knowledge", lambda q, top_k=3: [])
    # 让单例缓存图使用测试中的隔离 DB checkpointer
    graph = build_interview_graph(checkpointer=PostgresInterviewCheckpointer())
    monkeypatch.setattr("app.interview.workflow.get_interview_graph", lambda: graph)

    app = create_app()
    with account_client(app, "alice") as alice, account_client(app, "bob") as bob:
        created = alice.post(
            "/api/interview/sessions",
            json={
                "mode": "project_deep_dive",
                "target_position": "AI 后端工程师",
                "jd_text": "负责 FastAPI SSE 接口与 LangGraph Agent 编排。",
                "max_questions": 2,
                "max_followups": 1,
                "token_budget": 12000,
            },
        )
        assert created.status_code == 201, created.text
        session_id = created.json()["id"]
        assert created.json()["status"] == "in_progress"

        assert len(alice.get("/api/interview/sessions").json()) == 1
        assert bob.get("/api/interview/sessions").json() == []
        assert bob.get(f"/api/interview/sessions/{session_id}").status_code == 404
        assert bob.post(f"/api/interview/sessions/{session_id}/answer", json={"answer": "hi"}).status_code == 404
        assert bob.delete(f"/api/interview/sessions/{session_id}").status_code == 404

        switched = alice.post(f"/api/interview/sessions/{session_id}/mode", json={"mode": "hr_star"})
        assert switched.status_code == 200
        assert switched.json()["mode"] == "hr_star"

        finished = alice.post(f"/api/interview/sessions/{session_id}/finish")
        assert finished.status_code == 200
        assert finished.json()["status"] == "completed"
        assert finished.json()["final_report"] is not None

        # 已结束的会话禁止继续作答或切换模式
        assert alice.post(f"/api/interview/sessions/{session_id}/answer", json={"answer": "more"}).status_code == 409
        assert alice.post(f"/api/interview/sessions/{session_id}/mode", json={"mode": "baguwen"}).status_code == 409

        with chat_db() as conn:
            before_cp = conn.execute("SELECT count(*) FROM interview_checkpoints").fetchone()[0]
        assert before_cp >= 1

        assert alice.delete(f"/api/interview/sessions/{session_id}").status_code == 204
        with chat_db() as conn:
            after_cp = conn.execute("SELECT count(*) FROM interview_checkpoints").fetchone()[0]
        assert after_cp == 0
