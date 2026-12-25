"""验证模块 4：评分原话引用强校验（精确+模糊匹配）与幻觉证据剔除/降级。"""

from langchain_core.messages import AIMessage, HumanMessage
import pytest

from app.agent.analysis import AnalysisTurn
from app.agent.intent import INTENT_CHAT_ANALYSIS, IntentResult
from app.agent.scoring import (
    ChatScore,
    DimensionScore,
    format_score,
    generate_chat_score,
    verify_evidence_in_context,
)


def test_verify_evidence_in_context_exact_fuzzy_and_reject():
    context = "用户: 这周临时加了两轮测试，完整版本改到周五交付，周三先给你接口清单。\n助手: 这样交代很清楚。"

    # 精确匹配（忽略标点与说话人前缀）
    ok, score, kind = verify_evidence_in_context("完整版本改到周五交付，周三先给你接口清单！", context)
    assert ok is True and score == 1.0 and kind == "exact"

    # 轻微差异模糊匹配
    ok, score, kind = verify_evidence_in_context("完整版本改到周五交付周三先给接口清单", context)
    assert ok is True and score >= 0.72 and kind == "fuzzy"

    # 编造原话拒绝
    ok, score, kind = verify_evidence_in_context("我上个月已经在新加坡完成了千万级集群迁移", context)
    assert ok is False and kind == "unverified" and score < 0.72

    # 过短引用拒绝
    ok, score, kind = verify_evidence_in_context("周三", context)
    assert ok is False and kind == "missing" and score == 0.0


def test_generate_chat_score_drops_fabricated_evidence_and_renders_quote(make_fake_llm):
    transcript = "用户: 完整版本改到周五交付，周三先给你接口清单，够你开始联调吗？\n助手: 时间和交接物都很明确。"
    make_fake_llm(
        structured={
            ChatScore: ChatScore(
                scope="single",
                items=[
                    DimensionScore(
                        dimension="表达清晰度",
                        score=5,
                        quote="完整版本改到周五交付，周三先给你接口清单",
                        evidence="明确给出新交付日期与阶段交付物",
                        comment="信息完整具体",
                    ),
                    DimensionScore(
                        dimension="尊重与边界意识",
                        score=4,
                        quote="我去年主导了三个百人团队重构方案",
                        evidence="编造了并不存在于上下文的发言",
                        comment="不应通过校验",
                    ),
                ],
            )
        }
    )

    result = generate_chat_score("single", transcript=transcript, history=None)
    assert len(result.items) == 1
    assert result.items[0].dimension == "表达清晰度"
    assert result.items[0].evidence_verified is True
    assert result.dropped_unverified_count == 1
    assert result.overall == 5.0

    rendered = format_score(result)
    assert "原话引用：「完整版本改到周五交付，周三先给你接口清单」" in rendered


def test_all_fabricated_quotes_degrade_in_graph(make_graph):
    graph, _ = make_graph(
        structured={
            IntentResult: IntentResult(intent=INTENT_CHAT_ANALYSIS, confidence=0.95, reason="评分"),
            AnalysisTurn: AnalysisTurn(
                subject="talkmate_session",
                request="scoring",
                score_mode="single",
                sufficient=True,
                missing_background=[],
                clarification_question=None,
            ),
            ChatScore: ChatScore(
                scope="single",
                items=[
                    DimensionScore(
                        dimension="表达清晰度",
                        score=5,
                        quote="完全不存在于本次对话里的虚构句子",
                        evidence="虚构引用",
                        comment="必须被拦截",
                    )
                ],
            ),
        },
        replies=[AIMessage(content="点评：暂时无法生成结构化评分，建议先补充更多对话细节。")],
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="给这次聊天打个分，我刚刚说周五交付")]},
        {"configurable": {"thread_id": "t-ev-degrade"}},
    )
    assert result["next_action"] == "score_degraded"
    assert result["score"]["mode"] == "degraded"
    assert "暂时无法生成结构化评分" in result["messages"][-1].content


def test_generate_chat_score_raises_when_evidence_unverified_without_quote(make_fake_llm):
    transcript = "用户: 今天和同事确认了接口字段，明天上午十点前发出去，避免耽误后端联调。\n助手: 很好。"
    make_fake_llm(
        structured={
            ChatScore: ChatScore(
                scope="single",
                items=[
                    DimensionScore(
                        dimension="沟通分寸",
                        score=4,
                        quote="",
                        evidence="完全编造且不在原文中的描述内容",
                        comment="无引用句且证据不在上下文",
                    )
                ],
            )
        }
    )

    with pytest.raises(ValueError, match="未通过原文校验"):
        generate_chat_score("single", transcript=transcript, history=None)
