"""离线检查分析节点实际发出的请求及固定结果的展示，不给模型语义打分。"""

import json
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage

from app.agent.analysis import AnalysisTurn, ChatAnalysis, DimensionFinding
from app.agent.nodes import chat_analysis_node


def _state(sample_id):
    path = Path(__file__).resolve().parents[1] / "data/eval/routes.json"
    rows = json.loads(path.read_text(encoding="utf-8"))
    query = next(row["user_query"] for row in rows if row["id"] == sample_id)
    return {"messages": [HumanMessage(content=query)]}


def _check_request(messages, state, *, structured=True):
    system, material = messages
    assert isinstance(system, SystemMessage)
    assert isinstance(material, HumanMessage)
    query = state["messages"][0].content
    assert query in material.content and query not in system.content
    prompt = system.content
    required = {"说话人", "时间", "告知", "完成", "动机", "直接发送"}
    assert not {term for term in required if term not in prompt}
    if structured:
        assert "evidence" in prompt and "observation" in prompt
        assert "subjective_inferences" in prompt and ("留空" in prompt or "[]" in prompt)
        assert "improvements" in prompt


def test_analysis_keeps_suggested_wording_separate_from_evidence(make_fake_llm):
    state = _state("RTE-025")
    quote = "甲：“行，九点前如果还没出来先告诉我，我找预案。”"
    observation = "明确了未出结果时的告知节点，给切换预案留出时间。"
    suggestion = "可以这样问：“现在跑到哪一步了？如果九点前还没出结果，麻烦提前跟我说一声，我好找预案。”"
    answer = ChatAnalysis(
        subject="external_chat",
        findings=[DimensionFinding(
            dimension="表达清晰度", evidence=quote, observation=observation,
        )],
        improvements=[suggestion],
        other_party_notes="乙回复了“好”，无法据此判断完成时间。",
    )
    fake = make_fake_llm(structured={
        AnalysisTurn: AnalysisTurn(subject=answer.subject, sufficient=True, analysis=answer)
    })
    result = chat_analysis_node(state)
    assert fake.structured_calls == {AnalysisTurn: 1} and not fake.chat_inputs
    _check_request(fake.structured_inputs[AnalysisTurn][0], state)
    reply = result["messages"][-1].content
    facts, suggestions = reply.split("【可以改进的地方】")
    assert f"依据：{quote}" in facts and f"观察：{observation}" in facts and suggestion not in facts
    assert suggestion in suggestions and answer.other_party_notes in suggestions
    assert "主观推测" not in reply


def test_short_explicit_feelings_are_not_ambiguous_acknowledgements(make_fake_llm):
    state = {"messages": [HumanMessage(content=(
        "帮我分析和朋友聊天时我的回应。朋友：我很难过。我：我在听。"
    ))]}
    fake = make_fake_llm(structured={
        AnalysisTurn: AnalysisTurn(subject="external_chat", sufficient=True,
                                   analysis=ChatAnalysis(subject="external_chat"))
    })
    chat_analysis_node(state)
    request = fake.structured_inputs[AnalysisTurn][0]
    _check_request(request, state)
    prompt = request[0].content
    assert "保留明确表态" in prompt and "自述感受" in prompt
    assert "含义不明的简短应答" in prompt


def test_analysis_regeneration_preserves_shift_request(make_fake_llm):
    state = _state("RTE-028")
    fake = make_fake_llm(structured={
        AnalysisTurn: AnalysisTurn(subject="external_chat", sufficient=True),
        ChatAnalysis: ChatAnalysis(subject="external_chat"),
    })
    result = chat_analysis_node(state)
    assert result["next_action"] == "chat_analysis"
    assert fake.structured_calls == {AnalysisTurn: 1, ChatAnalysis: 1}
    assert not fake.chat_inputs
    _check_request(fake.structured_inputs[ChatAnalysis][0], state)


def test_degraded_analysis_keeps_guidance_for_roommate_chat(make_fake_llm):
    state = _state("RTE-026")
    fake = make_fake_llm(structured_error={AnalysisTurn: TimeoutError()})
    result = chat_analysis_node(state)
    assert result["next_action"] == "chat_analysis_degraded"
    assert fake.structured_calls == {AnalysisTurn: 1}
    (request,) = fake.chat_inputs
    _check_request(request, state, structured=False)
