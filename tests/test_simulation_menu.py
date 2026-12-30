"""明确选择预设时，路由与配置必须对应同一份菜单，且不依赖模型。"""

import asyncio
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.agent import nodes, streaming
from app.agent.intent import INTENT_SIMULATION, IntentResult, fast_classify_intent
from app.agent.simulation import PRESET_SCENARIOS, SCENARIO_MENU, SimulationPlan


def _assert_started(result, name):
    assert result["next_action"] == "simulation_started"
    event = result["simulation"]
    assert event["event"] == "started"
    assert event["scenario_type"] == name
    assert event["persona"] == PRESET_SCENARIOS[name]["persona"]
    assert event["opening_line"].strip()
    assert result["messages"][-1].content.endswith(event["opening_line"])


def test_sync_graph_menu_choice_bypasses_unavailable_classifier(make_graph):
    graph, fake = make_graph(structured_error={IntentResult: RuntimeError("模拟分类失败")})
    result = graph.invoke(
        {"messages": [AIMessage(content=SCENARIO_MENU), HumanMessage(content="5")]},
        {"configurable": {"thread_id": "menu-choice"}},
    )
    _assert_started(result, "回应对方的情绪")
    assert not fake.structured_calls and not fake.chat_inputs


@pytest.mark.parametrize("proposal", [
    SimulationPlan(ready=False), RuntimeError("模拟配置失败"),
    SimulationPlan(scenario_type="自然表达好感", opening_line="错误场景"),
])
def test_rte_045_starts_emotion_scene_without_model(monkeypatch, proposal):
    path = Path(__file__).resolve().parents[1] / "data/eval/routes.json"
    sample = next(row for row in json.loads(path.read_text(encoding="utf-8")) if row["id"] == "RTE-045")
    roles = {"user": HumanMessage, "assistant": AIMessage}
    messages = [roles[turn["role"]](content=turn["content"]) for turn in sample["history"]]
    messages.append(HumanMessage(content=sample["user_query"]))
    plan = Mock(side_effect=[proposal])
    monkeypatch.setattr(nodes, "plan_simulation", plan)
    assert fast_classify_intent(messages).intent == sample["expected_intent"]
    result = asyncio.run(streaming.stream_simulation({"messages": messages}, Mock()))
    _assert_started(result, "回应对方的情绪")
    plan.assert_not_called()


@pytest.mark.parametrize("choice,name", [
    (choice, line.split(". ", 1)[1])
    for line in SCENARIO_MENU.splitlines()[1:7]
    for choice in line.split(". ", 1)
])
def test_all_menu_choices_use_displayed_preset(monkeypatch, choice, name):
    plan = Mock(return_value=SimulationPlan(ready=False))
    monkeypatch.setattr(nodes, "plan_simulation", plan)
    messages = [AIMessage(content=SCENARIO_MENU), HumanMessage(content=choice)]
    assert fast_classify_intent(messages).intent == INTENT_SIMULATION
    _assert_started(nodes.simulation_node({"messages": messages}), name)
    plan.assert_not_called()


@pytest.mark.parametrize("previous,choice", [
    ("你给这次表现打几分？", "5"), (SCENARIO_MENU, "0"), (SCENARIO_MENU, "7"),
])
def test_unrelated_or_out_of_range_number_does_not_start_preset(monkeypatch, previous, choice):
    plan = Mock(return_value=SimulationPlan(ready=False))
    monkeypatch.setattr(nodes, "plan_simulation", plan)
    messages = [AIMessage(content=previous), HumanMessage(content=choice)]
    assert fast_classify_intent(messages) is None
    assert nodes.simulation_node({"messages": messages})["next_action"] == "simulation_menu"


def test_active_roleplay_is_not_restarted_by_number(monkeypatch):
    active = {"scenario_type": "延续话题", "mode": "immersive"}
    messages = [AIMessage(content=SCENARIO_MENU), HumanMessage(content="5")]
    continuation = Mock(return_value="我们接着聊。")
    monkeypatch.setattr(nodes, "generate_continue", continuation)
    assert fast_classify_intent(messages, active) is None
    result = nodes.simulation_node({"active_simulation": active, "messages": messages})
    assert result["next_action"] == "simulation_continue"
    assert "simulation" not in result
    continuation.assert_called_once_with(active, messages)
