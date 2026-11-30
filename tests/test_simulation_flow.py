"""步骤 20 模拟聊天练习的行为测试（离线；API 层内存桩，存档层本机 PG schema）。

覆盖 REQ-06 的关键规则：
- 预设场景与自定义场景的开始流程（配置提案 -> 程序归一 -> 存档事件）；
- 信息不足 -> 程序场景菜单；配置提案故障 -> 预设关键字兜底；
- 沉浸模式角色内继续、教练模式暂停建议；沉浸模式求建议被程序引导切换；
- 模式切换事件、进行中换场景被程序拒绝；
- 结束练习 -> 场景化复盘（建议由程序截断、材料过少不复盘）；
- 进行中动作判定是程序关键词规则（性能任务 2a）：控制短语直接执行，
  普通 continue 轮不再有结构化判断调用（节点内 LLM 调用 = 1）；
- 生成故障 -> 程序兜底文案；
- 意图识别感知进行中的模拟（场景内发言不误判）；
- API 层：进行中配置注入、事件持久化、复盘读回；
- 存档层：每会话单活跃约束、结束/切换/归属校验。
"""

from datetime import datetime, timezone
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.agent import nodes
from app.agent.intent import INTENT_SIMULATION, IntentResult
from app.agent.simulation import (
    IMMERSIVE_COACH_HINT,
    RESTART_REFUSAL,
    TOO_SHORT_END,
    SimulationPlan,
    SimulationReview,
)
from app.chat import store as chat_store
from app.chat.store import StoredSimulation
from app.core import db
from app.memory import store as memory_store


def _cfg(thread: str) -> dict:
    return {"configurable": {"thread_id": thread}}


def _simulation_intent() -> dict:
    return {
        IntentResult: IntentResult(
            intent=INTENT_SIMULATION, confidence=0.95, reason="要求练习"
        )
    }


def _plan(**overrides) -> dict:
    base = dict(
        ready=True,
        scenario_type="初次认识女生",
        scenario="朋友聚会上想自然地聊起来",
        persona="聚会上刚认识的同学小雅，友好但还不熟",
        user_role="你自己（聚会上想认识她的男生）",
        goal="自然开启对话并延续",
        mode="immersive",
        opening_line="嘿，你也是被拉来的吧？",
    )
    base.update(overrides)
    return {SimulationPlan: SimulationPlan(**base)}


def _review(**overrides) -> dict:
    base = dict(
        goal_assessment="开场自然，达成了练习目标",
        highlights=["主动用场景破冰"],
        improvements=["追问可以更具体"],
        suggestions=["下次先自我介绍", "多用开放问题", "多余的第三条"],
    )
    base.update(overrides)
    return {SimulationReview: SimulationReview(**base)}


def _active(mode="immersive", **overrides) -> dict:
    base = dict(
        id=1,
        scenario_type="初次认识女生",
        scenario="朋友聚会上想自然地聊起来",
        persona="聚会上刚认识的同学小雅，友好但还不熟",
        user_role="你自己（聚会上想认识她的男生）",
        goal="自然开启对话并延续",
        mode=mode,
    )
    base.update(overrides)
    return base


def _event(**overrides) -> dict:
    base = dict(
        event="started",
        scenario_type="初次认识女生",
        scenario="朋友聚会上想自然地聊起来",
        persona="聚会上刚认识的同学小雅，友好但还不熟",
        user_role="你自己",
        goal="自然开启对话并延续",
        mode="immersive",
        opening_line="嘿",
    )
    base.update(overrides)
    return base


# ---------- 节点级行为：开始 ----------


def test_preset_start_renders_header_and_event(make_graph):
    graph, fake = make_graph(
        structured={**_simulation_intent(), **_plan()}
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="我想练习初次认识女生")]}, _cfg("t1")
    )

    assert result["next_action"] == "simulation_started"
    reply = result["messages"][-1].content
    assert "【模拟练习开始】" in reply
    assert "小雅" in reply and "嘿，你也是被拉来的吧？" in reply
    assert result["simulation"]["event"] == "started"
    assert result["simulation"]["scenario_type"] == "初次认识女生"
    assert result["simulation"]["mode"] == "immersive"
    assert fake.structured_calls.get(SimulationPlan, 0) == 1
    assert fake.chat_inputs == []  # 开始轮只有结构化提案，无普通生成


def test_vague_request_gets_program_menu(make_graph):
    graph, fake = make_graph(
        structured={**_simulation_intent(), **_plan(ready=False)}
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="帮我练习聊天")]}, _cfg("t1")
    )

    assert result["next_action"] == "simulation_menu"
    reply = result["messages"][-1].content
    assert "初次认识女生" in reply and "自然表达好感" in reply and "自定义" in reply
    assert "simulation" not in result
    assert fake.chat_inputs == []


def test_plan_failure_with_preset_keyword_falls_back(make_graph):
    graph, fake = make_graph(
        structured={**_simulation_intent()},
        structured_error={SimulationPlan: RuntimeError("结构化不可用")},
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="我想练习应对对方冷淡的回复")]}, _cfg("t1")
    )

    # 提案失败 -> 预设关键字兜底配置，仍可开始
    assert result["next_action"] == "simulation_started"
    assert result["simulation"]["scenario_type"] == "应对对方冷淡回复"
    assert result["simulation"]["mode"] == "immersive"


def test_custom_scenario_start(make_graph):
    graph, _ = make_graph(
        structured={
            **_simulation_intent(),
            **_plan(
                scenario_type="自定义",
                scenario="明天要找导师沟通毕设延期",
                persona="忙碌但通情理的导师",
                goal="把延期请求说清楚",
            ),
        }
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="帮我模拟和导师谈毕设延期")]}, _cfg("t1")
    )

    assert result["next_action"] == "simulation_started"
    assert result["simulation"]["scenario_type"] == "自定义"
    assert "导师" in result["messages"][-1].content


# ---------- 节点级行为：进行中 ----------


def test_continue_immersive_generates_in_character(make_graph):
    graph, fake = make_graph(
        structured={**_simulation_intent()},
        replies=[AIMessage(content="嗨，你也来参加聚会呀？")],
    )

    result = graph.invoke(
        {
            "messages": [HumanMessage(content="嗨，今天人真多")],
            "active_simulation": _active(),
        },
        _cfg("t1"),
    )

    assert result["next_action"] == "simulation_continue"
    assert result["messages"][-1].content == "嗨，你也来参加聚会呀？"
    assert "simulation" not in result
    # 角色扮演提示词包含人设
    assert "小雅" in fake.chat_inputs[-1][0].content


def test_normal_continue_round_costs_one_llm_call(make_graph):
    """普通 continue 模拟轮零结构化判断：全轮只有意图 + 角色生成（性能任务 2a）。"""
    graph, fake = make_graph(
        structured={**_simulation_intent()},
        replies=[AIMessage(content="嗨，你也来参加聚会呀？")],
    )

    result = graph.invoke(
        {
            "messages": [HumanMessage(content="嗨，今天人真多")],
            "active_simulation": _active(),
        },
        _cfg("t1"),
    )

    assert result["next_action"] == "simulation_continue"
    # 动作判定走程序关键词（未命中 -> continue），不再有结构化调用
    assert set(fake.structured_calls) == {IntentResult}
    assert len(fake.chat_inputs) == 1


@pytest.mark.parametrize("text", [
    "先别结束练习，我还想再试一轮",
    "我不想结束练习",
    "我不知道该怎么结束练习",
    "结束练习?",
    "结束练习？",
    "我们要结束练习吗",
    "她刚才说「结束练习」",
    "我们就到这家店吃饭吧",
    "就到这里喝杯咖啡吧",
    "我们能重新开始吗",
])
def test_ambiguous_control_phrases_continue_roleplay(make_graph, text):
    graph, fake = make_graph(
        structured={**_simulation_intent(), **_review()},
        replies=[AIMessage(content="角色内回复。")],
    )
    result = graph.invoke(
        {
            "messages": [
                HumanMessage(content="嗨，你也来参加聚会呀？"),
                AIMessage(content="对，我刚到。"),
                HumanMessage(content="我也是。"),
                AIMessage(content="你认识主办人吗？"),
                HumanMessage(content=text),
            ],
            "active_simulation": _active(),
        },
        _cfg("ambiguous-control"),
    )

    assert result["next_action"] == "simulation_continue"
    assert "simulation" not in result
    assert result["messages"][-1].content == "角色内回复。"
    assert fake.structured_calls == {IntentResult: 1}
    assert len(fake.chat_inputs) == 1


@pytest.mark.parametrize("text", [
    # 长句中结束词未落在句尾 -> 不判定结束（二次加固的句尾校验）
    "我还没准备好结束练习，再给我一点时间",
    "结束练习这件事我们下次再聊",
    "结束练习，顺便确认下明天的安排",
    # 非结束指令的否定防护：可恢复动作也不该被否定句误触发
    "先别切换教练，我想再沉浸一会儿",
    "不用换新场景，这个就可以",
    "别暂停，我还没说完",
])
def test_end_position_guard_and_command_negation_continue_roleplay(make_graph, text):
    graph, fake = make_graph(
        structured={**_simulation_intent(), **_review()},
        replies=[AIMessage(content="角色内回复。")],
    )
    result = graph.invoke(
        {
            "messages": [
                HumanMessage(content="嗨，你也来参加聚会呀？"),
                AIMessage(content="对，我刚到。"),
                HumanMessage(content="我也是。"),
                AIMessage(content="你认识主办人吗？"),
                HumanMessage(content=text),
            ],
            "active_simulation": _active(),
        },
        _cfg("guard-control"),
    )

    assert result["next_action"] == "simulation_continue"
    assert "simulation" not in result
    assert fake.structured_calls == {IntentResult: 1}


@pytest.mark.parametrize("text", [
    # 长句但结束词落在句尾 -> 正常判定结束
    "今天状态不错，练得很开心，就练到这",
    # 短句允许结束词后带补充语
    "不练了，先休息",
])
def test_tail_and_short_end_commands_still_archive(make_graph, text):
    graph, _ = make_graph(
        structured={**_simulation_intent()}
    )
    result = graph.invoke(
        {
            "messages": [
                HumanMessage(content="开始练习"),
                AIMessage(content="好"),
                HumanMessage(content=text),
            ],
            "active_simulation": _active(),
        },
        _cfg("tail-end"),
    )

    # 材料过少 -> 结束但不复盘；next_action 证明 end 动作已触发
    assert result["next_action"] == "simulation_finished"
    assert result["simulation"] == {"event": "finished", "review": None}


def test_coach_advice_in_coach_mode(make_graph):
    graph, _ = make_graph(
        structured={**_simulation_intent()},
        replies=[AIMessage(content="可以把问题抛回给她，比如问她怎么认识主办人的。")],
    )

    result = graph.invoke(
        {
            "messages": [HumanMessage(content="暂停，这句话怎么回？")],
            "active_simulation": _active(mode="coach"),
        },
        _cfg("t1"),
    )

    assert result["next_action"] == "simulation_coach"
    assert result["messages"][-1].content.startswith("【暂停 · 教练建议】")


def test_coach_advice_in_immersive_prompts_switch(make_graph):
    graph, fake = make_graph(
        structured={**_simulation_intent()}
    )

    result = graph.invoke(
        {
            "messages": [HumanMessage(content="等等，我该怎么回？")],
            "active_simulation": _active(mode="immersive"),
        },
        _cfg("t1"),
    )

    # 沉浸模式不跳出角色：程序引导切换，不做建议生成
    assert result["next_action"] == "simulation_switch_hint"
    assert result["messages"][-1].content == IMMERSIVE_COACH_HINT
    assert fake.chat_inputs == []
    assert set(fake.structured_calls) == {IntentResult}


def test_switch_mode_emits_event(make_graph):
    graph, fake = make_graph(
        structured={**_simulation_intent()}
    )

    result = graph.invoke(
        {
            "messages": [HumanMessage(content="切换教练")],
            "active_simulation": _active(mode="immersive"),
        },
        _cfg("t1"),
    )

    assert result["next_action"] == "simulation_mode_switched"
    # 控制短语由程序关键词判定，无结构化调用、无生成调用
    assert result["simulation"] == {"event": "mode_switched", "mode": "coach"}
    assert "教练模式" in result["messages"][-1].content
    assert fake.chat_inputs == []
    assert set(fake.structured_calls) == {IntentResult}


@pytest.mark.parametrize("text", ["我想换个场景练习", "我想换新场景练习", "重新开始吧", "，重新开始一个场景。"])
def test_new_scenario_refused_while_active(make_graph, text):
    graph, fake = make_graph(
        structured={**_simulation_intent()}
    )

    result = graph.invoke(
        {
            "messages": [HumanMessage(content=text)],
            "active_simulation": _active(),
        },
        _cfg("t1"),
    )

    assert result["next_action"] == "simulation_restart_refused"
    assert "结束练习" in result["messages"][-1].content
    assert result["messages"][-1].content == RESTART_REFUSAL
    assert fake.structured_calls == {IntentResult: 1}
    assert fake.chat_inputs == []


def test_end_generates_scenario_review(make_graph):
    graph, fake = make_graph(
        structured={**_simulation_intent(), **_review()}
    )

    result = graph.invoke(
        {
            "messages": [
                HumanMessage(content="嘿，你也是被拉来的吧？怎么称呼？"),
                AIMessage(content="我叫小雅，你呢？"),
                HumanMessage(content="我叫阿磊。你是小雅吧，主办人是我同学"),
                AIMessage(content="原来如此，那你认识乐队那几个人吗？"),
                HumanMessage(content="结束练习"),
            ],
            "active_simulation": _active(),
        },
        _cfg("t1"),
    )

    assert result["next_action"] == "simulation_finished"
    reply = result["messages"][-1].content
    assert "【模拟复盘】" in reply and "目标达成情况" in reply
    event = result["simulation"]
    assert event["event"] == "finished"
    # 建议由程序截断到最多 2 条（模型给了 3 条）
    assert len(event["review"]["suggestions"]) == 2


def test_simulation_review_fallback_reuses_transcript(make_graph, monkeypatch):
    build_transcript = Mock(wraps=nodes.build_simulation_transcript)
    monkeypatch.setattr(nodes, "build_simulation_transcript", build_transcript)
    graph, fake = make_graph(
        structured=_simulation_intent(),
        structured_error={SimulationReview: RuntimeError("结构化复盘不可用")},
        replies=[AIMessage(content="你先介绍了自己，也给了对方接话的机会。")],
    )

    result = graph.invoke(
        {
            "messages": [
                HumanMessage(content="开始练习"),
                AIMessage(content="你好呀"),
                HumanMessage(content="我叫小赵，你呢？"),
                AIMessage(content="我是小雅"),
                HumanMessage(content="结束练习"),
            ],
            "active_simulation": _active(),
        },
        _cfg("t1"),
    )

    assert result["next_action"] == "simulation_finished"
    assert result["simulation"]["review"]["mode"] == "degraded"
    build_transcript.assert_called_once()
    material = fake.structured_inputs[SimulationReview][0][-1].content
    assert "角色/助手: 我是小雅" in material
    assert fake.chat_inputs[0][-1].content == material


@pytest.mark.parametrize("text", ["结束练习", "不练了", "就练到这吧。", "就到这儿吧。"])
def test_end_with_short_history_skips_review(make_graph, text):
    graph, fake = make_graph(
        structured={**_simulation_intent()}
    )

    result = graph.invoke(
        {
            "messages": [
                HumanMessage(content="开始练习"),
                AIMessage(content="好"),
                HumanMessage(content=text),
            ],
            "active_simulation": _active(),
        },
        _cfg("t1"),
    )

    # 关键词命中结束动作，但实际对话过短 -> 只结束不复盘
    assert result["next_action"] == "simulation_finished"
    assert result["messages"][-1].content == TOO_SHORT_END
    assert result["simulation"] == {"event": "finished", "review": None}
    assert fake.structured_calls.get(SimulationReview, 0) == 0


def test_continue_generation_failure_degrades_to_program_copy(make_graph):
    graph, fake = make_graph(
        structured={**_simulation_intent()},
        chat_error=RuntimeError("生成服务不可用"),
    )

    result = graph.invoke(
        {
            "messages": [HumanMessage(content="今天天气不错哈")],
            "active_simulation": _active(),
        },
        _cfg("t1"),
    )

    # 角色生成不可用 -> 程序兜底文案，用户仍得到回复，图不崩
    assert result["next_action"] == "simulation_continue"
    assert result["messages"][-1].content == "（刚才信号断了一下，把刚才那句再说一次试试？）"
    assert len(fake.chat_inputs) == 1


def test_intent_prompt_aware_of_active_simulation(make_graph):
    graph, fake = make_graph(
        structured={
            IntentResult: IntentResult(intent=INTENT_SIMULATION, confidence=0.9, reason="场景内发言"),
        },
        replies=[AIMessage(content="嗯嗯")],
    )

    graph.invoke(
        {
            "messages": [HumanMessage(content="你是做什么工作的呀")],
            "active_simulation": _active(mode="coach"),
        },
        _cfg("t1"),
    )

    # 意图分类器收到进行中的模拟上下文（避免场景内发言被误判为普通交流）
    intent_prompt = fake.structured_inputs[IntentResult][-1][0].content
    assert "进行中的模拟练习" in intent_prompt and "小雅" in intent_prompt


# ---------- API 层（内存桩：事件持久化隔离） ----------


def _api_client(monkeypatch, *, seed_thread=None, seed_history=None):
    """与 test_analysis_flow 相同的内存会话桩，可预置会话历史。"""
    from fastapi.testclient import TestClient

    from app.api import chat as chat_api
    from app.chat.store import SessionHistory, SessionNotFound, StoredMessage
    from app.main import app

    sessions = {}

    if seed_thread is not None:
        sessions[seed_thread] = (
            "u1",
            SessionHistory(
                2, [StoredMessage(role, content) for role, content in seed_history]
            ),
        )

    def read_history(thread_id, user_id, *, limit=None):
        if thread_id not in sessions:
            return SessionHistory(revision=0, messages=[])
        owner, history = sessions[thread_id]
        if owner != user_id:
            raise SessionNotFound
        return history

    def append_turn(thread_id, user_id, expected_revision, user_message, assistant_message):
        history = read_history(thread_id, user_id)
        if history.revision != expected_revision:
            from app.chat.store import SessionChanged

            raise SessionChanged
        new_revision = history.revision + 1
        sessions[thread_id] = (
            user_id,
            SessionHistory(
                new_revision,
                [
                    *history.messages,
                    StoredMessage("user", user_message),
                    StoredMessage("assistant", assistant_message),
                ],
            ),
        )
        return new_revision

    monkeypatch.setattr(chat_api, "read_history", read_history)
    monkeypatch.setattr(chat_api, "append_turn", append_turn)
    monkeypatch.setattr(chat_api, "relevant_observations", lambda *_: [])
    monkeypatch.setattr(chat_api, "load_score_digest", lambda *_: [])
    monkeypatch.setattr(chat_api, "load_active_simulation", lambda *_: None)
    return TestClient(app), sessions


def test_start_persists_and_next_turn_injects_config(make_fake_llm, monkeypatch):
    fake = make_fake_llm(
        structured={
            IntentResult: [
                IntentResult(intent=INTENT_SIMULATION, confidence=0.95, reason="开始"),
                IntentResult(intent=INTENT_SIMULATION, confidence=0.95, reason="继续"),
            ],
            **_plan(),
        },
        replies=[AIMessage(content="嗨，我也刚到，你呢？")],
    )
    client, _ = _api_client(monkeypatch)
    stored = []
    active_holder = {"config": None}

    import app.api.chat as chat_api

    def fake_store_simulation(thread_id, user_id, revision, event):
        stored.append((thread_id, user_id, revision, event))
        return StoredSimulation(
            id=5, thread_id=thread_id, scenario_type=event["scenario_type"],
            scenario=event["scenario"], persona=event["persona"],
            user_role=event["user_role"], goal=event["goal"], mode=event["mode"],
            status="active", review=None,
            created_at=datetime.now(timezone.utc), finished_at=None,
        )

    monkeypatch.setattr(chat_api, "store_simulation", fake_store_simulation)
    monkeypatch.setattr(
        chat_api, "load_active_simulation", lambda *_: active_holder["config"]
    )

    r1 = client.post(
        "/api/chat",
        json={"message": "我想练习初次认识女生", "thread_id": "sim-1", "user_id": "u1"},
    )
    assert r1.status_code == 200
    body = r1.json()
    assert body["simulation"]["event"] == "started" and body["simulation"]["id"] == 5
    # 模拟轮正常写入会话历史（复盘材料来自会话）
    history = client.get("/api/chat/sim-1/history", params={"user_id": "u1"}).json()
    assert len(history["messages"]) == 2
    assert stored[0][0] == "sim-1" and stored[0][1] == "u1" and stored[0][2] == 1

    # 下一轮注入进行中的配置，调度判断收到角色上下文
    active_holder["config"] = _active()
    r2 = client.post(
        "/api/chat",
        json={"message": "嗨，今天人真多", "thread_id": "sim-1", "user_id": "u1"},
    )
    assert r2.status_code == 200
    assert r2.json()["simulation"] is None
    # 进行中 continue 轮只有意图 + 角色生成：动作判定是程序关键词，零结构化调用
    assert set(fake.structured_calls) == {IntentResult, SimulationPlan}
    assert len(fake.structured_inputs[IntentResult]) == 2
    assert "小雅" in fake.chat_inputs[-1][0].content


def test_finish_persists_review_and_reads_back(make_fake_llm, monkeypatch):
    make_fake_llm(
        structured={
            IntentResult: IntentResult(
                intent=INTENT_SIMULATION, confidence=0.95, reason="结束"
            ),
            **_review(),
        }
    )
    client, _ = _api_client(
        monkeypatch,
        seed_thread="sim-2",
        seed_history=[
            ("user", "嘿，怎么称呼？"),
            ("assistant", "我叫小雅，你呢？"),
            ("user", "我叫阿磊。主办人是我同学"),
            ("assistant", "原来如此，那你认识乐队那几个人吗？"),
        ],
    )
    finished_with = {}

    import app.api.chat as chat_api

    def fake_finish(thread_id, user_id, review):
        finished_with["args"] = (thread_id, user_id, review)

    monkeypatch.setattr(chat_api, "load_active_simulation", lambda *_: _active())
    monkeypatch.setattr(chat_api, "finish_simulation", fake_finish)
    monkeypatch.setattr(
        chat_api,
        "list_simulations",
        lambda *_, **page: [
            StoredSimulation(
                id=7, thread_id="sim-2", scenario_type="初次认识女生",
                scenario="聚会", persona="小雅", user_role="自己",
                goal="开启对话", mode="immersive", status="finished",
                review={"goal_assessment": "开场自然"},
                created_at=datetime.now(timezone.utc),
                finished_at=datetime.now(timezone.utc),
            )
        ],
    )

    response = client.post(
        "/api/chat",
        json={"message": "结束练习", "thread_id": "sim-2", "user_id": "u1"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["simulation"]["event"] == "finished"
    assert body["simulation"]["review"]["goal_assessment"] == "开场自然，达成了练习目标"
    assert body["next_action"] == "simulation_finished"
    thread_id, user_id, review = finished_with["args"]
    assert (thread_id, user_id) == ("sim-2", "u1")
    assert review["highlights"] == ["主动用场景破冰"]

    listed = client.get("/api/chat/sim-2/simulations", params={"user_id": "u1"}).json()
    assert listed[0]["status"] == "finished"
    assert listed[0]["review"]["goal_assessment"] == "开场自然"


def test_mode_switch_updates_active_config(make_fake_llm, monkeypatch):
    make_fake_llm(
        structured={
            IntentResult: IntentResult(
                intent=INTENT_SIMULATION, confidence=0.95, reason="切换"
            ),
        }
    )
    client, _ = _api_client(monkeypatch)
    switched_to = {}

    import app.api.chat as chat_api

    def fake_update(thread_id, mode):
        switched_to["mode"] = mode

    monkeypatch.setattr(chat_api, "load_active_simulation", lambda *_: _active(mode="immersive"))
    monkeypatch.setattr(chat_api, "update_simulation_mode", fake_update)

    response = client.post(
        "/api/chat",
        json={"message": "切换教练", "thread_id": "sim-3", "user_id": "u1"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["simulation"] == {"event": "mode_switched", "mode": "coach"}
    assert switched_to["mode"] == "coach"
    assert "教练模式" in body["reply"]


# ---------- 存档层（本机 PostgreSQL 独立 schema） ----------


@pytest.fixture
def chat_db(isolated_db, monkeypatch):
    monkeypatch.setattr(chat_store, "get_connection", isolated_db)
    monkeypatch.setattr(memory_store, "get_connection", isolated_db)
    db.init_db()
    return isolated_db


def test_simulation_store_lifecycle_and_single_active(chat_db):
    chat_store.append_turn("sim-t", "u1", 0, "问", "答")

    stored = chat_store.store_simulation("sim-t", "u1", 1, _event())
    assert stored.status == "active" and stored.review is None

    # 每个会话同一时间只允许一个进行中的练习
    with pytest.raises(chat_store.SimulationExists):
        chat_store.store_simulation("sim-t", "u1", 1, _event())

    active = chat_store.load_active_simulation("sim-t")
    assert active["mode"] == "immersive" and "小雅" in active["persona"]

    chat_store.update_simulation_mode("sim-t", "coach")
    assert chat_store.load_active_simulation("sim-t")["mode"] == "coach"

    # 归属不符的结束请求不生效
    chat_store.finish_simulation("sim-t", "intruder", None)
    assert chat_store.load_active_simulation("sim-t") is not None

    review = {"goal_assessment": "开场自然"}
    chat_store.finish_simulation("sim-t", "u1", review)
    assert chat_store.load_active_simulation("sim-t") is None

    listed = chat_store.list_simulations("sim-t", "u1")
    assert [item.id for item in listed] == [stored.id]
    assert listed[0].status == "finished" and listed[0].review == review
    assert listed[0].finished_at is not None

    with pytest.raises(chat_store.SessionNotFound):
        chat_store.list_simulations("sim-t", "intruder")
    with pytest.raises(ValueError):
        chat_store.store_simulation("sim-t", "u1", 1, {**_event(), "mode": "weird"})
    with pytest.raises(ValueError):
        chat_store.update_simulation_mode("sim-t", "weird")
    assert chat_store.list_simulations("missing", None) == []


def test_simulation_supports_anonymous_thread(chat_db):
    """匿名会话按 thread_id 归属，同样可以开始与结束模拟练习。"""
    chat_store.append_turn("sim-an", None, 0, "问", "答")  # 模拟轮正常落库，会话先存在
    chat_store.store_simulation("sim-an", None, 0, _event())
    assert chat_store.load_active_simulation("sim-an") is not None
    chat_store.finish_simulation("sim-an", None, None)
    assert chat_store.load_active_simulation("sim-an") is None
    listed = chat_store.list_simulations("sim-an", None)
    assert listed[0].status == "finished"
