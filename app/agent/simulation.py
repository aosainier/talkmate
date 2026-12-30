"""模拟聊天练习（REQ-06）：预设/自定义场景、沉浸与教练双模式、场景化复盘。

业务目的：
- 用户主动开始一次模拟练习：六个预设场景或自定义（背景/角色/目标），
  由模型提出配置提案（SimulationPlan），程序归一后经 API 层存入 simulations 表；
  节点不碰数据库——进行中的配置由 API 层注入 State.active_simulation，
  每个会话同一时间只有一个进行中的练习（库层唯一索引兜底）；
- 沉浸模式：AI 全程扮演角色、不主动打断；教练模式：用户可随时暂停拿表达建议；
  沉浸模式中求建议由程序引导切换教练模式（回复「切换教练」），模式可随时切换；
- 进行中要求换新场景由程序拒绝（先说「结束练习」），不自动覆盖旧练习；
- 结束练习时生成场景化复盘（对照练习目标、引用具体对话），存 simulations.review；
- 采用“宽 Schema 解析 + 程序白名单收紧”策略：场景类型/模式均为自由文本，
  程序按白名单归一（未知场景回落预设关键字匹配或自定义）；
- 结构化判断失败一律降级：开始失败 -> 预设关键字兜底配置或场景菜单；
  进行中动作判定由确定性关键词规则完成（纯程序规则，零额外模型调用），
  角色生成失败 -> 程序兜底文案；复盘失败 -> 简版文字复盘。
"""

import re

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.core.llm import get_llm, without_thinking_for_simple_request

# ---- 六个预设场景（REQ-06）与兜底关键字 ----
PRESET_SCENARIOS = {
    "初次认识女生": {
        "scenario": "朋友聚会上，你注意到一位刚认识的女生，想自然地聊起来。",
        "persona": "聚会上刚认识的同学小雅，态度友好但还不熟，需要靠合适的话题慢慢打开",
        "user_role": "你自己（聚会上想认识她的男生）",
        "goal": "自然开启对话，并让对话至少延续几个来回",
        "opening_line": "你好，我叫小雅。你也是第一次来参加他们的聚会吗？",
    },
    "刚加微信开启聊天": {
        "scenario": "你们刚加上微信，还没有说过几句话，你想开启一段不会尴尬的聊天。",
        "persona": "刚加上微信的女生小雨，礼貌但被动，回复简短，等你带起话题",
        "user_role": "你自己（刚加上微信的一方）",
        "goal": "开场不尬，让对方愿意接话",
        "opening_line": "嗨，我是小雨，刚通过你的好友申请。",
    },
    "应对对方冷淡回复": {
        "scenario": "聊了一阵子，对方的回复越来越短、越来越冷淡，你需要得体地继续或收尾。",
        "persona": "最近回复变冷淡的女生小琪，哦/嗯式回复，偶尔不接话",
        "user_role": "你自己（想挽回对话气氛的一方）",
        "goal": "不纠缠、不讨好，得体地应对冷淡",
        "opening_line": "嗯，最近有点忙。",
    },
    "延续话题": {
        "scenario": "你们聊到了一个双方都有兴趣的话题，你想把话题自然延续下去。",
        "persona": "聊天对象小婷，对话题有回应但不会主动展开，等你延伸",
        "user_role": "你自己（想把话题聊下去的一方）",
        "goal": "把一个话题聊深，而不是频繁换话题",
        "opening_line": "你也喜欢逛旧书店啊？我上周刚发现一家很有意思的。",
    },
    "回应对方的情绪": {
        "scenario": "聊天中对方提到今天过得很糟、情绪低落，你要接住她的情绪。",
        "persona": "今天心情不好的女生小柔，愿意倾诉但讨厌被说教",
        "user_role": "你自己（她的朋友，想安慰她）",
        "goal": "先接住情绪，不给未经请求的建议",
        "opening_line": "今天过得好糟。忙了一整天，最后还是被说做得不够好。",
    },
    "自然表达好感": {
        "scenario": "你们已经聊熟了，氛围不错，你想自然地表达一点好感，不吓到对方。",
        "persona": "和你聊得很来的女生小娜，对你印象不错但对表白式突袭敏感",
        "user_role": "你自己（想推进关系的一方）",
        "goal": "表达好感而不给对方压力",
        "opening_line": "跟你聊天总觉得时间过得好快，刚才还以为只聊了十分钟呢。",
    },
}

# 结构化判断失败时的兜底关键字（best effort，命中不了就走场景菜单）
_PRESET_ALIASES = {
    "初次认识女生": ("初次认识", "第一次认识", "聚会认识", "认识女生"),
    "刚加微信开启聊天": ("刚加微信", "加了微信", "微信开场", "新加好友"),
    "应对对方冷淡回复": ("冷淡", "爱答不理", "回复变少", "不回复"),
    "延续话题": ("延续话题", "没话题", "接不下去", "聊不下去"),
    "回应对方的情绪": ("回应情绪", "对方情绪", "安慰", "心情不好"),
    "自然表达好感": ("表达好感", "好感", "表白", "推进关系"),
}

MODE_IMMERSIVE = "immersive"
MODE_COACH = "coach"

# 至少这么多次人类/AI 消息才值得生成复盘（开始头部那一问一答不算实际练习）
_MIN_REVIEW_MESSAGES = 4
# 角色扮演与判断的上下文上限：控制 token，模拟对话取最近部分即可
_TRANSCRIPT_LIMIT = 30

# 面向用户的程序文案（确定性内容由程序控制，约束 #6；节点直接引用）
_MENU_OPTIONS = {str(i): name for i, name in enumerate(PRESET_SCENARIOS, 1)}
_MENU_HEADER = "可以练哪一段？挑一个预设场景（回复序号或名称）："
_MENU_LIST = "\n".join(f"{key}. {name}" for key, name in _MENU_OPTIONS.items())
SCENARIO_MENU = (
    f"{_MENU_HEADER}\n{_MENU_LIST}\n"
    "也可以直接描述你想要的自定义场景：背景、对方是谁、想练什么（比如"
    "「明天要找导师沟通毕设延期，我很紧张」）。"
)
_IMMERSIVE_NOTE = "我会全程扮演角色不打断；想拿建议可回复「切换教练」；说「结束练习」进入复盘"
_COACH_NOTE = "扮演中随时说「暂停」或问「这句话怎么回」可以拿建议，直接接着聊就回到练习；说「结束练习」进入复盘"
IMMERSIVE_COACH_HINT = (
    "现在是沉浸模式，我会一直保持在角色里，方便你练完整的对话节奏。"
    "想随时暂停拿表达建议的话，回复「切换教练」即可，我马上给你分析。"
)
_MODE_SWITCHED = {
    MODE_COACH: "已切换到教练模式：扮演中随时说「暂停」或问「这句话怎么回」就能拿到建议，直接接着聊就回到练习。",
    MODE_IMMERSIVE: "已切换到沉浸模式：接下来我会全程保持在角色里不打断，说「结束练习」进入复盘。",
}
RESTART_REFUSAL = (
    "当前还有一个进行中的练习。想换个场景的话，先回复「结束练习」"
    "结束它（会生成一次复盘），然后再告诉我想练什么。"
)
TOO_SHORT_END = "本次练习结束。实际对话还比较少，就先不做复盘了；想再练随时叫我。"


class SimulationPlan(BaseModel):
    """开始一次模拟练习的配置提案。字段从宽（自由文本），由程序归一。"""

    ready: bool = True  # 用户给的信息是否足够直接开始
    scenario_type: str = "自定义"  # 预设名称或"自定义"，程序按白名单归一
    scenario: str = ""
    persona: str = ""
    user_role: str = ""
    goal: str = ""
    mode: str = MODE_IMMERSIVE  # immersive / coach，程序归一
    opening_line: str = ""  # 以角色身份说的开场白


class SimulationTurn(BaseModel):
    """进行中一轮的动作判断。action 为自由文本，由程序归一。"""

    action: str = "continue"
    target_mode: str = MODE_COACH  # switch_mode 时的目标模式，程序归一


class SimulationReview(BaseModel):
    """场景化复盘（存档于 simulations.review）。"""

    goal_assessment: str = Field(min_length=1)  # 对照练习目标的表现评估
    highlights: list[str] = []
    improvements: list[str] = []
    suggestions: list[str] = []
    next_practice: str | None = None


_PLAN_PROMPT = """你是 TalkMate 沟通教练的模拟练习配置模块。用户想开始一次模拟聊天练习，
请提出配置提案。预设场景（scenario_type 直接用这些名称）：
初次认识女生 / 刚加微信开启聊天 / 应对对方冷淡回复 / 延续话题 / 回应对方的情绪 / 自然表达好感。
用户可能只回复菜单序号（1~6），按上面的顺序对应预设场景。
规则：
1. 用户点名或明确指向某个预设场景 -> ready=true，scenario_type 用该名称，
   scenario/persona/user_role/goal 参照场景意图填写具体内容；
2. 用户描述了自定义背景 -> ready=true，scenario_type=自定义，
   从描述里提取场景（scenario）、你扮演的角色（persona）、用户扮演的角色（user_role）、
   练习目标（goal）；描述太模糊（没有场景或对象）时 ready=false；
3. mode：用户明确要教练模式时为 coach，否则 immersive；
4. opening_line：以角色身份说的第一句话，自然、符合人设，不要出戏解释；
5. persona 要具体（称呼、性格、对用户的态度），让扮演有抓手。"""

_ROLEPLAY_PROMPT = """你正在与用户进行模拟聊天练习。完全代入下面的角色，像真实的聊天对象一样自然回应：
{role_card}
硬性规则：
1. 全程保持角色：不解释你在扮演、不跳出角色给建议、不主动打断；
2. 回复长度和语气像真实的微信聊天，可用少量动作或语气描写，不要长篇大论；
3. 一次最多问一个问题，保持一来一回的节奏；
4. 用户说了与场景无关的话时，以角色的身份自然把对话带回场景。"""

_COACH_PROMPT = """用户在模拟聊天练习中暂停，向你（沟通教练，不是场景里的角色）要表达建议。
{role_card}
请退出角色，给简短具体的建议：
1) 指出用户最近一句表达可以优化的 1~2 个点（引用用户原话）；
2) 给出 1~2 个可以直接照着说的替代示例句；
3) 语气温和、不说教、不指责；最后提醒用户可以直接接着练。"""

_REVIEW_PROMPT = """模拟练习已结束，你是沟通教练（退出场景角色），请根据具体场景与练习目标做针对性复盘：
1. goal_assessment：对照练习目标评估表现，必须引用对话中的具体行为或原话；
2. highlights：做得好的地方 1~3 条，每条引用具体行为或原话；
3. improvements：可以改进的地方 1~3 条，每条引用具体行为或原话；
4. suggestions：下次遇到类似情况可尝试的具体做法 1~2 条；
5. next_practice：基于本次场景的下一步练习建议（可选）。
规则：只评价可观察的表达行为，不评价人格、情商或个人价值；
语气温和自然，不刻意夸奖，不批评指责，不说教。
{role_card}"""

_DEGRADED_REVIEW_PROMPT = """模拟练习已结束，但结构化复盘暂时不可用。
请退出场景角色，用一段自然的话做简要复盘：对照练习目标概括用户的表现（引用原话），
再给一条可尝试的建议。不评价人格，长度不超过 150 字。
{role_card}"""


# ---- 开始：配置归一 ----

def _last_user_text(messages: list) -> str:
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return _content_text(message)
    return ""


def selected_preset(messages: list) -> str | None:
    """仅解析紧跟本程序菜单的选择，避免把普通数字或自定义描述当成预设。"""
    if len(messages) < 2 or not isinstance(messages[-2], AIMessage) or not isinstance(messages[-1], HumanMessage):
        return None
    menu, reply = messages[-2].content, messages[-1].content
    if not isinstance(menu, str) or not isinstance(reply, str) or not menu.startswith(f"{_MENU_HEADER}\n{_MENU_LIST}"):
        return None
    choice = reply.strip().rstrip("!！。？?~～ ").strip()
    name = _MENU_OPTIONS.get(choice, choice)
    return name if name in PRESET_SCENARIOS else None


def _match_preset(text: str) -> str | None:
    for name, aliases in _PRESET_ALIASES.items():
        if any(alias in text for alias in aliases):
            return name
    return None


def _normalize_mode(raw: str) -> str:
    return MODE_COACH if raw and ("coach" in raw.lower() or "教练" in raw) else MODE_IMMERSIVE


def build_config(plan: SimulationPlan, user_text: str) -> dict:
    """把模型提案归一成合法配置 dict（永不出错：字段缺失逐级兜底）。"""
    scenario_type = (plan.scenario_type or "").strip()
    if scenario_type not in PRESET_SCENARIOS and scenario_type != "自定义":
        scenario_type = _match_preset(user_text) or _match_preset(scenario_type) or "自定义"
    preset = PRESET_SCENARIOS.get(scenario_type, {})
    mode = _normalize_mode(plan.mode)
    return {
        "scenario_type": scenario_type,
        "scenario": plan.scenario.strip() or preset.get("scenario", "自由模拟对话场景。"),
        "persona": plan.persona.strip() or preset.get("persona", "一位普通的聊天对象"),
        "user_role": plan.user_role.strip() or preset.get("user_role", "你自己"),
        "goal": plan.goal.strip() or preset.get("goal", "把对话自然地进行下去"),
        "mode": mode,
        "opening_line": plan.opening_line.strip(),
    }


def fallback_config(user_text: str) -> dict | None:
    """结构化配置提案不可用时的程序兜底：预设关键字命中才直接开始。"""
    name = _match_preset(user_text)
    if name is None:
        return None
    preset = PRESET_SCENARIOS[name]
    return {
        "scenario_type": name,
        "scenario": preset["scenario"],
        "persona": preset["persona"],
        "user_role": preset["user_role"],
        "goal": preset["goal"],
        "mode": MODE_IMMERSIVE,
        "opening_line": "",
    }


def plan_simulation(messages: list) -> SimulationPlan:
    """让模型提出配置提案；调用失败/返回空时抛出异常，由节点走兜底。"""
    result = without_thinking_for_simple_request(get_llm()).with_structured_output(SimulationPlan).invoke(
        [
            SystemMessage(content=_PLAN_PROMPT),
            HumanMessage(content=f"用户的话：{_last_user_text(messages)}"),
        ]
    )
    if result is None:
        raise ValueError("模拟配置提案返回为空")
    return result


# ---- 进行中：动作判断 ----

# 结束会归档练习（不可恢复），判定从严：先排除否定和疑问，再从引述之外的
# 文字找指令；消息较长时还要求结束词落在句尾（后面只剩语气词/标点）。
_END_BLOCKERS = ("别", "不要", "不想", "不必", "不用", "怎么", "如何", "是否", "吗", "?", "？")
_END_KEYWORDS = ("结束练习", "不练了", "就练到这")
_QUOTED_TEXT = re.compile(r"""“[^“”]*”|‘[^‘’]*’|「[^「」]*」|『[^『』]*』|"[^"]*"|'[^']*'""")
_COMMAND_EDGES = " \t\r\n　，。！？；：、…,.!?;:"
_SHORT_END_COMMAND = re.compile(r"就到这(?:儿|里)?(?:吧|了)?")
# 消息长度超过该值时，结束词后面必须只剩语气词/标点才判定结束
_END_COMMAND_MAX_LEN = 12
_END_SOFT_TAIL = " \t\r\n　吧了哦呀呢哈啦嗯~～，。！？；：、…,.!?;:"

# 其余控制短语 -> (动作, 目标模式)。未命中时按角色内继续处理。
# 这类动作可恢复，只排除否定词；不能复用 _END_BLOCKERS——
# coach_advice 的「怎么回」本身含疑问词，会被误拦。
_ACTION_KEYWORDS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("switch_mode", MODE_COACH, ("切换教练", "切到教练", "切回教练")),
    ("switch_mode", MODE_IMMERSIVE, ("切换沉浸", "切回沉浸")),
    ("new_scenario", "", ("换个场景", "换新场景")),
    ("coach_advice", "", ("暂停", "怎么回", "怎么回复", "给我点建议", "给我一些建议", "给我个建议")),
)
_COMMAND_BLOCKERS = ("别", "不要", "不想", "不必", "不用")


def _is_end_command(text: str) -> bool:
    """只让没有否定、疑问或引述歧义的结束指令触发归档。"""
    if any(marker in text for marker in _END_BLOCKERS):
        return False
    unquoted = _QUOTED_TEXT.sub(" ", text)
    for keyword in _END_KEYWORDS:
        start = unquoted.rfind(keyword)
        if start == -1:
            continue
        tail = unquoted[start + len(keyword):].strip(_END_SOFT_TAIL)
        # 短句允许结束词出现在任意位置，长句要求它落在句尾
        return not tail or len(unquoted) <= _END_COMMAND_MAX_LEN
    return _SHORT_END_COMMAND.fullmatch(unquoted.strip(_COMMAND_EDGES)) is not None


def judge_turn(config: dict, messages: list) -> SimulationTurn:
    """进行中动作判定：纯程序关键词规则，零模型调用。

    未命中控制短语的发言按 continue 处理；目标模式与当前相同时按
    "切到另一个"处理（与原模型判断规则一致）。
    """
    text = _last_user_text(messages).strip().lower()
    if _is_end_command(text):
        return SimulationTurn(action="end", target_mode="")

    command = text.lstrip(_COMMAND_EDGES)
    if not any(marker in text for marker in _COMMAND_BLOCKERS):
        for action, target, keywords in _ACTION_KEYWORDS:
            if any(keyword in text for keyword in keywords) or (
                action == "new_scenario" and command.startswith("重新开始")
            ):
                mode = config.get("mode", MODE_IMMERSIVE)
                if target and target == mode:
                    target = MODE_COACH if mode == MODE_IMMERSIVE else MODE_IMMERSIVE
                return SimulationTurn(action=action, target_mode=target)
    return SimulationTurn(action="continue")


# ---- 生成：角色对话 / 教练建议 / 复盘 ----

def roleplay_messages(config: dict, messages: list) -> list:
    return [SystemMessage(content=_ROLEPLAY_PROMPT.format(role_card=_role_card(config))), *_recent(messages)]


def coach_messages(config: dict, messages: list) -> list:
    return [
        SystemMessage(content=_COACH_PROMPT.format(role_card=_role_card(config))),
        HumanMessage(content=f"最近对话：\n{build_simulation_transcript(messages)}"),
    ]


def generate_continue(config: dict, messages: list) -> str:
    """以角色身份回应用户；生成失败时返回程序兜底文案，图不崩。"""
    try:
        response = without_thinking_for_simple_request(get_llm()).invoke(roleplay_messages(config, messages))
        text = response.content if isinstance(response.content, str) else str(response.content)
    except Exception:
        return "（刚才信号断了一下，把刚才那句再说一次试试？）"
    return text.strip() or "（嗯？）"


def generate_coach_advice(config: dict, messages: list) -> str:
    """教练模式的暂停建议；失败时回落到一次角色内生成之外的程序文案。"""
    try:
        response = without_thinking_for_simple_request(get_llm()).invoke(coach_messages(config, messages))
        text = response.content if isinstance(response.content, str) else str(response.content)
    except Exception:
        return "这次暂停没能拿到建议，稍后再试一次；也可以直接接着练。"
    return f"【暂停 · 教练建议】\n{text.strip()}"


def generate_simulation_review(config: dict, transcript: str) -> dict:
    """生成结构化场景化复盘；失败/返回空时抛出异常，由节点走简版复盘。"""
    result = without_thinking_for_simple_request(get_llm()).with_structured_output(SimulationReview).invoke(
        [
            SystemMessage(content=_REVIEW_PROMPT.format(role_card=_role_card(config))),
            HumanMessage(content=f"本次练习的完整对话：\n{transcript}"),
        ]
    )
    if result is None:
        raise ValueError("模拟复盘返回为空")
    return result.model_copy(update={"suggestions": result.suggestions[:2]}).model_dump(mode="json")


def degraded_review(config: dict, transcript: str) -> str:
    """结构化复盘不可用时的简版文字复盘。"""
    try:
        response = without_thinking_for_simple_request(get_llm()).invoke(
            [
                SystemMessage(
                    content=_DEGRADED_REVIEW_PROMPT.format(role_card=_role_card(config))
                ),
                HumanMessage(content=f"本次练习的完整对话：\n{transcript}"),
            ]
        )
        text = response.content if isinstance(response.content, str) else str(response.content)
    except Exception:
        return "这次复盘没能生成成功，稍后再试一次吧。"
    return text.strip() or "复盘暂时没有生成成功。"


# ---- 渲染 ----

def _role_card(config: dict) -> str:
    return (
        f"场景：{config.get('scenario', '')}\n"
        f"你扮演：{config.get('persona', '')}\n"
        f"用户扮演：{config.get('user_role', '你自己')}\n"
        f"练习目标：{config.get('goal', '把对话自然地进行下去')}"
    )


def format_start(config: dict) -> str:
    mode_label = "沉浸模式" if config["mode"] == MODE_IMMERSIVE else "教练模式"
    mode_note = _IMMERSIVE_NOTE if config["mode"] == MODE_IMMERSIVE else _COACH_NOTE
    opening = config["opening_line"] or "（我先不抢话，你随时可以开口。）"
    return "\n".join(
        [
            "【模拟练习开始】",
            f"场景：{config['scenario']}",
            f"我扮演：{config['persona']}",
            f"你扮演：{config['user_role']}",
            f"练习目标：{config['goal']}",
            f"模式：{mode_label}（{mode_note}）",
            "",
            opening,
        ]
    )


def format_review_reply(review: dict) -> str:
    """把结构化复盘渲染为面向用户的聊天文本。"""
    lines = ["【模拟复盘】", "", f"【目标达成情况】{review['goal_assessment']}", ""]
    for title, key in (("【做得好的地方】", "highlights"), ("【可以改进的地方】", "improvements")):
        items = review.get(key) or []
        if items:
            lines += [title] + [f"- {item}" for item in items] + [""]
    if review.get("suggestions"):
        lines += ["【下次可以试试】"] + [
            f"{index}. {item}" for index, item in enumerate(review["suggestions"], start=1)
        ] + [""]
    if review.get("next_practice"):
        lines += [f"【下一步练习】{review['next_practice']}"]
    return "\n".join(lines).strip()


def mode_switch_reply(mode: str) -> str:
    return _MODE_SWITCHED[mode]


# ---- 上下文工具 ----

def build_simulation_transcript(messages: list) -> str:
    """将最近的练习消息渲染成教练建议和复盘的材料。"""
    return "\n".join(
        f"{'用户' if isinstance(m, HumanMessage) else '角色/助手'}: {_content_text(m)}"
        for m in _recent(messages)
    )


def _recent(messages: list) -> list:
    return [m for m in messages if isinstance(m, (HumanMessage, AIMessage))][
        -_TRANSCRIPT_LIMIT:
    ]


def _content_text(message) -> str:
    content = message.content
    return content if isinstance(content, str) else str(content)
