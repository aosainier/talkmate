"""意图识别（REQ-02）的schema、提示词与分类逻辑。

业务目的：
- 识别用户当前交流目的，是整张图"分流"的依据；
- 通过结构化输出约束模型返回 IntentResult，
  而不是自由发挥的文本——识别结果要喂给条件边做程序化路由，
  所以必须是可靠的结构化数据。

兜底策略（关键流程不能依赖模型永远正确）：
- 消息里没有人类发言 / 内容为空 -> 普通交流（不调模型）；
- 结构化输出抛异常（解析失败、超时等）-> 普通交流（最保守）；
- 模型返回 None -> 探索引导；
- 置信度 < 0.5 -> 探索引导（对应 REQ-01"模糊表达 -> 引导具体化"）。

性能优化：问题解决轮的“信息是否充分”判断随意图识别在同一次结构化调用中
一并输出（IntentResult.answerable），problem_check 节点零额外模型调用。
"""

from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.agent.simulation import MODE_COACH, selected_preset
from app.core.llm import get_llm, without_thinking_for_simple_request

# ---- 七种意图（REQ-02）。用中文值：与需求文档一致，模型输出更稳定 ----
INTENT_PROBLEM_SOLVING = "问题解决"
INTENT_EXPLORE_GUIDE = "探索与引导"
INTENT_EMOTIONAL = "情绪倾诉"
INTENT_NORMAL = "普通交流"
INTENT_CHAT_ANALYSIS = "聊天分析"
INTENT_CHAT_REVIEW = "聊天复盘"
INTENT_SIMULATION = "模拟练习"


class IntentResult(BaseModel):
    """意图识别的结构化结果（问题解决意图附带信息充分性）。"""

    intent: Literal[
        "问题解决", "探索与引导", "情绪倾诉", "普通交流",
        "聊天分析", "聊天复盘", "模拟练习",
    ]
    confidence: float = Field(ge=0, le=1)  # 越界值会触发校验异常 -> 走兜底
    reason: str
    # 仅 intent=问题解决 时填写：判断仅凭已有背景能否给出具体建议；
    # 其他意图为 None。None（缺省/兜底）按"信息充分"处理，降级为直接回答。
    answerable: bool | None = None
    clarification_question: str = ""  # answerable=False 时给出的澄清问题


INTENT_SYSTEM_PROMPT = """你是 TalkMate 的意图识别模块。判断用户最新一条消息的交流目的，只能从以下类别中选择：
- 问题解决：明确提出与沟通/表达相关的具体问题
- 探索与引导：想交流但表达模糊，需要引导具体化
- 情绪倾诉：宣泄情绪、寻求安慰
- 普通交流：日常闲聊
- 聊天分析：要求分析聊天记录或自己的沟通表现，或要求对自己的沟通表现评分/打分，
  或要求查看自己的成长轨迹/长期记录
- 聊天复盘：要求总结、复盘一次聊天，或明确表示结束本次聊天（如"就聊到这吧"）
- 模拟练习：要求开始模拟对话练习（预设场景或自定义背景/角色/目标）
只依据用户消息本身判断，不要臆测用户没说出的需求。
当 intent=问题解决 时，再仅凭用户已提供的背景判断信息是否充分并填写：
- 能给出具体、有用的沟通建议 -> answerable=true，clarification_question 留空；
- 缺少场景/对象/期望结果等关键信息 -> answerable=false，
  并给出一个自然、温和的澄清问题（一次只问一个）；
- 不臆测用户没说出的背景。
其他意图 answerable 填 null，clarification_question 留空。
reason 用不超过 12 字简述。"""

# 模拟练习进行中的附加判据：场景内的发言属于模拟练习，避免被误判为普通交流
_SIMULATION_ACTIVE_SUFFIX = """当前有一个进行中的模拟练习（场景：{scenario}；你扮演：{persona}；模式：{mode_label}）。
此时：
- 用户在场景内继续发言、与角色互动 => 模拟练习；
- 用户要求换新场景/重新开始 => 模拟练习（由后续节点处理）；
- 用户明确要求结束练习、暂停拿建议、切换模式 => 模拟练习；
- 用户明确要做别的事（提问沟通问题、总结整个会话、闲聊别的）=> 对应类别。"""

# 意图 -> 图节点名的映射（问题解决先进 problem_check 判断节点；
# 聊天复盘/聊天分析/模拟练习进入真实实现节点）
INTENT_TO_NODE = {
    INTENT_PROBLEM_SOLVING: "problem_check",
    INTENT_EXPLORE_GUIDE: "explore_guide",
    INTENT_EMOTIONAL: "emotional_sharing",
    INTENT_NORMAL: "normal_chat",
    INTENT_CHAT_ANALYSIS: "chat_analysis",
    INTENT_CHAT_REVIEW: "chat_review",
    INTENT_SIMULATION: "simulation",
}

# 置信度低于该值时视为"用户表达模糊"，改走引导流程
_CONFIDENCE_THRESHOLD = 0.5
_PRIOR_USER_LIMIT = 300


def _intent_messages(messages: list, active_simulation: dict | None) -> list:
    users = (m for m in reversed(messages) if isinstance(m, HumanMessage))
    last_human = next(users, None)
    content = getattr(last_human, "content", None)
    # 边界：没有人类消息或内容为空，不值得调模型
    if not isinstance(content, str) or not content.strip():
        return []

    system_prompt = INTENT_SYSTEM_PROMPT
    if active_simulation:
        mode = active_simulation.get("mode")
        system_prompt += "\n" + _SIMULATION_ACTIVE_SUFFIX.format(
            scenario=active_simulation.get("scenario", ""),
            persona=active_simulation.get("persona", ""),
            mode_label="教练模式" if mode == MODE_COACH else "沉浸模式",
        )
    else:
        # 只补充最近一条用户原话，避免把助手的推测当成已知事实。
        previous = getattr(next(users, None), "content", None)
        if isinstance(previous, str) and previous.strip():
            system_prompt += "\n只判断本轮意图。上轮原话仅用于理解指代和补充相关背景，换话题时忽略。"
            content = f"【上轮用户原话】\n{previous.strip()[:_PRIOR_USER_LIMIT]}\n\n【本轮用户原话】\n{content}"

    return [SystemMessage(content=system_prompt), HumanMessage(content=content)]


def _failed_intent() -> IntentResult:
    return IntentResult(intent=INTENT_NORMAL, confidence=1, reason="意图识别异常兜底")


def _normalize_intent(result: IntentResult | None) -> IntentResult:
    if result is None:
        return IntentResult(intent=INTENT_EXPLORE_GUIDE, confidence=1, reason="意图返回为空兜底")
    if result.confidence < _CONFIDENCE_THRESHOLD:
        # 用户自己也不确定想要什么 -> 引导具体化（REQ-01 模糊表达流程）
        return IntentResult(
            intent=INTENT_EXPLORE_GUIDE,
            confidence=result.confidence,
            reason="低置信度降级引导",
        )
    return result


_GREETING_INPUTS = frozenset({
    "你好", "您好", "嗨", "哈喽", "早上好", "下午好", "晚上好", "hi", "hello", "hey", "在吗",
})
_ACTIVE_SIMULATION_REVIEW_INPUTS = frozenset({
    "帮我复盘这次聊天", "帮我复盘", "复盘这次聊天", "总结一下这次聊天",
})
_REVIEW_INPUTS = _ACTIVE_SIMULATION_REVIEW_INPUTS | frozenset({
    "复盘一下", "总结一下我们聊了什么", "就聊到这吧",
})
_SIMULATION_START_INPUTS = frozenset({
    "我想开始模拟聊天练习",
    "我想开始模拟聊天练习，先向我介绍可以选择的场景",
    "开始模拟练习",
    "开始模拟聊天练习",
    "模拟聊天练习",
})
_ANALYSIS_INPUTS = frozenset({
    "请分析一下我的沟通表达",
    "分析一下我的沟通表达",
    "请给这次聊天做一次沟通评分",
    "给这次聊天做一次沟通评分",
    "给这次聊天打个分",
    "帮我打个分",
    "看看我的成长轨迹",
    "查看我的成长轨迹",
})
_PRESET_OPENING_PROMPT = "第一次和对方见面时，我该怎么自然开启话题"
_PRESET_REWRITE_PREFIX = "请帮我优化一段沟通表达。我想说的是"


def fast_classify_intent(
    messages: list,
    active_simulation: dict | None = None,
    *,
    analysis_prior_asked: bool = False,
) -> IntentResult | None:
    """对明确的高频指令和页面预设入口直接分流，命中时免去一次分类模型请求。"""
    if analysis_prior_asked or not messages:
        return None
    last_human = next((m for m in reversed(messages) if isinstance(m, HumanMessage)), None)
    text = getattr(last_human, "content", None)
    if not isinstance(text, str) or not text.strip():
        return None

    cleaned = text.strip()
    normalized = cleaned.lower().rstrip("!！。？?~～ ").strip()
    if not normalized:
        return None

    if active_simulation:
        if normalized in _ACTIVE_SIMULATION_REVIEW_INPUTS:
            return IntentResult(intent=INTENT_CHAT_REVIEW, confidence=1, reason="显式复盘指令")
        from app.agent.simulation import judge_turn

        if judge_turn(active_simulation, messages).action != "continue":
            return IntentResult(intent=INTENT_SIMULATION, confidence=1, reason="模拟控制指令")
        return None

    if normalized in _GREETING_INPUTS:
        return IntentResult(intent=INTENT_NORMAL, confidence=1, reason="日常问候")

    if selected_preset(messages):
        return IntentResult(intent=INTENT_SIMULATION, confidence=1, reason="选择模拟场景")

    if normalized in _REVIEW_INPUTS:
        return IntentResult(intent=INTENT_CHAT_REVIEW, confidence=1, reason="显式复盘请求")

    if normalized in _SIMULATION_START_INPUTS:
        return IntentResult(intent=INTENT_SIMULATION, confidence=1, reason="显式模拟请求")

    if normalized in _ANALYSIS_INPUTS:
        return IntentResult(intent=INTENT_CHAT_ANALYSIS, confidence=1, reason="显式分析或评分")

    if normalized == _PRESET_OPENING_PROMPT:
        return IntentResult(
            intent=INTENT_PROBLEM_SOLVING, confidence=1, reason="预设沟通问题", answerable=True,
        )

    if cleaned.startswith(_PRESET_REWRITE_PREFIX):
        rest = cleaned[len(_PRESET_REWRITE_PREFIX):].lstrip()
        if rest[:1] in {":", "："}:
            body = rest[1:].strip()
            if len(body) >= 4:
                return IntentResult(
                    intent=INTENT_PROBLEM_SOLVING, confidence=1, reason="预设表达优化", answerable=True,
                )
            if not body:
                return IntentResult(
                    intent=INTENT_PROBLEM_SOLVING,
                    confidence=1,
                    reason="缺少待优化原话",
                    answerable=False,
                    clarification_question="把你想说的那句话发给我吧，也可以顺便说说对方是谁、在什么场合说？",
                )

    return None


def classify_intent_result(
    messages: list, active_simulation: dict | None = None
) -> IntentResult:
    """完整意图判断（问题解决意图附带信息充分性），含全部兜底路径。"""
    prompts = _intent_messages(messages, active_simulation)
    if not prompts:
        return IntentResult(intent=INTENT_NORMAL, confidence=1, reason="没有人类发言")
    try:
        result = get_llm().with_structured_output(IntentResult).invoke(prompts)
    except Exception:
        return _failed_intent()
    return _normalize_intent(result)


async def classify_intent_result_async(
    messages: list, active_simulation: dict | None = None
) -> IntentResult:
    """流式请求的异步意图判断，沿用相同提示词和兜底规则。"""
    prompts = _intent_messages(messages, active_simulation)
    if not prompts:
        return IntentResult(intent=INTENT_NORMAL, confidence=1, reason="没有人类发言")
    try:
        classifier = without_thinking_for_simple_request(get_llm())
        result = await classifier.with_structured_output(IntentResult).ainvoke(prompts)
    except Exception:
        return _failed_intent()
    return _normalize_intent(result)


def classify_intent(messages: list, active_simulation: dict | None = None) -> str:
    """对最后一条人类消息做意图分类，返回意图字符串（已含兜底逻辑）。

    有进行中的模拟练习时附加判据：场景内发言仍归模拟练习，
    避免被误判为普通交流而打断扮演。
    """
    return classify_intent_result(messages, active_simulation).intent
