"""改善建议与跟进（REQ-07）：基于历史 Memory 调整建议与反复问题的跟进策略。

业务目的：
- 建议基调（REQ-07，始终生效）：温和、自然、有依据；不刻意夸奖，不直接批评；
  用户没有坚持或没有改善时不归咎于不努力（写入问题解决提示词）；
- 依据 API 层注入的主题相关历史观察（State.confirmed_memory，REQ-08 的个人
  Memory，含沟通目标/习惯/对建议的反馈/实际尝试结果）判断当前问题是否反复
  出现；反复时按三种跟进策略调整建议。程序前置条件：只在确有历史观察时
  才做跟进判断——新用户零额外模型调用；
  * adjust      —— 更换不适合的建议：明确换一种不同类型的做法，不重复旧建议；
  * explore     —— 了解难以改变的原因：本轮只回一个温和的原因探询，把困难
                   正常化，不给成堆建议；
  * break_down  —— 拆小目标：把较大的改变拆成一个本周可完成的小练习；
- 采用“宽 Schema 解析 + 程序白名单收紧”策略：strategy 允许模型输出自由文本，
  再由程序按别名映射归一（未知值回落 standard）；
- 结构化判断失败降级为 standard（普通建议路径），图不因模型异常而崩。
"""

import json

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from app.core.llm import get_llm, without_thinking_for_simple_request

# 传给跟进判断的对话上下文上限：只看最近部分，控制 token
_TRANSCRIPT_LIMIT = 20

STRATEGY_STANDARD = "standard"
STRATEGY_ADJUST = "adjust"
STRATEGY_EXPLORE = "explore"
STRATEGY_BREAK_DOWN = "break_down"

# 策略别名表：模型可能输出中文名或同义词，程序归一到白名单（schema 从宽 + 程序收紧）
_STRATEGY_ALIASES = {
    STRATEGY_ADJUST: ("adjust", "更换", "换一种", "换方式", "调整"),
    STRATEGY_EXPLORE: ("explore", "原因", "了解", "探索"),
    STRATEGY_BREAK_DOWN: ("break", "拆", "小练习", "小目标", "小步"),
}


class FollowupPlan(BaseModel):
    """跟进策略判断：当前问题是否与历史观察反复相关，以及采用的策略。"""

    recurring: bool = False
    strategy: str = STRATEGY_STANDARD  # 自由文本，由程序归一
    related_history: str = ""  # 命中的历史观察摘要，供生成时引用


_FOLLOWUP_PROMPT = """你是 TalkMate 沟通教练的建议跟进模块。根据历史观察与用户当前的问题，判断建议策略：
- standard：新问题，或历史观察与当前问题没有明显关联；
- adjust：同一问题反复出现，且历史观察显示之前的做法没有带来改善
  -> 需要换一种不同类型的建议（strategy=adjust）；
- explore：同一问题反复出现，但材料里看不出为什么难以改变
  -> 需要先温和地了解原因（strategy=explore）；
- break_down：用户的目标较大、较笼统或较远 -> 需要拆成小的、本周可完成的练习
  （strategy=break_down）。
recurring 表示当前问题是否与历史观察中的老问题重复；related_history 摘要引用
命中的历史观察原文。只依据材料判断，不臆测。"""

# 各策略对应的生成提示词块（standard 无需附加）
_STRATEGY_INSTRUCTIONS = {
    STRATEGY_ADJUST: (
        "5) 跟进策略（换方式）：这个问题此前出现过且旧做法没有带来改善。"
        "本次必须换一种与之前不同类型的方法，并说明它与之前做法的区别；不要重复旧建议。"
    ),
    STRATEGY_EXPLORE: (
        "5) 跟进策略（了解原因）：这个问题反复出现，但还不清楚卡在哪里。"
        "本轮先温和地了解原因：只问一个关于'具体哪一步最难'的问题，"
        "把难以改变正常化（很多人都会遇到）；不指责，不归咎于不努力，本轮不堆建议。"
    ),
    STRATEGY_BREAK_DOWN: (
        "5) 跟进策略（拆小目标）：用户的目标较大较笼统。"
        "把它拆成一个具体、本周就能完成的小练习（一次只布置一个），"
        "说明为什么这个小的第一步是可行的。"
    ),
}


def plan_followup(observations: list[str], messages: list) -> FollowupPlan:
    """判断跟进策略；调用失败或返回空时抛出异常，由节点降级为 standard。"""
    result = without_thinking_for_simple_request(get_llm()).with_structured_output(FollowupPlan).invoke(
        [
            SystemMessage(content=_FOLLOWUP_PROMPT),
            HumanMessage(
                content=(
                    f"历史观察：\n{json.dumps(observations, ensure_ascii=False)}\n\n"
                    f"最近对话：\n{_transcript(messages)}"
                )
            ),
        ]
    )
    if result is None:
        raise ValueError("跟进策略判断返回为空")
    return _normalize(result)


def _normalize(plan: FollowupPlan) -> FollowupPlan:
    """程序白名单归一：strategy 只接受四种策略，未知回落 standard。"""
    text = (plan.strategy or "").strip().lower()
    strategy = STRATEGY_STANDARD
    for key, aliases in _STRATEGY_ALIASES.items():
        if any(alias in text for alias in aliases):
            strategy = key
            break
    return plan.model_copy(update={"strategy": strategy})


def strategy_instruction(strategy: str) -> str:
    """策略对应的生成提示词块；standard（或未知）返回空串。"""
    return _STRATEGY_INSTRUCTIONS.get(strategy, "")


def _transcript(messages: list) -> str:
    usable = [m for m in messages if isinstance(m, (HumanMessage, AIMessage))][
        -_TRANSCRIPT_LIMIT:
    ]
    return "\n".join(
        f"{'用户' if isinstance(m, HumanMessage) else '助手'}: {_content_text(m)}"
        for m in usable
    )


def _content_text(message) -> str:
    content = message.content
    return content if isinstance(content, str) else str(content)
