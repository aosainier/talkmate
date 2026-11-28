"""工作流节点内部的"小判断"集合（结构化输出 + 兜底，与意图识别同构）。

业务目的：
意图路由解决了"走哪条工作流"，但工作流内部还有自己的决策：
- 问题解决：仅凭现有信息能否给出具体建议？不能就先要背景（REQ-01）；
- 情绪倾诉：用户此刻需要纯共情，还是共情+轻建议？（REQ-01 不强行给方案）。

第二阶段接入 RAG 后，judge_answerability 将改造为
"先检索知识库，再基于检索结果判断"，本模块是它的占位实现（仅凭模型自身知识）。
"""

from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from app.core.llm import get_llm


class ProblemAnswerability(BaseModel):
    """判断结果：能否仅凭现有对话信息给出具体建议。"""

    answerable: bool
    clarification_question: str = ""  # answerable=False 时应给出澄清问题
    reason: str


class EmotionalSupportPlan(BaseModel):
    """判断结果：情绪倾诉场景下本次回应应采用的支持策略。"""

    support_type: Literal["pure_empathy", "empathy_plus_light_advice"]
    detected_emotion: str


_ANSWERABILITY_PROMPT = """你是沟通教练的判断模块。仅凭对话中用户已提供的背景，判断能否给出具体、有用的沟通建议。
- 能 -> answerable=true，clarification_question 留空
- 不能（缺少场景/对象/期望结果等关键信息）-> answerable=false，
  并给出一个自然、温和的澄清问题（一次只问一个）
只依据对话内容判断，不要臆测。"""

_SUPPORT_PLAN_PROMPT = """你是沟通教练的判断模块。判断情绪倾诉中的用户此刻需要的支持类型：
- pure_empathy：情绪强烈或正在宣泄（难过、愤怒、自我怀疑等），此刻只需要倾听和共情
- empathy_plus_light_advice：情绪已平缓，或话语中隐含"想知道怎么办"的求助意愿
并简要描述你识别到的情绪。只依据对话内容判断。"""


def _last_human_text(messages: list) -> str | None:
    """取最后一条人类消息的文本；没有或为空返回 None。"""
    last = next(
        (m for m in reversed(messages) if isinstance(m, HumanMessage)), None
    )
    content = getattr(last, "content", None)
    if not isinstance(content, str) or not content.strip():
        return None
    return content


def judge_answerability(messages: list) -> ProblemAnswerability | None:
    """判断信息充分性。任何失败返回 None（调用方降级为直接回答）。"""
    if _last_human_text(messages) is None:
        return None
    try:
        llm = get_llm().with_structured_output(ProblemAnswerability)
        return llm.invoke(
            [
                SystemMessage(content=_ANSWERABILITY_PROMPT),
                HumanMessage(content=_last_human_text(messages)),
            ]
        )
    except Exception:
        return None


def plan_emotional_support(messages: list) -> EmotionalSupportPlan | None:
    """判断情绪支持策略。任何失败返回 None（调用方降级为纯共情）。"""
    if _last_human_text(messages) is None:
        return None
    try:
        llm = get_llm().with_structured_output(EmotionalSupportPlan)
        return llm.invoke(
            [
                SystemMessage(content=_SUPPORT_PLAN_PROMPT),
                HumanMessage(content=_last_human_text(messages)),
            ]
        )
    except Exception:
        return None
