"""聊天结束复盘（REQ-03）的结构化生成与格式化。

业务目的：
- 用户明确表示结束聊天（意图=聊天复盘）时，生成本次会话的复盘：
  标准 5 项（总结/优点/改进点/1~2 条建议/后续关注）、深度复盘
  （表达习惯、情绪变化、交流逻辑）、仅内容总结（不做能力评价）；
- 复盘模式由模型在结构化输出中判断，但关键规则由程序强制执行（约束 #6）：
  content_only 模式下清空全部评价字段；suggestions 一律截断到最多 2 条；
  非 deep 模式清空深度分析字段；
- 结构化解析失败时降级为普通文本复盘（mode=degraded），保证用户仍得到复盘；
- 历史材料过短（不足一问一答）时不调用模型，由节点直接礼貌说明。
"""

from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.core.llm import get_llm, without_thinking_for_simple_request

ReviewMode = Literal["standard", "deep", "content_only", "degraded"]

# 至少一问一答才值得复盘；材料过长时截取最近部分，控制 token。
_MIN_REVIEW_MESSAGES = 2
_TRANSCRIPT_LIMIT = 30


class ChatReview(BaseModel):
    """一次复盘的结构化结果。"""

    mode: ReviewMode = "standard"
    focused_topic: str | None = None  # 用户指定"针对某个问题复盘"时填写
    summary: str = Field(min_length=1)
    strengths: list[str] = []
    improvements: list[str] = []
    suggestions: list[str] = []
    follow_ups: list[str] = []
    expression_habits: str | None = None  # 仅 deep：表达习惯分析
    emotion_trajectory: str | None = None  # 仅 deep：情绪变化分析
    logic_flow: str | None = None  # 仅 deep：交流逻辑分析
    # 复盘护栏：整段对话以情绪倾诉为主时为 true，API 层据此跳过自动提取 Memory。
    primarily_emotional: bool = False


_REVIEW_PROMPT = """你是 TalkMate 沟通教练的复盘模块。用户已结束一次聊天，请基于整段对话生成复盘。
先判断复盘模式：
- content_only：用户只要求总结聊了什么（如"总结一下我们聊了什么"），不做任何能力评价；
- deep：用户明确要求深度复盘（表达习惯、情绪变化、交流逻辑等分析）；
- standard：其他复盘或结束聊天的情况。
要求：
1. summary 概括本次聊天聊了什么；focused_topic 仅当用户指定了具体话题时填写，此时 summary 只围绕该话题；
2. standard/deep 模式填写：strengths（用户表现出的优点，2~3 条，引用具体行为）、
   improvements（可改进的地方，1~3 条）、suggestions（具体可操作的改善建议，1~2 条）、
   follow_ups（值得后续关注的内容，1~3 条）；
3. deep 模式额外填写 expression_habits / emotion_trajectory / logic_flow；
4. content_only 模式：strengths/improvements/suggestions/follow_ups 与三个深度字段全部留空；
5. strengths/improvements 只描述对话中的具体行为，不评价人格、情商或个人价值；
6. primarily_emotional：整段对话以情绪倾诉为主（用户主要在宣泄情绪、寻求安慰）时为 true。
语气温和自然，不刻意夸奖，不批评指责，不说教。"""

_DEGRADED_PROMPT = """用户结束了聊天并要求复盘，但结构化复盘暂时不可用。
请用一段自然的话做简要复盘：概括这次聊天聊了什么，再温和地给一条可尝试的建议。
不评价人格，不说教，长度不超过 150 字。"""


def generate_chat_review(messages: list) -> ChatReview | None:
    """生成结构化复盘；历史不足返回 None（节点直接礼貌说明，不调模型）。"""
    usable = [m for m in messages if isinstance(m, (HumanMessage, AIMessage))]
    if len(usable) < _MIN_REVIEW_MESSAGES:
        return None
    transcript = "\n".join(
        f"{'用户' if isinstance(m, HumanMessage) else '助手'}: {_content_text(m)}"
        for m in usable[-_TRANSCRIPT_LIMIT:]
    )
    try:
        result = without_thinking_for_simple_request(get_llm()).with_structured_output(ChatReview).invoke(
            [
                SystemMessage(content=_REVIEW_PROMPT),
                HumanMessage(content=transcript),
            ]
        )
    except Exception:
        return _degraded_review(transcript)
    if result is None:
        return _degraded_review(transcript)
    return _apply_program_rules(result)


def _degraded_review(transcript: str) -> ChatReview:
    """结构化复盘不可用时的文本降级：普通生成一次简要复盘。"""
    try:
        response = without_thinking_for_simple_request(get_llm()).invoke(
            [
                SystemMessage(content=_DEGRADED_PROMPT),
                HumanMessage(content=transcript),
            ]
        )
        text = response.content if isinstance(response.content, str) else str(response.content)
    except Exception:
        text = "这次复盘没能生成成功，稍后再试一次吧。"
    return ChatReview(mode="degraded", summary=text.strip() or "复盘暂时没有生成成功。")


def _apply_program_rules(review: ChatReview) -> ChatReview:
    """程序强制执行 REQ-03 的模式规则，不依赖模型自觉（约束 #6）。"""
    if review.mode == "content_only":
        # "只总结聊天内容" -> 清空全部能力评价与深度分析
        return review.model_copy(
            update={
                "strengths": [], "improvements": [], "suggestions": [], "follow_ups": [],
                "expression_habits": None, "emotion_trajectory": None, "logic_flow": None,
            }
        )
    update = {"suggestions": review.suggestions[:2]}  # REQ-03：一到两个建议
    if review.mode != "deep":
        update.update(
            expression_habits=None, emotion_trajectory=None, logic_flow=None
        )
    return review.model_copy(update=update)


def format_review(review: ChatReview) -> str:
    """把结构化复盘渲染成面向用户的聊天文本。"""

    def bullets(items: list[str]) -> list[str]:
        return [f"- {item}" for item in items]

    lines: list[str] = ["本次聊天复盘如下：", ""]
    if review.focused_topic:
        lines += [f"（聚焦话题：{review.focused_topic}）", ""]
    lines += [f"【聊天总结】{review.summary}", ""]

    if review.mode == "content_only":
        lines += ["（按你的要求，本次只总结聊天内容，不做沟通能力评价。）"]
        return "\n".join(lines).strip()

    if review.strengths:
        lines += ["【你表现出的优点】"] + bullets(review.strengths) + [""]
    if review.improvements:
        lines += ["【可以改进的地方】"] + bullets(review.improvements) + [""]
    if review.suggestions:
        lines += ["【改善建议】"] + [
            f"{index}. {item}" for index, item in enumerate(review.suggestions, start=1)
        ] + [""]
    if review.follow_ups:
        lines += ["【值得后续关注】"] + bullets(review.follow_ups) + [""]
    if review.mode == "deep":
        for title, value in (
            ("【表达习惯】", review.expression_habits),
            ("【情绪变化】", review.emotion_trajectory),
            ("【交流逻辑】", review.logic_flow),
        ):
            if value:
                lines += [f"{title}{value}", ""]
    return "\n".join(lines).strip()


def _content_text(message) -> str:
    content = message.content
    return content if isinstance(content, str) else str(content)
