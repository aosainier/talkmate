"""结合多轮对话历史对检索查询做指代消解与省略补全（Query Rewrite）。"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.core.llm import get_llm, without_thinking_for_simple_request

logger = logging.getLogger(__name__)

_MAX_REWRITE_LEN = 120
_HISTORY_WINDOW = 6
_PRONOUN_OR_ELLIPSIS = re.compile(
    r"(他|她|它|对方|那个人|这个人|这件事|这个事|那件事|那个事|这种情况|那种情况|"
    r"刚才|上面|前面|上次|第一种|第二种|第一个|第二个|换一种|如果换|那如果|要是他|要是对方|"
    r"怎么回|怎么接|怎么说|怎么办|这样说|那样说)"
)


class QueryRewriteResult(BaseModel):
    """结构化改写结果：补全指代与场景主体后的独立检索查询。"""

    rewritten_query: str = Field(
        min_length=1,
        max_length=_MAX_REWRITE_LEN,
        description="消解指代、补全场景与对象后的简洁中文检索短语，不含隐私人名与换行",
    )


_REWRITE_SYSTEM_PROMPT = """你是沟通知识库的查询改写模块（Query Rewrite）。
结合最近几轮对话上下文，将当前检索词或用户追问中的代词（如“他”“这个事”“这种情况”“刚才说的方案”）和省略的场景对象补全为一条独立、完整、适合向量与关键词混合检索的中文查询短语。
规则：
1) 只依据已有对话补充真实出现过的沟通场景、关系对象与核心诉求，绝不编造未提及的背景；
2) 去除具体人名、联系方式或长段聊天原文，控制在 6～40 个字以内，单行输出；
3) 若当前查询本身已经语义完整、无指代缺失，直接原样保留核心检索词。"""


def _extract_prior_dialogue(messages: Sequence[BaseMessage] | None) -> tuple[list[tuple[str, str]], str]:
    """从图消息序列中提取本轮之前的历史问答对，以及本轮用户的原始提问。"""
    if not messages:
        return [], ""

    # 找到本轮最后一条 HumanMessage 的位置，其前面的 Human/AI 消息才算历史上下文。
    last_human_idx = -1
    current_question = ""
    for idx in range(len(messages) - 1, -1, -1):
        msg = messages[idx]
        if isinstance(msg, HumanMessage):
            last_human_idx = idx
            content = msg.content
            current_question = content if isinstance(content, str) else str(content)
            break

    if last_human_idx <= 0:
        return [], current_question.strip()

    prior: list[tuple[str, str]] = []
    for msg in messages[:last_human_idx]:
        if isinstance(msg, HumanMessage):
            text = msg.content if isinstance(msg.content, str) else str(msg.content)
            if text.strip():
                prior.append(("用户", text.strip()[:300]))
        elif isinstance(msg, AIMessage) and not getattr(msg, "tool_calls", None):
            text = msg.content if isinstance(msg.content, str) else str(msg.content)
            if text.strip():
                prior.append(("教练", text.strip()[:300]))

    return prior[-_HISTORY_WINDOW:], current_question.strip()


def needs_query_rewrite(
    query: str,
    prior_turns: Sequence[tuple[str, str]],
    current_question: str = "",
) -> bool:
    """程序前置闸门：单轮对话无历史时不触发改写，保证首轮对话零额外模型调用。"""
    if not prior_turns:
        return False
    cleaned = query.strip()
    if not cleaned:
        return False
    # 工具传入的 topic 过短、或当前提问/检索词存在明显指代与追问省略时触发改写。
    if len(cleaned) <= 6:
        return True
    if _PRONOUN_OR_ELLIPSIS.search(cleaned):
        return True
    if current_question and _PRONOUN_OR_ELLIPSIS.search(current_question):
        return True
    return False


def _sanitize_rewritten(candidate: str | None, fallback: str) -> str:
    if not candidate:
        return fallback
    single_line = " ".join(candidate.split()).strip()
    if not single_line or not single_line.isprintable():
        return fallback
    return single_line[:_MAX_REWRITE_LEN]


def rewrite_query(
    query: str,
    messages: Sequence[BaseMessage] | None = None,
    *,
    force: bool = False,
) -> str:
    """结合多轮对话历史补全指代；不满足触发条件或模型异常时安全回退原查询。"""
    cleaned = " ".join((query or "").split()).strip()
    if not cleaned:
        return ""
    if not get_settings().rag_query_rewrite_enabled and not force:
        return cleaned

    prior_turns, current_question = _extract_prior_dialogue(messages)
    if not force and not needs_query_rewrite(cleaned, prior_turns, current_question):
        return cleaned
    if not prior_turns:
        return cleaned

    history_block = "\n".join(f"{role}：{text}" for role, text in prior_turns)
    user_payload = f"【历史对话】\n{history_block}\n\n"
    if current_question and current_question != cleaned:
        user_payload += f"【本轮用户原话】\n{current_question[:400]}\n\n"
    user_payload += f"【待改写检索词】\n{cleaned}"

    try:
        model = without_thinking_for_simple_request(get_llm())
        result = model.with_structured_output(QueryRewriteResult).invoke(
            [
                SystemMessage(content=_REWRITE_SYSTEM_PROMPT),
                HumanMessage(content=user_payload),
            ]
        )
    except Exception as exc:
        logger.warning("Query Rewrite 调用失败，回退原始检索词", extra={"error_type": type(exc).__name__})
        return cleaned

    if result is None or not isinstance(getattr(result, "rewritten_query", None), str):
        return cleaned
    return _sanitize_rewritten(result.rewritten_query, cleaned)
