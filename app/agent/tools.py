"""TalkMate 的工具集 —— Function Calling 的程序侧实现（REQ-10 机制地基）。

核心机制（必须理解的分工）：
- @tool 装饰器把普通 Python 函数变成 LLM 可"请求调用"的工具：
    函数名   = 工具名（模型据此选择工具）
    docstring = 工具说明（模型据此判断"什么时候该用"，所以要写给模型看）
    类型注解  = 参数 schema（模型据此填参数）
- 模型只能产出"调用请求"（工具名 + 参数），**真正的执行永远发生在 Python 侧**
  （由 LangGraph 的 ToolNode 执行），执行结果再回填给模型继续生成。
- 这条"请求 -> 程序执行 -> 结果回填"的循环，就是 Function Calling 的全部。

知识查询从本机向量库取候选并做相关性筛选，给模型返回带出处的片段。
"""

import logging
from datetime import datetime

from langchain_core.tools import tool

from app.rag.store import MIN_KNOWLEDGE_SCORE, KnowledgeSearchError, search_knowledge

logger = logging.getLogger(__name__)


@tool(response_format="content_and_artifact")
def query_communication_knowledge(topic: str) -> tuple[str, dict[str, str]]:
    """查询内置沟通知识库，返回与主题相关的沟通知识条目。

    topic 传简短中文关键词，例如：冷场、开场、接话、表达好感、情绪回应。
    若没有匹配条目，会明确告知"暂无相关条目"。
    """
    if not topic or not topic.strip():
        return "未提供主题，无法查询知识库。", {"status": "invalid"}

    cleaned = topic.strip()
    try:
        hits = [hit for hit in search_knowledge(cleaned) if hit.score >= MIN_KNOWLEDGE_SCORE]
    except KnowledgeSearchError as exc:
        logger.warning("沟通知识检索失败：%s", exc)
        return "沟通知识库暂不可用。", {"status": "unavailable"}

    if not hits:
        return f"知识库中暂无『{cleaned}』相关条目。", {"status": "miss"}
    content = "\n\n".join(f"来源：《{hit.title}》\n{hit.content}" for hit in hits)
    return content, {"status": "hit"}


@tool
def get_current_time() -> str:
    """获取当前的日期、时间和星期几。"""
    now = datetime.now()
    weekdays = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]
    return f"现在是 {now:%Y-%m-%d %H:%M}，{weekdays[now.weekday()]}。"


# 问题解决工作流可用的工具集合（bind_tools 时传入）
PS_TOOLS = [query_communication_knowledge, get_current_time]
