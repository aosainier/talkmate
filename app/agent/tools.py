"""TalkMate 的工具集 —— Function Calling 的程序侧实现（REQ-10 机制地基）。

核心机制（必须理解的分工）：
- @tool 装饰器把普通 Python 函数变成 LLM 可"请求调用"的工具：
    函数名   = 工具名（模型据此选择工具）
    docstring = 工具说明（模型据此判断"什么时候该用"，所以要写给模型看）
    类型注解  = 参数 schema（模型据此填参数）
- 模型只能产出"调用请求"（工具名 + 参数），**真正的执行永远发生在 Python 侧**
  （由 LangGraph 的 ToolNode 执行），执行结果再回填给模型继续生成。
- 这条"请求 -> 程序执行 -> 结果回填"的循环，就是 Function Calling 的全部。

占位说明：
query_communication_knowledge 目前检索的是内置的 5 条精选知识，
第二阶段将把它的实现替换为 pgvector 向量检索 —— 函数签名与图结构都不变，
这正是"工具是接口、实现可替换"的设计意图。
"""

from datetime import datetime
from typing import Dict

from langchain_core.tools import tool

# 极简内置知识库：第二阶段由 PostgreSQL + pgvector 的 RAG 检索替代
_KNOWLEDGE: Dict[str, str] = {
    "冷场": "冷场不是事故，是话题的自然间歇。可以用'观察+提问'接住：评论眼前共同的"
            "事物，再抛一个开放式问题（'你觉得…怎么样'），避免只能回答是/否的封闭问题。",
    "开场": "开场的第一句话只需要完成一件事：让对方容易接。用对方能延伸的开放话题开头，"
            "比如她朋友圈里的具体内容；避免'在吗'和查户口式连环提问。",
    "接话": "接话的关键是'先回应对方话里的情绪或信息，再延伸自己相关的一点点经历'，"
            "而不是急着把话题拉回自己想聊的地方。",
    "表达好感": "表达好感用'具体的欣赏'代替笼统的评价：说'你刚才那个处理方式很细心'"
               "比'你真好'更可信；进度上宁慢勿快，给对方回应的空间。",
    "情绪回应": "对方倾诉情绪时，先接情绪再谈事情：'听起来你当时挺委屈的'比"
               "'我觉得你应该…'更能让对方继续说下去。",
}


@tool
def query_communication_knowledge(topic: str) -> str:
    """查询内置沟通知识库，返回与主题相关的沟通知识条目。

    topic 传简短中文关键词，例如：冷场、开场、接话、表达好感、情绪回应。
    若没有匹配条目，会明确告知"暂无相关条目"。
    """
    if not topic or not topic.strip():
        return "未提供主题，无法查询知识库。"

    cleaned = topic.strip()
    hits = [text for key, text in _KNOWLEDGE.items() if key in cleaned or cleaned in key]

    if not hits:
        return f"知识库中暂无『{cleaned}』相关条目。"
    return "\n".join(f"- {h}" for h in hits)


@tool
def get_current_time() -> str:
    """获取当前的日期、时间和星期几。"""
    now = datetime.now()
    weekdays = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]
    return f"现在是 {now:%Y-%m-%d %H:%M}，{weekdays[now.weekday()]}。"


# 问题解决工作流可用的工具集合（bind_tools 时传入）
PS_TOOLS = [query_communication_knowledge, get_current_time]
