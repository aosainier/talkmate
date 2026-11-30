"""Agent 的状态（State）定义。

业务目的：
- State 是 LangGraph 的"数据总线"：流程中所有节点共享、读写的数据结构。
- TalkMate 第一版的核心状态就是对话消息列表 messages，
  后续阶段会在此基础上扩展字段（意图、检索结果、复盘内容等）。

关键机制 —— Annotated + add_messages（reducer，合并规则）：
- 节点返回的是"增量"（本次新增的消息），而不是完整历史；
- LangGraph 收到节点返回后，用 reducer 决定怎么合并进 State；
- add_messages 的规则：新消息按顺序追加，id 相同的消息则原地替换。
- 好处：节点代码永远只写"我要新增什么"，不用手动维护完整历史，
  也不怕并发节点互相覆盖（这个优势到多节点流程会明显体现）。
"""

from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class ChatState(TypedDict):
    """单轮聊天的状态。

    两种字段的合并规则对比（LangGraph 的关键机制）：
    - messages 带 add_messages reducer：节点返回增量 -> 追加合并；
    - intent 不带 reducer：节点返回什么 -> 直接覆盖旧值（last write wins）。
    意图每轮重新识别，覆盖正是我们想要的行为。
    """

    messages: Annotated[list[AnyMessage], add_messages]
    intent: str | None
    # 意图节点写入：问题解决轮的信息充分性判断（性能任务 2b，随意图一次判出，
    # 含 answerable/clarification_question）；其他意图为 None。每轮覆盖。
    answerability: dict | None
    # 工作流节点的内部决策结果（如 "direct_answer" / "need_clarification" /
    # "emotion:pure_empathy"），用于调试追踪和后续节点参考；每轮覆盖。
    next_action: str | None
    # API 仅装入本轮主题命中的已确认观察，供回复节点参考。
    confirmed_memory: list[str]
    # 聊天复盘节点写入的结构化复盘（REQ-03），API 层据此存档并触发自动提取；每轮覆盖。
    review: dict | None
    # 沟通分析节点写入的结构化结论（REQ-04，不含外部聊天原文），API 层据此存档；每轮覆盖。
    analysis: dict | None
    # 评分节点写入的结构化评分（REQ-05），API 层据此存档；每轮覆盖。
    score: dict | None
    # API 层注入：该用户跨会话的已存档单次评分摘要（最近优先），
    # 供长期评分使用（REQ-05"足够、可比较的历史数据"）；节点不碰数据库。
    score_history: list[dict] | None
    # API 层注入：本会话进行中的模拟练习配置（REQ-06，无进行中练习时为 None）。
    # 意图识别与模拟节点据此分流；节点不碰数据库。
    active_simulation: dict | None
    # API 层注入：该用户的成长记录汇总（REQ-08，已确认 Memory/评分/模拟练习），
    # 供成长轨迹时间线纯程序渲染；节点不碰数据库。
    growth_records: list[dict] | None
    # 模拟节点写入的事件（started/mode_switched/finished + 配置或复盘），
    # API 层据此维护 simulations 表；每轮覆盖。
    simulation: dict | None
    # API 层设置：上一轮分析已追问过背景而本轮仍未补充时为 True，
    # 节点据此走"有限分析"分支（分析轮不落库，追问状态只能由 API 传递）。
    analysis_prior_asked: bool | None
    # 上一轮的外部分析材料，仅供分析节点读取，随本轮临时检查点清理。
    analysis_pending_material: str | None
