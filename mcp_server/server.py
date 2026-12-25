"""MCP 工具服务定义：注册只读知识检索、进程级用户绑定的个人记忆查询与幂等缺口记录工具。"""

from typing import Annotated, Literal

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, StringConstraints

from app.memory import store as memory_store
from app.rag import store as knowledge_store
from app.rag.store import record_knowledge_gap as save_knowledge_gap
from app.rag.web_search import WebSearchUnavailable, search_web


Topic = Annotated[str, StringConstraints(
    strip_whitespace=True, min_length=1, max_length=400, pattern=r"^[^\x00]+$",
)]
Utterance = Annotated[str, StringConstraints(
    strip_whitespace=True, min_length=1, max_length=4000, pattern=r"^[^\x00]+$",
)]


class KnowledgeResult(BaseModel):
    """标记知识查询是否命中，并附上超过相关性阈值的片段及来源。"""

    status: Literal["hit", "miss"]
    hits: list[knowledge_store.SearchHit]


def create_server(*, user_id: str | None = None) -> FastMCP:
    """注册工具，个人记忆只能查询受信任启动方为本进程绑定的用户。"""
    if user_id is not None and (not user_id.strip() or len(user_id) > 128 or "\x00" in user_id):
        raise ValueError("--user-id 必须是 1～128 个字符的非空用户标识。")

    server = FastMCP("TalkMate")

    @server.tool(annotations=ToolAnnotations(readOnlyHint=True))
    def query_communication_knowledge(topic: Topic) -> KnowledgeResult:
        """按简短的沟通主题查找内部知识，返回相关片段及来源。"""
        try:
            hits = [
                hit for hit in knowledge_store.search_knowledge(topic)
                if hit.score >= knowledge_store.MIN_KNOWLEDGE_SCORE
            ]
        except knowledge_store.KnowledgeSearchError as exc:
            raise ToolError("沟通知识库暂不可用。") from exc
        return KnowledgeResult(status="hit" if hits else "miss", hits=hits)

    @server.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False))
    def query_confirmed_memory(utterance: Utterance) -> list[str]:
        """用本次发言匹配进程绑定用户的已确认记忆，只返回相关观察。"""
        if user_id is None:
            raise ToolError("个人记忆查询需要在启动 MCP 服务时绑定用户。")
        try:
            return memory_store.relevant_observations(user_id, utterance)
        except memory_store.MemoryStorageUnavailable as exc:
            raise ToolError("个人记忆暂不可用。") from exc

    @server.tool(annotations=ToolAnnotations(destructiveHint=False, idempotentHint=True))
    def record_knowledge_gap(topic: Topic) -> Literal["recorded", "duplicate", "knowledge_hit", "web_hit"]:
        """核实公开沟通主题在内部库和外部搜索都无结果后记录缺口。请勿传入个人信息。"""
        topic = " ".join(topic.split())
        if query_communication_knowledge(topic).status == "hit":
            return "knowledge_hit"
        try:
            if search_web(topic, raise_unavailable=True):
                return "web_hit"
        except WebSearchUnavailable as exc:
            raise ToolError("公开资料搜索暂不可用。") from exc
        try:
            recorded = save_knowledge_gap(topic, source="web_fallback")
        except knowledge_store.KnowledgeGapStoreError as exc:
            raise ToolError("无法写入知识缺口。") from exc
        return "recorded" if recorded else "duplicate"

    return server
