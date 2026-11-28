"""聊天接口：把 LangGraph 图暴露为 HTTP 服务（第一阶段的用户入口）。

业务目的：
- POST /api/chat     发送一条消息，拿到回复。同一 thread_id 的请求共享上下文
- GET  /api/chat/{thread_id}/history  查会话历史（前端渲染用）

接口层只做"协议转换 + 异常出口"，业务逻辑全部在图里——
这是保持 Agent 层与传输层解耦的关键：将来加 WebSocket/SSE 流式接口时，
图这一侧零改动。
"""

from fastapi import APIRouter, HTTPException
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import BaseModel, Field

from app.agent.graph import get_chat_graph

router = APIRouter(prefix="/api", tags=["chat"])


class ChatRequest(BaseModel):
    message: str = Field(
        min_length=1, max_length=4000, description="用户消息，不能为空"
    )
    thread_id: str = Field(
        min_length=1,
        max_length=128,
        description="会话ID（前端生成，如 UUID）；同一ID的多次请求共享上下文",
    )


class ChatResponse(BaseModel):
    reply: str
    thread_id: str
    intent: str | None = None  # 识别出的意图（调试/前端展示用）
    next_action: str | None = None  # 工作流内部决策（调试用）


class HistoryMessage(BaseModel):
    role: str  # "user" / "assistant"
    content: str


class HistoryResponse(BaseModel):
    thread_id: str
    messages: list[HistoryMessage]


def _as_text(content) -> str:
    """消息 content 兼容处理：正常是字符串，多模态时是分块列表。"""
    return content if isinstance(content, str) else str(content)


@router.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    """发送一条消息并获取回复。

    已知限制（第一阶段）：每次请求会串行发起多次模型调用，
    响应时间可能达数十秒；流式输出与提速优化留待后续阶段。
    """
    graph = get_chat_graph()
    config = {"configurable": {"thread_id": req.thread_id}}
    try:
        result = graph.invoke(
            {"messages": [HumanMessage(content=req.message)]}, config
        )
    except Exception as exc:
        # 统一异常出口：模型/网络错误转 502，内部细节不暴露给客户端
        raise HTTPException(
            status_code=502, detail="AI 服务暂时不可用，请稍后再试"
        ) from exc

    last = result["messages"][-1]
    return ChatResponse(
        reply=_as_text(last.content),
        thread_id=req.thread_id,
        intent=result.get("intent"),
        next_action=result.get("next_action"),
    )


@router.get("/chat/{thread_id}/history", response_model=HistoryResponse)
def history(thread_id: str) -> HistoryResponse:
    """查询某会话的对话历史（不含工具调用等中间消息）。"""
    graph = get_chat_graph()
    state = graph.get_state({"configurable": {"thread_id": thread_id}})
    values = state.values or {}

    items = []
    for m in values.get("messages", []):
        if isinstance(m, ToolMessage):
            continue  # 工具中间结果不暴露给前端
        if isinstance(m, AIMessage) and m.tool_calls:
            continue  # 请求调用工具但还没拿到结果的中间消息
        role = "assistant" if isinstance(m, AIMessage) else "user"
        items.append(HistoryMessage(role=role, content=_as_text(m.content)))
    return HistoryResponse(thread_id=thread_id, messages=items)
