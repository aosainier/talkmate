"""LLM 连通性与能力冒烟脚本：验证普通对话、流式输出与结构化输出三项基础能力。

会产生少量真实 token 费用（DeepSeek 单次几分钱以内）。
用法（项目根目录）：
    uv run python scripts/try_llm.py
"""

import sys
from pathlib import Path

# Python 运行脚本时只把 scripts/ 加入 sys.path，找不到项目里的 app 包；
# 手动把项目根目录插到最前面，保证 `from app...` 可用。
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from typing import Literal  # noqa: E402

from pydantic import BaseModel  # noqa: E402

from app.core.llm import get_llm  # noqa: E402


class IntentResult(BaseModel):
    """用于意图识别与业务节点的 structured output 能力验证。"""

    intent: Literal["问题解决", "探索引导", "情绪倾诉", "普通交流"]
    confidence: float
    reason: str


def main() -> int:
    try:
        llm = get_llm()
    except RuntimeError as exc:
        print(f"[失败] 客户端创建被拦下：{exc}")
        return 1
    print(f"[0] 客户端创建成功 model={llm.model_name}\n")

    # ---- 能力 1：普通对话 ----
    print("== 1. 普通对话 invoke ==")
    try:
        reply = llm.invoke("用一句话说明什么是沟通中的'倾听'。")
        print(reply.content, "\n")
    except Exception as exc:
        print(f"[失败] 普通对话出错：{type(exc).__name__}: {exc}")
        return 1

    # ---- 能力 2：流式输出 ----
    print("== 2. 流式输出 stream ==")
    try:
        for chunk in llm.stream("用两句话安慰一个聊天的初学者。"):
            print(chunk.content, end="", flush=True)
        print("\n")
    except Exception as exc:
        print(f"[失败] 流式输出出错：{type(exc).__name__}: {exc}")
        return 1

    # ---- 能力 3：结构化输出（意图识别与业务节点的协议基础） ----
    print("== 3. 结构化输出 with_structured_output ==")
    test_input = "我感觉我每次跟女生说话都紧张，说出口就后悔，怎么办？"
    try:
        result = llm.with_structured_output(IntentResult).invoke(test_input)
        print(f"输入：{test_input}")
        print(f"intent={result.intent}  confidence={result.confidence}")
        print(f"reason={result.reason}\n")
    except Exception as exc:
        print(f"[失败] 结构化输出出错：{type(exc).__name__}: {exc}")
        return 1

    print("三项能力全部验证通过 ✅")
    return 0


if __name__ == "__main__":
    sys.exit(main())
