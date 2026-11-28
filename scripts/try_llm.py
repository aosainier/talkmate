"""步骤 2 验证脚本：真实调用当前供应商 LLM，验证三项能力。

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
    """意图识别结果的结构化定义。

    这就是第 4 步意图识别节点的雏形：让模型不再自由发挥输出文本，
    而是必须返回符合此结构的数据。这里先借它验证结构化输出能力。
    """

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

    # ---- 能力 3：结构化输出（第 4 步意图识别的地基） ----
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
