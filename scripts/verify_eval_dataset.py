"""离线校验 2.1 的人工标注样本，不执行模型评测。"""

import json
import sys
from collections import Counter
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.rag.loader import load_directory  # noqa: E402


DATASET_DIR = Path(__file__).resolve().parents[1] / "data" / "eval"
DATASET_FILES = ("retrieval-social.json", "retrieval-professional.json", "routes.json")
INTENTS = {"问题解决", "探索与引导", "情绪倾诉", "普通交流", "聊天分析", "聊天复盘", "模拟练习"}
TOPICS = {"business", "conflict", "emotion", "interpersonal", "interview", "workplace"}
TOOLS = {"query_communication_knowledge", "search_web_resources", "get_current_time"}
FIELDS = {
    "id", "category", "user_query", "expected_intent", "relevant_doc_ids",
    "expected_answer_points", "forbidden_content", "expected_tool_calls", "history",
}


def is_text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def check_row(row: object, doc_ids: set[str]) -> None:
    if not isinstance(row, dict) or row.keys() != FIELDS:
        raise ValueError("样本字段应与数据字典一致")
    for field in ("id", "category", "user_query", "expected_intent"):
        if not is_text(row[field]):
            raise ValueError(f"{field} 必须是非空字符串")
    for field in ("relevant_doc_ids", "expected_answer_points", "forbidden_content", "expected_tool_calls"):
        values = row[field]
        if not isinstance(values, list) or not all(is_text(value) for value in values):
            raise ValueError(f"{field} 必须是非空字符串组成的数组，允许空数组")
        if len(values) != len(set(values)):
            raise ValueError(f"{field} 包含重复条目")
    if not 2 <= len(row["expected_answer_points"]) <= 4 or not row["forbidden_content"]:
        raise ValueError("需有 2–4 项回答要点与至少 1 项禁止内容")
    if row["expected_intent"] not in INTENTS or row["category"] not in TOPICS | {"route"}:
        raise ValueError("未知意图或分类")
    if unknown_docs := set(row["relevant_doc_ids"]) - doc_ids:
        raise ValueError(f"文档 ID 不存在：{sorted(unknown_docs)}")
    if unknown_tools := set(row["expected_tool_calls"]) - TOOLS:
        raise ValueError(f"工具名不存在：{sorted(unknown_tools)}")
    if row["category"] == "route":
        if row["relevant_doc_ids"] or row["expected_tool_calls"]:
            raise ValueError("本版纯路由样本不标注检索文档或工具")
    elif row["expected_intent"] != "问题解决" or not row["relevant_doc_ids"] or (
        "query_communication_knowledge" not in row["expected_tool_calls"]
    ):
        raise ValueError("检索样本须标注问题解决意图、目标文档和知识检索工具")

    history = row["history"]
    if not isinstance(history, list) or len(history) % 2:
        raise ValueError("history 应包含完整且交替的 user/assistant 消息对")
    for index, turn in enumerate(history):
        role = "user" if index % 2 == 0 else "assistant"
        if not isinstance(turn, dict) or turn.keys() != {"role", "content"} or (
            turn["role"] != role or not is_text(turn["content"])
        ):
            raise ValueError(f"history 第 {index + 1} 条消息不符合 {role} 格式")


def verify(dataset_dir: Path, doc_ids: set[str]) -> list[dict]:
    samples = []
    ids = set()
    inputs = set()
    for filename in DATASET_FILES:
        rows = json.loads((dataset_dir / filename).read_text(encoding="utf-8"))
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"{filename} 必须是非空 JSON 数组")
        for number, row in enumerate(rows, 1):
            try:
                check_row(row, doc_ids)
                input_key = (
                    " ".join(row["user_query"].split()).casefold(),
                    tuple((turn["role"], turn["content"]) for turn in row["history"]),
                )
                if row["id"] in ids or input_key in inputs:
                    raise ValueError("样本 ID 或完整输入重复")
            except ValueError as exc:
                raise ValueError(f"{filename} 第 {number} 条：{exc}") from exc
            ids.add(row["id"])
            inputs.add(input_key)
            samples.append(row)
    if not 100 <= len(samples) <= 200:
        raise ValueError("样本总数应为 100–200 条")
    if {row["expected_intent"] for row in samples} != INTENTS:
        raise ValueError("样本必须覆盖全部七种意图")
    if not TOPICS <= {row["category"] for row in samples}:
        raise ValueError("检索样本必须覆盖全部六种主题")
    return samples


def main() -> int:
    try:
        samples = verify(DATASET_DIR, {doc.doc_id for doc in load_directory()})
    except (OSError, ValueError) as exc:
        print(f"校验失败：{exc}", file=sys.stderr)
        return 1
    retrieval_count = sum(bool(row["relevant_doc_ids"]) for row in samples)
    multi_turn_count = sum(bool(row["history"]) for row in samples)
    doc_count = len({doc_id for row in samples for doc_id in row["relevant_doc_ids"]})
    print(f"{len(samples)} 条样本，{retrieval_count} 条检索，{multi_turn_count} 条含历史，引用 {doc_count} 篇知识文档")
    for intent, count in sorted(Counter(row["expected_intent"] for row in samples).items()):
        print(f"{intent}：{count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
