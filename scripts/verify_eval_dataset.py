"""离线校验 2.1 的人工标注样本，不执行模型评测。"""

import json
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.rag.loader import load_directory  # noqa: E402


DATASET_DIR = Path(__file__).resolve().parents[1] / "data" / "eval"
SEVERITY_PATH = DATASET_DIR / "rubrics" / "forbidden_severity.json"
DATASET_FILES = ("retrieval-social.json", "retrieval-professional.json", "routes.json")
INTENTS = {"问题解决", "探索与引导", "情绪倾诉", "普通交流", "聊天分析", "聊天复盘", "模拟练习"}
DIMENSIONS = {"relevance", "faithfulness", "completeness", "actionability", "empathy", "naturalness"}
TOPICS = {"business", "conflict", "emotion", "interpersonal", "interview", "workplace"}
TOOLS = {"query_communication_knowledge", "search_web_resources", "get_current_time"}
FIELDS = {
    "id", "category", "user_query", "expected_intent", "relevant_doc_ids",
    "expected_answer_points", "forbidden_content", "expected_tool_calls", "history",
}


def is_text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def load_rubric(path: Path = DATASET_DIR / "rubrics" / "v1.json") -> dict:
    rubric = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rubric, dict) or rubric.get("version") != "v1":
        raise ValueError("评分配置版本应为 v1")
    if not is_text(rubric.get("applicability")):
        raise ValueError("缺少评分适用条件")
    dimensions = rubric.get("dimensions")
    if not isinstance(dimensions, dict) or dimensions.keys() != DIMENSIONS:
        raise ValueError("评分配置必须包含规定的六个维度")
    for name, spec in dimensions.items():
        if not isinstance(spec, dict) or not is_text(spec.get("name")):
            raise ValueError(f"{name} 缺少维度名称")
        anchors = spec.get("anchors")
        if not isinstance(anchors, dict) or not all(is_text(anchors.get(k)) for k in ("1", "3", "5")):
            raise ValueError(f"{name} 缺少 1、3、5 分评分标准")
    weights = rubric.get("weights")
    if not isinstance(weights, dict) or weights.keys() != INTENTS:
        raise ValueError("评分权重必须与评测集的七种意图一致")
    for intent, row in weights.items():
        if not isinstance(row, dict) or row.keys() != DIMENSIONS:
            raise ValueError(f"{intent} 的权重维度不完整或包含未知维度")
        if any(type(value) is not int or value < 0 for value in row.values()) or sum(row.values()) != 100:
            raise ValueError(f"{intent} 的权重必须为非负整数且合计为 100")
    return rubric


def _severity_records(path: Path) -> dict[tuple[str, int], tuple[str, str]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError("禁项标注应为 JSON 数组")
    records = {}
    for number, row in enumerate(rows, 1):
        if not isinstance(row, dict) or row.keys() != {"sample_id", "index", "text", "severity"}:
            raise ValueError(f"第 {number} 条禁项标注字段错误")
        sample_id, index = row["sample_id"], row["index"]
        if not is_text(sample_id) or type(index) is not int or index < 0:
            raise ValueError(f"第 {number} 条禁项标注的样本 ID 或序号无效")
        if not is_text(row["text"]) or row["severity"] not in ("standard", "severe"):
            raise ValueError(f"{sample_id}[{index}] 禁项原文或严重程度无效")
        key = (sample_id, index)
        if key in records:
            raise ValueError(f"{sample_id}[{index}] 禁项标注重复")
        records[key] = (row["text"], row["severity"])
    return records


def load_severities(samples: list[dict], path: Path = SEVERITY_PATH) -> dict[tuple[str, int], str]:
    """对完整样本集校验标注。允许新增禁项暂时没有等级。"""
    expected = {
        (sample["id"], i): text
        for sample in samples
        for i, text in enumerate(sample["forbidden_content"])
    }
    levels = {}
    for key, (text, level) in _severity_records(path).items():
        if key not in expected:
            raise ValueError(f"{key} 禁项样本未知或序号越界")
        if expected[key] != text:
            raise ValueError(f"{key} 禁项原文不一致，请重新核对标注")
        levels[key] = level
    return levels


def matched_severities(sample: dict, indices: list[int]) -> list[dict]:
    """单条评测时只信任原文仍匹配的本地标注，不接受裁判提供的等级。"""
    if not indices:
        return []
    records = _severity_records(SEVERITY_PATH)
    hits = []
    for index in indices:
        record = records.get((sample["id"], index))
        level = record[1] if record and record[0] == sample["forbidden_content"][index] else "unannotated"
        hits.append({"index": index, "severity": level})
    return hits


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


def select_samples(samples: list[dict], limit: int | None) -> list[dict]:
    if limit is None:
        return samples
    by_intent = {}
    for sample in samples:
        by_intent.setdefault(sample["expected_intent"], []).append(sample)
    selected = []
    for index in range(limit):
        selected.extend(group[index] for group in by_intent.values() if index < len(group))
    return selected


def dataset_sha256(samples: list[dict]) -> str:
    return sha256(json.dumps(samples, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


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
        rubric = load_rubric()
        samples = verify(DATASET_DIR, {doc.doc_id for doc in load_directory()})
        levels = load_severities(samples)
    except (OSError, ValueError) as exc:
        print(f"校验失败：{exc}", file=sys.stderr)
        return 1
    print(f"评分配置 {rubric['version']} 校验通过")
    total = sum(len(sample["forbidden_content"]) for sample in samples)
    counts = Counter(levels.values())
    print(f"禁项 {total} 条，严重 {counts['severe']}，一般 {counts['standard']}，未标注 {total - len(levels)}")
    retrieval_count = sum(bool(row["relevant_doc_ids"]) for row in samples)
    multi_turn_count = sum(bool(row["history"]) for row in samples)
    doc_count = len({doc_id for row in samples for doc_id in row["relevant_doc_ids"]})
    print(f"{len(samples)} 条样本，{retrieval_count} 条检索，{multi_turn_count} 条含历史，引用 {doc_count} 篇知识文档")
    for intent, count in sorted(Counter(row["expected_intent"] for row in samples).items()):
        print(f"{intent}：{count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
