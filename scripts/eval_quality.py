"""单条评分与已有对话结果的批量评分。裁判客户端由调用方提供。"""

import json
from collections import Counter
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from scripts.eval_judge import JudgeClient


DimensionScore = int | Literal["not_applicable"] | None
ViolationStatus = Literal["unchecked", "clear", "review", "confirmed_severe"]


def score_quality(
    weights: Mapping[str, int],
    scores: Mapping[str, DimensionScore],
    *,
    violation_status: ViolationStatus = "unchecked",
) -> dict:
    """使用预期意图的权重算分。缺失键或 None 表示缺测，零权重维度自动排除。

    confirmed_severe 仅供人工确认后使用。未设定通过线前，scored 只表示已评分。
    """
    if violation_status not in ("unchecked", "clear", "review", "confirmed_severe"):
        raise ValueError("未知禁项复核状态")
    if any(type(w) is not int or w < 0 for w in weights.values()) or sum(weights.values()) != 100:
        raise ValueError("权重必须为非负整数且合计为 100")
    if unknown := scores.keys() - weights.keys():
        raise ValueError(f"未知评分维度：{sorted(unknown)}")

    missing = []
    excluded = []
    applicable_weight = 0
    weighted_sum = 0
    for name, weight in weights.items():
        value = scores.get(name)
        if value is not None and value != "not_applicable" and not (type(value) is int and 1 <= value <= 5):
            raise ValueError(f"{name} 需要 1–5 的整数、None 或 not_applicable")
        if weight == 0 or value == "not_applicable":
            excluded.append(name)
        elif value is None:
            missing.append(name)
        else:
            applicable_weight += weight
            weighted_sum += weight * value

    score = None
    if applicable_weight and not missing:
        score = round(20 * weighted_sum / applicable_weight, 2)

    # 禁项判定独立于维度分，严重违规不能被高分抵消。
    if violation_status == "confirmed_severe":
        status = "failed"
    elif violation_status == "review":
        status = "needs_review"
    elif missing or violation_status == "unchecked":
        status = "incomplete"
    elif not applicable_weight:
        status = "not_applicable"
    else:
        status = "scored"

    return {
        "score": score,
        "status": status,
        "violation_status": violation_status,
        "scores": dict(scores),
        "missing": missing,
        "excluded": excluded,
    }


def _resolve_samples(digest: str, sample_ids: list[str] | None) -> dict[str, dict]:
    from scripts.verify_eval_dataset import DATASET_DIR, DATASET_FILES, dataset_sha256, select_samples

    samples = [
        row for filename in DATASET_FILES
        for row in json.loads((DATASET_DIR / filename).read_text(encoding="utf-8"))
    ]
    by_id = {row["id"]: row for row in samples}
    if not samples or len(by_id) != len(samples):
        raise ValueError("标注集为空或样本 ID 重复")
    if sample_ids is not None:
        if not sample_ids or len(set(sample_ids)) != len(sample_ids) or set(sample_ids) - by_id.keys():
            raise ValueError("sample_ids 为空、重复或包含未知样本")
        selected = [by_id[key] for key in sample_ids]
        if dataset_sha256(selected) != digest:
            raise ValueError("sample_ids 对应的标注或顺序与 dataset_sha256 不符")
        return {row["id"]: row for row in selected}

    # 旧结果只记录摘要，且可能在实验中途写出，不能按已完成行推断样本集。
    counts = Counter(row["expected_intent"] for row in samples)
    for limit in (None, *range(1, max(counts.values()) + 1)):
        selected = select_samples(samples, limit)
        for subset in (selected, [s for s in selected if s["relevant_doc_ids"]],
                       [s for s in selected if not s["relevant_doc_ids"]]):
            if dataset_sha256(subset) == digest:
                return {row["id"]: row for row in subset}
    raise ValueError("无法还原 dataset_sha256，请核对标注版本或按实验顺序提供 sample_ids")


def input_digest(sample: dict, answer: str, evidence: list[str]) -> str:
    """评分与人工复核用同一份输入摘要对齐。"""
    return sha256(json.dumps([sample, answer, evidence], sort_keys=True).encode()).hexdigest()


def scoring_digest() -> str:
    """记录评分规则和禁项初标的内容，避免同版本号下的改动被忽略。"""
    from scripts.verify_eval_dataset import SEVERITY_PATH, load_rubric

    rules = [load_rubric(), json.loads(SEVERITY_PATH.read_text(encoding="utf-8"))]
    return sha256(json.dumps(rules, sort_keys=True).encode()).hexdigest()


async def _score_row(sample, row, client, timeout_s):
    # eval_judge 复用本模块的 score_quality，延迟导入避免循环依赖。
    from scripts.eval_judge import judge_answer

    answer = row.get("answer") if isinstance(row, dict) else None
    result = {
        "expected_intent": sample["expected_intent"] if sample else None,
        "answer": answer, "quality": None, "judgment": None, "hits": None,
    }
    if sample is None:
        return {**result, "error": "unknown_sample"}
    result.update({key: sample[key] for key in (
        "user_query", "history", "expected_answer_points", "forbidden_content",
    )})
    if not isinstance(row, dict):
        return {**result, "error": "invalid_row"}
    if not isinstance(answer, str) or not answer.strip() or row.get("chat_error"):
        return {**result, "error": "generation_failed", "chat_error": row.get("chat_error")}
    evidence = row.get("evidence")
    if evidence is None:
        evidence = []
    if not isinstance(evidence, list) or not all(isinstance(text, str) for text in evidence):
        return {**result, "error": "invalid_evidence"}
    result.update(evidence=evidence, input_sha256=input_digest(sample, answer, evidence))
    if "evidence_sources" in row:
        sources = row["evidence_sources"]
        if not isinstance(sources, list) or len(sources) != len(evidence) or not all(
            isinstance(source, dict) and isinstance(source.get("tool_call_id"), str)
            and isinstance(source.get("doc_ids"), list) and all(isinstance(doc, str) for doc in source["doc_ids"])
            for source in sources
        ):
            return {**result, "error": "invalid_evidence"}
        result["evidence_sources"] = [
            {"tool_call_id": source["tool_call_id"], "doc_ids": source["doc_ids"]} for source in sources
        ]
    try:
        judgment = await judge_answer(sample, answer, client=client, evidence=evidence, timeout_s=timeout_s)
    except Exception as exc:
        return {**result, "error": "scoring_error", "error_type": type(exc).__name__}
    return {**result, **judgment}


async def score_results(
    input_path: Path, *, client: "JudgeClient", sample_ids: list[str] | None = None, timeout_s: float = 30,
) -> dict:
    """只读已有 chat/both 结果，按组、样本 ID 返回独立评分。自定义子集需传入原始顺序。"""
    source = json.loads(Path(input_path).read_text(encoding="utf-8"))
    if not isinstance(source, dict):
        raise ValueError("results.json 顶层必须是对象")
    metadata = source.get("metadata")
    groups = source.get("samples")
    if not isinstance(metadata, dict) or metadata.get("mode") not in ("chat", "both"):
        raise ValueError("需要 chat 或 both 模式的 results.json")
    if not isinstance(groups, dict) or not all(isinstance(rows, dict) for rows in groups.values()):
        raise ValueError("samples 必须按实验组和样本 ID 组织")
    samples = _resolve_samples(metadata.get("dataset_sha256"), sample_ids)
    digest = scoring_digest()
    scored = {}
    for group, rows in groups.items():
        scored[group] = {}
        for key, row in rows.items():
            scored[group][key] = await _score_row(samples.get(key), row, client, timeout_s)
    if scoring_digest() != digest:
        raise ValueError("批量评分期间评分规则或禁项初标发生变化，请重新评分")
    return {"metadata": {**metadata, "scoring_sha256": digest}, "samples": scored}


def main() -> None:
    """默认离线重评，显式指定 deepseek 时调用真实裁判。"""
    import argparse
    import asyncio

    from scripts.eval_quality_report import QUALITY_FILES, mock_judge, write_judged_results

    parser = argparse.ArgumentParser(description="重评已有回复，默认使用离线模拟裁判")
    parser.add_argument("--judge", nargs="?", const="mock", default="mock", choices=("mock", "deepseek"),
                        help="deepseek 会向已配置的服务发送评分输入，可能产生费用")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-ids", type=Path, help="按原实验顺序排列的样本 ID JSON 数组")
    args = parser.parse_args()
    try:
        args.output.mkdir(parents=True, exist_ok=True)
        if any((args.output / name).exists() for name in QUALITY_FILES):
            parser.error("质量报告已存在，请更换输出目录")
        ids = None
        if args.sample_ids:
            ids = json.loads(args.sample_ids.read_text(encoding="utf-8"))
            if not isinstance(ids, list) or not all(isinstance(key, str) for key in ids):
                parser.error("--sample-ids 需要字符串数组")
        client = mock_judge
        if args.judge == "deepseek":
            from app.core.config import get_settings
            from scripts.eval_deepseek import DeepSeekJudge

            client = DeepSeekJudge(get_settings())
        results = asyncio.run(score_results(args.input, client=client, sample_ids=ids))
        write_judged_results(results, args.output, client, real=args.judge == "deepseek")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.judge == "deepseek" and any(row["error"] for rows in results["samples"].values() for row in rows.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
