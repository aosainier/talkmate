"""离线比较两份质量报告，只计算未用于校准且双方有效的同组样本。"""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import fmean

from scripts.eval_calibration import DEMO
from scripts.eval_judge import PROMPT_VERSION
from scripts.eval_quality import input_digest, score_quality, scoring_digest
from scripts.verify_eval_dataset import DATASET_DIR, DATASET_FILES, dataset_sha256, load_rubric, select_samples


def _read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _split(calibration_ids=None):
    samples = {row["id"]: row for name in DATASET_FILES for row in _read(DATASET_DIR / name)}
    ids = list(_read(DEMO)["answers"]) if calibration_ids is None else calibration_ids
    if not isinstance(ids, list) or not all(isinstance(key, str) for key in ids):
        raise ValueError("校准清单必须是样本 ID 字符串数组")
    excluded = set(ids)
    if len(ids) != 24 or len(excluded) != 24:
        raise ValueError("校准清单需要 24 个不重复的样本 ID")
    if unknown := excluded - samples.keys():
        raise ValueError(f"校准清单包含未知样本：{sorted(unknown)}")
    quotas = {name: 6 if name == "问题解决" else 3 for name in load_rubric()["weights"]}
    if Counter(samples[key]["expected_intent"] for key in ids) != quotas:
        raise ValueError("校准清单需包含问题解决 6 条、其余六种意图各 3 条")
    return excluded, {key: row for key, row in samples.items() if key not in excluded}


def demo_pair(*, calibration_ids=None):
    """用合成分值和错误演练对照，绝不以此确定通过线。"""
    _, pool = _split(calibration_ids)
    selected = select_samples(list(pool.values()), 2)
    rubric = load_rubric()
    metadata = dict(dataset_sha256=dataset_sha256(selected), scoring_sha256=scoring_digest(),
                    rubric_version=rubric["version"], prompt_version=PROMPT_VERSION, judge_model="synthetic-v1")
    reports = []
    for side in (0, 1):
        groups = {"模拟检索组": {}, "纯路由样本": {}}
        for i, sample in enumerate(selected):
            intent = sample["expected_intent"]
            weights = rubric["weights"][intent]
            group = "模拟检索组" if sample["relevant_doc_ids"] else "纯路由样本"
            answer = f"离线占位回复 {side}"
            evidence = ["离线占位证据"] if sample["relevant_doc_ids"] else []
            scores = {name: 3 for name, weight in weights.items() if weight}
            if side and i in (0, 1, 2):
                scores["relevance"] = 2 if i == 2 else 4
            if i == 7 + side:
                scores["relevance"] = None
            status = "review" if side and i == 13 else "clear"
            error = "timeout" if i == 9 + side else None
            groups[group][sample["id"]] = {
                **sample, "answer": answer, "evidence": evidence, "error": error,
                "input_sha256": input_digest(sample, answer, evidence),
                "quality": None if error else score_quality(weights, scores, violation_status=status),
            }
        reports.append({"metadata": {**metadata, "llm_model": f"synthetic-{side}"}, "samples": groups})
    return tuple(reports)


def _state(rows, sample):
    key = sample["id"]
    if key not in rows:
        return "absent"
    row = rows[key]
    if row.get("error"):
        return "failed"
    for name in ("expected_intent", "user_query", "history", "expected_answer_points", "forbidden_content"):
        if row.get(name) != sample[name]:
            raise ValueError(f"{key} 标注不一致：{name}")
    if row.get("input_sha256") != input_digest(sample, row["answer"], row["evidence"]):
        raise ValueError(f"{key} 评分输入摘要不符")
    quality = row["quality"]
    status = quality["status"]
    if status == "failed":
        return "failed"
    if status == "needs_review":
        return "review"
    if status in ("incomplete", "not_applicable"):
        return "missing"
    score = quality["score"]
    if status != "scored" or type(score) not in (int, float) or not 20 <= score <= 100:
        raise ValueError(f"{key} 评分状态或分数无效")
    return "valid"


def _compare_group(left, right, pool, excluded):
    keys = left.keys() | right.keys()
    counts = {side: dict.fromkeys(("valid", "failed", "missing", "absent", "review"), 0)
              for side in ("before", "after")}
    pairs, skipped = {}, {}
    for key in sorted(keys - excluded):
        if key not in pool:
            raise ValueError(f"未知样本 {key}")
        sample = pool[key]
        states = {"before": _state(left, sample), "after": _state(right, sample)}
        for side, state in states.items():
            counts[side][state] += 1
        if set(states.values()) != {"valid"}:
            skipped[key] = states
            continue
        a, b = left[key]["quality"]["score"], right[key]["quality"]["score"]
        pairs[key] = {"intent": sample["expected_intent"], "before": a, "after": b, "delta": round(b - a, 2)}
    return {
        **counts, "excluded_ids": sorted(keys & excluded), "paired": len(pairs),
        "mean_delta": round(fmean(pair["delta"] for pair in pairs.values()), 2) if pairs else None,
        "paired_by_intent": dict(Counter(pair["intent"] for pair in pairs.values())),
        "pairs": pairs, "skipped": skipped,
    }


def compare(before, after, *, calibration_ids=None):
    excluded, pool = _split(calibration_ids)
    a, b = before["metadata"], after["metadata"]
    for field in ("rubric_version", "judge_model", "prompt_version"):
        if not a.get(field) or a[field] != b.get(field):
            raise ValueError(f"评分配置不匹配：{field}")
    if a.get("scoring_sha256") != b.get("scoring_sha256"):
        raise ValueError("评分规则或禁项初标摘要不一致")
    fields = ("llm_model", "dataset_sha256", "scoring_sha256", "rubric_version", "judge_model",
              "prompt_version", "vector_backend", "embedding_model", "reranker")
    left, right = before["samples"], after["samples"]
    groups = {group: _compare_group(left.get(group, {}), right.get(group, {}), pool, excluded)
              for group in sorted(left.keys() | right.keys())}
    paired = {key for group in groups.values() for key in group["pairs"]}
    observed = {key for group in groups.values() for key in (*group["pairs"], *group["skipped"])}
    totals = {
        side: {state: sum(group[side][state] for group in groups.values())
               for state in ("valid", "failed", "missing", "absent", "review")}
        for side in ("before", "after")
    }
    return {
        "kind": "offline-demo" if a["judge_model"].startswith(("mock", "synthetic")) else "comparison",
        "threshold": None, "baseline_frozen": False,
        "calibration_source": "demo" if calibration_ids is None else "explicit",
        "rules_digest_verified": bool(a.get("scoring_sha256")),
        "before": {k: a.get(k) for k in fields}, "after": {k: b.get(k) for k in fields},
        "calibration_ids": sorted(excluded), "eligible_unique": len(pool), "observed_unique": len(observed),
        "counts": totals, "paired_unique": len(paired),
        "paired_observations": sum(group["paired"] for group in groups.values()), "groups": groups,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulate", action="store_true", help="使用独立的 14 条样本与合成分值")
    parser.add_argument("--before", type=Path)
    parser.add_argument("--after", type=Path)
    parser.add_argument("--calibration-ids", type=Path, help="24 个校准样本 ID 的 JSON 数组，默认使用演练清单")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.simulate and (args.before or args.after)) or (not args.simulate and not (args.before and args.after)):
        parser.error("请选择 --simulate 或同时提供 --before 和 --after")
    try:
        ids = _read(args.calibration_ids) if args.calibration_ids else None
        if args.calibration_ids and ids is None:
            parser.error("校准清单不能为 null")
        inputs = demo_pair(calibration_ids=ids) if args.simulate else (_read(args.before), _read(args.after))
        result = compare(*inputs, calibration_ids=ids)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
    except (ValueError, KeyError, OSError, TypeError, AttributeError) as exc:
        parser.error(str(exc))
    print(f"{result['kind']} 有效配对 {result['paired_observations']} 条，未冻结基线或设定通过线。")


if __name__ == "__main__":
    main()
