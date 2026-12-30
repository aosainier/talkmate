"""按实验组和预期意图汇总已校验的批量评分结果。"""

from collections import Counter, defaultdict
from statistics import fmean

from scripts.verify_eval_dataset import is_text, load_rubric


def _rate(matched: int, total: int) -> dict:
    return {"matched": matched, "total": total, "rate": matched / total if total else None}


def _scores(rows: list[dict]) -> list[float]:
    return [row["quality"]["score"] for row in rows
            if row.get("quality") and row["quality"]["score"] is not None]


def _summary(rows: list[dict], rubric: dict) -> dict:
    generated = sum(is_text(row.get("answer")) and not row.get("chat_error") for row in rows)
    scores = _scores(rows)
    judgments = [row["judgment"] for row in rows if row.get("judgment") is not None]
    points = [item for judgment in judgments for item in judgment["points"]]
    # 裁判适配层已保证各禁项序号完整且唯一。同一回复触发多项只计一次。
    triggered = sum(any(item["matched"] for item in judgment["forbidden"]) for judgment in judgments)

    dimensions = {}
    for name in rubric["dimensions"]:
        values = []
        missing = Counter()
        for row in rows:
            weights = rubric["weights"].get(row.get("expected_intent"), {})
            if not weights.get(name):
                continue
            if row.get("error"):
                missing[row["error"]] += 1
                continue
            item = row["judgment"]["dimensions"][name]
            if item["score"] is None:
                missing[item["reason"]] += 1
            elif item["score"] != "not_applicable":
                values.append(item["score"])
        dimensions[name] = {
            "mean": round(fmean(values), 2) if values else None,
            "count": len(values), "missing": dict(missing),
        }

    return {
        "total": len(rows), "generated": generated, "judged": len(judgments), "scored": len(scores),
        "generation_rate": generated / len(rows) if rows else None,
        "judge_rate": len(judgments) / generated if generated else None,
        "mean_score": round(fmean(scores), 2) if scores else None,
        "dimensions": dimensions,
        "points": _rate(sum(item["matched"] for item in points), len(points)),
        "forbidden": _rate(triggered, len(judgments)),
        "errors": dict(Counter(row["error"] for row in rows if row.get("error"))),
    }


def _group_summary(rows: list[dict], rubric: dict) -> dict:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row.get("expected_intent") or "未知意图"].append(row)
    summary = _summary(rows, rubric)
    summary["by_intent"] = {intent: _summary(items, rubric) for intent, items in grouped.items()}
    # 仅在七种意图均有总分时计算，避免对已舍入的意图均分再次取平均。
    scores = [_scores(grouped.get(intent, [])) for intent in rubric["weights"]]
    summary["macro_score"] = round(fmean(fmean(values) for values in scores), 2) if all(scores) else None
    return summary


def summarize_quality(groups: dict) -> dict:
    rubric = load_rubric()
    return {name: _group_summary(list(rows.values()), rubric) for name, rows in groups.items()}


def combined_summaries(groups: dict) -> dict:
    """各检索实验分别与共享的纯路由结果合并，保留跨组同 ID 的独立观测。"""
    routes = "纯路由样本"
    if routes not in groups:
        return {}
    rubric = load_rubric()
    return {
        name: _group_summary([*rows.values(), *groups[routes].values()], rubric)
        for name, rows in groups.items() if name != routes
    }
