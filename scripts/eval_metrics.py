"""聚合 2.2 评测指标并生成 Markdown 对照表。"""

from collections.abc import Mapping, Sequence
from math import ceil, isfinite
from statistics import fmean, median


def retrieval_scores(
    documents: Sequence[str], relevant: set[str], *, k: int = 5
) -> tuple[float, float]:
    """先按文档 ID 去重，再计算 Recall@k 和 Reciprocal Rank@k。"""
    if k < 1 or not relevant:
        raise ValueError("检索评分需要正整数 k 和至少一个标注文档")
    ranked = list(dict.fromkeys(documents))[:k]
    first_rank = next((rank for rank, doc in enumerate(ranked, 1) if doc in relevant), None)
    return len(relevant.intersection(ranked)) / len(relevant), 1 / first_rank if first_rank else 0.0


def _measurement(value: float | None, observed: int, eligible: int) -> dict:
    return {"value": value, "observed": observed, "eligible": eligible}


def _aggregate(values: list, eligible: int, reducer=fmean) -> dict:
    return _measurement(reducer(values) if values else None, len(values), eligible)


def _p95(values: list[float]) -> float:
    return sorted(values)[ceil(0.95 * len(values)) - 1]


def summarize(samples: Sequence[dict], observations: Mapping[str, dict], *, k: int = 5) -> dict:
    """按样本 ID 聚合四组各自的观测，显式区分空结果与缺失观测。

    观测支持 retrieved_doc_ids、actual_intent、citation_doc_ids、tool_calls、tool_errors、
    ttft_ms、latency_ms、input_tokens、output_tokens、total_tokens 与 error。
    字段缺失或为 None 表示没有有效观测，空列表表示已观测到空结果。
    """
    if k < 1:
        raise ValueError("k 必须大于 0")
    sample_ids = {sample["id"] for sample in samples}
    if len(sample_ids) != len(samples) or observations.keys() - sample_ids:
        raise ValueError("样本 ID 必须唯一，且每条观测必须对应一个样本")

    recalls = []
    reciprocal_ranks = []
    intent_matches = []
    tool_matches = []
    tool_failures = []
    tool_repeats = []
    citation_hits = 0
    citation_count = 0
    citation_observed = 0
    citation_presence = []
    retrieval_count = 0
    error_count = 0
    numeric = {field: [] for field in (
        "ttft_ms", "latency_ms", "input_tokens", "output_tokens", "total_tokens",
    )}

    for sample in samples:
        row = observations.get(sample["id"], {})
        error_count += bool(row.get("error"))
        relevant = set(sample["relevant_doc_ids"])
        if relevant:
            retrieval_count += 1
            ranked = row.get("retrieved_doc_ids")
            if ranked is not None:
                recall, reciprocal_rank = retrieval_scores(ranked, relevant, k=k)
                recalls.append(recall)
                reciprocal_ranks.append(reciprocal_rank)

        if (intent := row.get("actual_intent")) is not None:
            intent_matches.append(intent == sample["expected_intent"])
        if (tools := row.get("tool_calls")) is not None:
            distinct_tools = set(tools)
            tool_matches.append(distinct_tools == set(sample["expected_tool_calls"]))
            tool_repeats.append(len(tools) - len(distinct_tools))
        # 旧记录可能只有调用列表。通用 error 也可能来自检索或重排，不能推断工具执行结果。
        if (errors := row.get("tool_errors")) is not None:
            tool_failures.append(len(errors))
        if (citations := row.get("citation_doc_ids")) is not None:
            distinct_citations = set(citations)
            citation_hits += len(distinct_citations.intersection(relevant))
            citation_count += len(distinct_citations)
            citation_observed += 1
            if relevant:
                citation_presence.append(bool(distinct_citations))

        for field, values in numeric.items():
            value = row.get(field)
            if value is None:
                continue
            if type(value) not in (int, float) or not isfinite(value) or value < 0:
                raise ValueError(f"{sample['id']} 的 {field} 必须是非负有限数值")
            if field.endswith("_tokens") and type(value) is not int:
                raise ValueError(f"{sample['id']} 的 {field} 必须是整数")
            values.append(value)

    count = len(samples)
    return {
        "k": k,
        "sample_count": count,
        "observed_count": len(observations),
        "error_count": error_count,
        "recall": _aggregate(recalls, retrieval_count),
        "mrr": _aggregate(reciprocal_ranks, retrieval_count),
        "intent_accuracy": _aggregate(intent_matches, count),
        "citation_precision": {
            **_measurement(
                citation_hits / citation_count if citation_count else None,
                citation_observed,
                count,
            ),
            "hits": citation_hits,
            "citations": citation_count,
        },
        "citation_query_rate": _aggregate(citation_presence, retrieval_count),
        "tool_accuracy": _aggregate(tool_matches, count),
        "tool_failure_count": _aggregate(tool_failures, count, sum),
        "tool_repeat_count": _aggregate(tool_repeats, count, sum),
        "ttft_p50_ms": _aggregate(numeric["ttft_ms"], count, median),
        "latency_p95_ms": _aggregate(numeric["latency_ms"], count, _p95),
        "input_tokens": _aggregate(numeric["input_tokens"], count),
        "output_tokens": _aggregate(numeric["output_tokens"], count),
        "total_tokens": _aggregate(numeric["total_tokens"], count),
    }


def _format(measurement: dict, pattern: str) -> str:
    value = measurement["value"]
    display = "—" if value is None else format(value, pattern)
    return f"{display} ({measurement['observed']}/{measurement['eligible']})"


def render_markdown(summaries: Mapping[str, dict], *, notes: Sequence[str] = ()) -> str:
    """使用各指标的有效样本数与应测数显示覆盖率。"""
    if not summaries:
        raise ValueError("对照报告至少需要一组结果")
    cutoffs = {summary["k"] for summary in summaries.values()}
    if len(cutoffs) != 1:
        raise ValueError("对照组需要使用相同的检索截断位次")
    k = cutoffs.pop()
    names = [name.replace("|", r"\|") for name in summaries]
    lines = [
        "# TalkMate 评测对照报告",
        "",
        "| 指标 | " + " | ".join(names) + " |",
        "| --- | " + " | ".join(["---:"] * len(summaries)) + " |",
    ]
    for label, field in (("样本数", "sample_count"), ("观测记录数", "observed_count"), ("错误样本数", "error_count")):
        lines.append(f"| {label} | " + " | ".join(str(summary[field]) for summary in summaries.values()) + " |")
    for label, field, pattern in (
        (f"Recall@{k}", "recall", ".2%"),
        (f"MRR@{k}", "mrr", ".4f"),
        ("意图准确率", "intent_accuracy", ".2%"),
        ("引用准确率", "citation_precision", ".2%"),
        ("检索样本引用率", "citation_query_rate", ".2%"),
        ("工具调用准确率", "tool_accuracy", ".2%"),
        ("工具执行失败次数", "tool_failure_count", "d"),
        ("工具重复调用次数", "tool_repeat_count", "d"),
        ("TTFT P50 (ms)", "ttft_p50_ms", ".2f"),
        ("端到端延迟 P95 (ms)", "latency_p95_ms", ".2f"),
        ("平均输入 Token", "input_tokens", ".2f"),
        ("平均输出 Token", "output_tokens", ".2f"),
        ("平均总 Token", "total_tokens", ".2f"),
    ):
        values = [_format(summary[field], pattern) for summary in summaries.values()]
        lines.append(f"| {label} | " + " | ".join(values) + " |")
    cited = [summary["citation_precision"] for summary in summaries.values()]
    lines.append("| 正确引用数 / 引用数 | " + " | ".join(
        f"{item['hits']}/{item['citations']}" for item in cited
    ) + " |")
    lines.extend([
        "",
        "括号内为有效观测数 / 应测样本数，— 表示缺少有效观测或没有分母。",
        "Recall 和 MRR 按样本等权平均，引用准确率按去重后的文档引用计数，"
        "检索样本引用率统计至少带一篇引用的比例。工具准确率比较工具名称集合。",
        "工具执行失败次数按 tool_errors 条目累加。同一样本内，每种工具首次之后的调用均计为重复，"
        "重复本身不判错。两项分别按已记录失败列表、调用列表的样本统计，空列表计 0 次。",
        "TTFT 采用首个可见文本的中位数，P95 采用最近秩法。"
        "Token 均值分别按提供对应计数的样本计算。",
    ])
    if notes:
        lines.extend(["", *(f"- {note}" for note in notes)])
    return "\n".join(lines) + "\n"
