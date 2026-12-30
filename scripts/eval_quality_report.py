"""生成可逐条核查的回答质量报告，不修改原评测文件。"""

import json
from html import escape
from pathlib import Path

from scripts.eval_judge import PROMPT_VERSION
from scripts.eval_quality_metrics import combined_summaries, summarize_quality
from scripts.verify_eval_dataset import load_rubric


MOCK_JUDGE_MODEL = "mock-v1"
QUALITY_FILES = ("quality.json", "quality-report.md")


async def mock_judge(messages: list[dict[str, str]]) -> str:
    """固定占位判断，只验证数据流。"""
    data = json.loads(messages[-1]["content"])
    weights = load_rubric()["weights"][data["expected_intent"]]

    def checks(field):
        return [{"index": i, "matched": False, "reason": "固定模拟，未做语义判断"}
                for i in range(len(data[field]))]

    return json.dumps({
        "dimensions": {key: {"score": 3, "reason": "固定模拟分"} for key, w in weights.items() if w},
        "points": checks("expected_answer_points"),
        "forbidden": checks("forbidden_content"),
    })


def _text(value):
    return escape(str(value)).replace("|", "&#124;").replace("\r", "").replace("\n", "<br>")


def _mean(value):
    return "无有效数据" if value is None else f"{value:.2f}"


def _rate(n, total):
    return f"{n}/{total}（{n / total:.1%}）" if total else "无有效数据"


def _overview(label, stats):
    points, forbidden = stats["points"], stats["forbidden"]
    return (
        f"| {_text(label)} | {_rate(stats['generated'], stats['total'])} "
        f"| {_rate(stats['judged'], stats['generated'])} | {stats['scored']} "
        f"| {_mean(stats['mean_score'])} | {_mean(stats.get('macro_score'))} "
        f"| {_rate(points['matched'], points['total'])} | {_rate(forbidden['matched'], forbidden['total'])} |"
    )


def _counts(counts):
    return "、".join(f"{_text(reason)} × {n}" for reason, n in counts.items()) or "—"


def _breakdown(group, stats, names):
    lines = [f"### {_text(group)}", "",
             "| 范围 | 维度 | 均分 | 有效数 | 缺测原因与数量 |", "|---|---|---:|---:|---|"]
    for label, subset in [("全组", stats), *stats["by_intent"].items()]:
        for key, dim in subset["dimensions"].items():
            lines.append(f"| {_text(label)} | {names[key]} | {_mean(dim['mean'])} "
                         f"| {dim['count']} | {_counts(dim['missing'])} |")
        if subset["errors"]:
            lines.append(f"| {_text(label)} | 处理错误 | — | — | {_counts(subset['errors'])} |")
    return lines + [""]


def _detail(group, key, row, names):
    quality = row.get("quality") or {}
    judgment = row.get("judgment") or {}
    lines = [f"### {_text(group)} · {_text(key)} · {_text(row.get('expected_intent') or '未知意图')}", "",
             f"总分 {_mean(quality.get('score'))} · 状态 {_text(row.get('error') or quality.get('status'))} "
             f"· 禁项复核 {_text(quality.get('violation_status', 'unchecked'))}", "",
             f"问题　{_text(row.get('user_query', '—'))}", "",
             "原回复", "", f"<pre>{escape(str(row.get('answer') or '（无回复）'))}</pre>", ""]
    for dim, item in judgment.get("dimensions", {}).items():
        value = item.get("score")
        label = {None: "缺测", "not_applicable": "不适用"}.get(value, value)
        lines.append(f"- {names[dim]} {label}　{_text(item['reason'])}　{_text(item.get('quote') or '')}")
    levels = {hit["index"]: hit["severity"] for hit in row.get("hits") or []}
    for field, source, yes, no in (
        ("points", "expected_answer_points", "覆盖", "遗漏"),
        ("forbidden", "forbidden_content", "触发禁项", "未触发禁项"),
    ):
        labels = row.get(source, [])
        for item in judgment.get(field, []):
            i = item["index"]
            level = levels.get(i, "") if field == "forbidden" else ""
            label = labels[i] if i < len(labels) else ""
            lines.append(f"- {yes if item['matched'] else no} [{i}] {_text(label)} {_text(level)}　"
                         f"{_text(item['reason'])}　{_text(item.get('quote') or '')}")
    return lines + [""]


def _markdown(report, names):
    meta = report["metadata"]
    lines = ["# 回答质量报告", ""]
    if meta["judge_model"].startswith("mock"):
        lines += ["> 离线模拟。固定响应只验证流程，分数、遗漏与触发率不代表实际质量。", ""]
    lines += [f"- {key}　{_text(value)}" for key, value in meta.items()]
    lines += ["", "## 评分概览", "",
              "均分只计有总分的回复。裁判完成率以成功生成的回复为分母。禁项按样本统计。",
              "七意图等权分要求每种意图均有有效分数。合并行将各检索组分别与共享纯路由组配对。", "",
              "| 范围 | 生成成功率 | 裁判完成率 | 有效评分条数 | 样本均分 | 七意图等权分 | 要点覆盖率 | 禁项触发率 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for group, stats in report["combined_summaries"].items():
        lines.append(_overview(f"{group} + 纯路由样本", stats))
    for group, stats in report["summaries"].items():
        lines.append(_overview(group, stats))
        for intent, subset in stats["by_intent"].items():
            lines.append(_overview(f"{group} / {intent}", subset))
    lines += ["", "## 维度明细", ""]
    for group, stats in report["summaries"].items():
        lines.extend(_breakdown(group, stats, names))
    lines += ["## 逐条判分依据", "", "按实验组与样本 ID 查阅。原始证据、历史与输入摘要见同目录 quality.json。", ""]
    for group, rows in report["samples"].items():
        for key, row in rows.items():
            lines.extend(_detail(group, key, row, names))
    return "\n".join(lines) + "\n"


def write_judged_results(results, output, client, *, real):
    model = client.model if real else MOCK_JUDGE_MODEL
    write_quality_report(results, output, judge_model=model, judge_usage=client.summary() if real else None)
    detail = client.summary() if real else "固定模拟响应不代表实际质量"
    print(f"质量报告已写入 {output}（{model}），{detail}")


def write_quality_report(results: dict, output: Path, *, judge_model: str, judge_usage: dict | None = None) -> None:
    """仅新建两个报告文件，任一目标已存在时保留原文件。"""
    paths = [output / name for name in QUALITY_FILES]
    for path in paths:
        if path.exists():
            raise FileExistsError(f"报告已存在，请更换输出目录：{path}")
    rubric = load_rubric()
    groups = results["samples"]
    allowed = ("dataset_sha256", "scoring_sha256", "mode", "llm_model", "vector_backend", "embedding_model", "reranker")
    meta = {key: results["metadata"][key] for key in allowed if key in results["metadata"]}
    if judge_usage is not None:
        meta["judge_usage"] = {k: judge_usage[k] for k in ("calls", "usage_observed", "total_tokens", "last_error")}
    meta.update(judge_model=judge_model, prompt_version=PROMPT_VERSION, rubric_version=rubric["version"])
    report = {"metadata": meta, "samples": groups, "summaries": summarize_quality(groups),
              "combined_summaries": combined_summaries(groups)}
    names = {key: value["name"] for key, value in rubric["dimensions"].items()}
    contents = [json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", _markdown(report, names)]
    output.mkdir(parents=True, exist_ok=True)
    created = []
    try:
        for path, content in zip(paths, contents, strict=True):
            with path.open("x", encoding="utf-8") as stream:
                created.append(path)
                stream.write(content)
    except OSError:
        for path in created:
            path.unlink(missing_ok=True)
        raise
