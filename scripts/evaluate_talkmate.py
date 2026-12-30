"""运行 TalkMate 2.2 检索与流式对话评测。"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage

from app.core.config import get_settings
from app.rag.loader import load_directory
from app.rag import reranker
from scripts.eval_chat import evaluate_chat
from scripts.eval_metrics import render_markdown, summarize
from scripts.eval_quality import score_results
from scripts.eval_quality_report import QUALITY_FILES, mock_judge, write_judged_results
from scripts.eval_retrieval import VARIANTS, isolated_index, retrieve
from scripts.verify_eval_dataset import DATASET_DIR, dataset_sha256, select_samples, verify

FULL = VARIANTS[-1]
ROUTES = "纯路由样本"
LABELS = dict(zip(VARIANTS, ("普通向量", "父子切片", "混合检索", "混合 + 重排 + 改写"), strict=True))


def run_retrieval(sample: dict, variant: str) -> dict:
    message_class = {"user": HumanMessage, "assistant": AIMessage}
    history = [message_class[turn["role"]](content=turn["content"]) for turn in sample["history"]]
    query = sample["user_query"]
    observation = retrieve(query, variant, [*history, HumanMessage(content=query)], top_k=20)
    if variant == FULL and observation.hits and not observation.reranked:
        raise RuntimeError("完整组未实际执行重排")
    return {
        "retrieved_doc_ids": list(dict.fromkeys(hit.doc_id for hit in observation.hits))[:5],
        "retrieval_query": observation.query,
        "rewritten": observation.rewritten,
        "reranked": observation.reranked,
    }


async def run_chat(sample: dict, variant: str) -> dict:
    retrievals = []

    def search(query: str):
        if variant == ROUTES:
            return []
        result = retrieve(query, variant, top_k=4, apply_rewrite=False)
        retrievals.append(result)
        return result.hits

    result = await evaluate_chat(sample, search, rewrite=variant == FULL)
    result["actual_intent"] = result.pop("intent")
    result["chat_rerank_fallbacks"] = sum(
        bool(item.hits) and not item.reranked for item in retrievals
    ) if variant == FULL else 0
    if result["chat_rerank_fallbacks"]:
        result["error"] = "rerank_fallback"
    elif result["tool_errors"]:
        result["error"] = "tool_error"
    return result


def write_results(output: Path, metadata: dict, samples: list[dict], results: dict) -> None:
    retrieval_samples = [sample for sample in samples if sample["relevant_doc_ids"]]
    route_samples = [sample for sample in samples if not sample["relevant_doc_ids"]]
    summaries = {
        LABELS.get(name, name): summarize(route_samples if name == ROUTES else retrieval_samples, rows)
        for name, rows in results.items()
    }
    notes = [
        f"实验模式 {metadata['mode']}，选取 {len(samples)} 条样本。",
        f"向量后端 {metadata['vector_backend']}，Embedding {metadata['embedding_model']}，"
        f"对话模型 {metadata['llm_model']}，重排 {metadata['reranker']}。",
        "检索各组取前 20 个子块或父块，按文档去重后取前五。流图引用沿用生产 0.60 阈值，各组评分来源不同。",
        "TTFT 与 P95 测量流图，包含模型和工具等待。未流式输出的节点以最终可见回复为首字。",
        "Token 仅统计聊天模型返回的用量，包含路由、改写和生成。缺测不按零计。",
        "流图使用合成历史和隔离索引，关闭公开案例与网页补查。纯路由样本仅跑一次，单列结果。",
    ]
    output.mkdir(parents=True, exist_ok=True)
    for name, content in (
        ("results.json", json.dumps({"metadata": metadata, "summaries": summaries, "samples": results},
                                    ensure_ascii=False, indent=2) + "\n"),
        ("report.md", render_markdown(summaries, notes=notes)),
    ):
        destination = output / name
        temp = destination.with_suffix(destination.suffix + ".tmp")
        temp.write_text(content, encoding="utf-8")
        temp.replace(destination)


async def run(args) -> int:
    client = mock_judge
    if args.judge == "deepseek":
        from scripts.eval_deepseek import DeepSeekJudge

        client = DeepSeekJudge(get_settings())
    samples = select_samples(verify(DATASET_DIR, {doc.doc_id for doc in load_directory()}), args.limit_per_intent)
    if args.routes_only:
        samples = [sample for sample in samples if not sample["relevant_doc_ids"]]
    elif args.retrieval_samples_only or args.mode == "retrieval":
        samples = [sample for sample in samples if sample["relevant_doc_ids"]]
    settings = get_settings()
    variants = () if args.routes_only else args.variant or VARIANTS
    if FULL in variants:
        ranker = reranker.get_reranker()
        if ranker is None or not ranker.score("如何沟通延期", ["说明变更时间和影响。"]):
            raise RuntimeError("完整组需要可用的重排模型")
        if not settings.rag_query_rewrite_enabled:
            raise RuntimeError("完整组需要启用 Query Rewrite")
    results: dict[str, dict] = {variant: {} for variant in variants}
    if args.mode != "retrieval" and not args.retrieval_samples_only:
        results[ROUTES] = {}

    index_context = nullcontext({"vector_backend": None, "embedding_model": None}) if args.routes_only else isolated_index()
    with index_context as index:
        metadata = {
            **index,
            "mode": args.mode,
            "llm_model": settings.active_model,
            "reranker": settings.rag_rerank_model if FULL in variants else None,
            "dataset_sha256": dataset_sha256(samples),
        }
        if args.resume:
            previous = json.loads((args.output / "results.json").read_text(encoding="utf-8"))
            if previous["metadata"] != metadata or previous["samples"].keys() != results.keys():
                raise ValueError("断点记录的语料、样本或运行配置不匹配")
            results = previous["samples"]
        write_results(args.output, metadata, samples, results)
        for position, sample in enumerate(samples):
            if sample["relevant_doc_ids"]:
                # Rotate first group to spread the benefit of shared query embedding cache.
                offset = position % len(variants)
                groups = (*variants[offset:], *variants[:offset])
            elif args.mode != "retrieval":
                groups = (ROUTES,)
            else:
                continue
            for group in groups:
                if args.resume and (existing := results[group].get(sample["id"])) and "retrieved_doc_ids" in existing:
                    continue
                row = {}
                results[group][sample["id"]] = row
                if args.mode != "chat" and group != ROUTES:
                    try:
                        row.update(run_retrieval(sample, group))
                    except Exception as exc:
                        row["error"] = row["retrieval_error"] = type(exc).__name__
                        print(f"{sample['id']} {group} 检索失败：{type(exc).__name__}", file=sys.stderr, flush=True)
                if args.mode != "retrieval":
                    try:
                        row.update(await run_chat(sample, group))
                    except Exception as exc:
                        row["error"] = row["chat_error"] = type(exc).__name__
                        print(f"{sample['id']} {group} 对话失败：{type(exc).__name__}", file=sys.stderr, flush=True)
            write_results(args.output, metadata, samples, results)
            print(f"{sample['id']} {position + 1}/{len(samples)}", flush=True)
    failed = any(row.get("error") for rows in results.values() for row in rows.values())
    # write_results 会反复写入进度。等全部组落盘并释放索引后，再统一评分一次。
    if args.judge:
        quality = await score_results(
            args.output / "results.json", client=client, sample_ids=[sample["id"] for sample in samples],
        )
        write_judged_results(quality, args.output, client, real=args.judge == "deepseek")
        failed = failed or any(row.get("error") for rows in quality["samples"].values() for row in rows.values())
    return int(failed)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="报告和原始指标的输出目录")
    parser.add_argument("--mode", choices=("retrieval", "chat", "both"), default="both")
    parser.add_argument("--judge", nargs="?", const="mock", choices=("mock", "deepseek"),
                        help="仅 chat/both，单独使用为模拟评分，deepseek 额外调用真实裁判并可能收费")
    parser.add_argument("--variant", choices=VARIANTS, action="append")
    parser.add_argument("--resume", action="store_true", help="从原输出目录继续未完成的检索评测")
    parser.add_argument("--low-memory-rerank", action="store_true", help="BGE 使用 2 线程，每批 1 个候选")
    parser.add_argument("--limit-per-intent", type=int, help="每类意图最多选取的样本数，用于小规模联调")
    sample_scope = parser.add_mutually_exclusive_group()
    sample_scope.add_argument("--routes-only", action="store_true", help="只测试 48 条纯路由样本，无需建立知识库索引")
    sample_scope.add_argument(
        "--retrieval-samples-only", action="store_true", help="只使用 60 条知识检索样本，可与 --mode chat 组合",
    )
    args = parser.parse_args()
    if args.judge and args.mode == "retrieval":
        parser.error("--judge 仅用于 chat 或 both 模式")
    if args.limit_per_intent is not None and args.limit_per_intent < 1:
        parser.error("--limit-per-intent 必须大于零")
    if args.variant and len(args.variant) != len(set(args.variant)):
        parser.error("--variant 不能重复")
    if args.routes_only and (args.variant or args.mode == "retrieval"):
        parser.error("--routes-only 仅用于对话评测，且无需指定检索组")
    if args.resume and (args.mode != "retrieval" or not (args.output / "results.json").is_file()):
        parser.error("--resume 需要检索模式和已有 results.json")
    if not args.resume and any((args.output / name).exists() for name in ("report.md", "results.json")):
        parser.error("请指定新的输出目录，避免覆盖之前的结果")
    if args.judge and any((args.output / name).exists() for name in QUALITY_FILES):
        parser.error("质量报告已存在，请指定新的输出目录")
    try:
        if not args.low_memory_rerank:
            return asyncio.run(run(args))
        settings = get_settings()
        if settings.rag_rerank_provider != "local_bge":
            parser.error("--low-memory-rerank 只支持本地 BGE")
        model = reranker.LocalBgeOnnxReranker(
            settings.rag_rerank_model,
            cache_dir=settings.rag_rerank_cache_dir or None,
            local_files_only=settings.rag_rerank_local_files_only,
            threads=2,
            batch_size=1,
        )
        with patch.object(reranker, "get_reranker", lambda: model):
            return asyncio.run(run(args))
    except Exception as exc:
        print(f"评测启动或写入失败：{type(exc).__name__}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
