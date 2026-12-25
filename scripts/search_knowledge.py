"""手动检查本机知识库的多模式召回、重排分数与父块引用溯源。"""

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.rag.store import KnowledgeSearchError, build_citations, search_knowledge  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", help="待检索的沟通问题")
    parser.add_argument(
        "--mode",
        choices=("vector", "hybrid", "hybrid_rerank"),
        default=None,
        help="覆盖检索模式（默认读取配置 RAG_RETRIEVAL_MODE）",
    )
    parser.add_argument("--top-k", type=int, default=4, help="返回的父块数量上限")
    args = parser.parse_args()
    try:
        hits = search_knowledge(args.query, top_k=args.top_k, mode=args.mode)
    except KnowledgeSearchError as exc:
        print(f"检索失败：{exc}", file=sys.stderr)
        return 1

    citations = build_citations(hits)
    for hit, citation in zip(hits, citations, strict=False):
        source = hit.retrieval_source or "vector"
        heading = citation.get("section_heading") or hit.content.splitlines()[0]
        print(
            f"{hit.score:.3f} [{source}] 父块#{citation['parent_id']}  "
            f"《{hit.title}》 / {heading}"
        )
    if not hits:
        print("知识库暂无可检索片段。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
