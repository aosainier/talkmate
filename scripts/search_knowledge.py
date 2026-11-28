"""手动检查本机知识库的语义召回和余弦分数。"""

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.rag.store import KnowledgeSearchError, search_knowledge  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", help="待检索的沟通问题")
    args = parser.parse_args()
    try:
        hits = search_knowledge(args.query)
    except KnowledgeSearchError as exc:
        print(f"检索失败：{exc}", file=sys.stderr)
        return 1

    for hit in hits:
        heading = hit.content.splitlines()[0]
        print(f"{hit.score:.3f}  {hit.title} / {heading}")
    if not hits:
        print("知识库暂无可检索片段。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
