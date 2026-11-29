"""查看本机 PostgreSQL 已记录的知识缺口和处理状态。"""

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.rag.store import KnowledgeGapStoreError, list_knowledge_gaps  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=50, help="最多显示的记录数")
    parser.add_argument("--open", action="store_true", help="仅显示待补充的缺口")
    args = parser.parse_args()
    if args.limit <= 0:
        parser.error("--limit 必须为正整数")

    try:
        gaps = list_knowledge_gaps(args.limit, only_open=args.open)
    except KnowledgeGapStoreError as exc:
        print(f"{exc} 请先确认 PostgreSQL 可用并运行 init_db()。", file=sys.stderr)
        return 1

    if not gaps:
        print("暂无知识缺口记录。")
    for gap in gaps:
        print(f"{gap.id}\t{gap.status}\t{gap.source}\t{gap.created_at.isoformat()}\t{gap.question}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
