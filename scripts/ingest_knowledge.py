"""将本地种子文档通过真实百炼 Embedding 向量化并入库，供手动执行。"""

import argparse
import sys
from pathlib import Path

# 兼容从项目根目录直接执行 uv run python scripts/ingest_knowledge.py。
if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.rag.embedder import EmbeddingError, get_embedder  # noqa: E402
from app.rag.loader import KNOWLEDGE_DIR  # noqa: E402
from app.rag.store import IngestError, ingest_directory  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=KNOWLEDGE_DIR, help="知识文档目录")
    parser.add_argument("--trusted-local", action="store_true", help="确认自定义目录中的未标注资料均为可信本地资料")
    args = parser.parse_args()

    try:
        if args.path.resolve() != KNOWLEDGE_DIR.resolve() and not args.trusted_local:
            raise IngestError("自定义目录仅供可信本地资料使用，请确认来源后加 --trusted-local。外部资料须走审核流程。")
        report = ingest_directory(args.path, get_embedder())
    except (OSError, ValueError, EmbeddingError, IngestError) as exc:
        print(f"入库失败：{exc}", file=sys.stderr)
        return 1

    print(f"入库完成：文档 {report.documents} 篇，片段 {report.chunks} 个，跳过 {report.skipped} 篇。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
