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
    args = parser.parse_args()

    try:
        report = ingest_directory(args.path, get_embedder())
    except (OSError, ValueError, EmbeddingError, IngestError) as exc:
        print(f"入库失败：{exc}", file=sys.stderr)
        return 1

    print(f"入库完成：文档 {report.documents} 篇，片段 {report.chunks} 个，跳过 {report.skipped} 篇。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
