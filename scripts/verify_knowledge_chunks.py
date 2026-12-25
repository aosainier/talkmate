"""使用生产加载器和切片器验收内置知识库。无需数据库、模型或 API Key。"""

import argparse
import sys
from collections import Counter
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.rag.chunker import chunk_document_with_parents  # noqa: E402
from app.rag.loader import KNOWLEDGE_DIR, load_directory  # noqa: E402


CATEGORIES = ("职场沟通", "面试沟通", "人际交往", "冲突处理", "情绪沟通", "商务沟通")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=KNOWLEDGE_DIR)
    args = parser.parse_args()
    skipped: list[Path] = []
    try:
        documents = load_directory(args.path, on_skip=skipped.append)
    except (OSError, ValueError) as exc:
        print(f"读取失败：{exc}", file=sys.stderr)
        return 1

    categories = Counter(document.category for document in documents)
    expected = set(CATEGORIES)
    errors = [f"空文档：{path.name}" for path in skipped]
    if not 50 <= len(documents) <= 100:
        errors.append(f"文档数量应为 50–100，实际 {len(documents)}")
    if categories.keys() != expected:
        errors.append(f"分类应为六个指定分类，缺少 {sorted(expected - categories.keys())}，额外 {sorted(categories.keys() - expected)}")

    parent_sizes: Counter[int] = Counter()
    identical = 0
    for document in documents:
        if document.source:
            errors.append(f"{document.doc_id}：内置文档声明了外部来源，无法走种子入库流程")
        chunks = chunk_document_with_parents(document)
        child_counts = Counter(chunk.parent_index for chunk in chunks)
        parent_sizes.update(child_counts.values())
        duplicates = sum(chunk.content == chunk.parent_content for chunk in chunks)
        identical += duplicates
        if len(child_counts) < 2 or duplicates:
            errors.append(f"{document.doc_id}：{len(child_counts)} 个父块，{duplicates} 个完全相同的父子块")

    parents = parent_sizes.total()
    children = sum(count * frequency for count, frequency in parent_sizes.items())
    ratio = children / parents if parents else 0
    if not 3 <= ratio <= 5:
        errors.append(f"平均每个父块应有 3–5 个子块，实际 {ratio:.2f}")

    print("、".join(f"{category} {categories[category]} 篇" for category in CATEGORIES))
    print(f"文档 {len(documents)}，父块 {parents}，子块 {children}，父子比 1:{ratio:.2f}，完全相同 {identical}")
    print(f"每个父块的子块数分布：{dict(sorted(parent_sizes.items()))}")
    for error in errors:
        print(error, file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
