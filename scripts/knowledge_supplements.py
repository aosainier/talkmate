"""从本地补充知识缺口，并由人工审核冻结的资料后发布。"""

import argparse
import sys
from pathlib import Path

from app.rag.embedder import EmbeddingError
from app.rag.loader import load_document
from app.rag.store import IngestError
from app.rag.supplements import (
    SupplementError,
    approve_supplement,
    get_supplement,
    publish_supplement,
    stage_supplement,
)


def main() -> int:
    """把待审资料的创建、人工审核和向量发布分成独立命令。"""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)

    stage = commands.add_parser("stage", help="为指定缺口保存待审资料")
    stage.add_argument("gap_id", type=int)
    stage.add_argument("file", type=Path, help="UTF-8 Markdown 或纯文本")
    source = stage.add_mutually_exclusive_group(required=True)
    source.add_argument("--source-url", help="外部资料的 HTTP(S) 来源")
    source.add_argument("--local-source", help="可追溯的本地资料名称")

    show = commands.add_parser("show", help="查看资料快照、来源和审核状态")
    show.add_argument("supplement_id", type=int)
    approve = commands.add_parser("approve", help="标记人工审核通过")
    approve.add_argument("supplement_id", type=int)
    approve.add_argument("--reviewer", required=True, help="实际核验内容与来源的审核人")
    publish = commands.add_parser("publish", help="向量化并发布已审核资料")
    publish.add_argument("supplement_id", type=int)

    args = parser.parse_args()
    try:
        if args.action == "stage":
            if args.file.suffix.lower() not in {".md", ".txt"}:
                raise SupplementError("请提供 Markdown 或纯文本文件。")
            document = load_document(args.file)
            if document is None:
                raise SupplementError("资料文件没有可审核的正文。")
            record = stage_supplement(
                args.gap_id,
                document,
                source_kind="external" if args.source_url is not None else "local",
                source_ref=args.source_url if args.source_url is not None else args.local_source,
            )
        elif args.action == "show":
            record = get_supplement(args.supplement_id)
            print(f"{record.title}\n来源 {record.source_ref}\n审核人 {record.reviewed_by or '待审核'}\n\n{record.content}")
        elif args.action == "approve":
            record = approve_supplement(args.supplement_id, reviewer=args.reviewer)
        else:
            record = publish_supplement(args.supplement_id)
    except (OSError, ValueError, IngestError, EmbeddingError, SupplementError) as exc:
        print(f"操作失败：{exc}", file=sys.stderr)
        return 1

    print(f"资料 {record.id} · 缺口 {record.gap_id} · {record.status}")
    if record.published_document_pk is not None:
        print(f"发布文档 {record.doc_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
