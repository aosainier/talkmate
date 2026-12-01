"""按用户和会话预览或删除复盘、分析、评分和已结束的模拟练习。"""

import argparse
import sys

from app.chat.store import ChatStorageUnavailable, SessionNotFound, delete_archives, preview_archives


_LABELS = {"reviews": "复盘", "analyses": "分析", "scores": "评分", "simulations": "已结束的模拟练习"}


def _identifier(value: str) -> str:
    if not 1 <= len(value) <= 128 or "\x00" in value:
        raise argparse.ArgumentTypeError("标识须为 1～128 个字符，且不能包含 NUL。")
    return value


def _print_counts(counts: dict[str, int]) -> None:
    for kind, label in _LABELS.items():
        print(f"{label} {counts[kind]} 条")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user-id", required=True, type=_identifier, help="会话所属用户")
    parser.add_argument("--thread-id", required=True, type=_identifier, help="要清理的会话")
    parser.add_argument("--apply", action="store_true", help="预览后要求确认并执行永久删除")
    args = parser.parse_args(argv)

    try:
        snapshot = preview_archives(args.thread_id, args.user_id)
        print(f"预览用户 {args.user_id!r} 的会话 {args.thread_id!r}")
        counts = {kind: len(ids) for kind, ids in snapshot.items()}
        _print_counts(counts)
        if not args.apply or not any(counts.values()):
            return 0

        confirmation = input("删除后不可恢复。输入 DELETE 确认：")
        if confirmation != "DELETE":
            print("已取消删除。", file=sys.stderr)
            return 1

        deleted = delete_archives(args.thread_id, args.user_id, snapshot)
        print("实际删除数量")
        _print_counts(deleted)
        return 0
    except (EOFError, KeyboardInterrupt):
        print("已取消操作。", file=sys.stderr)
    except SessionNotFound:
        print("会话不存在或归属不匹配。", file=sys.stderr)
    except ChatStorageUnavailable:
        print("存档暂时不可用，请检查 PostgreSQL 连通性及初始化状态。", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
