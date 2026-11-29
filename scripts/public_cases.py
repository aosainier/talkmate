"""在本地提交、人工审核或撤回脱敏的公共经验案例。"""

import argparse
import sys
from pathlib import Path
from uuid import UUID

from app.rag.public_cases import (
    PublicCaseConflict,
    PublicCaseNotFound,
    PublicCaseUnavailable,
    list_pending_cases,
    review_case,
    submit_case,
    withdraw_case,
)


def main() -> int:
    """由本地受信任操作者执行经授权的提交和人工审核。"""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)

    submit = commands.add_parser("submit", help="提交本人已确认学习案例的脱敏摘要")
    submit.add_argument("memory_id", type=UUID)
    submit.add_argument("--user-id", required=True)
    submit.add_argument("--revision", type=int, required=True)
    submit.add_argument("--summary-file", type=Path, required=True, help="UTF-8 脱敏摘要文件")
    submit.add_argument("--consent", action="store_true", help="已获用户对这份摘要的明确授权")
    submit.add_argument("--deidentified", action="store_true", help="提交方已检查脱敏")

    commands.add_parser("pending", help="查看人工审核队列")
    approve = commands.add_parser("approve", help="批准并向量化脱敏摘要")
    approve.add_argument("case_id", type=UUID)
    approve.add_argument("--verified-deidentified", action="store_true", help="审核员已复核内容和脱敏")
    reject = commands.add_parser("reject", help="拒绝待审案例")
    reject.add_argument("case_id", type=UUID)
    withdraw = commands.add_parser("withdraw", help="撤回本人的公共授权")
    withdraw.add_argument("case_id", type=UUID)
    withdraw.add_argument("--user-id", required=True)

    args = parser.parse_args()
    try:
        if args.action == "submit":
            case = submit_case(
                args.user_id, args.memory_id, args.revision, args.summary_file.read_text(encoding="utf-8-sig"),
                consent=args.consent, deidentified=args.deidentified,
            )
        elif args.action == "pending":
            pending = list_pending_cases()
            for case in pending:
                print(f"{case.id}\t{case.status}\t{case.summary}")
            if not pending:
                print("暂无待审公共案例。")
            return 0
        elif args.action == "withdraw":
            withdraw_case(args.user_id, args.case_id)
            print("公共使用授权已撤回。")
            return 0
        else:
            case = review_case(
                args.case_id, approve=args.action == "approve",
                verified_deidentified=getattr(args, "verified_deidentified", False),
            )
    except (PublicCaseConflict, PublicCaseNotFound, PublicCaseUnavailable) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except (OSError, UnicodeError):
        print("无法读取摘要文件，请检查路径和 UTF-8 编码。", file=sys.stderr)
        return 1

    print(f"{case.id}\t{case.status}\t{case.summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
