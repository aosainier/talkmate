"""预览或迁移指定浏览器工作区，将记录归属绑定到已注册账号。"""

import argparse
from re import fullmatch
import sys

import psycopg
from psycopg import sql

from app.core import db


_TABLES = ("chat_sessions", "user_memory", "chat_reviews", "chat_analyses", "chat_scores", "simulations")


def migrate_workspace(workspace_id: str, username: str, *, apply: bool = False) -> dict[str, int]:
    if not fullmatch(r"local-[0-9a-f]{32}", workspace_id):
        raise ValueError("请输入旧版浏览器工作区的完整标识。")
    with db.get_connection() as connection:
        target = connection.execute(
            "SELECT user_id FROM accounts WHERE username = %s FOR KEY SHARE", (username.lower(),),
        ).fetchone()
        if target is None:
            raise ValueError("目标账号不存在，请先注册。")
        source = connection.execute(
            "SELECT id FROM users WHERE id = %s FOR UPDATE", (workspace_id,),
        ).fetchone()
        if source is None:
            raise ValueError("当前数据库中没有这个旧工作区。")
        counts = {}
        for table in _TABLES:
            if apply:
                statement = sql.SQL("UPDATE {} SET user_id = %s WHERE user_id = %s").format(sql.Identifier(table))
                counts[table] = connection.execute(statement, (target[0], workspace_id)).rowcount
            else:
                statement = sql.SQL("SELECT count(*) FROM {} WHERE user_id = %s").format(sql.Identifier(table))
                counts[table] = connection.execute(statement, (workspace_id,)).fetchone()[0]
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace-id", required=True)
    parser.add_argument("--username", required=True)
    parser.add_argument("--apply", action="store_true", help="确认目标归属后执行迁移")
    args = parser.parse_args()

    try:
        counts = migrate_workspace(args.workspace_id, args.username, apply=args.apply)
    except (ValueError, db.DatabaseNotConfiguredError) as exc:
        print(exc, file=sys.stderr)
        return 1
    except psycopg.Error:
        print("工作区迁移失败，请检查 PostgreSQL 连通性和数据表初始化状态。", file=sys.stderr)
        return 1
    print("已迁移的记录数" if args.apply else "预览记录数")
    for table, count in counts.items():
        print(f"{table} {count}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
