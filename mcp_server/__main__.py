"""TalkMate stdio MCP 服务启动入口：解析进程级用户绑定参数并以标准输入输出运行。"""

from argparse import ArgumentParser

from mcp_server.server import create_server


def main() -> None:
    """启动本地 stdio MCP 工具服务；传入 --user-id 时将该进程绑定到指定用户记忆作用域。"""
    parser = ArgumentParser(description="运行 TalkMate MCP 工具服务（stdio）。")
    parser.add_argument("--user-id", help="绑定此进程可查询的个人记忆归属。")
    args = parser.parse_args()
    try:
        server = create_server(user_id=args.user_id)
    except ValueError as exc:
        parser.error(str(exc))
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
