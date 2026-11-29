"""解析受信任的进程启动参数，通过标准输入输出运行工具服务。"""

from argparse import ArgumentParser

from mcp_server.server import create_server


def main() -> None:
    """启动本地 MCP 服务，可为该进程绑定个人记忆的归属。"""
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
