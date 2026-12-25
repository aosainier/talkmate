"""运行离线接口与 Agent 端到端验收（强制阻断外网连接，存在跳过用例即视为未通过）。"""

import sys
from pathlib import Path

import pytest


class AcceptanceReport:
    """记录跳过的用例，以区分全通过与缺少本机数据库。"""

    def __init__(self) -> None:
        self.skipped = False

    def pytest_runtest_logreport(self, report) -> None:
        if report.skipped:
            self.skipped = True


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    report = AcceptanceReport()
    external_attempts = 0
    local_hosts = {"127.0.0.1", "::1", "localhost"}

    def block_external_connections(event, args):
        nonlocal external_attempts
        if event == "socket.connect":
            address = args[1]
            outside = isinstance(address, tuple) and address[0] not in local_hosts
        elif event == "socket.getaddrinfo":
            outside = args[0] is not None and args[0] not in local_hosts
        else:
            return
        if outside:
            external_attempts += 1
            raise RuntimeError("离线验收只允许本机网络连接。")

    sys.addaudithook(block_external_connections)
    result = pytest.main([
        "-q", "-rs", str(root / "tests/test_api_contract.py"), str(root / "tests/test_agent_e2e.py"),
    ], plugins=[report])
    print(f"外部 Python 网络尝试次数 {external_attempts}")
    if result != pytest.ExitCode.OK:
        return int(result)
    if report.skipped or external_attempts:
        print("离线验收未通过，请检查本机 PostgreSQL 连通性及上述结果。", file=sys.stderr)
        return int(pytest.ExitCode.TESTS_FAILED)
    return int(pytest.ExitCode.OK)


if __name__ == "__main__":
    sys.exit(main())
