# pytest 会自动加载项目根目录的 conftest.py，
# 并把该文件所在目录（项目根）加入 sys.path，
# 这样测试里才能 `from app.main import app`。
#
# 共用的假模型在这里定义，测试期间替换真实客户端入口。

from contextlib import contextmanager
from functools import partial
from hashlib import shake_256
from secrets import token_urlsafe
from unittest.mock import Mock
from uuid import uuid4

import psycopg
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict

from app.agent.graph import build_graph
from app.agent.intent import INTENT_NORMAL, IntentResult
from app.core import auth, db
from app.rag.embedder import EMBEDDING_DIMENSIONS, embed_query


class FakeEmbedder:
    """用文本哈希生成确定性的 1024 维单位向量，全程离线。"""

    def __init__(self) -> None:
        # 性能断言用：记录实际发生向量化的文本，验证缓存与去重效果。
        self.embedded_texts: list[str] = []

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.embedded_texts.extend(texts)
        vectors = []
        for text in texts:
            digest = shake_256(text.encode("utf-8")).digest(EMBEDDING_DIMENSIONS)
            vectors.append([1 / 32 if byte & 1 else -1 / 32 for byte in digest])
        return vectors


@pytest.fixture
def account_client(monkeypatch):
    """Attach a synthetic session cookie, keeping request authentication and write checks active."""
    from app.api.auth import SESSION_COOKIE

    accounts = {}
    monkeypatch.setattr(auth, "find_session", accounts.get)

    def signed_in(app, user_id):
        token = token_urlsafe(32)
        accounts[token] = auth.Account(user_id=user_id, username=user_id)
        return TestClient(app, cookies={SESSION_COOKIE: token}, headers={"X-TalkMate-Request": "1"})

    return signed_in


@pytest.fixture(autouse=True)
def reset_rate_limiters():
    """每个用例前重置内存限流窗口，避免用例间互相触发 429。"""
    from app.api import auth as auth_api
    from app.api import chat as chat_api
    from app.api import interview as interview_api

    auth_api._attempts.clear()
    chat_api._chat_attempts.clear()
    interview_api._interview_attempts.clear()
    yield
    auth_api._attempts.clear()
    chat_api._chat_attempts.clear()
    interview_api._interview_attempts.clear()


@pytest.fixture(autouse=True)
def internal_tool_backend(monkeypatch):
    """普通测试使用进程内工具，MCP 用例显式开启并设置离线子进程。"""
    monkeypatch.setattr("app.agent.mcp_client.mcp_enabled", lambda: False)


@pytest.fixture(autouse=True)
def fake_embedder(monkeypatch):
    """替换 Embedding 工厂及每个导入它的消费模块，避免测试触发真实请求。

    查询向量缓存逐测试清空，避免跨测试命中导致计数断言失真。
    """
    embed_query.cache_clear()
    fake = FakeEmbedder()
    monkeypatch.setattr("app.rag.embedder.get_embedder", lambda: fake)
    monkeypatch.setattr("app.rag.public_cases.get_embedder", lambda: fake)
    monkeypatch.setattr("app.rag.supplements.get_embedder", lambda: fake)
    monkeypatch.setattr("scripts.ingest_knowledge.get_embedder", lambda: fake)
    return fake


@pytest.fixture(autouse=True)
def isolate_reranker(monkeypatch):
    """离线测试默认关闭本地 ONNX 模型加载，专测重排序的用例可注入 FakeReranker。"""
    monkeypatch.setattr("app.rag.reranker.get_reranker", lambda: None)


@pytest.fixture(autouse=True)
def isolate_public_case_search(monkeypatch):
    """普通工作流测试不读取项目公共案例，案例测试使用独立数据库。"""
    monkeypatch.setattr("app.agent.tools.search_public_cases", lambda query: [])


@pytest.fixture(autouse=True)
def fake_web_search(monkeypatch):
    """工作流测试替换 Tavily 的消费入口，适配器本身单独用模拟 HTTP 测试。"""
    search = Mock(return_value=[])
    monkeypatch.setattr("app.agent.tools.search_web", search)
    monkeypatch.setattr("mcp_server.server.search_web", search)
    return search


@pytest.fixture(autouse=True)
def fake_gap_recorder(monkeypatch):
    """工作流测试默认隔离缺口写入，数据库用例会显式使用测试表。"""
    record = Mock(return_value=True)
    monkeypatch.setattr("app.agent.tools.record_knowledge_gap", record)
    monkeypatch.setattr("mcp_server.server.save_knowledge_gap", record)
    return record


@pytest.fixture(autouse=True)
def offline_db_pool(monkeypatch):
    """单元测试不使用进程级连接池：池入口快速失败。

    API 层的读阶段作用域会因此退化为"逐查询自行获取"，未打桩的存储函数
    由各自既有的 DatabaseNotConfiguredError -> 不可用异常翻译兜底。
    连接池的真实行为由 test_db.py 的专用集成测试验证。
    """

    def _no_pool():
        raise db.DatabaseNotConfiguredError("单元测试不使用连接池。")

    monkeypatch.setattr(db, "_get_pool", _no_pool)


@pytest.fixture(scope="session")
def local_db_connection():
    """只连接显式配置的本机 PostgreSQL，整个测试会话复用一条直连。"""
    url = db.get_settings().database_url.get_secret_value()
    try:
        options = conninfo_to_dict(url)
    except psycopg.ProgrammingError:
        pytest.skip("DATABASE_URL 格式无效，跳过 PostgreSQL 集成测试。")

    loopback = {"localhost", "127.0.0.1", "::1"}
    if (
        options.get("host") not in loopback
        or options.get("hostaddr", "127.0.0.1") not in loopback
        or "service" in options
    ):
        pytest.skip("集成测试需要指向本机 PostgreSQL 的 DATABASE_URL。")

    try:
        connection = psycopg.connect(url, connect_timeout=3, autocommit=True)
    except psycopg.OperationalError:
        pytest.skip("无法连接本机 PostgreSQL，跳过集成测试。")
    with connection:
        yield connection


@contextmanager
def _temporary_schema(connection):
    schema = sql.Identifier(f"test_talkmate_{uuid4().hex}")
    connection.execute(sql.SQL("CREATE SCHEMA {}").format(schema))
    try:
        yield schema
    finally:
        connection.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(schema))


@contextmanager
def _schema_connection(connection, schema, *, force_rollback=False):
    with connection.transaction(force_rollback=force_rollback):
        connection.execute(sql.SQL("SET LOCAL search_path TO {}").format(schema))
        yield connection


@pytest.fixture(scope="session")
def shared_db_schema(local_db_connection):
    """普通集成测试共用一个已初始化、没有业务数据的 schema。"""
    with _temporary_schema(local_db_connection) as schema:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(db, "get_connection", partial(_schema_connection, local_db_connection, schema))
            db.init_db()
        yield schema


@pytest.fixture
def isolated_db(local_db_connection, shared_db_schema, monkeypatch):
    """每个用例结束时回滚，单次业务事务用保存点隔离失败。"""
    @contextmanager
    def isolated_connection():
        with local_db_connection.transaction():
            yield local_db_connection

    monkeypatch.setattr(db, "get_connection", isolated_connection)
    with _schema_connection(local_db_connection, shared_db_schema, force_rollback=True):
        yield isolated_connection


@pytest.fixture
def fresh_schema_db(local_db_connection, monkeypatch):
    """迁移、空库初始化和跨进程场景使用独立 schema 与真实提交。"""
    with _temporary_schema(local_db_connection) as schema:
        connect = partial(_schema_connection, local_db_connection, schema)
        monkeypatch.setattr(db, "get_connection", connect)
        yield connect


@pytest.fixture
def chat_db(isolated_db, monkeypatch):
    """接通聊天、记忆与面试准备存储（含 LangGraph Checkpoint）的真实 PostgreSQL 测试事务。"""
    monkeypatch.setattr("app.chat.store.get_connection", isolated_db)
    monkeypatch.setattr("app.memory.store.get_connection", isolated_db)
    monkeypatch.setattr("app.interview.store.get_connection", isolated_db)
    monkeypatch.setattr("app.interview.checkpointer.get_connection", isolated_db)
    return isolated_db


class FakeLLM:
    """测试用假 LLM：离线替代真实 API，零成本。

    - invoke()：扮演工作流节点用的聊天模型，记录收到的完整消息，
      返回固定回复；
    - with_structured_output(schema)：扮演结构化输出包装。
      返回值按 schema 类型在 structured_results 里预设；
      未预设的 schema 返回 None（调用方应自行兜底）。
    """

    def __init__(
        self,
        structured: dict | None = None,
        structured_error: Exception | dict | None = None,
        reply: str = "fake-reply",
        replies: list | None = None,
        chat_error: Exception | None = None,
    ):
        self.structured_results = dict(structured or {})
        # 默认意图：普通交流、高置信度 —— 让默认测试路径可预期
        self.structured_results.setdefault(
            IntentResult,
            IntentResult(intent=INTENT_NORMAL, confidence=0.9, reason="默认假意图"),
        )
        # 异常注入：传 Exception 对所有 schema 生效；
        # 传 {schema类型: Exception} 可精确指定只让某类判断失败
        self.structured_error = structured_error
        self.reply = reply
        # replies: 依次弹出的聊天回复序列（模拟"先请求工具、再给最终回答"等多轮行为）；
        # 序列耗尽后回落到 reply
        self.replies = list(replies) if replies else None
        # chat_error: 聊天生成（invoke）时抛出，模拟模型调用层故障 -> 接口层 502
        self.chat_error = chat_error
        self.chat_inputs = []  # 聊天节点每次收到的完整消息列表
        self.structured_calls = {}  # {schema类型: 调用次数}
        self.structured_inputs = {}  # {schema类型: [每次结构化调用收到的消息列表]}

    def bind_tools(self, tools):
        """兼容 bind_tools 调用：测试中忽略工具绑定，返回自身。"""
        return self

    def error_for(self, schema) -> Exception | None:
        err = self.structured_error
        if isinstance(err, dict):
            return err.get(schema)
        return err

    def invoke(self, messages, *args, **kwargs):
        self.chat_inputs.append(list(messages))
        if self.chat_error is not None:
            raise self.chat_error
        if self.replies:
            return self.replies.pop(0)
        return AIMessage(content=self.reply)

    def with_structured_output(self, schema):
        return _FakeStructured(self, schema)


class _FakeStructured:
    """with_structured_output 返回的可调用包装。"""

    def __init__(self, parent: FakeLLM, schema):
        self._parent = parent
        self._schema = schema

    def invoke(self, messages, *args, **kwargs):
        self._parent.structured_calls[self._schema] = (
            self._parent.structured_calls.get(self._schema, 0) + 1
        )
        self._parent.structured_inputs.setdefault(self._schema, []).append(list(messages))
        err = self._parent.error_for(self._schema)
        if err is not None:
            raise err
        preset = self._parent.structured_results.get(self._schema)
        # 列表形式支持多轮序列（如第一轮普通交流、第二轮聊天复盘），依次弹出
        if isinstance(preset, list):
            return preset.pop(0) if preset else None
        return preset


@pytest.fixture
def make_fake_llm(monkeypatch):
    """工厂 fixture：make_fake_llm(**fake参数) -> 配好 FakeLLM 的实例。

    只做 get_llm 的替换（所有消费模块都要补 patch 行），不构建图。
    接口测试（app 已有进程级单例图）与直连图测试共用这套替换逻辑。
    """

    def _make(**fake_kwargs):
        fake = FakeLLM(**fake_kwargs)
        monkeypatch.setattr("app.agent.nodes.get_llm", lambda: fake)
        monkeypatch.setattr("app.agent.intent.get_llm", lambda: fake)
        monkeypatch.setattr("app.agent.judgments.get_llm", lambda: fake)
        monkeypatch.setattr("app.agent.memory.get_llm", lambda: fake)
        monkeypatch.setattr("app.agent.review.get_llm", lambda: fake)
        monkeypatch.setattr("app.agent.analysis.get_llm", lambda: fake)
        monkeypatch.setattr("app.agent.scoring.get_llm", lambda: fake)
        monkeypatch.setattr("app.agent.simulation.get_llm", lambda: fake)
        monkeypatch.setattr("app.agent.coaching.get_llm", lambda: fake)
        monkeypatch.setattr("app.rag.query_rewrite.get_llm", lambda: fake)
        monkeypatch.setattr("app.interview.resume_parser.get_llm", lambda: fake)
        monkeypatch.setattr("app.interview.jd_matcher.get_llm", lambda: fake)
        monkeypatch.setattr("app.interview.github_analyzer.get_llm", lambda: fake)
        monkeypatch.setattr("app.interview.workflow.get_llm", lambda: fake)
        return fake

    return _make


@pytest.fixture
def make_graph(make_fake_llm):
    """工厂 fixture：make_graph(**fake参数) -> (编译后的图, fake实例)。"""

    def _make(**fake_kwargs):
        fake = make_fake_llm(**fake_kwargs)
        return build_graph(), fake

    return _make
