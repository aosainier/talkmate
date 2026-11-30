"""在隔离的本机数据库验证公共案例授权、向量检索和聊天使用边界。"""

from unittest.mock import Mock
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.agent import mcp_client
from app.agent.intent import INTENT_PROBLEM_SOLVING, IntentResult
from app.chat import store as chat_store
from app.core import db
from app.memory import store as memory_store
from app.rag import public_cases
from app.rag.web_search import WebSearchHit


SUMMARY = "发言前选出最需要听众记住的一个要点，再用一个例子帮助理解。"
PRIVATE = "我和同事私下讨论时，提到了一个只有我们知道的细节。"


@pytest.fixture
def cases_db(isolated_db, monkeypatch):
    for module in (chat_store, memory_store, public_cases):
        monkeypatch.setattr(module, "get_connection", isolated_db)
    db.init_db()
    return isolated_db


def _memory(*, owner="owner", kind="learning_case", status="confirmed"):
    thread = uuid4().hex
    chat_store.append_turn(thread, owner, 0, "我想练习发言。", "可以一起练。")
    candidate = memory_store.create_proposal(owner, thread, 1, "发言", PRIVATE)
    return memory_store.apply_review(
        owner, candidate, status=status, kind=kind, topic="发言", observation=PRIVATE,
        action={"candidate": "modify", "confirmed": "confirm", "rejected": "reject"}[status], reason=None,
    )


def _submit(record, **options):
    args = dict(consent=True, deidentified=True, summary=SUMMARY, revision=record.revision)
    return public_cases.submit_case("owner", record.id, **(args | options))


def test_only_owner_confirmed_learning_case_and_explicit_consent_can_enter_queue(cases_db):
    for record in (_memory(kind="observation"), _memory(status="candidate"), _memory(status="rejected")):
        with pytest.raises(public_cases.PublicCaseConflict, match="已确认的学习案例"):
            _submit(record)

    with pytest.raises(public_cases.PublicCaseNotFound):
        _submit(_memory(owner="other-owner"))
    record = _memory()
    for options in (
        {"consent": False}, {"deidentified": False}, {"revision": record.revision - 1},
        {"summary": PRIVATE}, {"summary": SUMMARY + "联系邮箱 test@example.org。"},
    ):
        with pytest.raises(public_cases.PublicCaseConflict):
            _submit(record, **options)
    assert public_cases.list_pending_cases() == []


def test_pending_and_rejected_cases_never_embed_and_approved_text_is_retrieved(
    cases_db, fake_embedder, monkeypatch,
):
    embed = Mock(side_effect=fake_embedder.embed_texts)
    monkeypatch.setattr(public_cases, "get_embedder", lambda: Mock(embed_texts=embed))
    record = _memory()
    approved = _submit(record)
    assert approved == _submit(record)
    rejected = _submit(_memory(), summary="结束前复述双方已经确认的事项，并约定下一次沟通时间。")
    assert {item.id for item in public_cases.list_pending_cases()} == {approved.id, rejected.id}
    assert public_cases.search_public_cases(SUMMARY) == []
    with pytest.raises(public_cases.PublicCaseConflict, match="人工检查"):
        public_cases.review_case(approved.id, approve=True)
    assert public_cases.review_case(rejected.id, approve=False).status == "rejected"
    embed.assert_not_called()

    assert public_cases.review_case(approved.id, approve=True, verified_deidentified=True).status == "approved"
    embed.assert_called_once_with([SUMMARY])
    with cases_db() as connection:
        assert connection.execute(
            "SELECT embedding_normalized FROM public_cases WHERE id = %s", (approved.id,),
        ).fetchone() == (True,)
    assert public_cases.search_public_cases(SUMMARY) == [SUMMARY]
    assert public_cases.search_public_cases("完全不同的主题") == []
    assert public_cases.search_public_cases(rejected.summary) == []
    with pytest.raises(public_cases.PublicCaseConflict, match="待审"):
        public_cases.review_case(approved.id, approve=True, verified_deidentified=True)
    with pytest.raises(public_cases.PublicCaseNotFound):
        public_cases.withdraw_case("other-owner", approved.id)
    memory_store.delete_memory("owner", record.id)
    assert public_cases.search_public_cases(SUMMARY) == []
    with cases_db() as connection:
        assert connection.execute("SELECT status, embedding FROM public_cases").fetchall() == [("rejected", None)]


def test_approval_failure_and_concurrent_withdrawal_cannot_publish(cases_db, fake_embedder, monkeypatch):
    case = _submit(_memory())
    monkeypatch.setattr(public_cases, "get_embedder", lambda: Mock(embed_texts=Mock(return_value=[[1]])))
    with pytest.raises(public_cases.PublicCaseUnavailable, match="维度"):
        public_cases.review_case(case.id, approve=True, verified_deidentified=True)
    assert public_cases.list_pending_cases() == [case]

    def withdraw_during_embedding(texts):
        public_cases.withdraw_case("owner", case.id)
        return fake_embedder.embed_texts(texts)

    monkeypatch.setattr(public_cases, "get_embedder", lambda: Mock(embed_texts=withdraw_during_embedding))
    with pytest.raises(public_cases.PublicCaseConflict, match="撤回"):
        public_cases.review_case(case.id, approve=True, verified_deidentified=True)
    assert public_cases.search_public_cases(SUMMARY) == []


@pytest.mark.parametrize("use_mcp", [False, True])
def test_public_case_is_an_internal_hint_and_preserves_web_fallback(
    cases_db, make_graph, monkeypatch, fake_web_search, use_mcp,
):
    record = _memory()
    case = _submit(record)
    public_cases.review_case(case.id, approve=True, verified_deidentified=True)
    monkeypatch.setattr("app.agent.tools.search_public_cases", public_cases.search_public_cases)
    monkeypatch.setattr("app.agent.tools.search_knowledge", lambda query: [])
    monkeypatch.setattr(mcp_client, "mcp_enabled", lambda: use_mcp)
    monkeypatch.setattr(mcp_client, "call_tool", Mock(return_value={"status": "miss", "hits": []}))
    fake_web_search.return_value = [WebSearchHit("沟通练习指南", "https://example.org/guide", "先明确沟通目标。")]
    graph, fake = make_graph(
        structured={IntentResult: IntentResult(intent=INTENT_PROBLEM_SOLVING, confidence=1, reason="测试")},
        replies=[
            AIMessage(content="", tool_calls=[{
                "name": "query_communication_knowledge", "args": {"topic": SUMMARY}, "id": "lookup",
            }]),
            AIMessage(content="可以先明确发言目标。"),
        ],
    )
    result = graph.invoke(
        {"messages": [HumanMessage(content="怎么准备发言？")]},
        {"configurable": {"thread_id": "public-case"}},
    )
    query, web = [message for message in result["messages"] if isinstance(message, ToolMessage)]
    assert query.artifact["status"] == "miss"
    assert query.artifact["public_case_hints"] == [SUMMARY]
    assert "https://example.org/guide" in web.content
    fake_web_search.assert_called_once()
    prompt = fake.chat_inputs[-1][0].content
    assert SUMMARY in prompt and "备用思考路径" in prompt and "不引用、不转述" in prompt
    assert PRIVATE not in prompt and str(record.id) not in prompt and str(case.id) not in prompt
