import asyncio

from scripts import evaluate_talkmate


def test_route_only_misclassification_cannot_query_live_index(monkeypatch):
    """误路由到检索时，纯路由评测仍必须使用空索引。"""
    def unexpected_retrieval(*args, **kwargs):
        raise AssertionError("纯路由评测尝试访问知识索引")

    async def simulate_misclassification(sample, search, *, rewrite):
        assert not rewrite
        assert search("随意输入") == []
        return {"intent": "问题解决", "tool_errors": []}

    monkeypatch.setattr(evaluate_talkmate, "retrieve", unexpected_retrieval)
    monkeypatch.setattr(evaluate_talkmate, "evaluate_chat", simulate_misclassification)

    result = asyncio.run(evaluate_talkmate.run_chat({}, evaluate_talkmate.ROUTES))
    assert result["actual_intent"] == "问题解决"
