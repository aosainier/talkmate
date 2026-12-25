"""Cookie and ownership regression tests using synthetic accounts and data."""

from dataclasses import replace
from datetime import datetime, timezone
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from app.agent.memory import CandidateObservation
from app.api import memory as memory_api
from app.chat.store import SessionHistory, SessionNotFound, StoredMessage
from app.core.config import Settings
from app.main import create_app
from app.memory import store


THREAD_ID = "fixture-thread"
MEMORY_ID = UUID("00000000-0000-4000-8000-000000000001")
MISSING_ID = UUID("00000000-0000-4000-8000-000000000002")
OWNER = "fixture-owner"
OTHER = "fixture-other"


MEMORY_RESOURCE_ROUTES = [
    ("GET", f"/api/memory/{MEMORY_ID}", None),
    ("POST", f"/api/memory/{MEMORY_ID}/confirm", {"revision": 0}),
    ("POST", f"/api/memory/{MEMORY_ID}/reject", {"revision": 0}),
    ("POST", f"/api/memory/{MEMORY_ID}/modify", {"revision": 0, "observation": "合成更正"}),
    ("DELETE", f"/api/memory/{MEMORY_ID}", None),
]
PRIVATE_ROUTES = [
    ("POST", "/api/chat", {"thread_id": THREAD_ID, "message": "合成消息"}),
    ("GET", "/api/chat/sessions", None),
    *(("GET", f"/api/chat/{THREAD_ID}/{kind}", None)
      for kind in ("history", "reviews", "analyses", "scores", "simulations")),
    ("POST", f"/api/chat/{THREAD_ID}/memory/candidates", None),
    ("GET", "/api/memory", None),
    *MEMORY_RESOURCE_ROUTES,
]


@pytest.mark.parametrize(("method", "path", "body"), PRIVATE_ROUTES)
def test_private_route_requires_cookie_even_with_legacy_demo_enabled(monkeypatch, method, path, body):
    monkeypatch.setattr("app.api.auth.get_settings", lambda: Settings(allow_legacy_demo=True))
    with TestClient(create_app(), headers={"X-TalkMate-Request": "1"}) as client:
        response = client.request(method, path, json=body)
    assert response.status_code == 401


def test_memory_routes_scope_reads_and_writes_to_the_cookie_account(account_client, monkeypatch):
    original = store.MemoryRecord(
        id=MEMORY_ID, thread_id=THREAD_ID, topic="合成主题", observation="合成观察",
        kind="observation", status="candidate", revision=0, revision_history=[],
        updated_at=datetime.now(timezone.utc),
    )
    records = {}

    def read_history(thread_id, user_id, *, require_existing):
        assert require_existing
        if (thread_id, user_id) != (THREAD_ID, OWNER):
            raise SessionNotFound
        return SessionHistory(1, [StoredMessage("user", "合成消息")])

    def get_memory(user_id, memory_id):
        try:
            return records[user_id, memory_id]
        except KeyError:
            raise store.MemoryNotFound from None

    def create_proposal(user_id, thread_id, revision, topic, observation):
        assert (user_id, thread_id, revision) == (OWNER, THREAD_ID, 1)
        record = replace(original, topic=topic, observation=observation)
        records[user_id, record.id] = record
        return record

    def apply_review(user_id, record, *, action, reason, **update):
        assert records[user_id, record.id] == record
        updated = replace(record, revision=record.revision + 1, **update)
        records[user_id, record.id] = updated
        return updated

    def delete_memory(user_id, memory_id):
        get_memory(user_id, memory_id)
        del records[user_id, memory_id]

    monkeypatch.setattr(memory_api, "read_history", read_history)
    monkeypatch.setattr(memory_api, "extract_observation", lambda _: CandidateObservation(
        topic=original.topic, observation=original.observation, evidence="合成消息",
    ))
    monkeypatch.setattr(store, "find_proposal", lambda user, *_: records.get((user, MEMORY_ID)))
    monkeypatch.setattr(store, "create_proposal", create_proposal)
    monkeypatch.setattr(store, "get_memory", get_memory)
    monkeypatch.setattr(store, "apply_review", apply_review)
    monkeypatch.setattr(store, "supersede_conflicting_memories", lambda *_: [])
    monkeypatch.setattr(store, "delete_memory", delete_memory)
    monkeypatch.setattr(store, "list_confirmed_memories", lambda user: [
        record for (owner, _), record in records.items() if owner == user and record.status == "confirmed"
    ])

    app = create_app()
    proposal = f"/api/chat/{THREAD_ID}/memory/candidates"
    path = f"/api/memory/{MEMORY_ID}"
    with account_client(app, OWNER) as owner, account_client(app, OTHER) as other:
        assert other.post(proposal).status_code == 404
        assert records == {}
        assert owner.post(proposal).status_code == 200

        before = dict(records)
        for method, target, body in MEMORY_RESOURCE_ROUTES:
            assert other.request(method, target, json=body).status_code == 404
        assert records == before
        assert owner.get(f"/api/memory/{MISSING_ID}").status_code == 404

        rejected = owner.post(f"{path}/reject", json={"revision": 0})
        assert rejected.json()["memory"]["status"] == "rejected"
        modified = owner.post(f"{path}/modify", json={"revision": 1, "observation": "合成更正"})
        assert modified.json()["memory"]["observation"] == "合成更正"
        confirmed = owner.post(f"{path}/confirm", json={"revision": 2})
        assert confirmed.json()["memory"]["status"] == "confirmed"
        assert owner.get(path).json()["memory"] == confirmed.json()["memory"]
        assert owner.get("/api/memory").json() == [confirmed.json()["memory"]]
        assert other.get("/api/memory", params={"user_id": OWNER}).json() == []

        assert owner.delete(path).json() == {"deleted": True}
        assert owner.get(path).status_code == 404
        assert owner.delete(path).status_code == 404
