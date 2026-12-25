"""验证模块 4：长期记忆时间衰减权重、冲突检测覆盖与前端编辑/删除接口（Mock 测试）。"""

from datetime import datetime, timedelta, timezone
from unittest.mock import Mock
from uuid import uuid4

from app.main import create_app
from app.memory import store
from app.memory.lifecycle import (
    compute_time_decay_weight,
    detect_conflicting_memories,
    rank_observations_with_decay,
)


def _record(*, topic: str, observation: str, days_ago: float = 0, status: str = "confirmed", revision: int = 1):
    return store.MemoryRecord(
        id=uuid4(),
        thread_id="t-mem",
        topic=topic,
        observation=observation,
        kind="observation",
        status=status,  # type: ignore[arg-type]
        revision=revision,
        revision_history=[],
        updated_at=datetime(2026, 12, 25, 12, 0, 0, tzinfo=timezone.utc) - timedelta(days=days_ago),
    )


def test_time_decay_weight_curve_and_floor():
    now = datetime(2026, 12, 25, 12, 0, 0, tzinfo=timezone.utc)
    assert compute_time_decay_weight(now, now=now) == 1.0
    assert compute_time_decay_weight(now - timedelta(days=30), now=now) == 0.5
    assert compute_time_decay_weight(now - timedelta(days=60), now=now) == 0.25
    assert compute_time_decay_weight(now - timedelta(days=365), now=now) == 0.2


def test_detect_conflicting_memories_same_topic_and_exclusive_slot():
    old_role = _record(topic="目标岗位", observation="当前目标岗位是前端开发工程师。")
    old_city = _record(topic="目标城市", observation="希望在上海工作。")
    unrelated = _record(topic="沟通节奏", observation="讨论延期时先说明新时间。")

    # 跨主题名但同属互斥槽位（目标岗位 vs 求职方向）应识别为冲突
    conflicts = detect_conflicting_memories(
        "求职方向",
        "我已转向 AI 应用后端工程师岗位。",
        [old_role, old_city, unrelated],
    )
    assert [item.id for item in conflicts] == [old_role.id]

    # 同主题不同观察也识别为冲突
    same_topic_conflicts = detect_conflicting_memories(
        "沟通节奏",
        "讨论延期时先说明风险再给备选排期。",
        [old_role, unrelated],
    )
    assert [item.id for item in same_topic_conflicts] == [unrelated.id]


def test_rank_observations_with_decay_prefers_fresher_records():
    now = datetime(2026, 12, 25, 12, 0, 0, tzinfo=timezone.utc)
    stale_a = _record(topic="沟通", observation="旧沟通偏好", days_ago=90)
    fresh_b = _record(topic="汇报", observation="新汇报偏好", days_ago=1)
    stale_c = _record(topic="延期", observation="旧延期偏好", days_ago=60)
    fresh_d = _record(topic="面试", observation="新面试偏好", days_ago=2)

    ranked = rank_observations_with_decay(
        [stale_a, fresh_b, stale_c, fresh_d],
        "这次面试想沟通一下项目延期和向上汇报。",
        now=now,
        limit=3,
    )
    assert ranked == ["新汇报偏好", "新面试偏好", "旧延期偏好"]


def test_memory_api_confirm_supersede_update_and_delete(account_client, monkeypatch):
    superseded_id = uuid4()
    now = datetime.now(timezone.utc)
    candidate = store.MemoryRecord(
        id=uuid4(),
        thread_id="t-1",
        topic="目标岗位",
        observation="计划求职 AI 后端工程师。",
        kind="observation",
        status="candidate",
        revision=0,
        revision_history=[],
        updated_at=now,
    )
    confirmed = store.MemoryRecord(
        id=candidate.id,
        thread_id="t-1",
        topic="目标岗位",
        observation="计划求职 AI 后端工程师。",
        kind="observation",
        status="confirmed",
        revision=1,
        revision_history=[],
        updated_at=now,
    )
    edited = store.MemoryRecord(
        id=candidate.id,
        thread_id="t-1",
        topic="目标岗位",
        observation="计划主攻 Python / FastAPI AI 后端。",
        kind="observation",
        status="confirmed",
        revision=2,
        revision_history=[],
        updated_at=now,
    )

    monkeypatch.setattr("app.api.memory.store.get_memory", Mock(side_effect=[candidate, confirmed, confirmed]))
    monkeypatch.setattr("app.api.memory.store.apply_review", Mock(return_value=confirmed))
    mock_supersede = Mock(return_value=[superseded_id])
    monkeypatch.setattr("app.api.memory.store.supersede_conflicting_memories", mock_supersede)
    mock_update = Mock(return_value=(edited, [superseded_id]))
    monkeypatch.setattr("app.api.memory.store.update_confirmed_memory", mock_update)
    mock_list = Mock(return_value=[edited])
    monkeypatch.setattr("app.api.memory.store.list_confirmed_memories", mock_list)
    mock_delete = Mock(return_value=None)
    monkeypatch.setattr("app.api.memory.store.delete_memory", mock_delete)

    app = create_app()
    with account_client(app, "owner") as client:
        # 确认候选自动覆盖冲突旧记忆
        resp = client.post(f"/api/memory/{candidate.id}/confirm", json={"revision": 0})
        assert resp.status_code == 200
        body = resp.json()
        assert body["superseded_ids"] == [str(superseded_id)]
        assert "自动覆盖 1 条冲突旧记忆" in body["prompt"]
        assert body["memory"]["decay_weight"] == 1.0
        mock_supersede.assert_called_once()

        # 版本冲突返回 409
        conflict = client.post(
            f"/api/memory/{candidate.id}/update",
            json={"revision": 0, "topic": "目标岗位", "observation": "过期更新"},
        )
        assert conflict.status_code == 409

        # 编辑已确认记忆
        updated = client.post(
            f"/api/memory/{candidate.id}/update",
            json={"revision": 1, "topic": "目标岗位", "observation": "计划主攻 Python / FastAPI AI 后端。"},
        )
        assert updated.status_code == 200
        assert updated.json()["memory"]["revision"] == 2
        assert updated.json()["superseded_ids"] == [str(superseded_id)]

        # 查询列表含衰减权重
        listed = client.get("/api/memory")
        assert listed.status_code == 200
        assert listed.json()[0]["decay_weight"] == 1.0

        # 删除记忆
        deleted = client.delete(f"/api/memory/{candidate.id}")
        assert deleted.status_code == 200
        assert deleted.json() == {"deleted": True}
        mock_delete.assert_called_once_with("owner", candidate.id)
