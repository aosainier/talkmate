"""长期记忆生命周期规则：冲突检测（含互斥槽位）与指数时间衰减权重。"""

from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Protocol
from uuid import UUID

# 默认半衰期为 30 天，最低保留权重 0.20，避免老旧但仍有效的偏好完全归零。
DEFAULT_HALF_LIFE_DAYS = 30.0
MIN_DECAY_WEIGHT = 0.20

# 互斥属性槽位：当两条记忆表达的是同一个单一事实（如目标岗位或目标城市）时，新记录覆盖旧记录。
_EXCLUSIVE_SLOT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "target_role": ("目标岗位", "期望岗位", "求职岗位", "应聘岗位", "目标职位", "求职方向", "主攻方向"),
    "target_city": ("目标城市", "期望城市", "工作城市", "工作地点", "意向城市"),
    "primary_stack": ("主力语言", "主力技术栈", "核心技术栈", "主修技术栈"),
    "communication_goal": ("沟通目标", "核心沟通目标", "首要沟通目标"),
}


class MemoryLike(Protocol):
    id: UUID
    topic: str
    observation: str
    updated_at: datetime


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def compute_time_decay_weight(
    updated_at: datetime,
    *,
    now: datetime | None = None,
    half_life_days: float = DEFAULT_HALF_LIFE_DAYS,
    floor: float = MIN_DECAY_WEIGHT,
) -> float:
    """按指数半衰期计算记忆时效权重，返回值位于 [floor, 1.0]。"""
    current = _ensure_utc(now or datetime.now(timezone.utc))
    target = _ensure_utc(updated_at)
    age_days = max(0.0, (current - target).total_seconds() / 86400.0)
    if half_life_days <= 0:
        return 1.0
    raw = 0.5 ** (age_days / half_life_days)
    return round(max(floor, min(1.0, raw)), 4)


def detect_memory_slot(topic: str, observation: str = "") -> str | None:
    """识别记忆主题/观察是否归属单一互斥事实槽位，用于跨主题名冲突检测。"""
    topic_norm = (topic or "").strip().lower()
    obs_norm = (observation or "").strip().lower()
    for slot, keywords in _EXCLUSIVE_SLOT_KEYWORDS.items():
        if any(kw in topic_norm for kw in keywords):
            return slot
    for slot, keywords in _EXCLUSIVE_SLOT_KEYWORDS.items():
        if any(kw in obs_norm for kw in keywords):
            return slot
    return None


def _norm_text(text: str) -> str:
    return " ".join((text or "").strip().lower().split())


def detect_conflicting_memories(
    new_topic: str,
    new_observation: str,
    existing_confirmed: Sequence[MemoryLike],
    *,
    exclude_id: UUID | None = None,
) -> list[MemoryLike]:
    """检测与新记忆冲突的既有已确认记忆（同主题内容变化，或同互斥槽位取值变化）。"""
    topic_key = _norm_text(new_topic)
    obs_key = _norm_text(new_observation)
    new_slot = detect_memory_slot(new_topic, new_observation)

    conflicts: list[MemoryLike] = []
    for record in existing_confirmed:
        if exclude_id is not None and record.id == exclude_id:
            continue
        old_topic_key = _norm_text(record.topic)
        old_obs_key = _norm_text(record.observation)
        if old_obs_key == obs_key:
            continue
        same_topic = bool(topic_key) and old_topic_key == topic_key
        old_slot = detect_memory_slot(record.topic, record.observation)
        same_slot = new_slot is not None and old_slot == new_slot
        if same_topic or same_slot:
            conflicts.append(record)
    return conflicts


def rank_observations_with_decay(
    records: Sequence[MemoryLike],
    utterance: str,
    *,
    now: datetime | None = None,
    limit: int = 3,
) -> list[str]:
    """按主题匹配度与时间衰减权重选取最相关的已确认记忆观察。"""
    utter_lower = (utterance or "").lower()
    if not utter_lower.strip():
        return []

    current = _ensure_utc(now or datetime.now(timezone.utc))
    best_by_topic: dict[str, tuple[float, datetime, str]] = {}
    for record in records:
        topic_lower = (record.topic or "").strip().lower()
        if not topic_lower or topic_lower not in utter_lower:
            continue
        decay = compute_time_decay_weight(record.updated_at, now=current)
        # 较长的主题词通常指向更具体的场景，与时间衰减权重相乘进行排序。
        specificity = 1.0 + min(len(topic_lower), 12) * 0.03
        score = round(decay * specificity, 6)
        updated = _ensure_utc(record.updated_at)
        prev = best_by_topic.get(topic_lower)
        if prev is None or (score, updated) > (prev[0], prev[1]):
            best_by_topic[topic_lower] = (score, updated, record.observation)

    ranked = sorted(best_by_topic.values(), key=lambda item: (item[0], item[1]), reverse=True)
    return [item[2] for item in ranked[:limit]]
