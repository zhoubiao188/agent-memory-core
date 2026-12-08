from agent_memory.config import MemoryConfig
from agent_memory.store import MemoryStore
from agent_memory.types import MemoryStatus, MemoryType

from .conftest import TENANT, USER, candidate


def test_ttl_expiry_archives_memory(store, clock):
    result = store.remember(
        candidate("会话摘要", memory_type=MemoryType.EPISODE, ttl_days=1),
        TENANT,
        USER,
    )
    clock.advance(days=2)
    archived = store.run_forgetting(TENANT, USER)
    assert {"id": result.memory.id, "reason": "ttl_expired"} in archived
    assert store.db.get(result.memory.id, TENANT, USER).status is MemoryStatus.ARCHIVED


def test_low_value_episode_decays(store, clock):
    result = store.remember(
        candidate(
            "用户本次询问了退款进度",
            memory_type=MemoryType.EPISODE,
            importance=0.25,
            confidence=0.7,
        ),
        TENANT,
        USER,
    )
    clock.advance(days=60)
    assert store.decay_score(result.memory) < store.config.decay_threshold
    archived = store.run_forgetting(TENANT, USER)
    assert {"id": result.memory.id, "reason": "decayed"} in archived


def test_pinned_memory_is_never_auto_archived(store, clock):
    result = store.remember(
        candidate(
            "每月 5 日发送账单",
            memory_type=MemoryType.PROCEDURE,
            importance=0.2,
            pinned=True,
            ttl_days=1,
        ),
        TENANT,
        USER,
    )
    clock.advance(days=400)
    store.run_forgetting(TENANT, USER)
    assert store.db.get(result.memory.id, TENANT, USER).status is MemoryStatus.ACTIVE


def test_capacity_archives_lowest_scores_first(tmp_path, clock):
    store = MemoryStore(
        tmp_path / "capacity.db",
        clock=clock,
        config=MemoryConfig(max_active_per_user=2),
    )
    try:
        low = store.remember(
            candidate("低价值偏好", memory_type=MemoryType.PREFERENCE, importance=0.2),
            TENANT,
            USER,
        )
        mid = store.remember(
            candidate("中价值偏好", memory_type=MemoryType.PREFERENCE, importance=0.4),
            TENANT,
            USER,
        )
        store.remember(
            candidate("高价值事实", key="k1", value="v1", importance=0.9), TENANT, USER
        )
        store.remember(
            candidate("更高价值事实", key="k2", value="v2", importance=0.95), TENANT, USER
        )
        store.run_forgetting(TENANT, USER)
        active = store.db.list_active(TENANT, USER)
        assert len(active) == 2
        active_ids = {m.id for m in active}
        assert low.memory.id not in active_ids
        assert mid.memory.id not in active_ids
    finally:
        store.close()


def test_forget_by_key_and_id(store):
    email = store.remember(
        candidate("用户的邮箱是 linzhou@example.com", key="email", value="linzhou@example.com"),
        TENANT,
        USER,
    )
    city = store.remember(
        candidate("用户当前住在上海", key="home_city", value="上海"), TENANT, USER
    )
    assert store.forget(TENANT, USER, key="email") == 1
    assert store.forget(TENANT, USER, memory_id=city.memory.id) == 1
    assert store.db.count_active(TENANT, USER) == 0
    assert store.db.get(email.memory.id, TENANT, USER).status is MemoryStatus.ARCHIVED


def test_decay_score_decreases_with_age_and_increases_with_access(store, clock):
    result = store.remember(
        candidate("用户的会员等级是黄金", key="membership_tier", value="黄金"),
        TENANT,
        USER,
    )
    fresh = store.decay_score(result.memory)
    clock.advance(days=365)
    stale = store.decay_score(result.memory)
    assert fresh > stale
    result.memory.access_count = 5
    assert store.decay_score(result.memory) > stale
