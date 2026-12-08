from agent_memory.types import MemoryStatus, MemoryType

from .conftest import TENANT, USER, candidate


def test_create_memory(store):
    result = store.remember(
        candidate("用户当前住在上海", key="home_city", value="上海"), TENANT, USER
    )
    assert result.action == "created"
    assert result.memory.status is MemoryStatus.ACTIVE
    assert result.memory.version == 1
    assert store.db.count_active(TENANT, USER) == 1


def test_empty_content_is_rejected(store):
    result = store.remember(candidate("   "), TENANT, USER)
    assert result.action == "rejected"
    assert result.reason == "empty_content"


def test_identical_fact_merges_instead_of_duplicating(store):
    first = store.remember(
        candidate("用户当前住在上海", key="home_city", value="上海"),
        TENANT,
        USER,
    )
    second = store.remember(
        candidate("用户当前住在上海", key="home_city", value="上海", confidence=0.5),
        TENANT,
        USER,
    )
    assert second.action == "merged"
    assert second.memory.id == first.memory.id
    assert second.memory.confidence == 0.9
    assert store.db.count_active(TENANT, USER) == 1


def test_same_key_same_value_merges(store):
    store.remember(candidate("用户当前住在上海", key="home_city", value="上海"), TENANT, USER)
    result = store.remember(
        candidate("用户住在上海", key="home_city", value="上海。"), TENANT, USER
    )
    assert result.action == "merged"
    assert store.db.count_active(TENANT, USER) == 1


def test_changed_fact_supersedes_and_keeps_version_chain(store):
    old = store.remember(
        candidate("用户当前住在上海", key="home_city", value="上海"), TENANT, USER
    )
    new = store.remember(
        candidate("用户当前住在成都", key="home_city", value="成都"), TENANT, USER
    )
    assert new.action == "superseded"
    assert new.memory.version == 2
    assert new.memory.supersedes_id == old.memory.id
    assert new.superseded.status is MemoryStatus.SUPERSEDED

    active = store.db.list_active(TENANT, USER)
    assert [m.value for m in active] == ["成都"]

    chain = store.history(TENANT, USER, "home_city")
    assert [m.value for m in chain] == ["上海", "成都"]
    assert [m.status.value for m in chain] == ["superseded", "active"]


def test_low_confidence_source_cannot_overwrite(store):
    store.remember(
        candidate("用户当前住在上海", key="home_city", value="上海", confidence=0.9),
        TENANT,
        USER,
    )
    result = store.remember(
        candidate("用户当前住在成都", key="home_city", value="成都", confidence=0.5),
        TENANT,
        USER,
    )
    assert result.action == "rejected"
    assert result.reason == "low_confidence_conflict"
    assert [m.value for m in store.db.list_active(TENANT, USER)] == ["上海"]


def test_same_key_isolated_between_tenants_and_users(store):
    store.remember(candidate("用户当前住在上海", key="home_city", value="上海"), TENANT, USER)
    other_user = store.remember(
        candidate("用户当前住在成都", key="home_city", value="成都"), TENANT, "other"
    )
    other_tenant = store.remember(
        candidate("用户当前住在北京", key="home_city", value="北京"), "other-tenant", USER
    )
    assert other_user.action == "created"
    assert other_tenant.action == "created"
    assert store.db.count_active(TENANT, USER) == 1
    assert store.db.count_active(TENANT, "other") == 1
    assert store.db.count_active("other-tenant", USER) == 1


def test_ttl_sets_expiry(store, clock):
    result = store.remember(
        candidate("会话摘要", memory_type=MemoryType.EPISODE, ttl_days=30),
        TENANT,
        USER,
    )
    assert result.memory.expires_at is not None
    assert result.memory.expires_at.startswith("2027-01-07")
    assert clock.now().isoformat().startswith("2026-12-08")


def test_pinned_fact_can_still_be_superseded(store):
    old = store.remember(
        candidate("用户当前住在上海", key="home_city", value="上海", pinned=True),
        TENANT,
        USER,
    )
    result = store.remember(
        candidate("用户当前住在成都", key="home_city", value="成都"), TENANT, USER
    )
    assert result.action == "superseded"
    assert old.memory.id == result.superseded.id
