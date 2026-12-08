import json

from agent_memory.types import MemoryType

from .conftest import TENANT, USER, candidate


def _events(store):
    path = store.audit.path
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_audit_records_lifecycle(store):
    old = store.remember(
        candidate("用户当前住在上海", key="home_city", value="上海"), TENANT, USER
    )
    new = store.remember(
        candidate("用户当前住在成都", key="home_city", value="成都"), TENANT, USER
    )
    store.forget(TENANT, USER, key="email")
    store.retrieve("我住在哪里？", TENANT, USER)

    events = _events(store)
    names = [event["event"] for event in events]
    assert "memory_created" in names
    assert "memory_superseded" in names
    assert "memory_retrieved" in names

    superseded = next(event for event in events if event["event"] == "memory_superseded")
    assert superseded["memory_id"] == new.memory.id
    assert superseded["superseded_id"] == old.memory.id
    assert superseded["old_value"] == "上海"
    assert superseded["new_value"] == "成都"


def test_audit_records_forgetting_reason(store, clock):
    result = store.remember(
        candidate(
            "会话摘要",
            memory_type=MemoryType.EPISODE,
            ttl_days=1,
            importance=0.9,
        ),
        TENANT,
        USER,
    )
    clock.advance(days=2)
    store.run_forgetting(TENANT, USER)
    event = next(
        event
        for event in _events(store)
        if event["event"] == "memory_forgotten" and event["memory_id"] == result.memory.id
    )
    assert event["reason"] == "ttl_expired"
