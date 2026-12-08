from agent_memory.types import MemoryType

from .conftest import TENANT, USER, candidate


def _seed(store):
    city = store.remember(
        candidate("用户当前住在成都", key="home_city", value="成都", importance=0.7),
        TENANT,
        USER,
    )
    tier = store.remember(
        candidate("用户的会员等级是黄金", key="membership_tier", value="黄金"),
        TENANT,
        USER,
    )
    pref = store.remember(
        candidate(
            "用户偏好：用邮件联系",
            memory_type=MemoryType.PREFERENCE,
            importance=0.4,
        ),
        TENANT,
        USER,
    )
    email = store.remember(
        candidate("用户的邮箱是 linzhou@example.com", key="email", value="linzhou@example.com"),
        TENANT,
        USER,
    )
    return city, tier, pref, email


def test_chinese_query_hits_relevant_memory(store):
    city, _, _, _ = _seed(store)
    result = store.retrieve("我现在住在哪里？", TENANT, USER)
    assert result.items
    assert result.used_fts is True
    assert result.items[0].memory.id == city.memory.id


def test_context_contains_citation_ids(store):
    city, _, _, _ = _seed(store)
    result = store.retrieve("我现在住在哪里？", TENANT, USER)
    assert f"[M:{city.memory.id}]" in result.context
    assert result.tokens > 0


def test_superseded_memory_is_not_retrieved(store):
    old = store.remember(
        candidate("用户当前住在上海", key="home_city", value="上海"), TENANT, USER
    )
    new = store.remember(
        candidate("用户当前住在成都", key="home_city", value="成都"), TENANT, USER
    )
    result = store.retrieve("我住在哪里？", TENANT, USER)
    ids = result.ids
    assert new.memory.id in ids
    assert old.memory.id not in ids


def test_tenant_and_user_isolation_in_retrieval(store):
    store.remember(candidate("用户当前住在上海", key="home_city", value="上海"), TENANT, USER)
    store.remember(candidate("用户当前住在北京", key="home_city", value="北京"), TENANT, "other")
    result = store.retrieve("我住在哪里？", TENANT, USER)
    assert [item.memory.value for item in result.items] == ["上海"]
    assert all(item.memory.user == USER for item in result.items)


def test_top_k_and_token_budget(store):
    _seed(store)
    result = store.retrieve("用户信息", TENANT, USER, top_k=2, token_budget=500)
    assert len(result.items) <= 2
    assert result.tokens <= 500

    tiny = store.retrieve("用户信息", TENANT, USER, top_k=5, token_budget=30)
    assert tiny.tokens <= 30


def test_retrieval_reinforces_access_count(store):
    city, _, _, _ = _seed(store)
    before = store.db.get(city.memory.id, TENANT, USER).access_count
    store.retrieve("我住在哪里？", TENANT, USER)
    after = store.db.get(city.memory.id, TENANT, USER).access_count
    assert after == before + 1
    assert store.db.get(city.memory.id, TENANT, USER).last_accessed_at is not None

    store.retrieve("我住在哪里？", TENANT, USER, reinforce=False)
    assert store.db.get(city.memory.id, TENANT, USER).access_count == after


def test_empty_query_ranks_by_importance_and_recency(store):
    low = store.remember(candidate("低重要性", importance=0.2), TENANT, USER)
    high = store.remember(candidate("高重要性", importance=0.9), TENANT, USER)
    result = store.retrieve("", TENANT, USER, top_k=1)
    assert result.items[0].memory.id == high.memory.id
    assert result.used_fts is False
    assert low.memory.id != result.items[0].memory.id


def test_citation_check_reports_unknown_ids(store):
    city, _, _, _ = _seed(store)
    result = store.retrieve("我住在哪里？", TENANT, USER, top_k=1)
    answer = f"您住在成都 [M:{city.memory.id}]，参考 [M:deadbeef]"
    check = store.check_citations(answer, result.ids)
    assert check["unknown"] == ["deadbeef"]
    assert city.memory.id in check["cited"]
