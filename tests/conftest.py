import pytest

from agent_memory.clock import FixedClock
from agent_memory.store import MemoryStore
from agent_memory.types import CandidateMemory, MemoryType

TENANT = "demo"
USER = "linzhou"


@pytest.fixture
def clock() -> FixedClock:
    return FixedClock("2026-12-08T10:00:00+08:00")


@pytest.fixture
def store(tmp_path, clock) -> MemoryStore:
    instance = MemoryStore(
        tmp_path / "memory.db",
        clock=clock,
        audit_path=tmp_path / "audit.jsonl",
    )
    yield instance
    instance.close()


def candidate(
    content: str,
    *,
    memory_type: MemoryType = MemoryType.FACT,
    key: str | None = None,
    value: str = "",
    confidence: float = 0.9,
    importance: float = 0.6,
    ttl_days: int | None = None,
    pinned: bool = False,
    session: str | None = "s1",
) -> CandidateMemory:
    return CandidateMemory(
        type=memory_type,
        key=key,
        value=value,
        content=content,
        confidence=confidence,
        importance=importance,
        ttl_days=ttl_days,
        pinned=pinned,
        source_session=session,
    )
