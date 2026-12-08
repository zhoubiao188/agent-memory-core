"""Core data structures.

The names are intentionally boring: memory systems get hard because of the
lifecycle rules, not because of clever abstractions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class MemoryType(str, Enum):
    FACT = "fact"
    PREFERENCE = "preference"
    EPISODE = "episode"
    PROCEDURE = "procedure"


class MemoryStatus(str, Enum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    ARCHIVED = "archived"


@dataclass
class CandidateMemory:
    """A memory proposed by an extractor before consolidation."""

    type: MemoryType
    content: str
    value: str = ""
    key: str | None = None
    confidence: float = 0.8
    importance: float = 0.5
    source_session: str | None = None
    source_message: str | None = None
    ttl_days: int | None = None
    pinned: bool = False


@dataclass
class Memory:
    id: str
    tenant: str
    user: str
    type: MemoryType
    content: str
    value: str
    key: str | None
    confidence: float
    importance: float
    source_session: str | None
    source_message: str | None
    created_at: str
    updated_at: str
    last_accessed_at: str | None
    access_count: int
    expires_at: str | None
    status: MemoryStatus
    version: int
    supersedes_id: str | None
    fingerprint: str
    pinned: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "tenant": self.tenant,
            "user": self.user,
            "type": self.type.value,
            "content": self.content,
            "value": self.value,
            "key": self.key,
            "confidence": self.confidence,
            "importance": self.importance,
            "source_session": self.source_session,
            "source_message": self.source_message,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "last_accessed_at": self.last_accessed_at,
            "access_count": self.access_count,
            "expires_at": self.expires_at,
            "status": self.status.value,
            "version": self.version,
            "supersedes_id": self.supersedes_id,
            "fingerprint": self.fingerprint,
            "pinned": self.pinned,
        }


@dataclass
class WriteResult:
    """What happened to a candidate during consolidation."""

    action: str  # created | merged | superseded | rejected
    memory: Memory | None = None
    superseded: Memory | None = None
    reason: str = ""


@dataclass
class RetrievedMemory:
    memory: Memory
    score: float
    components: dict[str, float] = field(default_factory=dict)


@dataclass
class RetrievalResult:
    query: str
    items: list[RetrievedMemory]
    context: str
    tokens: int
    used_fts: bool

    @property
    def ids(self) -> list[str]:
        return [item.memory.id for item in self.items]
