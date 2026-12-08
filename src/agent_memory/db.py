"""SQLite persistence.

One table for memory rows, one FTS5 table for lexical recall. There are no
background jobs and no second datastore: the whole memory lifecycle is visible
in a single file, which is exactly what you want when debugging "why did the
agent say that?".
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from .types import Memory, MemoryStatus, MemoryType

SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id TEXT PRIMARY KEY,
    tenant TEXT NOT NULL,
    user TEXT NOT NULL,
    type TEXT NOT NULL,
    key TEXT,
    content TEXT NOT NULL,
    value TEXT NOT NULL DEFAULT '',
    confidence REAL NOT NULL,
    importance REAL NOT NULL,
    source_session TEXT,
    source_message TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    last_accessed_at TEXT,
    access_count INTEGER NOT NULL DEFAULT 0,
    expires_at TEXT,
    status TEXT NOT NULL,
    version INTEGER NOT NULL DEFAULT 1,
    supersedes_id TEXT,
    fingerprint TEXT NOT NULL,
    pinned INTEGER NOT NULL DEFAULT 0
);

CREATE UNIQUE INDEX IF NOT EXISTS uq_active_fingerprint
    ON memories(tenant, user, fingerprint) WHERE status = 'active';

CREATE INDEX IF NOT EXISTS idx_active_key
    ON memories(tenant, user, type, key) WHERE status = 'active';

CREATE INDEX IF NOT EXISTS idx_active_user
    ON memories(tenant, user, status);

CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
    memory_id UNINDEXED,
    search_text,
    tokenize = 'unicode61'
);
"""


def _row_to_memory(row: sqlite3.Row) -> Memory:
    return Memory(
        id=row["id"],
        tenant=row["tenant"],
        user=row["user"],
        type=MemoryType(row["type"]),
        content=row["content"],
        value=row["value"],
        key=row["key"],
        confidence=float(row["confidence"]),
        importance=float(row["importance"]),
        source_session=row["source_session"],
        source_message=row["source_message"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        last_accessed_at=row["last_accessed_at"],
        access_count=int(row["access_count"]),
        expires_at=row["expires_at"],
        status=MemoryStatus(row["status"]),
        version=int(row["version"]),
        supersedes_id=row["supersedes_id"],
        fingerprint=row["fingerprint"],
        pinned=bool(row["pinned"]),
    )


class MemoryDB:
    def __init__(self, path: str | Path = "agent_memory.sqlite3") -> None:
        self.path = str(path)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode = WAL")
        self.conn.execute("PRAGMA synchronous = NORMAL")
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    # -- rows ---------------------------------------------------------------

    def insert(self, memory: Memory) -> None:
        self.conn.execute(
            """
            INSERT INTO memories (
                id, tenant, user, type, key, content, value, confidence, importance,
                source_session, source_message, created_at, updated_at, last_accessed_at,
                access_count, expires_at, status, version, supersedes_id, fingerprint, pinned
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                memory.id,
                memory.tenant,
                memory.user,
                memory.type.value,
                memory.key,
                memory.content,
                memory.value,
                memory.confidence,
                memory.importance,
                memory.source_session,
                memory.source_message,
                memory.created_at,
                memory.updated_at,
                memory.last_accessed_at,
                memory.access_count,
                memory.expires_at,
                memory.status.value,
                memory.version,
                memory.supersedes_id,
                memory.fingerprint,
                int(memory.pinned),
            ),
        )

    def update(self, memory: Memory) -> None:
        self.conn.execute(
            """
            UPDATE memories SET
                content = ?, value = ?, confidence = ?, importance = ?,
                updated_at = ?, last_accessed_at = ?, access_count = ?,
                expires_at = ?, status = ?, version = ?, supersedes_id = ?,
                fingerprint = ?, pinned = ?
            WHERE id = ?
            """,
            (
                memory.content,
                memory.value,
                memory.confidence,
                memory.importance,
                memory.updated_at,
                memory.last_accessed_at,
                memory.access_count,
                memory.expires_at,
                memory.status.value,
                memory.version,
                memory.supersedes_id,
                memory.fingerprint,
                int(memory.pinned),
                memory.id,
            ),
        )

    def get(self, memory_id: str, tenant: str, user: str) -> Memory | None:
        row = self.conn.execute(
            "SELECT * FROM memories WHERE id = ? AND tenant = ? AND user = ?",
            (memory_id, tenant, user),
        ).fetchone()
        return _row_to_memory(row) if row else None

    def find_active_by_fingerprint(
        self, tenant: str, user: str, fp: str
    ) -> Memory | None:
        row = self.conn.execute(
            "SELECT * FROM memories "
            "WHERE tenant = ? AND user = ? AND fingerprint = ? AND status = 'active'",
            (tenant, user, fp),
        ).fetchone()
        return _row_to_memory(row) if row else None

    def find_active_by_key(
        self, tenant: str, user: str, memory_type: MemoryType, key: str
    ) -> Memory | None:
        row = self.conn.execute(
            "SELECT * FROM memories "
            "WHERE tenant = ? AND user = ? AND type = ? AND key = ? AND status = 'active' "
            "ORDER BY version DESC LIMIT 1",
            (tenant, user, memory_type.value, key),
        ).fetchone()
        return _row_to_memory(row) if row else None

    def list_active(self, tenant: str, user: str, limit: int = 1000) -> list[Memory]:
        rows = self.conn.execute(
            "SELECT * FROM memories "
            "WHERE tenant = ? AND user = ? AND status = 'active' "
            "ORDER BY importance DESC, updated_at DESC LIMIT ?",
            (tenant, user, limit),
        ).fetchall()
        return [_row_to_memory(row) for row in rows]

    def list_all(self, tenant: str, user: str, limit: int = 1000) -> list[Memory]:
        rows = self.conn.execute(
            "SELECT * FROM memories WHERE tenant = ? AND user = ? "
            "ORDER BY created_at DESC LIMIT ?",
            (tenant, user, limit),
        ).fetchall()
        return [_row_to_memory(row) for row in rows]

    def count_active(self, tenant: str, user: str) -> int:
        row = self.conn.execute(
            "SELECT COUNT(*) AS n FROM memories "
            "WHERE tenant = ? AND user = ? AND status = 'active'",
            (tenant, user),
        ).fetchone()
        return int(row["n"])

    # -- full-text index -----------------------------------------------------

    def upsert_fts(self, memory_id: str, search_text: str) -> None:
        self.conn.execute("DELETE FROM memory_fts WHERE memory_id = ?", (memory_id,))
        self.conn.execute(
            "INSERT INTO memory_fts (memory_id, search_text) VALUES (?, ?)",
            (memory_id, search_text),
        )

    def delete_fts(self, memory_id: str) -> None:
        self.conn.execute("DELETE FROM memory_fts WHERE memory_id = ?", (memory_id,))

    def search_fts(
        self, match: str, tenant: str, user: str, limit: int = 50
    ) -> dict[str, float]:
        rows = self.conn.execute(
            """
            SELECT memory_fts.memory_id AS memory_id, bm25(memory_fts) AS rank
            FROM memory_fts
            JOIN memories ON memories.id = memory_fts.memory_id
            WHERE memory_fts MATCH ?
              AND memories.tenant = ? AND memories.user = ? AND memories.status = 'active'
            ORDER BY bm25(memory_fts)
            LIMIT ?
            """,
            (match, tenant, user, limit),
        ).fetchall()
        # bm25() is negative and "smaller is better"; flip it for scoring.
        return {row["memory_id"]: -float(row["rank"]) for row in rows}
