"""Consolidation, retrieval and forgetting.

This module is the part worth reading. Storage is replaceable; these rules are
the actual product decision:

* identical facts merge, they do not accumulate;
* a changed fact supersedes the old one and keeps a version chain;
* a weaker source cannot overwrite a stronger one;
* memories decay, but pinned memories never disappear automatically;
* every retrieval is explainable and every mutation is audited.
"""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .audit import AuditLog
from .clock import Clock, SystemClock
from .config import MemoryConfig
from .db import MemoryDB
from .textutil import (
    cosine,
    embed,
    estimate_tokens,
    fingerprint,
    fts_query,
    normalize_text,
    normalize_value,
    tokenize,
)
from .types import (
    CandidateMemory,
    Memory,
    MemoryStatus,
    MemoryType,
    RetrievalResult,
    RetrievedMemory,
    WriteResult,
)

CITATION_RE = re.compile(r"\[M:([0-9a-f]{6,16})\]")

CONTEXT_HEADER = (
    "以下是与当前问题相关的用户长期记忆（按相关度排序）。"
    "只使用与问题有关的内容；引用某条记忆时，在句末标注 [M:记忆ID]。"
)


class MemoryStore:
    def __init__(
        self,
        db_path: str | Path = "agent_memory.sqlite3",
        clock: Clock | None = None,
        audit_path: str | Path | None = None,
        config: MemoryConfig | None = None,
    ) -> None:
        self.clock = clock or SystemClock()
        self.config = config or MemoryConfig()
        self.db = MemoryDB(db_path)
        self.audit = AuditLog(audit_path, self.clock)

    def close(self) -> None:
        self.db.close()

    # ------------------------------------------------------------------ write

    def remember(
        self, candidate: CandidateMemory, tenant: str, user: str
    ) -> WriteResult:
        content = normalize_text(candidate.content)
        if not content:
            return WriteResult("rejected", reason="empty_content")

        memory_type = MemoryType(candidate.type)
        value = normalize_text(candidate.value) or content
        now = self.clock.now()
        now_iso = now.isoformat()
        fp = fingerprint(memory_type.value, candidate.key, value)
        expires_at = (
            (now + timedelta(days=candidate.ttl_days)).isoformat()
            if candidate.ttl_days is not None
            else None
        )

        with self.db.conn:
            existing = self.db.find_active_by_fingerprint(tenant, user, fp)
            if existing is not None:
                return self._merge(existing, candidate, content, value, now_iso)

            if candidate.key:
                conflict = self.db.find_active_by_key(
                    tenant, user, memory_type, candidate.key
                )
                if conflict is not None:
                    if normalize_value(conflict.value) == normalize_value(value):
                        return self._merge(
                            conflict, candidate, content, value, now_iso
                        )
                    if (
                        candidate.confidence + self.config.conflict_confidence_margin
                        < conflict.confidence
                    ):
                        self.audit.write(
                            "memory_rejected",
                            tenant=tenant,
                            user=user,
                            action="rejected",
                            reason="low_confidence_conflict",
                            key=candidate.key,
                            existing_id=conflict.id,
                            incoming_confidence=candidate.confidence,
                        )
                        return WriteResult(
                            "rejected",
                            memory=conflict,
                            reason="low_confidence_conflict",
                        )
                    return self._supersede(
                        conflict, candidate, content, value, fp, expires_at, now_iso
                    )

            memory = Memory(
                id=uuid.uuid4().hex[:12],
                tenant=tenant,
                user=user,
                type=memory_type,
                content=content,
                value=value,
                key=candidate.key,
                confidence=candidate.confidence,
                importance=candidate.importance,
                source_session=candidate.source_session,
                source_message=candidate.source_message,
                created_at=now_iso,
                updated_at=now_iso,
                last_accessed_at=None,
                access_count=0,
                expires_at=expires_at,
                status=MemoryStatus.ACTIVE,
                version=1,
                supersedes_id=None,
                fingerprint=fp,
                pinned=candidate.pinned,
            )
            self.db.insert(memory)
            self.db.upsert_fts(memory.id, self._search_text(memory))
            self.audit.write(
                "memory_created",
                tenant=tenant,
                user=user,
                memory_id=memory.id,
                type=memory_type.value,
                key=memory.key,
                content=memory.content,
            )
            return WriteResult("created", memory=memory)

    def remember_many(
        self, candidates: list[CandidateMemory], tenant: str, user: str
    ) -> list[WriteResult]:
        return [self.remember(candidate, tenant, user) for candidate in candidates]

    def _merge(
        self,
        existing: Memory,
        candidate: CandidateMemory,
        content: str,
        value: str,
        now_iso: str,
    ) -> WriteResult:
        existing.content = content
        existing.value = value
        existing.confidence = max(existing.confidence, candidate.confidence)
        existing.importance = max(existing.importance, candidate.importance)
        existing.updated_at = now_iso
        if candidate.source_session:
            existing.source_session = candidate.source_session
        if candidate.source_message:
            existing.source_message = candidate.source_message
        self.db.update(existing)
        self.db.upsert_fts(existing.id, self._search_text(existing))
        self.audit.write(
            "memory_merged",
            tenant=existing.tenant,
            user=existing.user,
            memory_id=existing.id,
            confidence=existing.confidence,
        )
        return WriteResult("merged", memory=existing)

    def _supersede(
        self,
        old: Memory,
        candidate: CandidateMemory,
        content: str,
        value: str,
        fp: str,
        expires_at: str | None,
        now_iso: str,
    ) -> WriteResult:
        old.status = MemoryStatus.SUPERSEDED
        self.db.update(old)
        self.db.delete_fts(old.id)

        new = Memory(
            id=uuid.uuid4().hex[:12],
            tenant=old.tenant,
            user=old.user,
            type=MemoryType(candidate.type),
            content=content,
            value=value,
            key=candidate.key,
            confidence=candidate.confidence,
            importance=max(candidate.importance, old.importance),
            source_session=candidate.source_session,
            source_message=candidate.source_message,
            created_at=now_iso,
            updated_at=now_iso,
            last_accessed_at=None,
            access_count=0,
            expires_at=expires_at,
            status=MemoryStatus.ACTIVE,
            version=old.version + 1,
            supersedes_id=old.id,
            fingerprint=fp,
            pinned=candidate.pinned,
        )
        self.db.insert(new)
        self.db.upsert_fts(new.id, self._search_text(new))
        self.audit.write(
            "memory_superseded",
            tenant=old.tenant,
            user=old.user,
            memory_id=new.id,
            superseded_id=old.id,
            key=new.key,
            old_value=old.value,
            new_value=new.value,
            version=new.version,
        )
        return WriteResult("superseded", memory=new, superseded=old)

    # ------------------------------------------------------------------ read

    def retrieve(
        self,
        query: str,
        tenant: str,
        user: str,
        top_k: int | None = None,
        token_budget: int | None = None,
        reinforce: bool = True,
    ) -> RetrievalResult:
        top_k = top_k or self.config.retrieval_top_k
        budget = self.config.token_budget if token_budget is None else token_budget
        now = self.clock.now()
        memories = [m for m in self.db.list_active(tenant, user) if not self._expired(m, now)]

        match = fts_query(query)
        fts_scores = self.db.search_fts(match, tenant, user) if match else {}
        used_fts = bool(fts_scores)

        fts_norm = self._normalise(fts_scores)
        query_vector = embed(query) if query.strip() else None

        scored: list[RetrievedMemory] = []
        for memory in memories:
            vector_score = (
                max(0.0, cosine(query_vector, embed(memory.content)))
                if query_vector is not None
                else 0.0
            )
            recency = self._recency(memory, now)
            components = {
                "fts": fts_norm.get(memory.id, 0.0),
                "vector": vector_score,
                "recency": recency,
                "importance": memory.importance,
            }
            weights = self.config.weights
            if query_vector is None:
                weights = {"fts": 0.0, "vector": 0.0, "recency": 0.6, "importance": 0.4}
            elif not used_fts:
                weights = {"fts": 0.0, "vector": 0.68, "recency": 0.18, "importance": 0.14}
            score = sum(weights[name] * components[name] for name in weights)
            scored.append(
                RetrievedMemory(
                    memory=memory,
                    score=round(score, 6),
                    components={name: round(value, 6) for name, value in components.items()},
                )
            )

        scored.sort(key=lambda item: (item.score, item.memory.updated_at), reverse=True)
        selected = self._pack(scored, top_k, budget)
        context = self.render_context(selected)
        tokens = estimate_tokens(context)

        if reinforce and selected:
            now_iso = now.isoformat()
            for item in selected:
                item.memory.access_count += 1
                item.memory.last_accessed_at = now_iso
                self.db.update(item.memory)

        self.audit.write(
            "memory_retrieved",
            tenant=tenant,
            user=user,
            query=query,
            used_fts=used_fts,
            memory_ids=[item.memory.id for item in selected],
            scores=[item.score for item in selected],
        )
        return RetrievalResult(
            query=query,
            items=selected,
            context=context,
            tokens=tokens,
            used_fts=used_fts,
        )

    def render_context(self, items: list[RetrievedMemory]) -> str:
        if not items:
            return ""
        lines = [self._format_line(item.memory) for item in items]
        return CONTEXT_HEADER + "\n" + "\n".join(lines)

    @staticmethod
    def _format_line(memory: Memory) -> str:
        key_part = f" key={memory.key}" if memory.key else ""
        date = memory.updated_at[:10]
        return (
            f"- [M:{memory.id}] ({memory.type.value}{key_part}; "
            f"更新于 {date}; 置信度 {memory.confidence:.2f}) {memory.content}"
        )

    def check_citations(
        self, answer: str, allowed_ids: list[str]
    ) -> dict[str, list[str]]:
        cited = set(CITATION_RE.findall(answer))
        allowed = set(allowed_ids)
        return {
            "cited": sorted(cited),
            "unknown": sorted(cited - allowed),
            "uncited_available": sorted(allowed - cited),
        }

    # ---------------------------------------------------------------- forget

    def forget(
        self,
        tenant: str,
        user: str,
        memory_id: str | None = None,
        key: str | None = None,
        reason: str = "user_request",
    ) -> int:
        targets: list[Memory] = []
        if memory_id:
            memory = self.db.get(memory_id, tenant, user)
            if memory is not None and memory.status is MemoryStatus.ACTIVE:
                targets.append(memory)
        elif key:
            for memory_type in MemoryType:
                memory = self.db.find_active_by_key(tenant, user, memory_type, key)
                if memory is not None:
                    targets.append(memory)
        for memory in targets:
            self._archive(memory, reason)
        return len(targets)

    def run_forgetting(self, tenant: str, user: str) -> list[dict[str, str]]:
        now = self.clock.now()
        archived: list[dict[str, str]] = []
        for memory in self.db.list_active(tenant, user):
            if memory.pinned:
                continue
            if self._expired(memory, now):
                self._archive(memory, "ttl_expired")
                archived.append({"id": memory.id, "reason": "ttl_expired"})
                continue
            age = self._age_days(memory, now)
            if age >= self.config.min_age_days and self.decay_score(memory, now) < self.config.decay_threshold:
                self._archive(memory, "decayed")
                archived.append({"id": memory.id, "reason": "decayed"})

        active = self.db.list_active(tenant, user)
        if len(active) > self.config.max_active_per_user:
            removable = [m for m in active if not m.pinned]
            removable.sort(key=lambda m: self.decay_score(m, now))
            excess = len(active) - self.config.max_active_per_user
            for memory in removable[:excess]:
                self._archive(memory, "capacity")
                archived.append({"id": memory.id, "reason": "capacity"})
        return archived

    def _archive(self, memory: Memory, reason: str) -> None:
        memory.status = MemoryStatus.ARCHIVED
        self.db.update(memory)
        self.db.delete_fts(memory.id)
        self.audit.write(
            "memory_forgotten",
            tenant=memory.tenant,
            user=memory.user,
            memory_id=memory.id,
            reason=reason,
        )

    def decay_score(self, memory: Memory, now: datetime | None = None) -> float:
        now = now or self.clock.now()
        age = self._age_days(memory, now)
        half_life = self.config.half_life_days.get(memory.type.value, 90.0)
        recency = 0.5 ** (age / half_life)
        reinforcement = 1.0 + min(0.6, 0.06 * memory.access_count)
        return round(
            memory.importance * memory.confidence * (0.3 + 0.7 * recency) * reinforcement,
            6,
        )

    # ---------------------------------------------------------------- helpers

    def stats(self, tenant: str, user: str) -> dict[str, object]:
        active = self.db.list_active(tenant, user)
        by_type: dict[str, int] = {}
        for memory in active:
            by_type[memory.type.value] = by_type.get(memory.type.value, 0) + 1
        all_rows = self.db.list_all(tenant, user)
        by_status: dict[str, int] = {}
        for memory in all_rows:
            by_status[memory.status.value] = by_status.get(memory.status.value, 0) + 1
        return {
            "active": len(active),
            "by_type": by_type,
            "by_status": by_status,
        }

    def history(
        self,
        tenant: str,
        user: str,
        key: str,
        memory_type: MemoryType | None = None,
    ) -> list[Memory]:
        rows = self.db.list_all(tenant, user)
        matches = [
            memory
            for memory in rows
            if memory.key == key and (memory_type is None or memory.type == memory_type)
        ]
        return sorted(matches, key=lambda memory: memory.version)

    @staticmethod
    def _search_text(memory: Memory) -> str:
        return " ".join(tokenize(memory.content))

    @staticmethod
    def _normalise(scores: dict[str, float]) -> dict[str, float]:
        if not scores:
            return {}
        values = list(scores.values())
        low, high = min(values), max(values)
        if high == low:
            return {key: 1.0 for key in scores}
        return {key: (value - low) / (high - low) for key, value in scores.items()}

    def _recency(self, memory: Memory, now: datetime) -> float:
        half_life = self.config.half_life_days.get(memory.type.value, 90.0)
        return 0.5 ** (self._age_days(memory, now) / half_life)

    @staticmethod
    def _age_days(memory: Memory, now: datetime) -> float:
        updated = datetime.fromisoformat(memory.updated_at)
        if updated.tzinfo is None:
            updated = updated.replace(tzinfo=timezone.utc)
        return max(0.0, (now - updated).total_seconds() / 86400.0)

    @staticmethod
    def _expired(memory: Memory, now: datetime) -> bool:
        if not memory.expires_at:
            return False
        expires = datetime.fromisoformat(memory.expires_at)
        if expires.tzinfo is None:
            expires = expires.replace(tzinfo=timezone.utc)
        return expires <= now

    def _pack(
        self, scored: list[RetrievedMemory], top_k: int, budget: int
    ) -> list[RetrievedMemory]:
        if not scored:
            return []
        remaining = budget - estimate_tokens(CONTEXT_HEADER)
        selected: list[RetrievedMemory] = []
        for item in scored:
            if len(selected) >= top_k:
                break
            line_tokens = estimate_tokens(self._format_line(item.memory))
            if line_tokens > remaining:
                continue
            selected.append(item)
            remaining -= line_tokens
        return selected
