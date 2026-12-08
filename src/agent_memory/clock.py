"""Injectable clocks.

Every time-dependent behaviour in the memory lifecycle (TTL, decay, tests) reads
time from here instead of calling ``datetime.now()`` directly.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Protocol


class Clock(Protocol):
    def now(self) -> datetime: ...


class SystemClock:
    """UTC wall clock."""

    def now(self) -> datetime:
        return datetime.now(timezone.utc)


class FixedClock:
    """A clock that only moves when the caller moves it."""

    def __init__(self, current: datetime | str) -> None:
        if isinstance(current, str):
            current = datetime.fromisoformat(current)
        if current.tzinfo is None:
            current = current.replace(tzinfo=timezone.utc)
        self._current = current

    def now(self) -> datetime:
        return self._current

    def advance(self, days: float = 0, seconds: float = 0) -> None:
        from datetime import timedelta

        self._current = self._current + timedelta(days=days, seconds=seconds)

    def set(self, current: datetime | str) -> None:
        if isinstance(current, str):
            current = datetime.fromisoformat(current)
        if current.tzinfo is None:
            current = current.replace(tzinfo=timezone.utc)
        self._current = current
