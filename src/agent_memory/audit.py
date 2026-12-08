"""Append-only JSONL audit log.

Every memory mutation and retrieval is recorded. The log deliberately contains
IDs and short previews, not full conversation text, so it can be kept longer
than the conversation store itself.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from .clock import Clock, SystemClock


class AuditLog:
    def __init__(
        self, path: str | Path | None = None, clock: Clock | None = None
    ) -> None:
        self.path = Path(path) if path else None
        self.clock = clock or SystemClock()
        self._lock = threading.Lock()
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, event: str, **fields: Any) -> None:
        if not self.path:
            return
        record = {
            "ts": self.clock.now().isoformat(),
            "event": event,
            **fields,
        }
        line = json.dumps(record, ensure_ascii=False, default=str)
        with self._lock:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
