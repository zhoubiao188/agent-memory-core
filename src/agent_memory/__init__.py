"""agent-memory-core: a small, auditable long-term memory core for LLM agents."""

from .clock import FixedClock, SystemClock
from .extract import LLMExtractor, RuleExtractor
from .store import MemoryStore
from .types import (
    CandidateMemory,
    Memory,
    MemoryStatus,
    MemoryType,
    RetrievalResult,
    RetrievedMemory,
    WriteResult,
)

__all__ = [
    "CandidateMemory",
    "FixedClock",
    "LLMExtractor",
    "Memory",
    "MemoryStatus",
    "MemoryStore",
    "MemoryType",
    "RetrievalResult",
    "RetrievedMemory",
    "RuleExtractor",
    "SystemClock",
    "WriteResult",
]

__version__ = "0.1.0"
