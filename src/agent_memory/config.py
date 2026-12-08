"""Tunable lifecycle and retrieval parameters."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class MemoryConfig:
    # Half-life used by the decay score. Facts age slowly, session episodes fast.
    half_life_days: dict[str, float] = field(
        default_factory=lambda: {
            "fact": 90.0,
            "preference": 180.0,
            "episode": 14.0,
            "procedure": 365.0,
        }
    )
    decay_threshold: float = 0.12
    min_age_days: float = 7.0
    max_active_per_user: int = 200

    retrieval_top_k: int = 6
    token_budget: int = 900
    # Weights are renormalised when there is no lexical hit.
    weights: dict[str, float] = field(
        default_factory=lambda: {
            "fts": 0.45,
            "vector": 0.35,
            "recency": 0.12,
            "importance": 0.08,
        }
    )

    # A lower-confidence source cannot overwrite a higher-confidence fact.
    conflict_confidence_margin: float = 0.05
