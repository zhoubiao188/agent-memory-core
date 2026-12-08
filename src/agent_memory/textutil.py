"""Text normalisation, Chinese-friendly tokenisation and lightweight embeddings.

SQLite FTS5's default tokenizer treats a run of Chinese characters as one token,
so "我喜欢喝咖啡" would not match "咖啡". We therefore store an explicit
space-separated token stream in FTS5: CJK runs are split into character bigrams,
Latin/digit runs are lower-cased words. Queries go through the same function.

The embedding here is feature hashing, not a real model. It exists so the demo
has deterministic vector recall offline; swap ``embed`` for an embedding API in
production.
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata

CJK_CHARS = r"\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
TOKEN_RE = re.compile(f"[{CJK_CHARS}]+|[a-z0-9_]+")
CJK_RE = re.compile(f"^[{CJK_CHARS}]+$")

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "but",
    "by",
    "for",
    "from",
    "has",
    "have",
    "i",
    "in",
    "is",
    "it",
    "me",
    "my",
    "of",
    "on",
    "or",
    "our",
    "that",
    "the",
    "this",
    "to",
    "was",
    "we",
    "with",
    "you",
    "your",
}

EMBED_DIM = 384


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    return re.sub(r"\s+", " ", text).strip()


def normalize_value(text: str) -> str:
    """Normalise a structured value for equality checks (not for display)."""

    text = normalize_text(text).lower()
    text = re.sub(r"^[，。！？、,.!?;；:：\s]+|[，。！？、,.!?;；:：\s]+$", "", text)
    return text


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for match in TOKEN_RE.finditer(normalize_text(text).lower()):
        chunk = match.group(0)
        if CJK_RE.match(chunk):
            if len(chunk) == 1:
                tokens.append(chunk)
            else:
                tokens.extend(chunk[i : i + 2] for i in range(len(chunk) - 1))
        elif len(chunk) > 1 and chunk not in STOPWORDS:
            tokens.append(chunk)
    return tokens


def fts_query(text: str, max_terms: int = 24) -> str | None:
    """Build an FTS5 MATCH expression from a user query.

    Terms are OR-ed on purpose: Chinese questions often contain filler bigrams
    that would make an AND query return nothing. Ranking still does the work.
    """

    terms: list[str] = []
    for token in tokenize(text):
        if token not in terms:
            terms.append(token)
    if not terms:
        return None
    return " OR ".join('"' + term.replace('"', '""') + '"' for term in terms[:max_terms])


def fingerprint(memory_type: str | "MemoryType", key: str | None, value: str) -> str:
    payload = f"{memory_type}|{key or ''}|{normalize_value(value)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def embed(text: str, dim: int = EMBED_DIM) -> list[float]:
    """Deterministic feature-hashing embedding over the same token stream."""

    vector = [0.0] * dim
    for token in tokenize(text):
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        index = int.from_bytes(digest[:4], "big") % dim
        sign = 1.0 if digest[4] & 1 else -1.0
        vector[index] += sign
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return vector
    return [value / norm for value in vector]


def cosine(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


def estimate_tokens(text: str) -> int:
    """A deliberately conservative estimate for context budgeting.

    CJK characters are counted as one token each; other characters as one token
    per four characters. Real tokenizers differ, but the budget must be safe
    across providers.
    """

    if not text:
        return 0
    cjk = sum(1 for ch in text if CJK_RE.match(ch))
    other = len(text) - cjk
    return cjk + math.ceil(other / 4)
