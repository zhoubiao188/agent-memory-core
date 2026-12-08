"""A tiny support agent wired to the memory store.

The loop is deliberately boring: retrieve -> prompt -> answer -> extract.
Production systems add tracing, retries and policy gates; those belong in an
agent runtime, not in the memory core.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .extract import RuleExtractor
from .store import MemoryStore
from .types import RetrievalResult, WriteResult
from .textutil import normalize_text

SYSTEM_PROMPT = (
    "你是售后助手。只能依据给定的长期记忆回答用户问题；"
    "使用某条记忆时必须在句末标注 [M:记忆ID]；"
    "没有相关记忆时直接说不知道，不要编造。"
)

FORGET_KEYS = [
    (("邮箱", "email", "邮件地址"), "email"),
    (("住址", "城市", "住在"), "home_city"),
    (("名字", "姓名"), "display_name"),
    (("会员", "等级", "级别"), "membership_tier"),
]


@dataclass
class AgentTurn:
    answer: str
    retrieval: RetrievalResult
    writes: list[WriteResult] = field(default_factory=list)
    citation_check: dict[str, list[str]] = field(default_factory=dict)
    forgotten: int = 0


class SupportAgent:
    def __init__(
        self,
        store: MemoryStore,
        llm,
        tenant: str = "demo",
        user: str = "user-1",
        extractor: RuleExtractor | None = None,
    ) -> None:
        self.store = store
        self.llm = llm
        self.tenant = tenant
        self.user = user
        self.extractor = extractor or RuleExtractor()

    def chat(self, session_id: str, message: str) -> AgentTurn:
        text = normalize_text(message)
        forgotten = self._handle_forget(text)
        retrieval = self.store.retrieve(text, self.tenant, self.user)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "system",
                "content": retrieval.context or "（没有相关长期记忆）",
            },
            {"role": "user", "content": text},
        ]
        response = self.llm.chat(messages)

        writes: list[WriteResult] = []
        if forgotten == 0:
            for candidate in self.extractor.extract(
                text, source_session=session_id, source_message=response.content[:80]
            ):
                writes.append(self.store.remember(candidate, self.tenant, self.user))

        check = self.store.check_citations(response.content, retrieval.ids)
        return AgentTurn(
            answer=response.content,
            retrieval=retrieval,
            writes=writes,
            citation_check=check,
            forgotten=forgotten,
        )

    def _handle_forget(self, text: str) -> int:
        if not any(word in text for word in ("忘记", "忘掉", "删除", "清除")):
            return 0
        for keywords, key in FORGET_KEYS:
            if any(keyword in text.lower() for keyword in keywords):
                return self.store.forget(
                    self.tenant, self.user, key=key, reason="user_request"
                )
        return 0
