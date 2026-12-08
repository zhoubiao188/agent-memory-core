"""Memory extraction.

``RuleExtractor`` is the deterministic extractor used by the offline demo and
tests. ``LLMExtractor`` keeps the same output contract, so swapping it in does
not change consolidation or retrieval.

The rule set is intentionally narrow. It is a demo of the *pipeline*, not a
claim that regexes can replace an extraction model.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .textutil import normalize_text
from .types import CandidateMemory, MemoryType

QUESTION_TAIL = re.compile(r"[吗呢]\s*[？?]?\s*$|[？?]\s*$")
FORGET_HINT = re.compile(r"(忘记|忘掉|删除|清除)")

CITY = re.compile(
    r"(?:现在|目前|已经)?(?:住在|搬到|搬到了|搬家到|定居在|生活在)\s*"
    r"([\u4e00-\u9fa5A-Za-z]{2,6}?)(?:市|了|。|，|,|！|!|？|\?|;|；|\s|$)"
)
NAME = re.compile(
    r"(?:我叫|我的名字是)\s*([\u4e00-\u9fa5A-Za-z]{2,12}?)(?:[，。,.！!？?；;\s]|$)"
)
TIER = re.compile(
    r"(?:我的)?(?:会员等级|会员级别|等级|级别)(?:是|为|升到|降到|已经是)?\s*"
    r"([\u4e00-\u9fa5A-Za-z0-9]{1,10}?)(?:[，。,.！!？?；;\s]|$)"
)
EMAIL = re.compile(
    r"(?:我的)?(?:邮箱|邮件地址|email)(?:是|为)?\s*"
    r"([\w.+-]+@[\w-]+(?:\.[\w-]+)+)",
    re.IGNORECASE,
)
PREFERENCE = re.compile(r"(?:我)?(?:更喜欢|偏好|习惯用|平时用|常用)\s*([^。！？!?\n]{2,30})")
EXPLICIT_REMEMBER = re.compile(r"(?:请)?记住[：:，,]?\s*(.+)")


class RuleExtractor:
    def extract(
        self,
        text: str,
        source_session: str | None = None,
        source_message: str | None = None,
    ) -> list[CandidateMemory]:
        text = normalize_text(text or "")
        if not text or FORGET_HINT.search(text):
            return []
        # Do not turn a question into a memory ("我住在上海吗？").
        if QUESTION_TAIL.search(text):
            return []

        found: list[CandidateMemory] = []

        def add(
            memory_type: MemoryType,
            key: str | None,
            value: str,
            content: str,
            confidence: float,
            importance: float,
        ) -> None:
            found.append(
                CandidateMemory(
                    type=memory_type,
                    key=key,
                    value=value,
                    content=content,
                    confidence=confidence,
                    importance=importance,
                    source_session=source_session,
                    source_message=source_message,
                )
            )

        if match := NAME.search(text):
            name = match.group(1)
            add(MemoryType.FACT, "display_name", name, f"用户的名字是{name}", 0.92, 0.55)
        if match := CITY.search(text):
            city = match.group(1)
            add(
                MemoryType.FACT,
                "home_city",
                city,
                f"用户当前住在{city}",
                0.9,
                0.7,
            )
        if match := TIER.search(text):
            tier = match.group(1)
            add(
                MemoryType.FACT,
                "membership_tier",
                tier,
                f"用户的会员等级是{tier}",
                0.88,
                0.6,
            )
        if match := EMAIL.search(text):
            email = match.group(1)
            add(
                MemoryType.FACT,
                "email",
                email,
                f"用户的邮箱是{email}",
                0.9,
                0.6,
            )
        if match := PREFERENCE.search(text):
            preference = match.group(1).strip().rstrip("。！？")
            add(
                MemoryType.PREFERENCE,
                None,
                preference,
                f"用户偏好：{preference}",
                0.72,
                0.55,
            )
        if match := EXPLICIT_REMEMBER.search(text):
            note = match.group(1).strip()
            if note:
                add(MemoryType.FACT, None, note, note, 0.9, 0.75)
        return found


class LLMExtractor:
    """LLM-backed extractor with the same contract as ``RuleExtractor``.

    The LLM must return a JSON array. Invalid JSON, unknown types and oversized
    arrays are rejected instead of being silently coerced.
    """

    PROMPT = (
        "你是记忆抽取器。从用户这句话中抽取值得跨会话保存的长期信息。"
        "只抽取用户明确说出的稳定事实、偏好或流程；不要抽取一次性请求、问题或猜测。"
        "输出 JSON 数组，每项字段：type(fact|preference|episode|procedure), key(可空), "
        "value, content, confidence(0-1), importance(0-1)。没有可保存内容时输出 []。\n"
        "用户：{text}"
    )

    def __init__(self, llm: Any) -> None:
        self.llm = llm

    def extract(
        self,
        text: str,
        source_session: str | None = None,
        source_message: str | None = None,
    ) -> list[CandidateMemory]:
        raw = self.llm.chat(
            [{"role": "user", "content": self.PROMPT.format(text=text)}]
        ).content
        payload = self._parse(raw)
        candidates: list[CandidateMemory] = []
        for item in payload[:12]:
            if not isinstance(item, dict):
                continue
            try:
                memory_type = MemoryType(str(item.get("type", "")).lower())
            except ValueError:
                continue
            content = str(item.get("content") or "").strip()
            if not content:
                continue
            candidates.append(
                CandidateMemory(
                    type=memory_type,
                    key=(str(item["key"]).strip() if item.get("key") else None),
                    value=str(item.get("value") or ""),
                    content=content,
                    confidence=_clamp(item.get("confidence", 0.7)),
                    importance=_clamp(item.get("importance", 0.5)),
                    source_session=source_session,
                    source_message=source_message,
                )
            )
        return candidates

    @staticmethod
    def _parse(raw: str) -> list[Any]:
        text = raw.strip()
        if text.startswith("```"):
            text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
            text = re.sub(r"\s*```$", "", text)
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return []
        return data if isinstance(data, list) else []


def _clamp(value: Any, default: float = 0.5) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return max(0.0, min(1.0, number))
