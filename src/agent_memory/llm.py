"""Minimal OpenAI-compatible chat client (stdlib only)."""

from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class LLMResponse:
    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


class OpenAICompatibleLLM:
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float = 60.0,
        transport: Callable[[str, dict[str, str], dict[str, Any]], dict[str, Any]]
        | None = None,
    ) -> None:
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = (
            base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        ).rstrip("/")
        self.model = model or os.environ.get("AGENT_MODEL", "gpt-4o-mini")
        self.timeout = timeout
        self.transport = transport or self._post

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 800,
    ) -> LLMResponse:
        if not self.api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set; use the offline demo or set the key."
            )
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        data = self.transport(f"{self.base_url}/chat/completions", headers, payload)
        message = data["choices"][0]["message"]
        usage = data.get("usage") or {}
        return LLMResponse(
            content=message.get("content") or "",
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
        )

    def _post(
        self, url: str, headers: dict[str, str], payload: dict[str, Any]
    ) -> dict[str, Any]:
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read().decode("utf-8"))


class ScriptedLLM:
    """Deterministic stand-in used by tests and the offline demo.

    It reads the retrieved memory block and answers from it. This proves the
    memory pipeline, not the model's language ability.
    """

    def __init__(self) -> None:
        self.calls: list[list[dict[str, str]]] = []

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 800,
    ) -> LLMResponse:
        self.calls.append(messages)
        user_text = ""
        context = ""
        for message in messages:
            if message["role"] == "user":
                user_text = message["content"]
            if message["role"] == "system" and "[M:" in message["content"]:
                context = message["content"]

        if "忘记" in user_text or "删除" in user_text:
            return LLMResponse("好的，已按你的要求删除相关记忆。")

        is_question = user_text.rstrip().endswith(("？", "?")) or "吗" in user_text
        if not is_question:
            return LLMResponse("好的，我记下了。")

        intents: list[tuple[tuple[str, ...], str]] = [
            (("邮箱", "email", "邮件地址"), "用户的邮箱是"),
            (("会员", "等级", "级别"), "用户的会员等级是"),
            (("住", "城市", "哪里"), "用户当前住在"),
            (("名字", "叫什么", "姓名"), "用户的名字是"),
            (("偏好", "喜欢", "习惯"), "用户偏好："),
        ]
        parts: list[str] = []
        for keywords, needle in intents:
            if not any(keyword in user_text.lower() for keyword in keywords):
                continue
            line = self._find_line(context, needle)
            if line is not None:
                memory_id, content = line
                parts.append(f"{self._sentence(content)} [M:{memory_id}]")

        if parts:
            return LLMResponse("；".join(parts) + "。")
        return LLMResponse("我目前没有关于这个问题的记忆。")

    @staticmethod
    def _find_line(context: str, needle: str) -> tuple[str, str] | None:
        for line in context.splitlines():
            if needle not in line:
                continue
            if match := re.search(r"\[M:([0-9a-f]{6,16})\]", line):
                content = line.split(") ", 1)[-1].strip()
                return match.group(1), content
        return None

    @staticmethod
    def _sentence(content: str) -> str:
        content = content.rstrip("。").replace("用户的", "您的").replace("用户当前", "您当前")
        return content
