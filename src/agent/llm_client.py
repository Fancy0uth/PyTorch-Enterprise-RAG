"""OpenAI-compatible Chat LLM protocol and resilient client wrapper."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from typing import Any, Protocol

from openai import OpenAI

from src.config import Settings

_JSON_BLOCK_RE = re.compile(r"\{[\s\S]*\}")


class ChatLLM(Protocol):
    """Protocol for synchronous and streaming chat completions."""

    def complete(self, messages: list[dict[str, str]], *, temperature: float = 0.1) -> str: ...

    def stream(self, messages: list[dict[str, str]], *, temperature: float = 0.1) -> Iterator[str]: ...


def extract_json_object(raw: str) -> dict[str, Any]:
    """Parse a JSON object from LLM text, tolerating Markdown code fences."""
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\n?", "", cleaned)
        cleaned = re.sub(r"\n?```$", "", cleaned).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    match = _JSON_BLOCK_RE.search(cleaned)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return {}


class OpenAIChatLLM:
    """OpenAI-compatible chat client reading LLM_BASE_URL / LLM_API_KEY / LLM_MODEL."""

    def __init__(self, settings: Settings, *, timeout_seconds: float = 60.0) -> None:
        self.model = settings.llm_model
        self._client = OpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key.get_secret_value() or "EMPTY",
            timeout=timeout_seconds,
        )

    def complete(self, messages: list[dict[str, str]], *, temperature: float = 0.1) -> str:
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=messages,  # type: ignore[arg-type]
            temperature=temperature,
        )
        return (resp.choices[0].message.content or "").strip()

    def stream(self, messages: list[dict[str, str]], *, temperature: float = 0.1) -> Iterator[str]:
        stream = self._client.chat.completions.create(
            model=self.model,
            messages=messages,  # type: ignore[arg-type]
            temperature=temperature,
            stream=True,
        )
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
