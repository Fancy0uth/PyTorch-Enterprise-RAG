"""Cross-encoder HTTP Reranker client (e.g. BAAI/bge-reranker-v2-m3) with clean protocol."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Protocol

import httpx

from src.config import Settings

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class RerankResult:
    """Single reranked document index and relevance score."""

    index: int
    score: float


class Reranker(Protocol):
    """Protocol for cross-encoder reranking."""

    def rerank(self, query: str, documents: list[str], top_n: int = 5) -> list[RerankResult]: ...


class HTTPReranker:
    """HTTP client compatible with SiliconFlow / Jina / Cohere `/rerank` APIs."""

    def __init__(self, settings: Settings, *, timeout_seconds: float = 15.0) -> None:
        self.base_url = settings.reranker_base_url.rstrip("/")
        self.api_key = settings.reranker_api_key.get_secret_value()
        self.model = settings.reranker_model
        self.timeout_seconds = timeout_seconds

    @property
    def endpoint(self) -> str:
        if self.base_url.endswith("/rerank"):
            return self.base_url
        return f"{self.base_url}/rerank"

    def rerank(self, query: str, documents: list[str], top_n: int = 5) -> list[RerankResult]:
        if not documents:
            return []
        if not self.api_key:
            raise RuntimeError("RERANKER_API_KEY is not configured")

        payload = {
            "model": self.model,
            "query": query,
            "documents": documents,
            "top_n": min(top_n, len(documents)),
            "return_documents": False,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        with httpx.Client(timeout=self.timeout_seconds) as client:
            for attempt in range(4):
                resp = client.post(self.endpoint, json=payload, headers=headers)
                if resp.status_code == 429 and attempt < 3:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                resp.raise_for_status()
                body = resp.json()
                break

        raw_results = body.get("results") or body.get("data") or []
        parsed: list[RerankResult] = []
        for item in raw_results:
            idx = int(item["index"])
            score = float(item.get("relevance_score", item.get("score", 0.0)))
            if 0 <= idx < len(documents):
                parsed.append(RerankResult(index=idx, score=score))

        parsed.sort(key=lambda r: r.score, reverse=True)
        return parsed[:top_n]
