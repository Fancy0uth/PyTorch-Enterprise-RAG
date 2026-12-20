"""Decoupled Dense (HTTP OpenAI-compatible) and Sparse (local CPU fastembed BM25) embedders."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Protocol

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from src.config import Settings

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class SparseVec:
    """Sparse vector representation compatible with Qdrant SparseVector."""

    indices: list[int]
    values: list[float]


class DenseEmbedder(Protocol):
    """Protocol for dense vector generation."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class SparseEmbedder(Protocol):
    """Protocol for sparse BM25 vector generation."""

    def embed_documents(self, texts: list[str]) -> list[SparseVec]: ...

    def embed_query(self, text: str) -> SparseVec: ...


class OpenAIDenseEmbedder:
    """HTTP dense embedder calling an OpenAI-compatible /embeddings endpoint (e.g. BAAI/bge-m3)."""

    def __init__(
        self,
        settings: Settings,
        *,
        batch_size: int = 32,
        min_interval_seconds: float = 0.0,
    ) -> None:
        self.model = settings.embedding_model
        self.batch_size = max(1, batch_size)
        self.min_interval_seconds = max(0.0, min_interval_seconds)
        self._last_call_ts = 0.0
        self._client = OpenAI(
            base_url=settings.embedding_base_url,
            api_key=settings.embedding_api_key.get_secret_value() or "EMPTY",
            timeout=60.0,
        )

    @retry(
        stop=stop_after_attempt(6),
        wait=wait_exponential(multiplier=2, min=2, max=35),
        reraise=True,
    )
    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        if self.min_interval_seconds > 0.0:
            elapsed = time.monotonic() - self._last_call_ts
            if elapsed < self.min_interval_seconds:
                time.sleep(self.min_interval_seconds - elapsed)
        self._last_call_ts = time.monotonic()
        resp = self._client.embeddings.create(model=self.model, input=batch)
        return [list(item.embedding) for item in resp.data]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            vectors.extend(self._embed_batch(texts[start : start + self.batch_size]))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._embed_batch([text])[0]


class FastEmbedBM25Embedder:
    """Local CPU sparse BM25 embedder powered by fastembed (lazy-loaded)."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self.model_name = settings.sparse_model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            self._settings.apply_hf_endpoint()
            from fastembed import SparseTextEmbedding

            self._model = SparseTextEmbedding(model_name=self.model_name)
        return self._model

    @staticmethod
    def _to_sparse_vec(raw) -> SparseVec:
        indices = [int(i) for i in raw.indices.tolist()]
        values = [float(v) for v in raw.values.tolist()]
        return SparseVec(indices=indices, values=values)

    def embed_documents(self, texts: list[str]) -> list[SparseVec]:
        if not texts:
            return []
        model = self._get_model()
        return [self._to_sparse_vec(vec) for vec in model.embed(texts)]

    def embed_query(self, text: str) -> SparseVec:
        model = self._get_model()
        if hasattr(model, "query_embed"):
            raw = next(iter(model.query_embed(text)))
        else:
            raw = next(iter(model.embed([text])))
        return self._to_sparse_vec(raw)
