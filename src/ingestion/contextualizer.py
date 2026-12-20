"""Contextual Retrieval prefix generator with SHA-256 SQLite cache and async rate limiting."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from openai import AsyncOpenAI

from src.config import Settings
from src.ingestion.models import ChildChunk

logger = logging.getLogger(__name__)


def make_contextual_cache_key(doc_version: str, file_path: str, chunk_text: str) -> str:
    """Deterministic SHA-256 primary key over (doc_version, file_path, chunk_text)."""
    payload = f"{doc_version}\x00{file_path}\x00{chunk_text}".encode()
    return hashlib.sha256(payload).hexdigest()


class ContextualCache:
    """Persistent SQLite cache preventing duplicate LLM calls during re-indexing."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS contextual_prefixes (
                    content_hash TEXT PRIMARY KEY,
                    doc_version TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    prefix TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

    def get(self, content_hash: str) -> str | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT prefix FROM contextual_prefixes WHERE content_hash = ?",
                (content_hash,),
            ).fetchone()
        return str(row[0]) if row is not None else None

    def set(self, content_hash: str, doc_version: str, file_path: str, prefix: str) -> None:
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO contextual_prefixes (content_hash, doc_version, file_path, prefix, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(content_hash) DO UPDATE SET
                    prefix=excluded.prefix,
                    created_at=excluded.created_at
                """,
                (content_hash, doc_version, file_path, prefix, now),
            )

    def count(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) FROM contextual_prefixes").fetchone()
            return int(row[0]) if row else 0


class AsyncPrefixLLM(Protocol):
    """Protocol for generating a short 30-50 char contextual positioning prefix."""

    async def generate_prefix(self, *, chunk: ChildChunk, doc_context: str) -> str: ...


class OpenAIAsyncPrefixLLM:
    """OpenAI-compatible async LLM adapter for contextual retrieval prefixes."""

    def __init__(self, settings: Settings) -> None:
        self._model = settings.resolved_contextual_model
        self._client = AsyncOpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key.get_secret_value() or "EMPTY",
        )

    async def generate_prefix(self, *, chunk: ChildChunk, doc_context: str) -> str:
        prompt = (
            "你正在为企业研发知识库构建 Contextual Retrieval 上下文前缀。\n"
            f"文档版本：{chunk.doc_version}\n"
            f"文件路径：{chunk.file_path}\n"
            f"章节路径：{chunk.heading_path}\n"
            f"文档概要：{doc_context[:400]}\n\n"
            f"切片原文：\n{chunk.text[:800]}\n\n"
            "请用 30-50 个中文字符写一句精炼的全局背景定位前缀，说明该切片所属版本、模块和核心主题，"
            "不要重复原文细节，只输出前缀本身。"
        )
        resp = await self._client.chat.completions.create(
            model=self._model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=96,
        )
        return (resp.choices[0].message.content or "").strip()


class Contextualizer:
    """Enriches ChildChunks with cached contextual prefixes under async concurrency limits."""

    def __init__(
        self,
        cache: ContextualCache,
        llm: AsyncPrefixLLM | None = None,
        *,
        max_concurrency: int = 5,
    ) -> None:
        self.cache = cache
        self.llm = llm
        self.max_concurrency = max(1, max_concurrency)

    def estimate_uncached(self, chunks: list[ChildChunk]) -> int:
        """Count how many chunks would trigger real LLM requests (cost guardrail)."""
        uncached = 0
        seen: set[str] = set()
        for chunk in chunks:
            key = make_contextual_cache_key(chunk.doc_version, chunk.file_path, chunk.text)
            if key in seen:
                continue
            seen.add(key)
            if self.cache.get(key) is None:
                uncached += 1
        return uncached

    async def enrich_chunks(
        self,
        chunks: list[ChildChunk],
        *,
        doc_contexts: dict[str, str] | None = None,
        enabled: bool = True,
    ) -> dict[str, int]:
        """Populate `chunk.contextual_prefix` in place and return hit/call metrics."""
        stats = {"cache_hits": 0, "llm_calls": 0, "skipped": 0, "errors": 0}
        if not enabled or not chunks:
            stats["skipped"] = len(chunks)
            return stats

        contexts = doc_contexts or {}
        sem = asyncio.Semaphore(self.max_concurrency)
        pending: list[tuple[ChildChunk, str]] = []

        for chunk in chunks:
            key = make_contextual_cache_key(chunk.doc_version, chunk.file_path, chunk.text)
            cached = self.cache.get(key)
            if cached is not None:
                chunk.contextual_prefix = cached
                stats["cache_hits"] += 1
            else:
                pending.append((chunk, key))

        if not pending or self.llm is None:
            stats["skipped"] += len(pending)
            return stats

        # Deduplicate identical keys inside the same batch
        in_flight: dict[str, asyncio.Task[str]] = {}

        async def _call_once(chunk: ChildChunk, key: str) -> str:
            async with sem:
                prefix = await self.llm.generate_prefix(  # type: ignore[union-attr]
                    chunk=chunk,
                    doc_context=contexts.get(chunk.file_path, chunk.heading_path),
                )
                cleaned = prefix.strip()
                self.cache.set(key, chunk.doc_version, chunk.file_path, cleaned)
                stats["llm_calls"] += 1
                return cleaned

        for chunk, key in pending:
            if key not in in_flight:
                in_flight[key] = asyncio.create_task(_call_once(chunk, key))

        for chunk, key in pending:
            try:
                chunk.contextual_prefix = await in_flight[key]
            except Exception as exc:  # pragma: no cover - defensive fallback
                logger.warning("Contextual prefix failed for %s: %s", chunk.file_path, exc)
                stats["errors"] += 1
                chunk.contextual_prefix = ""

        return stats
