"""Application facade wiring retrieval, LangGraph CRAG agent, semantic cache, and tracing."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from functools import lru_cache
from typing import Any

from src.agent.graph import AgentResult, QueryRequest, RAGAgentEngine
from src.agent.llm_client import ChatLLM, OpenAIChatLLM
from src.cache.semantic_cache import SemanticCache
from src.config import Settings, get_settings
from src.ingestion.chunker import ParentStore
from src.observability.langfuse_client import ObservabilityTracer
from src.retrieval.embeddings import (
    DenseEmbedder,
    FastEmbedBM25Embedder,
    OpenAIDenseEmbedder,
    SparseEmbedder,
)
from src.retrieval.hybrid_retriever import HybridRetriever, RetrievalOptions, RetrievedDoc
from src.retrieval.qdrant_store import QdrantHybridStore
from src.retrieval.reranker import HTTPReranker, Reranker

logger = logging.getLogger(__name__)


class RAGService:
    """Unified entry point shared by FastAPI, FastMCP, Streamlit UI, and smoke tests."""

    def __init__(
        self,
        *,
        settings: Settings,
        qdrant_store: QdrantHybridStore,
        parent_store: ParentStore,
        dense_embedder: DenseEmbedder,
        retriever: HybridRetriever,
        agent: RAGAgentEngine,
        cache: SemanticCache,
    ) -> None:
        self.settings = settings
        self.qdrant_store = qdrant_store
        self.parent_store = parent_store
        self.dense_embedder = dense_embedder
        self.retriever = retriever
        self.agent = agent
        self.cache = cache

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> RAGService:
        cfg = settings or get_settings()
        qdrant_store = QdrantHybridStore.from_settings(cfg)
        parent_store = ParentStore(cfg.parent_store_path)
        dense_embedder: DenseEmbedder = OpenAIDenseEmbedder(cfg)
        sparse_embedder: SparseEmbedder | None = FastEmbedBM25Embedder(cfg)
        reranker: Reranker | None = HTTPReranker(cfg)
        retriever = HybridRetriever(
            qdrant_store=qdrant_store,
            parent_store=parent_store,
            dense_embedder=dense_embedder,
            sparse_embedder=sparse_embedder,
            reranker=reranker,
        )
        llm: ChatLLM = OpenAIChatLLM(cfg)
        tracer = ObservabilityTracer(cfg)
        agent = RAGAgentEngine(retriever=retriever, llm=llm, tracer=tracer)
        cache = SemanticCache.from_settings(cfg)
        return cls(
            settings=cfg,
            qdrant_store=qdrant_store,
            parent_store=parent_store,
            dense_embedder=dense_embedder,
            retriever=retriever,
            agent=agent,
            cache=cache,
        )

    def _safe_embed_for_cache(self, question: str) -> list[float] | None:
        try:
            return self.dense_embedder.embed_query(question)
        except Exception as exc:
            logger.debug("Cache query embedding skipped: %s", exc)
            return None

    def retrieve_only(
        self,
        *,
        query: str,
        role: str = "guest",
        doc_version: str | None = None,
        top_k: int = 5,
        enable_bm25: bool | None = None,
        enable_reranker: bool | None = None,
    ) -> list[RetrievedDoc]:
        normalized_role = "employee" if role == "employee" else "guest"
        outcome = self.retriever.retrieve(
            query,
            RetrievalOptions(
                role=normalized_role,
                doc_version=doc_version,
                top_k_final=top_k,
                enable_bm25=self.settings.enable_bm25 if enable_bm25 is None else enable_bm25,
                enable_reranker=(
                    self.settings.enable_reranker if enable_reranker is None else enable_reranker
                ),
            ),
        )
        return outcome.docs

    def _lookup_cache(
        self,
        request: QueryRequest,
    ) -> tuple[AgentResult | None, list[float] | None, bool]:
        """Tier-1 exact Redis lookup first (0ms, no embedding); Tier-2 semantic lookup on miss."""
        if not request.enable_cache:
            return None, None, False

        exact_hit, cache_degraded = self.cache.get_exact(request)
        if exact_hit is not None:
            return exact_hit, None, False
        if cache_degraded:
            return None, None, True

        q_emb = self._safe_embed_for_cache(request.question)
        sem_hit, cache_degraded = self.cache.get_semantic(request, q_emb)
        return sem_hit, q_emb, cache_degraded

    def query(self, request: QueryRequest) -> AgentResult:
        """Execute full RAG pipeline with two-tier RBAC-isolated Redis cache."""
        cached, q_emb, cache_degraded = self._lookup_cache(request)
        if cached is not None:
            return cached

        result = self.agent.run(request)
        if cache_degraded and "cache_degraded" not in result.degraded_flags:
            result.degraded_flags.append("cache_degraded")

        if request.enable_cache and not cache_degraded:
            self.cache.set(request, result, query_embedding=q_emb)
        return result

    def stream_query(self, request: QueryRequest) -> Iterator[dict[str, Any]]:
        """Stream LangGraph steps, citations, and tokens (or instant cached replay)."""
        cached, q_emb, cache_degraded = self._lookup_cache(request)
        if cached is not None:
            yield {"event": "step", "data": {"node": "semantic_cache", "cache_hit": True}}
            yield {"event": "citations", "data": cached.citations}
            yield {"event": "token", "data": cached.answer}
            yield {"event": "done", "data": cached.to_dict()}
            return

        final_payload: dict[str, Any] | None = None
        for event in self.agent.stream_events(request):
            if event["event"] == "done":
                final_payload = dict(event["data"])
                if cache_degraded:
                    flags = list(final_payload.get("degraded_flags", []))
                    if "cache_degraded" not in flags:
                        flags.append("cache_degraded")
                    final_payload["degraded_flags"] = flags
                event = {"event": "done", "data": final_payload}
            yield event

        if final_payload is not None and request.enable_cache and not cache_degraded:
            self.cache.set(
                request,
                SemanticCache._dict_to_result(final_payload),
                query_embedding=q_emb,
            )

    def health(self) -> dict[str, Any]:
        """Non-throwing dependency health probe for /health and UI sidebar."""
        qdrant_ok = False
        indexed_children = 0
        try:
            indexed_children = self.qdrant_store.count()
            qdrant_ok = True
        except Exception:
            qdrant_ok = False

        redis_ok = self.cache.ping()
        parent_count = self.parent_store.count()
        return {
            "status": "ok" if qdrant_ok else "degraded",
            "qdrant": {"healthy": qdrant_ok, "indexed_children": indexed_children},
            "parent_store": {"healthy": True, "indexed_parents": parent_count},
            "redis": {"healthy": redis_ok},
            "defaults": {
                "enable_bm25": self.settings.enable_bm25,
                "enable_reranker": self.settings.enable_reranker,
                "enable_contextual_prefix": self.settings.enable_contextual_prefix,
                "enable_crag_loop": self.settings.enable_crag_loop,
                "enable_cache": self.settings.enable_cache,
            },
        }


@lru_cache(maxsize=1)
def get_rag_service() -> RAGService:
    """Process-wide singleton RAGService."""
    return RAGService.from_settings()
