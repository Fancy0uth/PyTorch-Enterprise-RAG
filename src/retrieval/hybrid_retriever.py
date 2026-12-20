"""RBAC-enforced hybrid retriever combining Qdrant RRF, SQLite parent lookup, and reranking."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Literal

from src.ingestion.chunker import ParentStore
from src.retrieval.embeddings import DenseEmbedder, SparseEmbedder, SparseVec
from src.retrieval.qdrant_store import QdrantHybridStore
from src.retrieval.reranker import Reranker

logger = logging.getLogger(__name__)

UserRole = Literal["guest", "employee"]


@dataclass(slots=True)
class RetrievalOptions:
    """Per-request retrieval configuration supporting live ablation toggles."""

    role: UserRole = "guest"
    doc_version: str | None = None
    top_k_recall: int = 20
    top_k_final: int = 5
    enable_bm25: bool = True
    enable_reranker: bool = True


@dataclass(slots=True)
class RetrievedDoc:
    """Retrieved evidence unit pairing the matched child snippet with its full parent context."""

    chunk_id: str
    parent_id: str
    file_path: str
    doc_version: str
    access_level: str
    heading_path: str
    child_text: str
    parent_text: str
    contextual_prefix: str = ""
    retrieval_score: float = 0.0
    rerank_score: float | None = None
    final_score: float = 0.0

    def to_citation_dict(self, rank: int) -> dict[str, Any]:
        return {
            "rank": rank,
            "chunk_id": self.chunk_id,
            "parent_id": self.parent_id,
            "file_path": self.file_path,
            "doc_version": self.doc_version,
            "access_level": self.access_level,
            "heading_path": self.heading_path,
            "child_text": self.child_text,
            "parent_text": self.parent_text,
            "contextual_prefix": self.contextual_prefix,
            "retrieval_score": round(self.retrieval_score, 4),
            "rerank_score": round(self.rerank_score, 4) if self.rerank_score is not None else None,
            "final_score": round(self.final_score, 4),
        }


@dataclass(slots=True)
class RetrievalOutcome:
    """Full output from HybridRetriever including degradation telemetry."""

    docs: list[RetrievedDoc] = field(default_factory=list)
    used_bm25: bool = False
    used_reranker: bool = False
    degraded_flags: list[str] = field(default_factory=list)
    raw_hit_count: int = 0


class HybridRetriever:
    """Orchestrates Dense + BM25 RRF recall, ParentStore backtracking, and cross-encoder rerank."""

    def __init__(
        self,
        *,
        qdrant_store: QdrantHybridStore,
        parent_store: ParentStore,
        dense_embedder: DenseEmbedder,
        sparse_embedder: SparseEmbedder | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self.qdrant_store = qdrant_store
        self.parent_store = parent_store
        self.dense_embedder = dense_embedder
        self.sparse_embedder = sparse_embedder
        self.reranker = reranker

    def retrieve(self, query: str, options: RetrievalOptions | None = None) -> RetrievalOutcome:
        opts = options or RetrievalOptions()
        outcome = RetrievalOutcome()

        query_dense = self.dense_embedder.embed_query(query)
        query_sparse: SparseVec | None = None

        if opts.enable_bm25 and self.sparse_embedder is not None:
            try:
                query_sparse = self.sparse_embedder.embed_query(query)
                if query_sparse.indices:
                    outcome.used_bm25 = True
            except Exception as exc:
                logger.warning("BM25 query encoding degraded to dense-only: %s", exc)
                outcome.degraded_flags.append("bm25_degraded")

        hits = self.qdrant_store.hybrid_search(
            query_dense=query_dense,
            query_sparse=query_sparse,
            role=opts.role,
            doc_version=opts.doc_version,
            top_k=opts.top_k_recall,
            enable_bm25=outcome.used_bm25,
        )
        outcome.raw_hit_count = len(hits)
        if not hits:
            return outcome

        # Defense-in-depth RBAC guard (in addition to Qdrant pre-filtering)
        allowed_levels = {"public", "internal"} if opts.role == "employee" else {"public"}

        parent_ids: list[str] = []
        dedup_hits = []
        seen_parents: set[str] = set()
        for hit in hits:
            payload = hit.payload or {}
            access_level = str(payload.get("access_level", "internal"))
            if access_level not in allowed_levels:
                continue
            pid = str(payload.get("parent_id") or payload.get("chunk_id") or hit.id)
            if pid in seen_parents:
                continue
            seen_parents.add(pid)
            parent_ids.append(pid)
            dedup_hits.append((hit, pid, payload))

        if not dedup_hits:
            return outcome

        parent_map = self.parent_store.get_parents(parent_ids)
        candidates: list[RetrievedDoc] = []
        for hit, pid, payload in dedup_hits:
            child_text = str(payload.get("text", ""))
            parent_obj = parent_map.get(pid)
            parent_text = parent_obj.text if parent_obj is not None else child_text
            score = float(hit.score)
            candidates.append(
                RetrievedDoc(
                    chunk_id=str(payload.get("chunk_id", hit.id)),
                    parent_id=pid,
                    file_path=str(payload.get("file_path", "")),
                    doc_version=str(payload.get("doc_version", "")),
                    access_level=str(payload.get("access_level", "public")),
                    heading_path=str(payload.get("heading_path", "")),
                    child_text=child_text,
                    parent_text=parent_text,
                    contextual_prefix=str(payload.get("contextual_prefix", "")),
                    retrieval_score=score,
                    rerank_score=None,
                    final_score=score,
                )
            )

        if opts.enable_reranker and self.reranker is not None:
            try:
                rerank_inputs = [
                    f"{doc.heading_path}\n{doc.child_text}" if doc.heading_path else doc.child_text
                    for doc in candidates
                ]
                reranked = self.reranker.rerank(query, rerank_inputs, top_n=opts.top_k_final)
                if reranked:
                    outcome.used_reranker = True
                    ordered: list[RetrievedDoc] = []
                    for item in reranked:
                        doc = candidates[item.index]
                        doc.rerank_score = item.score
                        doc.final_score = item.score
                        ordered.append(doc)
                    outcome.docs = ordered
                    return outcome
            except Exception as exc:
                logger.warning("Reranker degraded to RRF/dense order: %s", exc)
                outcome.degraded_flags.append("reranker_degraded")

        outcome.docs = candidates[: opts.top_k_final]
        return outcome
