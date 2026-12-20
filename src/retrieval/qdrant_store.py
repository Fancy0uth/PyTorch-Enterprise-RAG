"""Qdrant hybrid store supporting Named Vectors (dense + sparse), Payload indexes, and RRF."""

from __future__ import annotations

import logging
from typing import Any
from urllib.parse import urlparse

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    Fusion,
    FusionQuery,
    MatchAny,
    MatchValue,
    Modifier,
    PayloadSchemaType,
    PointStruct,
    Prefetch,
    ScoredPoint,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from src.config import Settings
from src.ingestion.models import ChildChunk
from src.retrieval.embeddings import SparseVec

logger = logging.getLogger(__name__)

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"
INDEXED_KEYWORD_FIELDS = ("doc_version", "access_level", "file_path")


def build_rbac_filter(role: str, doc_version: str | None = None) -> Filter:
    """Build Qdrant pre-filter enforcing RBAC access_level and optional doc_version.

    - guest (or any unknown role): strictly restricted to access_level == "public".
    - employee: allowed both "public" and "internal".
    """
    normalized_role = (role or "guest").strip().lower()
    if normalized_role == "employee":
        access_cond = FieldCondition(
            key="access_level",
            match=MatchAny(any=["public", "internal"]),
        )
    else:
        access_cond = FieldCondition(
            key="access_level",
            match=MatchValue(value="public"),
        )

    must_conditions: list[FieldCondition] = [access_cond]

    if doc_version and doc_version.strip().lower() not in {"all", "any", "*"}:
        must_conditions.append(
            FieldCondition(
                key="doc_version",
                match=MatchValue(value=doc_version.strip()),
            )
        )

    return Filter(must=must_conditions)


class QdrantHybridStore:
    """Manages Qdrant collection schema, payload indexes, incremental upserts, and RRF search."""

    def __init__(
        self,
        client: QdrantClient,
        collection_name: str,
        embedding_dim: int = 1024,
    ) -> None:
        self.client = client
        self.collection_name = collection_name
        self.embedding_dim = embedding_dim

    @classmethod
    def from_settings(cls, settings: Settings) -> QdrantHybridStore:
        host = (urlparse(settings.qdrant_url).hostname or "").lower()
        extra_kwargs: dict[str, Any] = {"check_compatibility": False}
        if host in {"localhost", "127.0.0.1", "::1"}:
            # Prevent Windows system HTTP proxies from hijacking local Qdrant loopback traffic.
            extra_kwargs["trust_env"] = False
        client = QdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key.get_secret_value() or None,
            timeout=30.0,
            **extra_kwargs,
        )
        return cls(
            client=client,
            collection_name=settings.qdrant_collection_name,
            embedding_dim=settings.embedding_dim,
        )

    def ensure_collection(self) -> None:
        """Create hybrid collection (dense + sparse) and keyword payload indexes if absent."""
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    DENSE_VECTOR_NAME: VectorParams(
                        size=self.embedding_dim,
                        distance=Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    SPARSE_VECTOR_NAME: SparseVectorParams(modifier=Modifier.IDF)
                },
            )

        # Local in-memory Qdrant ignores keyword payload indexes and emits a UserWarning.
        inner_client = getattr(self.client, "_client", None)
        if inner_client is not None and inner_client.__class__.__name__ == "QdrantLocal":
            return

        for field_name in INDEXED_KEYWORD_FIELDS:
            try:
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field_name,
                    field_schema=PayloadSchemaType.KEYWORD,
                )
            except Exception as exc:
                logger.debug("Skipping payload index creation for %s: %s", field_name, exc)

    def upsert_chunks(
        self,
        chunks: list[ChildChunk],
        dense_vectors: list[list[float]],
        sparse_vectors: list[SparseVec] | None = None,
        *,
        batch_size: int = 64,
    ) -> int:
        """Upsert child chunks with named dense (and optional sparse) vectors."""
        if not chunks:
            return 0
        if len(chunks) != len(dense_vectors):
            raise ValueError("chunks and dense_vectors length mismatch")
        if sparse_vectors is not None and len(sparse_vectors) != len(chunks):
            raise ValueError("chunks and sparse_vectors length mismatch")

        points: list[PointStruct] = []
        for idx, chunk in enumerate(chunks):
            vector_map: dict[str, Any] = {DENSE_VECTOR_NAME: dense_vectors[idx]}
            if sparse_vectors is not None and sparse_vectors[idx].indices:
                vector_map[SPARSE_VECTOR_NAME] = SparseVector(
                    indices=sparse_vectors[idx].indices,
                    values=sparse_vectors[idx].values,
                )
            points.append(
                PointStruct(
                    id=chunk.chunk_id,
                    vector=vector_map,
                    payload={
                        "chunk_id": chunk.chunk_id,
                        "parent_id": chunk.parent_id,
                        "file_path": chunk.file_path,
                        "doc_version": chunk.doc_version,
                        "access_level": chunk.access_level,
                        "heading_path": chunk.heading_path,
                        "text": chunk.text,
                        "contextual_prefix": chunk.contextual_prefix,
                        "chunk_index": chunk.chunk_index,
                        "token_count": chunk.token_count,
                    },
                )
            )

        for start in range(0, len(points), batch_size):
            self.client.upsert(
                collection_name=self.collection_name,
                points=points[start : start + batch_size],
            )
        return len(points)

    def delete_by_file(self, file_path: str) -> None:
        """Delete all indexed child vectors belonging to a specific file_path."""
        if not self.client.collection_exists(self.collection_name):
            return
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=FilterSelector(
                filter=Filter(
                    must=[
                        FieldCondition(
                            key="file_path",
                            match=MatchValue(value=file_path),
                        )
                    ]
                )
            ),
        )

    def hybrid_search(
        self,
        *,
        query_dense: list[float],
        query_sparse: SparseVec | None = None,
        role: str = "guest",
        doc_version: str | None = None,
        top_k: int = 20,
        enable_bm25: bool = True,
    ) -> list[ScoredPoint]:
        """Run RBAC-filtered hybrid RRF search (dense + sparse) or dense-only search."""
        if not self.client.collection_exists(self.collection_name):
            return []

        q_filter = build_rbac_filter(role=role, doc_version=doc_version)
        prefetch_limit = max(top_k * 2, 20)

        if enable_bm25 and query_sparse is not None and query_sparse.indices:
            resp = self.client.query_points(
                collection_name=self.collection_name,
                prefetch=[
                    Prefetch(
                        query=query_dense,
                        using=DENSE_VECTOR_NAME,
                        filter=q_filter,
                        limit=prefetch_limit,
                    ),
                    Prefetch(
                        query=SparseVector(
                            indices=query_sparse.indices,
                            values=query_sparse.values,
                        ),
                        using=SPARSE_VECTOR_NAME,
                        filter=q_filter,
                        limit=prefetch_limit,
                    ),
                ],
                query=FusionQuery(fusion=Fusion.RRF),
                limit=top_k,
                with_payload=True,
            )
            return list(resp.points)

        resp = self.client.query_points(
            collection_name=self.collection_name,
            query=query_dense,
            using=DENSE_VECTOR_NAME,
            query_filter=q_filter,
            limit=top_k,
            with_payload=True,
        )
        return list(resp.points)

    def count(self) -> int:
        if not self.client.collection_exists(self.collection_name):
            return 0
        return int(self.client.count(collection_name=self.collection_name, exact=True).count)
