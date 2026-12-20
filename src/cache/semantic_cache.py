"""Redis semantic cache strictly partitioned by RBAC role, doc_version, and ablation flags."""

from __future__ import annotations

import hashlib
import json
import logging
import math
from typing import Any

import redis

from src.agent.graph import AgentResult, QueryRequest
from src.config import Settings

logger = logging.getLogger(__name__)


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _normalize_question(text: str) -> str:
    return " ".join(text.strip().lower().split())


class SemanticCache:
    """Two-level Redis cache (exact normalized + cosine semantic) with RBAC namespace isolation.

    Any Redis connectivity error degrades gracefully to cache miss without breaking queries.
    """

    def __init__(
        self,
        redis_client: Any | None,
        *,
        ttl_seconds: int = 1800,
        similarity_threshold: float = 0.86,
        max_namespace_entries: int = 100,
    ) -> None:
        self._redis = redis_client
        self.ttl_seconds = ttl_seconds
        self.similarity_threshold = similarity_threshold
        self.max_namespace_entries = max_namespace_entries

    @classmethod
    def from_settings(cls, settings: Settings) -> SemanticCache:
        try:
            client = redis.Redis.from_url(
                settings.redis_url,
                decode_responses=True,
                socket_connect_timeout=1.5,
                socket_timeout=1.5,
            )
            return cls(redis_client=client)
        except Exception as exc:
            logger.warning("Redis client initialization failed; semantic cache disabled: %s", exc)
            return cls(redis_client=None)

    @staticmethod
    def build_namespace(req: QueryRequest) -> str:
        """Isolate cache space by role, doc_version, and active ablation switches."""
        ver = (req.doc_version or "all").strip().lower()
        return (
            f"ragcache:v1:role={req.role}:ver={ver}:"
            f"bm25={int(req.enable_bm25)}:rerank={int(req.enable_reranker)}:"
            f"crag={int(req.enable_crag_loop)}:k={req.top_k_final}"
        )

    @staticmethod
    def _exact_key(namespace: str, question: str) -> str:
        q_hash = hashlib.sha256(_normalize_question(question).encode("utf-8")).hexdigest()[:24]
        return f"{namespace}:exact:{q_hash}"

    @staticmethod
    def _semantic_list_key(namespace: str) -> str:
        return f"{namespace}:semantic_entries"

    def ping(self) -> bool:
        if self._redis is None:
            return False
        try:
            return bool(self._redis.ping())
        except Exception:
            return False

    def get_exact(self, req: QueryRequest) -> tuple[AgentResult | None, bool]:
        """Tier-1 O(1) normalized exact lookup in Redis (zero embedding API calls)."""
        if not req.enable_cache or self._redis is None:
            return None, False

        namespace = self.build_namespace(req)
        try:
            raw = self._redis.get(self._exact_key(namespace, req.question))
            if raw:
                return self._deserialize(raw), False
            return None, False
        except Exception as exc:
            logger.warning("Redis exact cache read degraded gracefully: %s", exc)
            return None, True

    def get_semantic(
        self,
        req: QueryRequest,
        query_embedding: list[float] | None,
    ) -> tuple[AgentResult | None, bool]:
        """Tier-2 cosine similarity lookup strictly within the isolated RBAC/version namespace."""
        if not req.enable_cache or self._redis is None or not query_embedding:
            return None, False

        namespace = self.build_namespace(req)
        try:
            entries = self._redis.lrange(
                self._semantic_list_key(namespace),
                0,
                self.max_namespace_entries - 1,
            )
            best_score = -1.0
            best_payload: dict[str, Any] | None = None
            for entry_raw in entries:
                entry = json.loads(entry_raw)
                sim = _cosine_similarity(query_embedding, entry.get("embedding", []))
                if sim > best_score:
                    best_score = sim
                    best_payload = entry.get("result")
            if best_payload is not None and best_score >= self.similarity_threshold:
                return self._dict_to_result(best_payload), False
            return None, False
        except Exception as exc:
            logger.warning("Redis semantic cache read degraded gracefully: %s", exc)
            return None, True

    def get(
        self,
        req: QueryRequest,
        query_embedding: list[float] | None = None,
    ) -> tuple[AgentResult | None, bool]:
        """Look up cached result across Tier-1 exact and Tier-2 semantic layers."""
        exact_hit, degraded = self.get_exact(req)
        if exact_hit is not None or degraded:
            return exact_hit, degraded
        return self.get_semantic(req, query_embedding)

    def set(
        self,
        req: QueryRequest,
        result: AgentResult,
        query_embedding: list[float] | None = None,
    ) -> bool:
        """Persist result under the strict RBAC + version + ablation namespace."""
        if not req.enable_cache or self._redis is None:
            return False

        namespace = self.build_namespace(req)
        result_dict = result.to_dict()
        result_dict["cache_hit"] = True
        try:
            self._redis.setex(
                self._exact_key(namespace, req.question),
                self.ttl_seconds,
                json.dumps(result_dict, ensure_ascii=False),
            )
            if query_embedding:
                sem_key = self._semantic_list_key(namespace)
                entry_json = json.dumps(
                    {"embedding": query_embedding, "result": result_dict},
                    ensure_ascii=False,
                )
                self._redis.lpush(sem_key, entry_json)
                self._redis.ltrim(sem_key, 0, self.max_namespace_entries - 1)
                self._redis.expire(sem_key, self.ttl_seconds)
            return True
        except Exception as exc:
            logger.warning("Redis cache write degraded gracefully: %s", exc)
            return False

    @classmethod
    def _deserialize(cls, raw: str) -> AgentResult:
        return cls._dict_to_result(json.loads(raw))

    @staticmethod
    def _dict_to_result(data: dict[str, Any]) -> AgentResult:
        return AgentResult(
            question=str(data.get("question", "")),
            answer=str(data.get("answer", "")),
            refused=bool(data.get("refused", False)),
            role=data.get("role", "guest"),
            doc_version=data.get("doc_version"),
            citations=list(data.get("citations", [])),
            sub_queries=list(data.get("sub_queries", [])),
            retry_count=int(data.get("retry_count", 0)),
            grade=str(data.get("grade", "sufficient")),
            grade_reason=str(data.get("grade_reason", "")),
            degraded_flags=list(data.get("degraded_flags", [])),
            trace_steps=list(data.get("trace_steps", [])),
            cache_hit=True,
        )
