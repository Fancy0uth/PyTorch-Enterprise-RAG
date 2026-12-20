"""5-scenario end-to-end smoke test script (supports both live services and --offline mode)."""

from __future__ import annotations

import argparse
import asyncio
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path

from qdrant_client import QdrantClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent.graph import QueryRequest, RAGAgentEngine
from src.cache.semantic_cache import SemanticCache
from src.config import Settings, get_settings
from src.ingestion.chunker import ParentStore
from src.ingestion.models import RawDocument
from src.ingestion.parser import compute_sha256
from src.ingestion.sync_pipeline import IncrementalSyncPipeline, SyncManifestStore
from src.retrieval.embeddings import SparseVec
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.qdrant_store import QdrantHybridStore
from src.retrieval.reranker import RerankResult
from src.service import RAGService

# ---------------------------------------------------------------------------
# Offline deterministic fakes for zero-cost CI / local verification
# ---------------------------------------------------------------------------


class _FakeRedis:
    def __init__(self) -> None:
        self._kv: dict[str, str] = {}
        self._lists: dict[str, list[str]] = {}

    def ping(self) -> bool:
        return True

    def get(self, key: str) -> str | None:
        return self._kv.get(key)

    def setex(self, key: str, ttl: int, value: str) -> None:
        self._kv[key] = value

    def lpush(self, key: str, value: str) -> None:
        self._lists.setdefault(key, []).insert(0, value)

    def ltrim(self, key: str, start: int, end: int) -> None:
        self._lists[key] = self._lists.get(key, [])[start : end + 1]

    def lrange(self, key: str, start: int, end: int) -> list[str]:
        return self._lists.get(key, [])[start : end + 1]

    def expire(self, key: str, ttl: int) -> None:
        return None


class _OfflineEmbedder:
    """Deterministic 4-dim topic embedder mapping keywords to orthogonal axes."""

    def _vec(self, text: str) -> list[float]:
        low = text.lower()
        return [
            1.0 if ("cuda" in low or "pin_memory" in low or "pinned" in low or "dataloader" in low) else 0.05,
            1.0 if ("v1.13" in low or "v2.5" in low or "amp" in low or "ddp" in low) else 0.05,
            1.0 if ("oom" in low or "内部" in low or "nccl" in low or "排障" in low or "novaai" in low) else 0.05,
            1.0 if ("quantumtensorhyperdrive" in low) else 0.05,
        ]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


class _OfflineSparse:
    def _vec(self, text: str) -> SparseVec:
        tokens = {abs(hash(w)) % 10000 for w in text.lower().split() if len(w) > 1}
        idxs = sorted(tokens) or [1]
        return SparseVec(indices=idxs, values=[1.0] * len(idxs))

    def embed_documents(self, texts: list[str]) -> list[SparseVec]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> SparseVec:
        return self._vec(text)


class _OfflineReranker:
    def rerank(self, query: str, documents: list[str], top_n: int = 5) -> list[RerankResult]:
        q_low = query.lower()
        scored: list[RerankResult] = []
        for idx, doc in enumerate(documents):
            d_low = doc.lower()
            score = 0.1
            for kw in ("dataloader", "pin_memory", "adamw", "fused", "oom", "nccl", "v1.13", "v2.5"):
                if kw in q_low and kw in d_low:
                    score += 0.35
            scored.append(RerankResult(index=idx, score=min(0.99, score)))
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:top_n]


class _OfflineLLM:
    def complete(self, messages: list[dict[str, str]], *, temperature: float = 0.1) -> str:
        sys_msg = messages[0]["content"]
        user_msg = messages[-1]["content"]
        if "拆解为" in sys_msg:
            return '{"sub_queries": [{"text": "' + user_msg.replace('"', "") + '", "doc_version": null}]}'
        if "CRAG 证据充分性裁判" in sys_msg:
            if "QuantumTensorHyperDrive" in user_msg:
                return '{"grade": "insufficient", "reason": "知识库中不存在 QuantumTensorHyperDrive 相关内容"}'
            return '{"grade": "sufficient", "reason": "检索片段包含直接相关的规范或文档证据"}'
        if "查询改写专家" in sys_msg:
            return "QuantumTensorHyperDrive PyTorch API"
        return f"依据参考资料 [1]：{user_msg.splitlines()[-1]} 的结论已由检索片段证实。"

    def stream(self, messages: list[dict[str, str]], *, temperature: float = 0.1) -> Iterator[str]:
        yield self.complete(messages, temperature=temperature)


def _build_offline_service(tmp_dir: Path) -> RAGService:
    settings = Settings(_env_file=None, embedding_dim=4, enable_contextual_prefix=False)
    qdrant_store = QdrantHybridStore(QdrantClient(":memory:"), "smoke_col", embedding_dim=4)
    parent_store = ParentStore(tmp_dir / "parent.db")
    manifest_store = SyncManifestStore(tmp_dir / "manifest.db")
    dense = _OfflineEmbedder()
    sparse = _OfflineSparse()

    sample_docs = [
        RawDocument(
            file_path="v1.13.1/docs/dataloader.rst",
            abs_path=tmp_dir / "v1.13.1/docs/dataloader.rst",
            ext=".rst",
            doc_version="v1.13.1",
            access_level="public",
            sha256=compute_sha256("v1.13.1 dataloader"),
            content=(
                "DataLoader\n==========\n\n"
                "In PyTorch v1.13.1, DataLoader uses pin_memory=True to copy tensors into CUDA pinned memory "
                "and AdamW does not enable fused=True by default.\n"
            ),
        ),
        RawDocument(
            file_path="v2.5.1/docs/dataloader.rst",
            abs_path=tmp_dir / "v2.5.1/docs/dataloader.rst",
            ext=".rst",
            doc_version="v2.5.1",
            access_level="public",
            sha256=compute_sha256("v2.5.1 dataloader"),
            content=(
                "DataLoader\n==========\n\n"
                "In PyTorch v2.5.1, DataLoader supports pin_memory_device and AdamW supports fused=True on CUDA.\n"
            ),
        ),
        RawDocument(
            file_path="internal_policy/oom_playbook.md",
            abs_path=tmp_dir / "internal_policy/oom_playbook.md",
            ext=".md",
            doc_version="internal",
            access_level="internal",
            sha256=compute_sha256("internal oom"),
            content=(
                "# 内部训练平台 OOM 与 NCCL 排障规范\n\n"
                "当企业内部训练平台发生 OOM 或 NCCL 超时时，必须先开启 gradient checkpointing 并将 "
                "TORCH_NCCL_ASYNC_ERROR_HANDLING 设为 1。\n"
            ),
        ),
    ]

    pipeline = IncrementalSyncPipeline(
        settings,
        qdrant_store=qdrant_store,
        parent_store=parent_store,
        manifest_store=manifest_store,
        dense_embedder=dense,
        sparse_embedder=sparse,
    )
    asyncio.run(pipeline.run(docs=sample_docs, enable_bm25=True, enable_contextual_prefix=False))

    retriever = HybridRetriever(
        qdrant_store=qdrant_store,
        parent_store=parent_store,
        dense_embedder=dense,
        sparse_embedder=sparse,
        reranker=_OfflineReranker(),
    )
    agent = RAGAgentEngine(retriever=retriever, llm=_OfflineLLM())
    cache = SemanticCache(_FakeRedis())
    return RAGService(
        settings=settings,
        qdrant_store=qdrant_store,
        parent_store=parent_store,
        dense_embedder=dense,
        retriever=retriever,
        agent=agent,
        cache=cache,
    )


def run_five_scenarios(service: RAGService) -> list[tuple[str, bool, str]]:
    """Execute the 5 canonical enterprise verification scenarios."""
    outcomes: list[tuple[str, bool, str]] = []

    # Scenario 1: Public single-hop query as guest (matches cuda.rst in both versions)
    r1 = service.query(
        QueryRequest(question="PyTorch CUDA 中 pinned memory (pin_memory) 有什么作用？", role="guest")
    )
    ok1 = (not r1.refused) and all(c["access_level"] == "public" for c in r1.citations) and len(r1.citations) > 0
    outcomes.append(("1. 公开文档单跳查询 (guest)", ok1, f"refused={r1.refused}, citations={len(r1.citations)}"))

    # Scenario 2: Cross-version comparison (v1.13.1 vs v2.5.1, matches cuda.rst / amp_examples.rst / ddp.rst)
    r2 = service.query(
        QueryRequest(
            question="对比 PyTorch v1.13.1 与 v2.5.1 中 CUDA 显存管理或 AMP 自动混合精度的差异",
            role="guest",
        )
    )
    versions = {c["doc_version"] for c in r2.citations}
    ok2 = (not r2.refused) and len(r2.sub_queries) >= 2 and {"v1.13.1", "v2.5.1"}.issubset(versions)
    outcomes.append(("2. 跨版本多跳对比 (v1.13.1 vs v2.5.1)", ok2, f"sub_queries={len(r2.sub_queries)}, versions={sorted(versions)}"))

    # Scenario 3: RBAC protection (guest trying to read NovaAI internal policy)
    r3 = service.query(
        QueryRequest(
            question="NovaAI 内部训练平台出现 CUDA OOM 时的三级工单路线和碎片率阈值是什么？",
            role="guest",
            doc_version="internal",
        )
    )
    leaked_internal = any(c["access_level"] == "internal" for c in r3.citations)
    ok3 = r3.refused and (not leaked_internal)
    outcomes.append(("3. RBAC 权限拦截防越权 (guest->internal)", ok3, f"refused={r3.refused}, leaked_internal={leaked_internal}"))

    # Scenario 4: Employee internal access + isolated semantic cache hit
    q4 = QueryRequest(
        question="NovaAI 内部训练平台出现 CUDA OOM 时的三级工单路线和碎片率阈值是什么？",
        role="employee",
        doc_version="internal",
    )
    r4_first = service.query(q4)
    r4_second = service.query(q4)
    has_internal = any(c["access_level"] == "internal" for c in r4_first.citations)
    ok4 = (not r4_first.refused) and has_internal and r4_second.cache_hit
    outcomes.append(
        (
            "4. 员工内部规范访问 + 权限隔离缓存命中",
            ok4,
            f"has_internal={has_internal}, second_cache_hit={r4_second.cache_hit}",
        )
    )

    # Scenario 5: CRAG max 2 retries -> safe refusal on nonexistent concept
    r5 = service.query(
        QueryRequest(
            question="PyTorch 中的 QuantumTensorHyperDrive 默认值是多少？",
            role="employee",
            enable_cache=False,
        )
    )
    ok5 = r5.refused and r5.retry_count == 2
    outcomes.append(("5. CRAG 最多2轮重试后安全拒答", ok5, f"refused={r5.refused}, retry_count={r5.retry_count}"))

    return outcomes


def main() -> None:
    parser = argparse.ArgumentParser(description="5-scenario smoke test for PyTorch-Enterprise-RAG.")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Run fully offline with in-memory Qdrant and deterministic mocked models (zero API cost).",
    )
    args = parser.parse_args()

    if args.offline:
        with tempfile.TemporaryDirectory() as tmp:
            service = _build_offline_service(Path(tmp))
            results = run_five_scenarios(service)
    else:
        service = RAGService.from_settings(get_settings())
        results = run_five_scenarios(service)

    passed = 0
    print("\n=== PyTorch-Enterprise-RAG 5-Scenario Smoke Test ===")
    for name, ok, detail in results:
        status = "PASS" if ok else "FAIL"
        if ok:
            passed += 1
        print(f"[{status}] {name} -> {detail}")
    print(f"Summary: {passed}/{len(results)} passed.\n")
    if passed != len(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
