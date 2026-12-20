"""Offline unit tests for Stage 2: RBAC filtering, RRF hybrid recall, reranker, LangGraph CRAG."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from pathlib import Path

from qdrant_client import QdrantClient

from src.agent.graph import QueryRequest, RAGAgentEngine
from src.config import Settings
from src.ingestion.chunker import ParentStore
from src.ingestion.models import RawDocument
from src.ingestion.parser import compute_sha256
from src.ingestion.sync_pipeline import IncrementalSyncPipeline, SyncManifestStore
from src.observability.langfuse_client import ObservabilityTracer
from src.retrieval.embeddings import SparseVec
from src.retrieval.hybrid_retriever import HybridRetriever, RetrievalOptions
from src.retrieval.qdrant_store import QdrantHybridStore
from src.retrieval.reranker import RerankResult


class _TopicDenseEmbedder:
    def _vec(self, text: str) -> list[float]:
        low = text.lower()
        return [
            1.0 if ("dataloader" in low or "v1.13" in low) else 0.05,
            1.0 if ("adamw" in low or "v2.5" in low or "fused" in low) else 0.05,
            1.0 if ("oom" in low or "internal" in low or "内部" in low) else 0.05,
            0.1,
        ]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


class _TopicSparseEmbedder:
    def __init__(self, *, should_fail: bool = False) -> None:
        self.should_fail = should_fail

    def embed_documents(self, texts: list[str]) -> list[SparseVec]:
        return [SparseVec(indices=[1, 2], values=[1.0, 0.5]) for _ in texts]

    def embed_query(self, text: str) -> SparseVec:
        if self.should_fail:
            raise RuntimeError("fastembed offline failure")
        return SparseVec(indices=[1, 2], values=[1.0, 0.5])


class _FakeReranker:
    def __init__(self, *, should_fail: bool = False) -> None:
        self.should_fail = should_fail

    def rerank(self, query: str, documents: list[str], top_n: int = 5) -> list[RerankResult]:
        if self.should_fail:
            raise TimeoutError("reranker API timeout")
        q_low = query.lower()
        scored = [
            RerankResult(index=i, score=0.95 if ("fused" in q_low and "fused" in d.lower()) else 0.5 - i * 0.01)
            for i, d in enumerate(documents)
        ]
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:top_n]


class _ScriptedCRAGLLM:
    """Scripted LLM controlling grade outcomes to deterministically test CRAG branches."""

    def __init__(self, *, fail_grade_times: int = 0) -> None:
        self.fail_grade_times = fail_grade_times
        self.grade_calls = 0
        self.rewrite_calls = 0

    def complete(self, messages: list[dict[str, str]], *, temperature: float = 0.1) -> str:
        sys_msg = messages[0]["content"]
        if "拆解为" in sys_msg:
            return '{"sub_queries": []}'
        if "CRAG 证据充分性裁判" in sys_msg:
            self.grade_calls += 1
            if self.grade_calls <= self.fail_grade_times:
                return '{"grade": "insufficient", "reason": "证据与问题不完全匹配"}'
            return '{"grade": "sufficient", "reason": "证据充分"}'
        if "查询改写专家" in sys_msg:
            self.rewrite_calls += 1
            return f"PyTorch DataLoader fused AdamW retry-{self.rewrite_calls}"
        return "根据检索到的参考资料 [1]，结论已核实。"

    def stream(self, messages: list[dict[str, str]], *, temperature: float = 0.1) -> Iterator[str]:
        yield from ["根据参考资料 ", "[1]，", "结论已核实。"]


def _seed_store(tmp_path: Path) -> tuple[QdrantHybridStore, ParentStore, _TopicDenseEmbedder]:
    settings = Settings(_env_file=None, embedding_dim=4, enable_contextual_prefix=False)
    qdrant = QdrantHybridStore(QdrantClient(":memory:"), "stage2_col", embedding_dim=4)
    parent_store = ParentStore(tmp_path / "parents.db")
    manifest = SyncManifestStore(tmp_path / "manifest.db")
    dense = _TopicDenseEmbedder()
    sparse = _TopicSparseEmbedder()

    docs = [
        RawDocument(
            file_path="v1.13.1/docs/dataloader.rst",
            abs_path=tmp_path / "v1.rst",
            ext=".rst",
            doc_version="v1.13.1",
            access_level="public",
            sha256=compute_sha256("v1"),
            content="DataLoader\n==========\nPyTorch v1.13.1 DataLoader uses pin_memory=True.",
        ),
        RawDocument(
            file_path="v2.5.1/docs/adamw.rst",
            abs_path=tmp_path / "v2.rst",
            ext=".rst",
            doc_version="v2.5.1",
            access_level="public",
            sha256=compute_sha256("v2"),
            content="AdamW\n=====\nPyTorch v2.5.1 AdamW supports fused=True on CUDA tensors.",
        ),
        RawDocument(
            file_path="internal_policy/oom.md",
            abs_path=tmp_path / "oom.md",
            ext=".md",
            doc_version="internal",
            access_level="internal",
            sha256=compute_sha256("int"),
            content="# 内部显存规范\n企业内部训练平台 OOM 必须开启 gradient checkpointing。",
        ),
    ]
    pipeline = IncrementalSyncPipeline(
        settings,
        qdrant_store=qdrant,
        parent_store=parent_store,
        manifest_store=manifest,
        dense_embedder=dense,
        sparse_embedder=sparse,
    )
    asyncio.run(pipeline.run(docs=docs, enable_bm25=True, enable_contextual_prefix=False))
    return qdrant, parent_store, dense


def test_rbac_guest_cannot_access_internal_even_with_forced_version(tmp_path: Path) -> None:
    """Verify Qdrant pre-filter strictly blocks guest from internal_policy documents."""
    qdrant, parent_store, dense = _seed_store(tmp_path)
    retriever = HybridRetriever(
        qdrant_store=qdrant,
        parent_store=parent_store,
        dense_embedder=dense,
        sparse_embedder=_TopicSparseEmbedder(),
        reranker=_FakeReranker(),
    )

    guest_forced = retriever.retrieve(
        "内部显存 OOM 规范",
        RetrievalOptions(role="guest", doc_version="internal"),
    )
    assert guest_forced.docs == []

    guest_all = retriever.retrieve("内部显存 OOM 规范", RetrievalOptions(role="guest"))
    assert all(d.access_level == "public" for d in guest_all.docs)

    emp_internal = retriever.retrieve(
        "内部显存 OOM 规范",
        RetrievalOptions(role="employee", doc_version="internal"),
    )
    assert len(emp_internal.docs) == 1
    assert emp_internal.docs[0].access_level == "internal"
    assert "gradient checkpointing" in emp_internal.docs[0].parent_text


def test_hybrid_retriever_graceful_degradation_on_bm25_and_reranker_errors(tmp_path: Path) -> None:
    """Verify BM25 and Reranker failures degrade cleanly without crashing retrieval."""
    qdrant, parent_store, dense = _seed_store(tmp_path)
    retriever = HybridRetriever(
        qdrant_store=qdrant,
        parent_store=parent_store,
        dense_embedder=dense,
        sparse_embedder=_TopicSparseEmbedder(should_fail=True),
        reranker=_FakeReranker(should_fail=True),
    )

    outcome = retriever.retrieve("v2.5.1 AdamW fused", RetrievalOptions(role="guest"))
    assert len(outcome.docs) >= 1
    assert "bm25_degraded" in outcome.degraded_flags
    assert "reranker_degraded" in outcome.degraded_flags
    assert outcome.used_bm25 is False
    assert outcome.used_reranker is False


def test_langgraph_multihop_cross_version_decomposition(tmp_path: Path) -> None:
    """Verify cross-version comparison decomposes into v1.13.1 and v2.5.1 sub-queries."""
    qdrant, parent_store, dense = _seed_store(tmp_path)
    retriever = HybridRetriever(
        qdrant_store=qdrant,
        parent_store=parent_store,
        dense_embedder=dense,
        sparse_embedder=_TopicSparseEmbedder(),
        reranker=_FakeReranker(),
    )
    agent = RAGAgentEngine(retriever=retriever, llm=_ScriptedCRAGLLM(fail_grade_times=0))

    result = agent.run(
        QueryRequest(question="对比 PyTorch v1.13.1 与 v2.5.1 的差异", role="guest")
    )
    assert result.refused is False
    assert len(result.sub_queries) == 2
    versions = {c["doc_version"] for c in result.citations}
    assert {"v1.13.1", "v2.5.1"}.issubset(versions)


def test_langgraph_crag_retry_then_recover(tmp_path: Path) -> None:
    """Verify CRAG rewrites once on insufficient evidence and recovers cleanly."""
    qdrant, parent_store, dense = _seed_store(tmp_path)
    retriever = HybridRetriever(
        qdrant_store=qdrant,
        parent_store=parent_store,
        dense_embedder=dense,
        sparse_embedder=_TopicSparseEmbedder(),
        reranker=_FakeReranker(),
    )
    llm = _ScriptedCRAGLLM(fail_grade_times=1)
    agent = RAGAgentEngine(retriever=retriever, llm=llm)

    result = agent.run(QueryRequest(question="AdamW fused 支持吗", role="guest"))
    assert result.refused is False
    assert result.retry_count == 1
    assert llm.rewrite_calls == 1


def test_langgraph_crag_max_two_retries_then_safe_refusal(tmp_path: Path) -> None:
    """Verify CRAG stops strictly after 2 retries and executes safe refusal."""
    qdrant, parent_store, dense = _seed_store(tmp_path)
    retriever = HybridRetriever(
        qdrant_store=qdrant,
        parent_store=parent_store,
        dense_embedder=dense,
        sparse_embedder=_TopicSparseEmbedder(),
        reranker=_FakeReranker(),
    )
    llm = _ScriptedCRAGLLM(fail_grade_times=99)
    agent = RAGAgentEngine(retriever=retriever, llm=llm)

    result = agent.run(QueryRequest(question="完全不存在的虚拟模块参数是什么？", role="employee"))
    assert result.refused is True
    assert result.retry_count == 2
    assert llm.rewrite_calls == 2
    assert result.citations == []


def test_langfuse_tracer_silent_degradation() -> None:
    """Verify Langfuse tracer silently degrades to no-op when unconfigured or disabled."""
    settings = Settings(_env_file=None, langfuse_enabled=False)
    tracer = ObservabilityTracer(settings)
    assert tracer.enabled is False
    with tracer.trace_span("unit_test_span", metadata={"k": "v"}) as span:
        span.update(output="ok")
    tracer.flush()
