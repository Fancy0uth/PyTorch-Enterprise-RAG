"""Offline unit tests for Stage 3: Semantic Cache, FastAPI SSE, FastMCP, Streamlit, Smoke Test."""

from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi.testclient import TestClient

from scripts.smoke_test import _build_offline_service, _FakeRedis, run_five_scenarios
from src.agent.graph import AgentResult, QueryRequest
from src.api.server import create_app
from src.cache.semantic_cache import SemanticCache
from src.mcp.server import build_mcp_server
from src.ui.app import highlight_child_in_parent


class _BrokenRedis:
    def ping(self) -> bool:
        raise ConnectionError("Redis offline")

    def get(self, key: str):
        raise ConnectionError("Redis offline")

    def setex(self, key: str, ttl: int, value: str):
        raise ConnectionError("Redis offline")


def test_semantic_cache_rbac_version_ablation_isolation_and_degradation() -> None:
    """Verify cache enforces RBAC/version/ablation isolation, cosine hit, and Redis outage fallback."""
    cache = SemanticCache(_FakeRedis(), similarity_threshold=0.92)

    emp_req = QueryRequest(
        question="企业内部 OOM 怎么排查？",
        role="employee",
        doc_version="internal",
        enable_bm25=True,
        enable_reranker=True,
    )
    emp_res = AgentResult(
        question=emp_req.question,
        answer="内部规范要求开启梯度检查点。",
        refused=False,
        role="employee",
        doc_version="internal",
    )
    assert cache.set(emp_req, emp_res, query_embedding=[1.0, 0.0, 0.0]) is True

    # 1. Exact hit for same employee + version + flags
    hit, degraded = cache.get(emp_req, query_embedding=[1.0, 0.0, 0.0])
    assert degraded is False
    assert hit is not None and hit.cache_hit is True and "梯度检查点" in hit.answer

    # 2. Semantic paraphrase hit (cosine > 0.99) inside SAME employee namespace
    paraphrase_req = QueryRequest(
        question="内部训练显存溢出如何排查？",
        role="employee",
        doc_version="internal",
        enable_bm25=True,
        enable_reranker=True,
    )
    sem_hit, _ = cache.get(paraphrase_req, query_embedding=[0.99, 0.1, 0.0])
    assert sem_hit is not None and sem_hit.cache_hit is True

    # 3. RBAC isolation: guest MUST NOT hit employee cache even with identical text & embedding
    guest_req = QueryRequest(
        question="企业内部 OOM 怎么排查？",
        role="guest",
        doc_version="internal",
        enable_bm25=True,
        enable_reranker=True,
    )
    guest_hit, _ = cache.get(guest_req, query_embedding=[1.0, 0.0, 0.0])
    assert guest_hit is None

    # 4. Version isolation & ablation flag isolation
    other_ver_req = QueryRequest(
        question="企业内部 OOM 怎么排查？",
        role="employee",
        doc_version="v2.5.1",
    )
    assert cache.get(other_ver_req, query_embedding=[1.0, 0.0, 0.0])[0] is None

    no_rerank_req = QueryRequest(
        question="企业内部 OOM 怎么排查？",
        role="employee",
        doc_version="internal",
        enable_reranker=False,
    )
    assert cache.get(no_rerank_req, query_embedding=[1.0, 0.0, 0.0])[0] is None

    # 5. Graceful degradation when Redis is down
    broken_cache = SemanticCache(_BrokenRedis())
    assert broken_cache.ping() is False
    miss, was_degraded = broken_cache.get(emp_req, query_embedding=[1.0, 0.0, 0.0])
    assert miss is None
    assert was_degraded is True
    assert broken_cache.set(emp_req, emp_res, query_embedding=[1.0, 0.0, 0.0]) is False


def test_fastapi_health_sync_and_sse_stream(tmp_path: Path) -> None:
    """Verify FastAPI /health, /api/v1/query, and /api/v1/query/stream SSE events."""
    service = _build_offline_service(tmp_path)
    app = create_app(service=service)
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    resp = client.post(
        "/api/v1/query",
        json={"question": "DataLoader 的 pin_memory 有什么作用？", "role": "guest"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["refused"] is False
    assert body["citations"]
    assert "latency_ms" in body

    # Stream endpoint returns SSE events (step, citations, token, done)
    with client.stream(
        "POST",
        "/api/v1/query/stream",
        json={
            "question": "对比 PyTorch v1.13.1 与 v2.5.1 的 DataLoader 差异",
            "role": "guest",
            "enable_cache": False,
        },
    ) as stream_resp:
        assert stream_resp.status_code == 200
        assert "text/event-stream" in stream_resp.headers["content-type"]
        raw_sse = "".join(stream_resp.iter_text())

    assert "event: step" in raw_sse
    assert "event: citations" in raw_sse
    assert "event: token" in raw_sse
    assert "event: done" in raw_sse


def test_fastmcp_server_tools_registered_and_callable(tmp_path: Path) -> None:
    """Verify FastMCP exposes all 3 enterprise RAG tools and enforces RBAC."""
    service = _build_offline_service(tmp_path)
    mcp = build_mcp_server(service=service)

    async def _exercise() -> None:
        tools = await mcp.list_tools()
        tool_names = {t.name for t in tools}
        assert {"search_pytorch_knowledge", "ask_pytorch_rag", "list_knowledge_versions"}.issubset(
            tool_names
        )

        # Guest search against internal version must return empty list
        guest_res = await mcp.call_tool(
            "search_pytorch_knowledge",
            {"query": "内部 OOM 排障", "role": "guest", "doc_version": "internal"},
        )
        assert "oom_playbook.md" not in str(guest_res)

        emp_res = await mcp.call_tool(
            "search_pytorch_knowledge",
            {"query": "内部 OOM 排障", "role": "employee", "doc_version": "internal"},
        )
        assert "oom_playbook.md" in str(emp_res)

    asyncio.run(_exercise())


def test_streamlit_parent_child_highlight_helper() -> None:
    """Verify child snippet is highlighted inside parent context and HTML is safely escaped."""
    parent = "Header <script>alert(1)</script>\n\nEnable pin_memory=True for CUDA.\n\nFooter."
    child = "Enable pin_memory=True for CUDA."
    rendered = highlight_child_in_parent(parent, child)
    assert "<mark " in rendered
    assert "Enable pin_memory=True for CUDA.</mark>" in rendered
    assert "<script>" not in rendered
    assert "&lt;script&gt;" in rendered


def test_five_scenario_smoke_test_offline(tmp_path: Path) -> None:
    """Verify all 5 canonical enterprise smoke scenarios pass offline."""
    service = _build_offline_service(tmp_path)
    results = run_five_scenarios(service)
    assert len(results) == 5
    for name, ok, detail in results:
        assert ok, f"Smoke scenario failed: {name} ({detail})"


def test_exact_cache_hit_short_circuits_without_embedding_call(tmp_path: Path) -> None:
    """Verify Tier-1 exact Redis hit triggers zero dense embedding API calls."""
    service = _build_offline_service(tmp_path)
    orig_embed_query = service.dense_embedder.embed_query
    embed_calls = 0

    def counting_embed_query(text: str) -> list[float]:
        nonlocal embed_calls
        embed_calls += 1
        return orig_embed_query(text)

    service.dense_embedder.embed_query = counting_embed_query  # type: ignore[method-assign]

    req = QueryRequest(question="PyTorch CUDA 中 pinned memory 有什么作用？", role="guest")
    first = service.query(req)
    assert first.cache_hit is False
    calls_after_first = embed_calls
    assert calls_after_first >= 1

    # Second identical query must short-circuit at Tier-1 exact cache with ZERO new embedding calls
    second = service.query(req)
    assert second.cache_hit is True
    assert embed_calls == calls_after_first
