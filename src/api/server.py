"""FastAPI server exposing health probe, JSON query, and SSE streaming endpoints."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from typing import Literal

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src.agent.graph import QueryRequest
from src.service import RAGService, get_rag_service


class QueryPayload(BaseModel):
    """Inbound HTTP request schema with RBAC identity and live ablation toggles."""

    question: str = Field(..., min_length=1, max_length=4000)
    role: Literal["guest", "employee"] = Field(default="guest")
    doc_version: str | None = Field(default=None)
    enable_bm25: bool = Field(default=True)
    enable_reranker: bool = Field(default=True)
    enable_crag_loop: bool = Field(default=True)
    enable_cache: bool = Field(default=True)
    top_k_final: int = Field(default=5, ge=1, le=20)

    def to_domain_request(self) -> QueryRequest:
        return QueryRequest(
            question=self.question.strip(),
            role=self.role,
            doc_version=self.doc_version,
            enable_bm25=self.enable_bm25,
            enable_reranker=self.enable_reranker,
            enable_crag_loop=self.enable_crag_loop,
            enable_cache=self.enable_cache,
            top_k_final=self.top_k_final,
        )


def _format_sse(event: str, data: object) -> str:
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


def create_app(service: RAGService | None = None) -> FastAPI:
    """Create FastAPI app with optional injected RAGService for offline tests."""
    app = FastAPI(
        title="PyTorch-Enterprise-RAG API",
        version="0.1.0",
        description="Enterprise Agentic RAG with RBAC filtering, RRF hybrid search, CRAG, and SSE.",
    )

    def _get_service() -> RAGService:
        return service if service is not None else get_rag_service()

    @app.get("/health")
    def health() -> dict[str, object]:
        return _get_service().health()

    @app.post("/api/v1/query")
    def query_sync(body: QueryPayload) -> dict[str, object]:
        started = time.perf_counter()
        result = _get_service().query(body.to_domain_request())
        elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
        payload = result.to_dict()
        payload["latency_ms"] = elapsed_ms
        return payload

    @app.post("/api/v1/query/stream")
    def query_stream(body: QueryPayload) -> StreamingResponse:
        svc = _get_service()
        req = body.to_domain_request()

        def event_generator() -> Iterator[str]:
            started = time.perf_counter()
            for item in svc.stream_query(req):
                if item["event"] == "done" and isinstance(item["data"], dict):
                    item["data"]["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
                yield _format_sse(item["event"], item["data"])

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("src.api.server:app", host="0.0.0.0", port=8000, reload=False)
