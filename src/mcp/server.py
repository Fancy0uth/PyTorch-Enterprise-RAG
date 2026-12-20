"""FastMCP server exposing RBAC hybrid search and CRAG Q&A tools."""

from __future__ import annotations

from typing import Any, Literal

from fastmcp import FastMCP

from src.agent.graph import QueryRequest
from src.service import RAGService, get_rag_service


def build_mcp_server(service: RAGService | None = None) -> FastMCP:
    """Create FastMCP instance bound to an optional injected RAGService."""
    mcp = FastMCP("PyTorch-Enterprise-RAG")

    def _get_service() -> RAGService:
        return service if service is not None else get_rag_service()

    @mcp.tool()
    def search_pytorch_knowledge(
        query: str,
        role: Literal["guest", "employee"] = "guest",
        doc_version: str | None = None,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Search PyTorch multi-version docs/code and internal policies under RBAC enforcement."""
        docs = _get_service().retrieve_only(
            query=query,
            role=role,
            doc_version=doc_version,
            top_k=max(1, min(top_k, 15)),
        )
        return [doc.to_citation_dict(rank=idx) for idx, doc in enumerate(docs, start=1)]

    @mcp.tool()
    def ask_pytorch_rag(
        question: str,
        role: Literal["guest", "employee"] = "guest",
        doc_version: str | None = None,
        enable_bm25: bool = True,
        enable_reranker: bool = True,
        enable_crag_loop: bool = True,
        enable_cache: bool = True,
    ) -> dict[str, Any]:
        """Run full LangGraph multi-hop + CRAG Agentic RAG and return grounded answer with citations."""
        result = _get_service().query(
            QueryRequest(
                question=question,
                role=role,
                doc_version=doc_version,
                enable_bm25=enable_bm25,
                enable_reranker=enable_reranker,
                enable_crag_loop=enable_crag_loop,
                enable_cache=enable_cache,
            )
        )
        return result.to_dict()

    @mcp.tool()
    def list_knowledge_versions() -> dict[str, Any]:
        """Return available RBAC roles, document versions, and live index statistics."""
        health = _get_service().health()
        return {
            "roles": ["guest", "employee"],
            "doc_versions": ["v1.13.1", "v2.5.1", "internal"],
            "health": health,
        }

    return mcp


mcp_server = build_mcp_server()


if __name__ == "__main__":
    mcp_server.run()
