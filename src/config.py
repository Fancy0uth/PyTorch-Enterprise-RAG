"""Centralized application settings powered by Pydantic Settings."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed configuration for models, infrastructure, ingestion, and ablation flags."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- 1. Generation LLM (OpenAI-compatible) ---
    llm_base_url: str = Field(
        default="https://api.deepseek.com/v1",
        description="OpenAI-compatible base URL for the generation LLM.",
    )
    llm_api_key: SecretStr = Field(
        default=SecretStr(""),
        description="API key for the generation LLM.",
    )
    llm_model: str = Field(
        default="deepseek-chat",
        description="Model identifier for the generation LLM.",
    )
    contextual_llm_model: str = Field(
        default="",
        description="Optional lighter model for contextual prefixes; defaults to llm_model.",
    )

    # --- 2. Dense Embedding API (OpenAI-compatible) ---
    embedding_base_url: str = Field(
        default="https://api.siliconflow.cn/v1",
        description="OpenAI-compatible base URL for dense embeddings.",
    )
    embedding_api_key: SecretStr = Field(
        default=SecretStr(""),
        description="API key for the dense embedding service.",
    )
    embedding_model: str = Field(
        default="BAAI/bge-m3",
        description="Dense embedding model name.",
    )
    embedding_dim: int = Field(
        default=1024,
        gt=0,
        description="Vector dimensionality of the dense embedding model.",
    )

    # --- 3. Reranker HTTP API ---
    reranker_base_url: str = Field(
        default="https://api.siliconflow.cn/v1",
        description="Base URL for the HTTP reranker service.",
    )
    reranker_api_key: SecretStr = Field(
        default=SecretStr(""),
        description="API key for the reranker service.",
    )
    reranker_model: str = Field(
        default="BAAI/bge-reranker-v2-m3",
        description="Reranker model name.",
    )

    # --- 4. Local Sparse BM25 & HuggingFace Mirror ---
    sparse_model_name: str = Field(
        default="Qdrant/bm25",
        description="Local fastembed sparse BM25 model identifier.",
    )
    hf_endpoint: str | None = Field(
        default=None,
        description="Optional HuggingFace mirror endpoint (e.g. https://hf-mirror.com).",
    )

    # --- 5. Qdrant & Redis ---
    qdrant_url: str = Field(
        default="http://localhost:6333",
        description="Qdrant HTTP endpoint.",
    )
    qdrant_api_key: SecretStr = Field(
        default=SecretStr(""),
        description="Optional Qdrant API key.",
    )
    qdrant_collection_name: str = Field(
        default="pytorch_enterprise_rag",
        min_length=1,
        description="Qdrant collection name storing hybrid vectors.",
    )
    redis_url: str = Field(
        default="redis://localhost:6379/0",
        description="Redis connection URL for caching.",
    )

    # --- 6. Langfuse Cloud Observability ---
    langfuse_enabled: bool = Field(
        default=False,
        description="Enable Langfuse tracing against cloud free tier.",
    )
    langfuse_host: str = Field(
        default="https://cloud.langfuse.com",
        description="Langfuse cloud host URL.",
    )
    langfuse_public_key: SecretStr = Field(
        default=SecretStr(""),
        description="Langfuse project public key.",
    )
    langfuse_secret_key: SecretStr = Field(
        default=SecretStr(""),
        description="Langfuse project secret key.",
    )

    # --- 7. Local Paths ---
    raw_docs_dir: Path = Field(
        default=Path("data/raw_docs"),
        description="Root directory containing versioned and internal raw documents.",
    )
    parent_store_path: Path = Field(
        default=Path("data/parent_store.db"),
        description="SQLite database path storing parent chunks.",
    )
    contextual_cache_path: Path = Field(
        default=Path("data/contextual_cache.db"),
        description="SQLite database path caching contextual retrieval prefixes.",
    )
    sync_manifest_path: Path = Field(
        default=Path("data/sync_manifest.db"),
        description="SQLite database path tracking ingested file SHA-256 hashes.",
    )

    # --- 8. Ingestion Controls ---
    ingest_max_files: int = Field(
        default=30,
        ge=0,
        description="Max files to ingest in debug mode (0 = ingest all files).",
    )

    # --- 9. Ablation Experiment Switches ---
    enable_bm25: bool = Field(
        default=True,
        description="Enable local fastembed BM25 sparse retrieval branch.",
    )
    enable_reranker: bool = Field(
        default=True,
        description="Enable cross-encoder reranking stage.",
    )
    enable_contextual_prefix: bool = Field(
        default=False,
        description="Enable LLM-generated contextual retrieval prefixes during ingestion.",
    )
    enable_crag_loop: bool = Field(
        default=True,
        description="Enable Corrective RAG query rewrite / fallback loop.",
    )
    enable_cache: bool = Field(
        default=True,
        description="Enable Redis caching for repeated queries.",
    )

    @field_validator("hf_endpoint", mode="before")
    @classmethod
    def _empty_str_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("llm_base_url", "embedding_base_url", "reranker_base_url", "qdrant_url")
    @classmethod
    def _strip_trailing_slash(cls, value: str) -> str:
        return value.strip().rstrip("/")

    @property
    def resolved_contextual_model(self) -> str:
        """Return the model name used for contextual prefix generation."""
        return self.contextual_llm_model.strip() or self.llm_model

    def apply_hf_endpoint(self) -> None:
        """Propagate configured HF_ENDPOINT to process environment for fastembed/HF hub."""
        if self.hf_endpoint:
            os.environ["HF_ENDPOINT"] = self.hf_endpoint


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached singleton Settings instance."""
    return Settings()
