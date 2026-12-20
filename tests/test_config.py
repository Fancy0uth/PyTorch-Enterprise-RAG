"""Offline unit tests for project configuration and ablation switches."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.config import Settings, get_settings


def test_default_settings_load_without_env_file(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify defaults for separated model configs, ingestion limit, and ablation flags."""
    for key in (
        "LLM_BASE_URL",
        "LLM_API_KEY",
        "LLM_MODEL",
        "CONTEXTUAL_LLM_MODEL",
        "EMBEDDING_BASE_URL",
        "EMBEDDING_API_KEY",
        "EMBEDDING_MODEL",
        "EMBEDDING_DIM",
        "RERANKER_BASE_URL",
        "RERANKER_API_KEY",
        "RERANKER_MODEL",
        "QDRANT_COLLECTION_NAME",
        "HF_ENDPOINT",
        "INGEST_MAX_FILES",
        "ENABLE_BM25",
        "ENABLE_RERANKER",
        "ENABLE_CONTEXTUAL_PREFIX",
        "ENABLE_CRAG_LOOP",
        "ENABLE_CACHE",
    ):
        monkeypatch.delenv(key, raising=False)

    settings = Settings(_env_file=None)

    assert settings.llm_model == "deepseek-chat"
    assert settings.resolved_contextual_model == "deepseek-chat"
    assert settings.embedding_model == "BAAI/bge-m3"
    assert settings.embedding_dim == 1024
    assert settings.reranker_model == "BAAI/bge-reranker-v2-m3"
    assert settings.qdrant_collection_name == "pytorch_enterprise_rag"
    assert settings.hf_endpoint is None
    assert settings.ingest_max_files == 30

    assert settings.enable_bm25 is True
    assert settings.enable_reranker is True
    assert settings.enable_contextual_prefix is False
    assert settings.enable_crag_loop is True
    assert settings.enable_cache is True


def test_env_overrides_separate_providers_and_ablation_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify cross-provider overrides, secret masking, trailing slash normalization, and switches."""
    monkeypatch.setenv("LLM_BASE_URL", "https://api.deepseek.com/v1/")
    monkeypatch.setenv("LLM_API_KEY", "sk-deepseek-test")
    monkeypatch.setenv("LLM_MODEL", "deepseek-chat")
    monkeypatch.setenv("CONTEXTUAL_LLM_MODEL", "deepseek-chat-mini")

    monkeypatch.setenv("EMBEDDING_BASE_URL", "https://api.siliconflow.cn/v1/")
    monkeypatch.setenv("EMBEDDING_API_KEY", "sk-embed-test")
    monkeypatch.setenv("EMBEDDING_MODEL", "BAAI/bge-m3")
    monkeypatch.setenv("EMBEDDING_DIM", "768")

    monkeypatch.setenv("RERANKER_BASE_URL", "https://rerank.example.com/v1/")
    monkeypatch.setenv("RERANKER_API_KEY", "sk-rerank-test")
    monkeypatch.setenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")

    monkeypatch.setenv("QDRANT_COLLECTION_NAME", "custom_collection")
    monkeypatch.setenv("HF_ENDPOINT", "https://hf-mirror.com")
    monkeypatch.setenv("INGEST_MAX_FILES", "0")
    monkeypatch.setenv("ENABLE_BM25", "false")
    monkeypatch.setenv("ENABLE_RERANKER", "false")
    monkeypatch.setenv("ENABLE_CONTEXTUAL_PREFIX", "true")
    monkeypatch.setenv("ENABLE_CRAG_LOOP", "false")
    monkeypatch.setenv("ENABLE_CACHE", "false")

    settings = Settings(_env_file=None)

    assert settings.llm_base_url == "https://api.deepseek.com/v1"
    assert settings.embedding_base_url == "https://api.siliconflow.cn/v1"
    assert settings.reranker_base_url == "https://rerank.example.com/v1"

    assert settings.llm_api_key.get_secret_value() == "sk-deepseek-test"
    assert settings.embedding_api_key.get_secret_value() == "sk-embed-test"
    assert settings.reranker_api_key.get_secret_value() == "sk-rerank-test"
    assert "sk-deepseek-test" not in repr(settings)
    assert "sk-embed-test" not in repr(settings)
    assert "sk-rerank-test" not in repr(settings)

    assert settings.resolved_contextual_model == "deepseek-chat-mini"
    assert settings.embedding_dim == 768
    assert settings.qdrant_collection_name == "custom_collection"
    assert settings.hf_endpoint == "https://hf-mirror.com"
    assert settings.ingest_max_files == 0

    assert settings.enable_bm25 is False
    assert settings.enable_reranker is False
    assert settings.enable_contextual_prefix is True
    assert settings.enable_crag_loop is False
    assert settings.enable_cache is False


def test_validation_rejects_invalid_numeric_bounds() -> None:
    """Verify negative INGEST_MAX_FILES and non-positive EMBEDDING_DIM fail validation."""
    with pytest.raises(ValidationError):
        Settings(_env_file=None, ingest_max_files=-1)

    with pytest.raises(ValidationError):
        Settings(_env_file=None, embedding_dim=0)


def test_empty_hf_endpoint_coerces_to_none_and_apply_sets_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify blank HF_ENDPOINT becomes None and non-empty propagates via apply_hf_endpoint."""
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    empty_settings = Settings(_env_file=None, hf_endpoint="   ")
    assert empty_settings.hf_endpoint is None
    empty_settings.apply_hf_endpoint()
    assert "HF_ENDPOINT" not in os.environ

    mirror_settings = Settings(_env_file=None, hf_endpoint="https://hf-mirror.com")
    mirror_settings.apply_hf_endpoint()
    assert os.environ["HF_ENDPOINT"] == "https://hf-mirror.com"


def test_get_settings_singleton_and_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify get_settings caches instance and local storage paths are Path objects."""
    get_settings.cache_clear()
    monkeypatch.setenv("QDRANT_COLLECTION_NAME", "singleton_test_col")
    first = get_settings()
    second = get_settings()
    assert first is second
    assert first.qdrant_collection_name == "singleton_test_col"
    assert isinstance(first.raw_docs_dir, Path)
    assert isinstance(first.parent_store_path, Path)
    get_settings.cache_clear()
