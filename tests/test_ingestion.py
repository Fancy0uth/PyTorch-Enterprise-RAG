"""Offline unit tests for Stage 1: multi-format parsing, parent-child chunking, cache, and sync."""

from __future__ import annotations

from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from src.config import Settings
from src.ingestion.chunker import ParentStore, TokenCounter, build_parent_child_chunks
from src.ingestion.contextualizer import ContextualCache, Contextualizer
from src.ingestion.models import ChildChunk, RawDocument
from src.ingestion.parser import compute_sha256, parse_document, scan_raw_docs
from src.ingestion.sync_pipeline import IncrementalSyncPipeline, SyncManifestStore
from src.retrieval.embeddings import SparseVec
from src.retrieval.qdrant_store import QdrantHybridStore


class _CountingMockPrefixLLM:
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def generate_prefix(self, *, chunk: ChildChunk, doc_context: str) -> str:
        self.calls.append(chunk.chunk_id)
        return f"该切片属于 {chunk.doc_version} 版本 {chunk.file_path} 的 {chunk.heading_path} 部分。"


class _MockDenseEmbedder:
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[float((len(t) % 7) + 1), 0.5, 0.25, 0.1] for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return [float((len(text) % 7) + 1), 0.5, 0.25, 0.1]


class _MockSparseEmbedder:
    def embed_documents(self, texts: list[str]) -> list[SparseVec]:
        return [SparseVec(indices=[1, 2], values=[1.0, 0.5]) for _ in texts]

    def embed_query(self, text: str) -> SparseVec:
        return SparseVec(indices=[1, 2], values=[1.0, 0.5])


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_scan_raw_docs_rbac_tagging_and_debug_budget(tmp_path: Path) -> None:
    """Verify extension filtering, RBAC/version tags, and internal_policy priority under max_files."""
    _write(tmp_path / "internal_policy" / "p1.md", "# Policy 1\ninternal text")
    _write(tmp_path / "internal_policy" / "p2.md", "# Policy 2\ninternal text")
    _write(tmp_path / "internal_policy" / "ignore.txt", "should be ignored")
    _write(tmp_path / "v1.13.1" / "docs" / "a.rst", "A\n=\nhello")
    _write(tmp_path / "v1.13.1" / "torch" / "b.py", "def f():\n    return 1\n")
    _write(tmp_path / "v2.5.1" / "docs" / "c.rst", "C\n=\nworld")
    _write(tmp_path / "v2.5.1" / "torch" / "d.py", "def g():\n    return 2\n")
    _write(tmp_path / "unknown_dir" / "x.md", "# Ignored dir")

    # With max_files=4: must include BOTH internal_policy files + 1 from v1.13.1 + 1 from v2.5.1
    docs = scan_raw_docs(tmp_path, max_files=4)
    assert len(docs) == 4

    by_path = {d.file_path: d for d in docs}
    assert "internal_policy/p1.md" in by_path
    assert "internal_policy/p2.md" in by_path
    assert by_path["internal_policy/p1.md"].access_level == "internal"
    assert by_path["internal_policy/p1.md"].doc_version == "internal"

    public_versions = {d.doc_version for d in docs if d.access_level == "public"}
    assert public_versions == {"v1.13.1", "v2.5.1"}

    # With max_files=0: include all 6 valid files across all three directories
    all_docs = scan_raw_docs(tmp_path, max_files=0)
    assert len(all_docs) == 6
    assert all(d.ext in {".rst", ".md", ".py"} for d in all_docs)


def test_rst_parser_preserves_code_block_and_tables_without_splitting(tmp_path: Path) -> None:
    """Verify .rst heading_path hierarchy and atomic protection of .. code-block:: and grid tables."""
    rst_code = (
        ".. code-block:: python\n\n"
        "    import torch\n"
        "    from torch.utils.data import DataLoader\n"
        "    loader = DataLoader(dataset, batch_size=32, num_workers=4, pin_memory=True)\n"
        "    for step, batch in enumerate(loader):\n"
        "        loss = model(batch)\n"
    ).strip()
    rst_table = (
        "+---------------+-----------+------------------------+\n"
        "| Parameter     | Default   | Meaning                |\n"
        "+===============+===========+========================+\n"
        "| num_workers   | 0         | Subprocesses for load  |\n"
        "+---------------+-----------+------------------------+\n"
        "| pin_memory    | False     | Copy to CUDA pinned    |\n"
        "+---------------+-----------+------------------------+"
    )
    rst_content = (
        "Data Loading Utility\n"
        "====================\n\n"
        "Intro paragraph explaining PyTorch data loading.\n\n"
        "Multi-process Loading\n"
        "---------------------\n\n"
        f"{rst_code}\n\n"
        f"{rst_table}\n\n"
        "Closing paragraph after table.\n"
    )
    doc = RawDocument(
        file_path="v2.5.1/docs/data.rst",
        abs_path=tmp_path / "data.rst",
        ext=".rst",
        doc_version="v2.5.1",
        access_level="public",
        sha256=compute_sha256(rst_content),
        content=rst_content,
    )

    sections = parse_document(doc)
    headings = [s.heading_path for s in sections]
    assert "Data Loading Utility > Multi-process Loading" in headings

    # Force a very small child token budget to verify code-blocks and tables are STILL never split
    parents, children = build_parent_child_chunks(
        sections,
        parent_target_tokens=300,
        child_target_tokens=20,
        child_overlap_tokens=0,
        counter=TokenCounter(),
    )
    assert len(parents) >= 1
    assert any(rst_code in c.text for c in children), "RST .. code-block:: was split across chunks"
    assert any(rst_table in c.text for c in children), "RST grid table was split across chunks"
    for child in children:
        assert child.doc_version == "v2.5.1"
        assert child.access_level == "public"
        assert child.parent_id


def test_markdown_parser_preserves_table_and_fenced_code_without_splitting(tmp_path: Path) -> None:
    """Verify .md heading stack ignores # inside code fences and never splits Markdown tables."""
    md_table = (
        "| 故障现象 | 首选排查命令 | 责任团队 |\n"
        "| --- | --- | --- |\n"
        "| CUDA OOM | nvidia-smi --query-gpu=memory.used | 训练平台组 |\n"
        "| NCCL Timeout | export TORCH_NCCL_BLOCKING_WAIT=1 | 网络基础设施组 |"
    )
    md_code = (
        "```bash\n"
        "# This comment must NOT be treated as a Markdown heading\n"
        "export TORCH_NCCL_ASYNC_ERROR_HANDLING=1\n"
        "torchrun --nproc_per_node=8 train.py\n"
        "```"
    )
    md_content = (
        "# 训练平台排障手册\n\n"
        "## 显存与通信故障\n\n"
        "请按如下对照表快速定位：\n\n"
        f"{md_table}\n\n"
        "### 标准启动脚本\n\n"
        f"{md_code}\n"
    )
    doc = RawDocument(
        file_path="internal_policy/troubleshooting.md",
        abs_path=tmp_path / "troubleshooting.md",
        ext=".md",
        doc_version="internal",
        access_level="internal",
        sha256=compute_sha256(md_content),
        content=md_content,
    )

    sections = parse_document(doc)
    headings = [s.heading_path for s in sections]
    assert "训练平台排障手册 > 显存与通信故障" in headings
    assert "训练平台排障手册 > 显存与通信故障 > 标准启动脚本" in headings
    assert not any("This comment must NOT" in h for h in headings)

    _, children = build_parent_child_chunks(
        sections,
        parent_target_tokens=300,
        child_target_tokens=18,
        child_overlap_tokens=0,
    )
    assert any(md_table in c.text for c in children), "Markdown table was split across chunks"
    assert any(md_code in c.text for c in children), "Markdown code fence was split across chunks"
    assert all(c.access_level == "internal" and c.doc_version == "internal" for c in children)


def test_python_ast_parser_splits_by_class_and_function_boundaries(tmp_path: Path) -> None:
    """Verify stdlib ast splitting preserves module path, class/method boundaries, and signatures."""
    py_source = '''"""Custom optimizer module."""

def helper_clip(value: float, max_val: float = 1.0) -> float:
    """Clamp gradient norm."""
    return min(value, max_val)


class AdamWLite:
    """Minimal AdamW optimizer."""

    def __init__(self, lr: float = 1e-3, fused: bool = False) -> None:
        self.lr = lr
        self.fused = fused

    def step(self, closure=None) -> None:
        """Perform a single optimization step."""
        if closure is not None:
            closure()
'''
    doc = RawDocument(
        file_path="v2.5.1/torch/optim/adamw_lite.py",
        abs_path=tmp_path / "adamw_lite.py",
        ext=".py",
        doc_version="v2.5.1",
        access_level="public",
        sha256=compute_sha256(py_source),
        content=py_source,
    )

    sections = parse_document(doc)
    headings = [s.heading_path for s in sections]

    assert any("torch.optim.adamw_lite.helper_clip" in h and "def helper_clip" in h for h in headings)
    assert any("torch.optim.adamw_lite.AdamWLite.__init__" in h and "fused: bool" in h for h in headings)
    assert any("torch.optim.adamw_lite.AdamWLite.step" in h and "def step" in h for h in headings)


@pytest.mark.asyncio
async def test_contextualizer_sha256_cache_hits_zero_duplicate_llm_calls(tmp_path: Path) -> None:
    """Verify SHA-256 SQLite cache prevents any duplicate LLM calls on re-indexing."""
    cache = ContextualCache(tmp_path / "ctx_cache.db")
    fake_llm = _CountingMockPrefixLLM()
    contextualizer = Contextualizer(cache=cache, llm=fake_llm, max_concurrency=3)

    chunks_first_run = [
        ChildChunk(
            chunk_id="c1",
            parent_id="p1",
            file_path="v2.5.1/docs/data.rst",
            doc_version="v2.5.1",
            access_level="public",
            heading_path="DataLoader",
            text="DataLoader supports pin_memory_device in v2.5.1.",
            token_count=10,
            chunk_index=0,
        ),
        ChildChunk(
            chunk_id="c2",
            parent_id="p1",
            file_path="internal_policy/oom.md",
            doc_version="internal",
            access_level="internal",
            heading_path="OOM",
            text="Enable gradient checkpointing when GPU OOM occurs.",
            token_count=10,
            chunk_index=1,
        ),
    ]

    assert contextualizer.estimate_uncached(chunks_first_run) == 2
    stats1 = await contextualizer.enrich_chunks(chunks_first_run, enabled=True)
    assert stats1["llm_calls"] == 2
    assert stats1["cache_hits"] == 0
    assert len(fake_llm.calls) == 2
    assert chunks_first_run[0].contextual_prefix
    assert chunks_first_run[0].search_text.startswith(chunks_first_run[0].contextual_prefix)

    # Second run with fresh ChildChunk instances carrying identical (doc_version, file_path, text)
    chunks_second_run = [
        ChildChunk(
            chunk_id="c1-new-id",
            parent_id="p1",
            file_path="v2.5.1/docs/data.rst",
            doc_version="v2.5.1",
            access_level="public",
            heading_path="DataLoader",
            text="DataLoader supports pin_memory_device in v2.5.1.",
            token_count=10,
            chunk_index=0,
        ),
        ChildChunk(
            chunk_id="c2-new-id",
            parent_id="p1",
            file_path="internal_policy/oom.md",
            doc_version="internal",
            access_level="internal",
            heading_path="OOM",
            text="Enable gradient checkpointing when GPU OOM occurs.",
            token_count=10,
            chunk_index=1,
        ),
    ]

    assert contextualizer.estimate_uncached(chunks_second_run) == 0
    stats2 = await contextualizer.enrich_chunks(chunks_second_run, enabled=True)
    assert stats2["llm_calls"] == 0
    assert stats2["cache_hits"] == 2
    assert len(fake_llm.calls) == 2  # Strictly zero additional LLM requests
    assert chunks_second_run[0].contextual_prefix == chunks_first_run[0].contextual_prefix


@pytest.mark.asyncio
async def test_incremental_sync_added_modified_deleted_and_dry_run(tmp_path: Path) -> None:
    """Verify SHA-256 incremental sync handles dry-run, add, skip, modify (clean old), and delete."""
    raw_dir = tmp_path / "raw_docs"
    _write(raw_dir / "v1.13.1" / "docs" / "dl.rst", "DataLoader\n==========\nOld v1.13.1 text.")
    _write(raw_dir / "internal_policy" / "policy.md", "# 规范\n初版内部排障规范内容。")

    settings = Settings(
        _env_file=None,
        raw_docs_dir=raw_dir,
        embedding_dim=4,
        ingest_max_files=0,
        enable_bm25=True,
        enable_contextual_prefix=True,
    )
    qdrant_store = QdrantHybridStore(QdrantClient(":memory:"), "test_sync_col", embedding_dim=4)
    parent_store = ParentStore(tmp_path / "parent_store.db")
    manifest_store = SyncManifestStore(tmp_path / "sync_manifest.db")
    fake_llm = _CountingMockPrefixLLM()
    contextualizer = Contextualizer(ContextualCache(tmp_path / "ctx.db"), llm=fake_llm)

    pipeline = IncrementalSyncPipeline(
        settings,
        qdrant_store=qdrant_store,
        parent_store=parent_store,
        manifest_store=manifest_store,
        dense_embedder=_MockDenseEmbedder(),
        sparse_embedder=_MockSparseEmbedder(),
        contextualizer=contextualizer,
    )

    # 1. Dry-run estimates deltas and LLM calls without mutating stores
    dry = await pipeline.run(dry_run=True)
    assert dry.dry_run is True
    assert dry.added_files == 2
    assert dry.estimated_contextual_calls >= 2
    assert qdrant_store.count() == 0
    assert parent_store.count() == 0
    assert len(fake_llm.calls) == 0

    # 2. Initial sync ingests both files
    r1 = await pipeline.run()
    assert r1.added_files == 2
    assert r1.modified_files == 0
    assert r1.deleted_files == 0
    assert qdrant_store.count() == r1.children_written
    assert parent_store.count() == r1.parents_written

    # 3. Re-running with no file changes skips everything
    r2 = await pipeline.run()
    assert r2.unchanged_files == 2
    assert r2.added_files == 0
    assert r2.modified_files == 0
    assert r2.deleted_files == 0
    assert r2.children_written == 0

    # 4. Modify internal policy, delete v1.13.1 doc, add v2.5.1 doc
    _write(
        raw_dir / "internal_policy" / "policy.md",
        "# 规范\n修订版内部排障规范内容，增加了 NCCL 超时诊断步骤。",
    )
    (raw_dir / "v1.13.1" / "docs" / "dl.rst").unlink()
    _write(raw_dir / "v2.5.1" / "torch" / "optim.py", "def step_adamw(lr: float) -> float:\n    return lr\n")

    r3 = await pipeline.run()
    assert r3.added_files == 1
    assert r3.modified_files == 1
    assert r3.deleted_files == 1
    assert r3.unchanged_files == 0

    # Confirm deleted v1.13.1 doc is completely gone from Qdrant and ParentStore
    hits_v1 = qdrant_store.hybrid_search(
        query_dense=[1.0, 0.5, 0.25, 0.1],
        role="employee",
        doc_version="v1.13.1",
        enable_bm25=False,
    )
    assert hits_v1 == []

    # Confirm modified internal policy only reflects the NEW text (old text deleted)
    hits_internal = qdrant_store.hybrid_search(
        query_dense=[1.0, 0.5, 0.25, 0.1],
        role="employee",
        doc_version="internal",
        enable_bm25=False,
    )
    assert len(hits_internal) == 1
    assert "修订版" in str(hits_internal[0].payload["text"])
    assert "初版" not in str(hits_internal[0].payload["text"])
