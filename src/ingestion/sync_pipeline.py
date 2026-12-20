"""SHA-256 incremental sync pipeline coordinating parsing, chunking, caching, and Qdrant."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from src.config import Settings, get_settings
from src.ingestion.chunker import ParentStore, build_parent_child_chunks
from src.ingestion.contextualizer import (
    ContextualCache,
    Contextualizer,
    OpenAIAsyncPrefixLLM,
)
from src.ingestion.models import ChildChunk, ParentChunk, RawDocument
from src.ingestion.parser import parse_document, scan_raw_docs
from src.retrieval.embeddings import (
    DenseEmbedder,
    FastEmbedBM25Embedder,
    OpenAIDenseEmbedder,
    SparseEmbedder,
    SparseVec,
)
from src.retrieval.qdrant_store import QdrantHybridStore

logger = logging.getLogger(__name__)


class SyncManifestStore:
    """SQLite manifest tracking ingested file paths and their SHA-256 content hashes."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS file_manifest (
                    file_path TEXT PRIMARY KEY,
                    sha256 TEXT NOT NULL,
                    doc_version TEXT NOT NULL,
                    access_level TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

    def get_all_hashes(self) -> dict[str, str]:
        with self._connect() as conn:
            rows = conn.execute("SELECT file_path, sha256 FROM file_manifest").fetchall()
        return {str(r[0]): str(r[1]) for r in rows}

    def upsert(self, doc: RawDocument) -> None:
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO file_manifest (file_path, sha256, doc_version, access_level, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(file_path) DO UPDATE SET
                    sha256=excluded.sha256,
                    doc_version=excluded.doc_version,
                    access_level=excluded.access_level,
                    updated_at=excluded.updated_at
                """,
                (doc.file_path, doc.sha256, doc.doc_version, doc.access_level, now),
            )

    def delete(self, file_path: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM file_manifest WHERE file_path = ?", (file_path,))


@dataclass(slots=True)
class SyncDiff:
    """Categorized file delta against the persisted SHA-256 manifest."""

    added: list[RawDocument] = field(default_factory=list)
    modified: list[RawDocument] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    unchanged: list[RawDocument] = field(default_factory=list)


@dataclass(slots=True)
class SyncReport:
    """Execution summary returned by IncrementalSyncPipeline.run."""

    added_files: int = 0
    modified_files: int = 0
    deleted_files: int = 0
    unchanged_files: int = 0
    parents_written: int = 0
    children_written: int = 0
    contextual_cache_hits: int = 0
    contextual_llm_calls: int = 0
    estimated_contextual_calls: int = 0
    dry_run: bool = False


class IncrementalSyncPipeline:
    """End-to-end offline indexing pipeline with SHA-256 delta detection."""

    def __init__(
        self,
        settings: Settings,
        *,
        qdrant_store: QdrantHybridStore,
        parent_store: ParentStore,
        manifest_store: SyncManifestStore,
        dense_embedder: DenseEmbedder,
        sparse_embedder: SparseEmbedder | None = None,
        contextualizer: Contextualizer | None = None,
    ) -> None:
        self.settings = settings
        self.qdrant_store = qdrant_store
        self.parent_store = parent_store
        self.manifest_store = manifest_store
        self.dense_embedder = dense_embedder
        self.sparse_embedder = sparse_embedder
        self.contextualizer = contextualizer

    def compute_diff(self, scanned_docs: list[RawDocument]) -> SyncDiff:
        existing = self.manifest_store.get_all_hashes()
        diff = SyncDiff()
        seen_paths: set[str] = set()

        for doc in scanned_docs:
            seen_paths.add(doc.file_path)
            old_hash = existing.get(doc.file_path)
            if old_hash is None:
                diff.added.append(doc)
            elif old_hash != doc.sha256:
                diff.modified.append(doc)
            else:
                diff.unchanged.append(doc)

        for old_path in sorted(existing):
            if old_path not in seen_paths:
                diff.deleted.append(old_path)

        return diff

    async def run(
        self,
        *,
        docs: list[RawDocument] | None = None,
        dry_run: bool = False,
        max_files: int | None = None,
        enable_bm25: bool | None = None,
        enable_contextual_prefix: bool | None = None,
    ) -> SyncReport:
        limit = self.settings.ingest_max_files if max_files is None else max_files
        use_bm25 = self.settings.enable_bm25 if enable_bm25 is None else enable_bm25
        use_ctx = (
            self.settings.enable_contextual_prefix
            if enable_contextual_prefix is None
            else enable_contextual_prefix
        )

        scanned = (
            docs
            if docs is not None
            else scan_raw_docs(self.settings.raw_docs_dir, max_files=limit)
        )
        diff = self.compute_diff(scanned)
        report = SyncReport(
            added_files=len(diff.added),
            modified_files=len(diff.modified),
            deleted_files=len(diff.deleted),
            unchanged_files=len(diff.unchanged),
            dry_run=dry_run,
        )

        # Parse & chunk all changed documents first so we can accurately estimate LLM calls
        to_upsert_docs = diff.added + diff.modified
        parsed_bundle: list[tuple[RawDocument, list[ParentChunk], list[ChildChunk]]] = []
        all_children: list[ChildChunk] = []
        doc_contexts: dict[str, str] = {}

        for doc in to_upsert_docs:
            sections = parse_document(doc)
            parents, children = build_parent_child_chunks(sections)
            parsed_bundle.append((doc, parents, children))
            all_children.extend(children)
            doc_contexts[doc.file_path] = doc.content[:400]

        if use_ctx and self.contextualizer is not None:
            report.estimated_contextual_calls = self.contextualizer.estimate_uncached(all_children)

        if dry_run:
            return report

        self.qdrant_store.ensure_collection()

        # 1. Remove deleted files from Qdrant, ParentStore, and manifest
        for deleted_path in diff.deleted:
            self.qdrant_store.delete_by_file(deleted_path)
            self.parent_store.delete_by_file(deleted_path)
            self.manifest_store.delete(deleted_path)

        # 2. Remove stale vectors & parents for modified files before re-inserting
        for mod_doc in diff.modified:
            self.qdrant_store.delete_by_file(mod_doc.file_path)
            self.parent_store.delete_by_file(mod_doc.file_path)

        if not parsed_bundle:
            return report

        # 3. Optional Contextual Retrieval enrichment (SQLite SHA-256 cached)
        if use_ctx and self.contextualizer is not None and all_children:
            ctx_stats = await self.contextualizer.enrich_chunks(
                all_children,
                doc_contexts=doc_contexts,
                enabled=True,
            )
            report.contextual_cache_hits = ctx_stats["cache_hits"]
            report.contextual_llm_calls = ctx_stats["llm_calls"]

        # 4. Embed & persist per document so manifest stays consistent per file
        for doc, parents, children in parsed_bundle:
            if children:
                texts = [c.search_text for c in children]
                dense_vecs = self.dense_embedder.embed_documents(texts)
                sparse_vecs: list[SparseVec] | None = None
                if use_bm25 and self.sparse_embedder is not None:
                    try:
                        sparse_vecs = self.sparse_embedder.embed_documents(texts)
                    except Exception as exc:
                        logger.warning("BM25 sparse encoding failed, falling back to dense-only: %s", exc)
                        sparse_vecs = None
                self.qdrant_store.upsert_chunks(children, dense_vecs, sparse_vecs)

            self.parent_store.upsert_parents(parents)
            self.manifest_store.upsert(doc)
            report.parents_written += len(parents)
            report.children_written += len(children)

        return report


def build_default_pipeline(settings: Settings | None = None) -> IncrementalSyncPipeline:
    """Wire up production adapters from Settings."""
    cfg = settings or get_settings()
    qdrant_store = QdrantHybridStore.from_settings(cfg)
    parent_store = ParentStore(cfg.parent_store_path)
    manifest_store = SyncManifestStore(cfg.sync_manifest_path)
    dense_embedder = OpenAIDenseEmbedder(cfg, min_interval_seconds=1.15)
    sparse_embedder = FastEmbedBM25Embedder(cfg) if cfg.enable_bm25 else None
    contextualizer = Contextualizer(
        cache=ContextualCache(cfg.contextual_cache_path),
        llm=OpenAIAsyncPrefixLLM(cfg) if cfg.enable_contextual_prefix else None,
    )
    return IncrementalSyncPipeline(
        cfg,
        qdrant_store=qdrant_store,
        parent_store=parent_store,
        manifest_store=manifest_store,
        dense_embedder=dense_embedder,
        sparse_embedder=sparse_embedder,
        contextualizer=contextualizer,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Incremental sync pipeline for PyTorch-Enterprise-RAG.")
    parser.add_argument("--dry-run", action="store_true", help="Estimate file deltas and LLM calls without writing.")
    parser.add_argument("--max-files", type=int, default=None, help="Override INGEST_MAX_FILES (0 = all files).")
    parser.add_argument(
        "--contextual",
        action="store_true",
        default=None,
        help="Force-enable Contextual Retrieval prefixes for this run.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    settings = get_settings()
    if args.contextual:
        settings.enable_contextual_prefix = True

    pipeline = build_default_pipeline(settings)
    report = asyncio.run(pipeline.run(dry_run=args.dry_run, max_files=args.max_files))
    print(
        f"[sync_pipeline] dry_run={report.dry_run} | "
        f"added={report.added_files}, modified={report.modified_files}, "
        f"deleted={report.deleted_files}, unchanged={report.unchanged_files} | "
        f"parents={report.parents_written}, children={report.children_written} | "
        f"contextual_estimated={report.estimated_contextual_calls}, "
        f"cache_hits={report.contextual_cache_hits}, llm_calls={report.contextual_llm_calls}"
    )


if __name__ == "__main__":
    main()
