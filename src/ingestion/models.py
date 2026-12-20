"""Shared data models for the offline ingestion pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

AccessLevel = Literal["public", "internal"]
BlockKind = Literal["text", "code", "table"]


@dataclass(slots=True)
class RawDocument:
    """Raw file discovered under data/raw_docs/ with version and RBAC metadata."""

    file_path: str
    abs_path: Path
    ext: str
    doc_version: str
    access_level: AccessLevel
    sha256: str
    content: str


@dataclass(slots=True)
class AtomicBlock:
    """Indivisible structural unit inside a section (code blocks and tables stay intact)."""

    kind: BlockKind
    text: str


@dataclass(slots=True)
class ParsedSection:
    """Logical document section carrying hierarchical heading metadata."""

    file_path: str
    doc_version: str
    access_level: AccessLevel
    heading_path: str
    blocks: list[AtomicBlock] = field(default_factory=list)


@dataclass(slots=True)
class ParentChunk:
    """Coarse parent chunk (~1024 tokens) stored in SQLite for full-context backtracking."""

    parent_id: str
    file_path: str
    doc_version: str
    access_level: AccessLevel
    heading_path: str
    text: str
    token_count: int
    chunk_index: int


@dataclass(slots=True)
class ChildChunk:
    """Fine child chunk (~256 tokens) indexed in Qdrant with parent reference."""

    chunk_id: str
    parent_id: str
    file_path: str
    doc_version: str
    access_level: AccessLevel
    heading_path: str
    text: str
    token_count: int
    chunk_index: int
    contextual_prefix: str = ""

    @property
    def search_text(self) -> str:
        """Text passed to dense/sparse encoders (with optional contextual prefix)."""
        if self.contextual_prefix.strip():
            return f"{self.contextual_prefix.strip()}\n\n{self.text}"
        return self.text
