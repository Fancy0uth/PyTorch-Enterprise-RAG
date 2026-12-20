"""Parent-Child chunker with atomic block preservation and SQLite ParentStore."""

from __future__ import annotations

import re
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from src.ingestion.models import AtomicBlock, ChildChunk, ParentChunk, ParsedSection

_TOKEN_FALLBACK_RE = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9_]+|[^\s]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？.!?\n])\s+")


class TokenCounter:
    """Counts approximate tokens using tiktoken when cached, with offline regex fallback."""

    def __init__(self, encoding_name: str = "cl100k_base") -> None:
        self._enc = None
        try:
            import tiktoken

            self._enc = tiktoken.get_encoding(encoding_name)
        except Exception:
            self._enc = None

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self._enc is not None:
            return len(self._enc.encode(text))
        return len(_TOKEN_FALLBACK_RE.findall(text))


def _deterministic_uuid(namespace_key: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, namespace_key))


def _split_long_text(
    text: str,
    counter: TokenCounter,
    max_tokens: int,
    overlap_tokens: int = 0,
) -> list[str]:
    """Split oversized prose along sentence/line boundaries without touching atomic blocks."""
    if counter.count(text) <= max_tokens:
        return [text.strip()] if text.strip() else []

    units = [u.strip() for u in _SENTENCE_SPLIT_RE.split(text) if u.strip()]
    if len(units) <= 1:
        # Hard split by characters proportionally when no punctuation exists
        approx_chars = max(64, max_tokens * 3)
        step = max(32, approx_chars - overlap_tokens * 3)
        return [
            seg
            for start in range(0, len(text), step)
            if (seg := text[start : start + approx_chars].strip())
        ]

    chunks: list[str] = []
    buf: list[str] = []
    buf_tokens = 0

    for unit in units:
        u_tokens = counter.count(unit)
        if buf and buf_tokens + u_tokens > max_tokens:
            chunks.append("\n".join(buf))
            # Carry trailing units up to overlap_tokens
            carry: list[str] = []
            carry_tokens = 0
            if overlap_tokens > 0:
                for prev in reversed(buf):
                    pt = counter.count(prev)
                    if carry_tokens + pt <= overlap_tokens:
                        carry.insert(0, prev)
                        carry_tokens += pt
                    else:
                        break
            buf = carry
            buf_tokens = carry_tokens
        buf.append(unit)
        buf_tokens += u_tokens

    if buf:
        chunks.append("\n".join(buf))
    return chunks


def _group_blocks(
    blocks: list[AtomicBlock],
    counter: TokenCounter,
    max_tokens: int,
    overlap_tokens: int = 0,
) -> list[list[AtomicBlock]]:
    """Group AtomicBlocks into windows while never splitting 'code' or 'table' blocks."""
    expanded: list[AtomicBlock] = []
    for block in blocks:
        if block.kind == "text" and counter.count(block.text) > max_tokens:
            for piece in _split_long_text(block.text, counter, max_tokens, overlap_tokens):
                expanded.append(AtomicBlock(kind="text", text=piece))
        else:
            expanded.append(block)

    groups: list[list[AtomicBlock]] = []
    cur: list[AtomicBlock] = []
    cur_tokens = 0

    for block in expanded:
        b_tokens = counter.count(block.text)
        if cur and cur_tokens + b_tokens > max_tokens:
            groups.append(cur)
            cur = [block]
            cur_tokens = b_tokens
        else:
            cur.append(block)
            cur_tokens += b_tokens

    if cur:
        groups.append(cur)
    return groups


def build_parent_child_chunks(
    sections: list[ParsedSection],
    *,
    parent_target_tokens: int = 1024,
    child_target_tokens: int = 256,
    child_overlap_tokens: int = 32,
    counter: TokenCounter | None = None,
) -> tuple[list[ParentChunk], list[ChildChunk]]:
    """Build two-tier Parent (~1024 tok) and Child (~256 tok) chunks preserving code/tables."""
    tok = counter or TokenCounter()
    parents: list[ParentChunk] = []
    children: list[ChildChunk] = []
    parent_idx = 0
    child_idx = 0

    for section in sections:
        if not section.blocks:
            continue
        parent_groups = _group_blocks(
            section.blocks, tok, max_tokens=parent_target_tokens, overlap_tokens=0
        )
        for p_blocks in parent_groups:
            parent_text = "\n\n".join(b.text for b in p_blocks).strip()
            if not parent_text:
                continue
            parent_id = _deterministic_uuid(
                f"{section.doc_version}:{section.file_path}:parent:{parent_idx}"
            )
            parent = ParentChunk(
                parent_id=parent_id,
                file_path=section.file_path,
                doc_version=section.doc_version,
                access_level=section.access_level,
                heading_path=section.heading_path,
                text=parent_text,
                token_count=tok.count(parent_text),
                chunk_index=parent_idx,
            )
            parents.append(parent)
            parent_idx += 1

            child_groups = _group_blocks(
                p_blocks,
                tok,
                max_tokens=child_target_tokens,
                overlap_tokens=child_overlap_tokens,
            )
            for c_blocks in child_groups:
                child_text = "\n\n".join(b.text for b in c_blocks).strip()
                if not child_text:
                    continue
                chunk_id = _deterministic_uuid(
                    f"{section.doc_version}:{section.file_path}:child:{child_idx}"
                )
                children.append(
                    ChildChunk(
                        chunk_id=chunk_id,
                        parent_id=parent_id,
                        file_path=section.file_path,
                        doc_version=section.doc_version,
                        access_level=section.access_level,
                        heading_path=section.heading_path,
                        text=child_text,
                        token_count=tok.count(child_text),
                        chunk_index=child_idx,
                    )
                )
                child_idx += 1

    return parents, children


class ParentStore:
    """SQLite persistence layer storing parent chunks for retrieval backtracking."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS parent_chunks (
                    parent_id TEXT PRIMARY KEY,
                    file_path TEXT NOT NULL,
                    doc_version TEXT NOT NULL,
                    access_level TEXT NOT NULL,
                    heading_path TEXT NOT NULL,
                    text TEXT NOT NULL,
                    token_count INTEGER NOT NULL,
                    chunk_index INTEGER NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_parent_file_path ON parent_chunks(file_path)"
            )

    def upsert_parents(self, parents: list[ParentChunk]) -> None:
        if not parents:
            return
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO parent_chunks (
                    parent_id, file_path, doc_version, access_level,
                    heading_path, text, token_count, chunk_index
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(parent_id) DO UPDATE SET
                    file_path=excluded.file_path,
                    doc_version=excluded.doc_version,
                    access_level=excluded.access_level,
                    heading_path=excluded.heading_path,
                    text=excluded.text,
                    token_count=excluded.token_count,
                    chunk_index=excluded.chunk_index
                """,
                [
                    (
                        p.parent_id,
                        p.file_path,
                        p.doc_version,
                        p.access_level,
                        p.heading_path,
                        p.text,
                        p.token_count,
                        p.chunk_index,
                    )
                    for p in parents
                ],
            )

    def get_parent(self, parent_id: str) -> ParentChunk | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM parent_chunks WHERE parent_id = ?", (parent_id,)
            ).fetchone()
        if row is None:
            return None
        return self._row_to_parent(row)

    def get_parents(self, parent_ids: list[str]) -> dict[str, ParentChunk]:
        if not parent_ids:
            return {}
        placeholders = ",".join("?" for _ in parent_ids)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM parent_chunks WHERE parent_id IN ({placeholders})",
                tuple(parent_ids),
            ).fetchall()
        return {row["parent_id"]: self._row_to_parent(row) for row in rows}

    def delete_by_file(self, file_path: str) -> int:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM parent_chunks WHERE file_path = ?", (file_path,))
            return cur.rowcount

    def count(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM parent_chunks").fetchone()
            return int(row["cnt"]) if row else 0

    @staticmethod
    def _row_to_parent(row: sqlite3.Row) -> ParentChunk:
        return ParentChunk(
            parent_id=row["parent_id"],
            file_path=row["file_path"],
            doc_version=row["doc_version"],
            access_level=row["access_level"],
            heading_path=row["heading_path"],
            text=row["text"],
            token_count=row["token_count"],
            chunk_index=row["chunk_index"],
        )
