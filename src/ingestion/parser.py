"""Structure-aware parsers for .rst, .md, and .py documents plus RBAC directory scanner."""

from __future__ import annotations

import ast
import hashlib
import re
from pathlib import Path

from src.ingestion.models import AccessLevel, AtomicBlock, ParsedSection, RawDocument

ALLOWED_EXTENSIONS: frozenset[str] = frozenset({".rst", ".md", ".py"})

TOP_DIR_METADATA: dict[str, tuple[str, AccessLevel]] = {
    "v1.13.1": ("v1.13.1", "public"),
    "v2.5.1": ("v2.5.1", "public"),
    "internal_policy": ("internal", "internal"),
}

_RST_ADORNMENT_RE = re.compile(r"^([=\-~^\"'+#*:._`])\1{2,}\s*$")
_RST_CODE_DIRECTIVE_RE = re.compile(
    r"^\s*\.\.\s+(?:code-block|code|sourcecode|parsed-literal|ipython)::"
)
_RST_TABLE_DIRECTIVE_RE = re.compile(r"^\s*\.\.\s+(?:list-table|csv-table|table)::")
_RST_GRID_BORDER_RE = re.compile(r"^\s*\+[-=+]+\+\s*$")
_RST_SIMPLE_BORDER_RE = re.compile(r"^\s*={2,}(?:\s+={2,})+\s*$")

_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_MD_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_MD_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$")


def compute_sha256(text: str) -> str:
    """Compute SHA-256 hex digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def resolve_doc_metadata(rel_posix_path: str) -> tuple[str, AccessLevel] | None:
    """Map top-level directory under raw_docs/ to (doc_version, access_level)."""
    parts = Path(rel_posix_path).parts
    if not parts:
        return None
    return TOP_DIR_METADATA.get(parts[0])


def scan_raw_docs(raw_dir: Path, max_files: int = 30) -> list[RawDocument]:
    """Scan raw_docs/ for .rst/.md/.py files with RBAC tags and debug file budgeting.

    When max_files > 0, all internal_policy/ files are included first and the remaining
    budget is distributed evenly between v1.13.1/ and v2.5.1/.
    """
    if not raw_dir.exists():
        return []

    buckets: dict[str, list[Path]] = {key: [] for key in TOP_DIR_METADATA}
    for top_dir in TOP_DIR_METADATA:
        subdir = raw_dir / top_dir
        if not subdir.exists():
            continue
        candidates = sorted(
            p for p in subdir.rglob("*") if p.is_file() and p.suffix.lower() in ALLOWED_EXTENSIONS
        )
        buckets[top_dir] = candidates

    selected: list[Path]
    if max_files <= 0:
        selected = buckets["internal_policy"] + buckets["v1.13.1"] + buckets["v2.5.1"]
    else:
        selected = list(buckets["internal_policy"][:max_files])
        remaining = max_files - len(selected)
        if remaining > 0:
            v1_list = buckets["v1.13.1"]
            v2_list = buckets["v2.5.1"]
            i1 = i2 = 0
            while remaining > 0 and (i1 < len(v1_list) or i2 < len(v2_list)):
                if i1 < len(v1_list) and remaining > 0:
                    selected.append(v1_list[i1])
                    i1 += 1
                    remaining -= 1
                if i2 < len(v2_list) and remaining > 0:
                    selected.append(v2_list[i2])
                    i2 += 1
                    remaining -= 1

    docs: list[RawDocument] = []
    for abs_path in selected:
        rel_posix = abs_path.relative_to(raw_dir).as_posix()
        meta = resolve_doc_metadata(rel_posix)
        if meta is None:
            continue
        doc_version, access_level = meta
        content = abs_path.read_text(encoding="utf-8", errors="replace")
        docs.append(
            RawDocument(
                file_path=rel_posix,
                abs_path=abs_path,
                ext=abs_path.suffix.lower(),
                doc_version=doc_version,
                access_level=access_level,
                sha256=compute_sha256(content),
                content=content,
            )
        )
    return docs


def parse_document(doc: RawDocument) -> list[ParsedSection]:
    """Dispatch document parsing by file extension."""
    if doc.ext == ".rst":
        return parse_rst(doc)
    if doc.ext == ".md":
        return parse_markdown(doc)
    if doc.ext == ".py":
        return parse_python(doc)
    return []


# ---------------------------------------------------------------------------
# 1. reStructuredText (.rst) parser
# ---------------------------------------------------------------------------


def _indent_len(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _collect_indented_block(lines: list[str], start_idx: int, base_indent: int) -> tuple[str, int]:
    """Collect a directive header and all indented body lines following it."""
    collected = [lines[start_idx]]
    idx = start_idx + 1
    body_indent: int | None = None

    while idx < len(lines):
        line = lines[idx]
        stripped = line.strip()
        if not stripped:
            collected.append(line)
            idx += 1
            continue
        cur_indent = _indent_len(line)
        if cur_indent > base_indent:
            if body_indent is None:
                body_indent = cur_indent
            collected.append(line)
            idx += 1
        else:
            break

    while collected and not collected[-1].strip():
        collected.pop()
    return "\n".join(collected), idx


def _flush_paragraph(buf: list[str], blocks: list[AtomicBlock]) -> None:
    text = "\n".join(buf).strip()
    if text:
        blocks.append(AtomicBlock(kind="text", text=text))
    buf.clear()


def parse_rst(doc: RawDocument) -> list[ParsedSection]:
    """Parse .rst by adornment headings while keeping code-blocks and tables atomic."""
    lines = doc.content.splitlines()
    sections: list[ParsedSection] = []
    heading_styles: list[tuple[str, bool]] = []
    heading_stack: list[tuple[int, str]] = []

    current_heading = Path(doc.file_path).stem
    current_blocks: list[AtomicBlock] = []
    para_buf: list[str] = []

    def push_section() -> None:
        _flush_paragraph(para_buf, current_blocks)
        if current_blocks:
            sections.append(
                ParsedSection(
                    file_path=doc.file_path,
                    doc_version=doc.doc_version,
                    access_level=doc.access_level,
                    heading_path=current_heading,
                    blocks=list(current_blocks),
                )
            )
            current_blocks.clear()

    def register_heading(title: str, style: tuple[str, bool]) -> None:
        nonlocal current_heading
        push_section()
        if style not in heading_styles:
            heading_styles.append(style)
        level = heading_styles.index(style) + 1
        while heading_stack and heading_stack[-1][0] >= level:
            heading_stack.pop()
        heading_stack.append((level, title.strip()))
        current_heading = " > ".join(h for _, h in heading_stack)

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()

        # Overline + title + underline heading
        if (
            i + 2 < n
            and _RST_ADORNMENT_RE.match(line)
            and lines[i + 1].strip()
            and _RST_ADORNMENT_RE.match(lines[i + 2])
            and line.strip()[0] == lines[i + 2].strip()[0]
        ):
            register_heading(lines[i + 1], (line.strip()[0], True))
            i += 3
            continue

        # Title + underline heading
        if (
            i + 1 < n
            and stripped
            and not _RST_ADORNMENT_RE.match(line)
            and _RST_ADORNMENT_RE.match(lines[i + 1])
            and len(lines[i + 1].strip()) >= min(3, len(stripped))
        ):
            register_heading(stripped, (lines[i + 1].strip()[0], False))
            i += 2
            continue

        # Code block directive (.. code-block::, .. code::, etc.)
        if _RST_CODE_DIRECTIVE_RE.match(line):
            _flush_paragraph(para_buf, current_blocks)
            block_text, i = _collect_indented_block(lines, i, _indent_len(line))
            current_blocks.append(AtomicBlock(kind="code", text=block_text))
            continue

        # Table directive (.. list-table::, .. csv-table::)
        if _RST_TABLE_DIRECTIVE_RE.match(line):
            _flush_paragraph(para_buf, current_blocks)
            block_text, i = _collect_indented_block(lines, i, _indent_len(line))
            current_blocks.append(AtomicBlock(kind="table", text=block_text))
            continue

        # Grid table (+---+---+)
        if _RST_GRID_BORDER_RE.match(line):
            _flush_paragraph(para_buf, current_blocks)
            table_lines = [line]
            i += 1
            while i < n and (
                _RST_GRID_BORDER_RE.match(lines[i]) or lines[i].lstrip().startswith("|")
            ):
                table_lines.append(lines[i])
                i += 1
            current_blocks.append(AtomicBlock(kind="table", text="\n".join(table_lines)))
            continue

        # Simple reST table (=== ===)
        if _RST_SIMPLE_BORDER_RE.match(line):
            _flush_paragraph(para_buf, current_blocks)
            table_lines = [line]
            i += 1
            border_hits = 1
            while i < n:
                table_lines.append(lines[i])
                if _RST_SIMPLE_BORDER_RE.match(lines[i]):
                    border_hits += 1
                    if border_hits >= 3 or (
                        border_hits == 2 and (i + 1 >= n or not lines[i + 1].strip())
                    ):
                        i += 1
                        break
                i += 1
            current_blocks.append(AtomicBlock(kind="table", text="\n".join(table_lines)))
            continue

        # Implicit literal block triggered by trailing "::"
        if stripped.endswith("::") and not stripped.startswith(".."):
            para_buf.append(line)
            _flush_paragraph(para_buf, current_blocks)
            base_indent = _indent_len(line)
            j = i + 1
            while j < n and not lines[j].strip():
                j += 1
            if j < n and _indent_len(lines[j]) > base_indent:
                code_lines: list[str] = []
                while j < n:
                    if not lines[j].strip() or _indent_len(lines[j]) > base_indent:
                        code_lines.append(lines[j])
                        j += 1
                    else:
                        break
                while code_lines and not code_lines[-1].strip():
                    code_lines.pop()
                if code_lines:
                    current_blocks.append(AtomicBlock(kind="code", text="\n".join(code_lines)))
                i = j
                continue
            i += 1
            continue

        if not stripped:
            _flush_paragraph(para_buf, current_blocks)
        else:
            para_buf.append(line)
        i += 1

    push_section()
    return sections


# ---------------------------------------------------------------------------
# 2. Markdown (.md) parser
# ---------------------------------------------------------------------------


def _is_md_table_start(lines: list[str], idx: int) -> bool:
    if idx + 1 >= len(lines):
        return False
    return "|" in lines[idx] and bool(_MD_TABLE_SEP_RE.match(lines[idx + 1]))


def parse_markdown(doc: RawDocument) -> list[ParsedSection]:
    """Parse .md by #/##/### headings while keeping fenced code blocks and tables intact."""
    lines = doc.content.splitlines()
    sections: list[ParsedSection] = []
    heading_stack: list[tuple[int, str]] = []

    current_heading = Path(doc.file_path).stem
    current_blocks: list[AtomicBlock] = []
    para_buf: list[str] = []

    def push_section() -> None:
        _flush_paragraph(para_buf, current_blocks)
        if current_blocks:
            sections.append(
                ParsedSection(
                    file_path=doc.file_path,
                    doc_version=doc.doc_version,
                    access_level=doc.access_level,
                    heading_path=current_heading,
                    blocks=list(current_blocks),
                )
            )
            current_blocks.clear()

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()

        # Fenced code block (``` or ~~~)
        fence_match = _MD_FENCE_RE.match(line)
        if fence_match:
            _flush_paragraph(para_buf, current_blocks)
            fence_char = fence_match.group(1)[0]
            fence_len = len(fence_match.group(1))
            code_lines = [line]
            i += 1
            while i < n:
                code_lines.append(lines[i])
                close_m = _MD_FENCE_RE.match(lines[i])
                if close_m and close_m.group(1)[0] == fence_char and len(close_m.group(1)) >= fence_len:
                    i += 1
                    break
                i += 1
            current_blocks.append(AtomicBlock(kind="code", text="\n".join(code_lines)))
            continue

        # Markdown ATX heading
        heading_match = _MD_HEADING_RE.match(line)
        if heading_match:
            push_section()
            level = len(heading_match.group(1))
            title = heading_match.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            current_heading = " > ".join(h for _, h in heading_stack)
            i += 1
            continue

        # Markdown pipe table
        if _is_md_table_start(lines, i):
            _flush_paragraph(para_buf, current_blocks)
            table_lines = [lines[i], lines[i + 1]]
            i += 2
            while i < n and lines[i].strip() and "|" in lines[i]:
                table_lines.append(lines[i])
                i += 1
            current_blocks.append(AtomicBlock(kind="table", text="\n".join(table_lines)))
            continue

        if not stripped:
            _flush_paragraph(para_buf, current_blocks)
        else:
            para_buf.append(line)
        i += 1

    push_section()
    return sections


# ---------------------------------------------------------------------------
# 3. Python (.py) AST parser
# ---------------------------------------------------------------------------


def _derive_module_path(rel_posix_path: str) -> str:
    """Turn e.g. 'v2.5.1/torch/utils/data/dataloader.py' into 'torch.utils.data.dataloader'."""
    parts = list(Path(rel_posix_path).with_suffix("").parts)
    if parts and parts[0] in TOP_DIR_METADATA:
        parts = parts[1:]
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts) or Path(rel_posix_path).stem


def _format_func_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    args_src = ast.unparse(node.args)
    ret_src = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
    return f"{prefix} {node.name}({args_src}){ret_src}"


def _node_source_slice(lines: list[str], node: ast.AST) -> str:
    start = getattr(node, "lineno", 1)
    decorators = getattr(node, "decorator_list", [])
    if decorators:
        start = min(start, min(getattr(d, "lineno", start) for d in decorators))
    end = getattr(node, "end_lineno", start)
    return "\n".join(lines[start - 1 : end]).strip()


def parse_python(doc: RawDocument) -> list[ParsedSection]:
    """Parse Python source files via stdlib ast along class and function boundaries."""
    module_path = _derive_module_path(doc.file_path)
    lines = doc.content.splitlines()

    try:
        tree = ast.parse(doc.content)
    except SyntaxError:
        if not doc.content.strip():
            return []
        return [
            ParsedSection(
                file_path=doc.file_path,
                doc_version=doc.doc_version,
                access_level=doc.access_level,
                heading_path=module_path,
                blocks=[AtomicBlock(kind="code", text=doc.content.strip())],
            )
        ]

    sections: list[ParsedSection] = []

    module_doc = ast.get_docstring(tree)
    if module_doc:
        sections.append(
            ParsedSection(
                file_path=doc.file_path,
                doc_version=doc.doc_version,
                access_level=doc.access_level,
                heading_path=f"{module_path} (module docstring)",
                blocks=[AtomicBlock(kind="text", text=module_doc.strip())],
            )
        )

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            sig = _format_func_signature(node)
            src = _node_source_slice(lines, node)
            sections.append(
                ParsedSection(
                    file_path=doc.file_path,
                    doc_version=doc.doc_version,
                    access_level=doc.access_level,
                    heading_path=f"{module_path}.{node.name} | {sig}",
                    blocks=[AtomicBlock(kind="code", text=src)],
                )
            )
        elif isinstance(node, ast.ClassDef):
            bases = ", ".join(ast.unparse(b) for b in node.bases)
            cls_sig = f"class {node.name}({bases})" if bases else f"class {node.name}"
            methods = [
                item
                for item in node.body
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]

            if not methods:
                src = _node_source_slice(lines, node)
                sections.append(
                    ParsedSection(
                        file_path=doc.file_path,
                        doc_version=doc.doc_version,
                        access_level=doc.access_level,
                        heading_path=f"{module_path}.{node.name} | {cls_sig}",
                        blocks=[AtomicBlock(kind="code", text=src)],
                    )
                )
                continue

            # Capture class header + docstring before the first method
            first_method = methods[0]
            first_method_start = getattr(first_method, "lineno", node.lineno)
            if first_method.decorator_list:
                first_method_start = min(
                    first_method_start,
                    min(getattr(d, "lineno", first_method_start) for d in first_method.decorator_list),
                )
            cls_start = node.lineno
            if node.decorator_list:
                cls_start = min(cls_start, min(getattr(d, "lineno", cls_start) for d in node.decorator_list))
            header_src = "\n".join(lines[cls_start - 1 : first_method_start - 1]).strip()
            if header_src:
                sections.append(
                    ParsedSection(
                        file_path=doc.file_path,
                        doc_version=doc.doc_version,
                        access_level=doc.access_level,
                        heading_path=f"{module_path}.{node.name} | {cls_sig}",
                        blocks=[AtomicBlock(kind="code", text=header_src)],
                    )
                )

            for method in methods:
                m_sig = _format_func_signature(method)
                m_src = _node_source_slice(lines, method)
                sections.append(
                    ParsedSection(
                        file_path=doc.file_path,
                        doc_version=doc.doc_version,
                        access_level=doc.access_level,
                        heading_path=f"{module_path}.{node.name}.{method.name} | {m_sig}",
                        blocks=[AtomicBlock(kind="code", text=m_src)],
                    )
                )

    if not sections and doc.content.strip():
        sections.append(
            ParsedSection(
                file_path=doc.file_path,
                doc_version=doc.doc_version,
                access_level=doc.access_level,
                heading_path=module_path,
                blocks=[AtomicBlock(kind="code", text=doc.content.strip())],
            )
        )

    return sections
