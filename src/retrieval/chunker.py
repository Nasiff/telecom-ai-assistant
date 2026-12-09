"""Markdown heading-hierarchy (H1 > H2 > H3) chunker with deterministic chunk IDs."""

from __future__ import annotations

import re
from pathlib import Path

from pydantic import BaseModel

_HEADING_RE = re.compile(r"^(#{1,3})\s+(.*?)\s*$")
_SLUG_RE = re.compile(r"[^a-z0-9]+")


class DocumentChunk(BaseModel):
    """A single heading-scoped section chunk from a support/policy Markdown file."""

    chunk_id: str
    source_file: str
    section_title: str
    section_path: str
    line_range: str
    start_line: int
    end_line: int
    content: str

    @property
    def canonical_ref(self) -> str:
        return f"[{self.source_file} § {self.section_path}]"


def _slugify(text: str) -> str:
    slug = _SLUG_RE.sub("-", text.lower()).strip("-")
    return slug or "section"


def chunk_markdown_file(path: Path | str) -> list[DocumentChunk]:
    """Parse a Markdown file into section-aware chunks preserving H1 > H2 > H3 paths."""
    file_path = Path(path)
    source_file = file_path.name
    raw_lines = file_path.read_text(encoding="utf-8").splitlines()

    heading_stack: dict[int, str] = {}
    chunks: list[DocumentChunk] = []

    current_title: str | None = None
    current_path: str | None = None
    current_start_line: int = 1
    current_lines: list[str] = []

    def flush(end_line: int) -> None:
        nonlocal current_lines
        body = "\n".join(current_lines).strip()
        if not body or current_title is None or current_path is None:
            current_lines = []
            return
        chunk_id = f"{file_path.stem}::{_slugify(current_path)}::L{current_start_line}"
        chunks.append(
            DocumentChunk(
                chunk_id=chunk_id,
                source_file=source_file,
                section_title=current_title,
                section_path=current_path,
                line_range=f"L{current_start_line}-L{end_line}",
                start_line=current_start_line,
                end_line=end_line,
                content=body,
            )
        )
        current_lines = []

    for idx, line in enumerate(raw_lines, start=1):
        match = _HEADING_RE.match(line)
        if match:
            flush(idx - 1)
            level = len(match.group(1))
            title = match.group(2).strip()

            # Replace current heading level and clear deeper levels.
            heading_stack[level] = title
            for deeper in [lvl for lvl in heading_stack if lvl > level]:
                del heading_stack[deeper]

            ordered_path = [heading_stack[lvl] for lvl in sorted(heading_stack)]
            current_title = title
            current_path = " > ".join(ordered_path)
            current_start_line = idx
            current_lines = []
        else:
            if current_title is None:
                # Preamble before first heading
                if line.strip():
                    current_title = file_path.stem
                    current_path = file_path.stem
                    current_start_line = idx
                    current_lines.append(line)
            else:
                current_lines.append(line)

    flush(len(raw_lines))
    return chunks


def load_corpus_chunks(paths: list[Path | str]) -> list[DocumentChunk]:
    """Chunk multiple Markdown files in deterministic order."""
    all_chunks: list[DocumentChunk] = []
    for path in paths:
        all_chunks.extend(chunk_markdown_file(path))
    return all_chunks
