"""Deterministic citation registration, validation, expansion, and fallback stripping."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field

from src.retrieval.chunker import DocumentChunk
from src.retrieval.index import SearchResult

# Matches [S1], [s2], or multi-citation brackets like [S1, S2] or [S1; S2]
_CITATION_GROUP_RE = re.compile(r"\[(S\d+(?:\s*[,;]\s*S\d+)*)\]", re.IGNORECASE)
_SINGLE_ID_RE = re.compile(r"S\d+", re.IGNORECASE)


class CitationReference(BaseModel):
    """Canonical structured citation emitted in API responses and persisted messages."""

    citation_id: str
    source_file: str
    section_title: str
    section_path: str
    line_range: str
    canonical_ref: str
    excerpt: str = ""


class GroundingResult(BaseModel):
    """Outcome of validating and expanding [S#] citations in a draft assistant reply."""

    expanded_text: str
    citations: list[CitationReference] = Field(default_factory=list)
    valid_ids: list[str] = Field(default_factory=list)
    invalid_ids: list[str] = Field(default_factory=list)
    missing_citations: bool = False

    @property
    def is_valid(self) -> bool:
        return not self.invalid_ids and not self.missing_citations


class TurnCitationRegistry:
    """Tracks short citation IDs ([S1], [S2], ...) returned by search_support_docs in a turn."""

    def __init__(self) -> None:
        self._id_to_chunk: dict[str, DocumentChunk] = {}
        self._chunk_id_to_short: dict[str, str] = {}

    def register_results(self, results: list[SearchResult]) -> list[dict[str, Any]]:
        """Assign deterministic [S#] labels and return serializable tool-result payloads."""
        labeled: list[dict[str, Any]] = []
        for item in results:
            chunk = item.chunk
            if chunk.chunk_id in self._chunk_id_to_short:
                short_id = self._chunk_id_to_short[chunk.chunk_id]
            else:
                short_id = f"S{len(self._id_to_chunk) + 1}"
                self._id_to_chunk[short_id] = chunk
                self._chunk_id_to_short[chunk.chunk_id] = short_id
            labeled.append(
                {
                    "citation_id": short_id,
                    "tag": f"[{short_id}]",
                    "source_file": chunk.source_file,
                    "section_title": chunk.section_title,
                    "section_path": chunk.section_path,
                    "line_range": chunk.line_range,
                    "score": item.score,
                    "content": chunk.content,
                }
            )
        return labeled

    @property
    def has_chunks(self) -> bool:
        return bool(self._id_to_chunk)

    @property
    def available_ids(self) -> list[str]:
        return list(self._id_to_chunk.keys())

    def get_chunk(self, short_id: str) -> DocumentChunk | None:
        return self._id_to_chunk.get(short_id)

    def to_citation_reference(self, short_id: str) -> CitationReference | None:
        chunk = self._id_to_chunk.get(short_id)
        if chunk is None:
            return None
        cleaned = " ".join(chunk.content.split())
        if len(cleaned) > 260:
            excerpt = cleaned[:257].rsplit(" ", 1)[0] + "..."
        else:
            excerpt = cleaned
        return CitationReference(
            citation_id=short_id,
            source_file=chunk.source_file,
            section_title=chunk.section_title,
            section_path=chunk.section_path,
            line_range=chunk.line_range,
            canonical_ref=chunk.canonical_ref,
            excerpt=excerpt,
        )


def validate_and_expand_citations(
    text: str,
    registry: TurnCitationRegistry,
    *,
    require_citation: bool = False,
    strip_invalid: bool = False,
) -> GroundingResult:
    """Validate [S#] citations against retrieved chunks and expand valid IDs into canonical refs."""
    valid_ids: list[str] = []
    invalid_ids: list[str] = []
    seen_valid: set[str] = set()
    seen_invalid: set[str] = set()

    def _replace(match: re.Match[str]) -> str:
        ids = [raw_id.upper() for raw_id in _SINGLE_ID_RE.findall(match.group(1))]
        expanded_parts: list[str] = []
        for cid in ids:
            chunk = registry.get_chunk(cid)
            if chunk is not None:
                if cid not in seen_valid:
                    seen_valid.add(cid)
                    valid_ids.append(cid)
                expanded_parts.append(chunk.canonical_ref)
            else:
                if cid not in seen_invalid:
                    seen_invalid.add(cid)
                    invalid_ids.append(cid)
                if not strip_invalid:
                    expanded_parts.append(f"[{cid}]")
        return " ".join(expanded_parts)

    expanded = _CITATION_GROUP_RE.sub(_replace, text)
    if strip_invalid:
        # Clean up any leftover double spaces before punctuation after stripping invalid tags
        expanded = re.sub(r"[ \t]{2,}", " ", expanded)
        expanded = re.sub(r"\s+([.,;:!?])", r"\1", expanded).strip()

    citations = [
        ref for cid in valid_ids if (ref := registry.to_citation_reference(cid)) is not None
    ]
    missing = bool(require_citation and registry.has_chunks and not valid_ids)

    return GroundingResult(
        expanded_text=expanded,
        citations=citations,
        valid_ids=valid_ids,
        invalid_ids=invalid_ids,
        missing_citations=missing,
    )
