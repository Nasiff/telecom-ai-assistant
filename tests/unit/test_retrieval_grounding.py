"""Phase 2 unit tests: section chunking, weighted BM25 retrieval, and citation grounding."""

from __future__ import annotations

from pathlib import Path

from src.retrieval.chunker import chunk_markdown_file, load_corpus_chunks
from src.retrieval.grounding import TurnCitationRegistry, validate_and_expand_citations
from src.retrieval.index import BM25Retriever

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def test_chunker_preserves_heading_hierarchy_and_deterministic_ids() -> None:
    chunks_a = chunk_markdown_file(DATA_DIR / "tech_support_manual.md")
    chunks_b = chunk_markdown_file(DATA_DIR / "tech_support_manual.md")

    assert len(chunks_a) > 15
    assert [c.chunk_id for c in chunks_a] == [c.chunk_id for c in chunks_b]

    data_saver_chunks = [c for c in chunks_a if c.section_title == "Data Saver Mode"]
    assert len(data_saver_chunks) == 1
    ds = data_saver_chunks[0]
    assert ds.source_file == "tech_support_manual.md"
    assert (
        ds.section_path
        == "Understanding and Troubleshooting Your Phone's Mobile Data > Troubleshooting Mobile Data Problems > Data Saver Mode"
    )
    assert ds.line_range.startswith("L") and "-" in ds.line_range


def test_bm25_retrieves_mms_and_mobile_data_for_natural_symptom_phrasing() -> None:
    retriever = BM25Retriever.from_files(
        [DATA_DIR / "tech_support_manual.md", DATA_DIR / "main_policy.md"]
    )
    assert retriever.chunk_count > 20

    # Symptom phrasing: "photos won't text" -> MMS / APN / MMSC sections
    mms_hits = retriever.search("photos won't text", top_k=4)
    assert mms_hits, "Expected MMS hits for natural symptom phrasing"
    mms_paths = [h.chunk.section_path.lower() for h in mms_hits]
    assert any("mms" in path for path in mms_paths), f"Got paths: {mms_paths}"

    # Symptom phrasing: "internet dead with bars" -> Mobile data sections
    data_hits = retriever.search("internet dead with bars", top_k=4)
    assert data_hits, "Expected mobile data hits for natural symptom phrasing"
    data_paths = [h.chunk.section_path.lower() for h in data_hits]
    assert any("mobile data" in path or "cellular service" in path for path in data_paths)

    # Heading title weighting check: exact heading topic ranks #1
    saver_hits = retriever.search("Data Saver Mode", top_k=3)
    assert saver_hits[0].chunk.section_title == "Data Saver Mode"


def test_bm25_returns_empty_for_out_of_corpus_queries() -> None:
    retriever = BM25Retriever.from_files(
        [DATA_DIR / "tech_support_manual.md", DATA_DIR / "main_policy.md"]
    )
    assert retriever.search("How do I bake sourdough bread at home?", top_k=4) == []
    assert retriever.search("microwave oven warranty refund policy", top_k=4) == []


def test_grounding_validates_expands_and_handles_invalid_or_missing_citations() -> None:
    chunks = load_corpus_chunks([DATA_DIR / "tech_support_manual.md"])
    retriever = BM25Retriever(chunks)
    hits = retriever.search("Data Saver Mode", top_k=2)

    registry = TurnCitationRegistry()
    labeled = registry.register_results(hits)
    assert labeled[0]["citation_id"] == "S1"
    assert labeled[0]["tag"] == "[S1]"

    # Valid expansion
    valid_res = validate_and_expand_citations(
        "Turn off Data Saver mode to restore full speeds [S1].",
        registry,
        require_citation=True,
    )
    assert valid_res.is_valid
    assert valid_res.valid_ids == ["S1"]
    assert valid_res.invalid_ids == []
    assert "[tech_support_manual.md § " in valid_res.expanded_text
    assert len(valid_res.citations) == 1
    assert valid_res.citations[0].section_title == "Data Saver Mode"

    # Invalid citation ID detected
    bad_res = validate_and_expand_citations(
        "Check your settings [S1] and reboot [S9].",
        registry,
        require_citation=True,
    )
    assert not bad_res.is_valid
    assert bad_res.invalid_ids == ["S9"]

    # Fallback stripping removes [S9] while preserving canonical expansion of [S1]
    stripped = validate_and_expand_citations(
        "Check your settings [S1] and reboot [S9].",
        registry,
        require_citation=True,
        strip_invalid=True,
    )
    assert "[S9]" not in stripped.expanded_text
    assert "[tech_support_manual.md § " in stripped.expanded_text
    assert len(stripped.citations) == 1

    # Missing citation detected when require_citation=True
    missing_res = validate_and_expand_citations(
        "Try turning off Data Saver mode.",
        registry,
        require_citation=True,
    )
    assert not missing_res.is_valid
    assert missing_res.missing_citations is True

    # Case-insensitive and semicolon-separated multi-citations expand cleanly
    mixed_res = validate_and_expand_citations(
        "Review Data Saver settings [s1; s2].",
        registry,
        require_citation=True,
    )
    assert mixed_res.is_valid
    assert mixed_res.valid_ids == ["S1", "S2"]
    assert "[s1" not in mixed_res.expanded_text.lower()
    assert len(mixed_res.citations) == 2
