"""Pure-Python BM25 retriever with heading-title weighting and telecom vocabulary resilience."""

from __future__ import annotations

import re
from pathlib import Path

from pydantic import BaseModel
from rank_bm25 import BM25Okapi

from src.retrieval.chunker import DocumentChunk, load_corpus_chunks

_TOKEN_RE = re.compile(r"[a-z0-9]+")

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "can",
        "cant",
        "could",
        "do",
        "does",
        "doesnt",
        "dont",
        "for",
        "from",
        "get",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "isnt",
        "it",
        "its",
        "just",
        "me",
        "my",
        "not",
        "of",
        "on",
        "or",
        "our",
        "out",
        "so",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "to",
        "up",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "wont",
        "would",
        "you",
        "your",
    }
)

# Targeted telecom symptom -> manual terminology expansion (only triggers on domain words).
_TELECOM_SYNONYMS: dict[str, tuple[str, ...]] = {
    "photo": ("mms", "picture", "multimedia", "mmsc", "apn"),
    "photos": ("mms", "picture", "multimedia", "mmsc", "apn"),
    "picture": ("mms", "multimedia", "mmsc", "apn"),
    "pictures": ("mms", "multimedia", "mmsc", "apn"),
    "video": ("mms", "multimedia", "mmsc"),
    "videos": ("mms", "multimedia", "mmsc"),
    "text": ("mms", "sms", "messaging"),
    "texting": ("mms", "sms", "messaging"),
    "internet": ("mobile", "data", "cellular", "network"),
    "bars": ("signal", "cellular", "mobile", "data", "service"),
    "signal": ("cellular", "service", "airplane", "sim", "suspended"),
    "dead": ("unavailable", "disabled", "suspended", "no", "connection"),
    "slow": ("speed", "data", "saver", "vpn", "2g", "3g", "network"),
    "sluggish": ("speed", "data", "saver", "vpn", "network"),
    "abroad": ("roaming", "travel", "traveling", "outside"),
    "travel": ("roaming", "abroad", "outside"),
    "traveling": ("roaming", "abroad", "outside"),
    "overseas": ("roaming", "abroad", "outside"),
    "flight": ("airplane", "mode"),
    "sim": ("sim", "card", "reseat", "pin", "puk", "locked"),
    "puk": ("sim", "locked", "escalate"),
    "pin": ("sim", "locked", "escalate"),
    "wifi": ("wi", "fi", "calling"),
    "bill": ("overdue", "payment", "awaiting", "paid"),
    "overdue": ("bill", "payment", "suspended", "suspension"),
    "suspended": ("suspension", "line", "overdue", "contract", "reboot"),
    "suspension": ("suspended", "line", "overdue", "contract", "reboot"),
    "resume": ("suspension", "lift", "reboot", "contract"),
    "refuel": ("refueling", "data", "limit", "gb"),
    "cap": ("limit", "data", "refueling", "exceeds"),
    "limit": ("data", "plan", "refueling", "exceeds"),
}


def _normalize_token(token: str) -> str:
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 4 and token.endswith("es") and not token.endswith(("ses", "xes")):
        return token[:-1]
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "mms", "sms", "us")):
        return token[:-1]
    return token


def tokenize(text: str, *, expand_synonyms: bool = False) -> list[str]:
    """Tokenize text into normalized lowercase terms, optionally adding telecom synonyms."""
    normalized = text.lower().replace("wi-fi", "wifi").replace("e-sim", "esim")
    raw_tokens = _TOKEN_RE.findall(normalized)
    tokens: list[str] = []
    for raw in raw_tokens:
        if raw in _STOPWORDS:
            continue
        stemmed = _normalize_token(raw)
        if stemmed in _STOPWORDS:
            continue
        tokens.append(stemmed)
        if expand_synonyms:
            for syn in _TELECOM_SYNONYMS.get(raw, ()):
                norm_syn = _normalize_token(syn)
                if norm_syn not in _STOPWORDS:
                    tokens.append(norm_syn)
    return tokens


class SearchResult(BaseModel):
    """A single ranked retrieval hit."""

    chunk: DocumentChunk
    score: float
    title_score: float
    body_score: float


class BM25Retriever:
    """Weighted BM25 index over Markdown section chunks (heading titles weighted higher than body)."""

    def __init__(
        self,
        chunks: list[DocumentChunk],
        *,
        title_weight: float = 2.0,
        body_weight: float = 1.0,
        min_score_threshold: float = 1.2,
    ) -> None:
        self.chunks = chunks
        self.title_weight = title_weight
        self.body_weight = body_weight
        self.min_score_threshold = min_score_threshold

        self._title_corpus = [
            tokenize(f"{chunk.section_path} {chunk.section_title}") or ["empty"]
            for chunk in chunks
        ]
        self._body_corpus = [
            tokenize(f"{chunk.section_title} {chunk.content}") or ["empty"]
            for chunk in chunks
        ]

        self._title_bm25 = BM25Okapi(self._title_corpus) if chunks else None
        self._body_bm25 = BM25Okapi(self._body_corpus) if chunks else None

    @classmethod
    def from_files(
        cls,
        paths: list[Path | str],
        *,
        title_weight: float = 2.0,
        body_weight: float = 1.0,
        min_score_threshold: float = 1.2,
    ) -> "BM25Retriever":
        chunks = load_corpus_chunks(paths)
        return cls(
            chunks,
            title_weight=title_weight,
            body_weight=body_weight,
            min_score_threshold=min_score_threshold,
        )

    @property
    def chunk_count(self) -> int:
        return len(self.chunks)

    def search(self, query: str, top_k: int = 4) -> list[SearchResult]:
        """Search indexed chunks with heading-title weighting and minimum score filtering."""
        if not self.chunks or self._title_bm25 is None or self._body_bm25 is None:
            return []

        raw_tokens = tokenize(query, expand_synonyms=False)
        expanded_tokens = tokenize(query, expand_synonyms=True)
        if not expanded_tokens:
            return []

        # Score exact query terms strongly and expanded telecom terms as supportive boost
        title_scores_raw = self._title_bm25.get_scores(raw_tokens) if raw_tokens else [0.0] * len(self.chunks)
        body_scores_raw = self._body_bm25.get_scores(raw_tokens) if raw_tokens else [0.0] * len(self.chunks)

        extra_tokens = [tok for tok in expanded_tokens if tok not in raw_tokens]
        if extra_tokens:
            title_scores_syn = self._title_bm25.get_scores(extra_tokens)
            body_scores_syn = self._body_bm25.get_scores(extra_tokens)
        else:
            title_scores_syn = [0.0] * len(self.chunks)
            body_scores_syn = [0.0] * len(self.chunks)

        unique_raw = set(raw_tokens)
        unique_expanded = set(expanded_tokens)

        scored: list[SearchResult] = []
        for idx, chunk in enumerate(self.chunks):
            t_score = float(title_scores_raw[idx]) + 0.45 * float(title_scores_syn[idx])
            b_score = float(body_scores_raw[idx]) + 0.45 * float(body_scores_syn[idx])
            combined = self.title_weight * t_score + self.body_weight * b_score
            if combined < self.min_score_threshold:
                continue

            doc_terms = set(self._title_corpus[idx]) | set(self._body_corpus[idx])
            matched_raw = len(unique_raw & doc_terms)
            matched_expanded = len(unique_expanded & doc_terms)
            raw_coverage = matched_raw / len(unique_raw) if unique_raw else 0.0

            # Guard against incidental single-word hits on long out-of-corpus queries
            if len(unique_raw) >= 3 and matched_raw < 2 and raw_coverage < 0.4:
                if not (matched_expanded >= 3 and t_score > 0):
                    continue

            scored.append(
                SearchResult(
                    chunk=chunk,
                    score=round(combined, 4),
                    title_score=round(t_score, 4),
                    body_score=round(b_score, 4),
                )
            )

        scored.sort(key=lambda item: (-item.score, item.chunk.chunk_id))
        return scored[: max(1, top_k)]
