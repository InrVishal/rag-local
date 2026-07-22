"""Self-contained BM25 keyword (sparse lexical) index — no external dependencies.

Dense embeddings match on meaning but miss exact tokens: proper nouns ("Bingley",
"Minitrue"), rare terms, and quoted phrases. BM25 scores those lexically. The
:class:`HybridRetriever` fuses both. Implemented here from scratch (Okapi BM25) rather
than pulling in a library, mirroring the project's hand-rolled text splitter.

The index is built over every stored chunk and consulted per query. It is immutable once
built; the retriever rebuilds it when the corpus size changes (documents added/removed).
"""

from __future__ import annotations

import math
import re
from collections import Counter

from core.logging import get_logger
from models.retrieval import SearchResult
from vectorstore.base import MetadataFilter

log = get_logger("retrieval.keyword_index")

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# BM25 free parameters (Okapi defaults). k1 controls term-frequency saturation; b controls
# document-length normalization.
_K1 = 1.5
_B = 0.75


def _tokenize(text: str) -> list[str]:
    """Lowercase, split on non-alphanumerics, drop 1-char tokens."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 1]


def _matches_filter(result: SearchResult, where: MetadataFilter | None) -> bool:
    """Best-effort metadata filtering for the sparse side.

    Only the filter shapes the chat layer actually emits are honored:
    ``{"document_id": "x"}`` and ``{"document_id": {"$in": [...]}}``. Unknown shapes are
    treated as "no filter" so keyword recall is never silently dropped.
    """
    if not where:
        return True
    doc_id = result.metadata.document_id
    spec = where.get("document_id")
    if spec is None:
        return True
    if isinstance(spec, dict):
        allowed = spec.get("$in")
        if isinstance(allowed, list):
            return doc_id in allowed
        return True
    return doc_id == spec


class KeywordIndex:
    """In-memory BM25 index over a fixed set of chunks."""

    def __init__(self, records: list[SearchResult]) -> None:
        self._records = records
        self._doc_tokens: list[list[str]] = [_tokenize(r.text) for r in records]
        self._doc_len = [len(toks) for toks in self._doc_tokens]
        self._avgdl = (sum(self._doc_len) / len(self._doc_len)) if self._doc_len else 0.0

        # Document frequency per term, then smoothed idf.
        n_docs = len(records)
        df: Counter[str] = Counter()
        for toks in self._doc_tokens:
            for term in set(toks):
                df[term] += 1
        self._idf: dict[str, float] = {
            term: math.log(1 + (n_docs - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()
        }
        # Precompute per-doc term frequencies for scoring.
        self._doc_tf: list[Counter[str]] = [Counter(toks) for toks in self._doc_tokens]
        log.info("keyword_index.built", documents=n_docs, vocab=len(self._idf))

    def __len__(self) -> int:
        return len(self._records)

    def search(
        self, query: str, *, top_k: int, where: MetadataFilter | None = None
    ) -> list[SearchResult]:
        """Return up to ``top_k`` chunks ranked by BM25 score (descending)."""
        if not self._records:
            return []
        q_terms = [t for t in _tokenize(query) if t in self._idf]
        if not q_terms:
            return []

        scored: list[tuple[float, int]] = []
        for i, tf in enumerate(self._doc_tf):
            if not _matches_filter(self._records[i], where):
                continue
            dl = self._doc_len[i]
            denom_norm = _K1 * (1 - _B + _B * (dl / self._avgdl if self._avgdl else 0.0))
            score = 0.0
            for term in q_terms:
                freq = tf.get(term)
                if not freq:
                    continue
                score += self._idf[term] * (freq * (_K1 + 1)) / (freq + denom_norm)
            if score > 0.0:
                scored.append((score, i))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [self._records[i] for _, i in scored[:top_k]]
