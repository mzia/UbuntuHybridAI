"""On-Device Local Workspace & Document RAG for UbuntuHybridAI.

Provides zero-cloud, dependency-free BM25 semantic chunking and retrieval
entirely in memory on this Ubuntu PC.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "in", "is", "it", "of", "on", "or", "that", "the", "to", "was", "were",
    "will", "with", "this", "please", "can", "you",
})

_TOKEN_RE = re.compile(r"[a-z0-9_@.\-]{2,}")


def _split_sections(raw: str, default_label: str) -> List[tuple[str, str]]:
    """Linear O(N) parser for `--- section label ---` delimiters (immune to ReDoS)."""
    sections: List[tuple[str, str]] = []
    current_label: Optional[str] = None
    current_lines: List[str] = []

    for line in raw.splitlines():
        stripped = line.strip()
        if (
            len(stripped) > 6
            and stripped.startswith("---")
            and stripped.endswith("---")
            and stripped[3:4].isspace()
            and stripped[-4:-3].isspace()
        ):
            inner = stripped[3:-3].strip()
            if inner:
                if current_label is not None:
                    body = "\n".join(current_lines).strip()
                    if body:
                        sections.append((current_label, body))
                current_label = inner
                current_lines = []
                continue
        current_lines.append(line)

    if current_label is not None:
        body = "\n".join(current_lines).strip()
        if body:
            sections.append((current_label, body))

    if not sections:
        sections.append((default_label, raw))
    return sections


def _tokenize(text: str) -> List[str]:
    return [tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in _STOPWORDS]


@dataclass(frozen=True)
class RAGChunk:
    """Represents a single retrieved on-device document chunk."""

    chunk_id: str
    source_label: str
    text: str
    score: float
    token_count: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class LocalWorkspaceRAG:
    """In-memory on-device RAG engine using BM25 scoring."""

    def __init__(self, chunk_chars: int = 900, overlap_chars: int = 150) -> None:
        self.chunk_chars = max(250, chunk_chars)
        self.overlap_chars = max(0, min(overlap_chars, self.chunk_chars // 2))
        self._chunks: List[RAGChunk] = []
        self._chunk_tfs: List[Counter[str]] = []
        self._df: Dict[str, int] = {}
        self._avg_dl: float = 1.0
        self._last_indexed_text: Optional[str] = None

    def index_inline_context(
        self,
        inline_context: str,
        default_label: str = "attached_context",
    ) -> int:
        raw = (inline_context or "").strip()
        if raw and raw == self._last_indexed_text and self._chunks:
            return len(self._chunks)

        self._chunks.clear()
        self._chunk_tfs.clear()
        self._df.clear()
        self._avg_dl = 1.0
        self._last_indexed_text = raw
        if not raw:
            return 0

        sections = _split_sections(raw, default_label)

        chunk_counter = 0
        total_tokens = 0
        for label, body in sections:
            cursor = 0
            n = len(body)
            while cursor < n:
                end = min(n, cursor + self.chunk_chars)
                snippet = body[cursor:end].strip()
                if snippet:
                    chunk_counter += 1
                    tokens = _tokenize(snippet)
                    tf = Counter(tokens)
                    dl = len(tokens)
                    total_tokens += dl
                    for unique_tok in tf:
                        self._df[unique_tok] = self._df.get(unique_tok, 0) + 1
                    self._chunk_tfs.append(tf)
                    self._chunks.append(
                        RAGChunk(
                            chunk_id=f"chunk_{chunk_counter}",
                            source_label=label,
                            text=snippet,
                            score=0.0,
                            token_count=dl,
                        )
                    )
                if end >= n:
                    break
                cursor = max(cursor + 1, end - self.overlap_chars)

        if self._chunks:
            self._avg_dl = max(1.0, total_tokens / len(self._chunks))
        return len(self._chunks)

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        inline_context: Optional[str] = None,
    ) -> List[RAGChunk]:
        if inline_context is not None:
            self.index_inline_context(inline_context)

        if not self._chunks:
            return []

        query_tokens = _tokenize(query)
        if not query_tokens:
            return self._chunks[: max(1, top_k)]

        num_docs = len(self._chunks)
        avg_dl = self._avg_dl
        df = self._df

        k1 = 1.5
        b = 0.75
        scored: List[RAGChunk] = []

        for chunk, tf in zip(self._chunks, self._chunk_tfs):
            dl = chunk.token_count
            score = 0.0
            for q_tok in query_tokens:
                term_tf = tf.get(q_tok, 0)
                if term_tf == 0:
                    continue
                n_q = df.get(q_tok, 0)
                idf = math.log(1.0 + (num_docs - n_q + 0.5) / (n_q + 0.5))
                denom = term_tf + k1 * (1.0 - b + b * (dl / avg_dl))
                score += idf * ((term_tf * (k1 + 1.0)) / max(0.001, denom))

            scored.append(
                RAGChunk(
                    chunk_id=chunk.chunk_id,
                    source_label=chunk.source_label,
                    text=chunk.text,
                    score=round(score, 4),
                    token_count=dl,
                )
            )

        scored.sort(key=lambda c: c.score, reverse=True)
        return scored[: max(1, top_k)]

    def format_retrieved_context(self, chunks: List[RAGChunk]) -> str:
        if not chunks:
            return ""
        blocks = [
            f"[{c.source_label} · {c.chunk_id} · score={c.score:.2f}]\n{c.text}"
            for c in chunks
        ]
        return "\n\n".join(blocks)
