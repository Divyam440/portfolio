"""Find the best chunks for a question."""
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from .bm25 import BM25, tokenize
from .embed import embed_question

CHUNKS_FILE = Path(__file__).resolve().parent.parent / "data" / "chunks.json"
RRF_K = 60
TOP_K = 3


def without_name(question: str) -> str:
    """'How old is Divyam?' -> 'How old is this person?'

    Every section is about Divyam, so the name makes any question look relevant.
    BM25 ignores it as a filler word; this does the same for embeddings.
    "Who is Divyam?" has no other useful word, so there the name stays.
    """
    if not tokenize(question):
        return question
    return re.sub(r"\bdivyam(\s+joshi)?\b", "this person", question, flags=re.I)


def searchable_text(chunk: dict) -> str:
    """Headings are included because they often hold the most useful words."""
    return f"{chunk['title']} > {chunk['section']}: {chunk['text']}"


@lru_cache(maxsize=1)
def _index():
    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    vectors = np.array([c.pop("embedding") for c in chunks], dtype=np.float32)
    return chunks, BM25([searchable_text(c) for c in chunks]), vectors


def _rank(scores, minimum: float | None = None) -> list[int]:
    """Chunk positions from best to worst."""
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    return order if minimum is None else [i for i in order if scores[i] > minimum]


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = RRF_K) -> list[int]:
    """Merge rankings: each list gives a chunk 1 / (k + its position).

    Only positions are used, because BM25 scores and cosine similarities are on
    different scales and can't be added together fairly.
    """
    totals: dict[int, float] = {}
    for ranking in rankings:
        for position, chunk in enumerate(ranking, start=1):
            totals[chunk] = totals.get(chunk, 0) + 1 / (k + position)
    return sorted(totals, key=lambda i: -totals[i])


def search(question: str, method: str = "hybrid", top_k: int = TOP_K) -> dict:
    """method is 'bm25', 'embeddings' or 'hybrid'."""
    chunks, bm25, vectors = _index()
    rankings, similarity = [], None
    if method in ("bm25", "hybrid"):
        rankings.append(_rank(bm25.scores(question), minimum=0))
    if method in ("embeddings", "hybrid"):
        similarities = vectors @ embed_question(without_name(question))
        similarity = float(similarities.max())
        rankings.append(_rank(similarities))
    if not rankings:
        raise ValueError(f"Unknown method: {method}")
    order = rankings[0] if len(rankings) == 1 else reciprocal_rank_fusion(rankings)
    return {"chunks": [chunks[i] for i in order[:top_k]], "similarity": similarity}
