"""Find the best chunks for a question."""
import difflib
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from .bm25 import BM25, tokenize
from .embed import embed_question, is_common_word
from .rerank import rerank_scores

CHUNKS_FILE = Path(__file__).resolve().parent.parent / "data" / "chunks.json"
RRF_K = 60
TOP_K = 3
RERANK_POOL = 10   # how many merged results the reranker reads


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
def _vocabulary() -> list[str]:
    """Every longer word in the data, used to fix typos."""
    text = " ".join(searchable_text(c) for c in _index()[0]).lower()
    return sorted(set(re.findall(r"[a-z]{5,}", text)))


def fix_typos(question: str) -> str:
    """'the projcts' -> 'the projects'. Leaves real words alone."""
    known = _index()[1].idf

    def fix(match):
        word = match.group().lower()
        if is_common_word(word) or all(w in known for w in tokenize(word)):
            return match.group()
        close = difflib.get_close_matches(word, _vocabulary(), n=1, cutoff=0.83)
        return close[0] if close else match.group()

    return re.sub(r"[A-Za-z]{5,}", fix, question)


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


def search(question: str, method: str = "reranked", top_k: int = TOP_K) -> dict:
    """method is 'bm25', 'embeddings', 'hybrid' or 'reranked' (hybrid, then the reranker)."""
    if method not in ("bm25", "embeddings", "hybrid", "reranked"):
        raise ValueError(f"Unknown method: {method}")
    chunks, bm25, vectors = _index()
    question = fix_typos(question)
    rankings, keyword_scores = [], []
    if method != "embeddings":
        keyword_scores = bm25.scores(question)
        rankings.append(_rank(keyword_scores, minimum=0))
    if method != "bm25":
        similarities = vectors @ embed_question(without_name(question))
        rankings.append(_rank(similarities))
    order = rankings[0] if len(rankings) == 1 else reciprocal_rank_fusion(rankings)
    if method != "reranked":
        return {"chunks": [chunks[i] for i in order[:top_k]]}

    pool = order[:RERANK_POOL]
    scores = rerank_scores(without_name(question), [searchable_text(chunks[i]) for i in pool])
    words = set(tokenize(question))
    signals = {   # used by rag/answerable.py
        "best_match": max(scores),
        "similarity": float(similarities.max()),
        "keyword_score": max(keyword_scores),
        "unknown_words": sum(w not in bm25.idf for w in words) / max(1, len(words)),
    }
    return {"chunks": [chunks[pool[i]] for i in _rank(scores)[:top_k]], "signals": signals}
