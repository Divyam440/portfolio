"""Reranker: read the question and a chunk together and score how well they match.

Embeddings turn the question and each chunk into numbers separately, which is fast but rough.
This model (a cross-encoder) reads both at once, which is more accurate but slower, so it only
sees the best few chunks from the first search.

Uses cross-encoder/ms-marco-MiniLM-L6-v2 (Apache 2.0, quantized ONNX version) on the CPU.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np

MODEL_DIR = Path(__file__).resolve().parent.parent / "model" / "reranker"


@lru_cache(maxsize=1)
def _load():
    import onnxruntime
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=512)
    tokenizer.enable_padding()
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    session = onnxruntime.InferenceSession(
        str(MODEL_DIR / "model_quantized.onnx"), options, providers=["CPUExecutionProvider"])
    return tokenizer, session


def rerank_scores(question: str, texts: list[str]) -> list[float]:
    """One score per text. Higher means a better match."""
    tokenizer, session = _load()
    pairs = tokenizer.encode_batch([(question, text) for text in texts])
    output = session.run(None, {
        "input_ids": np.array([p.ids for p in pairs], dtype=np.int64),
        "attention_mask": np.array([p.attention_mask for p in pairs], dtype=np.int64),
        "token_type_ids": np.array([p.type_ids for p in pairs], dtype=np.int64),
    })[0]
    return [float(score) for score in output[:, 0]]
