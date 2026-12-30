"""Embeddings: turn text into 384 numbers so similar meanings end up close together.

Uses BAAI/bge-small-en-v1.5 (MIT licence, quantized ONNX version) on the CPU. No API key.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"
# The model's authors recommend this prefix for questions, but not for the documents.
QUESTION_PREFIX = "Represent this sentence for searching relevant passages: "


@lru_cache(maxsize=1)
def _load():
    import onnxruntime
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=512)
    tokenizer.no_padding()
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    session = onnxruntime.InferenceSession(
        str(MODEL_DIR / "model_quantized.onnx"), options, providers=["CPUExecutionProvider"])
    return tokenizer, session, {i.name for i in session.get_inputs()}


def is_common_word(word: str) -> bool:
    """True if the model's own word list has it whole, so it's a real word and not a typo."""
    return _load()[0].token_to_id(word.lower()) is not None


def _embed(text: str) -> np.ndarray:
    tokenizer, session, input_names = _load()
    encoded = tokenizer.encode(text)
    inputs = {
        "input_ids": np.array([encoded.ids], dtype=np.int64),
        "attention_mask": np.array([encoded.attention_mask], dtype=np.int64),
        "token_type_ids": np.array([encoded.type_ids], dtype=np.int64),
    }
    output = session.run(None, {k: v for k, v in inputs.items() if k in input_names})[0]
    vector = output[0][0]                        # the first ([CLS]) token represents the whole text
    return vector / np.linalg.norm(vector)       # length 1, so a dot product is cosine similarity


def embed_document(text: str) -> np.ndarray:
    return _embed(text)


def embed_question(text: str) -> np.ndarray:
    return _embed(QUESTION_PREFIX + text)
