"""A small trained classifier: can this question be answered from the data?

Logistic regression on four signals from the search. If the chance is too low, DJ.bot says
"I don't know" without calling the LLM. Trained by training/train_classifier.py, which saves
the weights below to rag/answerable.json.
"""
import json
import math
from functools import lru_cache
from pathlib import Path

MODEL_FILE = Path(__file__).with_name("answerable.json")


@lru_cache(maxsize=1)
def _model() -> dict:
    return json.loads(MODEL_FILE.read_text(encoding="utf-8"))


def probability(signals: dict) -> float:
    model = _model()
    total = model["bias"] + sum(weight * signals[name] for name, weight in model["weights"].items())
    return 1 / (1 + math.exp(-total))


def is_answerable(signals: dict) -> bool:
    return probability(signals) >= _model()["threshold"]
