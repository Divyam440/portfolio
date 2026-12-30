"""Read training/questions.txt into a training set and a held-out test set."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_questions() -> tuple[list[dict], list[dict]]:
    """Each row is {"question": ..., "expected": [chunk ids]}, empty if it can't be answered."""
    ids = {c["id"] for c in json.loads((ROOT / "data" / "chunks.json").read_text(encoding="utf-8"))}
    train, held_out, current = [], [], None
    for line in (ROOT / "training" / "questions.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("# "):
            name = line[2:].strip()
            if name in ids or name == "none":
                current = name
        elif line.strip():
            kind, question = line.split(": ", 1)
            kind, _, other = kind.partition("+")
            expected = [] if current == "none" else [current] + ([other] if other else [])
            if set(expected) - ids or kind not in ("t", "h"):
                raise ValueError(f"Bad line: {line}")
            (train if kind == "t" else held_out).append({"question": question.strip(), "expected": expected})
    everything = [q["question"].lower() for q in train + held_out]
    first_test = json.loads((ROOT / "evals" / "questions.json").read_text(encoding="utf-8"))
    everything += [q["question"].lower() for q in first_test]
    if len(everything) != len(set(everything)):
        raise ValueError(f"Repeated: {sorted({q for q in everything if everything.count(q) > 1})}")
    return train, held_out
