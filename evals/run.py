"""Measure DJ.bot. Run from the project folder.

    python evals/run.py             search quality and speed (free, no API key)
    python evals/run.py --held-out  the same on questions kept out of training and tuning
    python evals/run.py --answers   also test real LLM answers (needs GROQ_API_KEY in .env)

Search:   Recall@1 / Recall@3 = how often a right chunk is 1st / in the top 3.
          MRR = 1 for a right chunk in 1st place, 1/2 for 2nd, 1/3 for 3rd... averaged (top 10).
Answers:  refusals and unsupported claims are scored separately, and every reply is saved to
          evals/answers.json so a person can read them.
"""
import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from rag.search import search  # noqa: E402

METHODS = {"bm25": "BM25 only", "embeddings": "Embeddings only", "hybrid": "Hybrid (RRF)", "reranked": "Hybrid + rerank"}


def score_search(questions: list[dict]) -> None:
    search("warm up")   # load the model first so it doesn't distort the timings
    print(f"{'Method':<17}{'Recall@1':>9}{'Recall@3':>10}{'MRR':>7}{'Median':>10}{'Slowest 5%':>12}")
    missed = {}
    for method, name in METHODS.items():
        ranks, times = [], []
        for q in questions:
            start = time.perf_counter()
            found = search(q["question"], method, top_k=10)["chunks"]
            times.append((time.perf_counter() - start) * 1000)
            rank = next((i for i, c in enumerate(found, 1) if c["id"] in q["expected"]), None)
            ranks.append(rank)
            if rank is None or rank > 3:
                missed.setdefault(method, []).append(q["question"])
        n = len(questions)
        print(f"{name:<17}{sum(r == 1 for r in ranks) / n:>9.1%}"
              f"{sum(r is not None and r <= 3 for r in ranks) / n:>10.1%}"
              f"{sum(1 / r for r in ranks if r) / n:>7.3f}"
              f"{statistics.median(times):>7.1f} ms{statistics.quantiles(times, n=20)[-1]:>9.1f} ms")
    for method, items in missed.items():
        print(f"\nNot in the top 3 with {METHODS[method]}:", *items, sep="\n  - ")


def score_classifier(questions: list[dict]) -> None:
    from rag.answerable import is_answerable

    blocked = [q for q in questions if not is_answerable(search(q["question"])["signals"])]
    wrong = [q["question"] for q in blocked if q["expected"]]
    unanswerable = sum(not q["expected"] for q in questions)
    print(f"\nClassifier: stopped {len(blocked) - len(wrong)}/{unanswerable} unanswerable questions, "
          f"wrongly blocked {len(wrong)}/{len(questions) - unanswerable} answerable ones", *wrong, sep="\n  - ")


def score_answers(questions: list[dict]) -> None:
    from dev_server import load_env
    from rag.answer import answer_question

    load_env()
    if not os.environ.get("GROQ_API_KEY"):
        sys.exit("\nNo GROQ_API_KEY found. Add it to .env first.")
    rows = []
    for q in questions:
        start = time.perf_counter()
        result = answer_question(q["question"])
        rows.append({**q, **result, "seconds": round(time.perf_counter() - start, 2)})
        time.sleep(7)   # stay under the free plan's requests-per-minute limit
    (ROOT / "evals" / "answers.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    def share(items, test):
        return f"{sum(map(test, items))}/{len(items)}"

    can, cannot = [r for r in rows if r["expected"]], [r for r in rows if not r["expected"]]
    print("\nAnswered when it should:       ", share(can, lambda r: r["mode"] == "answer"))
    print("Said 'I don't know' when it should:", share(cannot, lambda r: r["mode"] == "dont_know"))
    print("Showed a section instead (blocked reply or LLM error):", share(rows, lambda r: r["mode"] == "section"))
    print("Median time:", statistics.median(r["seconds"] for r in rows), "s")
    print("Now read evals/answers.json: is every answer fully supported by its sources?")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--answers", action="store_true")
    parser.add_argument("--held-out", action="store_true")
    args = parser.parse_args()
    if args.held_out:
        sys.path.insert(0, str(ROOT / "training"))
        from data import load_questions
        data = load_questions()[1]
    else:
        data = json.loads((ROOT / "evals" / "questions.json").read_text(encoding="utf-8"))
    print(f"{len(data)} questions, {sum(not q.get('checked') for q in data)} not yet checked by a person\n")
    score_search([q for q in data if q["expected"]])
    score_classifier(data)
    if args.answers:
        score_answers(data)
