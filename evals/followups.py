"""Test conversation memory (needs GROQ_API_KEY). Uses 1 request per question.

    python evals/followups.py

Compares three ways to search for the second question in a conversation: ignoring the
conversation, the simple backup rule, and the LLM rewrite that DJ.bot uses.
"""
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from dev_server import load_env  # noqa: E402
from rag.memory import standalone_question, without_llm  # noqa: E402
from rag.search import search  # noqa: E402

load_env()
rows = json.loads((ROOT / "evals" / "followups.json").read_text(encoding="utf-8"))
ways = {
    "No memory": lambda r: r["question"],
    "Backup rule": lambda r: without_llm(r["question"], r["history"]),
    "LLM rewrite": lambda r: standalone_question(r["question"], r["history"]),
}
for name, way in ways.items():
    ranks, times = [], []
    for r in rows:
        start = time.perf_counter()
        question = way(r)
        times.append(time.perf_counter() - start)
        found = search(question, top_k=10)["chunks"]
        ranks.append(next((i for i, c in enumerate(found, 1) if c["id"] in r["expected"]), None))
        if name == "LLM rewrite":
            print(f"  {str(ranks[-1]):>4}  {r['question']}  ->  {question}")
            time.sleep(7)   # stay under the free tokens-per-minute limit
    n = len(rows)
    print(f"{name:<12} Recall@1 {sum(r == 1 for r in ranks) / n:.1%}  "
          f"Recall@3 {sum(bool(r) and r <= 3 for r in ranks) / n:.1%}  "
          f"MRR {sum(1 / r for r in ranks if r) / n:.3f}  median extra time {statistics.median(times):.2f} s")
