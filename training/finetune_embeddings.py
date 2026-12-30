"""Fine-tune the search model (BAAI/bge-small-en-v1.5) on questions about this portfolio.

    python training/finetune_embeddings.py --fold 0      train on 3/4 of the questions, test on 1/4
    python training/finetune_embeddings.py --save DIR    train on all of them and save the model

Needs torch and transformers, which the website itself doesn't use.

Each step shows the model one question for every chunk, plus all the chunks. The loss is lower
when a question is closer to its own chunk than to the others (contrastive learning).
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "training")]
from data import load_questions  # noqa: E402
from rag.bm25 import BM25  # noqa: E402
from rag.embed import QUESTION_PREFIX  # noqa: E402
from rag.search import _index, _rank, reciprocal_rank_fusion, searchable_text, without_name  # noqa: E402

BASE_MODEL = "BAAI/bge-small-en-v1.5"
TEMPERATURE = 0.05
SEED = 0


def encode(model, tokenizer, texts):
    batch = tokenizer(texts, padding=True, truncation=True, max_length=512, return_tensors="pt")
    return torch.nn.functional.normalize(model(**batch).last_hidden_state[:, 0], dim=-1)


def evaluate(model, tokenizer, rows, texts, ids) -> str:
    model.eval()
    with torch.no_grad():
        docs = encode(model, tokenizer, texts)
        questions = encode(model, tokenizer, [QUESTION_PREFIX + without_name(r["question"]) for r in rows])
    bm25, similarities = BM25(texts), (questions @ docs.T).numpy()
    parts = []
    for name in ("embeddings", "hybrid"):
        ranks = []
        for row, sims in zip(rows, similarities):
            order = _rank(sims)
            if name == "hybrid":
                order = reciprocal_rank_fusion([_rank(bm25.scores(row["question"]), minimum=0), order])
            ranks.append(next(n for n, i in enumerate(order, 1) if ids[i] in row["expected"]))
        ranks = np.array(ranks)
        parts.append(f"{name}: R@1 {np.mean(ranks == 1):.3f} R@3 {np.mean(ranks <= 3):.3f} MRR {np.mean(1 / ranks):.3f}")
    return " | ".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, choices=range(4))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--save")
    args = parser.parse_args()
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)

    chunks, _, _ = _index()
    ids, texts = [c["id"] for c in chunks], [searchable_text(c) for c in chunks]
    by_chunk = {i: [] for i in ids}
    for row in load_questions()[0]:
        if row["expected"]:
            by_chunk[row["expected"][0]].append(row)
    by_chunk = {i: rows for i, rows in by_chunk.items() if rows}   # newer sections have test questions only
    test = [rows.pop(args.fold) for rows in by_chunk.values()] if args.fold is not None else []

    tokenizer, model = AutoTokenizer.from_pretrained(BASE_MODEL), AutoModel.from_pretrained(BASE_MODEL)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    target = torch.tensor([ids.index(i) for i in by_chunk])
    if test:
        print(f"fold {args.fold} lr {args.lr} epoch 0  {evaluate(model, tokenizer, test, texts, ids)}", flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        shuffled = [random.sample(rows, len(rows)) for rows in by_chunk.values()]
        losses = []
        for step in range(len(shuffled[0])):
            questions = [QUESTION_PREFIX + without_name(rows[step]["question"]) for rows in shuffled]
            scores = encode(model, tokenizer, questions) @ encode(model, tokenizer, texts).T / TEMPERATURE
            loss = torch.nn.functional.cross_entropy(scores, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        if test:
            print(f"fold {args.fold} lr {args.lr} epoch {epoch}  "
                  f"{evaluate(model, tokenizer, test, texts, ids)} | loss {np.mean(losses):.3f}", flush=True)
        else:
            print(f"epoch {epoch}: loss {np.mean(losses):.3f}", flush=True)
    if test:   # honest similarities for train_classifier.py: this model never saw these questions
        rows = test + [r for r in load_questions()[0] if not r["expected"]]
        model.eval()
        with torch.no_grad():
            docs = encode(model, tokenizer, texts)
            questions = encode(model, tokenizer, [QUESTION_PREFIX + without_name(r["question"]) for r in rows])
        best = (questions @ docs.T).max(dim=1).values.tolist()
        (ROOT / "training" / f"similarity_fold{args.fold}.json").write_text(
            json.dumps({r["question"]: round(b, 4) for r, b in zip(rows, best)}, indent=1), encoding="utf-8")
    if args.save:
        model.eval()
        model.save_pretrained(args.save)
        tokenizer.save_pretrained(args.save)


if __name__ == "__main__":
    main()
