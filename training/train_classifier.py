"""Train the "can this be answered?" classifier and save it to rag/answerable.json.

    python training/train_classifier.py

Needs scikit-learn, which the website itself doesn't use. The search model was fine-tuned on
these answerable questions, so its similarity for them looks better than for a real visitor's
question. So similarity comes from the similarity_fold files instead: each was written by a
model that never saw those questions (finetune_embeddings.py --fold 0 to 3).
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "training")]
from data import load_questions  # noqa: E402
from rag.search import search  # noqa: E402

SIGNALS = ["best_match", "similarity", "keyword_score", "unknown_words"]
MAX_WRONGLY_BLOCKED = 0.01   # blocking a good question is worse than sending a bad one to the LLM

rows = load_questions()[0]
found = [search(r["question"])["signals"] for r in rows]
seen: dict[str, list[float]] = {}
for file in sorted((ROOT / "training").glob("similarity_fold*.json")):
    for question, similarity in json.loads(file.read_text(encoding="utf-8")).items():
        seen.setdefault(question, []).append(similarity)
for row, signals in zip(rows, found):
    signals["similarity"] = float(np.mean(seen[row["question"]]))   # unanswerable ones have four

x = np.array([[s[name] for name in SIGNALS] for s in found])
y = np.array([bool(r["expected"]) for r in rows])

model = make_pipeline(StandardScaler(), LogisticRegression())
# Each question is scored by a model that never saw it (5-fold cross-validation).
chance = cross_val_predict(model, x, y, cv=StratifiedKFold(5, shuffle=True, random_state=0),
                           method="predict_proba")[:, 1]
threshold = float(np.sort(chance[y])[int(MAX_WRONGLY_BLOCKED * y.sum())])
print(f"Cross-validation: AUC {roc_auc_score(y, chance):.3f}, threshold {threshold:.3f}, "
      f"stops {np.sum(chance[~y] < threshold)}/{np.sum(~y)} unanswerable, "
      f"wrongly blocks {np.sum(chance[y] < threshold)}/{y.sum()} answerable")

model.fit(x, y)
scaler, regression = model[0], model[1]
weights = regression.coef_[0] / scaler.scale_   # so the website can use the raw signals
bias = regression.intercept_[0] - np.sum(weights * scaler.mean_)
result = {"weights": {n: round(float(w), 5) for n, w in zip(SIGNALS, weights)},
          "bias": round(float(bias), 5), "threshold": round(threshold, 4)}
(ROOT / "rag" / "answerable.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
print(result)
