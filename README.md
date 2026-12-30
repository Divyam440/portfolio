# Divyam Joshi — Portfolio

Personal portfolio of **Divyam Joshi**, Associate AI Software Developer building Generative AI and LLM-powered applications.

The page is plain **HTML, CSS and vanilla JavaScript**, with no frameworks and no build step. The chat assistant, DJ.bot, is a small **Python RAG** service.

## Features

- **DJ.bot**: a RAG chat assistant that answers from my portfolio data and remembers follow-ups. It docks beside the page, and clicking a source highlights that section while the chat stays open
- "Ask My AI Assistant" button at the top of the page that opens DJ.bot
- Project cards that explain each project in plain English first, then the technical details, plus case-study pop-ups and filters
- "At a glance" card for recruiters: current role, location, notice period, work type and education
- Light / dark theme, and a command palette (`Ctrl/⌘ + K`) for quick navigation
- Fully responsive, keyboard accessible, and respects `prefers-reduced-motion`
- Print-friendly layout (`Ctrl + P`)

## How DJ.bot works

1. **Data.** `data/*.md` holds the facts. `scripts/ingest.py` splits them by heading into 52 chunks and saves them with embeddings in `data/chunks.json`.
2. **Remember.** If the question follows an earlier one, a small model (`openai/gpt-oss-20b`) rewrites it to make sense alone: "What database does it use?" becomes "What database does the Survey Engine use?". The browser sends the last two turns, and the server stores nothing.
3. **Search.** Obvious typos are fixed, then the question is searched two ways: BM25 for matching words, and embeddings for matching meaning. Reciprocal rank fusion (k = 60) merges the two rankings.
4. **Rerank.** A cross-encoder reads the question together with each of the best 10 chunks and keeps the best 3.
5. **Decide.** A small trained classifier (logistic regression on four search signals) stops questions the data probably can't answer.
6. **Answer.** An open-weight model, `openai/gpt-oss-120b` on Groq, answers from those chunks only, at temperature 0.
7. **Check.** Code compares the numbers and known technology names in the reply with the chunks. If any are unsupported, or the model is unavailable, DJ.bot shows the closest section word for word instead.

The embedding model is [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5) (MIT licence), fine-tuned on 188 questions about this portfolio. The reranker is [`cross-encoder/ms-marco-MiniLM-L6-v2`](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) (Apache 2.0). Both run inside the function. There is no vector database or RAG framework: 52 chunks fit in one small file, and each step is short enough to read in `rag/`.

**Safety:** the API key is only in an environment variable, questions are limited to 200 characters, each visitor gets about 10 questions a minute, and answers are displayed as text, never as HTML.

## Scoreboard

Search quality from `python evals/run.py --held-out`, on 113 answerable questions that were not used for training:

| Method | Recall@1 | Recall@3 | MRR | Median search time |
| --- | --- | --- | --- | --- |
| BM25 only | 69.9% | 85.0% | 0.779 | about 0.1 ms |
| Embeddings only (fine-tuned) | **85.8%** | **98.2%** | **0.922** | 5.7 ms |
| Hybrid (RRF) | 77.9% | 92.0% | 0.859 | 5.6 ms |
| Hybrid + reranker (used by DJ.bot) | 85.0% | 97.3% | 0.913 | 106 ms |

The fine-tuned embeddings alone scored slightly higher than the full pipeline: 111 questions against 110 in the top 3. The reranker clearly improves hybrid search, but it doesn't beat the fine-tuned model here.

What each upgrade changed:

| Upgrade | Test | Before | After |
| --- | --- | --- | --- |
| Conversation memory | 24 follow-up questions, Recall@1 | 75.0% | 87.5% |
| Answerability classifier | 35 held-out unanswerable questions stopped before the LLM | not measured | 6, with 0 of 113 good questions blocked |
| Reranker | Held-out Recall@3, before fine-tuning | 90.4% (hybrid) | 95.7% |
| Fine-tuned embeddings | Held-out Recall@3, embeddings only | 89.4% | 97.9% |

On the first test set of 37 answerable questions, `python evals/run.py` gives Recall@3 of 83.8% for BM25, 97.3% for embeddings, 94.6% for hybrid and 97.3% with the reranker. There, the classifier stops 4 of 9 unanswerable questions and wrongly blocks 1 of 37 answerable ones.

How far to trust these numbers:

- An AI coding assistant wrote the training and held-out questions and their labels, in a similar style. A person has not checked them, and real visitors may ask differently.
- After the first held-out run, the wording of the contact section was changed because contact questions were borderline. Before that change, the pipeline scored 81.9% and 95.7%.
- The classifier first stopped 21 of 40. Off-topic questions were then replaced with ones HR might ask, which are harder, and four new sections (notice period, location, work type, salary) made some of them answerable. The wording of two of those sections was adjusted after a test run.
- The reranker and fine-tuning rows in the upgrade table were measured on 94 questions, before the new sections.
- A section on machine learning study topics was added last, and the classifier was trained again. The search model was not fine-tuned on that section. Two of its test questions, about TensorFlow and PyTorch, were once training examples of unanswerable questions for the earlier classifier.
- The memory test ran before the search model was fine-tuned.
- Times are for search only, on a local Windows PC, not on Vercel. Memory adds about half a second to follow-up questions.

Answer quality, from one run of `python evals/run.py --answers` on the 46 questions of the first test set, after all four upgrades but before the new sections:

| Check | Result |
| --- | --- |
| Answerable questions answered clearly, completely and supported by the data | 32 of 36 |
| Unanswerable questions declined | 10 of 10 |

An AI coding assistant judged these answers by reading them. A person has not checked them yet. The four misses were a misspelled name, a project list that left one project out, an answer that said a dietitian reviews the exercise plans too, and one question wrongly blocked by the classifier. The dietitian answer didn't match the data at the time, but Divyam later confirmed it is true, and the data now says so.

After this run, a chat test found an invented explanation of how the database is kept reliable. The prompt was tightened, and three questions of that kind are now declined. The misspelled name is corrected in code. The full test has not been repeated since these changes, so the table shows the scores from before them.

The free Groq plan allows 100 requests a day for each model. After that, DJ.bot shows the closest section instead.

## Run locally

To see only the page, open `index.html`. To run it with DJ.bot (Windows PowerShell, Python 3.11 or newer):

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
copy .env.example .env          # then add a Groq API key
.venv\Scripts\python scripts\dev_server.py
```

Then open http://localhost:8000. Without a key, DJ.bot shows the closest section instead of a written answer.

After editing `data/`, run `scripts\ingest.py`. To measure again, run `evals\run.py`, or `evals\run.py --answers` to test real answers too. `evals\followups.py` tests memory.

Training needs `torch`, `transformers`, `scikit-learn` and `onnx`, which the website doesn't use:

```powershell
python training\finetune_embeddings.py --fold 0     # repeat for folds 1, 2 and 3
python training\finetune_embeddings.py --save saved_model
python training\export_onnx.py saved_model model\model_quantized.onnx
python scripts\ingest.py
python training\train_classifier.py
```

## Files

| Path | Purpose |
| --- | --- |
| `index.html`, `photo.jpg` | The site |
| `data/` | Facts DJ.bot can use, and the generated `chunks.json` |
| `rag/` | Memory, search, reranker, classifier and answer checks |
| `api/chat.py` | Vercel function behind the chat |
| `model/` | Embedding and reranker model files |
| `training/` | Training questions, fine-tuning and classifier training |
| `evals/` | Test questions and scoring |
| `scripts/` | Ingestion and local server |

## Contact

- Email: divyamjoshi2004@gmail.com
- LinkedIn: [divyam-joshi-630a06270](https://linkedin.com/in/divyam-joshi-630a06270)
- GitHub: [divyam440](https://github.com/divyam440)
