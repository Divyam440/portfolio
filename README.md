# Divyam Joshi — Portfolio

Personal portfolio of **Divyam Joshi**, Associate AI Software Developer building Generative AI and LLM-powered applications.

The page is plain **HTML, CSS and vanilla JavaScript**, with no frameworks and no build step. The chat assistant, DJ.bot, is a small **Python RAG** service.

## Features

- Animated neural-network hero background, typing effect and scroll-reveal animations
- Light / dark theme with an animated switch
- **DJ.bot**: a RAG chat assistant that answers from my portfolio data and shows its sources
- Command palette (`Ctrl/⌘ + K`) for quick navigation
- Project filters and case-study pop-ups
- Fully responsive, keyboard accessible, and respects `prefers-reduced-motion`
- Print-friendly layout (`Ctrl + P`)

## How DJ.bot works

1. **Data.** `data/*.md` holds the facts. `scripts/ingest.py` splits them by heading into 47 chunks and saves them with embeddings in `data/chunks.json`.
2. **Search.** Each question is searched two ways: BM25 for matching words, and embeddings for matching meaning. Reciprocal rank fusion (k = 60) merges the two rankings, and the top 3 chunks are kept.
3. **Answer.** An open-weight model, `openai/gpt-oss-120b` on Groq, answers from those chunks only, at temperature 0.
4. **Check.** Code compares the numbers and known technology names in the reply with the chunks. If any are unsupported, or the model is unavailable, DJ.bot shows the closest section word for word instead.

The embedding model, [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5) (MIT licence), runs inside the function. There is no vector database or RAG framework: 47 chunks fit in one small file, and BM25 and the fusion step are short enough to read in `rag/`.

**Safety:** the API key is only in an environment variable, questions are limited to 200 characters, each visitor gets about 10 questions a minute, and answers are displayed as text, never as HTML.

## Scoreboard

Search quality on 36 answerable questions, from `python evals/run.py`:

| Method | Recall@1 | Recall@3 | MRR | Median search time |
| --- | --- | --- | --- | --- |
| BM25 only | 58.3% | 75.0% | 0.661 | under 0.1 ms |
| Embeddings only | **80.6%** | **94.4%** | **0.880** | 5.9 ms |
| Hybrid (RRF) | 72.2% | 91.7% | 0.830 | 4.8 ms |

Embeddings alone scored higher than hybrid here. In the top 3, that is 34 questions against 33, so the gap is small.

How far to trust these numbers:

- The test set is small, and its labels are drafts that have not been checked by a person yet.
- Some data wording and search rules were changed after seeing results on these questions, so the scores are probably optimistic.
- Times are for search only, on a local Windows PC, not on Vercel.

Answer quality, from one run of `python evals/run.py --answers` on all 46 questions:

| Check | Result |
| --- | --- |
| Answerable questions answered clearly and supported by the data | 32 of 36 |
| Unanswerable questions declined | 10 of 10 |

An AI coding assistant judged these answers by reading them. A person has not checked them yet. The four misses were:

- One false answer: it said no expert reviews diet plans, when a dietitian does.
- One unclear answer about photos.
- One "I don't know" when the data had the answer.
- One correct reply blocked by the number check because of list numbering.

The prompt, the reply check and one data section were changed after this run. Spot checks fixed the false answer and the blocked reply, but the full test has not been repeated yet, so the table shows the scores from before those fixes.

Before the language model is called, a relevance check stops 2 of the 10 unanswerable questions. The other 8 depend on the model saying it doesn't know. The free Groq plan allows 100 requests a day. After that, DJ.bot shows the closest section instead.

## Run locally

To see only the page, open `index.html`. To run it with DJ.bot (Windows PowerShell, Python 3.11 or newer):

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
copy .env.example .env          # then add a Groq API key
.venv\Scripts\python scripts\dev_server.py
```

Then open http://localhost:8000. Without a key, DJ.bot shows the closest section instead of a written answer.

After editing `data/`, run `scripts\ingest.py`. To measure again, run `evals\run.py`, or `evals\run.py --answers` to test real answers too.

## Files

| Path | Purpose |
| --- | --- |
| `index.html`, `photo.jpg` | The site |
| `data/` | Facts DJ.bot can use, and the generated `chunks.json` |
| `rag/` | BM25, embeddings, fusion and answer checks |
| `api/chat.py` | Vercel function behind the chat |
| `model/` | Embedding model files |
| `evals/` | Test questions and scoring |
| `scripts/` | Ingestion and local server |

## Contact

- Email: divyamjoshi2004@gmail.com
- LinkedIn: [divyam-joshi-630a06270](https://linkedin.com/in/divyam-joshi-630a06270)
- GitHub: [divyam440](https://github.com/divyam440)
