# Design notes

## Goal

Answer Magic: The Gathering rules questions and always say which rule numbers the answer came
from, so a player (or judge) can check it. Keep it small enough to run on a laptop with no GPU.

## Components

| file | job |
|---|---|
| `parser.py` | turns the official rules `.txt` into `(rule_number, section, text)` rows |
| `store.py` | one SQLite table, `rules`, using the stdlib `sqlite3` module |
| `search.py` | BM25 + TF-IDF rankings merged with reciprocal rank fusion (optional embeddings) |
| `answer.py` | builds the prompt, calls Ollama if configured, otherwise quotes the best rule |
| `ingest.py` / `ask.py` | command line tools |
| `api.py` | FastAPI: `/health`, `/ask`, and a form page at `/` |

## Data flow

1. `ingest` reads the file (path or URL), parses it and replaces the contents of the `rules` table.
2. On startup the API (or CLI) loads every rule from SQLite and builds the BM25 and TF-IDF
   indexes in memory. If the table is empty and `MTG_RULES_SOURCE` is set, it ingests first.
3. A question gets ranked by BM25 and by TF-IDF, and RRF (`1 / (60 + rank)`, summed) merges them.
4. The top-k rules either go into an Ollama prompt or get quoted directly. The response always
   includes `citations` so the answer can be checked.

## Trade-offs

- **SQLite instead of a vector database** - the whole rules file is only a few thousand short
  rules, so it fits in memory easily. SQLite is just there so ingest happens once.
- **Keyword search first, embeddings optional** - MTG rules questions are full of exact jargon
  ("trample", "deathtouch", "state-based actions") that keyword search is good at, and it needs no
  model download. Embeddings are behind a flag for paraphrased questions.
- **RRF instead of weighted score mixing** - BM25 scores and cosine scores are on completely
  different scales. RRF only uses rank positions, so there's nothing to tune.
- **Extractive fallback** - without an LLM the answer is just the best rule's text. Less
  friendly, but it can't hallucinate and it always works.
- **Indexes rebuilt on every startup** - simple, and fast enough at this size.

## What I'd change at scale

- Precompute and save the indexes (or move to a proper search engine like OpenSearch, or
  Postgres with full text search + pgvector) instead of rebuilding in memory.
- Add a re-ranker (a cross-encoder) over the top 20 hits before answering.
- Index the Glossary and card rulings too, and keep old rules versions so answers can say which
  release they're from.
- Run the LLM call async with timeouts/retries, and cache answers for common questions.
- A bigger, checked evaluation set (40+ real questions) run in CI so search changes can't
  quietly make things worse.
