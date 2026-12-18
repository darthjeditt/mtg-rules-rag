# mtg-rules-rag

I built a small retrieval-augmented question answering service for the Magic: The Gathering
Comprehensive Rules. You ask a rules question ("what can block a creature with flying?") and it
answers with the exact rule numbers it used, like `702.9a`.

It's deliberately basic: SQLite for storage, keyword + TF-IDF search glued together with
reciprocal rank fusion, and an optional local LLM (Ollama) to write the final answer. Without
Ollama it still works and just quotes the best matching rule.

## How it works

```mermaid
flowchart LR
    A[Rules .txt file<br/>path or URL] --> B[parser.py<br/>rule number, section, text]
    B --> C[(SQLite<br/>rules table)]
    C --> D[search.py]
    Q[Question] --> D
    D --> E[BM25 ranking]
    D --> F[TF-IDF cosine ranking]
    E --> G[Reciprocal rank fusion]
    F --> G
    G --> H[answer.py<br/>top-k rules]
    H -->|OLLAMA_URL set| I[Ollama /api/generate]
    H -->|no Ollama| J[Extractive answer]
    I --> K[answer + citations]
    J --> K
    K --> L[CLI / FastAPI / web page]
```

1. **Ingest** - `parser.py` reads lines like `100.1.`, `100.1a` and `702.19b`, remembers which
   section each rule is in (`702. Keyword Abilities`), keeps `Example:` lines with their rule and
   stops at the Glossary. It handles the BOM and Windows line endings in the official file.
   Rules go into one SQLite table: `rules(rule_number, section, text)`.
2. **Search** - two rankings over the same rules: BM25 (I wrote it by hand, it's about 30 lines)
   and TF-IDF cosine similarity (scikit-learn). Reciprocal rank fusion merges them into the
   "hybrid" ranking. Sub-rules like `702.19b` don't repeat the keyword name, so I prepend the
   parent rule's title ("Trample") before indexing. Sentence-transformers embeddings can be added
   as a third ranking with `--embeddings`, but they're off by default.
3. **Answer** - the top-k rules go into a prompt. If `OLLAMA_URL` is set it calls Ollama
   (`OLLAMA_MODEL`, default `llama3.2`). Otherwise (or if Ollama is down) it returns the best
   matching rule's text. Either way you always get the list of cited rules back.

More detail in [docs/design.md](docs/design.md).

## Results

`scripts/evaluate.py` prints hit@1, hit@5 and MRR for each search method. I couldn't download the
official rules file from inside my build environment (the site was blocked), so the only numbers
I measured are on my own 15-rule test fixture with the 10 questions in `eval/questions.json`:

| method | hit@1 | hit@5 | MRR |
|---|---|---|---|
| bm25 | 1.00 | 1.00 | 1.000 |
| tfidf | 1.00 | 1.00 | 1.000 |
| hybrid | 1.00 | 1.00 | 1.000 |

To be honest, this table only shows the pipeline runs end to end. With 15 rules almost any
search gets it right, so it says nothing about how good retrieval is on the real ~3,000 rules.

To evaluate on the real rules:

1. Download the Comprehensive Rules `.txt` from https://magic.wizards.com/en/rules
2. Write a questions file in the same format as `eval/questions.json`, with real rule numbers in
   `expected` (the fixture's numbers won't line up with the full rules)
3. Run `python scripts/evaluate.py --rules MagicCompRules.txt --questions my_questions.json`

## How to run

```bash
pip install -r requirements.txt

# load the rules (path or URL to the .txt from magic.wizards.com/en/rules)
python -m mtg_rag.ingest MagicCompRules.txt

# ask from the command line
python -m mtg_rag.ask "what can block a creature with flying?"
```

Want to try it without the real rules? Use my test fixture instead:
`python -m mtg_rag.ingest tests/fixtures/sample_rules.txt`

## Run the web app

```bash
pip install -r requirements.txt
python -m mtg_rag.ingest tests/fixtures/sample_rules.txt   # or the real MagicCompRules.txt
uvicorn mtg_rag.api:app --port 8000
```

Then open http://localhost:8000 in a browser. It's one bare page: type a question, hit Ask, and
you get the answer with the cited rules listed underneath. If you forgot to ingest, the page
says "No rules loaded yet" (ingest, then restart uvicorn).

The same thing over plain HTTP:

```bash
curl "http://localhost:8000/ask?q=how+does+trample+work&k=5"
```

| endpoint | what it does |
|---|---|
| `GET /` | the form page |
| `GET /health` | `{"status": "ok", "rules_loaded": 15}` |
| `GET /ask?q=...&k=5` | `{"answer": ..., "citations": [{"rule_number", "text"}], "mode": "extractive" or "ollama"}` |

### Optional extras

**LLM answers:** install [Ollama](https://ollama.com), `ollama pull llama3.2`, then
`export OLLAMA_URL=http://localhost:11434` before running the CLI or the web app.

**Embeddings:** `pip install sentence-transformers` then add `--embeddings` to the ask command
(or set `MTG_RAG_EMBEDDINGS=1` for the web app). The first run downloads a small model.

**Docker:**

```bash
# bake the rules into the image (the file has to be inside the repo folder)
docker build --build-arg RULES_FILE=MagicCompRules.txt -t mtg-rules-rag .
docker run -p 8000:8000 mtg-rules-rag

# or let it ingest when the container starts
docker build -t mtg-rules-rag .
docker run -p 8000:8000 -e MTG_RULES_SOURCE=<url of the rules .txt> mtg-rules-rag
```

### Settings (env vars)

| variable | default | meaning |
|---|---|---|
| `MTG_RAG_DB` | `data/rules.db` | SQLite database path |
| `MTG_RULES_SOURCE` | - | rules path/URL the web app ingests on startup if the database is empty |
| `OLLAMA_URL` | - | turn on LLM answers |
| `OLLAMA_MODEL` | `llama3.2` | which Ollama model to use |
| `MTG_RAG_EMBEDDINGS` | - | set to `1` to add embeddings to the web app's search |

### Tests

```bash
pytest
```

46 tests, about 2 seconds, no network needed (the Ollama calls are mocked).

## Project layout

```
mtg_rag/
  parser.py      rules .txt -> list of rules
  store.py       SQLite table
  ingest.py      CLI: python -m mtg_rag.ingest <path-or-url>
  search.py      BM25, TF-IDF, optional embeddings, RRF hybrid
  answer.py      prompt, Ollama client, extractive fallback
  ask.py         CLI: python -m mtg_rag.ask "question"
  api.py         FastAPI app
  static/        the form page
scripts/evaluate.py   hit@1 / hit@5 / MRR per search method
eval/questions.json   evaluation questions
tests/                pytest suite + my own sample rules fixture
docs/design.md        one page design notes
```

The rules text itself isn't in the repo since it belongs to Wizards of the Coast, so you
download it yourself.

## What I learned

- BM25 is a lot less magic once you write it yourself: it's basically TF-IDF with a cap on how
  much repeated words count and a penalty for long documents.
- Reciprocal rank fusion is a really easy way to combine searchers whose scores aren't on the
  same scale, because it only looks at rank positions.
- How you index the text matters as much as the search: sub-rules missing their keyword name was
  the biggest retrieval problem, and the fix was one small function.

## Next steps

- Get the real rules file and write ~40 questions with checked rule numbers so the eval means something
- Try the embeddings on the real rules and see if they beat the keyword methods on paraphrased questions
- Add the Glossary as extra searchable entries
- Cache the built search index so startup is faster on the full rules
