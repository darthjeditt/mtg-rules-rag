"""FastAPI app: /health, /ask and a bare HTML form at /.

Run with:
    uvicorn mtg_rag.api:app --reload
"""

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

from mtg_rag import DEFAULT_DB_PATH, store
from mtg_rag.answer import answer_question
from mtg_rag.ingest import ingest_rules
from mtg_rag.search import load_searcher

INDEX_PAGE = Path(__file__).parent / "static" / "index.html"


def prepare_searcher(db_path, rules_source=None, use_embeddings=False):
    """Ingest the rules first if the database is empty, then build the searcher (or None)."""
    connection = store.connect(db_path)
    rule_count = store.count_rules(connection)
    connection.close()

    if rule_count == 0 and rules_source:
        print(f"Database is empty, ingesting rules from {rules_source}")
        ingest_rules(rules_source, db_path)

    try:
        return load_searcher(db_path, use_embeddings=use_embeddings)
    except RuntimeError as error:
        # Don't crash the server - /health still works and /ask explains what's wrong
        print(f"Warning: {error}")
        return None


def create_app(db_path=None, rules_source=None):
    """Build the FastAPI app. Settings fall back to env vars so Docker can configure it."""
    db_path = db_path or os.environ.get("MTG_RAG_DB", DEFAULT_DB_PATH)
    rules_source = rules_source or os.environ.get("MTG_RULES_SOURCE")
    use_embeddings = os.environ.get("MTG_RAG_EMBEDDINGS") == "1"
    state = {"searcher": None}

    @asynccontextmanager
    async def lifespan(app):
        state["searcher"] = prepare_searcher(db_path, rules_source, use_embeddings)
        yield

    app = FastAPI(title="MTG Rules RAG", lifespan=lifespan)

    @app.get("/health")
    def health():
        """Simple liveness check that also says how many rules are loaded."""
        searcher = state["searcher"]
        return {"status": "ok", "rules_loaded": len(searcher.rules) if searcher else 0}

    @app.get("/ask")
    def ask(q: str = Query(..., min_length=1), k: int = Query(5, ge=1, le=20)):
        """Answer a rules question and return the cited rules."""
        if state["searcher"] is None:
            raise HTTPException(status_code=503, detail="No rules loaded yet - run the ingest command first.")
        return answer_question(q, state["searcher"], k=k)

    @app.get("/")
    def index_page():
        """The bare bones HTML form."""
        return FileResponse(INDEX_PAGE)

    return app


app = create_app()
