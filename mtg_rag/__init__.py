"""mtg_rag - a small rules question answering service for Magic: The Gathering."""

import os

__version__ = "0.1.0"

# Where the SQLite database lives. Can be changed with the MTG_RAG_DB env var.
DEFAULT_DB_PATH = os.environ.get("MTG_RAG_DB", "data/rules.db")
