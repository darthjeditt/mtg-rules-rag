"""Command line tool: download/read the rules file and load it into SQLite.

Usage:
    python -m mtg_rag.ingest path/to/MagicCompRules.txt
    python -m mtg_rag.ingest https://.../MagicCompRules.txt --db data/rules.db
"""

import argparse

from mtg_rag import DEFAULT_DB_PATH, store
from mtg_rag.parser import parse_rules, read_rules_text


def ingest_rules(source, db_path=DEFAULT_DB_PATH):
    """Read + parse the rules from a path or URL, save them, and return how many were saved."""
    rules = parse_rules(read_rules_text(source))
    if not rules:
        raise ValueError(f"No rules found in {source} - is it the Comprehensive Rules .txt file?")
    connection = store.connect(db_path)
    try:
        return store.save_rules(connection, rules)
    finally:
        connection.close()


def main(argv=None):
    """Entry point for `python -m mtg_rag.ingest`."""
    arg_parser = argparse.ArgumentParser(description="Load the MTG Comprehensive Rules into SQLite.")
    arg_parser.add_argument("source", help="local path or URL of the rules .txt file")
    arg_parser.add_argument("--db", default=DEFAULT_DB_PATH, help=f"database path (default {DEFAULT_DB_PATH})")
    args = arg_parser.parse_args(argv)

    saved = ingest_rules(args.source, args.db)
    print(f"Saved {saved} rules to {args.db}")


if __name__ == "__main__":
    main()
