"""Command line tool: ask a rules question.

Usage:
    python -m mtg_rag.ask "what can block a creature with flying?"
"""

import argparse

from mtg_rag import DEFAULT_DB_PATH
from mtg_rag.answer import answer_question
from mtg_rag.search import load_searcher


def format_answer(result):
    """Make the answer dict readable in a terminal."""
    lines = [result["answer"], "", f"Cited rules ({result['mode']} mode):"]
    for citation in result["citations"]:
        lines.append(f"  {citation['rule_number']}: {citation['text']}")
    return "\n".join(lines)


def main(argv=None):
    """Entry point for `python -m mtg_rag.ask`."""
    arg_parser = argparse.ArgumentParser(description="Ask a Magic: The Gathering rules question.")
    arg_parser.add_argument("question", help="your rules question, in quotes")
    arg_parser.add_argument("-k", type=int, default=5, help="how many rules to retrieve (default 5)")
    arg_parser.add_argument("--db", default=DEFAULT_DB_PATH, help=f"database path (default {DEFAULT_DB_PATH})")
    arg_parser.add_argument("--embeddings", action="store_true", help="also use sentence-transformers embeddings")
    args = arg_parser.parse_args(argv)

    searcher = load_searcher(args.db, use_embeddings=args.embeddings)
    print(format_answer(answer_question(args.question, searcher, k=args.k)))


if __name__ == "__main__":
    main()
