"""Measure retrieval quality: hit@1, hit@5 and MRR for bm25, tfidf and hybrid search.

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --rules path/to/MagicCompRules.txt --questions my_questions.json
"""

import argparse
import json
import sys
from pathlib import Path

# let the script import the package when run from the repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mtg_rag.parser import parse_rules, read_rules_text  # noqa: E402
from mtg_rag.search import RuleSearcher  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RULES = REPO_ROOT / "tests" / "fixtures" / "sample_rules.txt"
DEFAULT_QUESTIONS = REPO_ROOT / "eval" / "questions.json"
METHODS = ["bm25", "tfidf", "hybrid"]


def first_hit_rank(ranked_numbers, expected_numbers):
    """1-based position of the first expected rule in the results, or None if missing."""
    for position, rule_number in enumerate(ranked_numbers, start=1):
        if rule_number in expected_numbers:
            return position
    return None


def score_ranks(ranks):
    """Turn a list of first-hit ranks (None = miss) into hit@1, hit@5 and MRR."""
    total = len(ranks)
    hit_at_1 = sum(1 for rank in ranks if rank == 1) / total
    hit_at_5 = sum(1 for rank in ranks if rank is not None and rank <= 5) / total
    mrr = sum(1 / rank for rank in ranks if rank is not None) / total
    return {"hit@1": hit_at_1, "hit@5": hit_at_5, "mrr": mrr}


def evaluate(searcher, questions, methods=METHODS, depth=10):
    """Run every question through every method and return {method: metrics}."""
    report = {}
    for method in methods:
        ranks = []
        for item in questions:
            results = searcher.search(item["question"], k=depth, method=method)
            ranks.append(first_hit_rank([result.rule_number for result in results], item["expected"]))
        report[method] = score_ranks(ranks)
    return report


def main(argv=None):
    """Load the rules and questions, then print a markdown table of the results."""
    arg_parser = argparse.ArgumentParser(description="Evaluate rule retrieval.")
    arg_parser.add_argument("--rules", default=str(DEFAULT_RULES), help="rules .txt path or URL")
    arg_parser.add_argument("--questions", default=str(DEFAULT_QUESTIONS), help="questions json file")
    args = arg_parser.parse_args(argv)

    rules = parse_rules(read_rules_text(args.rules))
    with open(args.questions, encoding="utf-8") as questions_file:
        questions = json.load(questions_file)["questions"]

    report = evaluate(RuleSearcher(rules), questions)
    print(f"{len(questions)} questions, {len(rules)} rules\n")
    print("| method | hit@1 | hit@5 | MRR |")
    print("|---|---|---|---|")
    for method, metrics in report.items():
        print(f"| {method} | {metrics['hit@1']:.2f} | {metrics['hit@5']:.2f} | {metrics['mrr']:.3f} |")
    return report


if __name__ == "__main__":
    main()
