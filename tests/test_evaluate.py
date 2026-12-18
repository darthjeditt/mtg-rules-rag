"""Tests for the evaluation script's metric maths."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "evaluate.py"
spec = importlib.util.spec_from_file_location("evaluate", SCRIPT_PATH)
evaluate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluate)


def test_first_hit_rank():
    assert evaluate.first_hit_rank(["1.1", "2.2", "3.3"], ["2.2"]) == 2
    assert evaluate.first_hit_rank(["1.1", "2.2"], ["9.9"]) is None
    # with several acceptable answers the earliest one counts
    assert evaluate.first_hit_rank(["1.1", "2.2", "3.3"], ["3.3", "1.1"]) == 1


def test_score_ranks():
    metrics = evaluate.score_ranks([1, 2, None, 10])
    assert metrics["hit@1"] == 0.25
    assert metrics["hit@5"] == 0.5
    assert metrics["mrr"] == pytest.approx((1 + 0.5 + 0.1) / 4)


def test_main_runs_on_the_fixture(capsys):
    report = evaluate.main([])
    assert set(report) == {"bm25", "tfidf", "hybrid"}
    assert "| hybrid |" in capsys.readouterr().out
