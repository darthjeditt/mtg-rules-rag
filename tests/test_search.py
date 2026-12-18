"""Tests for BM25, TF-IDF and the hybrid searcher."""

import pytest

from mtg_rag.ingest import ingest_rules
from mtg_rag.search import (
    BM25,
    EmbeddingSearch,
    RuleSearcher,
    build_search_texts,
    load_searcher,
    reciprocal_rank_fusion,
    tokenize,
)


def test_tokenize_drops_stopwords_and_plurals():
    assert tokenize("What can block the Creatures?") == ["block", "creature"]


def test_bm25_prefers_matching_document():
    bm25 = BM25(["flying creatures in the air", "trample damage to players", "draw a card"])
    scores = bm25.scores("trample damage")
    assert scores[1] > scores[0]
    assert scores[1] > scores[2]


def test_rrf_rewards_documents_ranked_high_in_both_lists():
    fused = reciprocal_rank_fusion([[0, 1, 2], [1, 0, 2]])
    assert fused[0] == fused[1]
    assert fused[2] < fused[0]


def test_sub_rules_get_parent_title(sample_rules):
    texts = dict(zip([rule["rule_number"] for rule in sample_rules], build_search_texts(sample_rules)))
    assert texts["702.19b"].startswith("Trample ")
    assert texts["702.19"] == "Trample"  # the title rule itself is left alone


@pytest.mark.parametrize("method", ["bm25", "tfidf", "hybrid"])
def test_every_method_finds_the_flying_rule(sample_rules, method):
    searcher = RuleSearcher(sample_rules)
    results = searcher.search("what can block a creature with flying", k=3, method=method)
    assert "702.9a" in [result.rule_number for result in results]


def test_results_are_sorted_and_limited(sample_rules):
    results = RuleSearcher(sample_rules).search("creature damage", k=4)
    assert len(results) == 4
    scores = [result.score for result in results]
    assert scores == sorted(scores, reverse=True)


def test_unknown_method_raises(sample_rules):
    with pytest.raises(ValueError):
        RuleSearcher(sample_rules).search("anything", method="magic")


def test_embeddings_give_a_helpful_error_when_missing(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "sentence_transformers":
            raise ImportError("not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError, match="pip install sentence-transformers"):
        EmbeddingSearch(["some text"])


def test_load_searcher_from_database(tmp_path, sample_rules_path):
    db_path = str(tmp_path / "rules.db")
    ingest_rules(sample_rules_path, db_path)
    searcher = load_searcher(db_path)
    assert len(searcher.rules) == 15


def test_load_searcher_with_empty_database(tmp_path):
    with pytest.raises(RuntimeError):
        load_searcher(str(tmp_path / "empty.db"))
