"""Tests for prompt building, the Ollama client and the extractive fallback."""

import pytest
import requests

from mtg_rag import answer
from mtg_rag.answer import answer_question, ask_ollama, build_prompt, extractive_answer
from mtg_rag.search import RuleSearcher, SearchResult


class FakeResponse:
    """Stands in for requests.Response so the tests never hit the network."""

    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


@pytest.fixture
def searcher(sample_rules):
    return RuleSearcher(sample_rules)


def test_build_prompt_includes_rules_and_question():
    results = [SearchResult("702.9a", 1.0, "Flying text."), SearchResult("702.19b", 0.5, "Trample text.")]
    prompt = build_prompt("Who can block flyers?", results)
    assert "702.9a: Flying text." in prompt
    assert "702.19b: Trample text." in prompt
    assert prompt.strip().endswith("Question: Who can block flyers?\nAnswer:")


def test_extractive_answer_skips_title_rules():
    results = [SearchResult("702.19", 1.0, "Trample"), SearchResult("702.19b", 0.9, "If an attacking creature is blocked.")]
    text = extractive_answer(results)
    assert text.startswith("Rule 702.19b:")
    assert "See also: 702.19" in text


def test_extractive_answer_with_no_results():
    assert "couldn't find" in extractive_answer([])


def test_ask_ollama_posts_to_generate(monkeypatch):
    calls = {}

    def fake_post(url, json, timeout):
        calls["url"] = url
        calls["json"] = json
        return FakeResponse({"response": "  Only flying or reach [702.9a].  "})

    monkeypatch.setattr(answer.requests, "post", fake_post)
    reply = ask_ollama("prompt here", "http://localhost:11434/", model="llama3.2")
    assert reply == "Only flying or reach [702.9a]."
    assert calls["url"] == "http://localhost:11434/api/generate"
    assert calls["json"] == {"model": "llama3.2", "prompt": "prompt here", "stream": False}


def test_answer_question_without_ollama_is_extractive(monkeypatch, searcher):
    monkeypatch.delenv("OLLAMA_URL", raising=False)
    result = answer_question("what can block a creature with flying", searcher, k=3)
    assert result["mode"] == "extractive"
    assert len(result["citations"]) == 3
    assert "702.9a" in [citation["rule_number"] for citation in result["citations"]]


def test_answer_question_uses_ollama_when_set(monkeypatch, searcher):
    monkeypatch.setenv("OLLAMA_URL", "http://ollama:11434")
    monkeypatch.setenv("OLLAMA_MODEL", "tiny-model")
    sent = {}

    def fake_post(url, json, timeout):
        sent.update(json)
        return FakeResponse({"response": "Creatures with flying or reach [702.9a]."})

    monkeypatch.setattr(answer.requests, "post", fake_post)
    result = answer_question("what can block a creature with flying", searcher)
    assert result["mode"] == "ollama"
    assert result["answer"] == "Creatures with flying or reach [702.9a]."
    assert sent["model"] == "tiny-model"
    assert result["citations"]


def test_answer_question_falls_back_when_ollama_is_down(monkeypatch, searcher):
    monkeypatch.setenv("OLLAMA_URL", "http://ollama:11434")

    def broken_post(*args, **kwargs):
        raise requests.ConnectionError("nobody home")

    monkeypatch.setattr(answer.requests, "post", broken_post)
    result = answer_question("what can block a creature with flying", searcher)
    assert result["mode"] == "extractive"
    assert result["answer"].startswith("Rule ")
