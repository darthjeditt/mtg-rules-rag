"""Tests for the ask command."""

from mtg_rag.ask import format_answer, main
from mtg_rag.ingest import ingest_rules


def test_format_answer_lists_citations():
    result = {
        "answer": "Rule 702.9a: something.",
        "citations": [{"rule_number": "702.9a", "text": "something."}],
        "mode": "extractive",
    }
    text = format_answer(result)
    assert text.startswith("Rule 702.9a")
    assert "Cited rules (extractive mode):" in text
    assert "  702.9a: something." in text


def test_cli_answers_from_database(tmp_path, sample_rules_path, capsys, monkeypatch):
    monkeypatch.delenv("OLLAMA_URL", raising=False)
    db_path = str(tmp_path / "rules.db")
    ingest_rules(sample_rules_path, db_path)
    main(["how much damage from deathtouch destroys a creature", "--db", db_path, "-k", "2"])
    output = capsys.readouterr().out
    assert "702.2a" in output
    citation_lines = [line for line in output.splitlines() if line.startswith("  ")]
    assert len(citation_lines) == 2  # only k=2 citations printed
