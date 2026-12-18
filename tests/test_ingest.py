"""Tests for the ingest command."""

import pytest

from mtg_rag import store
from mtg_rag.ingest import ingest_rules, main


def test_ingest_rules_saves_fixture(tmp_path, sample_rules_path):
    db_path = str(tmp_path / "rules.db")
    assert ingest_rules(sample_rules_path, db_path) == 15
    assert store.count_rules(store.connect(db_path)) == 15


def test_ingest_rejects_file_with_no_rules(tmp_path):
    empty_file = tmp_path / "not_rules.txt"
    empty_file.write_text("just some random text\n")
    with pytest.raises(ValueError):
        ingest_rules(str(empty_file), str(tmp_path / "rules.db"))


def test_cli_prints_summary(tmp_path, sample_rules_path, capsys):
    db_path = str(tmp_path / "rules.db")
    main([sample_rules_path, "--db", db_path])
    assert "Saved 15 rules" in capsys.readouterr().out
