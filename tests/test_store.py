"""Tests for the SQLite store."""

from mtg_rag import store


def test_save_and_load_round_trip(tmp_path, sample_rules):
    connection = store.connect(str(tmp_path / "rules.db"))
    saved = store.save_rules(connection, sample_rules)
    assert saved == len(sample_rules)
    assert store.load_rules(connection) == sample_rules


def test_get_rule(tmp_path, sample_rules):
    connection = store.connect(str(tmp_path / "rules.db"))
    store.save_rules(connection, sample_rules)
    rule = store.get_rule(connection, "702.9a")
    assert "flying or reach" in rule["text"]
    assert store.get_rule(connection, "999.9z") is None


def test_saving_again_replaces_old_rules(tmp_path, sample_rules):
    connection = store.connect(str(tmp_path / "rules.db"))
    store.save_rules(connection, sample_rules)
    store.save_rules(connection, sample_rules[:3])
    assert store.count_rules(connection) == 3


def test_connect_creates_missing_folder(tmp_path):
    db_path = tmp_path / "nested" / "folder" / "rules.db"
    store.connect(str(db_path))
    assert db_path.exists()
