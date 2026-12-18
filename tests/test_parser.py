"""Tests for the rules parser."""

from mtg_rag.parser import decode_rules_bytes, parse_rules


def test_parses_all_fixture_rules(sample_rules):
    assert len(sample_rules) == 15
    assert sample_rules[0]["rule_number"] == "100.1"
    assert sample_rules[-1]["rule_number"] == "702.19b"


def test_rule_numbers_with_and_without_trailing_dot(sample_rules):
    numbers = [rule["rule_number"] for rule in sample_rules]
    assert "100.2" in numbers  # written as "100.2." in the file
    assert "100.2a" in numbers  # written as "100.2a" (no dot)


def test_rules_get_their_section(sample_rules):
    by_number = {rule["rule_number"]: rule for rule in sample_rules}
    assert by_number["702.9a"]["section"] == "702. Keyword Abilities"
    assert by_number["506.1"]["section"] == "506. Combat Overview"


def test_example_lines_are_attached_to_the_rule(sample_rules):
    trample = [rule for rule in sample_rules if rule["rule_number"] == "702.19b"][0]
    assert "Example: A 6/6 creature" in trample["text"]


def test_stops_at_glossary(sample_rules):
    all_text = " ".join(rule["text"] for rule in sample_rules)
    assert "Written for testing only" not in all_text
    assert "limits which creatures can block" not in all_text


def test_handles_bom_and_windows_line_endings():
    raw = "\ufeff100. General\r\n\r\n100.1. First rule.\r\n100.1a Sub rule.\r\n".encode("utf-8")
    rules = parse_rules(decode_rules_bytes(raw))
    assert [rule["rule_number"] for rule in rules] == ["100.1", "100.1a"]
    assert rules[0]["text"] == "First rule."
    assert rules[0]["section"] == "100. General"


def test_chapter_headings_are_not_glued_onto_rules(sample_rules):
    by_number = {rule["rule_number"]: rule for rule in sample_rules}
    assert by_number["506.2a"]["text"] == "Tapped creatures can't be declared as attackers or blockers."
