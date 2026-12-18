"""Shared pytest fixtures."""

from pathlib import Path

import pytest

from mtg_rag.parser import parse_rules, read_rules_text

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "sample_rules.txt"


@pytest.fixture
def sample_rules_path():
    return str(FIXTURE_PATH)


@pytest.fixture
def sample_rules():
    return parse_rules(read_rules_text(str(FIXTURE_PATH)))
