"""Tests for the FastAPI app using TestClient (no real server needed)."""

import pytest
from fastapi.testclient import TestClient

from mtg_rag.api import create_app
from mtg_rag.ingest import ingest_rules


@pytest.fixture
def client(tmp_path, sample_rules_path, monkeypatch):
    monkeypatch.delenv("OLLAMA_URL", raising=False)
    db_path = str(tmp_path / "rules.db")
    ingest_rules(sample_rules_path, db_path)
    # using it as a context manager makes the startup (lifespan) code run
    with TestClient(create_app(db_path=db_path)) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "rules_loaded": 15}


def test_ask_returns_answer_and_citations(client):
    response = client.get("/ask", params={"q": "can a tapped creature block?", "k": 3})
    assert response.status_code == 200
    data = response.json()
    assert data["mode"] == "extractive"
    assert len(data["citations"]) == 3
    assert data["citations"][0]["rule_number"] == "506.2a"
    assert set(data["citations"][0]) == {"rule_number", "text"}
    assert "506.2a" in data["answer"]


def test_ask_needs_a_question(client):
    assert client.get("/ask").status_code == 422
    assert client.get("/ask", params={"q": "flying", "k": 0}).status_code == 422


def test_index_page_has_a_form(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "<form" in response.text
    assert 'id="citations"' in response.text
    assert "No rules loaded yet" in response.text


def test_ingests_at_startup_when_db_is_empty(tmp_path, sample_rules_path):
    app = create_app(db_path=str(tmp_path / "fresh.db"), rules_source=sample_rules_path)
    with TestClient(app) as test_client:
        assert test_client.get("/health").json()["rules_loaded"] == 15


def test_ask_without_rules_gives_503(tmp_path, monkeypatch):
    monkeypatch.delenv("MTG_RULES_SOURCE", raising=False)
    with TestClient(create_app(db_path=str(tmp_path / "empty.db"))) as test_client:
        assert test_client.get("/health").json()["rules_loaded"] == 0
        assert test_client.get("/ask", params={"q": "flying"}).status_code == 503
