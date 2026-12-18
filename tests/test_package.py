"""Sanity check that the package imports."""

import mtg_rag


def test_package_has_version():
    assert mtg_rag.__version__ == "0.1.0"


def test_default_db_path_is_set():
    assert mtg_rag.DEFAULT_DB_PATH.endswith(".db")
