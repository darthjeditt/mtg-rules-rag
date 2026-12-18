"""Tiny SQLite store for the parsed rules (one table, nothing fancy)."""

import os
import sqlite3

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS rules (
    rule_number TEXT PRIMARY KEY,
    section TEXT,
    text TEXT NOT NULL
)
"""


def connect(db_path):
    """Open the database (making the folder if needed) and make sure the table exists."""
    folder = os.path.dirname(db_path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    connection = sqlite3.connect(db_path)
    connection.execute(CREATE_TABLE_SQL)
    return connection


def save_rules(connection, rules):
    """Replace everything in the table with the given rules. Returns how many were saved."""
    # Wipe first so re-ingesting a new rules release doesn't leave old rules behind
    with connection:
        connection.execute("DELETE FROM rules")
        connection.executemany(
            "INSERT OR REPLACE INTO rules (rule_number, section, text) VALUES (?, ?, ?)",
            [(rule["rule_number"], rule["section"], rule["text"]) for rule in rules],
        )
    return count_rules(connection)


def load_rules(connection):
    """Return every rule as a dict, in the order they were inserted."""
    rows = connection.execute("SELECT rule_number, section, text FROM rules ORDER BY rowid")
    return [{"rule_number": row[0], "section": row[1], "text": row[2]} for row in rows]


def get_rule(connection, rule_number):
    """Look up one rule by its number, or None if it isn't there."""
    row = connection.execute(
        "SELECT rule_number, section, text FROM rules WHERE rule_number = ?", (rule_number,)
    ).fetchone()
    if row is None:
        return None
    return {"rule_number": row[0], "section": row[1], "text": row[2]}


def count_rules(connection):
    """How many rules are stored."""
    return connection.execute("SELECT COUNT(*) FROM rules").fetchone()[0]
