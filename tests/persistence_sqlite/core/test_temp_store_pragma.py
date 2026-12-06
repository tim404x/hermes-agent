"""Regression tests for named database.temp_store values in sqlite_support.apply_database_pragmas."""

from __future__ import annotations

import sqlite3
import pytest

from sqlite_support import apply_database_pragmas, resolve_temp_store


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("MEMORY", 2),
        ("memory", 2),
        ("  Memory  ", 2),
        ("FILE", 1),
        ("file", 1),
        ("DEFAULT", 0),
        ("default", 0),
        (2, 2),
        (1, 1),
        (0, 0),
        ("2", 2),
        (" 1 ", 1),
        (True, None),
        (False, None),
        (None, None),
        ("ram please", None),
        ("", None),
        ([2], None),
    ],
)
def test_resolve_temp_store(raw, expected):
    assert resolve_temp_store(raw) == expected


@pytest.mark.parametrize(
    ("configured", "expected_code"),
    [
        ("MEMORY", 2),
        ("memory", 2),
        ("FILE", 1),
        ("file", 1),
        ("DEFAULT", 0),
        ("default", 0),
        (2, 2),
    ],
)
def test_apply_database_pragmas_accepts_named_temp_store(tmp_path, monkeypatch, configured, expected_code):
    monkeypatch.setattr(
        "hermes_cli.config.load_config_readonly",
        lambda: {"database": {"temp_store": configured}},
    )
    conn = sqlite3.connect(str(tmp_path / "temp_store.db"))
    try:
        # Start from a contrasting value when testing DEFAULT=0 so the pragma change is observable.
        if expected_code == 0:
            conn.execute("PRAGMA temp_store=2")
        apply_database_pragmas(conn, db_label="test.db")
        assert conn.execute("PRAGMA temp_store").fetchone()[0] == expected_code
    finally:
        conn.close()


def test_apply_database_pragmas_rejects_bool_temp_store(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "hermes_cli.config.load_config_readonly",
        lambda: {"database": {"temp_store": True}},
    )
    conn = sqlite3.connect(str(tmp_path / "temp_store_bool.db"))
    try:
        before = conn.execute("PRAGMA temp_store").fetchone()[0]
        apply_database_pragmas(conn, db_label="test.db")
        assert conn.execute("PRAGMA temp_store").fetchone()[0] == before
    finally:
        conn.close()
