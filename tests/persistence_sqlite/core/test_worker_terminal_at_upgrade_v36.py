"""v36 opens a store whose ``worker_executions`` predates ``terminal_at``.

PR #101 put ``terminal_at`` on the table and a partial index on it in SCHEMA_SQL. ``CREATE TABLE IF NOT
EXISTS`` leaves an existing table alone, so on a pre-v36 store the index statement ran before
``_reconcile_columns`` had added the column and every open failed with ``no such column: terminal_at``.
The store must open, gain the column and the index, and stamp its old terminal rows.
"""

from __future__ import annotations

import sqlite3

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.sessions import create_session, end_session
from tests.fixtures.storage_holder import omit_session_list_revision

_INDEX = "idx_worker_executions_terminal_at"


def _pre_v36_store(db_path, *, terminal_at_column: bool) -> None:
    """A v35 store with one terminal and one running worker execution and no terminal_at index;
    ``terminal_at_column=False`` also drops the column, as on every store PR #101 met in the wild."""
    seed = StoreHolder(db_path=db_path)
    try:
        create_session(seed, "s_ended", source="cli")
        end_session(seed, "s_ended", "done")
        create_session(seed, "s_live", source="cli")
        seed._conn.commit()
    finally:
        seed.close()
    conn = sqlite3.connect(str(db_path))
    try:
        omit_session_list_revision(conn)
        conn.execute(f"DROP INDEX IF EXISTS {_INDEX}")
        if not terminal_at_column:
            conn.execute("ALTER TABLE worker_executions DROP COLUMN terminal_at")
        conn.executemany(
            "INSERT INTO worker_executions(execution_id, session_id, kind, owner_epoch, generation, status, "
            "adoption_digest, last_sequence) VALUES (?, ?, 'child', 1, 1, ?, 'dig', 0)",
            [("we_done", "s_ended", "terminal"), ("we_live", "s_live", "running")],
        )
        conn.execute("UPDATE schema_version SET version = 35")
        conn.commit()
    finally:
        conn.close()


def _assert_upgraded(db_path) -> None:
    db = StoreHolder(db_path=db_path)
    try:
        conn = db._conn
        assert conn.execute("SELECT version FROM schema_version").fetchone()[0] == 36
        assert "terminal_at" in {row[1] for row in conn.execute("PRAGMA table_info(worker_executions)")}
        assert conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'index' AND name = ?",
                            (_INDEX,)).fetchone() is not None
        ended_at = conn.execute("SELECT ended_at FROM sessions WHERE id = 's_ended'").fetchone()[0]
        stamps = dict(conn.execute("SELECT execution_id, terminal_at FROM worker_executions").fetchall())
        assert stamps == {"we_done": ended_at, "we_live": None}
    finally:
        db.close()


def test_store_without_terminal_at_column_opens_and_is_backfilled(tmp_path):
    db_path = tmp_path / "state.db"
    _pre_v36_store(db_path, terminal_at_column=False)
    _assert_upgraded(db_path)
    _assert_upgraded(db_path)  # a second open is a no-op


def test_store_with_hand_added_terminal_at_column_still_opens(tmp_path):
    """Production stores were repaired by hand with ``ALTER TABLE ... ADD COLUMN terminal_at REAL``."""
    db_path = tmp_path / "state.db"
    _pre_v36_store(db_path, terminal_at_column=True)
    _assert_upgraded(db_path)
