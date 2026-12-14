"""PR-C Subsystem 2 regression tests: session_search FTS5-first tool search, two-phase CTE snippet(),
OR punctuation quoting, global strict-AND team discovery, SQLite progress-handler cancellation,
and Schema v4 / retention bloat fixes."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from persistence_assembly import open_persistence
from persistence import ProfileScope
from persistence.conversation.search import SearchSort
from persistence.sqlite._schema_ddl import FTS_STORAGE_VERSION, FTS_TRIGRAM_EXCLUDED_SOURCES
from persistence.sqlite.conversation._store.messages import append_message as _append_msg
from persistence.sqlite.conversation._store.search import (
    _fts_match_sql,
    _or_relaxed_query,
    search_messages,
)
from persistence.sqlite.conversation._store.sessions import create_session as _create_sess
from persistence.sqlite.workers._runtime_workers import prune_terminal_worker_receipts


def _open_store(tmp_path: Path, name: str = "default"):
    pdir = tmp_path / name
    pdir.mkdir(parents=True, exist_ok=True)
    return open_persistence(ProfileScope(profile_dir=pdir, name=name))


def _seed_session(handle, session_id: str, *, source: str = "cli", model: str = "m"):
    _create_sess(handle.search._store.holder(), session_id, source=source, model=model)


def _seed_msg(handle, session_id: str, role: str, content: str, **kwargs) -> int:
    return _append_msg(handle.search._store.holder(), session_id, role, content, **kwargs)


def test_tool_role_uses_fts5_first_and_restricts_full_body_like_to_session_ids(tmp_path):
    """role_filter=['tool'] must run messages_fts first (logging path=fts5), and ONLY fall back
    to full-body LIKE when explicit session_ids are provided."""
    handle = _open_store(tmp_path)
    try:
        _seed_session(handle, "s1", source="cli", model="m")
        _seed_msg(handle, "s1", "tool", "prefix token alpha_tool_hit", tool_name="terminal")
        _seed_msg(
            handle, "s1", "tool", "head " + ("x" * 9000) + " deep_tail_only_needle", tool_name="terminal",
        )

        meta_fts: dict = {}
        hits = handle.search.search_messages("alpha_tool_hit", role_filter=["tool"], search_meta=meta_fts)
        assert len(hits) == 1
        assert meta_fts.get("path") == "fts5"

        # Unscoped search past 8 KiB prefix must NOT trigger an unscoped full-table LIKE scan.
        meta_unscoped: dict = {}
        unscoped = handle.search.search_messages(
            "deep_tail_only_needle", role_filter=["tool"], search_meta=meta_unscoped,
        )
        assert unscoped == ()
        assert meta_unscoped.get("path") == "fts5"

        # Scoped to explicit session_ids: bounded LIKE fallback finds the deep tail cleanly.
        meta_scoped: dict = {}
        scoped = handle.search.search_messages(
            "deep_tail_only_needle", role_filter=["tool"], session_ids=["s1"], search_meta=meta_scoped,
        )
        assert len(scoped) == 1
        assert meta_scoped.get("path") == "like_scoped_tool"
    finally:
        handle.close()


def test_two_phase_cte_for_newest_oldest_and_or_punctuation_quoting(tmp_path):
    """sort='newest'/'oldest' uses a two-phase materialized CTE so snippet() runs only on final
    <=limit rows, and _or_relaxed_query quotes punctuation tokens safely for FTS5."""
    sql, params = _fts_match_sql(
        "messages_fts", "hello", "ORDER BY m.timestamp DESC, rank",
        limit=5, offset=0, include_inactive=False, source_filter=None, exclude_sources=None,
        role_filter=None, after_ts=None, before_ts=None, session_ids=None, compacted_in_session=None,
    )
    assert "WITH matched AS MATERIALIZED" in sql
    assert sql.count("snippet(") == 1
    assert params[-1] == "hello"

    relaxed = _or_relaxed_query("foo-bar baz:qux")
    assert relaxed == '"foo-bar" OR "baz:qux"'

    handle = _open_store(tmp_path)
    try:
        _seed_session(handle, "s1", source="cli", model="m")
        _seed_msg(handle, "s1", "user", "we configured foo-bar yesterday", timestamp=100.0)
        _seed_msg(handle, "s1", "user", "later we touched baz:qux today", timestamp=200.0)
        meta: dict = {}
        hits = handle.search.search_messages("foo-bar baz:qux", sort=SearchSort.NEWEST, search_meta=meta)
        assert len(hits) == 2
        assert hits[0].timestamp >= hits[1].timestamp
        assert meta.get("path") == "fts5_or_relaxed"
        assert meta.get("relaxed_from") == "foo-bar baz:qux"
    finally:
        handle.close()


def test_progress_handler_aborts_timed_out_search_quickly(tmp_path):
    """Passing an already-elapsed deadline_monotonic aborts SQLite execution cleanly via
    set_progress_handler without hanging or leaking threads."""
    handle = _open_store(tmp_path)
    try:
        _seed_session(handle, "s1", source="cli", model="m")
        for i in range(250):
            _seed_msg(handle, "s1", "user", f"needle payload row {i} " + ("z" * 100))

        meta: dict = {}
        t0 = time.monotonic()
        holder = handle.search._store.holder()
        rows = search_messages(
            holder, "needle", role_filter=["user"], session_ids=["s1"],
            deadline_monotonic=time.monotonic() - 1.0, search_meta=meta,
        )
        elapsed = time.monotonic() - t0
        assert elapsed < 0.5
        assert isinstance(rows, list)

        # Force guaranteed >10,000 VM steps using recursive CTE via _progress_deadline directly.
        from persistence.sqlite.conversation._store.search import SearchDeadlineExceeded, _progress_deadline
        conn = sqlite3.connect(":memory:")
        try:
            t1 = time.monotonic()
            with pytest.raises(SearchDeadlineExceeded):
                with _progress_deadline(conn, time.monotonic() + 0.01):
                    conn.execute(
                        "WITH RECURSIVE cnt(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM cnt WHERE x < 10000000) "
                        "SELECT sum(x) FROM cnt"
                    ).fetchall()
            assert (time.monotonic() - t1) < 0.25
        finally:
            conn.close()
    finally:
        handle.close()


def test_team_discover_global_strict_and_before_or_and_slice_before_hydrate(tmp_path, monkeypatch):
    """In _discover_team: if profile B has a strict-AND match while profile A only has an OR match,
    strict-AND wins globally (zero OR pollution from profile A); if ALL profiles miss strict-AND,
    global OR fallback runs and attaches explicit relaxed_from metadata; hydration runs only on
    winning <=limit candidates."""
    from tools import session_search_tool as sst

    s_a = _open_store(tmp_path, "alpha")
    s_b = _open_store(tmp_path, "beta")
    try:
        _seed_session(s_a, "a1", source="cli", model="m")
        _seed_msg(s_a, "a1", "user", "only_term_one appears here", timestamp=500.0)
        _seed_session(s_b, "b1", source="cli", model="m")
        _seed_msg(s_b, "b1", "user", "only_term_one and only_term_two both here", timestamp=400.0)

        monkeypatch.setattr(sst, "_team_stores", lambda _handles: ("alpha", [("beta", s_b)]))

        from contextlib import ExitStack
        with ExitStack() as stack:
            raw = sst._discover_team(
                s_a, "only_term_one only_term_two", None, limit=5, sort="newest",
                detail="adaptive", current_session_id=None, handles=stack,
            )
        payload = json.loads(raw)
        assert payload["success"] is True
        assert "relaxed_from" not in payload
        assert [r["session_id"] for r in payload["results"]] == ["b1"]
        assert payload["results"][0]["profile"] == "beta"

        # Now query terms where NO store has both -> global OR relaxation runs with explicit relaxed_from.
        with ExitStack() as stack:
            raw_or = sst._discover_team(
                s_a, "only_term_one nonexistent_third_term", None, limit=1, sort="newest",
                detail="adaptive", current_session_id=None, handles=stack,
            )
        payload_or = json.loads(raw_or)
        assert payload_or["success"] is True
        assert payload_or.get("relaxed_from") == "only_term_one nonexistent_third_term"
        assert len(payload_or["results"]) == 1
        assert payload_or["results"][0]["session_id"] == "a1"

        # Verify hydration only runs on surviving <=limit candidates (limit=1 -> at most 1 _hydrate_hit call).
        hydrate_calls = []
        orig_hydrate = sst._hydrate_hit

        def _spy_hydrate(*args, **kwargs):
            hydrate_calls.append(args[1])
            return orig_hydrate(*args, **kwargs)

        monkeypatch.setattr(sst, "_hydrate_hit", _spy_hydrate)
        with ExitStack() as stack:
            sst._discover_team(
                s_a, "only_term_one", None, limit=1, sort="newest",
                detail="adaptive", current_session_id=None, handles=stack,
            )
        assert len(hydrate_calls) == 1
    finally:
        s_a.close()
        s_b.close()


def test_schema_v4_trigram_excludes_kanban_and_reasoning_dedup_and_worker_receipts_prune(tmp_path):
    """Schema v4 excludes kanban from trigram FTS, stops duplicating reasoning == reasoning_content,
    and prunes terminal worker_receipts older than 24h."""
    assert FTS_STORAGE_VERSION == 4
    assert "kanban" in FTS_TRIGRAM_EXCLUDED_SOURCES

    handle = _open_store(tmp_path)
    try:
        # 1. Kanban session excluded from messages_fts_trigram, still searchable in messages_fts.
        _seed_session(handle, "k1", source="kanban", model="m")
        _seed_msg(handle, "k1", "assistant", "kanban_unique_token_xyz")
        holder = handle.search._store.holder()
        with holder._read_ctx() as conn:
            trigram_rows = conn.execute(
                "SELECT rowid FROM messages_fts_trigram WHERE messages_fts_trigram MATCH '\"kanban_unique_token_xyz\"'"
            ).fetchall()
            base_rows = conn.execute(
                "SELECT rowid FROM messages_fts WHERE messages_fts MATCH 'kanban_unique_token_xyz'"
            ).fetchall()
        assert trigram_rows == []
        assert len(base_rows) == 1

        # 2. Identical reasoning == reasoning_content is not duplicated on disk; distinct values kept.
        _seed_session(handle, "r1", source="cli", model="m")
        m_same = _seed_msg(
            handle, "r1", "assistant", "answer", reasoning="same thought", reasoning_content="same thought",
        )
        m_diff = _seed_msg(
            handle, "r1", "assistant", "answer2", reasoning="short", reasoning_content="detailed",
        )
        with holder._read_ctx() as conn:
            row_same = conn.execute(
                "SELECT reasoning, reasoning_content FROM messages WHERE id = ?", (m_same,),
            ).fetchone()
            row_diff = conn.execute(
                "SELECT reasoning, reasoning_content FROM messages WHERE id = ?", (m_diff,),
            ).fetchone()
        assert row_same["reasoning"] is None
        assert row_same["reasoning_content"] == "same thought"
        assert row_diff["reasoning"] == "short"
        assert row_diff["reasoning_content"] == "detailed"

        # 3. Terminal worker_receipts pruned 24h after completion; fresh & running kept.
        now = 2_000_000.0
        _seed_session(handle, "w_old", source="kanban", model="m")
        _seed_session(handle, "w_new", source="kanban", model="m")
        _seed_session(handle, "w_run", source="kanban", model="m")

        def _seed_workers(conn):
            for eid, sid, status, term_at in (
                ("exec_old", "w_old", "terminal", now - 90_000.0),
                ("exec_new", "w_new", "terminal", now - 3_600.0),
                ("exec_run", "w_run", "running", None),
            ):
                conn.execute(
                    "INSERT INTO worker_executions(execution_id, session_id, kind, owner_epoch, generation, status, adoption_digest, last_sequence, terminal_at) "
                    "VALUES (?, ?, 'kanban', 1, 1, ?, 'dig', 1, ?)",
                    (eid, sid, status, term_at),
                )
                conn.execute(
                    "INSERT INTO worker_receipts(execution_id, sequence, payload_digest, result_json) "
                    "VALUES (?, 1, 'pd', '{\"retired\":true}')",
                    (eid,),
                )
            return prune_terminal_worker_receipts(conn, max_age_s=86_400.0, now=now)

        pruned = holder._execute_write(_seed_workers)
        assert pruned == 1
        with holder._read_ctx() as conn:
            remaining = {r[0] for r in conn.execute("SELECT execution_id FROM worker_receipts").fetchall()}
        assert remaining == {"exec_new", "exec_run"}
    finally:
        handle.close()


def test_adversarial_v35_to_v36_migration_or_wildcards_scoped_tool_pagination_and_timeout(tmp_path, monkeypatch):
    """Covers adversarial review fixes:
    1. Real v35 -> v36 DB upgrade replaces v3 trigram view/triggers & purges kanban rows + backfills terminal_at.
    2. Single-term wildcard `foo-bar*` does NOT relax to `"foo-bar" OR "*"`.
    3. Expired deadline surfaces `timed_out=True` (never silent empty result) & blocks OR relaxation.
    4. Scoped tool pagination merges prefix + deep hits before sorting/slicing (no lost newer deep hit)."""
    from persistence.sqlite._schema_ddl import SCHEMA_VERSION, fts_layout_current
    from tools import session_search_tool as sst

    assert SCHEMA_VERSION == 36

    # 1. Single-term wildcard must not relax; multi-term wildcards preserve trailing `*`.
    assert _or_relaxed_query('"foo-bar"*') is None
    assert _or_relaxed_query('"foo-bar"* "baz-qux"*') == '"foo-bar"* OR "baz-qux"*'

    # 2. Simulate a pre-v36 DB with old v3 trigram view (including kanban) and unstamped terminal worker.
    pdir = tmp_path / "upgrade_v35"
    pdir.mkdir(parents=True)
    handle = open_persistence(ProfileScope(profile_dir=pdir, name="upgrade_v35"))
    _seed_session(handle, "k_old", source="kanban", model="m")
    _seed_msg(handle, "k_old", "assistant", "legacy_kanban_trigram_token")
    holder = handle.search._store.holder()

    def _downgrade_to_v35(conn):
        conn.execute("UPDATE schema_version SET version = 35")
        conn.execute("DROP TRIGGER IF EXISTS messages_fts_trigram_insert")
        conn.execute("DROP TRIGGER IF EXISTS messages_fts_trigram_delete")
        conn.execute("DROP TRIGGER IF EXISTS messages_fts_trigram_update")
        conn.execute("DROP VIEW IF EXISTS messages_fts_trigram_src")
        # Recreate v3 trigram view that INCLUDED kanban and rebuild trigram so legacy row is indexed.
        conn.execute(
            """CREATE VIEW messages_fts_trigram_src AS
               SELECT m.id,
                 CASE WHEN m.role != 'tool'
                   AND COALESCE((SELECT s.source NOT IN ('cron', 'subagent') FROM sessions s WHERE s.id = m.session_id), 1)
                 THEN m.content END AS content,
                 CASE WHEN m.role != 'tool'
                   AND COALESCE((SELECT s.source NOT IN ('cron', 'subagent') FROM sessions s WHERE s.id = m.session_id), 1)
                 THEN m.tool_name END AS tool_name
               FROM messages m"""
        )
        conn.execute("INSERT INTO messages_fts_trigram(messages_fts_trigram) VALUES('rebuild')")
        # Verify fts_layout_current rejects the stale v3 trigram view!
        assert fts_layout_current(conn.cursor()) is False
        conn.execute(
            "INSERT INTO worker_executions(execution_id, session_id, kind, owner_epoch, generation, status, adoption_digest, last_sequence, terminal_at) "
            "VALUES ('we_legacy', 'k_old', 'kanban', 1, 1, 'terminal', 'dig', 1, NULL)"
        )

    holder._execute_write(_downgrade_to_v35)
    handle.close()

    # Re-open under v36: must migrate trigram view, purge legacy_kanban_trigram_token, backfill terminal_at!
    reopened = open_persistence(ProfileScope(profile_dir=pdir, name="upgrade_v35"))
    try:
        rholder = reopened.search._store.holder()
        with rholder._read_ctx() as conn:
            assert conn.execute("SELECT version FROM schema_version").fetchone()[0] == 36
            assert fts_layout_current(conn.cursor()) is True
            trigram_hits = conn.execute(
                "SELECT rowid FROM messages_fts_trigram WHERE messages_fts_trigram MATCH '\"legacy_kanban_trigram_token\"'"
            ).fetchall()
            assert trigram_hits == []
            term_at = conn.execute(
                "SELECT terminal_at FROM worker_executions WHERE execution_id = 'we_legacy'"
            ).fetchone()[0]
            assert term_at is not None

        # 3. Scoped tool search pagination: older prefix match + newer deep match.
        _seed_session(reopened, "tool_pg", source="cli", model="m")
        m_old = _seed_msg(reopened, "tool_pg", "tool", "pgneedle_tok early prefix", timestamp=100.0, tool_name="t")
        m_new = _seed_msg(
            reopened, "tool_pg", "tool", "lead " + ("y" * 9000) + " pgneedle_tok late deep",
            timestamp=200.0, tool_name="t",
        )
        p0 = reopened.search.search_messages("pgneedle_tok", role_filter=["tool"], session_ids=["tool_pg"], sort=SearchSort.NEWEST, limit=1, offset=0)
        p1 = reopened.search.search_messages("pgneedle_tok", role_filter=["tool"], session_ids=["tool_pg"], sort=SearchSort.NEWEST, limit=1, offset=1)
        assert [h.message_id for h in p0] == [m_new]
        assert [h.message_id for h in p1] == [m_old]

        # 4. Expired deadline surfaces timed_out=True in _discover (not silent "no matches").
        raw_to = sst._discover(
            reopened, "pgneedle_tok", None, limit=5, sort="newest", detail="adaptive",
            current_session_id=None, deadline_monotonic=time.monotonic() - 1.0,
        )
        payload_to = json.loads(raw_to)
        assert payload_to.get("timed_out") is True
    finally:
        reopened.close()


def test_legacy_v35_worker_executions_without_terminal_at_column_upgrades_cleanly(tmp_path):
    """Regression: pre-v36 DBs whose worker_executions table lacks `terminal_at` must open and
    migrate cleanly without failing `SCHEMA_SQL` on `idx_worker_executions_terminal_at`."""
    pdir = tmp_path / "legacy_no_terminal_at"
    pdir.mkdir(parents=True)
    handle = open_persistence(ProfileScope(profile_dir=pdir, name="legacy_no_terminal_at"))
    _seed_session(handle, "legacy_sess", source="kanban", model="m")
    holder = handle.search._store.holder()

    def _strip_terminal_at_column(conn):
        conn.execute("PRAGMA foreign_keys = OFF")
        conn.execute("DROP INDEX IF EXISTS idx_worker_executions_terminal_at")
        conn.execute("DROP TABLE worker_executions")
        conn.execute(
            """CREATE TABLE worker_executions (
                execution_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE RESTRICT,
                kind TEXT NOT NULL CHECK (kind IN ('cron','child','compute','kanban')),
                owner_epoch INTEGER NOT NULL,
                generation INTEGER NOT NULL,
                status TEXT NOT NULL CHECK (status IN ('registered','running','unknown','terminal')),
                adoption_digest TEXT NOT NULL,
                last_sequence INTEGER NOT NULL DEFAULT 0 CHECK (last_sequence >= 0)
            )"""
        )
        conn.execute(
            "INSERT INTO worker_executions(execution_id, session_id, kind, owner_epoch, generation, status, adoption_digest, last_sequence) "
            "VALUES ('we_pre_v36', 'legacy_sess', 'kanban', 1, 1, 'terminal', 'dig', 1)"
        )
        conn.execute("UPDATE schema_version SET version = 35")
        conn.execute("PRAGMA foreign_keys = ON")

    holder._execute_write(_strip_terminal_at_column)
    handle.close()

    reopened = open_persistence(ProfileScope(profile_dir=pdir, name="legacy_no_terminal_at"))
    try:
        rholder = reopened.search._store.holder()
        with rholder._read_ctx() as conn:
            cols = {r[1] for r in conn.execute("PRAGMA table_info(worker_executions)").fetchall()}
            assert "terminal_at" in cols
            idxs = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()}
            assert "idx_worker_executions_terminal_at" in idxs
            val = conn.execute(
                "SELECT terminal_at FROM worker_executions WHERE execution_id = 'we_pre_v36'"
            ).fetchone()[0]
            assert val is not None
    finally:
        reopened.close()
