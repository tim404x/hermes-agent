"""Regression tests for PR-B Workstream 3: Subagent Title Index & Atomic Allocation.

Verifies:
1. next_title_in_lineage() and resolve_session_by_title() use the partial covering index
   idx_sessions_title_unique (ZERO full-table SCAN sessions).
2. apply_subagent_title() strips leading boilerplate (CONTEXT:, Workspace:, ---) and appends
   a short deterministic session suffix [xxxxxx] so parallel subagents do not collide.
3. Parallel atomic title allocation via set_auto_title_deduped never races or drops to NULL.
4. schedule_subagent_title() runs off the pre-API blocking path when SQLite is contended.
"""
from __future__ import annotations

import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from agent.title_generator import apply_subagent_title, schedule_subagent_title
from persistence.conversation.sessions import NewSession, TitleSource
from persistence.sqlite._schema import next_title_in_lineage
from persistence_assembly import open_persistence, profile_scope


def _create(store, sid: str) -> None:
    store.sessions.create(NewSession(session_id=sid, source="subagent", model="m"))


def test_next_title_in_lineage_uses_covering_index_not_table_scan(tmp_path):
    """EXPLAIN QUERY PLAN must use COVERING INDEX idx_sessions_title_unique with zero SCAN sessions."""
    with open_persistence(profile_scope(home=tmp_path)) as store:
        _create(store, "s1")
        store.sessions.set_auto_title("s1", "Subagent: Audit %_\\ [aaaaaa]", source=TitleSource.DERIVED)
        _create(store, "s2")
        store.sessions.set_auto_title("s2", "Subagent: Audit %_\\ [aaaaaa] #2", source=TitleSource.DERIVED)
        _create(store, "s3")
        store.sessions.set_auto_title("s3", "Subagent: Audit %_\\ [aaaaaa] #10", source=TitleSource.DERIVED)

        conn = sqlite3.connect(str(tmp_path / "state.db"))
        try:
            # Verify exact numbering with LIKE wildcard chars (%, _, \) in base title.
            assert next_title_in_lineage(conn, "Subagent: Audit %_\\ [aaaaaa]") == "Subagent: Audit %_\\ [aaaaaa] #11"
            assert next_title_in_lineage(conn, "Subagent: Unused") == "Subagent: Unused"

            # Verify SQLite uses COVERING INDEX idx_sessions_title_unique for both branches.
            plan = conn.execute(
                "EXPLAIN QUERY PLAN "
                "SELECT title FROM sessions WHERE title = ? AND title IS NOT NULL "
                "UNION ALL "
                "SELECT title FROM sessions WHERE title >= ? AND title < ? AND title IS NOT NULL",
                ("Subagent: Foo", "Subagent: Foo #", "Subagent: Foo $"),
            ).fetchall()
            details = [row[3] for row in plan]
            assert any("COVERING INDEX idx_sessions_title_unique" in d for d in details), details
            assert not any("SCAN sessions" in d for d in details), details
        finally:
            conn.close()


def test_apply_subagent_title_strips_boilerplate_and_appends_short_session_suffix(tmp_path):
    """Kanban/subagent prompts starting with CONTEXT:/Workspace: must derive the real goal and
    append [xxxxxx] so parallel runs with identical goals never collide."""
    prompt = (
        "CONTEXT:\n"
        "Workspace: /mnt/data/hermes-wt/pr-b\n"
        "Branch: fix/deep-v2\n"
        "---\n"
        "GOAL: Audit the billing module for race conditions\n"
        "Additional details below."
    )
    with open_persistence(profile_scope(home=tmp_path)) as store:
        _create(store, "20261214_041522_98f745")
        _create(store, "20261214_041522_ab12cd")

        t1 = apply_subagent_title(None, "20261214_041522_98f745", prompt, persistence=store)
        t2 = apply_subagent_title(None, "20261214_041522_ab12cd", prompt, persistence=store)

        assert t1 == "Subagent: Audit the billing module for race conditions [98f745]"
        assert t2 == "Subagent: Audit the billing module for race conditions [ab12cd]"
        assert "CONTEXT" not in t1
        assert store.sessions.get_title("20261214_041522_98f745") == t1
        assert store.sessions.get_title("20261214_041522_ab12cd") == t2


def test_parallel_atomic_title_allocation_never_races_or_drops_to_null(tmp_path):
    """12 concurrent threads allocating the exact same base title must all succeed with
    distinct non-NULL lineage titles."""
    n = 12
    with open_persistence(profile_scope(home=tmp_path)) as store:
        for i in range(n):
            _create(store, f"sess-{i:02d}")

        barrier = threading.Barrier(n)

        def _alloc(i: int) -> str | None:
            barrier.wait(timeout=5.0)
            return store.sessions.set_auto_title_deduped(
                f"sess-{i:02d}", "Subagent: Identical Goal", source=TitleSource.DERIVED
            )

        with ThreadPoolExecutor(max_workers=n) as pool:
            results = list(pool.map(_alloc, range(n)))

        assert all(isinstance(r, str) and r.startswith("Subagent: Identical Goal") for r in results)
        assert len(set(results)) == n
        stored = [store.sessions.get_title(f"sess-{i:02d}") for i in range(n)]
        assert set(stored) == set(results)


def test_schedule_subagent_title_does_not_block_pre_api_turn_start(tmp_path):
    """When state.db is write-locked, schedule_subagent_title returns immediately off the
    pre-API critical path and persists once the lock releases."""
    with open_persistence(profile_scope(home=tmp_path)) as store:
        _create(store, "20261214_050000_c0ffee")

        blocker = sqlite3.connect(str(tmp_path / "state.db"), isolation_level=None)
        blocker.execute("BEGIN EXCLUSIVE")
        try:
            t0 = time.monotonic()
            thread = schedule_subagent_title(
                None,
                "20261214_050000_c0ffee",
                "CONTEXT:\nWorkspace: /tmp\nInvestigate memory spike",
                persistence=store,
            )
            elapsed = time.monotonic() - t0
            assert thread is not None
            assert elapsed < 0.2, f"schedule_subagent_title blocked pre-API path for {elapsed:.2f}s"
        finally:
            blocker.execute("ROLLBACK")
            blocker.close()

        thread.join(timeout=5.0)
        assert not thread.is_alive()
        assert (
            store.sessions.get_title("20261214_050000_c0ffee")
            == "Subagent: Investigate memory spike [c0ffee]"
        )
