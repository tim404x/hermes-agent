"""Keep deferred message-UID indexing off the live session writer (ops incident 1797878522084).

Proves on disposable SQLite fixtures (zero production state.db access):
- Real ``gateway.run._housekeeping_deferred_fts_retry()`` never starts ``CREATE INDEX`` for
  ``idx_messages_session_any_uid`` on a populated legacy store and never monopolizes foreground writes.
- Empty unindexed stores are still initialized cleanly by housekeeping, while a first-append race
  rechecks inside the write transaction and skips DDL.
- Existing deferred FTS recovery still completes through ``_housekeeping_deferred_fts_retry()`` on a
  populated unindexed legacy store without building the UID index.
- Indexed/ungrouped and grouped fallback display semantics remain identical across transcript pages,
  counts, timeline, and search (FTS + LIKE fallback) before and after drained index creation.
- The explicit drained maintenance route (``SQLiteStoreAdmin.build_uid_index`` and CLI
  ``hermes sessions build-uid-index``) refuses foreign/in-process holders and racing openers,
  rolls back cleanly on failure, verifies completion truthfully, is idempotent, tracks its
  SQLite connections, and leaves the store healthy for immediate foreground writes.
"""

from __future__ import annotations

import argparse
import contextlib
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from gateway import run as gateway_run
from hermes_cli.sessions_cmd import cmd_sessions
from hermes_cli.sessions_cmd_uid_index import cmd_build_uid_index
from hermes_cli.sqlite_safe_read import _key as tracked_db_key
from hermes_cli.sqlite_safe_read import connect_tracked
from hermes_cli.subcommands.sessions import build_sessions_parser
from persistence import PermanentStoreError, PersistenceError, StoreContention, StoreQuarantined, StoreReplaced
from persistence.core.admin import StoreAdmin
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._state.health import mark_storage_corrupt, reset_storage_state
from persistence.sqlite.admin import SQLiteStoreAdmin
from persistence.sqlite.admin import _maintenance as maintenance_mod
from persistence.sqlite.conversation._store import uid_projection
from persistence.sqlite.conversation._store.messages import display_message_count, get_messages
from persistence.sqlite.conversation._store.search import _search_messages_like_fallback, search_messages
from persistence.sqlite.conversation._store.timeline import get_session_timeline
from persistence.sqlite.conversation._store.transcript_paging import get_messages_page
from persistence_assembly import open_persistence, open_store_admin, profile_scope

EPOCH = 1767225600.0  # 2026-01-01T00:00:00Z


def _holder_of(store) -> StoreHolder:
    return store._bound_store().holder()


def _has_uid_index_on_disk(db_path: Path) -> bool:
    with contextlib.closing(sqlite3.connect(db_path)) as conn:
        return uid_projection.has_uid_index(conn)


def _drop_uid_index_offline(db_path: Path) -> None:
    with contextlib.closing(sqlite3.connect(db_path)) as conn:
        conn.execute(f"DROP INDEX IF EXISTS {uid_projection.UID_INDEX}")
        conn.commit()
    assert not _has_uid_index_on_disk(db_path)


def _seed_legacy_unindexed_store(home: Path, *, rows: int = 24) -> Path:
    """Create a disposable populated state.db that lacks ``idx_messages_session_any_uid``."""
    home.mkdir(parents=True, exist_ok=True)
    db_path = home / "state.db"
    store = open_persistence(profile_scope(home=home), eager=True)
    try:
        store.sessions.create(NewSession("legacy-s1", "cli", model="test-model"))
        for i in range(rows):
            store.messages.append(
                "legacy-s1",
                NewMessage(
                    role="user" if i % 2 == 0 else "assistant",
                    content=f"legacy history message {i}",
                    timestamp=EPOCH + i,
                    message_uid=f"uid-{i}",
                ),
            )
    finally:
        store.close()
    _drop_uid_index_offline(db_path)
    return db_path


def _seed_empty_unindexed_store(home: Path) -> Path:
    """Create a disposable initialized state.db with zero message rows and no UID index."""
    home.mkdir(parents=True, exist_ok=True)
    db_path = home / "state.db"
    store = open_persistence(profile_scope(home=home), eager=True)
    store.close()
    _drop_uid_index_offline(db_path)
    return db_path


# ── Real gateway housekeeping entry point ────────────────────────────────────


def test_gateway_housekeeping_never_builds_uid_index_on_populated_store_or_blocks_foreground_writes(tmp_path):
    """Real ``gateway.run._housekeeping_deferred_fts_retry()`` skips populated stores with zero
    writer-mutex DDL and never starves concurrent foreground message/session writes."""
    home = tmp_path / "profile-populated"
    db_path = _seed_legacy_unindexed_store(home, rows=64)

    store = open_persistence(profile_scope(home=home), eager=True)
    try:
        holder = _holder_of(store)
        ddl_seen: list[str] = []
        write_sites: list[str] = []

        orig_execute_write = holder._execute_write

        def spy_execute_write(fn, *args, **kwargs):
            write_sites.append(getattr(fn, "__qualname__", repr(fn)))
            return orig_execute_write(fn, *args, **kwargs)

        holder._conn.set_trace_callback(
            lambda sql: ddl_seen.append(sql) if "CREATE INDEX" in sql.upper() else None
        )
        holder._execute_write = spy_execute_write

        # Run housekeeping ticks concurrently with real foreground writes (messages + session updates).
        fg_errors: list[BaseException] = []
        fg_ids: list[int] = []
        barrier = threading.Barrier(2)

        def foreground_writer() -> None:
            try:
                barrier.wait(timeout=5.0)
                for idx in range(15):
                    row_id = store.messages.append(
                        "legacy-s1",
                        NewMessage(
                            role="user",
                            content=f"foreground message {idx}",
                            timestamp=EPOCH + 1000 + idx,
                            message_uid=f"fg-uid-{idx}",
                        ),
                    )
                    fg_ids.append(int(row_id))
                    store.state_meta.set(f"fg_route_{idx}", f"ok-{idx}")
            except BaseException as exc:  # pragma: no cover - surfaced by assertion below
                fg_errors.append(exc)

        def housekeeping_runner() -> None:
            try:
                barrier.wait(timeout=5.0)
                for _ in range(5):
                    gateway_run._housekeeping_deferred_fts_retry()
            except BaseException as exc:  # pragma: no cover - surfaced by assertion below
                fg_errors.append(exc)

        t_fg = threading.Thread(target=foreground_writer)
        t_hk = threading.Thread(target=housekeeping_runner)
        t0 = time.monotonic()
        t_fg.start()
        t_hk.start()
        t_fg.join(timeout=10.0)
        t_hk.join(timeout=10.0)
        elapsed = time.monotonic() - t0

        assert not t_fg.is_alive() and not t_hk.is_alive()
        assert not fg_errors, fg_errors
        assert len(fg_ids) == 15
        assert elapsed < 5.0, f"foreground writes + housekeeping stalled ({elapsed:.2f}s)"
        assert not ddl_seen, f"housekeeping issued unexpected CREATE INDEX DDL: {ddl_seen}"
        assert not any("ensure_uid_index" in site for site in write_sites), write_sites
        assert not uid_projection.has_uid_index(holder._conn)
    finally:
        store.close()
    assert not _has_uid_index_on_disk(db_path)


def test_gateway_housekeeping_initializes_uid_index_on_empty_store(tmp_path):
    """Real ``gateway.run._housekeeping_deferred_fts_retry()`` still initializes an empty store once."""
    home = tmp_path / "profile-empty"
    db_path = _seed_empty_unindexed_store(home)

    store = open_persistence(profile_scope(home=home), eager=True)
    try:
        holder = _holder_of(store)
        # Schema open runs create_uid_index_if_empty on an empty DB; drop it on the live handle to
        # exercise the deferred housekeeping initialization path directly.
        holder._execute_write(lambda c: c.execute(f"DROP INDEX IF EXISTS {uid_projection.UID_INDEX}"))
        assert not uid_projection.has_uid_index(holder._conn)

        gateway_run._housekeeping_deferred_fts_retry()
        assert uid_projection.has_uid_index(holder._conn)

        # Second tick is a pure read no-op (zero _execute_write calls).
        write_calls = 0
        orig_execute_write = holder._execute_write

        def count_writes(fn, *args, **kwargs):
            nonlocal write_calls
            write_calls += 1
            return orig_execute_write(fn, *args, **kwargs)

        holder._execute_write = count_writes
        gateway_run._housekeeping_deferred_fts_retry()
        assert write_calls == 0
    finally:
        store.close()
    assert _has_uid_index_on_disk(db_path)


def test_ensure_uid_index_rechecks_inside_write_txn_on_first_append_race(tmp_path):
    """If a foreground append commits between pre-check and write-lock acquisition, ``ensure_uid_index``
    rechecks inside ``BEGIN IMMEDIATE`` and aborts DDL without indexing live history."""
    home = tmp_path / "profile-race"
    db_path = _seed_empty_unindexed_store(home)

    store = open_persistence(profile_scope(home=home), eager=True)
    try:
        holder = _holder_of(store)
        holder._execute_write(lambda c: c.execute(f"DROP INDEX IF EXISTS {uid_projection.UID_INDEX}"))
        assert not uid_projection.has_uid_index(holder._conn)
        store.sessions.create(NewSession("race-s1", "cli", model="test-model"))
        ddl_seen: list[str] = []
        holder._conn.set_trace_callback(
            lambda sql: ddl_seen.append(sql) if "CREATE INDEX" in sql.upper() else None
        )

        orig_execute_write = holder._execute_write
        raced = False

        def race_before_ddl(fn, *args, **kwargs):
            nonlocal raced
            if not raced and getattr(fn, "__name__", "") == "create":
                raced = True
                # Foreground append wins the race before ensure_uid_index acquires the write txn.
                store.messages.append(
                    "race-s1",
                    NewMessage(role="user", content="first foreground msg", timestamp=EPOCH + 1, message_uid="u-first"),
                )
            return orig_execute_write(fn, *args, **kwargs)

        holder._execute_write = race_before_ddl
        assert uid_projection.ensure_uid_index(holder) is False
        assert raced is True
        assert not ddl_seen
        assert not uid_projection.has_uid_index(holder._conn)
        assert get_messages(holder, "race-s1")[0]["content"] == "first foreground msg"
    finally:
        store.close()
    assert not _has_uid_index_on_disk(db_path)


def test_gateway_housekeeping_preserves_deferred_fts_recovery_without_uid_ddl(tmp_path, monkeypatch):
    """Existing stale-FTS recovery still completes via ``_housekeeping_deferred_fts_retry()`` on a
    populated unindexed legacy store, while keeping ``idx_messages_session_any_uid`` off the writer."""
    home = tmp_path / "profile-fts"
    db_path = _seed_legacy_unindexed_store(home, rows=8)
    monkeypatch.setattr(StoreHolder, "_foreign_state_db_holders", lambda self: [])

    store = open_persistence(profile_scope(home=home), eager=True)
    try:
        # Corrupt FTS shadow data so the next foreground append marks FTS stale (same pattern as test_search.py).
        with contextlib.closing(sqlite3.connect(db_path)) as raw:
            raw.execute("UPDATE messages_fts_data SET block = X'DEADBEEFDEADBEEFDEADBEEFDEADBEEF'")
            raw.commit()
        needle_id = store.messages.append(
            "legacy-s1",
            NewMessage(role="user", content="unique_fts_recovery_needle", timestamp=EPOCH + 500, message_uid="uid-fts"),
        )
        assert _holder_of(store)._fts_stale is True

        gateway_run._housekeeping_deferred_fts_retry()

        assert _holder_of(store)._fts_stale is False
        hits = {hit.message_id for hit in store.search.search_messages("unique_fts_recovery_needle", limit=10)}
        assert hits == {needle_id}
        assert not uid_projection.has_uid_index(_holder_of(store)._conn)
    finally:
        store.close()
    assert not _has_uid_index_on_disk(db_path)


# ── Display semantics parity (grouped fallback vs indexed/ungrouped) ─────────


def _snapshot_display_surfaces(db_path: Path, session_ids: list[str]) -> dict:
    db = StoreHolder(db_path, read_only=True)
    try:
        snapshot: dict = {"has_uid_index": uid_projection.has_uid_index(db._conn), "sessions": {}}
        for sid in session_ids:
            rows, has_more, _cursor = get_messages_page(db, sid, include_compacted=True, latest=True, limit=50)
            page = [(r["id"], r["timestamp"], r["content"], r["message_uid"]) for r in rows]
            count = display_message_count(db, sid)
            timeline = [(e["row_id"], e["timestamp"]) for e in get_session_timeline(db, sid)["entries"]]
            fts_hits = [(h["id"], h["timestamp"]) for h in search_messages(db, "Needle", session_ids=[sid])]
            like_hits = [
                (h["id"], h["timestamp"])
                for h in _search_messages_like_fallback(
                    db,
                    "Needle",
                    limit=50,
                    offset=0,
                    sort="newest",
                    session_ids=[sid],
                    include_inactive=False,
                    source_filter=None,
                    exclude_sources=None,
                    role_filter=None,
                )
            ]
            snapshot["sessions"][sid] = {
                "page": page,
                "has_more": has_more,
                "count": count,
                "timeline": timeline,
                "fts_hits": fts_hits,
                "like_hits": like_hits,
            }
        return snapshot
    finally:
        db.close()


def test_grouped_fallback_and_indexed_display_semantics_match_across_drained_build(tmp_path):
    """Before and after ``build_uid_index()``, transcript pages, display counts, timelines, and search
    (FTS + LIKE fallback) return identical rows and carried earliest timestamps."""
    home = tmp_path / "profile-parity"
    home.mkdir(parents=True)
    db_path = home / "state.db"

    store = open_persistence(profile_scope(home=home), eager=True)
    try:
        holder = _holder_of(store)
        # Session 1: compaction carry (archived copy at t+10, live copy at t+40 same uid) + archived-only + null uid.
        store.sessions.create(NewSession("s-carry", "cli", model="test-model"))
        first_id = store.messages.append(
            "s-carry", NewMessage(role="user", content="Needle prompt", timestamp=EPOCH + 10, message_uid="u-carry")
        )
        holder._execute_write(lambda c: c.execute("UPDATE messages SET active = 0, compacted = 1 WHERE id = ?", (first_id,)))
        store.messages.append(
            "s-carry", NewMessage(role="assistant", content="Needle middle", timestamp=EPOCH + 20, message_uid="u-mid")
        )
        store.messages.append(
            "s-carry", NewMessage(role="user", content="Needle prompt", timestamp=EPOCH + 40, message_uid="u-carry")
        )
        arch_1 = store.messages.append(
            "s-carry", NewMessage(role="assistant", content="Needle archived v1", timestamp=EPOCH + 50, message_uid="u-arch")
        )
        arch_2 = store.messages.append(
            "s-carry", NewMessage(role="assistant", content="Needle archived v2", timestamp=EPOCH + 60, message_uid="u-arch")
        )
        holder._execute_write(
            lambda c: c.execute("UPDATE messages SET active = 0, compacted = 1 WHERE id IN (?, ?)", (arch_1, arch_2))
        )
        null_id = store.messages.append(
            "s-carry", NewMessage(role="user", content="Needle legacy null uid", timestamp=EPOCH + 70, message_uid="tmp")
        )
        holder._execute_write(lambda c: c.execute("UPDATE messages SET message_uid = NULL WHERE id = ?", (null_id,)))

        # Session 2: writer-bug duplicate live rows for the same uid stay both visible.
        store.sessions.create(NewSession("s-two-live", "cli", model="test-model"))
        store.messages.append(
            "s-two-live", NewMessage(role="user", content="Needle live 1", timestamp=EPOCH + 100, message_uid="u-dup")
        )
        store.messages.append(
            "s-two-live", NewMessage(role="user", content="Needle live 2", timestamp=EPOCH + 110, message_uid="u-dup")
        )
    finally:
        store.close()

    _drop_uid_index_offline(db_path)
    before = _snapshot_display_surfaces(db_path, ["s-carry", "s-two-live"])
    assert before["has_uid_index"] is False

    admin = SQLiteStoreAdmin(db_path, read_only=False)
    result = admin.build_uid_index()
    assert result == {
        "ok": True,
        "built": True,
        "already_present": False,
        "index": uid_projection.UID_INDEX,
    }

    after = _snapshot_display_surfaces(db_path, ["s-carry", "s-two-live"])
    assert after["has_uid_index"] is True
    assert after["sessions"] == before["sessions"]

    # Confirm SQLite's query planner actually uses the new partial index when reading grouped UIDs.
    with contextlib.closing(sqlite3.connect(db_path)) as conn:
        plan = " ".join(
            str(r[-1])
            for r in conn.execute(
                "EXPLAIN QUERY PLAN SELECT id FROM messages "
                "WHERE session_id = 's-carry' AND message_uid = 'u-carry' AND message_uid IS NOT NULL"
            ).fetchall()
        )
    assert uid_projection.UID_INDEX in plan, plan


# ── Drained maintenance route: guards, rollback/failure, CLI & foreground write check ──


def test_build_uid_index_refuses_live_foreign_process_holder_even_with_force(tmp_path):
    """A real foreign subprocess holding ``state.db`` open causes ``build_uid_index`` to refuse with
    ``StoreContention`` under both ``force=False`` and ``force=True``."""
    home = tmp_path / "profile-foreign"
    db_path = _seed_legacy_unindexed_store(home, rows=10)

    ready_script = (
        "import sqlite3, sys; "
        "conn = sqlite3.connect(sys.argv[1]); "
        "conn.execute('SELECT COUNT(*) FROM messages').fetchone(); "
        "print('READY', flush=True); "
        "sys.stdin.readline(); "
        "conn.close()"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", ready_script, str(db_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None and proc.stdout.readline().strip() == "READY"
        admin = SQLiteStoreAdmin(db_path, read_only=False)
        for force in (False, True):
            with pytest.raises(StoreContention, match="live holders still have it open"):
                admin.build_uid_index(force=force)
        assert not _has_uid_index_on_disk(db_path)
    finally:
        if proc.stdin is not None:
            proc.stdin.write("\n")
            proc.stdin.flush()
        proc.wait(timeout=10)


def test_build_uid_index_force_waives_only_incomplete_scan_never_confirmed_holder(tmp_path, monkeypatch):
    home = tmp_path / "profile-scan-fail"
    db_path = _seed_legacy_unindexed_store(home, rows=6)
    admin = SQLiteStoreAdmin(db_path, read_only=False)

    monkeypatch.setattr(maintenance_mod, "foreign_state_db_holders", lambda _p: [(-1, "open-file scan failed: EPERM")])
    with pytest.raises(StoreContention, match="--force"):
        admin.build_uid_index(force=False)
    assert not _has_uid_index_on_disk(db_path)

    res = admin.build_uid_index(force=True)
    assert res == {"ok": True, "built": True, "already_present": False, "index": uid_projection.UID_INDEX}
    assert _has_uid_index_on_disk(db_path)


def test_build_uid_index_refuses_in_process_live_store_and_tracked_connections(tmp_path):
    home = tmp_path / "profile-inproc"
    db_path = _seed_legacy_unindexed_store(home, rows=6)
    admin = SQLiteStoreAdmin(db_path, read_only=False)

    # 1. Live registry-managed SQLiteStore in this process.
    store = open_persistence(profile_scope(home=home), eager=True)
    try:
        with pytest.raises(StoreContention, match="live holders still have it open"):
            admin.build_uid_index(force=True)
    finally:
        store.close()

    # 2. Standalone tracked read connection in this process (not in _registry).
    raw_tracked = connect_tracked(str(db_path), tracking_path=db_path)
    try:
        with pytest.raises(StoreContention, match="live holders still have it open"):
            admin.build_uid_index(force=True)
    finally:
        raw_tracked.close()

    assert not _has_uid_index_on_disk(db_path)


def test_build_uid_index_refuses_racing_opener_at_exclusive_guard(tmp_path, monkeypatch):
    """If an opener grabs a write lock between the holder scan and exclusive acquisition,
    ``build_uid_index`` fails closed immediately with ``StoreContention``."""
    home = tmp_path / "profile-race-opener"
    db_path = _seed_legacy_unindexed_store(home, rows=6)
    admin = SQLiteStoreAdmin(db_path, read_only=False)

    # Bypass in-process tracking with raw sqlite3.connect to simulate an external opener racing the guard.
    racer = sqlite3.connect(db_path, isolation_level=None)
    try:
        racer.execute("BEGIN IMMEDIATE")
        racer.execute("INSERT INTO state_meta(key, value) VALUES ('race_probe', '1')")
        monkeypatch.setattr(maintenance_mod, "foreign_state_db_holders", lambda _p: [])
        with pytest.raises(StoreContention, match="could not acquire exclusive ownership"):
            admin.build_uid_index()
        assert not _has_uid_index_on_disk(db_path)
    finally:
        racer.execute("ROLLBACK")
        racer.close()


def test_build_uid_index_rollback_on_ddl_failure_and_truthful_verification_failure(tmp_path, monkeypatch):
    """A failure during ``CREATE INDEX`` rolls back cleanly (index absent, rows preserved, store usable);
    a failed post-commit verification raises ``PermanentStoreError`` instead of claiming success."""
    home = tmp_path / "profile-rollback"
    db_path = _seed_legacy_unindexed_store(home, rows=12)
    admin = SQLiteStoreAdmin(db_path, read_only=False)

    # 1. Inject a mid-DDL SQLite interruption via progress handler on the exclusive guard connection.
    orig_guard = maintenance_mod._exclusive_existing_rw_guard
    armed = {"hit": False}

    @contextlib.contextmanager
    def interrupting_guard(path):
        with orig_guard(path) as (conn, err):
            if conn is not None:
                def on_trace(sql: str) -> None:
                    if "CREATE INDEX" in sql.upper():
                        armed["hit"] = True
                        conn.set_progress_handler(lambda: 1, 1)

                conn.set_trace_callback(on_trace)
            try:
                yield conn, err
            finally:
                if conn is not None:
                    conn.set_progress_handler(None, 0)
                    conn.set_trace_callback(None)

    monkeypatch.setattr(maintenance_mod, "_exclusive_existing_rw_guard", interrupting_guard)
    with pytest.raises(PersistenceError):
        admin.build_uid_index()
    assert armed["hit"] is True, "interruption trace must fire on CREATE INDEX"
    assert not _has_uid_index_on_disk(db_path)

    # All original rows survived intact and no lock was leaked.
    with contextlib.closing(sqlite3.connect(db_path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 12

    # 2. Restore normal guard, inject post-commit verification mismatch -> must fail truthfully.
    monkeypatch.setattr(maintenance_mod, "_exclusive_existing_rw_guard", orig_guard)
    verify_calls = {"n": 0}

    def fail_final_verify(_conn):
        verify_calls["n"] += 1
        return False

    monkeypatch.setattr(maintenance_mod, "has_uid_index", fail_final_verify)
    with pytest.raises(PermanentStoreError, match="was not visible"):
        admin.build_uid_index()
    assert verify_calls["n"] == 1


def test_incompatible_same_named_index_keeps_fallback_and_refuses_drained_build(tmp_path):
    """A same-named index with a narrower predicate (``WHERE active = 1``) must NOT satisfy
    ``has_uid_index``, must NOT crash ``_groups_of`` ``INDEXED BY``, and must be refused by
    ``build_uid_index`` rather than reported as ``already_present``."""
    home = tmp_path / "profile-incompatible"
    db_path = _seed_legacy_unindexed_store(home, rows=6)

    with contextlib.closing(sqlite3.connect(db_path)) as conn:
        conn.execute(
            f"CREATE INDEX {uid_projection.UID_INDEX} ON messages(session_id, message_uid) WHERE active = 1"
        )
        conn.commit()
        assert uid_projection.uid_index_state(conn) == "incompatible"
        assert uid_projection.has_uid_index(conn) is False

    # Grouped fallback read succeeds without hitting SQLite "cannot use index" error.
    snap = _snapshot_display_surfaces(db_path, ["legacy-s1"])
    assert snap["has_uid_index"] is False
    assert snap["sessions"]["legacy-s1"]["count"] == 6

    # Drained maintenance refuses rather than falsely reporting already_present.
    with pytest.raises(PermanentStoreError, match="incompatible"):
        SQLiteStoreAdmin(db_path, read_only=False).build_uid_index()


def test_create_uid_index_if_empty_is_atomic_in_autocommit_and_preserves_caller_transaction(tmp_path):
    """Startup ``create_uid_index_if_empty`` wraps autocommit check+DDL in ``BEGIN IMMEDIATE`` (preventing
    populated-store indexing on concurrent insert) and never commits a caller-owned transaction."""
    db_path = tmp_path / "startup-race.db"
    with contextlib.closing(sqlite3.connect(db_path, isolation_level=None)) as conn:
        conn.execute("CREATE TABLE messages (id INTEGER PRIMARY KEY, session_id TEXT, message_uid TEXT)")
        # 1. Caller-owned transaction must remain open (not committed by create_uid_index_if_empty).
        conn.execute("BEGIN IMMEDIATE")
        uid_projection.create_uid_index_if_empty(conn.cursor())
        assert conn.in_transaction is True
        assert uid_projection.has_uid_index(conn) is True
        conn.execute("ROLLBACK")
        assert uid_projection.has_uid_index(conn) is False

        # 2. Autocommit mode runs atomically: if a row already exists, skips DDL cleanly.
        conn.execute("INSERT INTO messages(session_id, message_uid) VALUES ('s1', 'u1')")
        uid_projection.create_uid_index_if_empty(conn.cursor())
        assert conn.in_transaction is False
        assert uid_projection.has_uid_index(conn) is False


def test_build_uid_index_refuses_quarantined_and_replaced_stores_and_supports_delete_mode(tmp_path, monkeypatch):
    # 1. Latched structural corruption quarantine is refused before opening the file.
    home_q = tmp_path / "profile-quarantined"
    db_q = _seed_legacy_unindexed_store(home_q, rows=4)
    mark_storage_corrupt(db_q, "injected structural damage")
    try:
        with pytest.raises(StoreQuarantined, match="quarantined store"):
            SQLiteStoreAdmin(db_q, read_only=False).build_uid_index()
        assert not _has_uid_index_on_disk(db_q)
    finally:
        reset_storage_state(db_q)

    # 2. Replaced / retargeted target inode between scan and exclusive open raises StoreReplaced.
    home_r = tmp_path / "profile-replaced"
    db_r = _seed_legacy_unindexed_store(home_r, rows=4)
    other = tmp_path / "other.db"
    other.write_bytes(db_r.read_bytes())
    orig_guard = maintenance_mod._exclusive_existing_rw_guard

    @contextlib.contextmanager
    def swap_on_open(path):
        with orig_guard(path) as (conn, err):
            other.replace(db_r)
            yield conn, err

    monkeypatch.setattr(maintenance_mod, "_exclusive_existing_rw_guard", swap_on_open)
    with pytest.raises(StoreReplaced, match="replaced or retargeted"):
        SQLiteStoreAdmin(db_r, read_only=False).build_uid_index()
    monkeypatch.setattr(maintenance_mod, "_exclusive_existing_rw_guard", orig_guard)

    # 3. DELETE-mode store builds cleanly and accepts immediate foreground writes.
    home_d = tmp_path / "profile-delete-mode"
    db_d = _seed_legacy_unindexed_store(home_d, rows=8)
    assert SQLiteStoreAdmin(db_d, read_only=False).set_journal_mode("delete", force=True) == ("wal", "delete")
    res = SQLiteStoreAdmin(db_d, read_only=False).build_uid_index()
    assert res == {"ok": True, "built": True, "already_present": False, "index": uid_projection.UID_INDEX}
    assert _has_uid_index_on_disk(db_d)
    store = open_persistence(profile_scope(home=home_d), eager=True)
    try:
        store.messages.append(
            "legacy-s1",
            NewMessage(role="user", content="delete-mode foreground write", timestamp=EPOCH + 5000, message_uid="dm-1"),
        )
    finally:
        store.close()


def test_build_uid_index_refuses_readonly_missing_and_invalid_schema(tmp_path):
    missing = tmp_path / "does-not-exist.db"
    with pytest.raises(PermanentStoreError, match="No database"):
        SQLiteStoreAdmin(missing, read_only=False).build_uid_index()

    home = tmp_path / "profile-ro"
    db_path = _seed_legacy_unindexed_store(home, rows=2)
    with pytest.raises(PermanentStoreError, match="writable store admin"):
        SQLiteStoreAdmin(db_path, read_only=True).build_uid_index()

    no_messages = tmp_path / "no-messages.db"
    with contextlib.closing(sqlite3.connect(no_messages)) as conn:
        conn.execute("CREATE TABLE other (id INTEGER PRIMARY KEY)")
        conn.commit()
    with pytest.raises(PermanentStoreError, match="table 'messages' does not exist"):
        SQLiteStoreAdmin(no_messages, read_only=False).build_uid_index()

    missing_col = tmp_path / "missing-col.db"
    with contextlib.closing(sqlite3.connect(missing_col)) as conn:
        conn.execute("CREATE TABLE messages (id INTEGER PRIMARY KEY, session_id TEXT)")
        conn.commit()
    with pytest.raises(PermanentStoreError, match="missing required column"):
        SQLiteStoreAdmin(missing_col, read_only=False).build_uid_index()


def test_build_uid_index_cli_idempotent_tracked_and_foreground_write_verified(tmp_path, monkeypatch, capsys):
    """End-to-end drained CLI route via ``cmd_sessions`` (``_PRE_DB_HANDLERS``), tracking verification,
    idempotent re-run, and actual foreground write check after maintenance."""
    home = tmp_path / "profile-cli"
    db_path = _seed_legacy_unindexed_store(home, rows=20)

    # Confirm parser accepts `sessions build-uid-index --db PATH --force`.
    root = argparse.ArgumentParser()
    subs = root.add_subparsers(dest="command")
    build_sessions_parser(subs, cmd_sessions=cmd_sessions)
    parsed = root.parse_args(["sessions", "build-uid-index", "--db", str(db_path), "--force"])
    assert parsed.sessions_action == "build-uid-index"
    assert parsed.db == str(db_path)
    assert parsed.force is True

    # Track SQLite opens to verify build_uid_index uses tracked connections.
    tracked_paths: list[str] = []
    from hermes_cli import sqlite_safe_read

    orig_connect = sqlite_safe_read.connect_tracked

    def spy_connect(*args, **kwargs):
        tp = kwargs.get("tracking_path") or (args[0] if args else "")
        tracked_paths.append(tracked_db_key(tp))
        return orig_connect(*args, **kwargs)

    monkeypatch.setattr(sqlite_safe_read, "connect_tracked", spy_connect)

    # 1. Run via top-level `cmd_sessions` (proves `_PRE_DB_HANDLERS` does not pre-open SessionDB).
    rc = cmd_sessions(SimpleNamespace(sessions_action="build-uid-index", db=str(db_path), force=False))
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "built idx_messages_session_any_uid (verified)" in out
    assert _has_uid_index_on_disk(db_path)
    # Both the exclusive-guard write connection and the post-commit read-only verify connection are tracked.
    assert tracked_paths.count(tracked_db_key(db_path)) >= 2

    # 2. Re-run is truthfully idempotent.
    rc2 = cmd_build_uid_index(SimpleNamespace(db=str(db_path), force=False))
    out2 = capsys.readouterr().out
    assert rc2 == 0, out2
    assert "already present" in out2

    # 3. Actual foreground-write check after drained maintenance: open live store and commit real writes.
    store = open_persistence(profile_scope(home=home), eager=True)
    try:
        store.sessions.create(NewSession("post-maint-s1", "cli", model="test-model"))
        new_id = store.messages.append(
            "post-maint-s1",
            NewMessage(role="user", content="post maintenance foreground write", timestamp=EPOCH + 9999, message_uid="pm-1"),
        )
        store.state_meta.set("post_maint_check", "ok")
        assert store.state_meta.get("post_maint_check") == "ok"
        assert {h.message_id for h in store.search.search_messages("post maintenance foreground", limit=10)} == {new_id}
        assert uid_projection.has_uid_index(_holder_of(store)._conn)
        # Subsequent housekeeping tick stays a zero-DDL no-op.
        gateway_run._housekeeping_deferred_fts_retry()
    finally:
        store.close()

    # 4. CLI failure exit code on missing DB.
    rc_missing = cmd_build_uid_index(SimpleNamespace(db=str(tmp_path / "nope.db"), force=False))
    assert rc_missing == 1
    assert "No database" in capsys.readouterr().out

    # 5. Open store admin directly confirms StoreAdmin protocol satisfaction.
    opened_admin = open_store_admin(db_path, read_only=False)
    assert isinstance(opened_admin, StoreAdmin)
    assert isinstance(opened_admin, SQLiteStoreAdmin)
