"""Tests for async off-mutex periodic WAL checkpoint and FTS merge on StoreHolder."""
from __future__ import annotations

import gc
import threading
import time
import weakref

import pytest

from persistence.sqlite import _schema
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.messages import append_message
from persistence.sqlite.conversation._store.sessions import create_session


@pytest.fixture
def db(tmp_path):
    holder = StoreHolder(tmp_path / "state.db")
    yield holder
    try:
        holder.close()
    except Exception:
        pass


def test_periodic_checkpoint_and_fts_merge_run_off_foreground_writer_thread(db, monkeypatch):
    """Foreground _execute_write returns immediately without waiting for checkpoint or FTS merge,
    and both execute on the dedicated background maintenance thread."""
    main_tid = threading.get_ident()
    ckpt_entered = threading.Event()
    ckpt_release = threading.Event()
    merge_entered = threading.Event()
    merge_release = threading.Event()
    ckpt_threads = []
    merge_threads = []
    real_ckpt = db._try_wal_checkpoint

    def blocking_ckpt():
        ckpt_threads.append((threading.get_ident(), threading.current_thread().name))
        ckpt_entered.set()
        ckpt_release.wait(timeout=5.0)
        real_ckpt()

    def blocking_merge(holder, *, max_pages):
        merge_threads.append((threading.get_ident(), threading.current_thread().name, max_pages))
        merge_entered.set()
        merge_release.wait(timeout=5.0)
        return 0

    monkeypatch.setattr(db, "_CHECKPOINT_EVERY_N_WRITES", 2)
    monkeypatch.setattr(db, "_FTS_MERGE_EVERY_N_WRITES", 2)
    monkeypatch.setattr(db, "_try_wal_checkpoint", blocking_ckpt)
    monkeypatch.setattr(_schema, "_merge_fts_incrementally", blocking_merge)

    create_session(db, "s1", "cli")  # write #1
    t0 = time.monotonic()
    append_message(db, "s1", "user", "trigger-async")  # write #2 -> triggers both
    elapsed = time.monotonic() - t0

    try:
        # Foreground commit returned immediately instead of waiting on blocking_ckpt/blocking_merge.
        assert elapsed < 1.0
        assert ckpt_entered.wait(timeout=3.0)
        assert ckpt_threads[0][0] != main_tid
        assert ckpt_threads[0][1] == "session-db-maintenance"
        ckpt_release.set()

        assert merge_entered.wait(timeout=3.0)
        assert merge_threads[0][0] != main_tid
        assert merge_threads[0][1] == "session-db-maintenance"
        assert merge_threads[0][2] == db._FTS_MERGE_MAX_PAGES_PER_INDEX
        merge_release.set()

        assert db.flush_maintenance(timeout=5.0) is True
    finally:
        ckpt_release.set()
        merge_release.set()


def test_burst_writes_coalesce_periodic_checkpoint_triggers(db, monkeypatch):
    """Duplicate checkpoint triggers arriving while one is in-flight coalesce into one follow-up pass."""
    first_entered = threading.Event()
    release_first = threading.Event()
    calls = []

    def counting_ckpt():
        calls.append(1)
        if len(calls) == 1:
            first_entered.set()
            release_first.wait(timeout=5.0)

    monkeypatch.setattr(db, "_CHECKPOINT_EVERY_N_WRITES", 2)
    monkeypatch.setattr(db, "_FTS_MERGE_EVERY_N_WRITES", 10_000)
    monkeypatch.setattr(db, "_try_wal_checkpoint", counting_ckpt)

    create_session(db, "s-burst", "cli")  # write 1
    append_message(db, "s-burst", "user", "w2")  # write 2 -> starts pass #1
    assert first_entered.wait(timeout=3.0)

    # Fire 10 more writes (5 additional checkpoint multiples) while pass #1 is blocked.
    for i in range(10):
        append_message(db, "s-burst", "user", f"burst-{i}")

    release_first.set()
    assert db.flush_maintenance(timeout=5.0) is True
    # Pass #1 + 1 coalesced follow-up pass (not 6 passes).
    assert len(calls) == 2


def test_close_waits_for_inflight_maintenance_and_stops_cleanly(tmp_path, monkeypatch):
    """close() waits for an in-flight background checkpoint before closing _conn and retires the thread."""
    holder = StoreHolder(tmp_path / "close_test.db")
    ckpt_entered = threading.Event()
    release_ckpt = threading.Event()
    ckpt_finished = threading.Event()
    conn_seen_during_ckpt = []

    def slow_ckpt():
        ckpt_entered.set()
        release_ckpt.wait(timeout=5.0)
        conn_seen_during_ckpt.append(holder._conn is not None)
        ckpt_finished.set()

    monkeypatch.setattr(holder, "_CHECKPOINT_EVERY_N_WRITES", 1)
    monkeypatch.setattr(holder, "_FTS_MERGE_EVERY_N_WRITES", 10_000)
    monkeypatch.setattr(holder, "_try_wal_checkpoint", slow_ckpt)

    create_session(holder, "s-close", "cli")
    assert ckpt_entered.wait(timeout=3.0)
    worker = holder._maintenance_thread
    assert worker is not None and worker.is_alive()

    close_done = threading.Event()

    def do_close():
        holder.close()
        close_done.set()

    closer = threading.Thread(target=do_close, daemon=True)
    closer.start()
    time.sleep(0.05)
    # close() must wait for the in-flight checkpoint instead of yanking _conn underneath it.
    assert not close_done.is_set()

    release_ckpt.set()
    assert close_done.wait(timeout=5.0)
    assert ckpt_finished.is_set()
    assert conn_seen_during_ckpt == [True]
    assert holder._conn is None
    assert not worker.is_alive()


def test_abandoned_holder_is_garbage_collected_despite_maintenance_worker(tmp_path, monkeypatch):
    """The maintenance worker holds only a weakref to StoreHolder so an abandoned holder is collectible."""
    monkeypatch.setattr(StoreHolder, "_CHECKPOINT_EVERY_N_WRITES", 1)
    monkeypatch.setattr(StoreHolder, "_FTS_MERGE_EVERY_N_WRITES", 10_000)

    holder = StoreHolder(tmp_path / "gc_test.db")
    create_session(holder, "s-gc", "cli")
    assert holder.flush_maintenance(timeout=5.0) is True
    worker = holder._maintenance_thread
    assert worker is not None

    ref = weakref.ref(holder)
    del holder
    # Wait up to ~2.5s for the worker's <=1.0s cond.wait slice + GC to collect the holder.
    deadline = time.monotonic() + 3.0
    while ref() is not None and time.monotonic() < deadline:
        gc.collect()
        time.sleep(0.05)

    assert ref() is None
    worker.join(timeout=3.0)
    assert not worker.is_alive()


def test_dropping_last_holder_ref_during_maintenance_pass_completes_close_without_deadlock(
    tmp_path, monkeypatch
):
    """Dropping the last external reference to StoreHolder while its maintenance worker is in the
    middle of a pass runs __del__ -> close() on the worker thread without deadlocking on state.cond
    or aborting on a self-join, finishing full WAL settlement and connection close."""
    from hermes_cli.sqlite_safe_read import has_live_connection

    db_path = tmp_path / "finalizer_race.db"
    pass_entered = threading.Event()
    release_pass = threading.Event()
    close_finished = threading.Event()
    close_threads = []

    orig_ckpt = StoreHolder._try_wal_checkpoint
    orig_close = StoreHolder.close

    def slow_ckpt(self):
        if self.db_path == db_path:
            pass_entered.set()
            release_pass.wait(timeout=5.0)
        return orig_ckpt(self)

    def tracked_close(self):
        try:
            return orig_close(self)
        finally:
            if self.db_path == db_path:
                close_threads.append(threading.current_thread().name)
                close_finished.set()

    # Patch on the class so monkeypatch does not retain a strong reference to the holder instance.
    monkeypatch.setattr(StoreHolder, "_CHECKPOINT_EVERY_N_WRITES", 1)
    monkeypatch.setattr(StoreHolder, "_FTS_MERGE_EVERY_N_WRITES", 10_000)
    monkeypatch.setattr(StoreHolder, "_try_wal_checkpoint", slow_ckpt)
    monkeypatch.setattr(StoreHolder, "close", tracked_close)

    holder = StoreHolder(db_path)
    create_session(holder, "s-fin", "cli")
    assert pass_entered.wait(timeout=3.0)
    worker = holder._maintenance_thread
    assert worker is not None and worker.is_alive()

    ref = weakref.ref(holder)
    # Drop the only external reference while the worker holds the sole remaining strong reference.
    del holder
    gc.collect()
    assert ref() is not None  # worker still holds its local ref during slow_ckpt

    release_pass.set()
    assert close_finished.wait(timeout=5.0), "finalizer deadlocked instead of completing close()"
    worker.join(timeout=5.0)
    assert not worker.is_alive()
    assert ref() is None
    assert close_threads == ["session-db-maintenance"]
    assert has_live_connection(db_path) is False


def test_live_quarantine_replaced_db_and_lost_wal_block_queued_maintenance(tmp_path, monkeypatch):
    """Queued background checkpoint and FTS merge must probe live health (external storage_corrupt,
    replaced DB file, and lost WAL generation) under the lock and abort cleanly without executing
    PRAGMA wal_checkpoint or FTS merge."""
    import os
    import sqlite3

    from persistence.sqlite._state.health import mark_storage_corrupt, reset_storage_state
    from tests.persistence_sqlite.core._wal_generation import pin_wal

    pin_wal(monkeypatch)

    # Case 1: External process-wide corruption reported by another handle.
    p1 = tmp_path / "ext_corrupt.db"
    h1 = StoreHolder(p1)
    try:
        create_session(h1, "s1", "cli")
        append_message(h1, "s1", "user", "hello")
        ckpt_opened = []
        monkeypatch.setattr(h1, "_open_checkpoint_conn", lambda: ckpt_opened.append(1))
        mark_storage_corrupt(p1, sqlite3.DatabaseError("database disk image is malformed"))
        h1._try_wal_checkpoint()
        assert ckpt_opened == []
        assert _schema._merge_fts_incrementally(h1, max_pages=10) == 0
    finally:
        reset_storage_state(p1)
        h1.close()

    # Case 2: DB file replaced on disk after commit (cached flags still False).
    p2 = tmp_path / "replaced.db"
    h2 = StoreHolder(p2)
    try:
        create_session(h2, "s2", "cli")
        append_message(h2, "s2", "user", "before replace")
        assert h2._db_replaced is False
        other = tmp_path / "replacement.db"
        sqlite3.connect(other).close()
        os.replace(other, p2)
        ckpt_opened = []
        monkeypatch.setattr(h2, "_open_checkpoint_conn", lambda: ckpt_opened.append(1))
        h2._try_wal_checkpoint()
        assert ckpt_opened == []
        assert h2._db_replaced is True
        assert _schema._merge_fts_incrementally(h2, max_pages=10) == 0
    finally:
        h2.close()

    # Case 3: WAL/SHM sidecars unlinked on disk after commit (cached flags still False).
    p3 = tmp_path / "lost_wal.db"
    h3 = StoreHolder(p3)
    try:
        create_session(h3, "s3", "cli")
        append_message(h3, "s3", "user", "before unlink")
        if h3._wal_active and (tmp_path / "lost_wal.db-wal").exists():
            assert h3._db_wal_generation_lost is False
            for suffix in ("-wal", "-shm"):
                sidecar = tmp_path / f"lost_wal.db{suffix}"
                if sidecar.exists():
                    os.unlink(sidecar)
            ckpt_opened = []
            monkeypatch.setattr(h3, "_open_checkpoint_conn", lambda: ckpt_opened.append(1))
            h3._try_wal_checkpoint()
            assert ckpt_opened == []
            assert h3._db_wal_generation_lost is True
            assert _schema._merge_fts_incrementally(h3, max_pages=10) == 0
    finally:
        h3.close()


def test_foreground_write_commits_immediately_while_background_checkpoint_is_blocked(
    tmp_path, monkeypatch
):
    """Background PASSIVE WAL checkpoint runs on a dedicated tracked connection WITHOUT holding
    StoreHolder._lock during checkpoint I/O, so a second foreground write commits immediately."""
    from tests.persistence_sqlite.core._wal_generation import pin_wal

    pin_wal(monkeypatch)
    db_path = tmp_path / "nonblocking_ckpt.db"
    holder = StoreHolder(db_path)
    try:
        if not holder._wal_active:
            pytest.skip("WAL mode unavailable on this filesystem")

        ckpt_entered = threading.Event()
        ckpt_release = threading.Event()
        ckpt_ran = []
        orig_open_ckpt = holder._open_checkpoint_conn

        class _BlockingCkptConn:
            def __init__(self, real):
                self._real = real

            def execute(self, sql, *args, **kwargs):
                if "wal_checkpoint" in sql.lower():
                    ckpt_ran.append(sql)
                    ckpt_entered.set()
                    ckpt_release.wait(timeout=5.0)
                return self._real.execute(sql, *args, **kwargs)

            def close(self):
                return self._real.close()

            def __getattr__(self, name):
                return getattr(self._real, name)

        monkeypatch.setattr(holder, "_CHECKPOINT_EVERY_N_WRITES", 2)
        monkeypatch.setattr(holder, "_FTS_MERGE_EVERY_N_WRITES", 10_000)
        monkeypatch.setattr(holder, "_open_checkpoint_conn", lambda: _BlockingCkptConn(orig_open_ckpt()))

        create_session(holder, "s-nb", "cli")  # write #1
        append_message(holder, "s-nb", "user", "trigger-ckpt")  # write #2 -> starts bg checkpoint
        assert ckpt_entered.wait(timeout=3.0)

        # While the background checkpoint is blocked inside PRAGMA wal_checkpoint(PASSIVE),
        # a foreground write MUST commit immediately without waiting on self._lock!
        t0 = time.monotonic()
        append_message(holder, "s-nb", "user", "concurrent-write")
        write_elapsed = time.monotonic() - t0
        assert write_elapsed < 1.0, f"foreground write blocked on background checkpoint ({write_elapsed:.2f}s)"
        assert ckpt_ran == ["PRAGMA wal_checkpoint(PASSIVE)"]

        ckpt_release.set()
        assert holder.flush_maintenance(timeout=5.0) is True
    finally:
        holder.close()


def test_reopen_after_close_resumes_periodic_checkpoint_and_fts_merge(tmp_path, monkeypatch):
    """After close() races a live caller and _reopen_after_close_locked() reopens the writer,
    periodic background checkpoint and FTS merge scheduling must resume normally."""
    holder = StoreHolder(tmp_path / "reopen_maint.db")
    ckpt_calls = []
    fts_calls = []
    orig_ckpt = holder._try_wal_checkpoint

    def counting_ckpt():
        ckpt_calls.append(1)
        return orig_ckpt()

    def counting_merge(h, *, max_pages):
        fts_calls.append(max_pages)
        return 0

    monkeypatch.setattr(holder, "_CHECKPOINT_EVERY_N_WRITES", 2)
    monkeypatch.setattr(holder, "_FTS_MERGE_EVERY_N_WRITES", 2)
    monkeypatch.setattr(holder, "_try_wal_checkpoint", counting_ckpt)
    monkeypatch.setattr(_schema, "_merge_fts_incrementally", counting_merge)

    try:
        create_session(holder, "s-reopen", "cli")  # write #1
        append_message(holder, "s-reopen", "user", "before-close")  # write #2 -> triggers both
        assert holder.flush_maintenance(timeout=5.0) is True
        assert len(ckpt_calls) == 1
        assert len(fts_calls) == 1

        holder.close()
        assert holder._maintenance_stop is True

        # Post-close writes trigger _reopen_after_close_locked(); maintenance must resume!
        append_message(holder, "s-reopen", "user", "after-reopen-1")  # write #3
        append_message(holder, "s-reopen", "user", "after-reopen-2")  # write #4 -> triggers both again
        assert holder._maintenance_stop is False
        assert holder.flush_maintenance(timeout=5.0) is True
        assert len(ckpt_calls) == 2
        assert len(fts_calls) == 2
    finally:
        holder.close()


def test_background_fts_merge_yields_when_foreground_writer_is_waiting(tmp_path, monkeypatch):
    """When a foreground writer is queued on self._lock (_writers_waiting > 0), background FTS
    merge yields and re-schedules itself rather than monopolizing the write lock."""
    holder = StoreHolder(tmp_path / "fts_yield.db")
    try:
        if not holder._fts_enabled:
            pytest.skip("FTS5 unavailable")
        create_session(holder, "s-yield", "cli")
        for i in range(6):
            append_message(holder, "s-yield", "user", f"segment text {i}")

        yield_calls = []
        orig_requeue = holder._requeue_fts_merge_on_yield

        def spy_requeue(state):
            yield_calls.append(1)
            # Release simulated waiting writer after observing the yield so the follow-up pass completes.
            holder._writers_waiting = 0
            orig_requeue(state)

        monkeypatch.setattr(holder, "_requeue_fts_merge_on_yield", spy_requeue)
        holder._writers_waiting = 1
        holder._schedule_maintenance(fts_merge=True)
        assert holder.flush_maintenance(timeout=5.0) is True
        assert len(yield_calls) >= 1
    finally:
        holder._writers_waiting = 0
        holder.close()


def test_close_skips_wal_checkpoint_when_another_holder_reported_corruption(tmp_path):
    """When another holder marks the DB path corrupt process-wide, holder.close() MUST run the
    live quarantine guard and skip PRAGMA wal_checkpoint(PASSIVE) (plus disable implicit close ckpt)."""
    import sqlite3

    from persistence.sqlite._state.health import mark_storage_corrupt, reset_storage_state

    db_path = tmp_path / "shared_corrupt.db"
    holder = StoreHolder(db_path)
    executed_sql: list[str] = []
    no_ckpt_flags: list[bool] = []
    real_conn = holder._conn

    class _SpyConn:
        def __init__(self, inner):
            self._inner = inner

        def execute(self, sql, *args, **kwargs):
            executed_sql.append(str(sql))
            return self._inner.execute(sql, *args, **kwargs)

        def setconfig(self, flag, value):
            if flag == getattr(sqlite3, "SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE", None):
                no_ckpt_flags.append(bool(value))
            return self._inner.setconfig(flag, value)

        def close(self):
            return self._inner.close()

        def __getattr__(self, name):
            return getattr(self._inner, name)

    try:
        create_session(holder, "s-corrupt-close", "cli")
        append_message(holder, "s-corrupt-close", "user", "hello")
        # This holder's own cached quarantine flags are still clean.
        assert holder._db_corrupt is False
        assert holder._quarantine_reason() is None

        # Another holder reports corruption for the same DB path process-wide.
        mark_storage_corrupt(db_path, sqlite3.DatabaseError("database disk image is malformed"))
        holder._conn = _SpyConn(real_conn)
        holder.close()

        assert not any("wal_checkpoint" in sql.lower() for sql in executed_sql), executed_sql
        if hasattr(sqlite3, "SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE"):
            assert no_ckpt_flags and no_ckpt_flags[-1] is True
    finally:
        reset_storage_state(db_path)
        if holder._conn is not None:
            holder.close()
