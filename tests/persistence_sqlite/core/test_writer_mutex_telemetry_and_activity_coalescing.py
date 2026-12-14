"""Regression tests for SQLite writer-mutex owner telemetry, coalesced activity touches & turn-lease atomicity."""
from __future__ import annotations

import logging
import threading
import time

from types import SimpleNamespace

import pytest

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._state import write as write_state
from persistence.sqlite._state.write import WriterMutexTimeout, track_writer_mutex
from persistence.sqlite.authority.coordination import SQLiteCoordinationRepository
from persistence.sqlite.conversation._store.sessions import (
    clear_session_activity_labels,
    create_session,
    discard_unadmitted_session,
    get_session,
    touch_session_activity,
)


@pytest.fixture()
def db(tmp_path):
    handle = StoreHolder(tmp_path / "state.db")
    create_session(handle, "s0", "test")
    yield handle
    handle.close()


def test_tracked_maintenance_mutex_holder_reports_owner_hold_and_wait_duration(db, caplog, monkeypatch):
    monkeypatch.setattr(write_state, "_owner_logged_at", {})
    held, release = threading.Event(), threading.Event()

    def hold_maintenance():
        with track_writer_mutex(db._lock, db=db, label="_maintenance:_optimize_fts"):
            held.set()
            release.wait(5.0)

    holder = threading.Thread(target=hold_maintenance, name="fts-maintenance-worker")
    holder.start()
    assert held.wait(5.0)
    time.sleep(0.05)
    try:
        with caplog.at_level(logging.WARNING, logger="hermes_state"), pytest.raises(WriterMutexTimeout):
            db._write_sql("UPDATE sessions SET title = ? WHERE id = ?", ("x", "s0"), patience_s=0.05)
    finally:
        release.set()
        holder.join(5.0)

    lines = [r.getMessage() for r in caplog.records if "in-process writer mutex unavailable" in r.getMessage()]
    assert len(lines) == 1, lines
    line = lines[0]
    assert "fts-maintenance-worker" in line
    assert "_maintenance:_optimize_fts" in line
    assert "held for" in line
    assert "waited" in line
    assert db._writer_owner is None
    assert db._last_writer_owner is not None


def test_recently_released_holder_is_named_instead_of_untracked(db, caplog, monkeypatch):
    monkeypatch.setattr(write_state, "_owner_logged_at", {})
    with track_writer_mutex(db._lock, db=db, label="_holder:_try_wal_checkpoint"):
        time.sleep(0.02)
    assert db._writer_owner is None

    with caplog.at_level(logging.WARNING, logger="hermes_state"):
        write_state._log_writer_owner(db, ("waiter", None), waited_s=0.5)

    lines = [r.getMessage() for r in caplog.records if "in-process writer mutex unavailable" in r.getMessage()]
    assert len(lines) == 1, lines
    assert "_holder:_try_wal_checkpoint" in lines[0]
    assert "held for" in lines[0]
    assert "released" in lines[0]
    assert "untracked holder" not in lines[0]


def test_touch_session_activity_skips_redundant_monotonic_writes(db, monkeypatch):
    write_calls = 0
    real_execute_write = db._execute_write

    def counting_write(fn, patience_s=None):
        nonlocal write_calls
        write_calls += 1
        return real_execute_write(fn, patience_s=patience_s)

    monkeypatch.setattr(db, "_execute_write", counting_write)

    touch_session_activity(db, "s0", 1_700_000_100.0, description="first")
    assert write_calls == 1
    # Older and equal timestamps are mathematically guaranteed 0-row no-ops: must skip SQLite completely.
    touch_session_activity(db, "s0", 1_700_000_050.0, description="older")
    touch_session_activity(db, "s0", 1_700_000_100.0, description="equal")
    assert write_calls == 1
    assert get_session(db, "s0")["last_activity_description"] == "first"

    # Strictly newer timestamp commits.
    touch_session_activity(db, "s0", 1_700_000_101.0, description="newer")
    assert write_calls == 2
    assert get_session(db, "s0")["last_activity_description"] == "newer"


def test_touch_session_activity_coalesces_concurrent_burst_into_fewer_transactions(db, monkeypatch):
    for i in range(1, 9):
        create_session(db, f"s{i}", "test")

    write_calls = 0
    real_execute_write = db._execute_write
    first_write_entered = threading.Event()
    release_first = threading.Event()

    def gated_write(fn, patience_s=None):
        nonlocal write_calls
        write_calls += 1
        if write_calls == 1:
            first_write_entered.set()
            release_first.wait(5.0)
        return real_execute_write(fn, patience_s=patience_s)

    monkeypatch.setattr(db, "_execute_write", gated_write)

    # Start leader write on s0 so subsequent concurrent touches coalesce into one follow-up batch.
    errors: list[BaseException] = []

    def run_leader():
        try:
            touch_session_activity(db, "s0", 1_700_000_200.0, description="leader")
        except BaseException as exc:
            errors.append(exc)

    t_leader = threading.Thread(target=run_leader)
    t_leader.start()
    assert first_write_entered.wait(5.0)

    # Launch 12 concurrent activity touches across 8 sessions (including older/newer races on s1).
    followers = []
    specs = [(f"s{i}", 1_700_000_300.0 + i, f"desc-{i}") for i in range(1, 9)]
    specs += [
        ("s1", 1_700_000_250.0, "stale-s1"),
        ("s1", 1_700_000_500.0, "winner-s1"),
        ("s2", 1_700_000_250.0, "stale-s2"),
        ("s2", 1_700_000_600.0, "winner-s2"),
    ]
    admitted = 0
    admitted_cond = threading.Condition()
    orig_wait = db._activity_coalesce_cond.wait

    def counting_wait(timeout=None):
        nonlocal admitted
        with admitted_cond:
            admitted += 1
            admitted_cond.notify_all()
        return orig_wait(timeout=timeout)

    monkeypatch.setattr(db._activity_coalesce_cond, "wait", counting_wait)

    def run_touch(sid, ts, desc):
        try:
            touch_session_activity(db, sid, ts, description=desc)
        except BaseException as exc:
            errors.append(exc)

    for sid, ts, desc in specs:
        t = threading.Thread(target=run_touch, args=(sid, ts, desc))
        t.start()
        followers.append(t)

    # Wait deterministically until ALL 12 followers have entered the pending coalesced wave.
    with admitted_cond:
        assert admitted_cond.wait_for(lambda: admitted == len(specs), timeout=5.0)

    release_first.set()
    t_leader.join(5.0)
    assert not t_leader.is_alive()
    for t in followers:
        t.join(5.0)
        assert not t.is_alive()

    assert errors == []
    # 13 total touches coalesced into just 2 SQLite write transactions (1 leader + 1 coalesced batch).
    assert write_calls == 2
    assert get_session(db, "s0")["last_activity_description"] == "leader"
    assert get_session(db, "s1")["last_activity_description"] == "winner-s1"
    assert get_session(db, "s2")["last_activity_description"] == "winner-s2"
    for i in range(3, 9):
        assert get_session(db, f"s{i}")["last_activity_description"] == f"desc-{i}"


def test_timed_out_follower_cannot_resurrect_stale_labels_after_clear(db, monkeypatch):
    create_session(db, "s1", "test")
    monkeypatch.setattr(db, "_ACTIVITY_WRITE_PATIENCE_S", 0.08)

    real_execute_write = db._execute_write
    leader_entered = threading.Event()
    release_leader = threading.Event()

    def slow_leader_write(fn, patience_s=None):
        if not leader_entered.is_set():
            leader_entered.set()
            release_leader.wait(5.0)
        return real_execute_write(fn, patience_s=patience_s)

    monkeypatch.setattr(db, "_execute_write", slow_leader_write)

    t_leader = threading.Thread(
        target=lambda: touch_session_activity(db, "s0", 1_700_000_100.0, description="leader"),
    )
    t_leader.start()
    assert leader_entered.wait(5.0)

    # Follower on s1 queues and times out while leader is blocked.
    with pytest.raises(WriterMutexTimeout):
        touch_session_activity(db, "s1", 1_700_000_200.0, description="compressing")

    # Turn ends and clears labels on s1 before leader finishes.
    clear_session_activity_labels(db, "s1")

    release_leader.set()
    t_leader.join(5.0)
    assert not t_leader.is_alive()

    # Stale timed-out "compressing" label MUST NOT resurrect after clear.
    row = get_session(db, "s1")
    assert row["last_activity_description"] in (None, "")


def test_rolled_back_activity_write_does_not_poison_watermark(db, monkeypatch):
    real_execute_write = db._execute_write
    fail_once = {"flag": True}

    def flaky_write(fn, patience_s=None):
        if fail_once["flag"]:
            fail_once["flag"] = False
            raise RuntimeError("simulated rollback after rowcount")
        return real_execute_write(fn, patience_s=patience_s)

    monkeypatch.setattr(db, "_execute_write", flaky_write)

    with pytest.raises(RuntimeError, match="simulated rollback"):
        touch_session_activity(db, "s0", 1_700_000_300.0, description="retry-me")

    # Retry at the EXACT same timestamp must NOT be skipped by a poisoned watermark.
    touch_session_activity(db, "s0", 1_700_000_300.0, description="retry-me")
    assert get_session(db, "s0")["last_activity_description"] == "retry-me"


def test_leader_returns_within_own_wave_under_sustained_producers(db, monkeypatch):
    for i in range(1, 5):
        create_session(db, f"p{i}", "test")
    monkeypatch.setattr(db, "_ACTIVITY_WRITE_PATIENCE_S", 0.5)

    real_execute_write = db._execute_write
    def slow_each_write(fn, patience_s=None):
        time.sleep(0.05)
        return real_execute_write(fn, patience_s=patience_s)

    monkeypatch.setattr(db, "_execute_write", slow_each_write)

    stop_producers = threading.Event()
    def producer(idx: int):
        ts = 1_700_001_000.0
        while not stop_producers.is_set():
            ts += 1.0
            try:
                touch_session_activity(db, f"p{idx}", ts, description=f"p{idx}")
            except WriterMutexTimeout:
                pass

    prods = [threading.Thread(target=producer, args=(i,), daemon=True) for i in range(1, 5)]
    for p in prods:
        p.start()
    try:
        t0 = time.monotonic()
        touch_session_activity(db, "s0", 1_700_002_000.0, description="bounded")
        elapsed = time.monotonic() - t0
        # Must finish in its own wave (~0.05-0.25s), never starved draining endless waves.
        assert elapsed < 0.45
    finally:
        stop_producers.set()
        for p in prods:
            p.join(2.0)


def test_discard_unadmitted_session_and_recreate_clears_watermark(db, tmp_path):
    create_session(db, "ephemeral", "test")
    touch_session_activity(db, "ephemeral", 1_700_005_000.0, description="old-incarnation")
    assert get_session(db, "ephemeral")["last_activity_description"] == "old-incarnation"

    discard_unadmitted_session(db, "ephemeral", media_root=str(tmp_path))
    create_session(db, "ephemeral", "test")
    # Earlier timestamp on brand-new incarnation MUST NOT be skipped by stale cache!
    touch_session_activity(db, "ephemeral", 1_700_004_000.0, description="new-incarnation")
    assert get_session(db, "ephemeral")["last_activity_description"] == "new-incarnation"


def test_prior_holder_released_before_wait_started_is_not_blamed(db, caplog, monkeypatch):
    monkeypatch.setattr(write_state, "_owner_logged_at", {})
    with track_writer_mutex(db._lock, db=db, label="_holder:_try_wal_checkpoint"):
        time.sleep(0.01)
    # Wait starts strictly AFTER the tracked holder already released.
    time.sleep(0.02)
    wait_started = time.monotonic()
    with caplog.at_level(logging.WARNING, logger="hermes_state"):
        write_state._log_writer_owner(db, ("waiter", None), waited_s=0.1, wait_started=wait_started)

    lines = [r.getMessage() for r in caplog.records if "in-process writer mutex unavailable" in r.getMessage()]
    assert len(lines) == 1
    assert "an untracked holder" in lines[0]
    assert "before wait started" in lines[0]

    # Also verify omitted wait_started with an old release (>2s ago) does not raise TypeError.
    monkeypatch.setattr(write_state, "_owner_logged_at", {})
    old = time.monotonic() - 10.0
    db._last_writer_owner = ("old-thread", "_holder:_try_wal_checkpoint", old - 1.0, old)
    with caplog.at_level(logging.WARNING, logger="hermes_state"):
        write_state._log_writer_owner(db, ("waiter", None), waited_s=0.1)


def test_cross_holder_delete_and_recreate_does_not_skip_new_incarnation(tmp_path):
    db_path = tmp_path / "shared_state.db"
    h1 = StoreHolder(db_path)
    h2 = StoreHolder(db_path)
    try:
        create_session(h1, "cross-sid", "test")
        touch_session_activity(h1, "cross-sid", 1_700_010_000.0, description="first")
        assert get_session(h1, "cross-sid")["last_activity_description"] == "first"

        # Sibling holder h2 discards and recreates the same session_id.
        discard_unadmitted_session(h2, "cross-sid", media_root=str(tmp_path))
        create_session(h2, "cross-sid", "test")

        # Holder h1 must NOT skip an earlier timestamp on the new incarnation.
        touch_session_activity(h1, "cross-sid", 1_700_009_000.0, description="second")
        assert get_session(h1, "cross-sid")["last_activity_description"] == "second"
    finally:
        h1.close()
        h2.close()


def test_try_acquire_turn_lease_atomicity_preserved_under_concurrent_activity_touches(db):
    sid = "lease-race-session"
    create_session(db, sid, "test")
    coord = SQLiteCoordinationRepository(SimpleNamespace(holder=lambda: db))

    barrier = threading.Barrier(10)
    lease_winners: list[str] = []
    lease_lock = threading.Lock()
    errors: list[BaseException] = []

    def contend_lease(holder_id: str):
        try:
            barrier.wait(5.0)
            won = coord.try_acquire_turn_lease(
                session_id=sid, holder=holder_id, ttl_seconds=300.0,
            )
            if won:
                with lease_lock:
                    lease_winners.append(holder_id)
        except BaseException as exc:
            errors.append(exc)

    def spam_activity(idx: int):
        try:
            barrier.wait(5.0)
            for step in range(5):
                touch_session_activity(
                    db, sid, 1_700_000_000.0 + idx * 10 + step, description=f"act-{idx}-{step}",
                )
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=contend_lease, args=(f"holder-{i}",)) for i in range(5)]
    threads += [threading.Thread(target=spam_activity, args=(i,)) for i in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10.0)

    assert errors == []
    assert len(lease_winners) == 1, f"Turn-lease atomicity broken: winners={lease_winners}"
