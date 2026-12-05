"""Regression coverage for SessionStore lock/I/O ownership and StorageIOUnderMemoryLock propagation.

Verifies:
- StorageIOUnderMemoryLock is never swallowed or misclassified as DB unavailability in
  _fetch_primary/_load_primary, _prune_stale_sessions_locked, _stale_entry_verdict,
  _routing_persistence, _persistence_for_key, _save_generation, or _save_entry, while
  genuine DB failures (OSError, RuntimeError("database is locked"), PersistenceError)
  still take their fallback path.
- MemoryLock.temporarily_released() genuinely releases the underlying lock for other
  threads, keeps any other held MemoryLock (e.g. SessionEvents.lock) strictly enforced,
  and restores the exact caller section on normal return and exception unwind.
- Startup load, post-fallback reconciliation (_save_entries / _ensure_loaded_locked),
  and stale-session pruning run SQLite I/O outside SessionStore._lock while preserving
  concurrent mutations and coherent routing generations.
"""

from __future__ import annotations

import json
import threading
from datetime import datetime, timedelta
from unittest.mock import patch

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.session import SessionEntry, SessionSource, SessionStore
from gateway.session_events import SessionEvents
from persistence.core import io_guard
from persistence.core.io_guard import (
    MemoryLock,
    StorageIOUnderMemoryLock,
    check_storage_io,
    held_sections,
)
from persistence_assembly import close_stores_under
from tests.fixtures.storage_seed import seed_session


def _entry(key: str, sid: str, *, chat_id: str = "c1") -> SessionEntry:
    now = datetime.now()
    return SessionEntry(
        session_key=key,
        session_id=sid,
        created_at=now - timedelta(minutes=5),
        updated_at=now,
        platform=Platform.TELEGRAM,
        chat_type="dm",
        origin=SessionSource(platform=Platform.TELEGRAM, chat_id=chat_id, chat_type="dm", user_id=chat_id),
    )


def _db_rows(store: SessionStore) -> dict[str, str]:
    db = store.persistence
    assert db is not None
    return {
        k: json.loads(v)["session_id"]
        for k, v in db.routing.load_routing_entries(routing_scope=store._routing_scope()).items()
    }


def test_temporarily_released_genuinely_unlocks_and_keeps_other_memory_locks_enforced(monkeypatch):
    monkeypatch.setattr(io_guard, "_mode", "raise")
    store_lock = MemoryLock("session_store", threading.Lock())
    stream_lock = MemoryLock("session_events", threading.RLock())

    acquired_from_peer = threading.Event()
    peer_error: list[BaseException] = []

    def peer_try_acquire():
        try:
            if store_lock.acquire(blocking=False):
                try:
                    acquired_from_peer.set()
                finally:
                    store_lock.release()
        except BaseException as exc:
            peer_error.append(exc)

    with store_lock:
        before = held_sections()
        assert len(before) == 1 and "test_temporarily_released" in before[0]
        with store_lock.temporarily_released():
            assert held_sections() == ()
            t = threading.Thread(target=peer_try_acquire)
            t.start()
            t.join(5)
            assert not peer_error
            assert acquired_from_peer.is_set(), "underlying lock was not actually released"
            check_storage_io("read")  # no MemoryLock held
        assert held_sections() == before

    # Exception unwind still re-acquires and restores exact caller section.
    with pytest.raises(ValueError, match="boom"):
        with store_lock:
            before = held_sections()
            try:
                with store_lock.temporarily_released():
                    raise ValueError("boom")
            finally:
                assert store_lock.locked()
                assert held_sections() == before
    assert not store_lock.locked()
    assert held_sections() == ()

    # Releasing store_lock must NEVER silence another held MemoryLock (SessionEvents.lock).
    with stream_lock:
        with store_lock:
            with store_lock.temporarily_released():
                with pytest.raises(StorageIOUnderMemoryLock, match=r"session_events "):
                    check_storage_io("read")

    # Outer lock is NOT released while an inner MemoryLock is held (prevents A/B inversion).
    with store_lock:
        with stream_lock:
            with store_lock.temporarily_released():
                assert store_lock.locked()
                assert len(held_sections()) == 2

    # Interrupted re-acquisition must NOT unlock a peer thread's lock on enclosing __exit__.
    class _InterruptSecondAcquire:
        def __init__(self):
            self._real = threading.Lock()
            self.calls = 0

        def acquire(self, *args, **kwargs):
            self.calls += 1
            if self.calls == 2:
                raise KeyboardInterrupt("simulated interrupt during reacquire")
            return self._real.acquire(*args, **kwargs)

        def release(self):
            self._real.release()

        def locked(self):
            return self._real.locked()

    raw = _InterruptSecondAcquire()
    flaky = MemoryLock("session_store", raw)
    peer_holding = threading.Event()
    peer_release = threading.Event()
    peer_err: list[BaseException] = []

    def peer_owner():
        try:
            with raw._real:
                peer_holding.set()
                assert peer_release.wait(5)
        except BaseException as exc:
            peer_err.append(exc)

    t = threading.Thread(target=peer_owner)
    with pytest.raises(KeyboardInterrupt, match="simulated interrupt"):
        with flaky:
            with flaky.temporarily_released():
                t.start()
                assert peer_holding.wait(5)
    # Peer still owns raw._real; enclosing __exit__ must NOT have unlocked it!
    assert raw.locked()
    peer_release.set()
    t.join(5)
    assert not peer_err
    assert not raw.locked()
    assert held_sections() == ()


def test_storage_io_guard_violation_is_never_swallowed_while_genuine_db_errors_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(io_guard, "_mode", "raise")
    store = SessionStore(tmp_path / "sessions", GatewayConfig(write_sessions_json=True))
    try:
        db = store.persistence
        assert db is not None

        # 1. Genuine RuntimeError("database is locked") falls back cleanly.
        with patch.object(db.routing, "load_routing_entries", side_effect=RuntimeError("database is locked")):
            fetched = store._fetch_primary(None)
        assert fetched.ok is False

        # 2. StorageIOUnderMemoryLock in load_routing_entries MUST propagate, never return ok=False.
        with patch.object(
            db.routing, "load_routing_entries",
            side_effect=StorageIOUnderMemoryLock("storage read while holding in-memory lock(s): session_events x"),
        ):
            with pytest.raises(StorageIOUnderMemoryLock):
                store._fetch_primary(None)

        # 3. Holding an unrelated MemoryLock (SessionEvents.lock) during _ensure_loaded MUST raise,
        #    never silently misclassify the store as DB-unavailable.
        events = SessionEvents()
        with events.lock, pytest.raises(StorageIOUnderMemoryLock, match=r"session_events "):
            store._ensure_loaded()
        assert store._loaded is False
        assert store._routing_db_loaded is None

        # 4. StorageIOUnderMemoryLock during open_persistence propagates and is NOT cached as unavailable.
        fresh_store = SessionStore(tmp_path / "sessions2", GatewayConfig(write_sessions_json=True))
        fresh_store.close_all_db_handles()
        with patch(
            "persistence_assembly.open_persistence",
            side_effect=StorageIOUnderMemoryLock("storage read while holding in-memory lock(s): session_events open"),
        ):
            with pytest.raises(StorageIOUnderMemoryLock):
                _ = fresh_store._routing_persistence
        assert tmp_path not in fresh_store._db_handle_cache._unavailable
        fresh_store.close_all_db_handles()

        # 5. StorageIOUnderMemoryLock during stale-session pruning MUST propagate (never skipped).
        store._ensure_loaded()
        key = "agent:main:telegram:dm:prune-guard"
        store._entries[key] = _entry(key, "sid-prune-guard", chat_id="prune-guard")
        with patch.object(
            db.sessions, "get",
            side_effect=StorageIOUnderMemoryLock("storage read while holding in-memory lock(s): session_events prune"),
        ):
            with pytest.raises(StorageIOUnderMemoryLock):
                store._prune_stale_sessions_locked()

        # 6. StorageIOUnderMemoryLock during _save_entry MUST propagate (never fall back to full save).
        with patch.object(
            db.routing, "upsert_routing_entry",
            side_effect=StorageIOUnderMemoryLock("storage write while holding in-memory lock(s): session_events save"),
        ):
            with pytest.raises(StorageIOUnderMemoryLock):
                store._save_entry(key)
    finally:
        close_stores_under(tmp_path)


def test_startup_load_releases_lock_and_preserves_concurrent_mutation(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(io_guard, "_mode", "raise")
    seed = SessionStore(tmp_path / "sessions", GatewayConfig(write_sessions_json=False))
    try:
        durable = seed.get_or_create_session(SessionSource(Platform.TELEGRAM, chat_id="durable", chat_type="dm"))
        seed.close_all_db_handles()

        restarted = SessionStore(tmp_path / "sessions", GatewayConfig(write_sessions_json=False))
        routing = restarted._routing_persistence.routing
        real_load = routing.load_routing_entries
        in_sql = threading.Event()
        release_sql = threading.Event()

        def blocking_load(*args, **kwargs):
            in_sql.set()
            assert release_sql.wait(timeout=10)
            return real_load(*args, **kwargs)

        concurrent_key = "agent:main:telegram:dm:concurrent-boot"
        concurrent_entry = _entry(concurrent_key, "sid-concurrent-boot", chat_id="concurrent-boot")
        load_err: list[BaseException] = []

        def run_boot_load():
            try:
                with restarted._lock:
                    restarted._ensure_loaded_locked()
                    assert restarted._lock.locked()
            except BaseException as exc:
                load_err.append(exc)

        with patch.object(routing, "load_routing_entries", blocking_load):
            t = threading.Thread(target=run_boot_load)
            t.start()
            assert in_sql.wait(timeout=10)
            # While boot load is inside SQLite, _lock MUST be free for concurrent callers.
            acquired = restarted._lock.acquire(timeout=2)
            assert acquired, "SessionStore._lock stayed held during SQLite boot load"
            try:
                restarted._entries[concurrent_key] = concurrent_entry
            finally:
                restarted._lock.release()
            release_sql.set()
            t.join(timeout=10)

        assert not load_err, load_err
        assert restarted._loaded is True
        assert restarted._routing_db_loaded is True
        assert restarted._entries[durable.session_key].session_id == durable.session_id
        assert restarted._entries[concurrent_key].session_id == "sid-concurrent-boot"
        restarted._save_entries()
        assert _db_rows(restarted) == {
            durable.session_key: durable.session_id,
            concurrent_key: "sid-concurrent-boot",
        }
    finally:
        close_stores_under(tmp_path)


def test_fallback_recovery_save_entries_releases_lock_and_preserves_concurrent_mutations_and_generations(
    tmp_path, monkeypatch,
):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(io_guard, "_mode", "raise")
    seed = SessionStore(tmp_path / "sessions", GatewayConfig(write_sessions_json=True))
    try:
        durable = seed.get_or_create_session(SessionSource(Platform.TELEGRAM, chat_id="durable", chat_type="dm"))
        edited = seed.get_or_create_session(SessionSource(Platform.TELEGRAM, chat_id="edited", chat_type="dm"))
        deleted = seed.get_or_create_session(SessionSource(Platform.TELEGRAM, chat_id="deleted", chat_type="dm"))
        # Write a stale mirror missing `durable` so fallback only sees `edited` and `deleted`.
        seed._save_sessions_json({
            edited.session_key: edited.to_dict(),
            deleted.session_key: deleted.to_dict(),
        })
        seed.close_all_db_handles()

        store = SessionStore(tmp_path / "sessions", GatewayConfig(write_sessions_json=False))
        routing = store._routing_persistence.routing
        with patch.object(routing, "load_routing_entries", side_effect=OSError("db temporarily offline")):
            store._ensure_loaded()
            assert store._routing_db_loaded is False
            # Capture a delayed fallback snapshot before recovery.
            with store._lock:
                store._entries[edited.session_key].session_id = "edited-early"
                delayed_snap = store._snapshot_routing_locked()

        # Now DB is back; block recovery load mid-SQLite so a concurrent writer mutates under _lock.
        real_load = routing.load_routing_entries
        in_reconcile = threading.Event()
        release_reconcile = threading.Event()
        first_call = {"done": False}

        def blocking_reconcile(*args, **kwargs):
            if not first_call["done"]:
                first_call["done"] = True
                in_reconcile.set()
                assert release_reconcile.wait(timeout=10)
            return real_load(*args, **kwargs)

        added_key = "agent:main:telegram:dm:added-concurrent"
        added_entry = _entry(added_key, "sid-added-concurrent", chat_id="added-concurrent")
        save_err: list[BaseException] = []

        def run_recovery_save():
            try:
                store._save_entries()
            except BaseException as exc:
                save_err.append(exc)

        with patch.object(routing, "load_routing_entries", blocking_reconcile):
            t = threading.Thread(target=run_recovery_save)
            t.start()
            assert in_reconcile.wait(timeout=10)
            acquired = store._lock.acquire(timeout=2)
            assert acquired, "SessionStore._lock stayed held during fallback recovery reconciliation"
            try:
                store._entries[edited.session_key].session_id = "edited-concurrent"
                store._entries.pop(deleted.session_key, None)
                store._entries[added_key] = added_entry
            finally:
                store._lock.release()
            release_reconcile.set()
            t.join(timeout=10)

        assert not save_err, save_err
        assert store._routing_db_loaded is True
        expected = {
            durable.session_key: durable.session_id,
            edited.session_key: "edited-concurrent",
            added_key: "sid-added-concurrent",
        }
        assert _db_rows(store) == expected

        # Flushing the earlier delayed fallback snapshot must NOT regress newer generations or drop `durable`.
        store._persist_routing_data(*delayed_snap)
        assert _db_rows(store) == expected
    finally:
        close_stores_under(tmp_path)


def test_startup_prune_releases_lock_and_does_not_clobber_concurrent_route_replacement(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(io_guard, "_mode", "raise")
    store = SessionStore(tmp_path / "sessions", GatewayConfig(write_sessions_json=False))
    try:
        db = store.persistence
        assert db is not None
        store._ensure_loaded()
        key = "agent:main:telegram:dm:race-prune"
        seed_session(db, "sid-ended", "telegram")
        db.sessions.end("sid-ended", "agent_close")
        stale = _entry(key, "sid-ended", chat_id="race-prune")
        fresh = _entry(key, "sid-fresh-concurrent", chat_id="race-prune")
        store._entries[key] = stale

        real_get = db.sessions.get
        in_prune = threading.Event()
        release_prune = threading.Event()

        def blocking_get(sid):
            if sid == "sid-ended":
                in_prune.set()
                assert release_prune.wait(timeout=10)
            return real_get(sid)

        prune_err: list[BaseException] = []

        def run_prune():
            try:
                with store._lock:
                    store._prune_stale_sessions_locked()
            except BaseException as exc:
                prune_err.append(exc)

        with patch.object(db.sessions, "get", blocking_get):
            t = threading.Thread(target=run_prune)
            t.start()
            assert in_prune.wait(timeout=10)
            acquired = store._lock.acquire(timeout=2)
            assert acquired, "SessionStore._lock stayed held during stale-session pruning"
            try:
                store._entries[key] = fresh
            finally:
                store._lock.release()
            release_prune.set()
            t.join(timeout=10)

        assert not prune_err, prune_err
        assert store._entries[key] is fresh
        assert store._entries[key].session_id == "sid-fresh-concurrent"
    finally:
        close_stores_under(tmp_path)


def test_preload_empty_snapshot_cannot_delete_authoritative_rows(tmp_path, monkeypatch):
    """A pre-load snapshot taken while initial fetch is in flight must not erase DB rows."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(io_guard, "_mode", "raise")
    seed = SessionStore(tmp_path / "sessions", GatewayConfig(write_sessions_json=False))
    try:
        r1 = seed.get_or_create_session(SessionSource(Platform.TELEGRAM, chat_id="keep1", chat_type="dm"))
        r2 = seed.get_or_create_session(SessionSource(Platform.TELEGRAM, chat_id="keep2", chat_type="dm"))
        seed.close_all_db_handles()

        boot = SessionStore(tmp_path / "sessions", GatewayConfig(write_sessions_json=False))
        routing = boot._routing_persistence.routing
        real_load = routing.load_routing_entries
        in_fetch = threading.Event()
        release_fetch = threading.Event()

        def blocking_load(*args, **kwargs):
            in_fetch.set()
            assert release_fetch.wait(timeout=10)
            return real_load(*args, **kwargs)

        err: list[BaseException] = []

        def run_boot():
            try:
                boot._ensure_loaded()
            except BaseException as exc:
                err.append(exc)

        with patch.object(routing, "load_routing_entries", blocking_load):
            t = threading.Thread(target=run_boot)
            t.start()
            assert in_fetch.wait(timeout=10)
            # Capture an empty pre-load snapshot while boot fetch is still in flight.
            with boot._lock:
                empty_snap = boot._snapshot_routing_locked(reconcile=False)
            assert empty_snap[0] == {}
            release_fetch.set()
            t.join(timeout=10)

        assert not err, err
        boot._persist_routing_data(*empty_snap)
        assert _db_rows(boot) == {r1.session_key: r1.session_id, r2.session_key: r2.session_id}
    finally:
        close_stores_under(tmp_path)


def test_fallback_startup_prune_does_not_self_deadlock(tmp_path, monkeypatch):
    """Fallback startup pruning an ended mirror entry must not self-deadlock on _load_lock."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(io_guard, "_mode", "raise")
    seed = SessionStore(tmp_path / "sessions", GatewayConfig(write_sessions_json=True))
    try:
        db = seed.persistence
        assert db is not None
        ended = seed.get_or_create_session(SessionSource(Platform.TELEGRAM, chat_id="ended-fb", chat_type="dm"))
        db.sessions.end(ended.session_id, "session_reset")
        seed.close_all_db_handles()

        boot = SessionStore(tmp_path / "sessions", GatewayConfig(write_sessions_json=True))
        routing = boot._routing_persistence.routing
        done = threading.Event()
        err: list[BaseException] = []

        def run_boot():
            try:
                with patch.object(routing, "load_routing_entries", side_effect=OSError("routing down")):
                    boot._ensure_loaded()
            except BaseException as exc:
                err.append(exc)
            finally:
                done.set()

        t = threading.Thread(target=run_boot)
        t.start()
        assert done.wait(timeout=10), "fallback startup self-deadlocked during stale-session prune"
        t.join(timeout=5)
        assert not err, err
        assert boot._loaded is True
        assert boot._routing_db_loaded is False
        assert ended.session_key not in boot._entries
    finally:
        close_stores_under(tmp_path)


def test_delayed_fast_save_from_fallback_does_not_overwrite_recovered_primary(tmp_path, monkeypatch):
    """A fast save captured during fallback must not overwrite a newer primary row after recovery."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(io_guard, "_mode", "raise")
    seed = SessionStore(tmp_path / "sessions", GatewayConfig(write_sessions_json=True))
    try:
        entry = seed.get_or_create_session(SessionSource(Platform.TELEGRAM, chat_id="fast-rec", chat_type="dm"))
        # Advance DB directly to 'newer-primary' while mirror keeps old session_id.
        old_sid = entry.session_id
        seed.persistence.routing.upsert_routing_entry(
            entry.session_key,
            json.dumps({**entry.to_dict(), "session_id": "newer-primary"}),
            routing_scope=seed._routing_scope(),
        )
        seed.close_all_db_handles()

        store = SessionStore(tmp_path / "sessions", GatewayConfig(write_sessions_json=False))
        routing = store._routing_persistence.routing
        with patch.object(routing, "load_routing_entries", side_effect=OSError("db down")):
            store._ensure_loaded()
        assert store._entries[entry.session_key].session_id == old_sid

        # Pause a fallback fast save AFTER it captures (entry_json=old_sid, revision) and BEFORE _save_lock.
        orig_pers = SessionStore._routing_persistence.fget
        in_fast = threading.Event()
        release_fast = threading.Event()
        fast_err: list[BaseException] = []

        def paused_fast():
            try:
                store._save_entry(entry.session_key)
            except BaseException as exc:
                fast_err.append(exc)

        real_upsert = routing.upsert_routing_entry

        def gated_routing_pers(self):
            if threading.current_thread().name == "fast-worker":
                in_fast.set()
                assert release_fast.wait(timeout=10)
            return orig_pers(self)

        with patch.object(SessionStore, "_routing_persistence", property(gated_routing_pers)):
            t = threading.Thread(target=paused_fast, name="fast-worker")
            t.start()
            assert in_fast.wait(timeout=10)
            # Recover primary while fast save is paused!
            store._ensure_loaded()
            assert store._entries[entry.session_key].session_id == "newer-primary"
            release_fast.set()
            t.join(timeout=10)

        assert not fast_err, fast_err
        assert store._entries[entry.session_key].session_id == "newer-primary"
        assert _db_rows(store)[entry.session_key] == "newer-primary"
    finally:
        close_stores_under(tmp_path)


def test_startup_merge_preserves_concurrent_replace_and_deletion(tmp_path, monkeypatch):
    """During initial fetch, concurrent replacement of a fetched key wins and concurrent delete is not resurrected."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(io_guard, "_mode", "raise")
    seed = SessionStore(tmp_path / "sessions", GatewayConfig(write_sessions_json=False))
    try:
        existing = seed.get_or_create_session(SessionSource(Platform.TELEGRAM, chat_id="replace-me", chat_type="dm"))
        seed.close_all_db_handles()

        boot = SessionStore(tmp_path / "sessions", GatewayConfig(write_sessions_json=False))
        pre_del_key = "agent:main:telegram:dm:pre-del"
        boot._entries[pre_del_key] = _entry(pre_del_key, "sid-pre-del", chat_id="pre-del")
        routing = boot._routing_persistence.routing
        real_load = routing.load_routing_entries
        in_fetch = threading.Event()
        release_fetch = threading.Event()

        def blocking_load(*args, **kwargs):
            in_fetch.set()
            assert release_fetch.wait(timeout=10)
            return real_load(*args, **kwargs)

        err: list[BaseException] = []

        def run_boot():
            try:
                boot._ensure_loaded()
            except BaseException as exc:
                err.append(exc)

        with patch.object(routing, "load_routing_entries", blocking_load):
            t = threading.Thread(target=run_boot)
            t.start()
            assert in_fetch.wait(timeout=10)
            with boot._lock:
                boot._entries.pop(pre_del_key)
                boot._entries[existing.session_key] = _entry(
                    existing.session_key, "sid-replaced-concurrent", chat_id="replace-me",
                )
            release_fetch.set()
            t.join(timeout=10)

        assert not err, err
        assert pre_del_key not in boot._entries
        assert boot._entries[existing.session_key].session_id == "sid-replaced-concurrent"
    finally:
        close_stores_under(tmp_path)


def test_startup_prune_does_not_clobber_in_place_session_id_retarget(tmp_path, monkeypatch):
    """In-place mutation of entry.session_id during stale pruning must abort CAS prune."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(io_guard, "_mode", "raise")
    store = SessionStore(tmp_path / "sessions", GatewayConfig(write_sessions_json=False))
    try:
        db = store.persistence
        assert db is not None
        store._ensure_loaded()
        key = "agent:main:telegram:dm:inplace-retarget"
        seed_session(db, "sid-ended-ip", "telegram")
        db.sessions.end("sid-ended-ip", "compression")
        entry = _entry(key, "sid-ended-ip", chat_id="inplace-retarget")
        store._entries[key] = entry

        real_get = db.sessions.get
        in_prune = threading.Event()
        release_prune = threading.Event()

        def blocking_get(sid):
            if sid == "sid-ended-ip":
                in_prune.set()
                assert release_prune.wait(timeout=10)
            return real_get(sid)

        err: list[BaseException] = []

        def run_prune():
            try:
                with store._lock:
                    store._prune_stale_sessions_locked()
            except BaseException as exc:
                err.append(exc)

        with patch.object(db.sessions, "get", blocking_get):
            t = threading.Thread(target=run_prune)
            t.start()
            assert in_prune.wait(timeout=10)
            # Mutate the SAME SessionEntry object in place (like adopt_compression_child).
            with store._lock:
                entry.session_id = "sid-live-child"
                store._bump_route_epoch_locked(key)
            release_prune.set()
            t.join(timeout=10)

        assert not err, err
        assert key in store._entries
        assert store._entries[key].session_id == "sid-live-child"
    finally:
        close_stores_under(tmp_path)


def test_post_mirror_reload_runtime_error_falls_back_and_extra_guards_propagate(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(io_guard, "_mode", "raise")
    store = SessionStore(
        tmp_path / "sessions",
        GatewayConfig(write_sessions_json=True),
        is_route_pinned_fn=lambda _k, _sid: (_ for _ in ()).throw(
            StorageIOUnderMemoryLock("storage read while holding in-memory lock(s): session_events pin")
        ),
    )
    try:
        db = store.persistence
        assert db is not None
        store._save_sessions_json({"agent:main:telegram:dm:m": _entry("agent:main:telegram:dm:m", "s-m").to_dict()})
        mirror = store._startup_mirror()
        real_load = db.routing.load_routing_entries
        calls = {"n": 0}

        def fail_second(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("database is locked")
            return real_load(*args, **kwargs)

        with patch.object(db.routing, "load_routing_entries", fail_second):
            fetched = store._fetch_primary(mirror)
        assert fetched.ok is False

        with pytest.raises(StorageIOUnderMemoryLock):
            store._is_route_pinned_safe("agent:main:local:dm:x", "x")

        with patch.object(
            db.sessions, "count_at_least",
            side_effect=StorageIOUnderMemoryLock("storage read while holding in-memory lock(s): session_events cnt"),
        ):
            with pytest.raises(StorageIOUnderMemoryLock):
                store.has_any_sessions()
    finally:
        close_stores_under(tmp_path)
