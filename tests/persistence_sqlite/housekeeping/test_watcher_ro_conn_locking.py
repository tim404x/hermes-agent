"""Concurrency regression tests for per-path locking of shared watcher read-only SQLite connections."""

from __future__ import annotations

import os
import threading

from persistence.sqlite.conversation._store.sessions import create_session
from persistence.sqlite.housekeeping.maintenance import (
    _watcher_ro_conns,
    close_watcher_ro_conn,
    watcher_probe_data_version,
    watcher_session_change_digests,
)
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder


def _identity(path) -> tuple[int, int]:
    st = os.stat(path)
    return (st.st_dev, st.st_ino)


def test_watcher_ro_conn_concurrent_reads_probes_and_closes_never_race(tmp_path):
    """Concurrent watcher threads calling digests, data_version probes, and closes on the same
    db_path must never raise 'cannot start a transaction within a transaction' or use-after-close."""
    home_a = tmp_path / "profile_a"
    home_b = tmp_path / "profile_b"
    with (
        open_persistence(profile_scope(home=home_a)) as handle_a,
        open_persistence(profile_scope(home=home_b)) as handle_b,
    ):
        holder_a = raw_holder(handle_a)
        holder_b = raw_holder(handle_b)
        create_session(holder_a, "s-a-0", "desktop")
        create_session(holder_b, "s-b-0", "desktop")
        db_a = holder_a.db_path
        db_b = holder_b.db_path
        id_a = _identity(db_a)
        id_b = _identity(db_b)

        errors: list[tuple[str, BaseException]] = []
        stop = threading.Event()
        barrier = threading.Barrier(12)

        def digest_worker(path, ident, idx):
            try:
                barrier.wait(timeout=15)
                cached_rev = None
                cached_digests = None
                for _ in range(40):
                    digests, dv, rev = watcher_session_change_digests(
                        path,
                        ident,
                        cached_rev_cookie=cached_rev,
                        cached_digests=cached_digests,
                    )
                    assert digests is not None
                    assert dv is not None
                    cached_rev, cached_digests = rev, digests
            except BaseException as exc:
                errors.append((f"digest-{idx}", exc))

        def probe_worker(path, ident, idx):
            try:
                barrier.wait(timeout=15)
                for _ in range(60):
                    dv = watcher_probe_data_version(path, ident)
                    assert dv is not None
            except BaseException as exc:
                errors.append((f"probe-{idx}", exc))

        def closer_worker(path, idx):
            try:
                barrier.wait(timeout=15)
                for _ in range(25):
                    close_watcher_ro_conn(path)
            except BaseException as exc:
                errors.append((f"closer-{idx}", exc))

        def writer_worker():
            i = 1
            while not stop.is_set() and i <= 20:
                create_session(holder_a, f"s-a-{i}", "desktop")
                i += 1

        threads = [
            *[threading.Thread(target=digest_worker, args=(db_a, id_a, i)) for i in range(5)],
            *[threading.Thread(target=probe_worker, args=(db_a, id_a, i)) for i in range(3)],
            *[threading.Thread(target=closer_worker, args=(db_a, i)) for i in range(2)],
            *[threading.Thread(target=digest_worker, args=(db_b, id_b, 100 + i)) for i in range(2)],
        ]
        writer = threading.Thread(target=writer_worker)
        writer.start()
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        stop.set()
        writer.join(timeout=15)

        try:
            assert not errors, f"Concurrent watcher operations raced: {errors!r}"
        finally:
            close_watcher_ro_conn(db_a)
            close_watcher_ro_conn(db_b)
        assert str(db_a) not in _watcher_ro_conns
        assert str(db_b) not in _watcher_ro_conns
