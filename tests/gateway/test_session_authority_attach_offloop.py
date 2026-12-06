"""Regression tests for off-loop, outside-stream-lock SQLite reads in SessionAuthority.attach()."""
from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest

from gateway.session_authority import LiveSession, SessionAuthority
from gateway.session_contract import SessionActor, SessionRef, Submission
from persistence.core.errors import AuthorityRefusal
from tests.gateway.test_session_authority_cancel_settlement import ACTOR, REF, _authority

VIEWER = SessionActor("human", "owned", frozenset({"session:read", "session:submit"}), "viewer")


@pytest.mark.asyncio
@pytest.mark.parametrize("history", [True, False])
async def test_attach_reads_sqlite_off_loop_and_outside_stream_lock(tmp_path, monkeypatch, history):
    """attach() must execute SQLite reads off the event loop thread and without holding
    live.event_stream.lock so concurrent event publication and loop callbacks stay unblocked."""
    db, authority = _authority(tmp_path, monkeypatch)
    loop_thread = threading.get_ident()
    entered = threading.Event()
    release = threading.Event()
    read_threads: list[int] = []

    real_get = authority.persistence.sessions.get
    real_list = authority.persistence.admissions.list

    def wrapped_get(session_id, *args, **kwargs):
        read_threads.append(threading.get_ident())
        if session_id == REF.session_id and not entered.is_set():
            entered.set()
            assert release.wait(timeout=5.0), "test did not release blocked SQLite read"
        return real_get(session_id, *args, **kwargs)

    def wrapped_list(*args, **kwargs):
        read_threads.append(threading.get_ident())
        return real_list(*args, **kwargs)

    monkeypatch.setattr(authority.persistence.sessions, "get", wrapped_get)
    monkeypatch.setattr(authority.persistence.admissions, "list", wrapped_list)

    with db:
        live = authority.sessions[REF.session_id]
        frames: list[dict] = []
        live.event_stream.observers.add(frames.append)

        attach_task = asyncio.create_task(authority.attach(VIEWER, REF, history=history))
        assert await asyncio.to_thread(entered.wait, 5.0), "attach did not enter SQLite read"

        # While the off-loop SQLite read is blocked, event_stream.lock MUST be free when probed from
        # a DIFFERENT thread (not same-thread RLock reacquisition!) and streaming deltas MUST publish.
        def _probe_lock_other_thread() -> bool:
            got = live.event_stream.lock.acquire(blocking=False)
            if got:
                live.event_stream.lock.release()
            return got

        assert await asyncio.to_thread(_probe_lock_other_thread), "event_stream.lock was held across SQLite read"
        live.event_stream.publish(REF.session_id, {"text": "tok"}, event_type="message.delta")
        assert len(frames) == 1

        release.set()
        snapshot = await asyncio.wait_for(attach_task, timeout=5.0)

    assert read_threads, "expected SQLite reads during attach"
    assert all(tid != loop_thread for tid in read_threads), (
        f"SQLite read ran on event loop thread {loop_thread}: {read_threads}"
    )
    assert snapshot.handle.ref == REF
    assert snapshot.subscription_id in authority.sessions[REF.session_id].subscribers
    assert authority.sessions[REF.session_id].viewer_revision == 1
    if not history:
        assert snapshot.history == ()
        assert snapshot.transcript_target == REF.session_id


@pytest.mark.asyncio
async def test_attach_retries_off_loop_when_state_changes_during_read(tmp_path, monkeypatch):
    """If a non-delta state transition (e.g. message.complete) publishes while attach()'s off-loop
    SQLite read is running, attach() must re-read and return a consistent snapshot."""
    db, authority = _authority(tmp_path, monkeypatch)
    monkeypatch.setattr(authority, "_schedule", lambda ref: None)
    entered = threading.Event()
    release = threading.Event()
    attempts = 0

    real_get = authority.persistence.sessions.get

    def racing_get(session_id, *args, **kwargs):
        nonlocal attempts
        if session_id == REF.session_id:
            attempts += 1
            if attempts == 1:
                entered.set()
                assert release.wait(timeout=5.0)
        return real_get(session_id, *args, **kwargs)

    monkeypatch.setattr(authority.persistence.sessions, "get", racing_get)

    with db:
        live = authority.sessions[REF.session_id]
        attach_task = asyncio.create_task(authority.attach(VIEWER, REF, history=False))
        assert await asyncio.to_thread(entered.wait, 5.0)

        # Publish a state-changing completion frame while the first off-loop read is blocked.
        live.event_stream.publish(REF.session_id, {"status": "complete"}, event_type="message.complete")
        complete_seq = live.event_stream.sequence
        release.set()

        snapshot = await asyncio.wait_for(attach_task, timeout=5.0)

    assert attempts >= 2, f"expected retry after state-changing event, got attempts={attempts}"
    assert snapshot.last_sequence >= complete_seq
    assert snapshot.handle.execution_state == "idle"
    assert live.viewer_revision == 1


@pytest.mark.asyncio
async def test_attach_does_not_leak_subscriber_if_deleted_during_offloop_read(tmp_path, monkeypatch):
    """If the session disappears while attach()'s off-loop read is in flight, attach() raises
    AuthorityRefusal('not_found') without adding a subscriber or bumping viewer_revision."""
    db, authority = _authority(tmp_path, monkeypatch)
    entered = threading.Event()
    release = threading.Event()
    real_get = authority.persistence.sessions.get

    def racing_get(session_id, *args, **kwargs):
        if session_id == REF.session_id and not entered.is_set():
            entered.set()
            assert release.wait(timeout=5.0)
        return real_get(session_id, *args, **kwargs)

    monkeypatch.setattr(authority.persistence.sessions, "get", racing_get)

    with db:
        live = authority.sessions[REF.session_id]
        attach_task = asyncio.create_task(authority.attach(VIEWER, REF, history=False))
        assert await asyncio.to_thread(entered.wait, 5.0)

        # Simulate deletion/retirement completing while the off-loop read was blocked.
        authority.persistence.sessions.delete(REF.session_id, media_root=tmp_path)
        authority.sessions.pop(REF.session_id, None)
        release.set()

        with pytest.raises(AuthorityRefusal) as exc_info:
            await asyncio.wait_for(attach_task, timeout=5.0)

    assert exc_info.value.reason == "not_found"
    assert live.subscribers == {}
    assert live.viewer_revision == 0


@pytest.mark.asyncio
async def test_attach_replays_benign_deltas_for_first_time_viewer_and_never_mutates_launch_sources_offloop(
    tmp_path, monkeypatch,
):
    """First-time viewers (replay_from=None) must receive benign streaming deltas that landed while
    attach()'s off-loop reads ran, and self.launch_sources must only be mutated on the owner loop."""
    db, authority = _authority(tmp_path, monkeypatch)
    loop_thread = threading.get_ident()
    entered = threading.Event()
    release = threading.Event()
    launch_source_write_threads: list[int] = []

    class _TrackedDict(dict):
        def __setitem__(self, k, v):
            launch_source_write_threads.append(threading.get_ident())
            super().__setitem__(k, v)

        def setdefault(self, k, default=None):
            if k not in self:
                launch_source_write_threads.append(threading.get_ident())
            return super().setdefault(k, default)

    authority.launch_sources = _TrackedDict()
    delivered: list[dict] = []

    class _RecordingTransport:
        def write(self, frame):
            delivered.append(frame)
            return True

    authority.events[VIEWER.transport_id] = _RecordingTransport()
    real_get = authority.persistence.sessions.get

    def paused_get(session_id, *args, **kwargs):
        if session_id == REF.session_id and not entered.is_set():
            entered.set()
            assert release.wait(timeout=5.0)
        return real_get(session_id, *args, **kwargs)

    monkeypatch.setattr(authority.persistence.sessions, "get", paused_get)

    with db:
        live = authority.sessions[REF.session_id]
        attach_task = asyncio.create_task(authority.attach(VIEWER, REF, history=False, replay_from=None))
        assert await asyncio.to_thread(entered.wait, 5.0)

        live.event_stream.publish(REF.session_id, {"text": "d1"}, event_type="message.delta")
        live.event_stream.publish(REF.session_id, {"text": "d2"}, event_type="message.delta")
        release.set()

        snapshot = await asyncio.wait_for(attach_task, timeout=5.0)

    texts = [f["params"]["payload"]["text"] for f in delivered if f.get("method") == "event"]
    assert texts == ["d1", "d2"], f"first-time viewer missed benign streaming deltas: {delivered}"
    assert snapshot.last_sequence >= 2
    assert launch_source_write_threads, "expected launch_sources to be populated on owner loop"
    assert all(tid == loop_thread for tid in launch_source_write_threads), (
        f"launch_sources mutated off owner loop: {launch_source_write_threads} vs {loop_thread}"
    )


@pytest.mark.asyncio
async def test_attach_retry_exhaustion_never_holds_event_stream_lock_over_sqlite(tmp_path, monkeypatch):
    """Even when non-benign events arrive on every off-loop attempt and exhaust retries, attach()
    must never hold live.event_stream.lock across any SQLite read."""
    from gateway import session_authority as sa_mod

    monkeypatch.setattr(sa_mod, "_ATTACH_OFFLOOP_RETRIES", 2)
    db, authority = _authority(tmp_path, monkeypatch)
    loop_thread = threading.get_ident()
    delivered: list[dict] = []

    class _RecordingTransport:
        def write(self, frame):
            delivered.append(frame)
            return True

    authority.events[VIEWER.transport_id] = _RecordingTransport()
    live = authority.sessions[REF.session_id]

    sql_threads: list[int] = []
    lock_free_probes: list[bool] = []
    real_get = authority.persistence.sessions.get

    def _probe_other_thread() -> bool:
        result = []

        def _check():
            got = live.event_stream.lock.acquire(blocking=False)
            if got:
                live.event_stream.lock.release()
            result.append(got)

        t = threading.Thread(target=_check)
        t.start()
        t.join(timeout=2.0)
        return bool(result and result[0])

    def churning_get(session_id, *args, **kwargs):
        sql_threads.append(threading.get_ident())
        lock_free_probes.append(_probe_other_thread())
        if session_id == REF.session_id:
            # Publish a non-benign event during EVERY read to force retry exhaustion.
            live.event_stream.publish(REF.session_id, {"step": len(sql_threads)}, event_type="tool.start")
        return real_get(session_id, *args, **kwargs)

    monkeypatch.setattr(authority.persistence.sessions, "get", churning_get)

    with db:
        snapshot = await asyncio.wait_for(authority.attach(VIEWER, REF, history=False), timeout=5.0)

    assert len(sql_threads) == 2
    assert all(tid != loop_thread for tid in sql_threads), f"SQLite read ran on loop thread: {sql_threads}"
    assert all(lock_free_probes), f"event_stream.lock was held over SQLite read: {lock_free_probes}"
    assert snapshot.handle.ref == REF
    assert any(f["params"].get("type") == "tool.start" for f in delivered)
