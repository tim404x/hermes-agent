"""Regression tests for PR-B Workstream 1:
- Per-profile bounded DB-write executors (max_workers=4) isolated from ingress & sibling profiles
- Dedicated standalone delivery_ledger.db decoupled from state.db + one-time boot drain
- Offloading synchronous admissions.get() off the event loop in session_ingress
- Moving _apply_topic_recovery into _process_message_background and skipping 1:1 DMs
"""
from __future__ import annotations

import asyncio
import sqlite3
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway import delivery_ledger as dl
from gateway.config import Platform, PlatformConfig
from gateway.multiplex_executors import (
    PROFILE_DB_WRITE_WORKERS,
    profile_write_executor,
    run_in_delivery_ledger_executor,
    run_in_ingress_executor,
    shutdown_multiplex_executors,
)
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import SessionSource
from gateway.session_runtime_workers import tracked_write


@pytest.fixture(autouse=True)
def _cleanup_executors_and_ledgers():
    yield
    dl.close_ledger_stores()
    shutdown_multiplex_executors(wait=False)


class _DummyAdapter(BasePlatformAdapter):  # type: ignore[misc]
    async def connect(self, *, is_reconnect: bool = False):
        pass

    async def disconnect(self):
        pass

    async def get_chat_info(self, chat_id):
        return None

    async def send(self, *args, **kwargs):
        return SendResult(success=True, message_id="ok-1")


@pytest.mark.asyncio
async def test_per_profile_db_write_executors_isolate_stuck_profile_from_siblings_and_ingress():
    """Saturating Neo's bounded 4-worker DB write pool must not stall Forge writes, fast ingress,
    or delivery ledger writes."""
    neo = SimpleNamespace(profile_id="neo")
    forge = SimpleNamespace(profile_id="forge")

    assert profile_write_executor(neo)._max_workers == PROFILE_DB_WRITE_WORKERS == 4
    assert profile_write_executor(neo) is not profile_write_executor(forge)

    entered = threading.Barrier(PROFILE_DB_WRITE_WORKERS)
    release = threading.Event()
    active_threads: set[str] = set()
    lock = threading.Lock()

    def _stuck_neo_write():
        with lock:
            active_threads.add(threading.current_thread().name)
        try:
            entered.wait(timeout=2.0)
        except threading.BrokenBarrierError:
            pass
        release.wait(timeout=5.0)
        return "neo-done"

    # Launch 8 writes against Neo (2x pool capacity); all 4 Neo workers fill up and queue the rest.
    neo_tasks = [asyncio.create_task(tracked_write(neo, _stuck_neo_write)) for _ in range(8)]
    try:
        # Give Neo's 4 workers a moment to block inside the barrier.
        deadline = time.monotonic() + 2.0
        while len(active_threads) < PROFILE_DB_WRITE_WORKERS and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert len(active_threads) == PROFILE_DB_WRITE_WORKERS

        # While Neo's pool is 100% blocked, Forge's write, ingress, and ledger must complete fast.
        t0 = time.monotonic()
        forge_res, ingress_thread, ledger_thread = await asyncio.wait_for(
            asyncio.gather(
                tracked_write(forge, lambda: threading.current_thread().name),
                run_in_ingress_executor(lambda: threading.current_thread().name),
                run_in_delivery_ledger_executor(lambda: threading.current_thread().name),
            ),
            timeout=1.5,
        )
        assert time.monotonic() - t0 < 1.5
        assert forge_res.startswith("hermes-dbw-forge")
        assert ingress_thread.startswith("hermes-ingress")
        assert ledger_thread.startswith("hermes-ledger")
    finally:
        release.set()
        await asyncio.gather(*neo_tasks, return_exceptions=True)


def test_delivery_ledger_db_is_decoupled_from_exclusively_locked_state_db(tmp_path, monkeypatch):
    """Recording, attempting, and settling delivery obligations must use standalone
    delivery_ledger.db and never block on an EXCLUSIVE lock held on state.db."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("gateway.delivery_ledger.get_process_hermes_home", lambda: tmp_path)

    state_db = tmp_path / "state.db"
    state_conn = sqlite3.connect(str(state_db), isolation_level=None)
    state_conn.execute("CREATE TABLE dummy (id INTEGER PRIMARY KEY)")
    state_conn.execute("BEGIN EXCLUSIVE")
    try:
        t0 = time.monotonic()
        oid = dl.compute_obligation_id("agent:main:telegram:dm:1", "m1", "final answer")
        dl.record_obligation(
            obligation_id=oid,
            session_key="agent:main:telegram:dm:1",
            platform="telegram",
            chat_id="1",
            thread_id=None,
            content="final answer",
            adapter_profile="forge",
        )
        dl.mark_attempting(oid)
        dl.mark_delivered(oid)
        assert time.monotonic() - t0 < 1.0
        assert (tmp_path / "delivery_ledger.db").exists()
        row = dl._ledger_store()._read_one(
            "SELECT state, adapter_profile FROM delivery_obligations WHERE obligation_id = ?", (oid,)
        )
        assert row is not None and row["state"] == "delivered" and row["adapter_profile"] == "forge"
    finally:
        state_conn.execute("ROLLBACK")
        state_conn.close()


def test_delivery_ledger_one_time_boot_drain_migrates_legacy_state_db_rows(tmp_path, monkeypatch):
    """Boot sweep drains pending/attempting/failed legacy rows from state.db into
    delivery_ledger.db once, deletes them from state.db, and does not touch state.db again."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("gateway.delivery_ledger.get_process_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(dl, "_owner_alive", lambda pid, started: False)

    now = time.time()
    legacy_db = tmp_path / "state.db"
    conn = sqlite3.connect(str(legacy_db))
    conn.execute(
        """CREATE TABLE delivery_obligations (
            obligation_id TEXT PRIMARY KEY,
            session_key TEXT NOT NULL,
            platform TEXT NOT NULL,
            chat_id TEXT NOT NULL,
            thread_id TEXT,
            content TEXT NOT NULL,
            state TEXT NOT NULL,
            attempts INTEGER NOT NULL DEFAULT 0,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL,
            owner_pid INTEGER,
            owner_started_at INTEGER,
            last_error TEXT,
            adapter_profile TEXT
        )"""
    )
    conn.execute(
        "INSERT INTO delivery_obligations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ("legacy-pending", "agent:main:telegram:dm:9", "telegram", "9", None,
         "queued before split", "pending", 0, now - 30, now - 30, 999999, 1, None, "forge"),
    )
    conn.execute(
        "INSERT INTO delivery_obligations VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ("legacy-done", "agent:main:telegram:dm:9", "telegram", "9", None,
         "already sent", "delivered", 1, now - 60, now - 60, 999999, 1, None, "forge"),
    )
    conn.commit()
    conn.close()

    claimed = dl.sweep_recoverable(now=now, deliverable_targets={("telegram", "forge")})
    assert [c["obligation_id"] for c in claimed] == ["legacy-pending"]
    assert claimed[0]["content"] == "queued before split"

    # Pending row deleted from legacy state.db; settled delivered row left untouched & not migrated.
    conn = sqlite3.connect(str(legacy_db))
    remaining_ids = [r[0] for r in conn.execute("SELECT obligation_id FROM delivery_obligations").fetchall()]
    conn.close()
    assert remaining_ids == ["legacy-done"]

    # Marker prevents touching state.db on subsequent boots.
    marker = dl._ledger_store()._read_one(
        "SELECT value FROM ledger_meta WHERE key = 'legacy_state_db_drained'"
    )
    assert marker is not None
    assert dl.drain_legacy_state_db(tmp_path) == 0


@pytest.mark.asyncio
async def test_session_ingress_offloads_admissions_get_off_event_loop(monkeypatch):
    """admissions.get() inside admit_message must execute on the per-profile read executor,
    never synchronously on the asyncio event loop thread."""
    from gateway import session_ingress

    loop_thread = threading.current_thread()
    observed_threads: list[threading.Thread] = []

    def _get(*, admission_id):
        observed_threads.append(threading.current_thread())
        return SimpleNamespace(admission_id=admission_id, status="terminal", outcome="completed")

    fake_admissions = SimpleNamespace(get=_get)
    fake_persistence = SimpleNamespace(admissions=fake_admissions)
    receipt = SimpleNamespace(admission_id="adm-1", ref=SimpleNamespace(key="s1"), status="queued")
    authority = SimpleNamespace(
        profile_id="forge",
        native_waiters=set(),
        waiters={},
        draining=False,
        admit_native=AsyncMock(return_value=receipt),
    )

    monkeypatch.setattr(session_ingress, "authority_persistence", lambda _auth: fake_persistence)
    monkeypatch.setattr(session_ingress, "note_busy_admitted", lambda *a, **k: None)

    event = MessageEvent(
        text="ping",
        message_type=MessageType.TEXT,
        source=SessionSource(platform=Platform.TELEGRAM, chat_id="1", chat_type="dm", user_id="u1"),
        message_id="m1",
    )
    res = await session_ingress.admit_message(authority, event)
    assert res is None
    assert len(observed_threads) == 1
    assert observed_threads[0] is not loop_thread
    assert observed_threads[0].name.startswith("hermes-dbr-forge")


@pytest.mark.asyncio
async def test_topic_recovery_skipped_for_1on1_dm_and_nonblocking_for_topic_dm():
    """1:1 DMs (thread_id=None) must never call _topic_recovery_fn; topic-mode DMs
    (thread_id='1') must return immediately from handle_message and transfer/queue cleanly
    if recovery resolves to an already-active topic session."""
    adapter = _DummyAdapter(PlatformConfig(enabled=True, token="t"), Platform.TELEGRAM)
    adapter.set_message_handler(AsyncMock(return_value="ok"))

    # Case 1: plain 1:1 DM (thread_id is None) -> topic recovery is completely skipped.
    dm_recovery = MagicMock(return_value="should-not-run")
    adapter.set_topic_recovery_fn(dm_recovery)
    adapter._process_message_in_task = AsyncMock()
    dm_event = MessageEvent(
        text="hi",
        message_type=MessageType.TEXT,
        source=SessionSource(platform=Platform.TELEGRAM, chat_id="100", chat_type="dm", user_id="u1", thread_id=None),
        message_id="dm-1",
    )
    await adapter.handle_message(dm_event)
    if adapter._session_tasks:
        await asyncio.gather(*list(adapter._session_tasks.values()))
    dm_recovery.assert_not_called()
    assert dm_event.source.thread_id is None

    # Case 2: topic lobby DM (thread_id='1') whose recovered topic ('42') is ALREADY active.
    adapter._active_sessions.clear()
    adapter._session_tasks.clear()
    adapter._pending_messages.clear()
    active_key = adapter._event_session_key(
        MessageEvent(
            text="active",
            message_type=MessageType.TEXT,
            source=SessionSource(platform=Platform.TELEGRAM, chat_id="100", chat_type="dm", user_id="u1", thread_id="42"),
        )
    )
    adapter._active_sessions[active_key] = asyncio.Event()
    entered = threading.Event()
    release = threading.Event()

    def _slow_recover(_src):
        entered.set()
        release.wait(timeout=3.0)
        return "42"

    adapter.set_topic_recovery_fn(_slow_recover)
    topic_event = MessageEvent(
        text="follow-up in lobby",
        message_type=MessageType.TEXT,
        source=SessionSource(platform=Platform.TELEGRAM, chat_id="100", chat_type="dm", user_id="u1", thread_id="1"),
        message_id="lobby-1",
    )
    t0 = time.monotonic()
    await adapter.handle_message(topic_event)
    # handle_message must NOT block on slow topic recovery.
    assert time.monotonic() - t0 < 0.2
    assert await asyncio.to_thread(entered.wait, 2.0)
    release.set()
    if adapter._session_tasks:
        await asyncio.gather(*list(adapter._session_tasks.values()))
    assert topic_event.source.thread_id == "42"
    assert active_key in adapter._pending_messages
    assert "follow-up in lobby" in adapter._pending_messages[active_key].text


@pytest.mark.asyncio
async def test_session_ingress_settlement_during_admissions_get_never_drops_reply(monkeypatch):
    """If the drain claims native-waiter delivery and resolves *waiter* while admissions.get()
    is awaiting off the event loop, admit_message must return the settled reply instead of
    discarding the waiter and returning None."""
    from gateway import session_ingress

    entered_get = threading.Event()
    release_get = threading.Event()

    def _slow_get(*, admission_id):
        entered_get.set()
        release_get.wait(timeout=3.0)
        return SimpleNamespace(admission_id=admission_id, status="terminal", outcome="completed")

    fake_persistence = SimpleNamespace(admissions=SimpleNamespace(get=_slow_get))
    receipt = SimpleNamespace(admission_id="adm-race", ref=SimpleNamespace(key="s-race"), status="queued")
    authority = SimpleNamespace(
        profile_id="forge",
        native_waiters=set(),
        waiters={},
        draining=False,
        admit_native=AsyncMock(return_value=receipt),
    )
    monkeypatch.setattr(session_ingress, "authority_persistence", lambda _auth: fake_persistence)
    monkeypatch.setattr(session_ingress, "note_busy_admitted", lambda *a, **k: None)

    event = MessageEvent(
        text="hello",
        message_type=MessageType.TEXT,
        source=SessionSource(platform=Platform.TELEGRAM, chat_id="1", chat_type="dm", user_id="u1"),
        message_id="m-race",
    )
    task = asyncio.create_task(session_ingress.admit_message(authority, event))
    assert await asyncio.to_thread(entered_get.wait, 2.0)

    # Simulate the drain claiming native_waiters and resolving waiter while admissions.get() runs.
    assert "adm-race" in authority.native_waiters
    session_ingress._native_claimed(authority).add("adm-race")
    authority.native_waiters.discard("adm-race")
    authority.waiters["adm-race"].set_result("never-dropped-reply")

    release_get.set()
    reply = await asyncio.wait_for(task, timeout=2.0)
    assert reply == "never-dropped-reply"
    assert "adm-race" not in session_ingress._native_claimed(authority)


def test_delivery_ledger_db_permissions_and_profile_rekey_purge(tmp_path, monkeypatch):
    """delivery_ledger.db must be created 0o600 and honor profile rekey/purge housekeeping."""
    import os
    import stat

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("gateway.delivery_ledger.get_process_hermes_home", lambda: tmp_path)

    oid = dl.compute_obligation_id("agent:oldprof:telegram:dm:5", "m5", "secret reply")
    dl.record_obligation(
        obligation_id=oid,
        session_key="agent:oldprof:telegram:dm:5",
        platform="telegram",
        chat_id="5",
        thread_id=None,
        content="secret reply",
        adapter_profile="oldprof",
    )
    db_file = tmp_path / "delivery_ledger.db"
    assert stat.S_IMODE(os.stat(db_file).st_mode) == 0o600

    ap_cnt, sk_cnt = dl.rekey_delivery_ledger_profile(tmp_path, "oldprof", "newprof")
    assert (ap_cnt, sk_cnt) == (1, 1)
    row = dl._ledger_store(tmp_path)._read_one(
        "SELECT adapter_profile, session_key, state FROM delivery_obligations WHERE obligation_id = ?", (oid,)
    )
    assert row["adapter_profile"] == "newprof"
    assert row["session_key"] == "agent:newprof:telegram:dm:5"

    purged = dl.purge_delivery_ledger_profile(tmp_path, "newprof")
    assert purged == 1
    row2 = dl._ledger_store(tmp_path)._read_one(
        "SELECT state FROM delivery_obligations WHERE obligation_id = ?", (oid,)
    )
    assert row2["state"] == "abandoned"
