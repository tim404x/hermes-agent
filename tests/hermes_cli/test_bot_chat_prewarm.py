"""A bot switch after a dashboard start reads a warm Bot Chat page.

The first message page of a lineage in a process dedupes the whole lineage (``lineage_page.py``): 0.14 to
1.1 s of GIL-held CPU on a long Bot Chat, paid by the first switch to each bot after every update or restart.
``prewarm_bot_chat_page`` builds that projection off the request path; the Desktop's page read then reuses it.
"""
import asyncio
from pathlib import Path

import pytest

from fastapi import FastAPI
from fastapi.testclient import TestClient


def _turns(segment, count):
    return [message for n in range(count) for message in (
        {"role": "user", "content": f"ask {segment}.{n}"}, {"role": "assistant", "content": f"reply {segment}.{n}"})]


def _bot_chat(home, prefix, *, segments, turns, title="Bot Chat"):
    """A Bot Chat as it lives on Tim's install: a compression lineage (the page projection only serves those)."""
    from persistence.sqlite._holder import StoreHolder
    from persistence.sqlite.conversation._store.compression import publish_compression_child
    from persistence.sqlite.conversation._store.messages import append_messages_batch, get_messages
    from persistence.sqlite.conversation._store.sessions import create_session
    from persistence_assembly import open_persistence, profile_scope
    from tests.persistence_sqlite.core._lent_store import lent_store

    db = StoreHolder(home / "state.db")
    try:
        create_session(db, f"{prefix}0", source="desktop")
        append_messages_batch(db, f"{prefix}0", _turns(0, turns))
        for n in range(1, segments):
            parent, child = f"{prefix}{n - 1}", f"{prefix}{n}"
            coordination = lent_store(db).coordination
            assert coordination.try_acquire_compression_lock(session_id=parent, holder="fixture")
            try:
                publish_compression_child(
                    db, parent_session_id=parent, child_session_id=child, source="desktop",
                    compression_lock_holder="fixture",
                    messages=[{"role": "user", "content": f"[CONTEXT SUMMARY] of {parent}"}])
            finally:
                coordination.release_compression_lock(session_id=parent, holder="fixture")
            append_messages_batch(db, child, _turns(n, turns))
    finally:
        db.close()
    tip = f"{prefix}{segments - 1}"
    with open_persistence(profile_scope(home=home)) as store:
        store.sessions.set_title(tip, title)
    return tip


def test_prewarm_builds_each_bot_chat_page_and_the_switch_reuses_it(tmp_path, monkeypatch):
    from hermes_cli.profiles import list_profile_names
    from hermes_cli.web_routers.sessions import manage_router, prewarm_bot_chat_page
    from persistence.sqlite.conversation._store import lineage_page

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    default_home = tmp_path / ".hermes"
    apex_home = default_home / "profiles" / "apex"
    quiet_home = default_home / "profiles" / "quiet"
    for home in (default_home, apex_home, quiet_home):
        home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(default_home))
    neo = _bot_chat(default_home, "neo", segments=3, turns=40)
    apex = _bot_chat(apex_home, "apex", segments=2, turns=10)
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session
    with open_persistence(profile_scope(home=quiet_home)) as store:
        seed_session(store, "side", "desktop", title="Not the bot chat")

    built = []
    publish = lineage_page._publish
    monkeypatch.setattr(lineage_page, "_publish", lambda key, projection: built.append(key) or publish(key, projection))

    assert {name: prewarm_bot_chat_page(name) for name in list_profile_names()} == {
        "default": True, "apex": True, "quiet": False}
    assert len(built) == 2

    app = FastAPI()
    app.include_router(manage_router)
    query = "limit=120&order=latest&include_compacted=true"
    with TestClient(app) as client:
        neo_page = client.get(f"/api/sessions/{neo}/messages?{query}").json()
        apex_page = client.get(f"/api/sessions/{apex}/messages?{query}&profile=apex").json()
    assert len(neo_page["messages"]) == 120
    assert neo_page["messages"][-1]["content"] == "reply 2.39"
    assert apex_page["messages"][-1]["content"] == "reply 1.9"
    assert len(built) == 2  # both pages came from the projections the prewarm built


def test_cold_rest_latest_page_uses_tail_fast_path_while_prewarmed_bot_chat_reuses_projection(tmp_path, monkeypatch):
    from hermes_cli.web_routers.sessions import manage_router, prewarm_bot_chat_page
    from persistence.sqlite.conversation._store import lineage_page, transcript_paging

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    default_home = tmp_path / ".hermes"
    default_home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(default_home))

    neo = _bot_chat(default_home, "neo", segments=3, turns=40)
    cold = _bot_chat(default_home, "cold", segments=4, turns=60, title="Long Cold Chat")

    built = []
    publish = lineage_page._publish
    monkeypatch.setattr(lineage_page, "_publish", lambda key, projection: built.append(key) or publish(key, projection))

    tail_calls = []
    real_tail = transcript_paging.read_lineage_tail_page

    def spy_tail(holder, session_ids, **kwargs):
        tail_calls.append(tuple(session_ids))
        return real_tail(holder, session_ids, **kwargs)

    monkeypatch.setattr(transcript_paging, "read_lineage_tail_page", spy_tail)

    app = FastAPI()
    app.include_router(manage_router)

    # Cold non-Bot-Chat latest page (odd limit -> starts on an assistant row so _page_opener also runs)
    # stays on the cold suffix fast path without building the whole-lineage projection.
    with TestClient(app) as client:
        cold_resp = client.get(f"/api/sessions/{cold}/messages?limit=15&order=latest&include_compacted=true")
        assert cold_resp.status_code == 200
        cold_page = cold_resp.json()
    assert len(cold_page["messages"]) == 15
    assert cold_page["messages"][0]["role"] == "assistant"
    assert cold_page["messages"][-1]["content"] == "reply 3.59"
    assert cold_page["pagination"]["has_more"] is True
    assert built == []
    assert len([ids for ids in tail_calls if ids[-1] == cold]) >= 2  # main page + _page_opener lookback

    # Prewarm populates the Bot Chat projection, and the subsequent REST switch reuses it without tail probing.
    tail_calls.clear()
    assert prewarm_bot_chat_page("default") is True
    assert len(built) == 1
    assert tail_calls == []

    with TestClient(app) as client:
        neo_resp = client.get(f"/api/sessions/{neo}/messages?limit=120&order=latest&include_compacted=true")
        assert neo_resp.status_code == 200
        neo_page = neo_resp.json()
    assert len(neo_page["messages"]) == 120
    assert neo_page["messages"][-1]["content"] == "reply 2.39"
    assert len(built) == 1
    assert tail_calls == []


@pytest.mark.asyncio
async def test_the_server_start_warms_every_profile_once_its_loop_is_serving(monkeypatch):
    from hermes_cli import web_server
    from hermes_cli.web_routers import sessions
    from tests.waiting import async_wait_until

    warmed = []
    monkeypatch.setattr("hermes_cli.profiles.list_profile_names", lambda: ["default", "apex"])
    monkeypatch.setattr(sessions, "prewarm_bot_chat_page", lambda name: warmed.append(name) or True)
    web_server._start_bot_chat_prewarm(delay_s=0.01)
    await async_wait_until(lambda: warmed == ["default", "apex"])



@pytest.mark.asyncio
async def test_an_isolated_backend_warms_only_the_profile_it_serves(monkeypatch):
    from hermes_cli import isolated_scope, web_server
    from hermes_cli.web_routers import sessions
    from tests.waiting import async_wait_until

    warmed = []
    monkeypatch.setattr("hermes_cli.profiles.list_profile_names", lambda: ["default", "apex", "kepler"])
    monkeypatch.setattr(isolated_scope, "_LAUNCH_PROFILE", "kepler")
    monkeypatch.setattr(sessions, "prewarm_bot_chat_page", lambda name: warmed.append(name) or True)
    web_server._start_bot_chat_prewarm(delay_s=0.01)
    await async_wait_until(lambda: warmed == ["kepler"])


@pytest.mark.asyncio
async def test_gateway_dashboard_mount_ensure_schedules_bot_chat_prewarm_once(monkeypatch):
    """GatewayDashboardMount.ensure() schedules web._start_bot_chat_prewarm() after lifespan enters,
    idempotently once per serving loop, and cancels pending prewarm handles on close before dispatch
    (even if the timer's deadline already passed on a busy loop)."""
    import sys
    import types
    from gateway.run_api import GatewayDashboardMount
    from hermes_cli.web_server import _PrewarmHandle

    events = []

    class _Lifespan:
        async def __aenter__(self):
            events.append("lifespan_enter")

        async def __aexit__(self, *exc):
            events.append("lifespan_exit")

    loop = asyncio.get_running_loop()
    handles = []

    def fake_start_prewarm():
        events.append("prewarm_scheduled")
        dispatched = [False]

        def _fire():
            dispatched[0] = True
            events.append("prewarm_fired")

        timer = loop.call_later(0.0, _fire)
        handle = _PrewarmHandle(timer, dispatched)
        handles.append(handle)
        return handle

    app = types.SimpleNamespace(
        state=types.SimpleNamespace(gateway_runner=None),
        router=types.SimpleNamespace(lifespan_context=lambda _app: _Lifespan()),
    )
    web = types.SimpleNamespace(
        app=app,
        _configure_auth_gate=lambda *a: None,
        _start_bot_chat_prewarm=fake_start_prewarm,
    )
    monkeypatch.setitem(sys.modules, "hermes_cli.web_server", web)

    runner = types.SimpleNamespace(session_authority=object())
    mount = GatewayDashboardMount(runner, types.SimpleNamespace(bound_host="127.0.0.1", bound_port=9119))
    assert await mount.ensure() is web
    assert await mount.ensure() is web  # idempotent repeat ensure()
    assert events == ["lifespan_enter", "prewarm_scheduled"]
    assert len(handles) == 1 and not handles[0].dispatched

    # Closing after delay=0.0 deadline passed but BEFORE _fire ran still cancels & clears the loop marker.
    await mount.close()
    assert handles[0].cancelled() and not handles[0].dispatched

    mount2 = GatewayDashboardMount(runner, types.SimpleNamespace(bound_host="127.0.0.1", bound_port=9119))
    assert await mount2.ensure() is web
    assert len(handles) == 2
    await asyncio.sleep(0.01)  # let _fire actually dispatch
    assert handles[1].dispatched and "prewarm_fired" in events

    # Once prewarm has actually dispatched on this loop, a replacement mount does not re-schedule.
    await mount2.close()
    mount3 = GatewayDashboardMount(runner, types.SimpleNamespace(bound_host="127.0.0.1", bound_port=9119))
    assert await mount3.ensure() is web
    assert len(handles) == 2
    await mount3.close()


def _wait_until(predicate, *, timeout_s: float = 5.0) -> None:
    import time

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    assert predicate(), "timed out waiting for background lineage projection warm"


def test_unprewarmed_bot_chat_cold_tail_self_heals_via_background_projection_warm(tmp_path, monkeypatch):
    """An un-prewarmed Bot Chat cold tail hit returns immediately and warms _projections in background
    so the follow-up REST switch reuses _projections with tail_calls == []."""
    from hermes_cli.web_routers.sessions import manage_router
    from persistence.sqlite.conversation._store import lineage_page, transcript_paging

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    default_home = tmp_path / ".hermes"
    default_home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(default_home))

    neo = _bot_chat(default_home, "neo", segments=3, turns=70)
    db_path = str(default_home / "state.db")

    tail_calls = []
    real_tail = transcript_paging.read_lineage_tail_page

    def spy_tail(holder, session_ids, **kwargs):
        tail_calls.append(tuple(session_ids))
        return real_tail(holder, session_ids, **kwargs)

    monkeypatch.setattr(transcript_paging, "read_lineage_tail_page", spy_tail)

    app = FastAPI()
    app.include_router(manage_router)
    query = "limit=120&order=latest&include_compacted=true"
    with TestClient(app) as client:
        first = client.get(f"/api/sessions/{neo}/messages?{query}")
        assert first.status_code == 200
        first_page = first.json()
        assert len(first_page["messages"]) == 120
        assert first_page["messages"][-1]["content"] == "reply 2.69"
        assert len(tail_calls) >= 1

        # Wait for the bounded background warm to publish the pinned projection.
        _wait_until(
            lambda: any(
                k[0][0] == db_path and k[1][-1] == neo and v.pinned
                for k, v in list(lineage_page._projections.items())
            )
        )

        # Follow-up REST switch reuses warm _projections without probing lineage_tail.
        tail_calls.clear()
        second = client.get(f"/api/sessions/{neo}/messages?{query}")
        assert second.status_code == 200
        second_page = second.json()
        assert len(second_page["messages"]) == 120
        assert second_page["messages"][-1]["content"] == "reply 2.69"
        assert tail_calls == []


def test_bot_chat_compression_rotation_self_heals_and_replaces_superseded_prefix(tmp_path, monkeypatch):
    """After a prewarmed Bot Chat rotates to a new compression child, the first REST switch serves from
    tail and triggers background warm that replaces the stale prefix so subsequent switches hit _projections."""
    from hermes_cli.web_routers.sessions import manage_router, prewarm_bot_chat_page
    from persistence.sqlite._holder import StoreHolder
    from persistence.sqlite.conversation._store import lineage_page, transcript_paging
    from persistence.sqlite.conversation._store.compression import publish_compression_child
    from persistence.sqlite.conversation._store.messages import append_messages_batch
    from tests.persistence_sqlite.core._lent_store import lent_store

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    default_home = tmp_path / ".hermes"
    default_home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(default_home))

    old_tip = _bot_chat(default_home, "rot", segments=3, turns=70)
    db_path = str(default_home / "state.db")
    assert prewarm_bot_chat_page("default") is True
    assert any(k[0][0] == db_path and k[1][-1] == old_tip for k in lineage_page._projections)

    # Rotate compression without moving title off old_tip (matches real publish_compression_child).
    new_tip = "rot3"
    db = StoreHolder(default_home / "state.db")
    try:
        coordination = lent_store(db).coordination
        assert coordination.try_acquire_compression_lock(session_id=old_tip, holder="fixture")
        try:
            publish_compression_child(
                db, parent_session_id=old_tip, child_session_id=new_tip, source="desktop",
                compression_lock_holder="fixture",
                messages=[{"role": "user", "content": f"[CONTEXT SUMMARY] of {old_tip}"}],
            )
        finally:
            coordination.release_compression_lock(session_id=old_tip, holder="fixture")
        append_messages_batch(db, new_tip, _turns(3, 70))
    finally:
        db.close()

    tail_calls = []
    real_tail = transcript_paging.read_lineage_tail_page

    def spy_tail(holder, session_ids, **kwargs):
        tail_calls.append(tuple(session_ids))
        return real_tail(holder, session_ids, **kwargs)

    monkeypatch.setattr(transcript_paging, "read_lineage_tail_page", spy_tail)

    app = FastAPI()
    app.include_router(manage_router)
    query = "limit=120&order=latest&include_compacted=true"
    with TestClient(app) as client:
        r1 = client.get(f"/api/sessions/{new_tip}/messages?{query}")
        assert r1.status_code == 200
        assert r1.json()["messages"][-1]["content"] == "reply 3.69"
        assert len(tail_calls) >= 1

        _wait_until(
            lambda: any(
                k[0][0] == db_path and k[1][-1] == new_tip and v.pinned
                for k, v in list(lineage_page._projections.items())
            )
        )
        # Superseded shorter prefix (rot0, rot1, rot2) was removed when (rot0..rot3) published.
        assert not any(k[0][0] == db_path and k[1][-1] == old_tip for k in lineage_page._projections)

        tail_calls.clear()
        r2 = client.get(f"/api/sessions/{new_tip}/messages?{query}")
        assert r2.status_code == 200
        assert r2.json()["messages"][-1]["content"] == "reply 3.69"
        assert tail_calls == []


def test_bot_chat_projection_survives_lru_eviction_by_transient_lineages(tmp_path, monkeypatch):
    """Transient non-Bot-Chat opens beyond _MAX_LINEAGES must not evict pinned Bot Chat projections."""
    from hermes_cli.web_routers.sessions import manage_router, prewarm_bot_chat_page
    from persistence.conversation.messages import TranscriptRead, TranscriptView
    from persistence.sqlite.conversation._store import lineage_page, transcript_paging
    from persistence_assembly import open_persistence_reader

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    default_home = tmp_path / ".hermes"
    apex_home = default_home / "profiles" / "apex"
    for home in (default_home, apex_home):
        home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(default_home))

    lineage_page._projections.clear()
    monkeypatch.setattr(lineage_page, "_MAX_LINEAGES", 4)
    try:
        neo = _bot_chat(default_home, "neo", segments=3, turns=30)
        apex = _bot_chat(apex_home, "apex", segments=2, turns=30)
        transients = [
            _bot_chat(default_home, f"tr{i}_", segments=2, turns=10, title=f"Transient {i}")
            for i in range(6)
        ]

        assert prewarm_bot_chat_page("default") is True
        assert prewarm_bot_chat_page("apex") is True

        # Force-build projections for 6 non-Bot-Chat lineages (exceeding _MAX_LINEAGES=4).
        with open_persistence_reader(default_home) as reader:
            for tid in transients:
                reader.messages.read_transcript(
                    tid,
                    TranscriptRead(view=TranscriptView.DISPLAY, limit=20, offset=0, latest=True, include_lineage=True),
                )

        assert len(lineage_page._projections) == 4
        pinned_tips = {k[1][-1] for k, v in lineage_page._projections.items() if v.pinned}
        assert {neo, apex} <= pinned_tips

        tail_calls = []
        real_tail = transcript_paging.read_lineage_tail_page
        monkeypatch.setattr(
            transcript_paging,
            "read_lineage_tail_page",
            lambda holder, sids, **kw: tail_calls.append(tuple(sids)) or real_tail(holder, sids, **kw),
        )
        app = FastAPI()
        app.include_router(manage_router)
        query = "limit=120&order=latest&include_compacted=true"
        with TestClient(app) as client:
            assert client.get(f"/api/sessions/{neo}/messages?{query}").status_code == 200
            assert client.get(f"/api/sessions/{apex}/messages?{query}&profile=apex").status_code == 200
        assert tail_calls == []
    finally:
        lineage_page._projections.clear()


def test_background_warm_flight_does_not_block_same_request_tail_reads(tmp_path, monkeypatch):
    """When rebuild slots are saturated and a background warm registers _inflight, live cold-tail reads
    (such as _page_opener inside the same HTTP request) must still take the tail path without blocking."""
    import threading
    from persistence.conversation.messages import TranscriptRead, TranscriptView
    from persistence.sqlite.conversation._store import lineage_page
    from persistence_assembly import open_persistence_reader

    default_home = tmp_path / ".hermes"
    default_home.mkdir(parents=True, exist_ok=True)
    tip = _bot_chat(default_home, "sat", segments=3, turns=40)

    lineage_page._projections.clear()
    # Occupy all rebuild slots so any blocking wait on _rebuild_slots would stall.
    acquired = 0
    while lineage_page._rebuild_slots.acquire(blocking=False):
        acquired += 1
    try:
        with open_persistence_reader(default_home) as reader:
            page = reader.messages.read_transcript_page(
                tip,
                TranscriptRead(view=TranscriptView.DISPLAY, limit=15, offset=0, latest=True, include_lineage=True),
            )
            assert len(page.rows) == 15 and page.next_cursor is not None

            # Wait until background warm claims _inflight (waiting for a slot) or finishes.
            _wait_until(
                lambda: any(k[1][-1] == tip for k in lineage_page._inflight)
                or any(k[1][-1] == tip for k in lineage_page._projections)
            )
            # Even with all slots held and a background flight registered, a follow-up cursor read
            # completes immediately on the tail path without waiting on the blocked background flight.
            done = threading.Event()

            def _cursor_read():
                res = reader.messages.read_transcript_page(
                    tip,
                    TranscriptRead(
                        view=TranscriptView.DISPLAY, limit=5, offset=0, latest=True,
                        before_cursor=page.next_cursor, include_lineage=True,
                    ),
                )
                assert len(res.rows) == 5
                done.set()

            th = threading.Thread(target=_cursor_read, daemon=True)
            th.start()
            assert done.wait(timeout=2.0), "cursor tail read blocked behind saturated background warm flight"
    finally:
        for _ in range(acquired):
            lineage_page._rebuild_slots.release()
        _wait_until(lambda: not lineage_page._bg_warm_pending)
        lineage_page._projections.clear()


def test_lineage_rotation_sliding_window_and_stale_publish_fencing_and_pin_refresh(tmp_path):
    """Verify: (1) 100-segment sliding-window rotation replaces older key, (2) stale out-of-order publish
    is fenced, and (3) renaming a warm lineage to/from 'Bot Chat' updates pinned without full rebuild."""
    from array import array
    from persistence.conversation.messages import TranscriptRead, TranscriptView
    from persistence.sqlite.conversation._store import lineage_page
    from persistence_assembly import open_persistence, open_persistence_reader, profile_scope

    # 1 & 2: sliding-window rotation + out-of-order stale publish fence.
    store = ("/fake/state.db", 1, 1)
    old_window = tuple(f"s{i}" for i in range(1, 101))
    new_window = tuple(f"s{i}" for i in range(2, 102))
    assert lineage_page._is_ancestor_lineage(old_window, new_window)
    assert not lineage_page._is_ancestor_lineage(new_window, old_window)

    def _dummy_proj(tip: str, *, pinned: bool) -> lineage_page._Projection:
        return lineage_page._Projection(
            stamp=(1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0),
            order=array("q", [1]),
            timestamps=array("d", [1.0]),
            uids=array("q"),
            tip=tip,
            revisions=(0,),
            digest_cols=(),
            digest=None,
            first_ids=array("q", [1]),
            sort_positions=array("q", [1]),
            visible_rev=None,
            pinned=pinned,
        )

    lineage_page._projections.clear()
    try:
        lineage_page._publish((store, old_window), _dummy_proj("s100", pinned=True))
        assert (store, old_window) in lineage_page._projections
        lineage_page._publish((store, new_window), _dummy_proj("s101", pinned=True))
        assert (store, new_window) in lineage_page._projections
        assert (store, old_window) not in lineage_page._projections
        # Out-of-order stale publish of old_window must be ignored.
        lineage_page._publish((store, old_window), _dummy_proj("s100", pinned=True))
        assert (store, old_window) not in lineage_page._projections
        assert (store, new_window) in lineage_page._projections
    finally:
        lineage_page._projections.clear()

    # 3: rename to/from "Bot Chat" refreshes pinned on fast read without full rebuild.
    home = tmp_path / ".hermes"
    home.mkdir(parents=True, exist_ok=True)
    tip = _bot_chat(home, "ren", segments=2, turns=10, title="Ordinary Chat")
    read_req = TranscriptRead(view=TranscriptView.DISPLAY, limit=20, offset=0, latest=True, include_lineage=True)
    try:
        with open_persistence_reader(home) as reader:
            reader.messages.read_transcript(tip, read_req)
        key = next(k for k in lineage_page._projections if k[1][-1] == tip)
        assert lineage_page._projections[key].pinned is False

        with open_persistence(profile_scope(home=home)) as store_rw:
            store_rw.sessions.set_title(tip, "Bot Chat")
        with open_persistence_reader(home) as reader:
            reader.messages.read_transcript(tip, read_req)
        assert lineage_page._projections[key].pinned is True

        with open_persistence(profile_scope(home=home)) as store_rw:
            store_rw.sessions.set_title(tip, "Retired Chat")
        with open_persistence_reader(home) as reader:
            reader.messages.read_transcript(tip, read_req)
        assert lineage_page._projections[key].pinned is False
    finally:
        lineage_page._projections.clear()
