"""Regression tests for post-820532ac Bot Chat switch latency fixes:
1. RO reader pool idle TTL (30 min), cross-profile sole-reader eviction protection,
   and sessions router ``_profile_store`` actually hitting ``_RO_POOL``.
2. Bounded, single-flight, ``lineage_revision_token``-keyed response cache (raw + gzip)
   on ``GET /api/sessions/{sid}/messages`` with automatic invalidation & prewarm.
3. Off-loop titled ``session.list`` routing onto ``gateway.read_executor.read_to_thread``.
4. ``hermes-change-watcher`` CPU reductions: skin stat-cache, PK-only ``sessions.activity``,
   ``visible_list_revision`` internal-churn fast-gate, and fixed-floor short-circuit.
5. Sidebar ``_recent_window`` memoization across distinct-limit uncached reads.
"""

from __future__ import annotations

import asyncio
import gzip
import json
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from starlette.requests import Request

import hermes_cli.web_routers.sessions as sess_router
import hermes_cli.web_server_sessions as wss
from hermes_state import SessionDB
from persistence.conversation.messages import TranscriptView
from persistence.sqlite.conversation._store.core import CANONICAL_BOT_CHAT_TITLE
from persistence.sqlite.conversation._store.sessions import (
    _RECENT_WINDOW_CACHE,
    _RECENT_WINDOW_CACHE_LOCK,
)
from persistence.sqlite.housekeeping.maintenance import (
    close_watcher_ro_conn,
    watcher_running_counts_digest,
    watcher_session_change_digests,
)


def _seed_bot_chat(db_path: Path, *, title: str = CANONICAL_BOT_CHAT_TITLE, n_turns: int = 3) -> str:
    db = SessionDB(db_path=db_path)
    try:
        sid = "sess-bot-chat-1"
        db.create_session(sid, source="desktop", model="gpt-5")
        db.set_session_title(sid, title)
        for idx in range(n_turns):
            db.append_message(sid, role="user", content=f"user message {idx}")
            db.append_message(sid, role="assistant", content=f"assistant reply {idx} " + ("x" * 200))
        return sid
    finally:
        db.close()


def _make_request(accept_encoding: str = "gzip") -> Request:
    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": "GET",
        "path": "/api/sessions/sess-bot-chat-1/messages",
        "raw_path": b"/api/sessions/sess-bot-chat-1/messages",
        "query_string": b"",
        "headers": [(b"accept-encoding", accept_encoding.encode("ascii"))] if accept_encoding else [],
    }
    return Request(scope)


def _isolate_home(monkeypatch: pytest.MonkeyPatch, home: Path) -> None:
    monkeypatch.setenv("HERMES_HOME", str(home))
    wss.clear_ro_reader_pool()
    sess_router.clear_messages_response_cache()


# ---------------------------------------------------------------------------
# 1. RO reader pool TTL, cross-profile eviction protection, _profile_store
# ---------------------------------------------------------------------------


def test_ro_pool_idle_ttl_and_profile_store_reuses_pool(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    home = tmp_path / "home"
    home.mkdir()
    db_path = home / "state.db"
    _seed_bot_chat(db_path)
    _isolate_home(monkeypatch, home)

    assert wss._RO_POOL_IDLE_TTL_S >= 900.0
    assert wss._RO_POOL_MAX_TOTAL >= 24

    # _profile_store(..., read_only=True) MUST reuse the pooled reader rather than
    # falling through due to late()-proxy identity mismatch.
    opened_ids: list[int] = []
    with sess_router._profile_store(None, read_only=True) as s1:
        opened_ids.append(id(s1))
    with sess_router._profile_store(None, read_only=True) as s2:
        opened_ids.append(id(s2))
    assert opened_ids[0] == opened_ids[1], "_profile_store(read_only=True) failed to reuse _RO_POOL"

    # Simulate a 15-minute (900 s) idle gap: reader MUST remain pooled (not evicted).
    canon = wss._ro_canonical(db_path)
    with wss._RO_POOL_LOCK:
        entries = wss._RO_POOL[canon]
        ident, store, returned_at = entries[0]
        entries[0] = (ident, store, returned_at - 900.0)
    with sess_router._profile_store(None, read_only=True) as s3:
        assert id(s3) == opened_ids[0], "15-min idle reader was prematurely evicted from _RO_POOL"

    wss.clear_ro_reader_pool()


def test_ro_pool_evicts_surplus_handles_before_sole_profile_reader(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    wss.clear_ro_reader_pool()
    db_a = tmp_path / "a" / "state.db"
    db_b = tmp_path / "b" / "state.db"
    db_a.parent.mkdir()
    db_b.parent.mkdir()
    _seed_bot_chat(db_a)
    _seed_bot_chat(db_b)

    monkeypatch.setattr(wss, "_RO_POOL_MAX_TOTAL", 3)
    monkeypatch.setattr(wss, "_RO_POOL_MAX_PER_PATH", 3)

    # Warm sole reader for db_a first (oldest in LRU).
    with wss._borrow_ro_session_db(db_a) as sa:
        sa_id = id(sa)
    # Concurrent burst of 3 readers on db_b -> total would be 4 > MAX_TOTAL=3.
    # Must evict one surplus reader from db_b (len > 1), NOT db_a's sole warm reader!
    with wss._borrow_ro_session_db(db_b), wss._borrow_ro_session_db(db_b), wss._borrow_ro_session_db(db_b):
        pass

    with wss._borrow_ro_session_db(db_a) as sa_after:
        assert id(sa_after) == sa_id, "sole warm reader for profile A was evicted by profile B burst"

    wss.clear_ro_reader_pool()


# ---------------------------------------------------------------------------
# 2. lineage_revision_token-keyed response cache on get_session_messages
# ---------------------------------------------------------------------------


def test_messages_response_cache_hit_gzip_invalidation_and_prewarm(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    home = tmp_path / "home"
    home.mkdir()
    db_path = home / "state.db"
    sid = _seed_bot_chat(db_path)
    _isolate_home(monkeypatch, home)

    # Prewarm populates both raw & gzip response cache for canonical Bot Chat page.
    assert sess_router.prewarm_bot_chat_page(None) is True
    assert len(sess_router._MESSAGES_CACHE) >= 1

    project_calls = 0
    orig_project = sess_router._project_for_display

    def _counting_project(*args, **kwargs):
        nonlocal project_calls
        project_calls += 1
        return orig_project(*args, **kwargs)

    monkeypatch.setattr(sess_router, "_project_for_display", _counting_project)

    # Warm HTTP call (gzip) MUST hit cache without calling _project_for_display.
    resp_gz = asyncio.run(
        sess_router.get_session_messages(
            sid,
            limit=120,
            offset=0,
            order="latest",
            include_compacted=True,
            inline_images=True,
            tool_preview_chars=2048,
            image_refs=False,
            replay_fields=None,
            request=_make_request("gzip"),
        )
    )
    assert project_calls == 0
    assert resp_gz.headers.get("content-encoding") == "gzip"
    body_gz = json.loads(gzip.decompress(resp_gz.body))
    assert body_gz["session_id"] == sid
    assert len(body_gz["messages"]) == 6

    # Accept-Encoding: gzip;q=0 returns uncompressed bytes from the same cached entry.
    resp_plain = asyncio.run(
        sess_router.get_session_messages(
            sid,
            limit=120,
            offset=0,
            order="latest",
            include_compacted=True,
            inline_images=True,
            tool_preview_chars=2048,
            image_refs=False,
            replay_fields=None,
            request=_make_request("gzip;q=0"),
        )
    )
    assert project_calls == 0
    assert "content-encoding" not in resp_plain.headers
    assert json.loads(resp_plain.body) == body_gz

    # Direct Python call (request=None) returns a fresh mutable dict (cannot poison cache).
    direct = asyncio.run(
        sess_router.get_session_messages(
            sid,
            limit=120,
            offset=0,
            order="latest",
            include_compacted=True,
            inline_images=True,
            tool_preview_chars=2048,
            image_refs=False,
            replay_fields=None,
            request=None,
        )
    )
    assert project_calls == 0
    direct["messages"].clear()
    direct2 = asyncio.run(
        sess_router.get_session_messages(
            sid,
            limit=120,
            offset=0,
            order="latest",
            include_compacted=True,
            inline_images=True,
            tool_preview_chars=2048,
            image_refs=False,
            replay_fields=None,
            request=None,
        )
    )
    assert len(direct2["messages"]) == 6

    # Appending a new message MUST invalidate cache immediately on next request.
    writer = SessionDB(db_path=db_path)
    try:
        writer.append_message(sid, role="user", content="brand new turn")
    finally:
        writer.close()

    resp_fresh = asyncio.run(
        sess_router.get_session_messages(
            sid,
            limit=120,
            offset=0,
            order="latest",
            include_compacted=True,
            inline_images=True,
            tool_preview_chars=2048,
            image_refs=False,
            replay_fields=None,
            request=_make_request("gzip"),
        )
    )
    assert project_calls == 1
    fresh_data = json.loads(gzip.decompress(resp_fresh.body))
    assert len(fresh_data["messages"]) == 7
    assert fresh_data["messages"][-1]["content"] == "brand new turn"

    # Renaming the session away from Bot Chat MUST invalidate cache.
    writer = SessionDB(db_path=db_path)
    try:
        writer.set_session_title(sid, "Renamed Chat")
    finally:
        writer.close()
    asyncio.run(
        sess_router.get_session_messages(
            sid,
            limit=120,
            offset=0,
            order="latest",
            include_compacted=True,
            inline_images=True,
            tool_preview_chars=2048,
            image_refs=False,
            replay_fields=None,
            request=_make_request("gzip"),
        )
    )
    assert project_calls == 2

    # Non-triggered message column update (token_count / finish_reason) MUST invalidate cache!
    import sqlite3 as _sq

    with _sq.connect(db_path) as raw_conn:
        raw_conn.execute(
            "UPDATE messages SET token_count = 99, finish_reason = 'stop' "
            "WHERE id = (SELECT MAX(id) FROM messages WHERE session_id = ?)",
            (sid,),
        )
        raw_conn.commit()
    resp_aux = asyncio.run(
        sess_router.get_session_messages(
            sid,
            limit=120,
            offset=0,
            order="latest",
            include_compacted=True,
            inline_images=True,
            tool_preview_chars=2048,
            image_refs=False,
            replay_fields=None,
            request=_make_request("gzip"),
        )
    )
    assert project_calls == 3
    aux_data = json.loads(gzip.decompress(resp_aux.body))
    assert aux_data["messages"][-1]["token_count"] == 99
    assert aux_data["messages"][-1]["finish_reason"] == "stop"

    # clear_ro_reader_pool MUST also clear _MESSAGES_CACHE via the registered hook.
    assert len(sess_router._MESSAGES_CACHE) > 0
    wss.clear_ro_reader_pool()
    assert len(sess_router._MESSAGES_CACHE) == 0


def test_messages_response_cache_single_flight(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    home = tmp_path / "home"
    home.mkdir()
    db_path = home / "state.db"
    sid = _seed_bot_chat(db_path)
    _isolate_home(monkeypatch, home)

    entered = threading.Event()
    release = threading.Event()
    build_count = 0
    orig_project = sess_router._project_for_display

    def _slow_project(*args, **kwargs):
        nonlocal build_count
        build_count += 1
        entered.set()
        release.wait(timeout=5.0)
        return orig_project(*args, **kwargs)

    monkeypatch.setattr(sess_router, "_project_for_display", _slow_project)

    results: list[tuple[bytes, bool]] = []
    errors: list[BaseException] = []

    def _worker():
        try:
            res = sess_router._load_session_messages_cached(
                profile=None,
                session_id=sid,
                view=TranscriptView.DISPLAY,
                limit=120,
                offset=0,
                order="latest",
                parsed_cursor=None,
                before_cursor_raw=None,
                inline_images=True,
                tool_preview_chars=2048,
                image_refs=False,
                replay_fields=True,
                encode_http=True,
                wants_gzip=True,
            )
            results.append(res)
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(target=_worker)
    t1.start()
    assert entered.wait(timeout=5.0)
    t2 = threading.Thread(target=_worker)
    t2.start()
    time.sleep(0.05)
    release.set()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    assert not errors
    assert len(results) == 2
    assert build_count == 1, f"expected single-flight build_count=1, got {build_count}"
    assert results[0] == results[1]
    wss.clear_ro_reader_pool()


def test_messages_response_cache_inode_replacement_invalidates(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    home = tmp_path / "home"
    home.mkdir()
    db_path = home / "state.db"
    sid = _seed_bot_chat(db_path, n_turns=2)
    _isolate_home(monkeypatch, home)

    first = sess_router._load_session_messages_cached(
        profile=None,
        session_id=sid,
        view=TranscriptView.DISPLAY,
        limit=120,
        offset=0,
        order="latest",
        parsed_cursor=None,
        before_cursor_raw=None,
        inline_images=True,
        tool_preview_chars=2048,
        image_refs=False,
        replay_fields=True,
        encode_http=False,
        wants_gzip=False,
    )
    assert len(first["messages"]) == 4

    # Replace state.db atomically with a new inode containing 1 turn.
    replacement_dir = tmp_path / "replacement"
    replacement_dir.mkdir()
    replacement = replacement_dir / "state.db"
    _seed_bot_chat(replacement, n_turns=1)
    os.replace(replacement, db_path)

    second = sess_router._load_session_messages_cached(
        profile=None,
        session_id=sid,
        view=TranscriptView.DISPLAY,
        limit=120,
        offset=0,
        order="latest",
        parsed_cursor=None,
        before_cursor_raw=None,
        inline_images=True,
        tool_preview_chars=2048,
        image_refs=False,
        replay_fields=True,
        encode_http=False,
        wants_gzip=False,
    )
    assert len(second["messages"]) == 2
    wss.clear_ro_reader_pool()


# ---------------------------------------------------------------------------
# 3. Off-loop titled resolution routes via gateway.read_executor.read_to_thread
# ---------------------------------------------------------------------------


def test_async_resolve_titled_session_uses_dedicated_read_executor(monkeypatch: pytest.MonkeyPatch):
    import gateway.read_executor as read_exec
    import gateway.session_local_title as slt

    called_read_to_thread: list[str] = []
    orig_read_to_thread = read_exec.read_to_thread

    async def _spy_read_to_thread(fn, *args, **kwargs):
        called_read_to_thread.append(getattr(fn, "__name__", repr(fn)))
        return await orig_read_to_thread(fn, *args, **kwargs)

    monkeypatch.setattr(read_exec, "read_to_thread", _spy_read_to_thread)
    def _stub_prepare(authority, name, include_root=False):
        return None

    monkeypatch.setattr(slt, "_prepare_titled_lookup", _stub_prepare)

    result = asyncio.run(
        slt.async_resolve_titled_session(SimpleNamespace(), SimpleNamespace(), "Bot Chat", missing_ok=True)
    )
    assert result is None
    assert "_stub_prepare" in called_read_to_thread


# ---------------------------------------------------------------------------
# 4. Change-watcher CPU reductions & exactness
# ---------------------------------------------------------------------------


def test_watcher_running_counts_digest_matches_full_digest(tmp_path: Path):
    db_path = tmp_path / "state.db"
    db = SessionDB(db_path=db_path)
    try:
        # Insert sess-zz BEFORE sess-aa so rowid order differs from lexicographical id order!
        for sid in ("sess-zz", "sess-aa"):
            db.create_session(sid, source="desktop", model="gpt-5")
            db.set_session_title(sid, sid)
            db.append_message(sid, role="user", content=f"hi {sid}")
    finally:
        db.close()
    st = os.stat(db_path)
    ident = (st.st_dev, st.st_ino)
    try:
        full_empty, _, _ = watcher_session_change_digests(db_path, ident, running_ids=())
        fast_empty = watcher_running_counts_digest(db_path, ident, running_ids=())
        assert full_empty is not None
        assert fast_empty == full_empty.running_counts

        full_active, _, _ = watcher_session_change_digests(db_path, ident, running_ids=("sess-zz", "sess-aa"))
        fast_active = watcher_running_counts_digest(db_path, ident, running_ids=("sess-zz", "sess-aa"))
        assert full_active is not None
        assert fast_active == full_active.running_counts
    finally:
        close_watcher_ro_conn(db_path)


def test_watcher_internal_churn_fast_gate_skips_scan_but_reacts_immediately_to_visible(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    import persistence.sqlite.housekeeping.maintenance as maint

    db_path = tmp_path / "state.db"
    sid = _seed_bot_chat(db_path)
    st = os.stat(db_path)
    ident = (st.st_dev, st.st_ino)

    scan_calls = 0
    orig_scan = maint.session_change_digests_on_conn

    def _counting_scan(*args, **kwargs):
        nonlocal scan_calls
        scan_calls += 1
        return orig_scan(*args, **kwargs)

    monkeypatch.setattr(maint, "session_change_digests_on_conn", _counting_scan)
    try:
        # Initial full scan at t=100.0
        d0, _, rev0 = watcher_session_change_digests(
            db_path, ident, internal_churn_cooldown_s=8.0, now_monotonic=100.0
        )
        assert d0 is not None and scan_calls == 1

        # Internal kanban write bumps sessions_list_revision WITHOUT bumping visible_list_revision.
        writer = SessionDB(db_path=db_path)
        try:
            writer.create_session("kanban-worker-1", source="kanban", model="gpt-5")
            writer.set_session_title("kanban-worker-1", "worker")
            writer.append_message("kanban-worker-1", role="assistant", content="progress")
        finally:
            writer.close()

        # Within cooldown (t=102.0): MUST reuse cached digests without full scan!
        d1, _, rev1 = watcher_session_change_digests(
            db_path,
            ident,
            cached_rev_cookie=rev0,
            cached_digests=d0,
            internal_churn_cooldown_s=8.0,
            now_monotonic=102.0,
        )
        assert scan_calls == 1
        assert d1 == d0
        assert rev1 == rev0

        # Human-visible write bumps visible_list_revision -> MUST scan IMMEDIATELY even inside cooldown!
        writer = SessionDB(db_path=db_path)
        try:
            writer.append_message(sid, role="user", content="hello human")
        finally:
            writer.close()

        d2, _, rev2 = watcher_session_change_digests(
            db_path,
            ident,
            cached_rev_cookie=rev1,
            cached_digests=d1,
            internal_churn_cooldown_s=8.0,
            now_monotonic=103.0,
        )
        assert scan_calls == 2
        assert d2 != d0

        # Another internal kanban write: skipped inside cooldown, scanned once cooldown expires (t=112.0).
        writer = SessionDB(db_path=db_path)
        try:
            writer.append_message("kanban-worker-1", role="assistant", content="done")
        finally:
            writer.close()

        d3, _, rev3 = watcher_session_change_digests(
            db_path,
            ident,
            cached_rev_cookie=rev2,
            cached_digests=d2,
            internal_churn_cooldown_s=8.0,
            now_monotonic=105.0,
        )
        assert scan_calls == 2
        d4, _, _ = watcher_session_change_digests(
            db_path,
            ident,
            cached_rev_cookie=rev3,
            cached_digests=d3,
            internal_churn_cooldown_s=8.0,
            now_monotonic=112.0,
        )
        assert scan_calls == 3
        assert d4.internal != d2.internal
    finally:
        close_watcher_ro_conn(db_path)


def test_watcher_integrated_trailing_edge_surfaces_without_further_writes(tmp_path: Path):
    """After an internal write inside the 8s cooldown, _session_db_content_sig must NOT
    freeze on stale dv_token/file_sig; the trailing scan must surface once cooldown expires."""
    import tui_gateway.server as srv

    db_path = tmp_path / "state.db"
    _seed_bot_chat(db_path)
    srv._reset_change_notice_state()
    srv._sessions_db_sig_cache.clear()
    srv._watcher_dv_cache.clear()
    close_watcher_ro_conn(db_path)
    try:
        srv._watch_pass_now[0] = 200.0
        sig_init = srv._session_db_content_sig(db_path)

        writer = SessionDB(db_path=db_path)
        try:
            writer.create_session("kanban-trailing-1", source="kanban", model="gpt-5")
            writer.append_message("kanban-trailing-1", role="assistant", content="trailing")
        finally:
            writer.close()

        # Backdate mtime past the 2s racy window so only our deferred _RACY_MTIME guard keeps re-probing.
        old_ts = time.time() - 30.0
        for suffix in ("", "-wal", "-shm"):
            p = Path(f"{db_path}{suffix}")
            if p.exists():
                os.utime(p, (old_ts, old_ts))

        srv._watch_pass_now[0] = 202.0
        sig_deferred = srv._session_db_content_sig(db_path)
        assert sig_deferred == sig_init

        # Advance past 8s cooldown with ZERO subsequent DB writes -> trailing scan MUST fire!
        srv._watch_pass_now[0] = 212.0
        sig_trailing = srv._session_db_content_sig(db_path)
        assert sig_trailing != sig_init
        assert sig_trailing.internal != sig_init.internal
    finally:
        srv._watch_pass_now[0] = None
        close_watcher_ro_conn(db_path)


def test_skin_sig_caches_by_config_stat_and_invalidates_on_edit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    import tui_gateway.server as srv

    home = tmp_path / "home"
    home.mkdir()
    cfg = home / "config.yaml"
    cfg.write_text("display:\n  skin: default\n", encoding="utf-8")
    # Backdate mtime beyond 2s racy window so stat-cache is eligible.
    old_ts = time.time() - 60.0
    os.utime(cfg, (old_ts, old_ts))

    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(srv, "_hermes_home", home)
    monkeypatch.delenv("HERMES_SKIN", raising=False)
    srv._reset_change_notice_state()

    effective_calls = 0
    import hermes_cli.config_effective as cfg_eff

    orig_eff = cfg_eff.load_user_config_effective

    def _counting_eff(*args, **kwargs):
        nonlocal effective_calls
        effective_calls += 1
        return orig_eff(*args, **kwargs)

    monkeypatch.setattr(cfg_eff, "load_user_config_effective", _counting_eff)

    s1 = srv._skin_sig()
    s2 = srv._skin_sig()
    s3 = srv._skin_sig()
    assert s1 == s2 == s3
    assert s1[0] == "default"
    assert effective_calls == 1, f"expected 1 config load across 3 ticks, got {effective_calls}"

    # Edit config.yaml -> MUST invalidate immediately!
    cfg.write_text("display:\n  skin: ares\n", encoding="utf-8")
    new_ts = time.time() - 30.0
    os.utime(cfg, (new_ts, new_ts))
    s4 = srv._skin_sig()
    assert s4[0] == "ares"
    assert effective_calls == 2

    # Env-var reference in display.skin MUST NOT be stat-cached across env changes.
    cfg.write_text("display:\n  skin: >-\n    ${H_TEST_SKIN}\n", encoding="utf-8")
    os.utime(cfg, (new_ts - 5.0, new_ts - 5.0))
    monkeypatch.setenv("H_TEST_SKIN", "default")
    assert srv._skin_sig()[0] == "default"
    monkeypatch.setenv("H_TEST_SKIN", "ares")
    assert srv._skin_sig()[0] == "ares"


# ---------------------------------------------------------------------------
# 5. Sidebar _recent_window memoization across distinct limits
# ---------------------------------------------------------------------------


def test_sidebar_recent_window_memoized_across_distinct_limits_and_invalidates(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    import persistence.sqlite.conversation._store.sessions as store_sessions

    db_path = tmp_path / "state.db"
    db = SessionDB(db_path=db_path)
    try:
        for i in range(45):
            sid = f"sess-{i:03d}"
            db.create_session(sid, source="desktop", model="gpt-5")
            db.set_session_title(sid, f"Chat {i}")
            db.append_message(sid, role="user", content=f"hi {i}")
    finally:
        db.close()

    with _RECENT_WINDOW_CACHE_LOCK:
        _RECENT_WINDOW_CACHE.clear()

    window_calls = 0
    orig_window = store_sessions._recent_window

    def _counting_window(*args, **kwargs):
        nonlocal window_calls
        window_calls += 1
        return orig_window(*args, **kwargs)

    monkeypatch.setattr(store_sessions, "_recent_window", _counting_window)

    from persistence.sqlite.conversation._store.list_revision import INTERNAL_SOURCES

    wss.clear_ro_reader_pool()
    excl = list(INTERNAL_SOURCES)
    with wss._borrow_ro_session_db(db_path) as store:
        h = store.sessions._store.holder()
        r40 = store_sessions.list_sessions_rich(
            h, limit=40, min_message_count=1, exclude_sources=excl,
            order_by_last_active=True, recent_candidates=256,
        )
        r41 = store_sessions.list_sessions_rich(
            h, limit=41, min_message_count=1, exclude_sources=excl,
            order_by_last_active=True, recent_candidates=256,
        )
        r42 = store_sessions.list_sessions_rich(
            h, limit=42, min_message_count=1, exclude_sources=excl,
            order_by_last_active=True, recent_candidates=256,
        )
    assert len(r40) == 40 and len(r41) == 41 and len(r42) == 42
    assert window_calls == 1, f"expected _recent_window called once across limits 40/41/42, got {window_calls}"

    # Adding a new session MUST invalidate the cached window immediately.
    writer = SessionDB(db_path=db_path)
    try:
        writer.create_session("sess-newest", source="desktop", model="gpt-5")
        writer.set_session_title("sess-newest", "Newest")
        writer.append_message("sess-newest", role="user", content="fresh")
    finally:
        writer.close()

    with wss._borrow_ro_session_db(db_path) as store:
        h = store.sessions._store.holder()
        r_after = store_sessions.list_sessions_rich(
            h, limit=40, min_message_count=1, exclude_sources=excl,
            order_by_last_active=True, recent_candidates=256,
        )
        # include_subagents=True MUST NOT reuse the visible-only window cache.
        store_sessions.list_sessions_rich(
            h, limit=40, min_message_count=1, exclude_sources=excl,
            order_by_last_active=True, recent_candidates=256, include_subagents=True,
        )
    assert window_calls == 3
    assert r_after[0]["id"] == "sess-newest"
    wss.clear_ro_reader_pool()
