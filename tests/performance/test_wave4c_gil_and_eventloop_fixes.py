"""Regression tests for Wave 4C: single-fetch .fetchall() transcript preview, zero event-loop
SQLite/disk I/O, listing_memo singleflight, active-WAL roster cache, symlink skill-sig dedup,
and child subprocess priority normalization."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sqlite3
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.managed_worker import encode_frame, read_frame, tool_frame
from gateway.session_authority import LiveSession, SessionAuthority, admission_row
from persistence.conversation.messages import NewMessage, TranscriptRead, TranscriptView
from persistence.conversation.sessions import NewSession
from persistence.sqlite.conversation._store import lineage_page, listing_memo, tool_preview
from persistence_assembly import open_persistence, open_persistence_reader, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.fixtures.storage_handles import storage_handle


def _wire(frame):
    import io
    return read_frame(io.BytesIO(encode_frame(frame)))


# ---------------------------------------------------------------------------
# 1. Single-fetch preview + cached PRAGMA table_info + visible_rev fast path
# ---------------------------------------------------------------------------

def test_lineage_preview_single_fetch_and_visible_rev_fast_path(tmp_path, monkeypatch):
    """Multi-segment display page with tool_preview_chars fetches rows ONCE via preview SQL,
    caches PRAGMA table_info across fresh readers, and skips _STAMP_SQL while visible_rev holds."""
    lineage_page._projections.clear()
    tool_preview.clear_table_columns_cache()
    try:
        with open_persistence(profile_scope(home=tmp_path)) as db:
            seed_session(db, "seg-1", "desktop", title="Bot Chat")
            seed_messages(db, "seg-1", {"role": "user", "content": "old prompt"})
            db.sessions.end("seg-1", "compression")
            db.sessions.create(NewSession("seg-2", "desktop", parent_session_id="seg-1"))
            big_out = json.dumps({"output": "X" * 9000 + "TAIL_END", "exit_code": 0})
            db.messages.append_batch("seg-2", [
                NewMessage.from_live({"role": "user", "content": "run"}),
                NewMessage.from_live({
                    "role": "assistant", "content": "",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}],
                }),
                NewMessage.from_live({"role": "tool", "content": big_out, "tool_call_id": "c1", "tool_name": "terminal"}),
            ])

        # Warm the lineage projection on a read-only handle.
        with open_persistence_reader(tmp_path) as ro1:
            rows1 = ro1.messages.read_transcript(
                "seg-2",
                TranscriptRead(view=TranscriptView.DISPLAY, limit=120, offset=0, latest=True,
                               include_lineage=True, tool_preview_chars=2048),
            )
            tool_row = next(r for r in rows1 if r.as_wire_row().get("role") == "tool").as_wire_row()
            assert tool_row["content_truncated"] is True
            assert "TAIL_END" not in tool_row["content"]

        # Warm hit on a BRAND NEW read-only handle: must NOT run SELECT * double-fetch,
        # must NOT re-run PRAGMA table_info(messages), and must NOT run _STAMP_SQL!
        seen_sql: list[str] = []
        orig_fetch_preview = lineage_page.fetch_rows_by_ids_with_preview
        preview_calls = [0]

        def counting_preview(conn, *args, **kwargs):
            preview_calls[0] += 1
            return orig_fetch_preview(conn, *args, **kwargs)

        monkeypatch.setattr(lineage_page, "fetch_rows_by_ids_with_preview", counting_preview)

        with open_persistence_reader(tmp_path) as ro2:
            holder = raw_holder(ro2)
            orig_read = holder._read_retrying_ioerr

            def traced_read(fn):
                def wrapped(conn):
                    conn.set_trace_callback(seen_sql.append)
                    try:
                        return fn(conn)
                    finally:
                        conn.set_trace_callback(None)
                return orig_read(wrapped)

            monkeypatch.setattr(holder, "_read_retrying_ioerr", traced_read)
            rows2 = ro2.messages.read_transcript(
                "seg-2",
                TranscriptRead(view=TranscriptView.DISPLAY, limit=120, offset=0, latest=True,
                               include_lineage=True, tool_preview_chars=2048),
            )

        assert preview_calls[0] == 1, f"expected single preview fetch, got {preview_calls[0]}"
        assert [r.as_wire_row()["id"] for r in rows2] == [r.as_wire_row()["id"] for r in rows1]
        assert not any("SELECT * FROM messages WHERE id IN" in s for s in seen_sql), (
            f"unexpected double-fetch SELECT * on preview read: {seen_sql}"
        )
        assert not any("PRAGMA table_info(messages)" in s for s in seen_sql), (
            f"PRAGMA table_info(messages) was not cached across readers: {seen_sql}"
        )
        assert not any("SUM(CASE WHEN active = 1" in s for s in seen_sql), (
            f"_STAMP_SQL should be skipped when visible_list_revision is unchanged: {seen_sql}"
        )

        # A real write MUST invalidate the visible_rev fast path and appear immediately.
        with open_persistence(profile_scope(home=tmp_path)) as db:
            db.messages.append("seg-2", NewMessage.from_live({"role": "assistant", "content": "fresh reply"}))
        with open_persistence_reader(tmp_path) as ro3:
            rows3 = ro3.messages.read_transcript(
                "seg-2",
                TranscriptRead(view=TranscriptView.DISPLAY, limit=120, offset=0, latest=True,
                               include_lineage=True, tool_preview_chars=2048),
            )
            assert rows3[-1].as_wire_row()["content"] == "fresh reply"
    finally:
        lineage_page._projections.clear()
        tool_preview.clear_table_columns_cache()


def test_table_columns_cache_invalidates_on_schema_change(tmp_path):
    """ALTER TABLE bumps PRAGMA main.schema_version, invalidating cached_table_columns immediately."""
    tool_preview.clear_table_columns_cache()
    db_file = tmp_path / "cols.db"
    conn = sqlite3.connect(db_file)
    try:
        conn.execute("CREATE TABLE messages (id INTEGER PRIMARY KEY, content TEXT)")
        conn.commit()
        assert tool_preview.cached_table_columns(conn, "messages") == ("id", "content")
        conn.execute("ALTER TABLE messages ADD COLUMN extra_col TEXT")
        conn.commit()
        assert tool_preview.cached_table_columns(conn, "messages") == ("id", "content", "extra_col")
    finally:
        conn.close()
        tool_preview.clear_table_columns_cache()


# ---------------------------------------------------------------------------
# 2. Zero synchronous SQLite/disk I/O on main asyncio event loop
# ---------------------------------------------------------------------------

def test_publish_worker_tool_event_executes_zero_sqlite_queries(tmp_path):
    """publish_worker_tool_event must run zero SQLite queries (both with 0 and with active API observers)
    while still fencing stale execution generations."""
    from gateway.run_turn_progress import publish_worker_tool_event

    db = open_persistence(profile_scope(home=tmp_path))
    try:
        seed_session(db, "s", "cli")
        epoch = db.runtime.begin_epoch(instance_id="owner")
        runner = SimpleNamespace(_draining=False, config=SimpleNamespace(multiplex_profiles=False))
        authority = SessionAuthority(runner, profile_id="owned", instance_id="owner", epoch=epoch,
                                     persistence=storage_handle(tmp_path))
        live = authority.sessions["s"] = LiveSession(SimpleNamespace(platform=None, user_id="human"), "route")
        db.admissions.admit(epoch=epoch, principal_id="human", session_id="s", request_id="r", payload={"text": "go"})
        row = admission_row(db.admissions.claim(epoch=epoch, session_id="s"))
        authority._stamp_claim(SimpleNamespace(session_id="s"), live, row)

        # Poison check_approval_generation: publish_worker_tool_event must NEVER touch SQLite!
        def boom(*_args, **_kwargs):
            raise AssertionError("publish_worker_tool_event must not run SQLite via check_approval_generation")

        authority.check_approval_generation = boom

        start = _wire({"type": "tool.start", **tool_frame("c1", "terminal", {"command": "echo hi"})})
        done = _wire({"type": "tool.complete", **tool_frame("c1", "terminal", {"command": "echo hi"}, "hi")})

        # Case A: 0 API observers.
        assert publish_worker_tool_event(authority, "s", row["generation"], start)
        assert publish_worker_tool_event(authority, "s", row["generation"], done)

        # Case B: active API observer — still zero SQLite queries and observer receives events.
        seen = []
        authority.api_observers = {row["admission_id"]: [{
            "tool_start_callback": lambda *a, **kw: seen.append(("start", a)),
            "tool_complete_callback": lambda *a, **kw: seen.append(("complete", a)),
            "tool_progress_callback": lambda *a, **kw: seen.append(("progress", a)),
        }]}
        assert publish_worker_tool_event(authority, "s", row["generation"], start)
        assert publish_worker_tool_event(authority, "s", row["generation"], done)
        assert any(k == "start" for k, _ in seen)
        assert any(k == "complete" for k, _ in seen)

        # Case C: stale generation is fenced cleanly without touching SQLite.
        before = len(seen)
        publish_worker_tool_event(authority, "s", row["generation"] + 99, start)
        assert len(seen) == before
    finally:
        db.close()


def test_bot_relay_operations_run_off_event_loop(monkeypatch):
    """bot_roster / bot_outbox / bot_reply dispatch relay_operation off the asyncio event loop thread."""
    from gateway import session_bot
    from gateway.session_controls import AuthorityConnection

    seen_threads: list[tuple[str, int]] = []

    def fake_relay(conn, op, params):
        seen_threads.append((op, threading.get_ident()))
        return {"op": op}

    monkeypatch.setattr(session_bot, "relay_operation", fake_relay)

    async def run():
        loop_tid = threading.get_ident()
        conn = object.__new__(AuthorityConnection)
        assert await conn.bot_roster(None, {"agents": []}) == {"op": "roster"}
        assert await conn.bot_outbox(None, {}) == {"op": "outbox"}
        assert await conn.bot_reply(None, {"id": "1"}) == {"op": "reply"}
        assert [op for op, _ in seen_threads] == ["roster", "outbox", "reply"]
        assert all(tid != loop_tid for _, tid in seen_threads)

    asyncio.run(run())


def test_restore_completion_route_skips_unreceipted_local_session_without_warning_spam(tmp_path, caplog):
    """Unreceipted legacy local sessions do not spam storage_unavailable warnings or re-query every poll."""
    from gateway.session_local_recovery import (
        clear_absent_completion_receipt,
        restore_completion_route_async,
    )

    with open_persistence(profile_scope(home=tmp_path)) as db:
        sid = "local-deadbeef00000000000000000000000000000000000000000000000000000000"
        seed_session(db, sid, "oneshot")
        epoch = db.runtime.begin_epoch(instance_id="owner")
        runner = SimpleNamespace(_draining=False, config=SimpleNamespace(multiplex_profiles=False))
        authority = SessionAuthority(runner, profile_id="owned", instance_id="owner", epoch=epoch,
                                     persistence=storage_handle(tmp_path))
        runner.session_authorities = SimpleNamespace(
            launch=authority,
            for_home=lambda _h: authority,
            profile_name=lambda _a: "default",
            all=lambda: (authority,),
        )
        key = f"agent:main:local:dm:{sid}"
        clear_absent_completion_receipt(authority, sid)
        with caplog.at_level(logging.WARNING, logger="gateway.session_local_recovery"):
            asyncio.run(restore_completion_route_async(runner, key))
            asyncio.run(restore_completion_route_async(runner, key))
        assert not any("receipt refused" in r.getMessage() for r in caplog.records)
        clear_absent_completion_receipt(authority, sid)


# ---------------------------------------------------------------------------
# 3. Eliminate GIL stampede: listing_memo singleflight, active-WAL roster,
#    project_tree singleflight, symlink skill dedup, child nice reset
# ---------------------------------------------------------------------------

def test_listing_memo_singleflights_concurrent_misses(tmp_path, monkeypatch):
    """Concurrent threads missing the same (store, kind, key, signature) run compute() once."""
    listing_memo.clear()
    monkeypatch.delenv("HERMES_LISTING_MEMO", raising=False)
    monkeypatch.setattr(listing_memo, "_now_ns", lambda: time.time_ns() + 10_000_000_000)

    db = tmp_path / "state.db"
    db.write_bytes(b"x" * 16)
    st = os.stat(db)
    holder = SimpleNamespace(
        read_only=True,
        db_path=str(db),
        _db_file_identity=(st.st_dev, st.st_ino),
        _pinned_read_conn=lambda: None,
        _conn=None,
    )

    entered = threading.Event()
    release = threading.Event()
    calls = [0]
    calls_lock = threading.Lock()

    def compute():
        with calls_lock:
            calls[0] += 1
        entered.set()
        release.wait(timeout=5.0)
        return ("shared-answer",)

    results: list = []
    errors: list = []

    def worker():
        try:
            results.append(listing_memo.memoized(holder, "list", ("k",), compute))
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for t in threads:
        t.start()
    assert entered.wait(timeout=5.0)
    time.sleep(0.05)  # let followers queue on the singleflight event
    release.set()
    for t in threads:
        t.join(timeout=5.0)

    assert not errors
    assert results == [("shared-answer",)] * 6
    assert calls[0] == 1, f"expected singleflight to run compute once, ran {calls[0]} times"
    listing_memo.clear()


def test_profile_roster_cache_hits_on_active_wal_db_via_visible_signature(tmp_path):
    """visible_store_signature caches roster fields even while state.db-wal is freshly written (racy mtime)
    and invalidates immediately on both visible writes and internal worker writes."""
    from tui_gateway import profile_roster_cache as cache

    cache.invalidate()
    try:
        with open_persistence(profile_scope(home=tmp_path)) as db:
            seed_session(db, "chat-1", "desktop", title="Bot Chat")
            seed_messages(db, "chat-1", {"role": "user", "content": "hi"})
            # WAL was just written (< 2s ago), so mtime-based store_signature returns None:
            sig1 = cache.visible_store_signature(db)
            assert sig1 is not None

            calls = [0]

            def compute():
                calls[0] += 1
                return {"n": calls[0]}

            r1 = cache.cached_reader_session_fields(tmp_path, ("uid:tim", True), compute, signature=sig1)
            r2 = cache.cached_reader_session_fields(tmp_path, ("uid:tim", True), compute, signature=cache.visible_store_signature(db))
            assert r1 == r2 == {"n": 1}
            assert calls[0] == 1

            # Visible message append invalidates immediately.
            seed_messages(db, "chat-1", {"role": "assistant", "content": "reply"})
            sig2 = cache.visible_store_signature(db)
            assert sig2 != sig1
            r3 = cache.cached_reader_session_fields(tmp_path, ("uid:tim", True), compute, signature=sig2)
            assert r3 == {"n": 2}

            # Internal worker session also invalidates immediately (worker_session field).
            seed_session(db, "wk-1", "kanban", title="Worker")
            sig3 = cache.visible_store_signature(db)
            assert sig3 != sig2
            r4 = cache.cached_reader_session_fields(tmp_path, ("uid:tim", True), compute, signature=sig3)
            assert r4 == {"n": 3}
    finally:
        cache.invalidate()


def test_skills_scan_signature_dedups_symlinked_profile_dirs(tmp_path, monkeypatch):
    """Six profile skill symlinks pointing to one shared skills dir walk the physical tree once."""
    from tools import skills_tool as st

    real_skills = tmp_path / "skills"
    (real_skills / "demo").mkdir(parents=True)
    (real_skills / "demo" / "SKILL.md").write_text("---\nname: demo\n---\nbody\n", encoding="utf-8")
    links = []
    for name in ("apex", "atlas", "delta", "forge", "kepler"):
        p = tmp_path / "profiles" / name
        p.mkdir(parents=True)
        link = p / "skills"
        link.symlink_to(real_skills)
        links.append(link)

    walked: list[str] = []
    orig_walk = st._dir_tree_signature

    def counting_walk(root, out, depth=8):
        if root == str(real_skills) or root in {str(p) for p in links}:
            walked.append(root)
        return orig_walk(root, out, depth)

    monkeypatch.setattr(st, "_dir_tree_signature", counting_walk)
    with st.root_signature_memo():
        st._skills_scan_signature([real_skills, *links], set())

    assert len(walked) == 1, f"expected 1 physical tree walk across 6 symlinks, got {len(walked)}: {walked}"


def test_normalize_child_priority_resets_only_when_parent_is_negative(monkeypatch):
    """When parent runs at Nice=-5, child priority is reset to 0; when Nice>=0, no setpriority call."""
    from terminal_backends import local

    if os.name == "nt":
        pytest.skip("POSIX niceness only")

    calls: list[tuple[int, int, int]] = []
    monkeypatch.setattr(os, "setpriority", lambda which, who, prio: calls.append((which, who, prio)))

    monkeypatch.setattr(os, "getpriority", lambda _w, _who: 0)
    local._normalize_child_priority(4242, process_group=True)
    assert calls == []

    monkeypatch.setattr(os, "getpriority", lambda _w, _who: -5)
    local._normalize_child_priority(4242, process_group=True)
    assert calls == [(os.PRIO_PGRP, 4242, 0)]


def test_project_tree_singleflight_and_tool_source_excluded():
    """projects.tree excludes 'tool' (matching visible_list_revision) and singleflights misses."""
    from tui_gateway import methods_projects, project_tree

    assert "tool" in methods_projects._PROJECT_TREE_EXCLUDED_SOURCES
    project_tree.invalidate_cache()
    entered = threading.Event()
    release = threading.Event()
    calls = [0]
    calls_lock = threading.Lock()

    def compute():
        with calls_lock:
            calls[0] += 1
        entered.set()
        release.wait(timeout=5.0)
        return ({"projects": [{"id": "p1"}], "scoped_session_ids": []}, "p1")

    results: list = []

    def worker():
        results.append(project_tree.cached_project_tree(("sig", 1), compute, ttl_s=10.0))

    threads = [threading.Thread(target=worker) for _ in range(5)]
    for t in threads:
        t.start()
    assert entered.wait(timeout=5.0)
    time.sleep(0.05)
    release.set()
    for t in threads:
        t.join(timeout=5.0)

    assert calls[0] == 1
    assert len(results) == 5
    # Verify deep-copy isolation: mutating one caller's result never corrupts cached copy.
    results[0][0]["projects"].append({"id": "mutated"})
    fresh = project_tree.cached_project_tree(("sig", 1), compute, ttl_s=10.0)
    assert calls[0] == 1
    assert fresh[0]["projects"] == [{"id": "p1"}]
    project_tree.invalidate_cache()


def test_get_session_messages_http_response_vs_direct_coroutine(tmp_path, monkeypatch):
    """HTTP requests receive a pre-serialized JSON Response built off-loop, while direct
    in-process coroutine callers still receive the dict payload."""
    from fastapi import FastAPI
    from fastapi.responses import Response
    from starlette.testclient import TestClient
    from hermes_cli.web_routers import sessions as sessions_router

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    with open_persistence(profile_scope(home=tmp_path)) as db:
        seed_session(db, "s-http", "desktop", title="HTTP test")
        seed_messages(db, "s-http", {"role": "user", "content": "hello"}, {"role": "assistant", "content": "world"})

    # Direct coroutine call returns dict (preserving test_session_tool_output_previews contract).
    direct = asyncio.run(sessions_router.get_session_messages(
        "s-http", limit=120, offset=0, order="latest", include_compacted=True,
        inline_images=True, tool_preview_chars=2048, image_refs=False, replay_fields=True,
    ))
    assert isinstance(direct, dict)
    assert direct["session_id"] == "s-http"
    assert [m["content"] for m in direct["messages"]] == ["hello", "world"]

    # HTTP route returns pre-encoded application/json Response with identical JSON body.
    app = FastAPI()
    app.include_router(sessions_router.manage_router)
    with TestClient(app) as client:
        resp = client.get("/api/sessions/s-http/messages?limit=120&order=latest&include_compacted=true&tool_preview_chars=2048")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("application/json")
    body = resp.json()
    assert body["session_id"] == "s-http"
    assert [m["content"] for m in body["messages"]] == ["hello", "world"]


def test_single_step_preserves_unlisted_real_blob_quoted_cols_and_data_error_fallback():
    """fetch_rows_single_step is bit-exact for unlisted REAL & BLOB columns, quotes special
    column identifiers, and falls back to .fetchall() on SQLITE_LIMIT_LENGTH (sqlite3.DataError)."""
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute('CREATE TABLE t (id INTEGER PRIMARY KEY, "export tag" TEXT, raw BLOB, score REAL, extra REAL)')
    exact_real = 1.2345678901234567
    conn.execute(
        'INSERT INTO t VALUES (1, ?, ?, ?, ?)',
        ("tag-val", b"\x00\xfe\xab", exact_real, exact_real),
    )
    cols = ("id", "export tag", "raw", "score", "extra")
    select_sql = f"SELECT {', '.join(tool_preview._quote_ident(c) for c in cols)} FROM t ORDER BY id"
    rows = tool_preview.fetch_rows_single_step(conn, select_sql, (), cols)
    assert len(rows) == 1
    assert rows[0]["export tag"] == "tag-val"
    assert rows[0]["raw"] == b"\x00\xfe\xab"
    assert rows[0]["score"] == exact_real
    assert rows[0]["extra"] == exact_real

    # Force SQLITE_LIMIT_LENGTH DataError on the JSON aggregate: must fall back cleanly to .fetchall().
    for i in range(2, 15):
        conn.execute('INSERT INTO t VALUES (?, ?, ?, ?, ?)', (i, "x" * 200, b"", 1.0, 2.0))
    conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 1000)
    try:
        fallback_rows = tool_preview.fetch_rows_single_step(conn, select_sql, (), cols)
    finally:
        conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 1_000_000_000)
    assert len(fallback_rows) == 14


def test_lineage_visible_rev_reclassified_to_internal_and_uncommitted_tx_not_published(tmp_path):
    """(1) Reclassifying a visible lineage to internal drops its visible_rev marker so later appends
    appear; (2) a read inside a caller-owned write tx that rolls back never poisons _projections."""
    lineage_page._projections.clear()
    tool_preview.clear_table_columns_cache()
    try:
        with open_persistence(profile_scope(home=tmp_path)) as db:
            seed_session(db, "seg-a", "desktop", title="Desktop Chat")
            seed_messages(db, "seg-a", {"role": "user", "content": "one"})
            db.sessions.end("seg-a", "compression")
            db.sessions.create(NewSession("seg-b", "desktop", parent_session_id="seg-a"))
            seed_messages(db, "seg-b", {"role": "assistant", "content": "two"})

            req = TranscriptRead(view=TranscriptView.DISPLAY, limit=120, offset=0, latest=True, include_lineage=True)
            # Warm visible lineage projection.
            assert [r.as_wire_row()["content"] for r in db.messages.read_transcript("seg-b", req)] == ["one", "two"]

            # Test uncommitted write transaction rollback: read inside BEGIN .. ROLLBACK must not publish.
            holder = raw_holder(db)
            conn = holder._conn
            assert conn is not None
            conn.execute("BEGIN IMMEDIATE")
            holder._snapshot_pins.conn = conn
            try:
                conn.execute("UPDATE messages SET active = 0, compacted = 0 WHERE content = 'two'")
                tx_rows = db.messages.read_transcript("seg-b", req)
                assert [r.as_wire_row()["content"] for r in tx_rows] == ["one"]
            finally:
                holder._snapshot_pins.conn = None
                conn.execute("ROLLBACK")
            # Commit an unrelated visible change, then read: rolled-back row 'two' must still be visible!
            db.sessions.set_title("seg-a", "Desktop Chat Renamed")
            assert [r.as_wire_row()["content"] for r in db.messages.read_transcript("seg-b", req)] == ["one", "two"]

            # Reclassify both segments to internal ('oneshot') -> subsequent read must drop visible_rev
            # so a later append is never hidden behind a stale visible_rev counter.
            conn.execute("UPDATE sessions SET source = 'oneshot' WHERE id IN ('seg-a', 'seg-b')")
            conn.commit()
            assert [r.as_wire_row()["content"] for r in db.messages.read_transcript("seg-b", req)] == ["one", "two"]
            db.messages.append("seg-b", NewMessage.from_live({"role": "user", "content": "three"}))
            assert [r.as_wire_row()["content"] for r in db.messages.read_transcript("seg-b", req)] == ["one", "two", "three"]
    finally:
        lineage_page._projections.clear()
        tool_preview.clear_table_columns_cache()


def test_listing_memo_and_project_tree_clear_fences_inflight_builders():
    """Calling clear()/invalidate_cache() while a singleflight builder is active prevents
    post-clear callers from joining the stale flight and prevents the stale flight from caching."""
    from tui_gateway import project_tree

    project_tree.invalidate_cache()
    entered = threading.Event()
    release = threading.Event()
    gen = [0]

    def compute():
        gen[0] += 1
        my_gen = gen[0]
        if my_gen == 1:
            entered.set()
            release.wait(timeout=5.0)
        return ({"gen": my_gen}, None)

    out1: list = []
    t1 = threading.Thread(target=lambda: out1.append(project_tree.cached_project_tree(("k",), compute, ttl_s=10.0)))
    t1.start()
    assert entered.wait(timeout=5.0)

    # Invalidate mid-flight: a new caller must NOT join flight 1 and must run fresh compute (gen=2).
    project_tree.invalidate_cache()
    out2 = project_tree.cached_project_tree(("k",), compute, ttl_s=10.0)
    assert out2 == ({"gen": 2}, None)

    # Now release flight 1: it must NOT overwrite gen=2 in the cache!
    release.set()
    t1.join(timeout=5.0)
    assert out1 == [({"gen": 1}, None)]
    assert project_tree.cached_project_tree(("k",), compute, ttl_s=10.0) == ({"gen": 2}, None)
    project_tree.invalidate_cache()


def test_visible_store_signature_moves_on_cron_activity(tmp_path):
    """A new cron session becoming newest moves visible_store_signature immediately (no stale roster)."""
    from tui_gateway.profile_roster_cache import visible_store_signature

    with open_persistence(profile_scope(home=tmp_path)) as db:
        seed_session(db, "s-human", "desktop", title="Human")
        with open_persistence_reader(tmp_path) as ro1:
            sig1 = visible_store_signature(ro1)
        assert sig1 is not None
        seed_session(db, "s-cron", "cron", title="Cron tick")
        with open_persistence_reader(tmp_path) as ro2:
            sig2 = visible_store_signature(ro2)
        assert sig2 is not None
        assert sig2 != sig1


