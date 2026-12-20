"""Regression tests for post-cutover Bot Chat switch_lookup, lineage_page per-lineage fast path,
and Desktop sidebar scan/memo fixes (t_073c4e72).
"""
from __future__ import annotations

import json
import shutil
import threading

from hermes_cli.sqlite_safe_read import has_live_connection, offline_file_access
from hermes_cli import web_server_sessions as wss
from hermes_cli.web_routers import profiles as rt_profiles
from persistence.conversation.sessions import SessionCountQuery
from persistence.sqlite import _registry
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store import (
    lineage_page, lineage_revision, listing_memo, local, messages, sessions,
)
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session
from tui_gateway import server as tui_srv


def _seed_msg(holder: StoreHolder, sid: str, role: str, content: str, *, ts: float = 1700000000.0, **extra):
    messages.append_messages_batch(holder, sid, [{"role": role, "content": content, "timestamp": ts, **extra}])


# ── 1A. Bounded RO Reader Pool ───────────────────────────────────────────────


def test_ro_reader_pool_reuses_handle_and_stays_disposable(tmp_path):
    """Pooled RO readers eliminate per-RPC open/close while preserving inode swap,
    concurrent exclusivity, has_live_connection/offline_file_access transparency, and close_all_under."""
    wss.clear_ro_reader_pool()
    db_path = tmp_path / "state.db"
    with open_persistence(profile_scope(home=tmp_path)) as writer:
        seed_session(writer, "s-before", "desktop")

    # 1) Reuse on sequential borrows
    with wss._borrow_ro_session_db(db_path) as first:
        h1 = first.sessions._store.holder()
        assert has_live_connection(db_path) is True
        assert [r["id"] for r in wss._session_rows(first, limit=10)] == ["s-before"]
    with wss._borrow_ro_session_db(db_path) as second:
        h2 = second.sessions._store.holder()
        assert h2 is h1

    # 2) Concurrent borrows get distinct handles (exclusive checkout)
    holders: list[object] = []
    barrier = threading.Barrier(2)

    def _borrow_concurrent():
        with wss._borrow_ro_session_db(db_path) as st:
            holders.append(st.sessions._store.holder())
            barrier.wait(timeout=5)

    threads = [threading.Thread(target=_borrow_concurrent) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert len(holders) == 2 and holders[0] is not holders[1]

    # 3) has_live_connection and offline_file_access automatically drain idle pooled readers
    assert has_live_connection(db_path) is False
    with wss._borrow_ro_session_db(db_path):
        pass
    with offline_file_access(db_path, what="forensic-backup"):
        pass

    # 4) Replaced state.db (unlink + copy2) is observed immediately
    with wss._borrow_ro_session_db(db_path) as warm:
        assert [r["id"] for r in wss._session_rows(warm, limit=10)] == ["s-before"]
    recovered_dir = tmp_path / "recovered"
    recovered_dir.mkdir()
    with open_persistence(profile_scope(home=recovered_dir)) as rebuilt:
        seed_session(rebuilt, "s-after", "desktop")
    for suffix in ("-wal", "-shm"):
        sidecar = db_path.with_name(db_path.name + suffix)
        if sidecar.exists():
            sidecar.unlink()
    db_path.unlink()
    shutil.copy2(recovered_dir / "state.db", db_path)

    with wss._borrow_ro_session_db(db_path) as fresh:
        assert [r["id"] for r in wss._session_rows(fresh, limit=10)] == ["s-after"]

    # 5) Sweep generation fence: a reader checked out BEFORE close_all_under must NOT re-enter the pool
    with wss._borrow_ro_session_db(db_path) as borrowed:
        h_swept = borrowed.sessions._store.holder(reacquire=False)
        assert _registry.close_all_under(tmp_path) >= 0
    assert h_swept is not None and h_swept._conn is None
    with wss._RO_POOL_LOCK:
        assert wss._ro_canonical(db_path) not in wss._RO_POOL


def test_tui_profile_db_propagates_exceptions_to_ro_pool(tmp_path, monkeypatch):
    """Exceptions raised inside `with _profile_db(..., read_only=True)` must dispose the borrowed handle."""
    wss.clear_ro_reader_pool()
    with open_persistence(profile_scope(home=tmp_path)) as writer:
        seed_session(writer, "s-err", "desktop")

    monkeypatch.setattr(tui_srv, "_profile_home", lambda _p: tmp_path)
    monkeypatch.setattr(tui_srv, "_bootstrap_served_profile_store", lambda _d: None)
    db_path = tmp_path / "state.db"

    held = None
    try:
        with tui_srv._profile_db({"profile": "other"}, read_only=True) as db:
            held = db.sessions._store.holder(reacquire=False)
            raise RuntimeError("boom inside rpc")
    except RuntimeError:
        pass
    assert held is not None and held._conn is None
    with wss._RO_POOL_LOCK:
        assert wss._ro_canonical(db_path) not in wss._RO_POOL


def test_ro_reader_pool_respects_monkeypatch(tmp_path, monkeypatch):
    wss.clear_ro_reader_pool()
    db_path = tmp_path / "state.db"
    calls = []

    class _Dummy:
        closed = False

        def close(self):
            self.closed = True

    dummy = _Dummy()

    def _fake_open(path, *, read_only=True):
        calls.append((path, read_only))
        return dummy

    monkeypatch.setattr(wss, "_open_session_db_at_path", _fake_open)
    with wss._borrow_ro_session_db(db_path) as st:
        assert st is dummy
    assert calls == [(db_path, True)]
    assert dummy.closed is True


# ── 1B. display_message_count Tier 1 (lineage_rev) & Tier 2 (covering stamp) ─


def test_display_message_count_stamp_cache_hits_and_invalidates(tmp_path):
    """Warm display_message_count skips heap scans via Tier 1 (lineage_revision) and Tier 2
    (covering-index fallback when triggers absent), invalidating on every transcript mutation."""
    messages.clear_display_count_cache()
    holder = StoreHolder(tmp_path / "state.db")
    try:
        sessions.create_session(holder, "bot-1", source="desktop")
        assert holder._conn is not None
        holder._conn.execute("UPDATE sessions SET title = 'Bot Chat' WHERE id = 'bot-1'")
        holder._conn.commit()
        _seed_msg(holder, "bot-1", "user", "hello", ts=1700000001.0)
        _seed_msg(holder, "bot-1", "assistant", "world", ts=1700000002.0)

        sql_log: list[str] = []
        with holder._read_ctx() as conn:
            conn.set_trace_callback(sql_log.append)

        assert messages.display_message_count(holder, "bot-1") == 2
        assert len([s for s in sql_log if "SELECT DISTINCT " in s and "display_order" in s and "FROM messages" in s]) == 1

        # Second call hits Tier 1 (lineage_revision_token): zero heap scan and zero messages index scan
        sql_log.clear()
        assert messages.display_message_count(holder, "bot-1") == 2
        assert [s for s in sql_log if "FROM messages" in s] == []

        # Append invalidates
        _seed_msg(holder, "bot-1", "user", "next", ts=1700000003.0)
        assert messages.display_message_count(holder, "bot-1") == 3

        # Rewind (active=0) invalidates
        holder._conn.execute("UPDATE messages SET active = 0 WHERE session_id = 'bot-1' AND content = 'next'")
        holder._conn.commit()
        assert messages.display_message_count(holder, "bot-1") == 2

        # In-place display_metadata model_only rewrite (triggers transcript_revision) invalidates
        holder._conn.execute(
            "UPDATE messages SET display_metadata = ? WHERE session_id = 'bot-1' AND content = 'hello'",
            (json.dumps({"model_only": True}),),
        )
        holder._conn.commit()
        assert messages.display_message_count(holder, "bot-1") == 1

        # Uncommitted write on holder._conn must not poison cache for readers (WAL isolation)
        holder._conn.execute("BEGIN")
        holder._conn.execute(
            "INSERT INTO messages(session_id, role, content, timestamp, active, compacted, display_order)"
            " VALUES('bot-1', 'user', 'uncommitted', 1700000099.0, 1, 0, 99)"
        )
        assert messages.display_message_count(holder, "bot-1") == 1
        holder._conn.execute("ROLLBACK")
        assert messages.display_message_count(holder, "bot-1") == 1

        # Drop lineage_revision triggers -> safely bypasses cache and runs count_sql directly
        lineage_revision.drop_lineage_revision_triggers(holder._conn.cursor())
        holder._conn.commit()
        messages.clear_display_count_cache()
        sql_log.clear()
        assert messages.display_message_count(holder, "bot-1") == 1
        assert len([s for s in sql_log if "SELECT DISTINCT " in s and "display_order" in s and "FROM messages" in s]) == 1
        sql_log.clear()
        assert messages.display_message_count(holder, "bot-1") == 1
        assert len([s for s in sql_log if "SELECT DISTINCT " in s and "display_order" in s and "FROM messages" in s]) == 1
    finally:
        holder.close()


def test_lineage_revision_guards_delegate_toggle_delete_recreate_rowid_and_receipt_replace(tmp_path):
    """Covers adversarial edge cases: _delegate_from null->val->null, delete+recreate tombstone,
    message id mutation, INSERT OR REPLACE shrinking a multi-segment receipt, and rev/srev memo coexistence."""
    messages.clear_display_count_cache()
    lineage_page._projections.clear()
    listing_memo.clear()
    holder = StoreHolder(tmp_path / "state.db")
    try:
        assert holder._conn is not None
        # 1) _delegate_from: null -> "p1" -> null at same offset MUST invalidate cached count
        sessions.create_session(holder, "del-1", source="desktop", model_config={"_delegate_from": None})
        _seed_msg(holder, "del-1", "user", "m1", ts=1700000001.0)
        assert messages.display_message_count(holder, "del-1") == 1
        holder._conn.execute(
            "UPDATE sessions SET model_config = ? WHERE id = 'del-1'",
            (json.dumps({"_delegate_from": "p1"}),),
        )
        holder._conn.commit()
        _seed_msg(holder, "del-1", "assistant", "m2-while-delegate", ts=1700000002.0)
        holder._conn.execute(
            "UPDATE sessions SET model_config = ? WHERE id = 'del-1'",
            (json.dumps({"_delegate_from": None}),),
        )
        holder._conn.commit()
        assert messages.display_message_count(holder, "del-1") == 2

        # 2) Delete + recreate same session_id MUST bump lineage_delete_epoch so cache never collides
        sessions.create_session(holder, "reborn", source="desktop")
        _seed_msg(holder, "reborn", "user", "visible-row", ts=1700000010.0)
        assert messages.display_message_count(holder, "reborn") == 1
        holder._conn.execute("DELETE FROM messages WHERE session_id = 'reborn'")
        holder._conn.execute("DELETE FROM sessions WHERE id = 'reborn'")
        holder._conn.commit()
        sessions.create_session(holder, "reborn", source="desktop")
        holder._conn.execute(
            "INSERT INTO messages(session_id, role, content, timestamp, active, compacted, display_order, display_metadata)"
            " VALUES('reborn', 'user', 'hidden', 1700000011.0, 1, 0, 1, ?)",
            (json.dumps({"model_only": True}),),
        )
        holder._conn.commit()
        assert messages.display_message_count(holder, "reborn") == 0

        # 3) UPDATE messages SET id = ... MUST invalidate lineage_page Tier 1B
        sessions.create_session(holder, "id-1", source="desktop")
        _seed_msg(holder, "id-1", "user", "first", ts=1700000020.0)
        _seed_msg(holder, "id-1", "assistant", "second", ts=1700000021.0)
        p_before = messages.get_messages(holder, "id-1", include_compacted=True, include_ancestors=True, limit=1, latest=True)
        assert [r["content"] for r in p_before] == ["second"]
        first_id = holder._conn.execute("SELECT id FROM messages WHERE session_id = 'id-1' AND content = 'first'").fetchone()[0]
        holder._conn.execute("UPDATE messages SET id = id + 10000, display_order = 999 WHERE id = ?", (first_id,))
        holder._conn.commit()
        p_after = messages.get_messages(holder, "id-1", include_compacted=True, include_ancestors=True, limit=1, latest=True)
        assert [r["content"] for r in p_after] == ["first"]

        # 4) INSERT OR REPLACE shrinking a multi-segment local-policy receipt to 1 segment MUST bump local_lineage_revision
        sessions.create_session(holder, "r-old", source="desktop")
        sessions.create_session(holder, "r-new", source="desktop")
        holder._conn.execute("UPDATE sessions SET end_reason = 'session_reset' WHERE id = 'r-old'")
        holder._conn.execute(
            "INSERT OR REPLACE INTO state_meta(key, value) VALUES(?, ?)",
            (local.POLICY_PREFIX + "r-old", json.dumps({"session_id": "r-old", "lineage": ["r-old", "r-new"]})),
        )
        holder._conn.commit()
        rev1 = lineage_revision.sessions_and_lineage_revision(holder._conn, holder=holder)
        holder._conn.execute(
            "INSERT OR REPLACE INTO state_meta(key, value) VALUES(?, ?)",
            (local.POLICY_PREFIX + "r-old", json.dumps({"session_id": "r-old", "lineage": ["r-old"]})),
        )
        holder._conn.commit()
        rev2 = lineage_revision.sessions_and_lineage_revision(holder._conn, holder=holder)
        assert rev1 is not None and rev2 is not None and rev2 != rev1
    finally:
        holder.close()

    # 5) listing_memo "rev" (visible_only) and "srev" (sessions_only) must coexist without evicting each other
    listing_memo.clear()
    wss.clear_ro_reader_pool()
    with wss._borrow_ro_session_db(tmp_path / "state.db") as reader:
        q_vis = SessionCountQuery(exclude_sources=("kanban", "tool", "oneshot", "cron"), min_message_count=0, exclude_children=True)
        q_sess = SessionCountQuery(exclude_sources=("cron",), min_message_count=0, exclude_children=True)
        c_vis1 = reader.sessions.count_sessions(q_vis)
        c_sess1 = reader.sessions.count_sessions(q_sess)
        before = listing_memo.stats()
        assert reader.sessions.count_sessions(q_vis) == c_vis1
        assert reader.sessions.count_sessions(q_sess) == c_sess1
        after = listing_memo.stats()
        hits_delta = sum(v for k, v in after.items() if k[2] == "hit") - sum(v for k, v in before.items() if k[2] == "hit")
        assert hits_delta == 2


# ── 2. lineage_page Per-Lineage Fast Path + Covering-Index Stamp ─────────────


def test_lineage_page_per_lineage_fast_path_survives_unrelated_visible_writes(tmp_path):
    """Unrelated visible-session writes bump store-wide visible_list_revision, but Tier 1B
    per-lineage revision verification skips _STAMP_SQL/_COVERING_STAMP_SQL completely,
    and still invalidates on writes, rewinds, or internal round-trips on this lineage."""
    lineage_page._projections.clear()
    holder = StoreHolder(tmp_path / "state.db")
    try:
        sessions.create_session(holder, "seg-1", source="desktop")
        assert holder._conn is not None
        holder._conn.execute("UPDATE sessions SET title = 'Bot Chat' WHERE id = 'seg-1'")
        holder._conn.commit()
        _seed_msg(holder, "seg-1", "user", "m1", ts=1700000001.0)
        _seed_msg(holder, "seg-1", "assistant", "a1", ts=1700000002.0)
        sessions.create_session(holder, "seg-2", source="desktop", parent_session_id="seg-1")
        holder._conn.execute("UPDATE sessions SET end_reason = 'compression' WHERE id = 'seg-1'")
        holder._conn.commit()
        _seed_msg(holder, "seg-2", "user", "m2", ts=1700000003.0)
        _seed_msg(holder, "seg-2", "assistant", "a2", ts=1700000004.0)

        # Warm the lineage projection
        page0 = messages.get_messages(holder, "seg-2", include_compacted=True, include_ancestors=True, limit=10, latest=True)
        assert [r["content"] for r in page0] == ["m1", "a1", "m2", "a2"]

        # Unrelated visible session writes -> bumps store-wide visible_list_revision!
        sessions.create_session(holder, "other-visible", source="telegram")
        _seed_msg(holder, "other-visible", "user", "ping from telegram", ts=1700000010.0)

        sql_log: list[str] = []
        with holder._read_ctx() as conn:
            conn.set_trace_callback(sql_log.append)

        # Next read of Bot Chat lineage must NOT run _STAMP_SQL or _COVERING_STAMP_SQL!
        page1 = messages.get_messages(holder, "seg-2", include_compacted=True, include_ancestors=True, limit=10, latest=True)
        assert [r["content"] for r in page1] == ["m1", "a1", "m2", "a2"]
        stamp_queries = [s for s in sql_log if "SUM(CASE WHEN active = 1" in s]
        assert stamp_queries == [], f"Unexpected full-lineage stamp scan after unrelated write: {stamp_queries}"

        # Write to THIS lineage MUST invalidate Tier 1B and be observed immediately
        _seed_msg(holder, "seg-2", "user", "m3-live", ts=1700000020.0)
        page2 = messages.get_messages(holder, "seg-2", include_compacted=True, include_ancestors=True, limit=10, latest=True)
        assert [r["content"] for r in page2] == ["m1", "a1", "m2", "a2", "m3-live"]

        # Rewind on THIS lineage MUST invalidate Tier 1B
        holder._conn.execute("UPDATE messages SET active = 0 WHERE session_id = 'seg-2' AND content = 'm3-live'")
        holder._conn.commit()
        page3 = messages.get_messages(holder, "seg-2", include_compacted=True, include_ancestors=True, limit=10, latest=True)
        assert [r["content"] for r in page3] == ["m1", "a1", "m2", "a2"]

        # Non-internal -> internal -> mutate -> non-internal round-trip MUST bump lineage_rev via sessions_lineage_rev_v1_update
        sessions.create_session(holder, "rt-1", source="desktop")
        _seed_msg(holder, "rt-1", "user", "before-rt", ts=1700000030.0)
        assert [r["content"] for r in messages.get_messages(holder, "rt-1", include_compacted=True, include_ancestors=True, limit=10, latest=True)] == ["before-rt"]
        holder._conn.execute("UPDATE sessions SET source = 'kanban' WHERE id = 'rt-1'")
        holder._conn.commit()
        _seed_msg(holder, "rt-1", "assistant", "during-internal", ts=1700000031.0)
        holder._conn.execute("UPDATE sessions SET source = 'desktop' WHERE id = 'rt-1'")
        holder._conn.commit()
        assert [r["content"] for r in messages.get_messages(holder, "rt-1", include_compacted=True, include_ancestors=True, limit=10, latest=True)] == ["before-rt", "during-internal"]

        # Session delete cleans up state_meta lineage_rev:<id>
        assert holder._conn.execute("SELECT 1 FROM state_meta WHERE key = 'lineage_rev:seg-2'").fetchone() is not None
        holder._conn.execute("DELETE FROM messages WHERE session_id = 'seg-2'")
        holder._conn.execute("DELETE FROM sessions WHERE id = 'seg-2'")
        holder._conn.commit()
        assert holder._conn.execute("SELECT 1 FROM state_meta WHERE key = 'lineage_rev:seg-2'").fetchone() is None
    finally:
        holder.close()


def test_lineage_page_covering_stamp_matches_legacy_stamp_when_triggers_absent(tmp_path):
    """On an unmigrated store lacking lineage_revision triggers, Tier 2 uses _COVERING_STAMP_SQL
    and matches _STAMP_SQL identically."""
    lineage_page._projections.clear()
    holder = StoreHolder(tmp_path / "state.db")
    try:
        sessions.create_session(holder, "s1", source="desktop")
        _seed_msg(holder, "s1", "user", "u1", ts=1700000001.0)
        _seed_msg(holder, "s1", "assistant", "a1", ts=1700000002.0)
        sessions.create_session(holder, "s2", source="desktop", parent_session_id="s1")
        assert holder._conn is not None
        holder._conn.execute("UPDATE sessions SET end_reason = 'compression' WHERE id = 's1'")
        lineage_revision.drop_lineage_revision_triggers(holder._conn.cursor())
        holder._conn.commit()
        _seed_msg(holder, "s2", "user", "u2", ts=1700000003.0)

        ids = ("s1", "s2")
        marks = lineage_page._marks(ids)
        with holder._read_ctx() as conn:
            orig = tuple(conn.execute(lineage_page._STAMP_SQL.format(ids=marks), ids * lineage_page._STAMP_PARTS).fetchone())
            cov = tuple(conn.execute(
                lineage_page._COVERING_STAMP_SQL.format(ids=marks), ids * lineage_page._COVERING_STAMP_PARTS
            ).fetchone())
        assert cov == orig

        # Warm then bump unrelated visible session -> must use _COVERING_STAMP_SQL (idx_messages_display_page)
        messages.get_messages(holder, "s2", include_compacted=True, include_ancestors=True, limit=10, latest=True)
        sessions.create_session(holder, "other", source="telegram")
        _seed_msg(holder, "other", "user", "hi", ts=1700000050.0)

        sql_log: list[str] = []
        with holder._read_ctx() as conn:
            conn.set_trace_callback(sql_log.append)
        page = messages.get_messages(holder, "s2", include_compacted=True, include_ancestors=True, limit=10, latest=True)
        assert [r["content"] for r in page] == ["u1", "a1", "u2"]
        assert any("INDEXED BY idx_messages_display_page" in s for s in sql_log)
    finally:
        holder.close()


# ── 3. Sidebar SQL, Local Lineage Cache, Sessions-Only Memo, Single-Flight ───


def test_sidebar_count_sessions_memoizes_inside_racy_wal_window_and_invalidates(tmp_path):
    """count_sessions with visible_only=False (explicit exclude_sources omitting kanban/oneshot)
    hits listing_memo via sessions_and_lineage_revision even right after a messages WAL write,
    and invalidates immediately on a sessions or multi-segment receipt write."""
    listing_memo.clear()
    wss.clear_ro_reader_pool()
    with open_persistence(profile_scope(home=tmp_path)) as writer:
        seed_session(writer, "desk-1", "desktop")
        seed_session(writer, "kb-1", "kanban")
        _seed_msg(writer.sessions._store.holder(), "desk-1", "user", "hi")
        _seed_msg(writer.sessions._store.holder(), "kb-1", "user", "job")

    # Explicit exclude_sources omitting kanban/oneshot/tool -> visible_only=False!
    q = SessionCountQuery(exclude_sources=("cron", "telegram"), min_message_count=1, exclude_children=True)
    db_path = tmp_path / "state.db"

    with wss._borrow_ro_session_db(db_path) as reader:
        assert reader.sessions.count_sessions(q) == 2
        # Immediately (inside 2 s RACY_MTIME_WINDOW_NS!) repeat: must hit listing_memo!
        before_stats = listing_memo.stats()
        assert reader.sessions.count_sessions(q) == 2
        after_stats = listing_memo.stats()
        hits_before = sum(v for k, v in before_stats.items() if k[2] == "hit")
        hits_after = sum(v for k, v in after_stats.items() if k[2] == "hit")
        assert hits_after == hits_before + 1

    # Add a new session -> must invalidate immediately
    with open_persistence(profile_scope(home=tmp_path)) as writer:
        seed_session(writer, "desk-2", "desktop")
        _seed_msg(writer.sessions._store.holder(), "desk-2", "user", "hi2")

    with wss._borrow_ro_session_db(db_path) as reader:
        assert reader.sessions.count_sessions(q) == 3

    # Add a multi-segment local-policy reset receipt superseding desk-1 -> must invalidate immediately!
    with open_persistence(profile_scope(home=tmp_path)) as writer:
        holder = writer.sessions._store.holder()
        assert holder._conn is not None
        holder._conn.execute("UPDATE sessions SET end_reason = 'session_reset' WHERE id = 'desk-1'")
        holder._conn.execute(
            "INSERT INTO state_meta(key, value) VALUES(?, ?)",
            (local.POLICY_PREFIX + "desk-1", json.dumps({"session_id": "desk-1", "lineage": ["desk-1", "desk-2"]})),
        )
        holder._conn.commit()

    with wss._borrow_ro_session_db(db_path) as reader:
        assert reader.sessions.count_sessions(q) == 2


def test_sidebar_list_sessions_rich_compression_voice_and_local_lineage_snapshot_reuse(tmp_path):
    """Optimized chain seed + flat _sql_freshest_of + _fast_json_extract preserve compression-chain
    recency ranking and _voice_chat admission, and indexed local_lineage_index reuses its snapshot."""
    holder = StoreHolder(tmp_path / "state.db")
    try:
        # Root compressed to child whose message is newer than standalone session
        sessions.create_session(holder, "root-a", source="desktop")
        _seed_msg(holder, "root-a", "user", "old", ts=1700000100.0)
        sessions.create_session(holder, "standalone-b", source="desktop")
        _seed_msg(holder, "standalone-b", "user", "mid", ts=1700000200.0)
        sessions.create_session(holder, "voice-only", source="desktop", model_config={"_voice_chat": True})
        sessions.create_session(holder, "child-a", source="desktop", parent_session_id="root-a")
        assert holder._conn is not None
        holder._conn.execute("UPDATE sessions SET end_reason = 'compression', last_activity_at = 1700000100.0 WHERE id = 'root-a'")
        holder._conn.execute("UPDATE sessions SET last_activity_at = 1700000200.0 WHERE id = 'standalone-b'")
        holder._conn.execute("UPDATE sessions SET last_activity_at = 1700000050.0, started_at = 1700000050.0 WHERE id = 'voice-only'")
        holder._conn.execute("UPDATE sessions SET last_activity_at = 1700000150.0 WHERE id = 'child-a'")
        holder._conn.commit()
        # Message in child-a lags last_activity_at -> must still rank Chain A above Solo B!
        _seed_msg(holder, "child-a", "user", "newest", ts=1700000500.0)

        rows = sessions.list_sessions_rich(
            holder, limit=10, min_message_count=1, order_by_last_active=True, compact_rows=True,
            recent_candidates=256,
        )
        assert [r["id"] for r in rows] == ["child-a", "standalone-b", "voice-only"]
        assert rows[0]["_lineage_root_id"] == "root-a"

        # Verify indexed local_lineage_index is only queried once across list + count on unchanged snapshot
        sql_log: list[str] = []
        with holder._read_ctx() as conn:
            conn.set_trace_callback(sql_log.append)
        sessions.list_sessions_rich(holder, limit=10, min_message_count=1, order_by_last_active=True, compact_rows=True)
        sessions.session_count(holder, min_message_count=1, exclude_children=True)
        receipt_seeks = [s for s in sql_log if "FROM state_meta" in s and "json_array_length" in s]
        assert len(receipt_seeks) <= 1
    finally:
        holder.close()


def test_profiles_sessions_payload_singleflight_cache_visible_immunity_and_invalidation(tmp_path, monkeypatch):
    """GET /api/profiles/sessions payload caches per DB fingerprint, stays warm across internal
    kanban writes on visible-only scopes, and invalidates immediately on visible writes."""
    wss.clear_ro_reader_pool()
    rt_profiles._sidebar_profile_cache_clear()

    with open_persistence(profile_scope(home=tmp_path)) as writer:
        seed_session(writer, "s1", "desktop")
        _seed_msg(writer.sessions._store.holder(), "s1", "user", "hello")

    monkeypatch.setattr(rt_profiles, "_profile_targets", lambda _label: [("default", tmp_path)])
    monkeypatch.setattr(rt_profiles, "_cron_profile_home", lambda p: ("default", tmp_path))
    monkeypatch.setattr(rt_profiles, "_scoped_profile_targets", lambda _label, _p: [("default", tmp_path)])

    builds = 0
    real_build = rt_profiles._build_profiles_sessions_payload

    def _counting_build(**kwargs):
        nonlocal builds
        builds += 1
        return real_build(**kwargs)

    monkeypatch.setattr(rt_profiles, "_build_profiles_sessions_payload", _counting_build)

    # 1) Non-visible scope (kanban not excluded) caches while DB unchanged and invalidates on write
    p1 = rt_profiles._profiles_sessions_payload(limit=40, min_messages=1, profile="default", exclude_sources="cron,telegram")
    p2 = rt_profiles._profiles_sessions_payload(limit=40, min_messages=1, profile="default", exclude_sources="cron,telegram")
    assert builds == 1
    assert p1["total"] == 1 and p2["total"] == 1

    with open_persistence(profile_scope(home=tmp_path)) as writer:
        seed_session(writer, "s2", "desktop")
        _seed_msg(writer.sessions._store.holder(), "s2", "user", "hello2")

    p3 = rt_profiles._profiles_sessions_payload(limit=40, min_messages=1, profile="default", exclude_sources="cron,telegram")
    assert builds == 2
    assert p3["total"] == 2

    # 2) Visible-only scope (excludes kanban/tool/oneshot/cron, matching Desktop's sidebar recents):
    #    internal kanban and cron WAL writes must NOT bust the cached sidebar payload!
    vis_excl = "kanban,tool,oneshot,cron"
    v1 = rt_profiles._profiles_sessions_payload(limit=40, min_messages=1, profile="default", exclude_sources=vis_excl)
    assert builds == 3 and v1["total"] == 2

    with open_persistence(profile_scope(home=tmp_path)) as writer:
        seed_session(writer, "kb-bg", "kanban")
        _seed_msg(writer.sessions._store.holder(), "kb-bg", "user", "worker noise")
        seed_session(writer, "cron-bg", "cron")
        _seed_msg(writer.sessions._store.holder(), "cron-bg", "user", "cron tick")

    v2 = rt_profiles._profiles_sessions_payload(limit=40, min_messages=1, profile="default", exclude_sources=vis_excl)
    assert builds == 3 and v2["total"] == 2

    # Visible write MUST invalidate immediately!
    with open_persistence(profile_scope(home=tmp_path)) as writer:
        seed_session(writer, "s3", "desktop")
        _seed_msg(writer.sessions._store.holder(), "s3", "user", "hello3")

    v3 = rt_profiles._profiles_sessions_payload(limit=40, min_messages=1, profile="default", exclude_sources=vis_excl)
    assert builds == 4 and v3["total"] == 3

    # 3) Default scope (exclude_sources=None -> excludes kanban/tool/oneshot only, keeps cron):
    #    must NOT key on visible_list_revision, so a cron write invalidates immediately!
    d1 = rt_profiles._profiles_sessions_payload(limit=40, min_messages=1, profile="default", exclude_sources=None)
    assert builds == 5 and d1["total"] == 4  # s1, s2, s3, cron-bg

    with open_persistence(profile_scope(home=tmp_path)) as writer:
        seed_session(writer, "cron-bg-2", "cron")
        _seed_msg(writer.sessions._store.holder(), "cron-bg-2", "user", "cron tick 2")

    d2 = rt_profiles._profiles_sessions_payload(limit=40, min_messages=1, profile="default", exclude_sources=None)
    assert builds == 6 and d2["total"] == 5
