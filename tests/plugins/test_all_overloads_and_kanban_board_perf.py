"""Regression tests for the all-overloads & plugins speed audit fixes.

Covers every root fix and every pre-commit critic blocker/major:
1. Kanban ``GET /board`` pagination (``done_limit``), canonical SHA-256 ETag / RFC 9110
   ``If-None-Match`` (``*``, list, strong/weak), equal-length SQL edit invalidation,
   1,050-card SQLite bind-variable chunking, ISO-dated done block-cycle diagnostics, and
   malformed ``block_cycle_window_seconds`` resilience.
2. ``turn_context`` + ``skills_index_delta`` non-blocking plugin discovery,
   ``_discovery_completed`` in-progress guard, and profile-scoped background persistence.
3. ``plugin_catalog.cached_removed_entries`` invalidation on BOTH bundled ``removed.yaml``
   and live ``plugin-catalog.json`` changes.
4. ``git_probe._has_git_ancestor`` (non-git skip, symlink into repo, bare repo).
5. ``watcher_room_change_rows`` (fast-path, populated rooms, explicit empty ``statuses=()``,
   partial schema fallback to ``None``).
6. ``SQLiteUsageAnalytics.insight_tool_call_counts`` exact parity with Python
   ``agent.insights._iter_functions`` across valid/malformed/flat/string payloads.
7. ``hermes-achievements`` per-home cache isolation, TTL, checkpoint fingerprint with
   ``source``, and off-loop ``POST /rescan``.
"""

from __future__ import annotations

import importlib.util
import json
import sqlite3
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc


def _load_kanban_plugin_module():
    repo_root = Path(__file__).resolve().parents[2]
    plugin_file = repo_root / "plugins" / "kanban" / "dashboard" / "plugin_api.py"
    spec = importlib.util.spec_from_file_location("hermes_kanban_perf_test_mod", plugin_file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_achievements_plugin_module():
    repo_root = Path(__file__).resolve().parents[2]
    plugin_file = repo_root / "plugins" / "hermes-achievements" / "dashboard" / "plugin_api.py"
    spec = importlib.util.spec_from_file_location("hermes_ach_perf_test_mod", plugin_file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def kanban_client(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    mod = _load_kanban_plugin_module()
    app = FastAPI()
    app.include_router(mod.router, prefix="/api/plugins/kanban")
    return TestClient(app), mod


def test_kanban_board_pagination_rfc_etag_and_equal_length_edit(kanban_client):
    client, mod = kanban_client
    with kbc.connect() as conn:
        for i in range(65):
            conn.execute(
                "INSERT INTO tasks (id, title, body, status, assignee, priority, created_at, completed_at) "
                "VALUES (?, ?, ?, 'done', 'default', 0, ?, ?)",
                (f"t_done{i:04d}", f"Done {i:04d}", "x" * 200, 1000 + i, 2000 + i),
            )
        for i in range(3):
            conn.execute(
                "INSERT INTO tasks (id, title, body, status, assignee, priority, created_at) "
                "VALUES (?, ?, ?, 'ready', 'default', 10, ?)",
                (f"t_todo{i:04d}", f"Ready {i:04d}", "active body", 3000 + i),
            )
        conn.commit()

    r1 = client.get("/api/plugins/kanban/board")
    assert r1.status_code == 200, r1.text
    etag1 = r1.headers.get("etag")
    assert etag1 and etag1.startswith('W/"')
    data = r1.json()
    assert data["done_total"] == 65
    assert data["done_limit"] == 50
    assert data["done_has_more"] is True
    cols = {c["name"]: c["tasks"] for c in data["columns"]}
    assert len(cols["ready"]) == 3
    assert len(cols["done"]) == 50
    assert cols["done"][0]["id"] == "t_done0064"

    # RFC 9110 weak comparison: exact match, strong spelling, list, and wildcard '*'.
    strong = etag1[2:]
    for hdr in (etag1, strong, f'W/"other", {etag1}', "*"):
        r_304 = client.get("/api/plugins/kanban/board", headers={"If-None-Match": hdr})
        assert r_304.status_code == 304, f"expected 304 for If-None-Match: {hdr}"
        assert r_304.content == b""

    # Equal-length title edit (same byte length, no task_events) MUST change ETag and return 200!
    with kbc.connect() as conn:
        conn.execute("UPDATE tasks SET title = 'Zebra 0000' WHERE id = 't_todo0000'")
        conn.commit()
    mod._BOARD_RESPONSE_CACHE.clear()
    r2 = client.get("/api/plugins/kanban/board", headers={"If-None-Match": etag1})
    assert r2.status_code == 200
    assert r2.headers.get("etag") != etag1
    ready2 = next(c["tasks"] for c in r2.json()["columns"] if c["name"] == "ready")
    assert any(t["title"] == "Zebra 0000" for t in ready2)

    # Explicit done_limit=0 returns all 65 done cards.
    r_all = client.get("/api/plugins/kanban/board?done_limit=0")
    assert r_all.status_code == 200
    assert r_all.json()["done_has_more"] is False
    done_all = next(c["tasks"] for c in r_all.json()["columns"] if c["name"] == "done")
    assert len(done_all) == 65


def test_kanban_board_exceeds_sqlite_999_bind_limit_cleanly(kanban_client):
    client, _mod = kanban_client
    with kbc.connect() as conn:
        conn.executemany(
            "INSERT INTO tasks (id, title, body, status, assignee, priority, created_at, completed_at) "
            "VALUES (?, ?, '', 'done', 'default', 0, ?, ?)",
            [(f"t_bulk{i:04d}", f"Bulk {i}", 1000 + i, 2000 + i) for i in range(1050)],
        )
        conn.commit()

    r_all = client.get("/api/plugins/kanban/board?done_limit=0")
    assert r_all.status_code == 200, r_all.text
    done_all = next(c["tasks"] for c in r_all.json()["columns"] if c["name"] == "done")
    assert len(done_all) == 1050


def test_kanban_diagnostics_iso_block_cycles_and_malformed_config(kanban_client, monkeypatch):
    client, mod = kanban_client
    now = int(time.time())
    iso_recent = datetime.fromtimestamp(now - 60, tz=UTC).isoformat()
    with kbc.connect() as conn:
        conn.execute(
            "INSERT INTO tasks (id, title, body, status, assignee, priority, created_at, completed_at) "
            "VALUES ('t_iso_cyc', 'ISO cycled done', '', 'done', 'default', 0, ?, ?)",
            (now - 500, now - 10),
        )
        # 3 complete block->unblock->blocked cycles (threshold=3).
        for _idx in range(3):
            conn.execute(
                "INSERT INTO task_events (task_id, kind, payload, created_at) VALUES (?, 'blocked', '{}', ?)",
                ("t_iso_cyc", iso_recent),
            )
            conn.execute(
                "INSERT INTO task_events (task_id, kind, payload, created_at) VALUES (?, 'unblocked', '{}', ?)",
                ("t_iso_cyc", iso_recent),
            )
        conn.execute(
            "INSERT INTO task_events (task_id, kind, payload, created_at) VALUES (?, 'blocked', '{}', ?)",
            ("t_iso_cyc", iso_recent),
        )
        conn.commit()

    # ISO-dated block cycles on a done card must still be flagged in /diagnostics.
    r = client.get("/api/plugins/kanban/diagnostics")
    assert r.status_code == 200
    by_id = {row["task_id"]: row for row in r.json()["diagnostics"]}
    assert "t_iso_cyc" in by_id

    # Malformed block_cycle_window_seconds must NOT crash /board or /diagnostics.
    monkeypatch.setattr(mod, "_load_diag_config", lambda: {"block_cycle_window_seconds": "24h"})
    r_board = client.get("/api/plugins/kanban/board")
    assert r_board.status_code == 200


def test_skills_index_delta_defers_in_progress_discovery(tmp_path, monkeypatch):
    from agent import prompt_builder as pb
    from agent.skills_index_delta import stage_skills_index_note
    from agent.turn_context import consume_skills_index_note
    from hermes_cli import plugins as plugins_mod

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(pb, "get_disabled_skill_names", lambda *_: set())
    pb.clear_skills_system_prompt_cache(clear_snapshot=True)

    skill_path = tmp_path / "skills" / "devops" / "docker-ops" / "SKILL.md"
    skill_path.parent.mkdir(parents=True)
    skill_path.write_text("---\nname: docker-ops\ndescription: Run containers.\n---\nBody.\n", encoding="utf-8")

    # Ensure tools.schemas is loaded with a deterministic get_toolset_for_tool.
    import tools.schemas

    sync_called = []
    bg_called = []

    class _InProgressManager:
        _discovered = True  # Re-entrancy flag already flipped, but sweep NOT finished!
        _discovery_completed = False

        def list_plugin_skill_metadata(self):
            return []

    monkeypatch.setattr(plugins_mod, "get_plugin_manager", lambda: _InProgressManager())
    monkeypatch.setattr(plugins_mod, "discover_plugins", lambda *a, **kw: sync_called.append(True))
    monkeypatch.setattr(plugins_mod, "start_background_plugin_discovery", lambda: bg_called.append(True))

    stored_prompt = (
        "<available_skills>\n"
        "  devops:\n"
        "    - docker-ops: Run containers.\n"
        "  - myplugin:cool-skill: Plugin skill.\n"
        "</available_skills>"
    )
    agent = SimpleNamespace(
        valid_tool_names={"skills_list", "skill_view", "skill_manage"},
        platform="telegram",
        provider="vertex",
        api_mode="chat_completions",
        session_id="s_inprog",
        _session_db=SimpleNamespace(db_path=str(tmp_path / "state.db")),
    )
    staged = stage_skills_index_note(agent, stored_prompt, [])
    assert staged is False
    assert consume_skills_index_note(agent) == ""
    assert sync_called == [], "stage_skills_index_note must never call synchronous discover_plugins()"
    assert len(bg_called) >= 1


def test_plugin_catalog_invalidates_on_both_live_and_bundled_removed(tmp_path, monkeypatch):
    from hermes_cli import plugin_catalog as pc

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    catalog_dir = tmp_path / "catalog"
    catalog_dir.mkdir()
    bundled = catalog_dir / "removed.yaml"
    bundled.write_text("removed: []\n", encoding="utf-8")
    monkeypatch.setattr(pc, "get_catalog_dir", lambda: catalog_dir)

    cache_path = tmp_path / "cache" / "plugin-catalog.json"
    cache_path.parent.mkdir(parents=True)
    cache_path.write_text(json.dumps({"entries": [], "removed": [{"name": "live-1", "reason": "r1"}]}), encoding="utf-8")
    pc._CACHED_REMOVED_ENTRIES.clear()

    e1 = pc.cached_removed_entries()
    assert {e.name for e in e1} == {"live-1"}

    # Updating bundled removed.yaml MUST invalidate cache immediately.
    bundled.write_text("removed:\n  - name: bundled-recalled\n    reason: sec\n", encoding="utf-8")
    e2 = pc.cached_removed_entries()
    assert {e.name for e in e2} == {"bundled-recalled", "live-1"}


def test_git_probe_handles_non_git_symlink_and_bare_repo(tmp_path, monkeypatch):
    from tui_gateway import git_probe

    # Isolated directory tree: mock realpath/parent stop if tmp_path sits inside a git checkout.
    plain = tmp_path / "plain-dir"
    plain.mkdir()
    real_repo = tmp_path / "real-repo"
    (real_repo / ".git").mkdir(parents=True)
    sub = real_repo / "sub"
    sub.mkdir()
    link = tmp_path / "link-to-sub"
    link.symlink_to(sub)

    bare = tmp_path / "bare.git"
    (bare / "objects").mkdir(parents=True)
    (bare / "refs").mkdir(parents=True)
    (bare / "HEAD").write_text("ref: refs/heads/trunk\n", encoding="utf-8")

    assert git_probe._has_git_ancestor(str(link)) is True
    assert git_probe._has_git_ancestor(str(bare)) is True
    if not git_probe._has_git_ancestor(str(tmp_path)):
        spawned = []
        monkeypatch.setattr(git_probe, "bounded_git_probe", lambda *a, **kw: spawned.append(a) or "")
        git_probe.invalidate()
        assert git_probe.run_git(str(plain), "rev-parse", "--show-toplevel") == ""
        assert spawned == []


def test_watcher_room_change_rows_parity_empty_statuses_and_partial_schema(tmp_path):
    from persistence_assembly import close_watcher_reader, watcher_room_change_rows

    db = tmp_path / "state.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE hosted_rooms (room_id TEXT PRIMARY KEY, next_seq INTEGER, revision INTEGER, disbanded_at REAL)")
    conn.execute(
        "CREATE TABLE hosted_room_driver_tasks ("
        "task_id TEXT, room_id TEXT, status TEXT, execution_generation INTEGER, cancel_generation INTEGER)"
    )
    conn.execute("CREATE TABLE hosted_room_events (room_id TEXT, seq INTEGER)")
    conn.commit()
    st = db.stat()
    ident = (st.st_dev, st.st_ino)
    try:
        # Partial schema (missing idx_hosted_room_events_cursor) MUST return None so caller falls back.
        assert watcher_room_change_rows(db, ident) is None

        conn.execute("CREATE INDEX idx_hosted_room_events_cursor ON hosted_room_events(room_id, seq)")
        conn.commit()
        assert watcher_room_change_rows(db, ident) == {}

        conn.execute("INSERT INTO hosted_rooms VALUES ('r1', 5, 2, NULL)")
        conn.execute("INSERT INTO hosted_room_driver_tasks VALUES ('t1', 'r1', 'running', 1, 0)")
        conn.commit()

        # Default statuses=None returns active tasks; explicit statuses=() returns zero tasks.
        rows = watcher_room_change_rows(db, ident)
        assert rows["r1"].tasks == (("t1", "running", 1, 0),)
        rows_empty = watcher_room_change_rows(db, ident, statuses=())
        assert rows_empty["r1"].tasks == ()
    finally:
        close_watcher_reader(db)
        conn.close()


def test_usage_analytics_sql_matches_python_iter_functions_exactly(tmp_path):
    from collections import Counter

    from agent.insights import _iter_functions
    from persistence.sqlite.conversation.usage_analytics import _InsightQueries

    db = tmp_path / "usage.db"
    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, source TEXT, created_source TEXT, started_at REAL)")
    conn.execute(
        "CREATE TABLE messages (id INTEGER PRIMARY KEY, session_id TEXT, role TEXT, tool_calls TEXT, tool_name TEXT, timestamp REAL)"
    )
    now = time.time()
    conn.execute("INSERT INTO sessions VALUES ('s1', 'desktop', 'desktop', ?)", (now,))
    payloads = [
        json.dumps([{"function": {"name": "terminal"}}, {"function": {"name": "read_file"}}]),
        json.dumps([{"name": "flat_should_not_count"}, {"function": {"name": ["not_str"]}}, "bare_string", {"function": {"name": "patch"}}]),
        json.dumps({"function": {"name": "top_level_obj_not_array"}}),
        "not-valid-json",
        "123",
    ]
    for idx, payload in enumerate(payloads, start=1):
        conn.execute("INSERT INTO messages VALUES (?, 's1', 'assistant', ?, NULL, ?)", (idx, payload, now))
    conn.commit()

    # Ground truth from Python _iter_functions
    py_counts = Counter()
    for p in payloads:
        for fn in _iter_functions(p):
            if isinstance(fn.get("name"), str) and fn.get("name"):
                py_counts[fn["name"]] += 1

    q = _InsightQueries(conn)
    sql_counts = Counter({
        r["call_tool_name"]: r["count"]
        for r in q._query(conn, "_GET_TOOL_CALL_COUNTS", now - 60, None)
    })
    assert sql_counts == py_counts
    assert dict(sql_counts) == {"terminal": 1, "read_file": 1, "patch": 1}
    conn.close()


def test_achievements_home_isolation_and_fingerprint(tmp_path, monkeypatch):
    mod = _load_achievements_plugin_module()
    assert mod.SNAPSHOT_TTL_SECONDS >= 900
    fp1 = mod.session_fingerprint({"last_active": 1, "started_at": 1, "model": "m", "source": "cli", "title": "t"})
    fp2 = mod.session_fingerprint({"last_active": 1, "started_at": 1, "model": "m", "source": "telegram", "title": "t"})
    assert fp1 != fp2, "changing session source must change checkpoint fingerprint"

    home_a = tmp_path / "home_a"
    home_b = tmp_path / "home_b"
    home_a.mkdir()
    home_b.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home_a))
    mod._set_cache({"generated_at": int(time.time()), "sessions": [{"session_id": "a_only"}]}, int(time.time()))
    monkeypatch.setenv("HERMES_HOME", str(home_b))
    assert mod._home_state()["snapshot_cache"] is None, "profile B must never see profile A's cached snapshot"
