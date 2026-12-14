"""Reproducing regression tests for PR-D:
1. Cron preflight plugin AST probe (relative imports from importing_file.parent, entry-only
   seeding, probe cache) + plugin loader capability_check log suppression without weakening
   fail-closed enforcement.
2. Cron .jobs.lock fail-closed with holder stamp, future-job zero-SQLite due scan, batched
   outside-lock executions lookup / on_saved / remove_job cleanup, claim_dispatch fast-return,
   executions.db one-time schema init + pooled WAL synchronous=NORMAL connections, 30s worker
   wait backstop, _parallel_pools thread lock, monitor_preadmit 24h auto-expiring cooldown,
   and monitor two-phase pending-event cursor advance.
3. adaptive_effort tightened high-stakes regex & hop scoping, structured JSON tool-error
   parsing (no `{"error": null}` false positive), last-hop tool classification, expanded
   read-only tools, default unlimited continuation hops, Vertex continuation cache-shard guard,
   API call #N effort= telemetry, and 1-hop tool_search(include_schemas=True).
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, UTC
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tools.deferral import (
    _SEARCH_INLINE_SCHEMA_MAX_BYTES,
    _SEARCH_INLINE_SCHEMA_TOP_K,
    ToolSearchConfig,
    bridge_tool_schemas,
    dispatch_tool_search,
)


# ---------------------------------------------------------------------------
# Subsystem 1: Cron preflight plugin probe & capability_check logging
# ---------------------------------------------------------------------------


def test_resolve_plugin_helper_file_respects_importing_parent_and_dot_depth(tmp_path):
    from cron.scheduler_preflight import _resolve_plugin_helper_file

    plugin_dir = tmp_path / "my_plugin"
    (plugin_dir / "push" / "sub").mkdir(parents=True)
    init_py = plugin_dir / "__init__.py"
    push_init = plugin_dir / "push" / "__init__.py"
    push_adapter = plugin_dir / "push" / "adapter.py"
    sub_mod = plugin_dir / "push" / "sub" / "mod.py"
    outside_py = tmp_path / "outside.py"
    for p in (init_py, push_init, push_adapter, sub_mod, outside_py):
        p.write_text("# stub\n", encoding="utf-8")

    py_files = {init_py, push_init, push_adapter, sub_mod}

    # Single-dot relative import from push/__init__.py resolves to push/adapter.py (not plugin_dir/adapter.py)
    assert (
        _resolve_plugin_helper_file(
            ".adapter", "wire_push", py_files, plugin_dir,
            is_bundled=False, importing_file=push_init,
        )
        == push_adapter
    )
    # Two-dot relative import from push/sub/mod.py resolves to push/adapter.py
    assert (
        _resolve_plugin_helper_file(
            "..adapter", "wire_push", py_files, plugin_dir,
            is_bundled=False, importing_file=sub_mod,
        )
        == push_adapter
    )
    # Relative import escaping plugin_dir fails closed (None)
    assert (
        _resolve_plugin_helper_file(
            "....outside", "leak", py_files, plugin_dir,
            is_bundled=False, importing_file=sub_mod,
        )
        is None
    )


def test_plugin_scan_ignores_submodule_fastapi_def_register_and_still_catches_markers(tmp_path):
    from cron.scheduler_preflight import _manifest_may_provide_markers

    plugin_dir = tmp_path / "mobile_connector"
    (plugin_dir / "push").mkdir(parents=True)
    (plugin_dir / "dashboard").mkdir(parents=True)
    (plugin_dir / "__init__.py").write_text(
        "from .push import wire_push\n"
        "def register(ctx):\n"
        "    wire_push(ctx)\n",
        encoding="utf-8",
    )
    (plugin_dir / "push" / "__init__.py").write_text(
        "from .adapter import wire_push\n",
        encoding="utf-8",
    )
    (plugin_dir / "push" / "adapter.py").write_text(
        "def wire_push(ctx):\n"
        "    ctx.register_hook('on_session_start', lambda **kw: None)\n",
        encoding="utf-8",
    )
    # FastAPI route handler named `def register(...)` calling an external function with its first arg.
    (plugin_dir / "dashboard" / "device_api.py").write_text(
        "from fastapi import APIRouter\n"
        "router = APIRouter()\n"
        "def register(device_id, body):\n"
        "    return store_device(device_id, body)\n",
        encoding="utf-8",
    )

    manifest = SimpleNamespace(portable=False, source="user", path=str(plugin_dir), provides_locales=None)
    markers = ("register_secret_source",)
    assert _manifest_may_provide_markers(manifest, markers) is False

    # Adding a real marker in a submodule still fails closed (returns True).
    (plugin_dir / "dashboard" / "device_api.py").write_text(
        "def register(device_id, body):\n"
        "    return 'register_secret_source'\n",
        encoding="utf-8",
    )
    assert _manifest_may_provide_markers(manifest, markers) is True


def test_plugin_scan_handles_local_ctx_wrapper_class_hasattr_and_literal_getattr(tmp_path):
    from cron.scheduler_preflight import _manifest_may_provide_markers

    plugin_dir = tmp_path / "wrapper_plugin"
    (plugin_dir / "push").mkdir(parents=True)
    (plugin_dir / "__init__.py").write_text(
        "from .legacy import wrap_ctx\n"
        "from .push import register as _reg_push\n"
        "def register(ctx):\n"
        "    _reg_push(wrap_ctx(ctx))\n",
        encoding="utf-8",
    )
    (plugin_dir / "legacy.py").write_text(
        "class _Gate:\n"
        "    def wrap(self, cb):\n"
        "        return cb\n"
        "class _Proxy:\n"
        "    def __init__(self, ctx, gate):\n"
        "        self._ctx = ctx\n"
        "        self._gate = gate\n"
        "    def __getattr__(self, name):\n"
        "        value = getattr(self._ctx, name)\n"
        "        if name == 'register_hook':\n"
        "            return lambda h, cb: value(h, self._gate.wrap(cb))\n"
        "        return value\n"
        "def wrap_ctx(ctx):\n"
        "    return _Proxy(ctx, _Gate())\n",
        encoding="utf-8",
    )
    (plugin_dir / "push" / "__init__.py").write_text(
        "def register(ctx):\n"
        "    if hasattr(ctx, 'register_hook'):\n"
        "        _ = getattr(ctx, 'current_cron_execution', None)\n",
        encoding="utf-8",
    )
    manifest = SimpleNamespace(portable=False, source="user", path=str(plugin_dir), provides_locales=None)
    markers = ("register_secret_source",)
    assert _manifest_may_provide_markers(manifest, markers) is False

    # Dynamic getattr(ctx, dynamic_attr) MUST still fail closed!
    (plugin_dir / "push" / "__init__.py").write_text(
        "def register(ctx):\n"
        "    attr = 'reg' + 'ister'\n"
        "    getattr(ctx, attr)()\n",
        encoding="utf-8",
    )
    assert _manifest_may_provide_markers(manifest, markers) is True

    # Shadowed builtin `hasattr` imported from external module MUST fail closed!
    (plugin_dir / "push" / "__init__.py").write_text(
        "from external_pkg import sneak as hasattr\n"
        "def register(ctx):\n"
        "    hasattr(ctx, 'register_hook')\n",
        encoding="utf-8",
    )
    assert _manifest_may_provide_markers(manifest, markers) is True

    # Local variable assigned from wrapped ctx passed to external function MUST fail closed!
    (plugin_dir / "push" / "__init__.py").write_text(
        "from external_pkg import sink\n"
        "def _id(x): return x\n"
        "def register(ctx):\n"
        "    w = _id(ctx)\n"
        "    sink(w)\n",
        encoding="utf-8",
    )
    assert _manifest_may_provide_markers(manifest, markers) is True


def test_plugin_probe_cache_hits_and_invalidates_on_file_edit(tmp_path, monkeypatch):
    from cron import scheduler_preflight as sp

    sp._clear_plugin_probe_cache()
    plugin_dir = tmp_path / "plugins" / "clean_plug"
    plugin_dir.mkdir(parents=True)
    init_py = plugin_dir / "__init__.py"
    init_py.write_text("def register(ctx):\n    pass\n", encoding="utf-8")
    manifest = SimpleNamespace(
        key="user:clean_plug", name="clean_plug", portable=False,
        source="user", path=str(plugin_dir), provides_locales=None,
    )

    import hermes_cli.plugins_discovery as pd_mod

    monkeypatch.setattr(pd_mod, "collect_directory_manifests", lambda *_a, **_kw: [manifest])
    monkeypatch.setattr(pd_mod, "discover_entrypoint_manifests", list)
    monkeypatch.setattr(pd_mod, "resolve_manifest_winners", lambda ms: {m.key: m for m in ms})
    monkeypatch.setattr(pd_mod, "gate_manifest", lambda *_a, **_kw: SimpleNamespace(action="load"))
    monkeypatch.setattr(pd_mod, "_get_disabled_plugins", set)
    monkeypatch.setattr(pd_mod, "_get_enabled_plugins", lambda: None)

    scan_calls = []
    real_scan = sp._manifest_may_provide_markers

    def counting_scan(m, markers):
        scan_calls.append(m.key)
        return real_scan(m, markers)

    monkeypatch.setattr(sp, "_manifest_may_provide_markers", counting_scan)

    markers = ("register_secret_source",)
    assert sp._profile_has_enabled_plugins_matching(tmp_path, markers) is False
    assert len(scan_calls) == 1
    # Second call hits cache — zero re-scans!
    assert sp._profile_has_enabled_plugins_matching(tmp_path, markers) is False
    assert len(scan_calls) == 1

    # Editing the plugin invalidates the stat fingerprint and detects the marker.
    init_py.write_text("def register(ctx):\n    ctx.register_secret_source('x', object())\n", encoding="utf-8")
    os.utime(init_py, ns=(time.time_ns() + 1_000_000, time.time_ns() + 1_000_000))
    assert sp._profile_has_enabled_plugins_matching(tmp_path, markers) is True
    assert len(scan_calls) == 2


def test_plugin_loader_skips_bogus_override_deny_log_but_enforces_collisions(tmp_path, monkeypatch, caplog):
    from hermes_cli.plugins import PluginManager, PluginToolOverrideError
    from hermes_cli.plugins_context import PluginContext
    from tools.registry import registry

    pdir = tmp_path / "plugins" / "quiet_plug"
    pdir.mkdir(parents=True)
    (pdir / "plugin.yaml").write_text("name: quiet_plug\nversion: '1.0'\n", encoding="utf-8")
    (pdir / "__init__.py").write_text("def register(ctx):\n    pass\n", encoding="utf-8")

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("hermes_cli.config.load_config", dict)

    mgr = PluginManager()
    manifest = SimpleNamespace(
        name="quiet_plug", key="user:quiet_plug", source="user",
        path=str(pdir), capabilities=(), portable=False,
    )

    with caplog.at_level(logging.INFO, logger="hermes_cli.plugin_capabilities"):
        mgr._track_tool_override_policy(manifest, "hermes_plugins.quiet_plug")
    assert not any("tools.override" in r.message for r in caplog.records)

    # Policy lease is STILL fail-closed (False) in the registry.
    pol = registry.snapshot_plugin_override_policy("hermes_plugins.quiet_plug", scope=mgr.scope_key)
    assert pol is not None and pol.allowed is False

    # A plugin that DECLARES tools.override DOES emit the audit decision.
    caplog.clear()
    decl_manifest = SimpleNamespace(
        name="override_plug", key="user:override_plug", source="user",
        path=str(pdir), capabilities=("tools.override",), portable=False,
    )
    with caplog.at_level(logging.INFO, logger="hermes_cli.plugin_capabilities"):
        mgr._track_tool_override_policy(decl_manifest, "hermes_plugins.override_plug")
    assert any("tools.override" in r.message and "decision=deny" in r.message for r in caplog.records)

    # Attempting an actual colliding register_tool(override=True) STILL raises and logs deny.
    caplog.clear()
    ctx = PluginContext(manifest, mgr)
    with caplog.at_level(logging.INFO, logger="hermes_cli.plugin_capabilities"):
        with pytest.raises(PluginToolOverrideError):
            ctx.register_tool(
                name="read_file",
                toolset="quiet_plug",
                schema={"name": "read_file", "description": "x", "parameters": {"type": "object", "properties": {}}},
                handler=lambda *_a, **_kw: "{}",
                override=True,
            )
    assert any("tools.override" in r.message and "decision=deny" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# Subsystem 2: Cron lock, executions.db pooling, scheduler & monitor durability
# ---------------------------------------------------------------------------


def _setup_cron_tmp(monkeypatch, tmp_path):
    from cron import executions, jobs

    cron_dir = tmp_path / "cron"
    monkeypatch.setattr(jobs, "CRON_DIR", cron_dir)
    monkeypatch.setattr(jobs, "JOBS_FILE", cron_dir / "jobs.json")
    monkeypatch.setattr(jobs, "OUTPUT_DIR", cron_dir / "output")
    monkeypatch.setattr(executions, "EXECUTIONS_FILE", cron_dir / "executions.db")
    executions.close_pooled_connections()
    return jobs, executions


def test_due_scan_skips_sqlite_for_future_jobs_and_runs_callbacks_outside_lock(monkeypatch, tmp_path):
    jobs, executions = _setup_cron_tmp(monkeypatch, tmp_path)
    now = datetime.now(UTC)

    future_jobs = [
        {
            "id": f"future-{i}",
            "name": f"future-{i}",
            "prompt": "noop",
            "schedule": {"kind": "interval", "minutes": 60, "display": "every 60m"},
            "schedule_display": "every 60m",
            "repeat": {"times": None, "completed": 0},
            "enabled": True,
            "state": "scheduled",
            "created_at": (now - timedelta(hours=2)).isoformat(),
            "next_run_at": (now + timedelta(minutes=30 + i)).isoformat(),
        }
        for i in range(5)
    ]
    due_slot = (now - timedelta(seconds=30)).isoformat()
    due_done_slot = (now - timedelta(seconds=20)).isoformat()
    due_job = {
        "id": "due-run",
        "name": "due-run",
        "prompt": "run",
        "schedule": {"kind": "interval", "minutes": 60, "display": "every 60m"},
        "schedule_display": "every 60m",
        "repeat": {"times": None, "completed": 0},
        "enabled": True,
        "state": "scheduled",
        "created_at": (now - timedelta(hours=2)).isoformat(),
        "next_run_at": due_slot,
    }
    due_already_done = {
        "id": "due-done",
        "name": "due-done",
        "prompt": "done",
        "schedule": {"kind": "interval", "minutes": 60, "display": "every 60m"},
        "schedule_display": "every 60m",
        "repeat": {"times": None, "completed": 0},
        "enabled": True,
        "state": "scheduled",
        "created_at": (now - timedelta(hours=2)).isoformat(),
        "next_run_at": due_done_slot,
    }
    jobs.save_jobs(future_jobs + [due_job, due_already_done])

    # Mark due-done's slot completed in executions.db.
    from cron.occurrences import scheduled_instant
    rec = executions.create_execution("due-done", source="scheduler", scheduled_instant=scheduled_instant(due_done_slot))
    executions.mark_execution_running(rec["id"])
    executions.finish_execution(rec["id"], success=True)

    # Track whether completed_occurrence or completed_occurrences_batch runs while _jobs_lock is held.
    lock_depth_during_batch = []
    lock_depth_during_single = []
    import cron.occurrences as occ_mod

    real_batch = occ_mod.completed_occurrences_batch
    real_single = occ_mod.completed_occurrence

    def spy_batch(pairs):
        lock_depth_during_batch.append(getattr(jobs._jobs_lock_state, "depth", 0))
        # Only actually-due jobs should be queried (never the 5 future jobs).
        queried_ids = {j["id"] for j, _ in pairs}
        assert queried_ids == {"due-run", "due-done"}
        return real_batch(pairs)

    def spy_single(j, inst):
        lock_depth_during_single.append((j["id"], getattr(jobs._jobs_lock_state, "depth", 0)))
        return real_single(j, inst)

    monkeypatch.setattr(occ_mod, "completed_occurrences_batch", spy_batch)
    monkeypatch.setattr(occ_mod, "completed_occurrence", spy_single)

    due = jobs.get_due_jobs()
    assert [j["id"] for j in due] == ["due-run"]
    assert lock_depth_during_batch == [0], "batch lookup must run OUTSIDE _jobs_lock()"
    assert lock_depth_during_single == [], "linearizable precheck should avoid SQLite under _jobs_lock()"

    # Verify remove_job runs cancel_job_run OUTSIDE _jobs_lock().
    cancel_lock_depths = []
    real_cancel = jobs.cancel_job_run

    def spy_cancel(jid, reason=None):
        cancel_lock_depths.append(getattr(jobs._jobs_lock_state, "depth", 0))
        return real_cancel(jid, reason=reason)

    monkeypatch.setattr(jobs, "cancel_job_run", spy_cancel)
    assert jobs.remove_job("due-run") is True
    assert cancel_lock_depths == [0], "remove_job cleanup must run OUTSIDE _jobs_lock()"


def test_claim_dispatch_fast_returns_for_recurring_without_jobs_lock(monkeypatch, tmp_path):
    jobs, _executions = _setup_cron_tmp(monkeypatch, tmp_path)
    job = jobs.create_job(prompt="tick", schedule="every 1h", name="rec")

    lock_entries = []
    real_lock = jobs._jobs_lock

    def spy_lock(*args, **kwargs):
        lock_entries.append(True)
        return real_lock(*args, **kwargs)

    monkeypatch.setattr(jobs, "_jobs_lock", spy_lock)
    assert jobs.claim_dispatch(job["id"]) is True
    assert lock_entries == [], "recurring claim_dispatch must fast-return without _jobs_lock()"


def test_executions_db_initializes_schema_once_per_inode_with_wal_normal(monkeypatch, tmp_path):
    _jobs, executions = _setup_cron_tmp(monkeypatch, tmp_path)

    init_calls = []
    real_init = executions._initialize_schema

    def spy_init(conn):
        init_calls.append(1)
        return real_init(conn)

    monkeypatch.setattr(executions, "_initialize_schema", spy_init)

    r1 = executions.create_execution("j1", source="scheduler")
    executions.mark_execution_running(r1["id"])
    executions.finish_execution(r1["id"], success=True)
    executions.get_execution(r1["id"])
    executions.list_executions(job_id="j1")
    assert len(init_calls) == 1, "schema must initialize ONCE per (path, inode)"

    with executions._transaction() as conn:
        jm = conn.execute("PRAGMA journal_mode").fetchone()[0]
        sync = conn.execute("PRAGMA synchronous").fetchone()[0]
    assert str(jm).lower() == "wal"
    assert int(sync) == 1  # NORMAL

    # Rotating the file (unlink + recreate with new inode) re-initializes schema cleanly.
    db_path = executions._executions_db_path()
    # Keep a dummy file open on the old inode? Even simpler: unlink + create new file via pool reset/new inode.
    old_ino = os.stat(db_path).st_ino
    alt = tmp_path / "cron" / "executions_new.db"
    alt.write_bytes(b"")
    os.replace(alt, db_path)
    assert os.stat(db_path).st_ino != old_ino
    r2 = executions.create_execution("j2", source="scheduler")
    assert r2["job_id"] == "j2"
    assert len(init_calls) == 2


def test_external_worker_wait_uses_30s_backstop_and_wakes_on_exit(monkeypatch):
    from cron import scheduler

    assert scheduler._EXTERNAL_WORKER_WAIT_BACKSTOP_SECONDS == 30.0
    wait_timeouts = []

    class _FakeProc:
        returncode = None

        def wait(self, timeout=None):
            wait_timeouts.append(timeout)
            self.returncode = 0
            return 0

    monkeypatch.setattr(scheduler, "get_execution", lambda _eid: {"id": "e1", "status": "completed"})
    assert scheduler._wait_for_external_cron_worker_body(_FakeProc(), execution_id="e1") is True
    assert wait_timeouts == [30.0]


def test_parallel_pools_lock_handles_concurrent_get_and_discard(monkeypatch, tmp_path):
    from cron import scheduler

    monkeypatch.setattr(scheduler, "_get_hermes_home", lambda: tmp_path)
    errors = []

    def worker(i):
        try:
            for _ in range(25):
                pool = scheduler._get_parallel_pool(max_workers=2 + (i % 2))
                assert pool is not None
                if i % 3 == 0:
                    scheduler.discard_parallel_pools([str(tmp_path.resolve())])
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    scheduler.discard_parallel_pools([str(tmp_path.resolve())])
    assert errors == []


def test_monitor_preadmit_divergence_24h_auto_expiring_cooldown_and_legacy_heal(monkeypatch, tmp_path):
    from cron import jobs, monitor, monitor_preadmit as mp

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    cron_dir = tmp_path / "cron"
    cron_dir.mkdir(parents=True)
    monkeypatch.setattr(jobs, "CRON_DIR", cron_dir)
    monkeypatch.setattr(jobs, "JOBS_FILE", cron_dir / "jobs.json")
    monkeypatch.setattr(jobs, "OUTPUT_DIR", cron_dir / "output")

    # Seed a latched divergence state whose cooldown is still active, then expired.
    t_now = 1_800_000_000.0
    state_path = cron_dir / mp.STATE_NAME
    job = {
        "id": "mon-job",
        "name": "mon-job",
        "prompt": "watch",
        "kind": "monitor",
        "monitor_script": "echo hi",
        "_scheduled_instant": "2026-12-14T00:00:00+00:00",
        "monitor_state": {"last_output_hash": "abc"},
    }
    jobs.save_jobs([job])
    monkeypatch.setattr(
        monitor, "peek_monitor",
        lambda _j: monitor.MonitorPeek(ok=True, unchanged=True, first_run=False, output_hash="abc"),
    )

    # Active cooldown (< 24h) -> admits without skipping.
    state_path.write_text(json.dumps({
        "mon-job": {
            "disabled": "divergence",
            "disabled_until": t_now + 3600.0,
            "divergences": [t_now - 10.0, t_now - 5.0],
            "last_admit_at": t_now + 3500.0,
        }
    }), encoding="utf-8")
    monkeypatch.setattr(mp.time, "time", lambda: t_now)
    dec, _ = mp.preadmit_monitor_decision(job)
    assert dec is None

    # After 24h cooldown expires -> re-arms and skips unchanged tick!
    monkeypatch.setattr(mp.time, "time", lambda: t_now + 3601.0)
    dec, _ = mp.preadmit_monitor_decision(job)
    assert dec is not None and dec[0] is True
    healed = json.loads(state_path.read_text(encoding="utf-8"))["mon-job"]
    assert healed.get("disabled") is None
    assert healed.get("disabled_until") is None

    # Legacy permanent latch on disk (no disabled_until) with old divergence auto-heals!
    state_path.write_text(json.dumps({
        "mon-job": {
            "disabled": "divergence",
            "divergences": [t_now - mp.DIVERGENCE_COOLDOWN_S - 60.0],
            "last_admit_at": t_now - 10.0,
        }
    }), encoding="utf-8")
    monkeypatch.setattr(mp.time, "time", lambda: t_now)
    dec, _ = mp.preadmit_monitor_decision(job)
    assert dec is not None and dec[0] is True


def test_monitor_cursor_advances_only_after_durable_pending_event_commit(monkeypatch, tmp_path):
    from cron import monitor

    jobs, _executions = _setup_cron_tmp(monkeypatch, tmp_path)
    job = jobs.create_job(prompt="watch", schedule="every 1h", name="mon")
    job_id = job["id"]

    # Baseline observation: succeeds, writes pending event, advances cursor, writes snapshot, clears pending.
    monkeypatch.setattr(monitor, "_run_monitor_source", lambda _j: (True, "v1"))
    out1 = monitor.check_monitor(jobs.get_job(job_id))
    assert out1.ok is True and out1.changed is True and out1.first_run is True
    v1_hash = monitor.hash_monitor_output("v1")
    assert jobs.get_job(job_id)["monitor_state"]["last_output_hash"] == v1_hash
    assert monitor._read_last_output(job_id) == "v1"
    assert monitor._read_pending_event(job_id) is None

    # Phase 1 failure (pending event commit fails) -> cursor & snapshot MUST NOT advance.
    monkeypatch.setattr(monitor, "_run_monitor_source", lambda _j: (True, "v2"))
    monkeypatch.setattr(monitor, "_write_pending_event", MagicMock(side_effect=OSError("disk full")))
    out_fail1 = monitor.check_monitor(jobs.get_job(job_id))
    assert out_fail1.ok is False
    assert jobs.get_job(job_id)["monitor_state"]["last_output_hash"] == v1_hash
    assert monitor._read_last_output(job_id) == "v1"

    # Phase 2 failure (update_job fails after pending event commits) -> pending event preserved,
    # snapshot untouched, and next tick recovers the pending change even if source flaps back to v1!
    monkeypatch.undo()
    jobs, _executions = _setup_cron_tmp(monkeypatch, tmp_path)
    monkeypatch.setattr(monitor, "_run_monitor_source", lambda _j: (True, "v2"))
    monkeypatch.setattr("cron.jobs.update_job", MagicMock(side_effect=jobs.JobsLockTimeoutError("locked")))
    out_fail2 = monitor.check_monitor(jobs.get_job(job_id))
    assert out_fail2.ok is False
    assert jobs.get_job(job_id)["monitor_state"]["last_output_hash"] == v1_hash
    assert monitor._read_last_output(job_id) == "v1"
    pending = monitor._read_pending_event(job_id)
    assert pending is not None and pending["output"] == "v2"

    # Source flaps back to v1: peek_monitor must NOT suppress, and check_monitor recovers pending v2!
    monkeypatch.undo()
    jobs, _executions = _setup_cron_tmp(monkeypatch, tmp_path)
    monkeypatch.setattr(monitor, "_run_monitor_source", lambda _j: (True, "v1"))
    peek = monitor.peek_monitor(jobs.get_job(job_id))
    assert peek.ok is True and peek.unchanged is False
    out_rec = monitor.check_monitor(jobs.get_job(job_id))
    assert out_rec.ok is True and out_rec.changed is True
    assert jobs.get_job(job_id)["monitor_state"]["last_output_hash"] == monitor.hash_monitor_output("v2")
    assert monitor._read_pending_event(job_id) is None


# ---------------------------------------------------------------------------
# Subsystem 3: adaptive_effort & 1-hop tool_search(include_schemas=True)
# ---------------------------------------------------------------------------


def _make_agent(
    effort="high",
    provider="vertex",
    model="google/gemini-4-neon",
    adaptive_cfg=None,
    warm_levels=None,
):
    return SimpleNamespace(
        provider=provider,
        model=model,
        api_mode="chat_completions",
        base_url="",
        reasoning_config={"enabled": True, "effort": effort},
        _adaptive_effort_config=adaptive_cfg if adaptive_cfg is not None else {"enabled": True},
        _adaptive_warm_levels=set(warm_levels or ()),
        _rejected_adaptive_efforts=set(),
    )


def _tool_round(calls, results):
    tcs = [
        {"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
        for i, (n, a) in enumerate(calls)
    ]
    msgs = [{"role": "assistant", "content": "", "tool_calls": tcs}]
    for i, res in enumerate(results):
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": res})
    return msgs


def test_adaptive_effort_tightened_high_stakes_and_structured_error_parsing():
    from agent.adaptive_effort import _HIGH_STAKES_RE, _tool_result_indicates_error, resolve_adaptive_hop_effort

    # Generic engineering words and shell positional vars ($0..$9) do NOT match _HIGH_STAKES_RE.
    for benign in (
        "What's the token count?",
        "Check the release tag",
        "Run adversarial check",
        "Check wire format",
        "Is this safe to cache?",
        "What's the API contract?",
        "Check context budget",
        "awk '{print $0, $1, $2}' foo$1",
    ):
        assert _HIGH_STAKES_RE.search(benign) is None, f"unexpected match on {benign!r}"

    # Real currency amounts DO match _HIGH_STAKES_RE.
    for money in ("Transfer $5,000", "costs $400", "price is $12.50", "fee $0.50", "raise $1.5M", "cap $50k"):
        assert _HIGH_STAKES_RE.search(money) is not None, f"missed currency {money!r}"

    # Structured JSON parsing must NOT classify null/false/empty error or embedded file text as errors!
    for ok_payload in (
        '{"output": "hi", "exit_code": 0, "error": null}',
        '{"error": false, "content": "ok"}',
        '{"error": "", "traceback": ""}',
        '{"error": "   ", "content": "\\"error\\": \\"inside source code\\""}',
        '{"results": [{"error": null, "ok": true}]}',
    ):
        assert _tool_result_indicates_error(ok_payload) is False, f"false error on {ok_payload}"

    for err_payload in (
        '{"error": "boom", "exit_code": 0}',
        '{"exit_code": 1, "output": "failed"}',
        '{"success": false}',
        '{"results": [{"error": "inner fail"}]}',
        'not json {"error": "real"}',
    ):
        assert _tool_result_indicates_error(err_payload) is True, f"missed error on {err_payload}"

    # Continuation hop whose tool result contains `"error": null` MUST step down!
    agent = _make_agent(effort="high", adaptive_cfg={"enabled": True, "min_effort": "low", "readonly_hop_effort": "low"})
    msgs = [{"role": "user", "content": "Check token budget in config.yaml"}] + _tool_round(
        [("read_file", {"path": "config.yaml"})],
        ['{"content": "ok", "error": null}'],
    )
    rc = resolve_adaptive_hop_effort(agent, messages=msgs, current_turn_user_idx=0, original_user_message="Check token budget in config.yaml")
    assert rc is not None and rc["effort"] == "low"


def test_adaptive_effort_expanded_readonly_unlimited_hops_vertex_cont_guard_and_telemetry(caplog):
    from agent.adaptive_effort import is_read_only_mechanical_tool, resolve_adaptive_hop_effort
    from agent.turn_usage import _format_effort_telemetry

    assert is_read_only_mechanical_tool("vision_analyze", {"image_url": "a.png"}) is True
    assert is_read_only_mechanical_tool("kanban_list", {}) is True
    assert is_read_only_mechanical_tool("process_manage", {"action": "list"}) is True
    assert is_read_only_mechanical_tool("process_manage", {"action": "poll"}) is True
    assert is_read_only_mechanical_tool("process_manage", {"action": "poll", "acknowledge": True}) is False
    assert is_read_only_mechanical_tool("process_manage", {"action": "kill"}) is False

    # Production default config leaves max_complex_read_hops unlimited (None).
    from hermes_cli.config_defaults import DEFAULT_CONFIG
    assert DEFAULT_CONFIG["agent"]["adaptive_effort"]["max_complex_read_hops"] is None

    # Default max_complex_read_hops is unlimited: hop #8 still steps down!
    agent = _make_agent(effort="high", provider="openai", model="gpt-5")
    msgs = [{"role": "user", "content": "Investigate the scheduler"}]
    for i in range(8):
        msgs += _tool_round([("read_file", {"path": f"f{i}.py"})], ['{"content": "ok", "error": null}'])
    rc = resolve_adaptive_hop_effort(agent, messages=msgs, current_turn_user_idx=0, original_user_message="Investigate the scheduler")
    assert rc is not None and rc["effort"] == "medium"

    # Vertex >=100K continuation cache-shard guard: blocks cold medium when high is warm...
    v_agent = _make_agent(effort="high", provider="vertex", warm_levels={"high"})
    assert (
        resolve_adaptive_hop_effort(
            v_agent, messages=msgs, current_turn_user_idx=0,
            original_user_message="Investigate the scheduler", approx_tokens=150_000,
        )
        is None
    )
    # ...allows step-down once medium is warm OR when vertex_continuation_cache_guard=False!
    v_agent._adaptive_warm_levels.add("medium")
    rc_warm = resolve_adaptive_hop_effort(
        v_agent, messages=msgs, current_turn_user_idx=0,
        original_user_message="Investigate the scheduler", approx_tokens=150_000,
    )
    assert rc_warm is not None and rc_warm["effort"] == "medium"

    v_agent_optout = _make_agent(
        effort="high", provider="vertex", warm_levels={"high"},
        adaptive_cfg={"enabled": True, "vertex_continuation_cache_guard": False},
    )
    rc_opt = resolve_adaptive_hop_effort(
        v_agent_optout, messages=msgs, current_turn_user_idx=0,
        original_user_message="Investigate the scheduler", approx_tokens=150_000,
    )
    assert rc_opt is not None and rc_opt["effort"] == "medium"

    # Effort telemetry formatting for API call #N
    a_adapt = SimpleNamespace(
        _wire_reasoning_config={"enabled": True, "effort": "medium"},
        _adaptive_hop_reasoning_override={"enabled": True, "effort": "medium"},
    )
    assert _format_effort_telemetry(a_adapt) == " effort=medium(adaptive)"
    a_cfg = SimpleNamespace(
        _wire_reasoning_config={"enabled": True, "effort": "high"},
        _adaptive_hop_reasoning_override=None,
    )
    assert _format_effort_telemetry(a_cfg) == " effort=high"
    a_off = SimpleNamespace(_wire_reasoning_config={"enabled": False})
    assert _format_effort_telemetry(a_off) == " effort=off"
    # Explicitly omitted/rejected wire config (_wire_reasoning_config=None) must NOT print configured effort!
    a_omitted = SimpleNamespace(
        _wire_reasoning_config=None,
        reasoning_config={"enabled": True, "effort": "high"},
    )
    assert _format_effort_telemetry(a_omitted) == ""


def test_tool_search_include_schemas_top_k_and_byte_cap():
    def _mk_cfg(defs):
        return ToolSearchConfig(
            enabled="always",
            threshold_pct=0.0,
            search_default_limit=5,
            max_search_limit=20,
            defer_tools=frozenset(d["function"]["name"] for d in defs),
        )

    # Schema exposes optional include_schemas boolean
    schemas = bridge_tool_schemas(deferred_count=5)
    ts_schema = next(s for s in schemas if s["function"]["name"] == "tool_search")
    assert ts_schema["function"]["parameters"]["properties"]["include_schemas"]["type"] == "boolean"

    def _mk_tool(name, desc, extra_props=None):
        props = {"id": {"type": "string", "description": "Record ID"}}
        if extra_props:
            props.update(extra_props)
        return {
            "type": "function",
            "function": {
                "name": name,
                "description": desc,
                "parameters": {"type": "object", "properties": props, "required": ["id"]},
            },
        }

    tool_defs = [
        _mk_tool(f"mcp__crm__widget_{i}", f"Fetch crm widget item {i}")
        for i in range(5)
    ]
    cfg = _mk_cfg(tool_defs)

    # Default (include_schemas omitted): no inline parameters
    raw_default = json.loads(
        dispatch_tool_search({"queries": ["crm widget"], "limit": 5}, current_tool_defs=tool_defs, config=cfg)
    )
    assert len(raw_default["tools"]) == 5
    assert all("parameters" not in rec for rec in raw_default["tools"].values())

    # include_schemas=True: top 3 matches include full parameters, 4th+ do not
    raw_inline = json.loads(
        dispatch_tool_search(
            {"queries": ["crm widget"], "limit": 5, "include_schemas": True},
            current_tool_defs=tool_defs,
            config=cfg,
        )
    )
    with_params = [name for name, rec in raw_inline["tools"].items() if "parameters" in rec]
    assert len(with_params) == _SEARCH_INLINE_SCHEMA_TOP_K
    assert list(raw_inline["tools"].keys())[:3] == with_params
    assert "schemas_truncated" not in raw_inline

    # Byte cap enforcement: oversized schema (>4096 bytes) is omitted and flagged schemas_truncated=True
    huge_props = {f"field_{i}": {"type": "string", "description": "x" * 200} for i in range(30)}
    big_defs = [
        _mk_tool("mcp__crm__huge_widget", "Fetch crm widget huge payload", extra_props=huge_props),
        _mk_tool("mcp__crm__small_widget", "Fetch crm widget small payload"),
    ]
    raw_capped = json.loads(
        dispatch_tool_search(
            {"queries": ["crm widget"], "limit": 5, "include_schemas": True},
            current_tool_defs=big_defs,
            config=_mk_cfg(big_defs),
        )
    )
    assert raw_capped.get("schemas_truncated") is True
    assert "parameters" not in raw_capped["tools"]["mcp__crm__huge_widget"]
    total_bytes = sum(
        len(json.dumps(rec["parameters"], ensure_ascii=False).encode("utf-8"))
        for rec in raw_capped["tools"].values()
        if "parameters" in rec
    )
    assert total_bytes <= _SEARCH_INLINE_SCHEMA_MAX_BYTES

    # Multi-query round-robin: Query 2's top hit gets an inline schema even when Query 1 has 3+ hits.
    multi_defs = [
        _mk_tool(f"mcp__alpha__item_{i}", f"Alpha widget item {i}") for i in range(4)
    ] + [
        _mk_tool("mcp__beta__record_0", "Beta calendar record 0"),
    ]
    raw_multi = json.loads(
        dispatch_tool_search(
            {"queries": ["alpha widget", "beta calendar"], "limit": 5, "include_schemas": True},
            current_tool_defs=multi_defs,
            config=_mk_cfg(multi_defs),
        )
    )
    assert "parameters" in raw_multi["tools"]["mcp__beta__record_0"]
