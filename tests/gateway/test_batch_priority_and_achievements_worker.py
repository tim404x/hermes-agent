"""Tests for Wave 4A OS interactive priority isolation (hermes-batch.slice) and
hermes-achievements out-of-process worker + additive checkpoint tolerance."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


def _load_achievements_api():
    mod_path = Path(__file__).resolve().parents[2] / "plugins" / "hermes-achievements" / "dashboard" / "plugin_api.py"
    spec = importlib.util.spec_from_file_location("test_wave4a_achievements_api", mod_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.platforms("linux")
def test_restart_safe_gateway_child_routes_to_hermes_batch_slice(monkeypatch):
    from gateway import systemd_scope

    monkeypatch.setattr(systemd_scope, "_is_supervised_gateway_process", lambda: True)
    monkeypatch.setenv("INVOCATION_ID", "managed-gateway")
    monkeypatch.setattr(systemd_scope, "_systemd_run_user_scope_available", lambda: True)
    monkeypatch.setattr(systemd_scope.os, "nice", lambda _delta: 0)
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/systemd-run" if name == "systemd-run" else None)

    dispatch = systemd_scope.restart_safe_gateway_child_argv(
        ["python3", "worker.py"],
        unit_suffix="kanban-t_1-run-1",
        require_restart_safe_scope=True,
    )
    assert dispatch.mode == "scoped"
    assert f"--slice={systemd_scope.HERMES_BATCH_SLICE}" in dispatch.argv
    assert f"--nice={systemd_scope._DEFAULT_BATCH_NICE}" in dispatch.argv
    assert f"CPUWeight={systemd_scope._DEFAULT_BATCH_CPU_WEIGHT}" in dispatch.argv
    assert f"IOWeight={systemd_scope._DEFAULT_BATCH_IO_WEIGHT}" in dispatch.argv
    assert dispatch.argv[-2:] == ["python3", "worker.py"]


def test_achievements_checkpoint_fingerprint_tolerates_additive_keys():
    api = _load_achievements_api()
    # Older v2 checkpoint lacked "source" (added in PR #86) -> must match without rescanning!
    old_v2 = {
        "last_active": 1796500000.0,
        "started_at": 1796499000.0,
        "model": "google/gemini-4-neon",
        "title": "Demo session",
    }
    current = {**old_v2, "source": "desktop"}
    assert api._checkpoint_fingerprint_matches(old_v2, current) is True

    # Real mutation on last_active, title, model, or source STILL invalidates
    assert api._checkpoint_fingerprint_matches(old_v2, {**current, "last_active": 1796500123.0}) is False
    assert api._checkpoint_fingerprint_matches(old_v2, {**current, "title": "Renamed"}) is False
    assert api._checkpoint_fingerprint_matches(current, {**current, "source": "telegram"}) is False
    assert api._checkpoint_fingerprint_matches({"model": "x"}, current) is False
    assert api._checkpoint_fingerprint_matches(None, current) is False


def test_achievements_out_of_process_argv_uses_hermes_batch_slice(monkeypatch, tmp_path):
    api = _load_achievements_api()
    from gateway import systemd_scope

    monkeypatch.setattr(systemd_scope, "_IS_LINUX", True)
    monkeypatch.setattr(systemd_scope, "_systemd_run_user_scope_available", lambda: True)
    monkeypatch.setattr(systemd_scope.os, "nice", lambda _delta: 0)
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/systemd-run" if name == "systemd-run" else None)
    monkeypatch.setattr(systemd_scope, "systemd_user_bus_env", lambda env=None: {"DBUS_SESSION_BUS_ADDRESS": "unix:path=/run/user/1000/bus"})

    argv, env, scoped = api._build_out_of_process_scan_argv(tmp_path)
    assert scoped is True
    assert f"--slice={systemd_scope.HERMES_BATCH_SLICE}" in argv
    assert f"--nice={systemd_scope._DEFAULT_BATCH_NICE}" in argv
    assert "--scan-home" in argv
    assert str(tmp_path) in argv
    assert env["HERMES_HOME"] == str(tmp_path)
    assert env["HERMES_ACHIEVEMENTS_IN_PROCESS"] == "1"


def test_achievements_run_scan_out_of_process_reloads_atomic_snapshot(monkeypatch, tmp_path):
    api = _load_achievements_api()
    data_dir = tmp_path / "plugin-data" / "hermes-achievements"
    data_dir.mkdir(parents=True)
    snap_path = data_dir / api.SNAPSHOT_FILE

    class FakeProc:
        returncode = 0

        def poll(self):
            snap_path.write_text(
                json.dumps({"achievements": [], "generated_at": 1796543210, "scan_meta": {"mode": "complete"}}),
                encoding="utf-8",
            )
            return 0

        def communicate(self, timeout=None):
            return b"", b""

    monkeypatch.setattr(api, "_build_out_of_process_scan_argv", lambda home: ([sys.executable, "-c", "pass"], {}, True))
    monkeypatch.setattr(api.subprocess, "Popen", lambda argv, **kwargs: FakeProc())

    api._run_scan_out_of_process(home=tmp_path)
    st = api._home_state(tmp_path)
    assert st["scan_status"]["state"] == "idle"
    assert st["snapshot_cache"]["generated_at"] == 1796543210


def test_effective_systemd_nice_never_raises_priority_when_already_niced(monkeypatch):
    from gateway import systemd_scope

    monkeypatch.setattr(systemd_scope.os, "nice", lambda _delta: 15)
    assert systemd_scope._effective_systemd_nice(10) is None
    monkeypatch.setattr(systemd_scope.os, "nice", lambda _delta: 0)
    assert systemd_scope._effective_systemd_nice(10) == 10


def test_batch_worker_command_strips_unrelated_credentials(monkeypatch, tmp_path):
    from plugins.plugin_utils import build_batch_worker_command

    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-must-not-leak")
    _argv, env, _scoped = build_batch_worker_command(
        [sys.executable, "-c", "pass"],
        target_home=tmp_path,
        unit_suffix="test-iso",
    )
    assert "OPENAI_API_KEY" not in env
    assert env["HERMES_HOME"] == str(tmp_path.resolve())


def test_achievements_run_scan_out_of_process_marks_failure_on_stale_snapshot(monkeypatch, tmp_path):
    api = _load_achievements_api()
    data_dir = tmp_path / "plugin-data" / "hermes-achievements"
    data_dir.mkdir(parents=True)
    snap_path = data_dir / api.SNAPSHOT_FILE
    snap_path.write_text(json.dumps({"achievements": [], "generated_at": 100}), encoding="utf-8")
    # Force an obviously old mtime so parent detects the worker wrote nothing fresh
    import os
    os.utime(snap_path, (1000, 1000))

    class SilentNoWriteProc:
        returncode = 0

        def poll(self):
            return 0

        def communicate(self, timeout=None):
            return b"", b""

    monkeypatch.setattr(api, "_build_out_of_process_scan_argv", lambda home: ([sys.executable, "-c", "pass"], {}, True))
    monkeypatch.setattr(api.subprocess, "Popen", lambda argv, **kwargs: SilentNoWriteProc())

    api._run_scan_out_of_process(home=tmp_path)
    st = api._home_state(tmp_path)
    assert st["scan_status"]["state"] == "failed"
    assert "without publishing a fresh snapshot" in (st["scan_status"]["last_error"] or "")


def test_achievements_real_child_propagates_db_failure_and_preserves_cache(monkeypatch, tmp_path):
    """Spawn a real Python child running plugin_api.py --scan-home against a corrupt DB;
    verify child exits non-zero, parent marks state=failed, and previous good cache stays intact."""
    import subprocess

    api = _load_achievements_api()
    # Create an unreadable directory where state.db should be -> triggers real DB open failure
    (tmp_path / "state.db").mkdir()
    data_dir = tmp_path / "plugin-data" / "hermes-achievements"
    data_dir.mkdir(parents=True)
    prior_snap = {"achievements": [], "generated_at": 1796000000, "scan_meta": {"mode": "complete"}}
    api._set_cache(prior_snap, 1796000000, home=tmp_path)

    # Run real child process (without systemd-run wrapper) directly via _run_scan_out_of_process
    from plugins.plugin_utils import build_batch_worker_command

    cmd = [sys.executable, str(Path(api.__file__).resolve()), "--scan-home", str(tmp_path)]
    _, env, _ = build_batch_worker_command(cmd, target_home=tmp_path, unit_suffix="real-fail", extra_env={"HERMES_ACHIEVEMENTS_IN_PROCESS": "1"})
    monkeypatch.setattr(api, "_build_out_of_process_scan_argv", lambda home: (cmd, env, False))

    api._run_scan_out_of_process(home=tmp_path)
    st = api._home_state(tmp_path)
    assert st["scan_status"]["state"] == "failed"
    assert st["snapshot_cache"]["generated_at"] == 1796000000
    assert subprocess is not None
