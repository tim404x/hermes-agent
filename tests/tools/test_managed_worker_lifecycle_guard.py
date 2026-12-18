"""Regression tests for managed-worker (``hermes-managed-<gw_pid>-*.scope``) gateway lifecycle protection.

Incident t_70bab131 / t_3698e4f8: Kanban worker t_1c68cbca ran inside
``hermes-managed-1704017-55ec24d8.scope`` and executed raw
``sudo -n systemctl restart --no-block hermes-gateway``, bypassing
``gateway_lifecycle_block()`` because ``_is_supervised_gateway_process()`` requires
``os.getpid() == gateway_pid``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from gateway import systemd_scope
from tools.terminal_tool import terminal_tool
from tools.terminal_tool_guards import (
    _gateway_lifecycle_protection_target,
    gateway_lifecycle_block,
)

OWNING_GW_PID = os.getpid() + 250000
WORKER_PID = os.getpid()

_PLANNED_RESTART_WRAPPER_BODY = """#!/usr/bin/env bash
set -euo pipefail
SUDO="${SUDO_BIN:-sudo}"
SYSTEMCTL="${SYSTEMCTL_BIN:-systemctl}"
UNIT="${HERMES_GATEWAY_UNIT:-hermes-gateway.service}"
"$SUDO" -n "$SYSTEMCTL" restart "$UNIT"
"""


def _write_fake_cgroup(tmp_path: Path, content: str, name: str = "proc_self_cgroup") -> Path:
    cgroup = tmp_path / name
    cgroup.write_text(content, encoding="utf-8")
    return cgroup


def _enter_managed_scope(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    gw_pid: int = OWNING_GW_PID,
    scope_id: str = "55ec24d8",
    batch: bool = True,
) -> Path:
    slice_part = f"{systemd_scope.HERMES_BATCH_SLICE}/" if batch else "app.slice/"
    cgroup = _write_fake_cgroup(
        tmp_path,
        f"0::/user.slice/user-1000.slice/user@1000.service/hermes.slice/{slice_part}"
        f"hermes-managed-{gw_pid}-{scope_id}.scope\n",
    )
    monkeypatch.setattr(systemd_scope, "_IS_LINUX", True)
    monkeypatch.setattr(systemd_scope, "_is_supervised_gateway_process", lambda: False)
    real_helper = systemd_scope._managed_worker_cgroup_info
    monkeypatch.setattr(
        systemd_scope,
        "_managed_worker_cgroup_info",
        lambda cgroup_path=cgroup: real_helper(cgroup_path),
    )
    return cgroup


def _enter_external_shell(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    cgroup = _write_fake_cgroup(
        tmp_path,
        "0::/user.slice/user-1000.slice/session-42.scope\n",
    )
    monkeypatch.setattr(systemd_scope, "_IS_LINUX", True)
    monkeypatch.setattr(systemd_scope, "_is_supervised_gateway_process", lambda: False)
    real_helper = systemd_scope._managed_worker_cgroup_info
    monkeypatch.setattr(
        systemd_scope,
        "_managed_worker_cgroup_info",
        lambda cgroup_path=cgroup: real_helper(cgroup_path),
    )
    return cgroup


def test_managed_worker_cgroup_info_parsing_and_anchoring(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(systemd_scope, "_IS_LINUX", True)

    batch_cg = _write_fake_cgroup(
        tmp_path,
        "0::/user.slice/user-1000.slice/user@1000.service/hermes.slice/"
        "hermes-batch.slice/hermes-managed-1704017-55ec24d8.scope\n",
        name="cgroup_batch",
    )
    assert systemd_scope._managed_worker_cgroup_info(batch_cg) == (True, True, 1704017)

    interactive_cg = _write_fake_cgroup(
        tmp_path,
        "0::/user.slice/user-1000.slice/user@1000.service/app.slice/"
        "hermes-managed-3061344-a1b2c3d4.scope/child\n",
        name="cgroup_interactive",
    )
    assert systemd_scope._managed_worker_cgroup_info(interactive_cg) == (True, False, 3061344)

    for idx, invalid in enumerate((
        "0::/user.slice/user-1000.slice/session-42.scope\n",
        "0::/user.slice/hermes-managed-0-aabbcc05.scope\n",
        "0::/user.slice/hermes-managed-4242.scope\n",
        "0::/user.slice/hermes-managed-badname.scope\n",
        "0::/user.slice/hermes-managed-4242-debug.scope\n",
        "0::/user.slice/not-hermes-managed-4242-aabbcc01.scope\n",
        "0::/user.slice/hermes-managed-4242-aabbcc01.service\n",
        "",
    )):
        cg = _write_fake_cgroup(tmp_path, invalid, name=f"cgroup_invalid_{idx}")
        assert systemd_scope._managed_worker_cgroup_info(cg) == (False, False, None), invalid

    assert systemd_scope._managed_worker_cgroup_info(tmp_path / "missing") == (False, False, None)

    # Verify batch_cg is still intact on Linux, then disabled when _IS_LINUX is False.
    assert systemd_scope._managed_worker_cgroup_info(batch_cg) == (True, True, 1704017)
    monkeypatch.setattr(systemd_scope, "_IS_LINUX", False)
    assert systemd_scope._managed_worker_cgroup_info(batch_cg) == (False, False, None)


def test_is_supervised_gateway_process_semantics_unchanged_in_managed_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    """Global ``_is_supervised_gateway_process()`` must still return False for a managed worker."""
    cgroup = _write_fake_cgroup(
        tmp_path,
        f"0::/user.slice/user-1000.slice/user@1000.service/hermes.slice/"
        f"{systemd_scope.HERMES_BATCH_SLICE}/hermes-managed-{OWNING_GW_PID}-55ec24d8.scope\n",
    )
    real_helper = systemd_scope._managed_worker_cgroup_info
    monkeypatch.setattr(systemd_scope, "_IS_LINUX", True)
    monkeypatch.setattr(
        systemd_scope,
        "_managed_worker_cgroup_info",
        lambda cgroup_path=cgroup: real_helper(cgroup_path),
    )
    monkeypatch.setenv("_HERMES_GATEWAY", "1")
    monkeypatch.setenv("INVOCATION_ID", "abc123")
    monkeypatch.setattr("gateway.status.get_running_pid", lambda *a, **k: OWNING_GW_PID)

    assert systemd_scope._is_supervised_gateway_process() is False
    assert _gateway_lifecycle_protection_target() == (True, OWNING_GW_PID)


def test_managed_worker_blocks_raw_systemctl_restart_and_force_cannot_bypass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    _enter_managed_scope(monkeypatch, tmp_path, gw_pid=OWNING_GW_PID)
    cmd = "sudo -n systemctl restart --no-block hermes-gateway"

    blocked = gateway_lifecycle_block(
        command=cmd,
        env=None,
        env_type="local",
        cwd=str(tmp_path),
        workdir=None,
        session_key="managed-worker-test",
    )
    assert blocked is not None
    payload = json.loads(blocked)
    assert payload["exit_code"] == 1
    assert "Blocked:" in payload["error"]

    # End-to-end through terminal_tool(..., force=True): force=True MUST NOT bypass the guard.
    executed: list[str] = []

    class _NoExecEnv:
        uses_host_filesystem = True
        cwd = str(tmp_path)

        def execute(self, command: str, **kwargs):
            executed.append(command)
            raise AssertionError(f"Blocked command must never reach env.execute: {command!r}")

    monkeypatch.setattr(
        "tools.terminal_tool._acquire_env",
        lambda plan, task_id: _NoExecEnv(),
    )
    monkeypatch.setattr(
        "tools.terminal_tool._plan_execution",
        lambda command, **kwargs: SimpleNamespace(
            auto_background_command=None,
            env_type="local",
            cwd=str(tmp_path),
            effective_task_id="managed-worker-test",
            effective_timeout=30,
            config={},
            promoted_from_foreground_timeout=None,
        ),
    )
    forced_result = json.loads(terminal_tool(cmd, force=True, task_id="managed-worker-test"))
    assert forced_result["exit_code"] == 1
    assert "Blocked:" in forced_result["error"]
    assert executed == []


def test_managed_worker_allows_detached_planned_restart_wrapper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    _enter_managed_scope(monkeypatch, tmp_path, gw_pid=OWNING_GW_PID)

    # Tilde form: expand ~ inside tmp_path so the test exercises real script scanning hermetically.
    fake_home = tmp_path / "home"
    wrapper = fake_home / ".hermes" / "bin" / "hermes-planned-restart.sh"
    wrapper.parent.mkdir(parents=True)
    wrapper.write_text(_PLANNED_RESTART_WRAPPER_BODY, encoding="utf-8")
    monkeypatch.setenv("HOME", str(fake_home))

    tilde_cmd = (
        "systemd-run --user --unit=hermes-planned-restart-exec --collect "
        "~/.hermes/bin/hermes-planned-restart.sh --source slack-reload"
    )
    assert gateway_lifecycle_block(
        command=tilde_cmd,
        env=None,
        env_type="local",
        cwd=str(tmp_path),
        workdir=None,
        session_key="managed-worker-test",
    ) is None

    # Expanded absolute path form (canonical /home/hermes/.hermes/bin/hermes-planned-restart.sh
    # shape as well as a real on-disk wrapper under tmp_path).
    expanded_tmp_cmd = (
        f"systemd-run --user --unit=hermes-planned-restart-exec --collect "
        f"{wrapper} --source slack-reload"
    )
    assert gateway_lifecycle_block(
        command=expanded_tmp_cmd,
        env=None,
        env_type="local",
        cwd=str(tmp_path),
        workdir=None,
        session_key="managed-worker-test",
    ) is None

    # Also verify the literal expanded `/home/hermes/.hermes/bin/hermes-planned-restart.sh`
    # command string without touching production ~/.hermes under HomeIOGuard.
    canonical_path = "/home/hermes/.hermes/bin/hermes-planned-restart.sh"
    from cron import lifecycle_guard as lg

    real_read_checked = lg._read_referenced_script_checked

    def _stub_canonical_read(path: Path, **kwargs):
        if str(path) == canonical_path:
            return _PLANNED_RESTART_WRAPPER_BODY, False, None
        return real_read_checked(path, **kwargs)

    monkeypatch.setattr(lg, "_read_referenced_script_checked", _stub_canonical_read)
    expanded_canonical_cmd = (
        "systemd-run --user --unit=hermes-planned-restart-exec --collect "
        "/home/hermes/.hermes/bin/hermes-planned-restart.sh --source slack-reload"
    )
    assert gateway_lifecycle_block(
        command=expanded_canonical_cmd,
        env=None,
        env_type="local",
        cwd=str(tmp_path),
        workdir=None,
        session_key="managed-worker-test",
    ) is None


def test_managed_worker_blocks_owning_gateway_pid_not_worker_pid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    _enter_managed_scope(monkeypatch, tmp_path, gw_pid=OWNING_GW_PID)

    protected, gw_pid = _gateway_lifecycle_protection_target()
    assert protected is True
    assert gw_pid == OWNING_GW_PID
    assert gw_pid != WORKER_PID

    # Killing the owning gateway PID MUST be blocked.
    blocked = gateway_lifecycle_block(
        command=f"kill {OWNING_GW_PID}",
        env=None,
        env_type="local",
        cwd=str(tmp_path),
        workdir=None,
        session_key="managed-worker-test",
    )
    assert blocked is not None
    assert json.loads(blocked)["exit_code"] == 1

    # Killing the worker's own PID (or an unrelated PID) is NOT misclassified as the gateway PID.
    assert gateway_lifecycle_block(
        command=f"kill {WORKER_PID}",
        env=None,
        env_type="local",
        cwd=str(tmp_path),
        workdir=None,
        session_key="managed-worker-test",
    ) is None

    # Remote backends still receive gateway_pid=None (distinct PID namespace).
    assert gateway_lifecycle_block(
        command=f"kill {OWNING_GW_PID}",
        env=None,
        env_type="docker",
        cwd=str(tmp_path),
        workdir=None,
        session_key="managed-worker-test",
    ) is None


def test_managed_worker_falls_back_to_live_gateway_pid_when_scope_pid_absent(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(systemd_scope, "_is_supervised_gateway_process", lambda: False)
    monkeypatch.setattr(
        systemd_scope,
        "_managed_worker_cgroup_info",
        lambda: systemd_scope.ManagedWorkerCgroupInfo(True, True, None),
    )
    monkeypatch.setattr("gateway.status.get_running_pid", lambda cleanup_stale=False: OWNING_GW_PID)

    assert _gateway_lifecycle_protection_target() == (True, OWNING_GW_PID)


def test_external_shell_outside_gateway_and_managed_scope_stays_allowed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    _enter_external_shell(monkeypatch, tmp_path)

    assert _gateway_lifecycle_protection_target() == (False, None)
    assert gateway_lifecycle_block(
        command="sudo -n systemctl restart --no-block hermes-gateway",
        env=None,
        env_type="local",
        cwd=str(tmp_path),
        workdir=None,
        session_key="external-shell-test",
    ) is None
    assert gateway_lifecycle_block(
        command=f"kill {OWNING_GW_PID}",
        env=None,
        env_type="local",
        cwd=str(tmp_path),
        workdir=None,
        session_key="external-shell-test",
    ) is None


def test_hosted_scope_exemption_preserved_inside_managed_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    _enter_managed_scope(monkeypatch, tmp_path, gw_pid=OWNING_GW_PID)
    monkeypatch.setattr("terminal_backends.hosted_scope.hosted_scope", lambda: object())

    assert gateway_lifecycle_block(
        command="sudo -n systemctl restart --no-block hermes-gateway",
        env=None,
        env_type="local",
        cwd=str(tmp_path),
        workdir=None,
        session_key="hosted-test",
    ) is None
    assert gateway_lifecycle_block(
        command=f"kill {OWNING_GW_PID}",
        env=None,
        env_type="local",
        cwd=str(tmp_path),
        workdir=None,
        session_key="hosted-test",
    ) is None
