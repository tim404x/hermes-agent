"""PR-C Subsystem 1 regression tests: Terminal pre-exec guard, atomic lifecycle state machine,
non-blocking foreground scope teardown, and native local search_files."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest


class _HostEnvStub:
    uses_host_filesystem = True

    def __init__(self, cwd: str):
        self.cwd = cwd
        self.execute_calls: list[str] = []

    def execute(self, cmd: str, **kwargs):
        self.execute_calls.append(cmd)
        raise AssertionError(f"read_remote_script must NEVER call env.execute on host fs: {cmd!r}")


def test_host_filesystem_guard_never_invokes_env_execute(tmp_path):
    """When env.uses_host_filesystem is True, gateway_lifecycle_block must never pass or call
    read_remote_script / env.execute('head ...'), even for missing or binary scripts."""
    from tools.terminal_tool_guards import gateway_lifecycle_block

    bin_file = tmp_path / "payload.bin"
    bin_file.write_bytes(b"\x00\x01\x02binary data payload\x00\xff")
    env = _HostEnvStub(str(tmp_path))

    # Missing script, binary with NUL, and data file must all avoid env.execute.
    assert gateway_lifecycle_block(
        command=f"bash {tmp_path}/does_not_exist.sh", env=env, env_type="local",
        workdir=str(tmp_path), cwd=str(tmp_path), session_key="test",
    ) is None
    assert gateway_lifecycle_block(
        command=f"bash {bin_file}", env=env, env_type="local",
        workdir=str(tmp_path), cwd=str(tmp_path), session_key="test",
    ) is None
    assert env.execute_calls == []


def test_tristate_local_read_rejects_nul_binary_but_fails_closed_on_oversized_text(tmp_path):
    """Benign binary files containing NUL bytes return (None, False); NUL-obfuscated lifecycle
    payloads are still caught; oversized text scripts fail closed with (None, True); normal
    scripts with lifecycle restarts still block."""
    from cron import lifecycle_guard as lg

    nul_bin = tmp_path / "image.dat"
    nul_bin.write_bytes(b"HEADER\x00\x01\x02\x03binary payload\x00\xff")
    assert lg._read_referenced_script(nul_bin) == (None, False)

    # NUL-obfuscated lifecycle command (#77927) is still caught!
    nul_obf = tmp_path / "obf.sh"
    nul_obf.write_bytes(b"hermes\x00 gateway restart\n")
    blocked_obf, _ = lg.scan_gateway_lifecycle(f"bash {nul_obf}", cwd=str(tmp_path))
    assert blocked_obf is True

    oversized_txt = tmp_path / "big.sh"
    oversized_txt.write_text("#!/bin/sh\necho ok\n" + ("# padding line\n" * 80_000), encoding="utf-8")
    assert oversized_txt.stat().st_size > lg._MAX_REFERENCED_SCRIPT_BYTES
    assert lg._read_referenced_script(oversized_txt) == (None, True)
    blocked, _ = lg.scan_gateway_lifecycle(f"bash {oversized_txt}", cwd=str(tmp_path))
    assert blocked is True

    restart_sh = tmp_path / "restart.sh"
    restart_sh.write_text("#!/bin/sh\nhermes gateway restart\n", encoding="utf-8")
    blocked, _ = lg.scan_gateway_lifecycle(f"bash {restart_sh}", cwd=str(tmp_path))
    assert blocked is True


def test_non_script_data_files_and_python_heredoc_not_shell_tokenized(tmp_path):
    """Multi-KB Python heredoc bodies and non-script data files must not be shlex-tokenized,
    while referenced shell scripts inside heredocs are still scanned."""
    from cron import lifecycle_guard as lg

    big_py_body = "\n".join(f"data_{i} = 'unclosed quote \" value {i} /tmp/report_{i}.json'" for i in range(400))
    cmd = f"python3 - <<'PY'\n{big_py_body}\nPY\n"
    t0 = time.monotonic()
    blocked, _ = lg.scan_gateway_lifecycle(cmd, cwd=str(tmp_path))
    elapsed = time.monotonic() - t0
    assert blocked is False
    assert elapsed < 0.5

    # Data file mentioned in heredoc is ignored, while an actual lifecycle script is still caught.
    evil = tmp_path / "ops_restart.sh"
    evil.write_text("#!/bin/sh\nsystemctl --user restart hermes-gateway\n", encoding="utf-8")
    cmd_evil = f"python3 - <<'PY'\nimport subprocess\nsubprocess.run(['bash', '{evil}'])\nPY\n"
    blocked_evil, _ = lg.scan_gateway_lifecycle(cmd_evil, cwd=str(tmp_path))
    assert blocked_evil is True


def test_cancel_event_stops_lifecycle_scan_immediately(tmp_path):
    """Cooperative cancel_event aborts script walking cleanly without raising or hanging."""
    from cron import lifecycle_guard as lg

    script = tmp_path / "noop.sh"
    script.write_text("#!/bin/sh\necho hi\n", encoding="utf-8")
    cancel = threading.Event()
    cancel.set()

    read_calls = 0

    def _remote_spy(_path: str):
        nonlocal read_calls
        read_calls += 1
        return ("echo hi", False)

    blocked, _ = lg.scan_gateway_lifecycle(
        f"bash {script}", cwd=str(tmp_path), read_remote_script=_remote_spy, cancel_event=cancel,
    )
    # Fail-closed on cancellation while immediately stopping script reads (zero remote reads).
    assert blocked is True
    assert read_calls == 0


def test_exec_lifecycle_cancellation_latch_and_single_flight_teardown():
    """Atomic _ExecLifecycle prevents late-spawn orphans after cancel and guarantees
    single-flight teardown (kill_fn runs at most once across concurrent callers)."""
    from terminal_backends.environment import _ExecLifecycle

    # Case 1: Timeout cancels while SPAWNING -> mark_running returns False (late-spawn caught).
    lc = _ExecLifecycle()
    assert lc.begin_spawn() is True
    proc_before, should_kill = lc.cancel()
    assert proc_before is None and should_kill is False
    assert lc.state == "CANCELLED"
    fake_proc = object()
    assert lc.mark_running(fake_proc) is False

    # Case 2: Concurrent kill attempts invoke kill_fn strictly ONCE.
    lc2 = _ExecLifecycle()
    assert lc2.begin_spawn() is True
    assert lc2.mark_running(fake_proc) is True
    kill_count = 0
    kill_gate = threading.Event()

    def _slow_kill(_p):
        nonlocal kill_count
        kill_count += 1
        time.sleep(0.05)
        kill_gate.set()

    t1 = threading.Thread(target=lc2.run_kill_once, args=(fake_proc, _slow_kill))
    t2 = threading.Thread(target=lc2.run_kill_once, args=(fake_proc, _slow_kill))
    t1.start()
    t2.start()
    t1.join(timeout=2)
    t2.join(timeout=2)
    assert kill_count == 1
    assert lc2.state == "REAPED"
    assert lc2.teardown_done.is_set()


def test_stop_foreground_scope_unit_uses_non_blocking_stop():
    """_stop_foreground_scope_unit must pass no_block=True to _stop_systemd_unit."""
    from terminal_backends import local as local_mod

    proc = SimpleNamespace(_hermes_scope_unit="hermes-fg-test.scope")
    with patch.object(local_mod.systemd_scope, "_stop_systemd_unit", return_value=True) as mock_stop:
        local_mod._stop_foreground_scope_unit(proc)
    mock_stop.assert_called_once_with("hermes-fg-test.scope", no_block=True)


def test_local_search_files_directory_search_and_mtime_sort_avoid_env_execute(tmp_path):
    """On LocalEnvironment, _search_directories_with_find and _sort_paths_by_mtime run natively
    without shelling out through LocalEnvironment.execute(timeout=30)."""
    from terminal_backends.local import LocalEnvironment
    from tools.builtin.files.operations import ShellFileOperations

    sub = tmp_path / "alpha_dir"
    sub.mkdir()
    f1 = sub / "a.txt"
    f2 = sub / "b.txt"
    f1.write_text("one", encoding="utf-8")
    f2.write_text("two", encoding="utf-8")

    env = LocalEnvironment(cwd=str(tmp_path))
    ops = ShellFileOperations(env).searcher

    with patch.object(env, "execute", side_effect=AssertionError("LocalEnvironment.execute must not be called")):
        dirs, limit_reason = ops._search_directories_with_find("alpha*", str(tmp_path), fetch_limit=10)
        sorted_files = ops._sort_paths_by_mtime([str(f1), str(f2)])

    assert limit_reason is None
    assert any(Path(d).name == "alpha_dir" for d in dirs)
    assert set(sorted_files) == {str(f1), str(f2)}

    # Hidden ancestor directory (like ~/.hermes/kanban/workspaces/...) with relative path="."
    # must NOT drop all results and must keep relative output parity.
    hidden_ws = tmp_path / ".hermes" / "ws"
    (hidden_ws / "alpha_hidden_ws").mkdir(parents=True)
    env_hidden = LocalEnvironment(cwd=str(hidden_ws))
    ops_hidden = ShellFileOperations(env_hidden).searcher
    with patch.object(env_hidden, "execute", side_effect=AssertionError("LocalEnvironment.execute must not be called")):
        h_dirs, h_reason = ops_hidden._search_directories_with_find("alpha*", ".", fetch_limit=10)
    assert h_reason is None
    assert h_dirs == ["./alpha_hidden_ws"]


def test_ascii_magic_prefix_and_trailing_nul_cannot_bypass_lifecycle_guard(tmp_path):
    """Pure-ASCII container magics (%PDF-1.4) and trailing NULs past byte 80 cannot bypass
    gateway_lifecycle_block / gateway_pid scanning, and URLs in heredocs do not become UNC paths."""
    from cron import lifecycle_guard as lg

    pdf_spoof = tmp_path / "spoof.sh"
    pdf_spoof.write_bytes(b"%PDF-1.4\nhermes gateway restart\n")
    blocked_pdf, _ = lg.scan_gateway_lifecycle(f"bash {pdf_spoof}", cwd=str(tmp_path))
    assert blocked_pdf is True

    trailing_nul = tmp_path / "trail.sh"
    trailing_nul.write_bytes(b"#!/bin/bash\nkill -9 987654\n" + (b"#" * 100) + b"\n\x00\n")
    blocked_pid, _ = lg.scan_gateway_lifecycle(
        f"bash {trailing_nul}", cwd=str(tmp_path), gateway_pid=987654,
    )
    assert blocked_pid is True

    # URL stripped (no UNC //example.com match), bare script name extracted.
    extracted = lg._extract_mentioned_paths(
        "url = 'https://example.com/a/b.sh'; subprocess.run(['bash', 'restart.sh'])",
        cwd=str(tmp_path),
    )
    assert all(not str(p).startswith("//") for p in extracted)
    assert (tmp_path / "restart.sh") in extracted
