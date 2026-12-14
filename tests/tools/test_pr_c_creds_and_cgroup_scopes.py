"""PR-C Subsystem 4 regression tests: Google creds symlink containment allowlist and
hermes-batch.slice cgroup scoping for code_kernel, browser_use_cli, and LSP servers."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import terminal_backends.credential_files as _cred_mod
from gateway.systemd_scope import GatewayChildDispatch


@pytest.fixture(autouse=True)
def _reset_cred_registry():
    _cred_mod.clear_credential_files()
    _cred_mod._config_files = {}
    yield
    _cred_mod.clear_credential_files()
    _cred_mod._config_files = {}


@pytest.mark.platforms("posix")
def test_multi_profile_google_creds_symlink_allowed_and_escapes_blocked(tmp_path, monkeypatch):
    """Direct-child service-token symlinks into <default_root>/google-creds are allowed across
    profiles; every other symlink escape or non-service-token link stays strictly refused."""
    default_root = tmp_path / ".hermes"
    google_creds = default_root / "google-creds"
    google_creds.mkdir(parents=True)
    tok = google_creds / "google_token_user@example.com.json"
    tok.write_text('{"access_token": "ok"}', encoding="utf-8")
    sec = google_creds / "google_client_secret.json"
    sec.write_text('{"installed": {}}', encoding="utf-8")

    # Multi-profile home under default_root/profiles/apex
    profile_home = default_root / "profiles" / "apex"
    profile_home.mkdir(parents=True)
    (profile_home / "google_token.json").symlink_to(tok)
    (profile_home / "google_client_secret.json").symlink_to(sec)

    # Disallowed symlinks: non-service-token name, nested subdir link, target outside google-creds, traversal.
    (profile_home / "other_token.json").symlink_to(tok)
    nested = profile_home / "sub"
    nested.mkdir()
    (nested / "google_token.json").symlink_to(tok)
    outside = tmp_path / "outside_secret.json"
    outside.write_text('{"secret": 1}', encoding="utf-8")
    (default_root / ".env").write_text("API_KEY=bad\n", encoding="utf-8")

    monkeypatch.setenv("HERMES_HOME", str(profile_home))
    monkeypatch.setattr(_cred_mod, "get_default_hermes_root", lambda home=None: default_root)

    assert _cred_mod.register_credential_file("google_token.json") is True
    assert _cred_mod.register_credential_file("google_client_secret.json") is True
    mounts = {m["container_path"]: m["host_path"] for m in _cred_mod.get_credential_file_mounts()}
    assert mounts["/root/.hermes/google_token.json"] == str(tok.resolve())
    assert mounts["/root/.hermes/google_client_secret.json"] == str(sec.resolve())

    # All non-allowlisted paths MUST still be rejected.
    assert _cred_mod.register_credential_file("other_token.json") is False
    assert _cred_mod.register_credential_file("sub/google_token.json") is False
    assert _cred_mod.register_credential_file("../.env") is False

    # Pointing google_token.json outside google-creds must be refused.
    (profile_home / "google_token.json").unlink()
    (profile_home / "google_token.json").symlink_to(outside)
    assert _cred_mod.register_credential_file("google_token.json") is False

    # Symlinked google-creds directory itself must be refused (containment bypass guard).
    fake_root = tmp_path / "sym_root"
    fake_prof = fake_root / "profiles" / "beta"
    fake_prof.mkdir(parents=True)
    (fake_root / "google-creds").symlink_to(tmp_path)
    (fake_prof / "google_token.json").symlink_to(outside)
    monkeypatch.setenv("HERMES_HOME", str(fake_prof))
    monkeypatch.setattr(_cred_mod, "get_default_hermes_root", lambda home=None: fake_root)
    assert _cred_mod.register_credential_file("google_token.json") is False


def test_code_kernel_browser_cli_and_lsp_scope_into_hermes_batch_slice(tmp_path, monkeypatch):
    """execute_code kernels, browser_use_cli harness invocations, and LSP servers all request
    hermes-batch.slice scoping via restart_safe_gateway_child_argv(..., batch=True) with unique
    per-spawn unit suffixes (no systemd unit collisions) and zero os.environ secret leakage,
    and LSP servers default RAYON_NUM_THREADS=2."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret-must-not-leak")
    monkeypatch.setenv("XDG_RUNTIME_DIR", "/run/user/1000")

    # 1. browser_use_cli._run_cli_killing_process_group — two calls get distinct unit suffixes & scrubbed env.
    from tools import browser_use_cli as bu

    seen_calls: list[dict] = []

    def _fake_dispatch(cmd, **kwargs):
        seen_calls.append({"cmd": list(cmd), **kwargs})
        return GatewayChildDispatch("scoped", ["systemd-run", "--user", "--scope", "--slice=hermes-batch.slice", "--", *cmd])

    fake_proc = MagicMock()
    fake_proc.communicate.return_value = ("ok", "")
    fake_proc.returncode = 0
    with patch("gateway.systemd_scope.restart_safe_gateway_child_argv", side_effect=_fake_dispatch), \
         patch("tools.browser_use_cli.subprocess.Popen", return_value=fake_proc) as mock_popen:
        res1 = bu._run_cli_killing_process_group(["browser-use", "run"], "print(1)", {"PATH": "/usr/bin"}, 10)
        res2 = bu._run_cli_killing_process_group(["browser-use", "run"], "print(2)", {"PATH": "/usr/bin"}, 10)
    assert res1.returncode == 0 and res2.returncode == 0
    assert seen_calls[-1]["batch"] is True
    assert seen_calls[-1]["unit_suffix"].startswith("browser-harness-")
    assert seen_calls[-1]["unit_suffix"] != seen_calls[-2]["unit_suffix"]
    assert mock_popen.call_args.args[0][0] == "systemd-run"
    assert "--slice=hermes-batch.slice" in mock_popen.call_args.args[0]
    assert "ANTHROPIC_API_KEY" not in (mock_popen.call_args.kwargs.get("env") or {})

    # 2. agent.lsp.client.LSPClient._spawn sets RAYON_NUM_THREADS=2, unique suffix, and scrubs host secrets.
    from agent.lsp.client import LSPClient

    lsp_dispatch_calls: list[dict] = []

    def _fake_lsp_dispatch(cmd, **kwargs):
        lsp_dispatch_calls.append({"cmd": list(cmd), **kwargs})
        return GatewayChildDispatch("scoped", ["systemd-run", "--user", "--scope", "--slice=hermes-batch.slice", "--", *cmd])

    captured_exec: list[dict] = []

    async def _fake_create_subprocess_exec(*args, **kwargs):
        captured_exec.append({"args": args, "env": kwargs.get("env") or {}})
        proc = MagicMock()
        proc.pid = 424242
        proc.stderr = AsyncMock()
        proc.stderr.readline = AsyncMock(return_value=b"")
        proc.stdout = AsyncMock()
        proc.stdout.readline = AsyncMock(return_value=b"")
        return proc

    async def _run_lsp():
        for _ in range(2):
            client = LSPClient(server_id="ty", workspace_root=str(tmp_path), command=["ty", "server"], cwd=str(tmp_path))
            with patch("gateway.systemd_scope.restart_safe_gateway_child_argv", side_effect=_fake_lsp_dispatch), \
                 patch("asyncio.create_subprocess_exec", side_effect=_fake_create_subprocess_exec), \
                 patch("agent.lsp.client.own_process_groups"), \
                 patch("agent.lsp.client.register_child"):
                await client._spawn()
                if client._stderr_task:
                    client._stderr_task.cancel()
                if client._reader_task:
                    client._reader_task.cancel()

    asyncio.run(_run_lsp())
    assert lsp_dispatch_calls[-1]["batch"] is True
    assert lsp_dispatch_calls[-1]["unit_suffix"].startswith("lsp-ty-")
    assert lsp_dispatch_calls[-1]["unit_suffix"] != lsp_dispatch_calls[-2]["unit_suffix"]
    assert captured_exec[-1]["args"][0] == "systemd-run"
    assert "--slice=hermes-batch.slice" in captured_exec[-1]["args"]
    assert captured_exec[-1]["env"].get("RAYON_NUM_THREADS") == "2"
    assert "ANTHROPIC_API_KEY" not in captured_exec[-1]["env"]

    # 3. tools.code_kernel._spawn wraps kernel command with batch=True, unique suffix, and zero secret leak.
    from tools import code_kernel as ck

    ck_dispatch_calls: list[dict] = []

    def _fake_ck_dispatch(cmd, **kwargs):
        ck_dispatch_calls.append({"cmd": list(cmd), **kwargs})
        return GatewayChildDispatch("scoped", ["systemd-run", "--user", "--scope", "--slice=hermes-batch.slice", "--", *cmd])

    for _ in range(2):
        kernel = ck.SessionKernel(("test", "k"))
        fake_kproc = MagicMock()
        fake_kproc.stdout = iter(())
        fake_kproc.stderr = iter(())
        try:
            with patch("gateway.systemd_scope.restart_safe_gateway_child_argv", side_effect=_fake_ck_dispatch), \
                 patch("hermes_cli.process_identity.spawn_owned", return_value=fake_kproc) as mock_spawn, \
                 patch.object(ck, "_ensure_background_reaper"), \
                 patch("threading.Thread"):
                ck._spawn(
                    kernel,
                    child_python="/usr/bin/python3",
                    child_cwd=str(tmp_path),
                    max_tool_calls=5,
                    sandbox_tools=frozenset(),
                )
            assert mock_spawn.call_args.args[0][0] == "systemd-run"
            assert "--slice=hermes-batch.slice" in mock_spawn.call_args.args[0]
            assert "ANTHROPIC_API_KEY" not in (mock_spawn.call_args.kwargs.get("env") or {})
        finally:
            sock = getattr(kernel, "rpc_sock", None)
            if sock is not None:
                sock.close()
            if kernel.tmpdir:
                import shutil
                shutil.rmtree(kernel.tmpdir, ignore_errors=True)
    assert ck_dispatch_calls[-1]["batch"] is True
    assert ck_dispatch_calls[-1]["unit_suffix"].startswith("code-kernel-")
    assert ck_dispatch_calls[-1]["unit_suffix"] != ck_dispatch_calls[-2]["unit_suffix"]
