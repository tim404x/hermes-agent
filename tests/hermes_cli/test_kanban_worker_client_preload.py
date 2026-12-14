"""Regression tests for eager reconnect-module preloading and forced-restart tolerance
in kanban_worker_client.

Root cause (14 Dec 2026, t_b7b10b7d): an in-place checkout update replaced ``gateway/status.py``
(and ``hermes_cli/setup_platforms.py``) on disk while 12 long-lived ``kanban_worker_client``
submitters still held the older ``hermes_constants`` in ``sys.modules``. When the gateway
restarted, 11 of 12 submitters entered ``missing_owner_state()`` -> lazy
``from gateway.status import _is_gateway_runtime_lock_active_strict`` (and on the absent-owner
service-discovery path, ``gateway_runtime_service._systemd`` -> ``hermes_cli.gateway`` ->
``hermes_cli.setup_platforms``) and crashed immediately with
``ImportError: cannot import name 'profile_layout_name' from 'hermes_constants'`` instead of
waiting out ``OWNER_WAIT_S``.
"""
from __future__ import annotations

import ast
import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
import sys

import pytest

from hermes_cli import gateway_runtime_discovery as grd
from hermes_cli import gateway_runtime_service as grs
from hermes_cli import kanban_worker_client as kwc
from hermes_cli.gateway_client import GatewayClientError, GatewayUnavailableError


def test_preload_reconnect_modules_imports_all_declared_modules():
    """Every module in ``_RECONNECT_PRELOAD_MODULES`` loads cleanly into ``sys.modules``."""
    kwc._preload_reconnect_modules()
    missing = [name for name in kwc._RECONNECT_PRELOAD_MODULES if name not in sys.modules]
    assert missing == []


def test_reconnect_paths_survive_hermes_constants_skew_after_preload(tmp_path, monkeypatch):
    """Exact 14 Dec reproduction across BOTH routes to ``profile_layout_name``:
    1. ``missing_owner_state()`` -> ``gateway.status``
    2. ``discover_existing_gateway_service()`` -> ``hermes_cli.gateway`` -> ``setup_platforms``
    Once preloaded at worker startup, removing ``profile_layout_name`` from ``hermes_constants``
    must NOT trigger a lazy re-import ``ImportError`` on either path."""
    kwc._preload_reconnect_modules()
    import hermes_constants

    monkeypatch.delattr(hermes_constants, "profile_layout_name", raising=False)
    assert grd.missing_owner_state(tmp_path) == "absent"
    # Second route: service discovery imports hermes_cli.gateway -> setup_platforms.
    monkeypatch.setattr(grs, "_exists", lambda _p: False)
    assert grs.discover_existing_gateway_service(tmp_path, deadline=9999999999.0) is None


def test_reconnect_preload_covers_critical_lazy_imports():
    """Guard against future drift: lazy imports across discovery, service inspection, and
    multiplex-mode reconnect paths stay covered by ``_RECONNECT_PRELOAD_MODULES``."""
    repo_root = Path(kwc.__file__).resolve().parent.parent
    preloaded = set(kwc._RECONNECT_PRELOAD_MODULES)

    targets = [
        ("hermes_cli/gateway_runtime_discovery.py", {"missing_owner_state", "_home_hash_for_socket"}),
        ("hermes_cli/gateway_runtime_service.py", {"_systemd", "_launchd"}),
        ("hermes_cli/gateway_multiplex_mode.py", {"host_serves_named_profile", "recorded_standalone_reason"}),
        ("hermes_cli/kanban_worker_client.py", {"_exit_code"}),
    ]
    for rel_path, fn_names in targets:
        tree = ast.parse((repo_root / rel_path).read_text(encoding="utf-8"))
        discovered: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in fn_names:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.ImportFrom) and sub.module:
                        if sub.module.startswith(("hermes_cli.", "gateway.", "agent.")):
                            discovered.add(sub.module)
                        elif sub.module in ("hermes_cli", "gateway", "agent"):
                            for alias in sub.names:
                                candidate = f"{sub.module}.{alias.name}"
                                if (repo_root / (candidate.replace(".", "/") + ".py")).exists():
                                    discovered.add(candidate)
        missing = discovered - preloaded
        assert missing == set(), f"{rel_path} lazy imports missing from _RECONNECT_PRELOAD_MODULES: {missing}"


def test_run_preloads_before_connect_and_wraps_unexpected_import_error(monkeypatch):
    """``run()`` calls ``_preload_reconnect_modules()`` before dialing, and converts any
    unexpected ``ImportError`` inside ``connect_gateway()`` into ``GatewayClientError``
    so ``_submit()`` prints a structured refusal and writes the exit trailer."""
    calls: list[str] = []
    real_preload = kwc._preload_reconnect_modules

    def spy_preload():
        calls.append("preload")
        real_preload()

    @asynccontextmanager
    async def failing_connect():
        calls.append("connect")
        raise ImportError("cannot import name 'profile_layout_name' from 'hermes_constants'")
        yield  # pragma: no cover

    monkeypatch.delenv("HERMES_TUI_GATEWAY_URL", raising=False)
    monkeypatch.setattr(kwc, "_preload_reconnect_modules", spy_preload)
    monkeypatch.setattr("hermes_cli.gateway_client.connect_gateway", failing_connect)

    with pytest.raises(GatewayClientError, match="mixed-checkout ImportError.*profile_layout_name"):
        asyncio.run(kwc.run({"board": "default", "task_id": "t_1", "run_id": 1, "claim_lock": "h:1"}, "/tmp/b.db"))
    assert calls == ["preload", "connect"]


def test_service_failed_retried_only_for_already_admitted_worker(monkeypatch):
    """During a forced restart (SIGKILL -> reset-failed -> start), systemd briefly reports
    ActiveState=failed. An already-admitted worker rides out that window inside OWNER_WAIT_S,
    while a cold unadmitted dial still fails closed immediately on service_failed."""
    exc = GatewayUnavailableError("Gateway inaccessible: service_failed", state="inaccessible", reason_code="service_failed")
    assert kwc._retryable_for_claim(exc, kwc._Claim(answered=0.0, admission_id=None)) is False
    assert kwc._retryable_for_claim(exc, kwc._Claim(answered=0.0, admission_id="adm_1")) is True

    # End-to-end run(): admit -> transient service_failed on redial -> reconnect -> settled receipt.
    dial_count = 0

    class _FakeClient:
        def __init__(self, mode):
            self.mode = mode
            self.events = asyncio.Queue()

        async def rpc(self, method, _timeout=None, **kwargs):
            if method == "kanban.run":
                return {"session_id": "s1", "receipt": {"admission_id": "adm_1", "status": "admitted"}}
            if method == "prompt.receipt":
                if self.mode == "drop":
                    raise GatewayClientError("Gateway connection closed")
                return {"admission_id": "adm_1", "status": "terminal", "outcome": "completed"}
            raise AssertionError(f"unexpected method {method}")

    @asynccontextmanager
    async def scripted_connect():
        nonlocal dial_count
        dial_count += 1
        if dial_count == 1:
            yield _FakeClient("drop")
        elif dial_count == 2:
            raise exc
        else:
            yield _FakeClient("done")

    async def fast_sleep(_sec):
        return None

    monkeypatch.delenv("HERMES_TUI_GATEWAY_URL", raising=False)
    monkeypatch.setattr("hermes_cli.gateway_client.connect_gateway", scripted_connect)
    monkeypatch.setattr(asyncio, "sleep", fast_sleep)
    monkeypatch.setattr(kwc, "_exit_code", lambda receipt, params, board_db: 0 if receipt["outcome"] == "completed" else 1)

    rc = asyncio.run(kwc.run({"board": "default", "task_id": "t_1", "run_id": 1, "claim_lock": "h:1"}, "/tmp/b.db"))
    assert rc == 0
    assert dial_count == 3
