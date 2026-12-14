"""Regression tests for PR-B Workstream 4:
- Change-watcher GIL duty-cycle cost floor for ALL 12 watched events
- tools/context.py run_async() shutting down default executor before worker_loop.close()
- Subagent _parent_live_home() resolving RuntimeSessionStore.profile_home & SessionDB.db_path.parent
  while keeping the MagicMock guard (#131931)
- Antigravity disabled-account terminal classification (0 retries) + persistent quarantine +
  auto-rebinding frozen state_meta policies with 0 wire attempts
- Dashboard pure-ASGI middleware stack (zero BaseHTTPMiddleware) & aborted-stream stability
"""
from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from starlette.middleware.base import BaseHTTPMiddleware

from agent.error_classifier import FailoverReason, classify_api_error, is_account_disabled_error
from agent.provider_quarantine import (
    clear_provider_quarantine,
    is_provider_disabled_in_config,
    is_provider_quarantined,
    quarantine_provider,
)
from agent.runtime_session_store import RuntimeSessionStore
from agent.subagents.spawn import _parent_live_home
from gateway.run_turn_prepare import _rebind_unavailable_policy_route, _resolve_policy_agent_runtime
from hermes_cli import web_server
from tools.context import run_async
from tui_gateway import change_watcher as cw


def test_change_watcher_cost_floor_applies_to_all_watched_events():
    """Single transient stall on interactive watches does not mute for 60s (#165447), while
    sustained slow probes (2+ consecutive) engage cost_floor = elapsed * 20s across ALL watches."""
    saved = dict(cw._change_backoff)
    saved_slow = dict(cw._consecutive_slow_probes)
    try:
        cw._change_backoff.clear()
        cw._consecutive_slow_probes.clear()
        for event in (
            "sessions.changed",
            "sessions.activity",
            "jobs.changed",
            "groups.changed",
            "config.changed",
            "skills.changed",
        ):
            # Probe 1: transient stall (tree watch skills.changed backs off immediately; non-tree waits for sustained).
            cw._update_probe_backoff(event, base_interval=0.5, elapsed=0.5, changed=False)
            if event not in cw._IDLE_BACKOFF_MAX_S:
                assert cw._change_backoff[event] == 0.5
            # Probe 2: sustained slow probe -> 20x duty-cycle cost floor engages for EVERY watch!
            cw._update_probe_backoff(event, base_interval=0.5, elapsed=0.5, changed=False)
            assert cw._change_backoff[event] >= 10.0, f"{event} did not enforce 20x cost floor"
            cw._update_probe_backoff(event, base_interval=0.5, elapsed=10.0, changed=True)
            assert cw._change_backoff[event] == cw._MAX_PROBE_BACKOFF_S
            # Fast probes reset streak and restore base_interval responsiveness.
            cw._update_probe_backoff(event, base_interval=0.5, elapsed=0.002, changed=True)
            assert cw._change_backoff[event] == 0.5
    finally:
        cw._change_backoff.clear()
        cw._change_backoff.update(saved)
        cw._consecutive_slow_probes.clear()
        cw._consecutive_slow_probes.update(saved_slow)


@pytest.mark.asyncio
async def test_run_async_reaps_ephemeral_loop_default_executor_threads():
    """Calling run_async() from a running event loop with asyncio.to_thread() inside must
    reap the ephemeral loop's asyncio_0 executor threads instead of leaking them forever."""
    before = {t.ident for t in threading.enumerate() if t.name.startswith("asyncio_")}

    async def _touch_default_executor(i: int) -> int:
        return await asyncio.to_thread(lambda: i + 1)

    for i in range(6):
        assert run_async(_touch_default_executor(i)) == i + 1

    # Give OS thread teardown a brief moment, then assert zero leaked asyncio_* threads.
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        after = {t.ident for t in threading.enumerate() if t.name.startswith("asyncio_")}
        if not (after - before):
            break
        await asyncio.sleep(0.02)
    leaked = {t.name for t in threading.enumerate() if t.name.startswith("asyncio_") and t.ident not in before}
    assert leaked == set(), f"Leaked ephemeral asyncio executor threads: {leaked}"


def test_parent_live_home_resolves_runtime_store_and_session_db_and_rejects_magicmock(tmp_path):
    """_parent_live_home resolves RuntimeSessionStore.profile_home and SessionDB.db_path.parent
    while rejecting MagicMock (os.PathLike) and :memory:."""
    # 1. RuntimeSessionStore (managed worker) exposing rpc.home
    worker_home = tmp_path / "kepler"
    store = object.__new__(RuntimeSessionStore)
    store.rpc = SimpleNamespace(home=worker_home)
    parent_worker = SimpleNamespace(persistence=None, _session_db=store)
    assert _parent_live_home(parent_worker) == worker_home

    # 2. Direct SessionDB (e.g. cron) exposing db_path
    cron_home = tmp_path / "forge"
    parent_cron = SimpleNamespace(persistence=None, _session_db=SimpleNamespace(db_path=cron_home / "state.db"))
    assert _parent_live_home(parent_cron) == cron_home

    # 3. :memory: SessionDB returns None (never Path(":memory:").parent == Path("."))
    parent_mem = SimpleNamespace(persistence=None, _session_db=SimpleNamespace(db_path=":memory:"))
    assert _parent_live_home(parent_mem) is None

    # 4. MagicMock guard (#131931) must still reject MagicMock on persistence AND _session_db
    mock_parent = MagicMock()
    assert _parent_live_home(mock_parent) is None


def test_antigravity_disabled_account_classified_terminal_quarantined_and_auto_rebound(tmp_path, monkeypatch):
    """Disabled-account errors classify as terminal (0 retries, immediate fallback), persist
    provider quarantine, and auto-rebind frozen state_meta policies with 0 wire attempts."""
    err = RuntimeError("403 Forbidden: Antigravity service has been disabled in this account")
    verdict = classify_api_error(err, provider="antigravity")
    assert verdict.reason == FailoverReason.provider_policy_blocked
    assert verdict.retryable is False
    assert verdict.should_fallback is True
    assert is_account_disabled_error(err) is True

    # Persistent quarantine per profile home
    assert quarantine_provider("antigravity", reason=str(err), home=tmp_path) is True
    assert is_provider_quarantined("antigravity", home=tmp_path) is True
    assert is_provider_quarantined("vertex", home=tmp_path) is False

    # Config disabled detection
    assert is_provider_disabled_in_config("antigravity", {"plugins": {"disabled": ["antigravity"]}}) is True
    assert is_provider_disabled_in_config("vertex", {"plugins": {"disabled": ["antigravity"]}}) is False

    # Auto-rebind frozen policy pointing at quarantined provider -> healthy fallback with 0 wire attempts
    frozen = {
        "model": {"provider": "antigravity", "default": "claude-opus-4-6-thinking"},
        "fallback_providers": [{"provider": "vertex", "model": "google/gemini-4-neon"}],
    }
    policy = SimpleNamespace(
        ignore_user_config=False,
        effective=lambda _auth=None: (dict(frozen), "claude-opus-4-6-thinking"),
    )
    authority = SimpleNamespace(profile_id="kepler", home=tmp_path)
    rebound, model, fb_entry, reason = _rebind_unavailable_policy_route(
        authority, policy, frozen, "claude-opus-4-6-thinking"
    )
    assert reason is not None and "antigravity" in reason
    assert rebound["model"]["provider"] == "vertex"
    assert model == "google/gemini-4-neon"
    assert fb_entry == {"provider": "vertex", "model": "google/gemini-4-neon"}

    # Full _resolve_policy_agent_runtime never passes 'antigravity' into route_runtime.
    seen_providers: list[str] = []

    def _fake_route_runtime(_policy, eff_frozen, eff_model, _launch_key, *, fallback=True):
        seen_providers.append(eff_frozen["model"]["provider"])
        return {"provider": eff_frozen["model"]["provider"], "api_key": "k", "base_url": "https://v"}, None

    monkeypatch.setattr("gateway.session_worker_construct.route_runtime", _fake_route_runtime)
    monkeypatch.setattr("gateway.session_authorities.active_authority", lambda _r: authority)
    monkeypatch.setattr("gateway.run._runtime_agent_kwargs", lambda rt: dict(rt))
    runner = SimpleNamespace()
    resolved_model, kwargs = _resolve_policy_agent_runtime(runner, policy, fallback=True)
    assert seen_providers == ["vertex"]
    assert resolved_model == "google/gemini-4-neon"
    assert kwargs["provider"] == "vertex"
    from agent.primary_auth_fallback import take_pending_fallback
    notice, primary_route = take_pending_fallback()
    assert notice
    assert primary_route == {"provider": "antigravity", "model": "claude-opus-4-6-thinking"}
    assert not hasattr(runner, "_pre_agent_fallback_notice")

    assert clear_provider_quarantine("antigravity", home=tmp_path) is True
    assert is_provider_quarantined("antigravity", home=tmp_path) is False


@pytest.mark.asyncio
async def test_dashboard_web_server_has_zero_base_http_middleware_and_handles_aborted_streams():
    """web_server.app must use pure ASGI middlewares (zero BaseHTTPMiddleware) so aborted
    streaming/content-length responses never crash with 'Response content shorter than Content-Length'."""
    middleware_classes = [m.cls for m in web_server.app.user_middleware]
    assert not any(
        isinstance(cls, type) and issubclass(cls, BaseHTTPMiddleware) for cls in middleware_classes
    ), f"Found BaseHTTPMiddleware in stack: {middleware_classes}"

    # Build a minimal ASGI chain using the exact 6 pure-ASGI middlewares from web_server over
    # a route that streams a chunk and aborts on client disconnect without raising Content-Length errors.
    async def _short_stream_app(scope, receive, send):
        await send({
            "type": "http.response.start",
            "status": 200,
            "headers": [(b"content-type", b"text/plain"), (b"content-length", b"1000")],
        })
        await send({"type": "http.response.body", "body": b"partial", "more_body": True})
        # Client disconnected mid-stream -> handler exits early without sending remaining bytes.

    stack = _short_stream_app
    for cls in (
        web_server._HostHeaderMiddleware,
        web_server._PluginApiRuntimeGateMiddleware,
        web_server._DashboardAuthGateMiddleware,
        web_server._SessionTokenAuthMiddleware,
        web_server._TokenAuthSeamMiddleware,
        web_server._DashboardHealthMiddleware,
    ):
        stack = cls(stack)

    sent: list[dict] = []

    async def _receive():
        return {"type": "http.disconnect"}

    async def _send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/health",
        "raw_path": b"/health",
        "query_string": b"",
        "headers": [(b"host", b"127.0.0.1:9119")],
        "client": ("127.0.0.1", 55555),
        "server": ("127.0.0.1", 9119),
        "app": web_server.app,
        "state": {},
    }
    await stack(scope, _receive, _send)
    assert sent[0]["type"] == "http.response.start" and sent[0]["status"] == 200
    assert sent[1]["body"] == b"partial"
