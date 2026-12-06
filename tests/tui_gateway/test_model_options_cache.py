"""Regression tests for the TTL + file-mtime + stale-while-revalidate ``model.options`` cache
and immediate invalidation in ``model.save_key`` / ``model.disconnect``."""
from __future__ import annotations

import os
import threading
from pathlib import Path
from unittest.mock import Mock

import pytest

from hermes_cli.inventory import ConfigContext
from tests.waiting import wait_until
from tui_gateway import server


@pytest.fixture(autouse=True)
def _clean_model_options_cache():
    with server._model_options_cache_lock:
        server._model_options_cache.clear()
        server._model_options_refreshing.clear()
        server._model_options_home_gen.clear()
        server._model_options_key_gen.clear()
    yield
    with server._model_options_cache_lock:
        server._model_options_cache.clear()
        server._model_options_refreshing.clear()
        server._model_options_home_gen.clear()
        server._model_options_key_gen.clear()


def _ctx(provider="openai", model="gpt-5", base_url=""):
    return ConfigContext(
        current_provider=provider, current_model=model, current_base_url=base_url,
        user_providers={}, custom_providers=[],
    )


def _setup_profile(tmp_path: Path, monkeypatch, name: str = "alpha") -> Path:
    home = tmp_path / "profiles" / name
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text("model:\n  default: gpt-5\n", encoding="utf-8")
    (home / ".env").write_text("", encoding="utf-8")
    monkeypatch.setattr(server, "_profile_home", lambda n: home if n == name else None)
    return home


def test_model_options_cache_hits_within_ttl_and_keys_by_flags_and_overrides(tmp_path, monkeypatch):
    _setup_profile(tmp_path, monkeypatch, "alpha")
    active_ctx = {"val": _ctx("openai", "gpt-5")}
    monkeypatch.setattr(server, "_model_picker_context", lambda _agent: active_ctx["val"])

    calls = 0

    def fake_build(ctx, **kwargs):
        nonlocal calls
        calls += 1
        return {"providers": [{"slug": ctx.current_provider, "call": calls}], "flags": kwargs}

    monkeypatch.setattr("hermes_cli.inventory.build_model_options_payload", fake_build)

    # First call: miss.
    r1 = server._methods["model.options"](1, {"profile": "alpha"})
    assert calls == 1
    # Mutating caller's returned payload must not corrupt the cache.
    r1["result"]["providers"].append({"slug": "mutated"})

    # Second call with same params: cache hit, clean copy.
    r2 = server._methods["model.options"](2, {"profile": "alpha"})
    assert calls == 1
    assert len(r2["result"]["providers"]) == 1

    # Different explicit_only / include_unconfigured / runtime override: distinct keys.
    server._methods["model.options"](3, {"profile": "alpha", "explicit_only": True})
    assert calls == 2
    server._methods["model.options"](4, {"profile": "alpha", "include_unconfigured": True})
    assert calls == 3
    active_ctx["val"] = _ctx("anthropic", "claude-5")
    server._methods["model.options"](5, {"profile": "alpha"})
    assert calls == 4

    # Explicit refresh=True refreshes synchronously and updates the cache.
    r6 = server._methods["model.options"](6, {"profile": "alpha", "refresh": True})
    assert calls == 5
    assert r6["result"]["providers"][0]["call"] == 5
    r7 = server._methods["model.options"](7, {"profile": "alpha"})
    assert calls == 5
    assert r7["result"]["providers"][0]["call"] == 5


def test_model_options_cache_invalidates_on_file_mtime_change(tmp_path, monkeypatch):
    home = _setup_profile(tmp_path, monkeypatch, "alpha")
    monkeypatch.setattr(server, "_model_picker_context", lambda _agent: _ctx())

    calls = 0

    def fake_build(ctx, **kwargs):
        nonlocal calls
        calls += 1
        return {"providers": [], "version": calls}

    monkeypatch.setattr("hermes_cli.inventory.build_model_options_payload", fake_build)

    assert server._methods["model.options"](1, {"profile": "alpha"})["result"]["version"] == 1
    assert server._methods["model.options"](2, {"profile": "alpha"})["result"]["version"] == 1

    # Touching .env (size + mtime) causes an immediate cache miss.
    env_path = home / ".env"
    env_path.write_text("OPENAI_API_KEY=sk-new\n", encoding="utf-8")
    st = env_path.stat()
    os.utime(env_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    assert server._methods["model.options"](3, {"profile": "alpha"})["result"]["version"] == 2


def test_model_options_stale_while_revalidate_returns_immediately_and_refreshes_in_background(tmp_path, monkeypatch):
    _setup_profile(tmp_path, monkeypatch, "alpha")
    monkeypatch.setattr(server, "_model_picker_context", lambda _agent: _ctx())

    clock = {"now": 100.0}
    monkeypatch.setattr(server, "_model_options_now", lambda: clock["now"])

    bg_entered = threading.Event()
    bg_release = threading.Event()
    calls = 0

    def fake_build(ctx, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            bg_entered.set()
            assert bg_release.wait(timeout=5.0)
        return {"providers": [], "version": calls}

    monkeypatch.setattr("hermes_cli.inventory.build_model_options_payload", fake_build)

    # Cold fill at t=100.
    assert server._methods["model.options"](1, {"profile": "alpha"})["result"]["version"] == 1

    # Advance past TTL (60s) into stale-while-revalidate window (t=170).
    clock["now"] = 170.0
    # Must return stale v1 IMMEDIATELY without blocking on bg_release.
    stale_resp = server._methods["model.options"](2, {"profile": "alpha"})
    assert stale_resp["result"]["version"] == 1
    assert bg_entered.wait(timeout=5.0), "expected background refresh thread to start"

    # Let background refresh complete; subsequent read serves fresh v2.
    bg_release.set()
    wait_until(
        lambda: server._methods["model.options"](3, {"profile": "alpha"})["result"]["version"] == 2,
        timeout=5.0,
        what="background refresh to populate v2 in cache",
    )
    assert calls == 2


def test_model_options_older_bg_refresh_cannot_overwrite_newer_explicit_refresh(tmp_path, monkeypatch):
    """Per-key build generations ensure an older in-flight background refresh can never overwrite
    a newer explicit refresh=True result."""
    _setup_profile(tmp_path, monkeypatch, "alpha")
    monkeypatch.setattr(server, "_model_picker_context", lambda _agent: _ctx())

    clock = {"now": 100.0}
    monkeypatch.setattr(server, "_model_options_now", lambda: clock["now"])

    bg_entered = threading.Event()
    bg_release = threading.Event()
    bg_finished = threading.Event()
    calls = 0

    def fake_build(ctx, **kwargs):
        nonlocal calls
        calls += 1
        call_num = calls
        if call_num == 2:
            # Older background SWR refresh stalls until explicit refresh=True finishes.
            bg_entered.set()
            assert bg_release.wait(timeout=5.0)
            try:
                return {"providers": [], "version": "stale-bg-v2"}
            finally:
                bg_finished.set()
        if call_num == 3:
            return {"providers": [], "version": "explicit-fresh-v3"}
        return {"providers": [], "version": "initial-v1"}

    monkeypatch.setattr("hermes_cli.inventory.build_model_options_payload", fake_build)

    assert server._methods["model.options"](1, {"profile": "alpha"})["result"]["version"] == "initial-v1"
    clock["now"] = 170.0
    # Triggers slow background refresh (call #2) while returning initial-v1.
    assert server._methods["model.options"](2, {"profile": "alpha"})["result"]["version"] == "initial-v1"
    assert bg_entered.wait(timeout=5.0)

    # Explicit refresh=True (call #3) completes and caches explicit-fresh-v3.
    clock["now"] = 171.0
    r_explicit = server._methods["model.options"](3, {"profile": "alpha", "refresh": True})
    assert r_explicit["result"]["version"] == "explicit-fresh-v3"

    # Release the older background refresh; wait until it exits completely.
    bg_release.set()
    assert bg_finished.wait(timeout=5.0)
    wait_until(
        lambda: not server._model_options_refreshing,
        timeout=5.0,
        what="background refresh thread cleanup",
    )

    # Cached result MUST still be explicit-fresh-v3, never overwritten by stale-bg-v2!
    r_after = server._methods["model.options"](4, {"profile": "alpha"})
    assert r_after["result"]["version"] == "explicit-fresh-v3"
    assert calls == 3


def test_model_save_key_and_disconnect_invalidate_only_target_profile_cache(tmp_path, monkeypatch):
    alpha = tmp_path / "profiles" / "alpha"
    beta = tmp_path / "profiles" / "beta"
    for home in (alpha, beta):
        home.mkdir(parents=True)
        (home / "config.yaml").write_text("model:\n  default: gpt-5\n", encoding="utf-8")
        (home / ".env").write_text("", encoding="utf-8")

    monkeypatch.setattr(server, "_profile_home", lambda n: {"alpha": alpha, "beta": beta}.get(n))
    monkeypatch.setattr(server, "_model_picker_context", lambda _agent: _ctx())

    calls: list[str] = []

    def fake_build(ctx, **kwargs):
        from hermes_constants import get_hermes_home
        name = Path(get_hermes_home()).name
        calls.append(name)
        return {"providers": [], "count": len(calls)}

    monkeypatch.setattr("hermes_cli.inventory.build_model_options_payload", fake_build)

    # Warm both profile caches.
    server._methods["model.options"](1, {"profile": "alpha"})
    server._methods["model.options"](2, {"profile": "beta"})
    assert calls == ["alpha", "beta"]

    # model.save_key on alpha invalidates alpha only.
    monkeypatch.setattr("hermes_cli.credential_lifecycle.save_provider_env_credential", lambda ev, val: None)
    monkeypatch.setattr("hermes_cli.free_tier_bootstrap.reconcile_record", lambda: None)
    monkeypatch.setattr("hermes_cli.inventory.build_models_payload", Mock(return_value={"providers": []}))
    save_resp = server._methods["model.save_key"](3, {"profile": "alpha", "slug": "zai", "api_key": "glm-test"})
    assert "result" in save_resp

    server._methods["model.options"](4, {"profile": "beta"})
    assert calls == ["alpha", "beta"], "beta cache must remain hot"
    server._methods["model.options"](5, {"profile": "alpha"})
    assert calls == ["alpha", "beta", "alpha"], "alpha cache must be invalidated by save_key"

    # model.disconnect on alpha invalidates alpha again.
    monkeypatch.setattr("hermes_cli.credential_lifecycle.remove_provider_env_credential", lambda ev: {"found": True})
    monkeypatch.setattr("hermes_cli.auth.clear_provider_auth", lambda slug: True)
    disc_resp = server._methods["model.disconnect"](6, {"profile": "alpha", "slug": "zai"})
    assert "result" in disc_resp

    server._methods["model.options"](7, {"profile": "beta"})
    assert calls == ["alpha", "beta", "alpha"], "beta cache must remain hot after alpha disconnect"
    server._methods["model.options"](8, {"profile": "alpha"})
    assert calls == ["alpha", "beta", "alpha", "alpha"], "alpha cache must be invalidated by disconnect"
