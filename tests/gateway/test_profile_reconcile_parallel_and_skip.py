"""Regression tests for parallel profile reconciliation and non-adapter edit skipping
in ``gateway/run_profile_reconcile.py``."""
from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.run import GatewayRunner, MultiplexConfigError
from gateway.run_platform_reconcile import PlatformConfigUnreadable
from gateway.run_profile_reconcile import (
    profile_adapter_fingerprint,
    profile_serve_signature,
)


class _DummyAdapter:
    platform = Platform.DISCORD

    def __init__(self, token: str):
        self.token = token
        self.disconnected = False

    async def disconnect(self):
        self.disconnected = True

    async def cancel_background_tasks(self):
        pass


def _make_runner(tmp_path: Path, monkeypatch):
    home = tmp_path / ".hermes"
    (home / "profiles").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(multiplex_profiles=True)
    runner.session_authorities = None
    runner._running = True
    runner._primary_profile_name = "default"
    runner.adapters = {}
    runner._profile_adapters = {}
    runner._profile_configs = {}
    runner._profile_failed_platforms = {}
    runner._failed_platforms = {}
    runner._agent_cache = {}
    runner._agent_cache_lock = None
    runner.pairing_store = MagicMock()
    runner.pairing_stores = {}
    runner._adapter_disconnect_timeout_secs = lambda: 0.5
    runner._adapter_credential_fingerprint = lambda adapter: getattr(adapter, "token", None)
    runner.session_runtime_descriptor = {"state": "ready", "served_profiles": [], "capabilities": []}
    runner.session_ticket_store = None
    return runner, home


def _mkprofile(home: Path, name: str, config_yaml: str = "model:\n  default: m1\n", env: str = "") -> Path:
    pdir = home / "profiles" / name
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "config.yaml").write_text(config_yaml, encoding="utf-8")
    (pdir / ".env").write_text(env, encoding="utf-8")
    return pdir


@pytest.fixture(autouse=True)
def _release_reservations():
    from gateway.runtime_ownership import process_ownership
    yield
    for reserved in process_ownership.homes:
        process_ownership.release(reserved)


def test_profile_adapter_fingerprint_ignores_non_adapter_edits_and_detects_adapter_edits(tmp_path):
    pdir = tmp_path / "alpha"
    pdir.mkdir()
    (pdir / "config.yaml").write_text(
        "model:\n  default: gpt-5\nlsp:\n  enabled: false\nplatforms:\n  telegram:\n    enabled: true\n",
        encoding="utf-8",
    )
    (pdir / ".env").write_text("TELEGRAM_BOT_TOKEN=tok-1\nOPENAI_API_KEY=sk-1\n", encoding="utf-8")
    fp1 = profile_adapter_fingerprint(pdir)
    assert fp1 is not None

    # Edit non-adapter config sections + non-adapter LLM key: fingerprint stays identical.
    (pdir / "config.yaml").write_text(
        "model:\n  default: claude-5\nlsp:\n  enabled: true\nauxiliary:\n  vision: v2\n"
        "mcp_servers:\n  foo:\n    command: echo\ndisplay:\n  compact: true\ndatabase:\n  wal: true\n"
        "platforms:\n  telegram:\n    enabled: true\n",
        encoding="utf-8",
    )
    (pdir / ".env").write_text("TELEGRAM_BOT_TOKEN=tok-1\nOPENAI_API_KEY=sk-rotated\n", encoding="utf-8")
    fp2 = profile_adapter_fingerprint(pdir)
    assert fp2 == fp1

    # Edit adapter section: fingerprint changes.
    (pdir / "config.yaml").write_text(
        "model:\n  default: claude-5\nplatforms:\n  telegram:\n    enabled: false\n",
        encoding="utf-8",
    )
    fp3 = profile_adapter_fingerprint(pdir)
    assert fp3 is not None and fp3 != fp1

    # Edit platform credential in .env: fingerprint changes.
    (pdir / ".env").write_text("TELEGRAM_BOT_TOKEN=tok-2\nOPENAI_API_KEY=sk-rotated\n", encoding="utf-8")
    fp4 = profile_adapter_fingerprint(pdir)
    assert fp4 is not None and fp4 != fp3

    # Non-busy display edit stays ignored, while display.busy_input_mode MUST change the fingerprint.
    (pdir / "config.yaml").write_text(
        "display:\n  compact: true\n  busy_input_mode: interrupt\nplatforms:\n  telegram:\n    enabled: false\n",
        encoding="utf-8",
    )
    fp5 = profile_adapter_fingerprint(pdir)
    assert fp5 is not None and fp5 != fp4

    # Mixed numeric and string YAML keys hash deterministically without TypeError and stay distinct.
    (pdir / "config.yaml").write_text(
        "platforms:\n  telegram:\n    routes:\n      1: a\n      '2': b\n",
        encoding="utf-8",
    )
    fp_num = profile_adapter_fingerprint(pdir)
    (pdir / "config.yaml").write_text(
        "platforms:\n  telegram:\n    routes:\n      '1': a\n      '2': b\n",
        encoding="utf-8",
    )
    fp_str = profile_adapter_fingerprint(pdir)
    assert fp_num is not None and fp_str is not None and fp_num != fp_str

    # Malformed YAML returns None (fail-safe: forces full reconcile / unreadable handling).
    (pdir / "config.yaml").write_text("platforms: [\n", encoding="utf-8")
    assert profile_adapter_fingerprint(pdir) is None


@pytest.mark.asyncio
async def test_apply_profile_diff_parallelizes_and_bounds_concurrency(tmp_path, monkeypatch):
    """added + changed profiles run concurrently under asyncio.Semaphore(_PROFILE_RECONCILE_CONCURRENCY)
    and apply sigs/results/errors deterministically in order."""
    from gateway import run_profile_reconcile as reconcile_mod

    monkeypatch.setattr(reconcile_mod, "_PROFILE_RECONCILE_CONCURRENCY", 2)
    runner, home = _make_runner(tmp_path, monkeypatch)
    for name in ("p1", "p2", "p3", "p4"):
        _mkprofile(home, name, env=f"DISCORD_BOT_TOKEN=tok-{name}\n")

    runner._served_profile_homes = {"default": home}
    runner._served_profile_signatures = {"default": profile_serve_signature(home)}

    in_flight = 0
    max_in_flight = 0
    pair_entered = asyncio.Event()

    async def _start(profile_name, profile_home, claimed):
        nonlocal in_flight, max_in_flight
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        if in_flight >= 2:
            pair_entered.set()
        try:
            await asyncio.wait_for(pair_entered.wait(), timeout=2.0)
            await asyncio.sleep(0.02)
            if profile_name == "p3":
                raise MultiplexConfigError("open dm_policy")
            if profile_name == "p4":
                raise PlatformConfigUnreadable("bad yaml")
            runner._profile_configs[profile_name] = GatewayConfig(multiplex_profiles=True)
            runner._profile_adapters.setdefault(profile_name, {})[Platform.DISCORD] = _DummyAdapter(f"tok-{profile_name}")
            return 1
        finally:
            in_flight -= 1

    runner._start_one_profile_adapters = _start
    async def _noop_added(_profiles):
        return None
    runner._after_profiles_added = _noop_added

    with patch("hermes_cli.profiles.get_active_profile_name", return_value="default"):
        result = await runner.reconcile_served_profiles()

    assert max_in_flight == 2, f"expected bounded concurrency of 2, saw {max_in_flight}"
    assert result["added"] == ["p1", "p2"]
    assert result["parked"] == ["p3"]
    assert "p4" in result.get("unreadable", {})
    assert "p1" in runner._served_profile_signatures
    assert "p2" in runner._served_profile_signatures
    assert "p3" not in runner._served_profile_signatures


@pytest.mark.asyncio
async def test_non_adapter_config_edit_skips_adapter_rebuild(tmp_path, monkeypatch):
    """Editing non-adapter keys (model, lsp, mcp_servers, display, database, OPENAI_API_KEY)
    updates the profile signature without reconnecting live adapters, while editing platforms/tokens
    still triggers a full adapter rescan."""
    runner, home = _make_runner(tmp_path, monkeypatch)
    alpha = _mkprofile(
        home, "alpha",
        config_yaml="model:\n  default: m1\nplatforms:\n  discord:\n    enabled: true\n",
        env="DISCORD_BOT_TOKEN=tok-alpha\nOPENAI_API_KEY=sk-1\n",
    )

    starts: list[str] = []

    async def _start(profile_name, profile_home, claimed):
        starts.append(profile_name)
        runner._profile_configs[profile_name] = GatewayConfig(multiplex_profiles=True)
        runner._profile_adapters.setdefault(profile_name, {})[Platform.DISCORD] = _DummyAdapter("tok-alpha")
        return 1

    runner._start_one_profile_adapters = _start
    async def _noop_added(_profiles):
        return None
    runner._after_profiles_added = _noop_added

    runner._served_profile_homes = {"default": home}
    runner._served_profile_signatures = {"default": profile_serve_signature(home)}

    with patch("hermes_cli.profiles.get_active_profile_name", return_value="default"):
        first = await runner.reconcile_served_profiles()
        assert first["added"] == ["alpha"]
        assert starts == ["alpha"]
        live_adapter = runner._profile_adapters["alpha"][Platform.DISCORD]

        # 1. Non-adapter config + env edits under watcher reason: signature advances, live adapter untouched.
        (alpha / "config.yaml").write_text(
            "model:\n  default: m2\nlsp:\n  enabled: true\nauxiliary:\n  fast: true\n"
            "mcp_servers:\n  demo:\n    command: true\ndisplay:\n  skin: neon\ndatabase:\n  wal: true\n"
            "platforms:\n  discord:\n    enabled: true\n",
            encoding="utf-8",
        )
        (alpha / ".env").write_text("DISCORD_BOT_TOKEN=tok-alpha\nOPENAI_API_KEY=sk-2\n", encoding="utf-8")
        second = await runner.reconcile_served_profiles(reason="watcher")
        assert second["rescanned"] == []
        assert starts == ["alpha"], "watcher non-adapter edit must not rebuild live adapters"
        assert runner._profile_adapters["alpha"][Platform.DISCORD] is live_adapter
        assert live_adapter.disconnected is False
        assert runner._served_profile_signatures["alpha"] == profile_serve_signature(alpha)

        # 2. Non-watcher reasons (e.g. plugin-loaded, control-socket, reconnect-settled) MUST NOT skip.
        (alpha / "config.yaml").write_text(
            "model:\n  default: m3\nplatforms:\n  discord:\n    enabled: true\n",
            encoding="utf-8",
        )
        plugin_rescan = await runner.reconcile_served_profiles(reason="plugin-loaded")
        assert plugin_rescan["rescanned"] == ["alpha"]
        assert starts == ["alpha", "alpha"]

        # 3. Adapter-relevant edit (platform token changed) under watcher: MUST trigger rescan.
        (alpha / ".env").write_text("DISCORD_BOT_TOKEN=tok-alpha-v2\nOPENAI_API_KEY=sk-2\n", encoding="utf-8")
        third = await runner.reconcile_served_profiles(reason="watcher")
        assert third["rescanned"] == ["alpha"]
        assert starts == ["alpha", "alpha", "alpha"]


@pytest.mark.asyncio
async def test_profile_reconcile_contains_config_backend_unavailable_and_drains_on_cancel(tmp_path, monkeypatch):
    """Per-profile ConfigBackendUnavailable (SystemExit) converts to a transient_error without
    aborting sibling profiles, and cancelling reconcile cancels & drains all sibling tasks before
    releasing _reconcile_lock."""
    from hermes_cli.config_backend import ConfigBackendUnavailable

    runner, home = _make_runner(tmp_path, monkeypatch)
    _mkprofile(home, "ok_prof", env="DISCORD_BOT_TOKEN=tok-ok\n")
    _mkprofile(home, "outage_prof", env="DISCORD_BOT_TOKEN=tok-out\n")
    runner._served_profile_homes = {"default": home}
    runner._served_profile_signatures = {"default": profile_serve_signature(home)}

    async def _start(profile_name, profile_home, claimed):
        if profile_name == "outage_prof":
            raise ConfigBackendUnavailable("remote config down")
        runner._profile_configs[profile_name] = GatewayConfig(multiplex_profiles=True)
        runner._profile_adapters.setdefault(profile_name, {})[Platform.DISCORD] = _DummyAdapter("tok-ok")
        return 1

    runner._start_one_profile_adapters = _start
    async def _noop_added(_profiles):
        return None
    runner._after_profiles_added = _noop_added

    with patch("hermes_cli.profiles.get_active_profile_name", return_value="default"):
        res = await runner.reconcile_served_profiles(reason="watcher")

    assert "ok_prof" in res["added"]
    assert "ok_prof" in runner._served_profile_signatures
    assert "outage_prof" not in runner._served_profile_signatures
    assert "outage_prof" not in (runner._served_profile_adapter_fingerprints or {})

    # Cancellation must cancel AND drain live sibling tasks before releasing _reconcile_lock.
    _mkprofile(home, "slow_a", env="DISCORD_BOT_TOKEN=tok-a\n")
    _mkprofile(home, "slow_b", env="DISCORD_BOT_TOKEN=tok-b\n")
    both_started = asyncio.Event()
    started = 0
    still_alive = 0
    cancelled_cleaned = 0

    async def _slow_start(profile_name, profile_home, claimed):
        nonlocal started, still_alive, cancelled_cleaned
        started += 1
        still_alive += 1
        if started >= 2:
            both_started.set()
        try:
            await asyncio.sleep(10.0)
        except asyncio.CancelledError:
            await asyncio.sleep(0.01)  # async cleanup must finish before lock releases
            cancelled_cleaned += 1
            raise
        finally:
            still_alive -= 1

    runner._start_one_profile_adapters = _slow_start
    with patch("hermes_cli.profiles.get_active_profile_name", return_value="default"):
        task = asyncio.create_task(runner.reconcile_served_profiles(reason="watcher"))
        await asyncio.wait_for(both_started.wait(), timeout=2.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert still_alive == 0, "sibling profile task survived reconcile cancellation"
    assert started >= 2 and cancelled_cleaned == started
    assert not runner._reconcile_lock().locked()


@pytest.mark.asyncio
async def test_batched_reconcile_prepares_claims_deterministically_and_never_backfills_fp(tmp_path, monkeypatch):
    """Unpatched _start_one_profile_adapters prepares shared resource claims sequentially on one
    _SecondaryConnectBatch in deterministic profile order before parallel connects, and
    record_served_profiles_off_loop never backfills post-connect adapter fingerprints."""
    from gateway.run_profile_reconcile import record_served_profiles_off_loop

    runner, home = _make_runner(tmp_path, monkeypatch)
    _mkprofile(home, "p1", env="DISCORD_BOT_TOKEN=dup-tok\n")
    _mkprofile(home, "p2", env="DISCORD_BOT_TOKEN=dup-tok\n")
    runner._served_profile_homes = {"default": home}
    runner._served_profile_signatures = {"default": profile_serve_signature(home)}

    prep_order: list[str] = []
    batch_ids: list[int] = []

    async def _prepare(profile_name, profile_home, claimed, batch):
        prep_order.append(profile_name)
        batch_ids.append(id(batch))
        key = (Platform.DISCORD, "dup-tok")
        if key not in claimed:
            claimed[key] = profile_name
        runner._profile_configs[profile_name] = GatewayConfig(multiplex_profiles=True)

    async def _connect(batch, claimed, transient_failed=None):
        return 0

    monkeypatch.setattr(runner, "_prepare_one_profile_adapters", _prepare)
    monkeypatch.setattr(runner, "_connect_staged_profile_adapters", _connect)
    async def _noop_added(_profiles):
        return None
    runner._after_profiles_added = _noop_added

    with patch("hermes_cli.profiles.get_active_profile_name", return_value="default"):
        await runner.reconcile_served_profiles(reason="watcher")

    assert prep_order == ["p1", "p2"]
    assert len(set(batch_ids)) == 1, "all profiles in one diff must share a single _SecondaryConnectBatch"

    # record_served_profiles_off_loop must NEVER backfill _served_profile_adapter_fingerprints post-connect.
    runner._served_profile_adapter_fingerprints = {}
    await record_served_profiles_off_loop(runner, "default", [("default", home), ("p1", home / "profiles" / "p1")])
    assert runner._served_profile_adapter_fingerprints == {}
