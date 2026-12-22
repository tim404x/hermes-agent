"""Tests for ``model_catalog.allowed_models``, ``moa`` exclusion, and ghost-row suppression."""

from __future__ import annotations

from types import SimpleNamespace

import pytest


def test_finalize_picker_rows_applies_allowed_models_preserving_order():
    from hermes_cli.model_switch_providers import _finalize_picker_rows

    rows = [
        {
            "slug": "claude-subscription-directsdk-experimental",
            "name": "Claude Code (subscription)",
            "is_current": False,
            "models": [
                "claude-sonnet-5-6[1m]",
                "claude-sonnet-5-5[1m]",
                "claude-opus-5-6[1m]",
                "claude-opus-5-5[1m]",
            ],
            "total_models": 4,
        },
        {
            "slug": "openai-codex",
            "name": "ChatGPT or Codex Subscription",
            "is_current": True,
            "models": ["gpt-6.3-astra", "gpt-6.3-astra-900k", "gpt-6.2-sol", "gpt-6-luna"],
            "total_models": 4,
        },
        {
            "slug": "unconstrained",
            "name": "Unconstrained",
            "is_current": False,
            "models": ["m-a", "m-b"],
            "total_models": 2,
        },
    ]

    result = _finalize_picker_rows(
        rows,
        {},
        current_model="gpt-6-luna",  # non-allowlisted current model must not leak into allowlisted row
        allowed_models={
            "claude-subscription-directsdk-experimental": [
                "claude-opus-5-6[1m]",
                "claude-sonnet-5-6[1m]",
                "nonexistent-model",
            ],
            "openai-codex": ["gpt-6.3-astra", "gpt-6.2-sol"],
        },
    )
    by_slug = {r["slug"]: r for r in result}

    assert by_slug["claude-subscription-directsdk-experimental"]["models"] == [
        "claude-opus-5-6[1m]",
        "claude-sonnet-5-6[1m]",
    ]
    assert by_slug["claude-subscription-directsdk-experimental"]["total_models"] == 2
    assert by_slug["openai-codex"]["models"] == ["gpt-6.3-astra", "gpt-6.2-sol"]
    assert by_slug["openai-codex"]["total_models"] == 2
    assert by_slug["unconstrained"]["models"] == ["m-a", "m-b"]
    assert by_slug["unconstrained"]["total_models"] == 2


def test_allowed_models_applies_before_max_models_cap():
    from hermes_cli.model_switch_providers import _PickerBuild, _finalize_picker_rows

    build = _PickerBuild(
        current_provider="claude-subscription-directsdk-experimental",
        current_base_url="",
        current_model="claude-opus-5-6[1m]",
        max_models=1,
        for_picker=True,
        force_fresh_nous_tier=False,
        probe_custom_providers=False,
        probe_current_custom_provider=False,
        refresh=False,
        excluded=set(),
        curated={},
        allowed_models={
            "claude-subscription-directsdk-experimental": [
                "claude-opus-5-6[1m]",
                "claude-sonnet-5-6[1m]",
            ]
        },
    )
    # claude-opus-5-6[1m] sits at index 5 (past max_models=1) in the raw catalog.
    raw_catalog = [
        "claude-sonnet-5-6[1m]",
        "claude-sonnet-5-5[1m]",
        "claude-sonnet-5[1m]",
        "claude-haiku-5-5[1m]",
        "claude-haiku-4-5-20251001",
        "claude-opus-5-6[1m]",
    ]
    build.add_builtin_row(
        "claude-subscription-directsdk-experimental",
        "Claude Code (subscription)",
        True,
        raw_catalog,
        "hermes",
    )
    rows = _finalize_picker_rows(
        build.results, {}, "claude-opus-5-6[1m]", allowed_models=build.allowed_models
    )
    assert rows[0]["models"] == ["claude-opus-5-6[1m]"]
    assert rows[0]["total_models"] == 2


def test_excluded_providers_suppresses_moa_in_telegram_and_desktop(monkeypatch):
    from hermes_cli import inventory, model_switch, model_switch_providers

    fake_moa = {
        "slug": "moa",
        "name": "Mixture of Agents",
        "is_current": False,
        "is_user_defined": False,
        "models": ["default"],
        "total_models": 1,
        "source": "virtual",
        "authenticated": True,
        "auth_type": "virtual",
    }
    monkeypatch.setattr(inventory, "_raw_config_has_enabled_moa_preset", lambda: True)
    monkeypatch.setattr(
        "hermes_cli.moa_config.normalize_moa_config",
        lambda _cfg: {"presets": {"default": {}}},
    )
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: {"moa": {"presets": {"default": {}}}})

    assert inventory._moa_provider_row("openai-codex") is not None
    assert inventory._moa_provider_row("openai-codex", excluded_providers=["moa"]) is None
    assert inventory._moa_provider_row("openai-codex", excluded_providers=["MOA"]) is None

    # Telegram /model picker path (list_picker_providers)
    base_rows = [
        {
            "slug": "openai-codex",
            "name": "ChatGPT or Codex Subscription",
            "is_current": True,
            "is_user_defined": False,
            "models": ["gpt-6.3-astra", "gpt-6.2-sol", "gpt-6-luna"],
            "total_models": 3,
            "source": "hermes",
        }
    ]
    monkeypatch.setattr(model_switch, "list_authenticated_providers", lambda **_kw: [dict(base_rows[0])])
    monkeypatch.setattr(inventory, "inject_local_runtime_row", lambda rows, _ctx: (rows, None))

    with_moa = model_switch_providers.list_picker_providers(
        current_provider="openai-codex",
        include_moa=True,
        excluded_providers=[],
        allowed_models={"openai-codex": ["gpt-6.3-astra", "gpt-6.2-sol"]},
    )
    assert [r["slug"] for r in with_moa] == ["moa", "openai-codex"]
    assert with_moa[1]["models"] == ["gpt-6.3-astra", "gpt-6.2-sol"]

    without_moa = model_switch_providers.list_picker_providers(
        current_provider="openai-codex",
        include_moa=True,
        excluded_providers=["moa"],
        allowed_models={"openai-codex": ["gpt-6.3-astra", "gpt-6.2-sol"]},
    )
    assert [r["slug"] for r in without_moa] == ["openai-codex"]
    assert without_moa[0]["models"] == ["gpt-6.3-astra", "gpt-6.2-sol"]

    # Desktop model.options path (build_models_payload)
    monkeypatch.setattr(inventory, "_moa_provider_row", lambda _cp="": dict(fake_moa))
    ctx_with = inventory.ConfigContext(
        current_provider="openai-codex",
        current_model="gpt-6.3-astra",
        current_base_url="",
        user_providers={},
        custom_providers=[],
        excluded_providers=[],
        allowed_models={"openai-codex": ["gpt-6.3-astra", "gpt-6.2-sol"]},
    )
    payload_with = inventory.build_models_payload(ctx_with, non_blocking_catalogs=True)
    assert "moa" in [r["slug"] for r in payload_with["providers"]]

    ctx_without = inventory.ConfigContext(
        current_provider="openai-codex",
        current_model="gpt-6.3-astra",
        current_base_url="",
        user_providers={},
        custom_providers=[],
        excluded_providers=["moa"],
        allowed_models={"openai-codex": ["gpt-6.3-astra", "gpt-6.2-sol"]},
    )
    payload_without = inventory.build_models_payload(ctx_without, non_blocking_catalogs=True)
    assert [r["slug"] for r in payload_without["providers"]] == ["openai-codex"]
    assert payload_without["providers"][0]["models"] == ["gpt-6.3-astra", "gpt-6.2-sol"]


def test_lap_user_provider_rows_skips_excluded_endpoint_free_ghost_rows(monkeypatch):
    """Endpoint-free blocks like ``providers.gemini: {stale_timeout_seconds: 240}`` must not
    leak a 0-model ghost row into Desktop ``model.options`` when the provider is excluded."""
    from hermes_cli import model_switch_providers
    from hermes_cli import providers as providers_mod

    monkeypatch.setattr("agent.models_dev.fetch_models_dev", dict)
    monkeypatch.setattr(providers_mod, "HERMES_OVERLAYS", {})

    rows = model_switch_providers.list_authenticated_providers(
        current_provider="openai-codex",
        user_providers={
            "gemini": {"stale_timeout_seconds": 240},
            "vertex": {"stale_timeout_seconds": 240},
        },
        custom_providers=[],
        excluded_providers=["gemini", "vertex"],
        non_blocking_catalogs=True,
    )
    slugs = [r["slug"] for r in rows]
    assert "gemini" not in slugs
    assert "vertex" not in slugs


def test_config_set_allowed_models_accepts_mapping_and_rejects_scalar(tmp_path, monkeypatch, capsys):
    from hermes_cli import config as cfg_mod

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(cfg_mod, "get_hermes_home", lambda: tmp_path)

    with pytest.raises(SystemExit):
        cfg_mod.set_config_value("model_catalog.allowed_models", "not-a-mapping")
    assert "must be a mapping" in capsys.readouterr().err

    cfg_mod.set_config_value(
        "model_catalog.allowed_models",
        '{"openai-codex": ["gpt-6.3-astra", "gpt-6.2-sol"]}',
    )
    loaded = cfg_mod.load_config()
    assert loaded["model_catalog"]["allowed_models"] == {
        "openai-codex": ["gpt-6.3-astra", "gpt-6.2-sol"]
    }


def test_load_picker_context_reads_allowed_models():
    from hermes_cli.inventory import load_picker_context

    ctx = load_picker_context(
        config={
            "model": {"default": "gemini-4-neon", "provider": "antigravity-subscription-directsdk"},
            "model_catalog": {
                "excluded_providers": ["nous", "moa"],
                "allowed_models": {
                    "antigravity-subscription-directsdk": ["gemini-4-neon", "gemini-helium"],
                },
            },
        }
    )
    assert ctx.excluded_providers == ["nous", "moa"]
    assert ctx.allowed_models == {
        "antigravity-subscription-directsdk": ["gemini-4-neon", "gemini-helium"],
    }


@pytest.mark.asyncio
async def test_gateway_model_picker_threads_allowed_models(tmp_path, monkeypatch):
    import gateway.run as gateway_run
    from gateway.config import Platform
    from gateway.platforms.event import MessageEvent, MessageType
    from gateway.run import GatewayRunner
    from gateway.session import SessionSource

    (tmp_path / "config.yaml").write_text(
        "model:\n  default: gemini-4-neon\n  provider: antigravity-subscription-directsdk\n"
        "model_catalog:\n"
        "  excluded_providers: [nous, moa]\n"
        "  allowed_models:\n"
        "    antigravity-subscription-directsdk: [gemini-4-neon, gemini-helium]\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)

    captured = {}

    def _fake_list_picker_providers(**kwargs):
        captured.update(kwargs)
        return [
            {
                "slug": "antigravity-subscription-directsdk",
                "name": "Antigravity",
                "is_current": True,
                "models": ["gemini-4-neon", "gemini-helium"],
                "total_models": 2,
            }
        ]

    monkeypatch.setattr(
        "hermes_cli.model_switch_providers.list_picker_providers",
        _fake_list_picker_providers,
    )

    class _Adapter:
        async def send_model_picker(self, **_kwargs):
            return SimpleNamespace(success=True)

    runner = object.__new__(GatewayRunner)
    runner.adapters = {Platform.TELEGRAM: _Adapter()}
    runner.config = SimpleNamespace(multiplex_profiles=False)
    runner._voice_mode = {}
    runner._session_model_overrides = {}
    runner._running_agents = {}
    runner._thread_metadata_for_source = lambda *_a, **_kw: None
    runner._reply_anchor_for_event = lambda *_a, **_kw: None

    ev = MessageEvent(
        text="/model",
        message_type=MessageType.TEXT,
        source=SessionSource(platform=Platform.TELEGRAM, chat_id="123", chat_type="dm"),
    )
    res = await runner._handle_model_command(ev)
    assert res is None
    assert captured["excluded_providers"] == ["nous", "moa"]
    assert captured["allowed_models"] == {
        "antigravity-subscription-directsdk": ["gemini-4-neon", "gemini-helium"],
    }


def test_allowed_models_normalization_dedupes_case_and_honors_empty_list():
    from hermes_cli.model_switch_providers import _finalize_picker_rows

    rows = [
        {
            "slug": "openai-codex",
            "name": "OpenAI",
            "is_current": True,
            "models": ["gpt-6.3-astra", "gpt-6.2-sol"],
            "total_models": 2,
        },
        {
            "slug": "empty-allow",
            "name": "Empty",
            "is_current": False,
            "models": ["m1", "m2"],
            "total_models": 2,
        },
    ]
    result = _finalize_picker_rows(
        rows,
        {},
        current_model="gpt-6.3-astra",
        allowed_models={
            "openai-codex": ["gpt-6.3-astra", "GPT-6.3-ASTRA", "gpt-6.2-sol"],
            "empty-allow": [],
        },
    )
    by_slug = {r["slug"]: r for r in result}
    assert by_slug["openai-codex"]["models"] == ["gpt-6.3-astra", "gpt-6.2-sol"]
    assert by_slug["openai-codex"]["total_models"] == 2
    assert by_slug["empty-allow"]["models"] == []
    assert by_slug["empty-allow"]["total_models"] == 0


def test_local_runtime_row_filters_allowed_models_before_max_models_cap(monkeypatch):
    from hermes_cli import inventory, model_switch, model_switch_providers

    monkeypatch.setattr(model_switch, "list_authenticated_providers", lambda **_kw: [])
    local_row = {
        "slug": "llamacpp",
        "name": "Local",
        "is_current": False,
        "models": ["A", "B"],
        "total_models": 2,
    }
    monkeypatch.setattr(
        inventory,
        "inject_local_runtime_row",
        lambda rows, _ctx: (rows + [local_row], local_row),
    )

    picked = model_switch_providers.list_picker_providers(
        max_models=1,
        allowed_models={"llamacpp": ["B"]},
    )
    assert [r["slug"] for r in picked] == ["llamacpp"]
    assert picked[0]["models"] == ["B"]
    assert picked[0]["total_models"] == 1


def test_explicit_only_unconfigured_current_row_still_honors_allowed_models(monkeypatch):
    from hermes_cli import inventory, model_switch

    monkeypatch.setattr(model_switch, "list_authenticated_providers", lambda **_kw: [])
    monkeypatch.setattr(inventory, "inject_local_runtime_row", lambda rows, _ctx: (rows, None))
    monkeypatch.setattr(inventory, "_moa_provider_row", lambda _cp="": None)
    monkeypatch.setattr(
        inventory,
        "_append_unconfigured_rows",
        lambda _rows, _ctx, **_kw: [
            {
                "slug": "openai-codex",
                "name": "ChatGPT or Codex Subscription",
                "is_current": True,
                "models": ["gpt-6-luna"],
                "total_models": 1,
                "source": "configured-current",
                "authenticated": False,
            }
        ],
    )

    ctx = inventory.ConfigContext(
        current_provider="openai-codex",
        current_model="gpt-6-luna",
        current_base_url="",
        user_providers={},
        custom_providers=[],
        excluded_providers=[],
        allowed_models={"openai-codex": ["gpt-6.3-astra", "gpt-6.2-sol"]},
    )
    payload = inventory.build_models_payload(ctx, explicit_only=True, non_blocking_catalogs=True)
    row = next(r for r in payload["providers"] if r["slug"] == "openai-codex")
    assert row["models"] == []
    assert row["total_models"] == 0


def test_trial_pick_provider_and_aux_picker_bypass_allowed_models(monkeypatch):
    from gateway import session_local_route
    from hermes_cli import inventory

    seen_flags = []

    def _fake_build_models_payload(ctx, **kwargs):
        seen_flags.append(kwargs.get("apply_allowed_models"))
        return {
            "providers": [
                {"slug": "p1", "name": "P1", "authenticated": True, "models": ["shared-model"], "total_models": 1},
                {"slug": "p2", "name": "P2", "authenticated": True, "models": ["shared-model"], "total_models": 1},
            ],
            "model": ctx.current_model,
            "provider": ctx.current_provider,
        }

    monkeypatch.setattr(inventory, "build_models_payload", _fake_build_models_payload)
    monkeypatch.setattr("hermes_cli.runtime_provider.nous_welcome_selected", lambda *_a, **_kw: True)
    monkeypatch.setattr("gateway.session_policy.profile_target", lambda _cfg: ("", ""))

    # Two providers offer shared-model; even if allowed_models hides it on p2, launch routing must
    # pass apply_allowed_models=False so it sees both providers and refuses ambiguous selection.
    picked = session_local_route.trial_pick_provider(
        {"model": "shared-model"},
        {"model_catalog": {"allowed_models": {"p2": ["other-model"]}}},
    )
    assert picked is None
    assert seen_flags[-1] is False

    monkeypatch.setattr(
        inventory,
        "load_picker_context",
        lambda: inventory.ConfigContext(
            current_provider="p1",
            current_model="shared-model",
            current_base_url="",
            user_providers={},
            custom_providers=[],
            excluded_providers=[],
            allowed_models={"p2": ["other-model"]},
        ),
    )
    aux_rows = inventory.build_aux_picker_rows(current_provider="p1", current_model="shared-model")
    assert len(aux_rows) == 2
    assert seen_flags[-1] is False


def test_session_model_adapter_threads_allowed_models(tmp_path, monkeypatch):
    import gateway.run as gateway_run
    from gateway.config import GatewayConfig, Platform
    from gateway.run import GatewayRunner
    from gateway.session import SessionSource
    from hermes_cli import model_switch_providers
    from tests.gateway.test_platform_session_model_settings import _Adapter

    (tmp_path / "config.yaml").write_text(
        "model:\n  default: gemini-4-neon\n  provider: antigravity-subscription-directsdk\n"
        "model_catalog:\n"
        "  excluded_providers: [moa]\n"
        "  allowed_models:\n"
        "    antigravity-subscription-directsdk: [gemini-4-neon, gemini-helium]\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    calls = []

    def _lookup(**kwargs):
        calls.append(kwargs)
        return [
            {
                "slug": "antigravity-subscription-directsdk",
                "name": "Antigravity",
                "models": ["gemini-4-neon", "gemini-helium"],
                "total_models": 2,
                "is_current": True,
            }
        ]

    monkeypatch.setattr(model_switch_providers, "list_picker_providers", _lookup)
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig()
    adapter = object.__new__(_Adapter)
    adapter.gateway_runner = runner
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="picker-chat", chat_type="dm")

    rows = adapter.list_session_model_picker_providers(source)
    assert rows is not None
    assert calls[0]["excluded_providers"] == ["moa"]
    assert calls[0]["allowed_models"] == {
        "antigravity-subscription-directsdk": ["gemini-4-neon", "gemini-helium"]
    }

