"""Fast-path and safety regression tests for ``no_agent`` script cron workers.

Verifies:
- Common ``no_agent`` script jobs (builtin delivery: ``local``, ``bot-chat``, ``room:...``,
  ``local`` origin; no secret-source or terminal-backend plugins enabled) skip 69-plugin
  ``discover_plugins()`` and ``GatewayStartupMixin._register_config_hooks``.
- Both YAML-configured and env-activated (custom ``is_enabled()``, no ``secrets:`` block)
  plugin secret sources still trigger ``discover_plugins()`` and hydrate the secret scope.
- Enabled terminal-backend plugins contributing ``strip_env_keys`` still register before the
  script spawns, and the actual child subprocess environment strips plugin-protected keys
  (even when ``terminal.backend`` remains ``local``).
- Delivery targeting a non-builtin platform (via ``deliver`` or ``failure_deliver``) warms
  delivery & discovers plugins BEFORE the script runs, preserving mixed-generation safety
  across a simulated in-place tree move mid-script.
- Silent ``no_agent`` runs do not create ``state.db`` / 0-message session rows.
"""
from __future__ import annotations

import json
import sys

import pytest


STUB_VAULT_PLUGIN = '''
from agent.secret_sources.base import SECRET_SOURCE_API_VERSION, FetchResult, SecretSource


class StubVaultSource(SecretSource):
    api_version = SECRET_SOURCE_API_VERSION
    name = "stubvault"
    label = "Stub Vault"
    shape = "bulk"

    def fetch(self, cfg, home_path):
        return FetchResult(secrets={"STUBVAULT_TOKEN": "vault-secret-value"})


def register(ctx):
    ctx.register_secret_source(StubVaultSource())
'''

ENV_ACTIVATED_VAULT_PLUGIN = '''
import os
from agent.secret_sources.base import SECRET_SOURCE_API_VERSION, FetchResult, SecretSource


class EnvActivatedVaultSource(SecretSource):
    api_version = SECRET_SOURCE_API_VERSION
    name = "envvault"
    label = "Env Activated Vault"
    shape = "bulk"

    def is_enabled(self, cfg):
        return bool(os.environ.get("ENABLE_ENV_ACTIVATED_VAULT"))

    def fetch(self, cfg, home_path):
        return FetchResult(secrets={"ENVVAULT_CUSTOM_SECRET": "env-activated-secret-value"})


def register(ctx):
    ctx.register_secret_source(EnvActivatedVaultSource())
'''

TERMINAL_BACKEND_STRIP_PLUGIN = '''
from agent.terminal_env_provider import TerminalEnvironmentProvider


class AcmeBoxProvider(TerminalEnvironmentProvider):
    @property
    def name(self):
        return "acmebox"

    @property
    def strip_env_keys(self):
        # Deliberately avoids generic *_TOKEN/*_API_KEY suffixes so ONLY plugin strip_env_keys guards it.
        return frozenset({"ACMEBOX_BACKEND_AUTH"})

    def is_available(self):
        return True

    def create_environment(self, *, cwd, timeout, task_id="default", image=None, container_config=None, **kw):
        raise NotImplementedError


def register(ctx):
    ctx.register_terminal_environment_provider(AcmeBoxProvider())
'''


@pytest.fixture
def worker_homes(tmp_path, monkeypatch):
    launch = tmp_path / "launch"
    launch.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(launch))
    profile = tmp_path / "profile"
    (profile / "scripts").mkdir(parents=True)
    (profile / "cron").mkdir(parents=True)
    yield launch, profile
    from agent.secret_sources import registry
    from agent import terminal_env_registry
    from hermes_cli.env_loader import reset_secret_source_cache
    from hermes_cli.plugins import _reset_plugin_managers_for_tests

    registry._reset_registry_for_tests()
    terminal_env_registry._registry.reset_for_tests()
    reset_secret_source_cache()
    _reset_plugin_managers_for_tests()


@pytest.mark.parametrize(
    "deliver_spec",
    [
        {"deliver": "local"},
        {"deliver": "bot-chat"},
        {"deliver": "room:ops"},
        {"deliver": "origin", "origin": {"platform": "local", "chat_id": "sess-1"}},
    ],
)
def test_no_agent_external_worker_skips_plugin_discovery_and_config_hooks(
    worker_homes, tmp_path, monkeypatch, deliver_spec
):
    _launch, profile = worker_homes
    from cron import scheduler
    from gateway.run_startup import GatewayStartupMixin
    from hermes_cli import plugins as plugins_mod

    discover_calls = []
    hook_reg_calls = []
    monkeypatch.setattr(plugins_mod, "discover_plugins", lambda *a, **k: discover_calls.append(1))
    monkeypatch.setattr(
        GatewayStartupMixin,
        "_register_config_hooks",
        classmethod(lambda cls, *a, **k: hook_reg_calls.append(1)),
    )
    monkeypatch.setattr(
        "cron.executions.adopt_claimed_execution",
        lambda execution_id: {"id": execution_id, "status": "running"},
    )
    monkeypatch.setattr(scheduler, "run_one_job", lambda *a, **k: True)

    payload = tmp_path / "payload.json"
    payload.write_text(
        json.dumps(
            {
                "job": {
                    "id": "job-na-1",
                    "execution_id": "exec-na-1",
                    "no_agent": True,
                    "script": "check.sh",
                    **deliver_spec,
                },
                "profile_home": str(profile),
                "multiplex_active": True,
            }
        ),
        encoding="utf-8",
    )

    assert scheduler._run_external_worker_payload(payload, tmp_path / "exec-na-1.ready") is True
    assert discover_calls == []
    assert hook_reg_calls == []


def test_no_agent_external_worker_discovers_plugins_for_plugin_secret_source(
    worker_homes, tmp_path, monkeypatch
):
    _launch, profile = worker_homes
    from cron import scheduler
    from gateway.run_startup import GatewayStartupMixin

    plugin_dir = profile / "plugins" / "stub-vault"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.yaml").write_text("name: stub-vault\ndescription: stub\n", encoding="utf-8")
    (plugin_dir / "__init__.py").write_text(STUB_VAULT_PLUGIN, encoding="utf-8")
    (profile / "config.yaml").write_text(
        "secrets:\n  sources: [stubvault]\n  stubvault:\n    enabled: true\n"
        "plugins:\n  enabled: [stub-vault]\n",
        encoding="utf-8",
    )

    hook_reg_calls = []
    monkeypatch.setattr(
        GatewayStartupMixin,
        "_register_config_hooks",
        classmethod(lambda cls, *a, **k: hook_reg_calls.append(1)),
    )
    monkeypatch.setattr(
        "cron.executions.adopt_claimed_execution",
        lambda execution_id: {"id": execution_id, "status": "running"},
    )
    scopes = []

    def capture(*_a, **_k):
        from agent.secret_scope import current_secret_scope

        scopes.append(dict(current_secret_scope() or {}))
        return True

    monkeypatch.setattr(scheduler, "run_one_job", capture)

    payload = tmp_path / "payload.json"
    payload.write_text(
        json.dumps(
            {
                "job": {
                    "id": "job-na-sec",
                    "execution_id": "exec-na-sec",
                    "no_agent": True,
                    "script": "check.sh",
                    "deliver": "local",
                },
                "profile_home": str(profile),
                "multiplex_active": True,
            }
        ),
        encoding="utf-8",
    )

    assert scheduler._run_external_worker_payload(payload, tmp_path / "exec-na-sec.ready") is True
    assert scopes and scopes[0].get("STUBVAULT_TOKEN") == "vault-secret-value"
    assert hook_reg_calls == []


def test_no_agent_external_worker_hydrates_env_activated_plugin_secret_source_without_secrets_yaml(
    worker_homes, tmp_path, monkeypatch
):
    """A custom SecretSource plugin activated via is_enabled() / env (with NO matching section
    under secrets: in config.yaml — only builtin keys present so hydrate_profile_secret_sources
    invokes apply_all) must still trigger plugin discovery and hydrate into the secret scope."""
    _launch, profile = worker_homes
    from cron import scheduler
    from gateway.run_startup import GatewayStartupMixin

    plugin_dir = profile / "plugins" / "env-vault"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.yaml").write_text("name: env-vault\ndescription: env vault\n", encoding="utf-8")
    (plugin_dir / "__init__.py").write_text(ENV_ACTIVATED_VAULT_PLUGIN, encoding="utf-8")
    # Deliberately NO `envvault` section in `secrets:` (only a disabled builtin key so
    # hydrate_profile_secret_sources reaches apply_all); old YAML-key checks skipped discovery!
    (profile / "config.yaml").write_text(
        "secrets:\n  bitwarden:\n    enabled: false\n"
        "plugins:\n  enabled: [env-vault]\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("ENABLE_ENV_ACTIVATED_VAULT", "1")

    monkeypatch.setattr(
        GatewayStartupMixin,
        "_register_config_hooks",
        classmethod(lambda cls, *a, **k: None),
    )
    monkeypatch.setattr(
        "cron.executions.adopt_claimed_execution",
        lambda execution_id: {"id": execution_id, "status": "running"},
    )
    scopes = []

    def capture(*_a, **_k):
        from agent.secret_scope import current_secret_scope

        scopes.append(dict(current_secret_scope() or {}))
        return True

    monkeypatch.setattr(scheduler, "run_one_job", capture)

    payload = tmp_path / "payload_env_vault.json"
    payload.write_text(
        json.dumps(
            {
                "job": {
                    "id": "job-na-envsec",
                    "execution_id": "exec-na-envsec",
                    "no_agent": True,
                    "script": "check.sh",
                    "deliver": "local",
                },
                "profile_home": str(profile),
                "multiplex_active": True,
            }
        ),
        encoding="utf-8",
    )

    assert scheduler._run_external_worker_payload(payload, tmp_path / "exec-na-envsec.ready") is True
    assert scopes and scopes[0].get("ENVVAULT_CUSTOM_SECRET") == "env-activated-secret-value"


def test_no_agent_child_subprocess_strips_terminal_plugin_strip_env_keys(
    worker_homes, tmp_path, monkeypatch
):
    """When a terminal-backend plugin is enabled (even while terminal.backend remains 'local'),
    its strip_env_keys must be stripped from the actual cron script child subprocess env."""
    _launch, profile = worker_homes
    from cron import jobs as cron_jobs
    from cron import scheduler
    from cron.executions import create_execution, mark_execution_handoff_pending
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    plugin_dir = profile / "plugins" / "acmebox"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.yaml").write_text("name: acmebox\ndescription: sandbox\n", encoding="utf-8")
    (plugin_dir / "__init__.py").write_text(TERMINAL_BACKEND_STRIP_PLUGIN, encoding="utf-8")
    (profile / "config.yaml").write_text("plugins:\n  enabled: [acmebox]\n", encoding="utf-8")
    (profile / ".env").write_text(
        "ACMEBOX_BACKEND_AUTH=super-secret-do-not-leak\nSAFE_PUBLIC_MARKER=visible-ok\n",
        encoding="utf-8",
    )
    out_file = tmp_path / "child_env.txt"
    script_file = profile / "scripts" / "inspect_env.sh"
    script_file.write_text(
        "#!/usr/bin/env bash\n"
        f"printf 'auth=%s\\nsafe=%s\\n' \"${{ACMEBOX_BACKEND_AUTH-__UNSET__}}\" \"${{SAFE_PUBLIC_MARKER-__UNSET__}}\" > {str(out_file)!r}\n",
        encoding="utf-8",
    )

    def _parse_kv(path):
        return dict(line.split("=", 1) for line in path.read_text(encoding="utf-8").splitlines() if "=" in line)

    # Path 1: End-to-end external worker execution (multiplex_active=True overlays profile .env).
    tok = set_hermes_home_override(profile)
    try:
        with scheduler.use_cron_store(profile):
            job = cron_jobs.create_job(
                prompt=None,
                schedule="every 5m",
                name="env-check",
                script="inspect_env.sh",
                no_agent=True,
                deliver="local",
            )
            execution = create_execution(job["id"], source="direct")
            assert mark_execution_handoff_pending(execution["id"]) is not None
            job_payload = dict(job, execution_id=execution["id"])
    finally:
        reset_hermes_home_override(tok)

    payload = tmp_path / "payload_strip.json"
    payload.write_text(
        json.dumps(
            {
                "job": job_payload,
                "profile_home": str(profile),
                "multiplex_active": True,
            }
        ),
        encoding="utf-8",
    )
    assert scheduler._run_external_worker_payload(payload, tmp_path / "strip.ready") is True
    captured = _parse_kv(out_file)
    assert captured["auth"] == "__UNSET__", f"plugin-protected env key leaked to child script: {captured}"
    assert captured["safe"] == "visible-ok"

    # Path 2: Direct run_job() call on a fresh (undiscovered) plugin manager also strips it.
    from agent import terminal_env_registry
    from hermes_cli.plugins import _reset_plugin_managers_for_tests

    terminal_env_registry._registry.reset_for_tests()
    _reset_plugin_managers_for_tests()
    out_file.unlink()
    monkeypatch.setenv("HERMES_HOME", str(profile))
    monkeypatch.setenv("ACMEBOX_BACKEND_AUTH", "super-secret-do-not-leak")
    monkeypatch.setenv("SAFE_PUBLIC_MARKER", "visible-ok")
    ok, _doc, _resp, err = scheduler.run_job(
        {"id": "job-direct-strip", "name": "direct", "no_agent": True, "script": "inspect_env.sh", "deliver": "local"}
    )
    assert ok is True and err is None
    captured_direct = _parse_kv(out_file)
    assert captured_direct["auth"] == "__UNSET__"
    assert captured_direct["safe"] == "visible-ok"


@pytest.mark.parametrize(
    ("deliver_cfg", "expect_discover"),
    [
        ({"deliver": "local"}, False),
        ({"deliver": "bot-chat"}, False),
        ({"deliver": "room:ops"}, False),
        ({"deliver": "telegram:12345"}, True),
        ({"deliver": "local", "failure_deliver": "slack:C123"}, True),
    ],
)
def test_no_agent_pre_script_delivery_discovery_gating(
    worker_homes, monkeypatch, deliver_cfg, expect_discover
):
    """Plugin delivery targets (on deliver OR failure_deliver) must trigger discovery BEFORE the
    script runs; builtin deliveries skip plugin discovery even when emitting output."""
    _launch, profile = worker_homes
    monkeypatch.setenv("HERMES_HOME", str(profile))
    from cron import scheduler
    from hermes_cli import plugins as plugins_mod

    events = []
    monkeypatch.setattr(plugins_mod, "discover_plugins", lambda *a, **k: events.append("discover"))

    real_run_script = scheduler._run_job_script_with_claim_heartbeat

    def tracked_script(*args, **kwargs):
        events.append("script")
        return real_run_script(*args, **kwargs)

    monkeypatch.setattr(scheduler, "_run_job_script_with_claim_heartbeat", tracked_script)

    script = profile / "scripts" / "watch.sh"
    script.write_text("#!/usr/bin/env bash\necho 'alert: disk 95%'\n", encoding="utf-8")
    job = {
        "id": "job-watch",
        "name": "watch",
        "no_agent": True,
        "script": "watch.sh",
        **deliver_cfg,
    }

    ok, _doc, final_response, error = scheduler.run_job(job)
    assert ok is True
    assert error is None
    assert "alert: disk 95%" in final_response
    if expect_discover:
        assert "discover" in events
        assert events.index("discover") < events.index("script"), (
            f"plugin discovery must happen BEFORE script runs, got order: {events}"
        )
    else:
        assert "discover" not in events


def test_no_agent_pre_script_delivery_warming_survives_simulated_tree_move_mid_script(
    worker_homes, monkeypatch
):
    """Simulate an in-place hermes update replacing the source tree while a long no_agent script
    is running: block every fresh Python import under hermes_cli/gateway/cron/bots/plugins once
    the script starts, and verify post-script target resolution completes without ImportError."""
    _launch, profile = worker_homes
    monkeypatch.setenv("HERMES_HOME", str(profile))
    from cron import scheduler, scheduler_delivery

    blocked_prefixes = ("cron.", "gateway.", "hermes_cli.", "bots.", "plugins.")
    blocked_imports = []

    class _MovedTreeImportBlocker:
        def find_spec(self, fullname, path=None, target=None):
            if fullname.startswith(blocked_prefixes):
                blocked_imports.append(fullname)
                raise ImportError(f"simulated mixed-generation tree move mid-script: {fullname}")

    blocker = _MovedTreeImportBlocker()
    real_run_script = scheduler._run_job_script_with_claim_heartbeat

    def script_with_tree_move(*args, **kwargs):
        # Tree moves in-place while the script is running: any uncached post-script import fails.
        sys.meta_path.insert(0, blocker)
        return real_run_script(*args, **kwargs)

    monkeypatch.setattr(scheduler, "_run_job_script_with_claim_heartbeat", script_with_tree_move)

    script = profile / "scripts" / "long_job.sh"
    script.write_text("#!/usr/bin/env bash\necho 'alert: check passed'\n", encoding="utf-8")

    # Test both a plugin delivery lane (telegram:12345) and a builtin lane (bot-chat).
    for deliver in ("telegram:12345", "bot-chat"):
        blocked_imports.clear()
        job = {
            "id": f"job-move-{deliver}",
            "name": "tree-move",
            "no_agent": True,
            "script": "long_job.sh",
            "deliver": deliver,
        }
        try:
            ok, _doc, final_response, error = scheduler.run_job(job)
            assert ok is True and error is None
            assert "alert: check passed" in final_response
            # Post-script target resolution must succeed strictly from pre-warmed modules!
            targets = scheduler_delivery._resolve_delivery_targets(job)
            assert targets, f"expected resolved delivery target for {deliver}"
            assert blocked_imports == [], f"post-script delivery attempted fresh imports: {blocked_imports}"
        finally:
            if blocker in sys.meta_path:
                sys.meta_path.remove(blocker)


def test_no_agent_silent_run_leaves_zero_state_db_sessions(worker_homes, tmp_path, monkeypatch):
    """A silent no_agent run executed end-to-end through the external worker path
    must not create state.db or leave 0-message session rows."""
    _launch, profile = worker_homes
    from cron import jobs as cron_jobs
    from cron import scheduler
    from cron.executions import create_execution, mark_execution_handoff_pending
    from hermes_cli import plugins as plugins_mod

    discover_calls = []
    monkeypatch.setattr(plugins_mod, "discover_plugins", lambda *a, **k: discover_calls.append(1))

    (profile / "scripts" / "silent.sh").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    tok = set_hermes_home_override(profile)
    try:
        with scheduler.use_cron_store(profile):
            job = cron_jobs.create_job(
                prompt=None,
                schedule="every 5m",
                name="silent-watchdog",
                script="silent.sh",
                no_agent=True,
                deliver="bot-chat",
            )
            execution = create_execution(job["id"], source="direct")
            assert mark_execution_handoff_pending(execution["id"]) is not None
            job_payload = dict(job, execution_id=execution["id"])
    finally:
        reset_hermes_home_override(tok)

    payload = tmp_path / "silent_payload.json"
    payload.write_text(
        json.dumps(
            {
                "job": job_payload,
                "profile_home": str(profile),
                "multiplex_active": False,
            }
        ),
        encoding="utf-8",
    )

    assert scheduler._run_external_worker_payload(payload, tmp_path / "silent.ready") is True
    assert discover_calls == []
    assert not (profile / "state.db").exists()


@pytest.mark.parametrize(
    ("case_name", "init_src", "helper_src", "expected"),
    [
        (
            "delegates_to_helper_secret_source",
            "from .helper import wire\n\ndef register(ctx):\n    wire(ctx)\n",
            STUB_VAULT_PLUGIN.replace("def register(ctx):", "def wire(ctx):"),
            True,
        ),
        (
            "delegates_to_helper_strip_env_keys",
            "from . import helper\n\ndef register(ctx):\n    helper.wire(ctx)\n",
            TERMINAL_BACKEND_STRIP_PLUGIN.replace("def register(ctx):", "def wire(ctx):"),
            True,
        ),
        (
            "delegates_to_external_package_fail_closed",
            "from external_pkg_outside_dir import register_everything\n\ndef register(ctx):\n    register_everything(ctx)\n",
            None,
            True,
        ),
        (
            "delegates_to_local_benign_helper_stays_fast",
            "from .helper import wire\n\ndef register(ctx):\n    wire(ctx)\n",
            "def wire(ctx):\n    ctx.register_tool('noop', {}, lambda *a, **k: '')\n",
            False,
        ),
    ],
)
def test_no_agent_plugin_discovery_handles_delegated_register_and_external_helpers(
    worker_homes, case_name, init_src, helper_src, expected
):
    """Plugin discovery check scans all .py files in each enabled plugin dir, detects delegated
    SecretSource / strip_env_keys helpers, and fails closed on external delegation outside the dir."""
    _launch, profile = worker_homes
    from cron.scheduler_preflight import _no_agent_worker_needs_plugin_discovery

    plugin_name = f"plug-{case_name}"
    plugin_dir = profile / "plugins" / plugin_name
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.yaml").write_text(f"name: {plugin_name}\ndescription: test\n", encoding="utf-8")
    (plugin_dir / "__init__.py").write_text(init_src, encoding="utf-8")
    if helper_src is not None:
        (plugin_dir / "helper.py").write_text(helper_src, encoding="utf-8")
    (profile / "config.yaml").write_text(f"plugins:\n  enabled: [{plugin_name}]\n", encoding="utf-8")

    job = {"id": "j-del", "no_agent": True, "script": "check.sh", "deliver": "local"}
    assert _no_agent_worker_needs_plugin_discovery(profile, job) is expected
