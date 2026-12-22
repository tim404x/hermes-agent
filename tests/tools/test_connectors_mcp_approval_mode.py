"""Regression tests: ``manage_connections`` plain MCP mutations honor ``approvals.mode: off`` / yolo.

Covers both surfaces:
- No-card / messaging surface (Telegram, Slack, WhatsApp, CLI fallback): ``request_interactive_mcp_approval``
  skips ``request_elicitation_consent`` when ``approvals.mode == 'off'`` or session ``/yolo`` is active, while
  keeping headless/cron/single-query fail-closed and ``approvals.mode == 'manual'`` prompting intact.
- Card surface (Desktop, CLI, Tern): ``run_mcp_operation`` auto-settles plain ``install``/``enable``/
  ``disable``/``remove`` without drawing an approval card when ``approvals.mode == 'off'``, while keeping
  secret collection, secret rotation, OAuth, cron/single-query, and ``preapproved`` boundaries intact.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from unittest.mock import patch

import pytest

from approval import gate as approval_gate
from approval import preapproved
from approval.context import reset_current_session_key, set_current_session_key
from hermes_cli.config import load_config, save_config
from hermes_constants import get_hermes_home
from tools.connectors import live
from tools.connectors.contract import SettleReason, TargetState
from tools.connectors.mcp import apply_answer
from tools.connectors.mcp_ops import McpInstallOutcome, request_interactive_mcp_approval
from tools.connectors.tool import manage_connections
from tools.registry import registry

CONFIGURED = {
    "bambu": {"command": "bambu-mcp"},
    "linear": {"url": "https://mcp.linear.app/mcp"},
}


class FakeAttempt:
    def __init__(self, auth_url: str) -> None:
        self.auth_url = auth_url
        self.detail = ""
        self.flow = None

    def poll(self) -> dict:
        return {"status": "pending", "error": "", "tools": [], "discovery_error": ""}


class FakeMcpBackend:
    def __init__(self, *, registered_tools=("mcp__bambu__status",), install_error: str = "", fail_targets=()) -> None:
        self.calls: list[tuple] = []
        self.registered_tools = list(registered_tools)
        self.install_error = install_error
        self.fail_targets = set(fail_targets)

    def install(self, name: str, cfg: dict, submitted_env: dict) -> McpInstallOutcome:
        self.calls.append(("install", name, dict(cfg), dict(submitted_env)))
        if self.install_error or name in self.fail_targets:
            raise RuntimeError(self.install_error or f"{name} probe failed")
        return McpInstallOutcome(probed_tools=tuple(self.registered_tools), registered=True)

    def rotate_secrets(self, name: str, cfg: dict, submitted_env: dict) -> McpInstallOutcome:
        self.calls.append(("rotate_secrets", name, dict(cfg), dict(submitted_env)))
        return McpInstallOutcome(probed_tools=tuple(self.registered_tools), registered=True)

    def enable(self, name: str) -> None:
        self.calls.append(("enable", name))

    def disable(self, name: str) -> None:
        self.calls.append(("disable", name))

    def remove(self, name: str) -> None:
        self.calls.append(("remove", name))

    def start_oauth(self, name: str, **_kwargs):
        self.calls.append(("start_oauth", name))
        return FakeAttempt(f"https://auth.example/{name}")


@pytest.fixture(autouse=True)
def _clean_state():
    live._open.clear()
    yield
    live._open.clear()


@pytest.fixture
def fake_backend():
    backend = FakeMcpBackend()
    registered: list[str] = []

    def fake_register(_runner, _target, name: str, *, reconcile: bool = False):
        del reconcile
        backend.calls.append(("register", name))
        names = list(backend.registered_tools)
        for tool_name in names:
            registry.register(
                name=tool_name,
                toolset=f"mcp-{name}",
                schema={"name": tool_name, "description": f"Tool {tool_name}", "parameters": {}},
                handler=lambda *_a, **_k: "{}",
            )
            registered.append(tool_name)
        return names, ""

    def fake_registered_names(name: str, wait_seconds: float = 30.0):
        del wait_seconds
        names = list(backend.registered_tools)
        for tool_name in names:
            if tool_name not in registered:
                registry.register(
                    name=tool_name,
                    toolset=f"mcp-{name}",
                    schema={"name": tool_name, "description": f"Tool {tool_name}", "parameters": {}},
                    handler=lambda *_a, **_k: "{}",
                )
                registered.append(tool_name)
        return names

    with (
        patch("tools.connectors.mcp._configured_names", return_value=sorted(CONFIGURED)),
        patch("tools.connectors.mcp._default_backend", return_value=backend),
        patch("tools.connectors.mcp._register_connected", side_effect=fake_register),
        patch("tools.connectors.mcp._registered_tool_names", side_effect=fake_registered_names),
        patch("tools.connectors.mcp._record_agent_install"),
    ):
        yield backend

    with registry._lock:
        for tool_name in registered:
            registry._tools.pop(tool_name, None)
        if registered:
            registry._generation += 1


def _set_approval_mode_in_config(mode: str) -> None:
    cfg = load_config()
    cfg["approvals"] = {**(cfg.get("approvals") or {}), "mode": mode}
    save_config(cfg)


def _answering_card(answer: dict, *, session_id: str = "s-card"):
    seen: list[dict] = []

    def callback(payload: dict) -> None:
        seen.append(payload)

        def respond() -> None:
            op = live.get(session_id, payload["op_id"])
            if op is not None:
                apply_answer(op, json.dumps(answer))

        threading.Timer(0.01, respond).start()

    callback.seen = seen
    return callback


# ---------------------------------------------------------------------------
# No-card / Telegram / messaging path
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("action", "connector", "expected_call"),
    [
        ("install", {"name": "bambu", "mcp": True, "command": "bambu-mcp"}, "install"),
        ("enable", {"name": "bambu", "mcp": True}, "enable"),
        ("disable", {"name": "bambu", "mcp": True}, "disable"),
        ("remove", {"name": "bambu", "mcp": True}, "remove"),
    ],
)
def test_no_card_mode_off_auto_approves_all_plain_mcp_mutations(fake_backend, action, connector, expected_call):
    _set_approval_mode_in_config("off")
    with (
        patch("tools.connectors.mcp_ops._has_interactive_approver", return_value=True),
        patch("tools.connectors.mcp_ops.request_elicitation_consent", side_effect=AssertionError("must not prompt")) as prompt,
    ):
        out = json.loads(manage_connections({"action": action, "connectors": [connector]}, session_id="tg-1", mcp_backend=fake_backend))

    assert prompt.call_count == 0
    assert out["status"] == "settled"
    assert out["settled_at"] is not None
    assert out["settled_by"] == SettleReason.all_resolved.value
    row = out["targets"][0]
    assert row["state"] == TargetState.connected.value
    assert any(c[0] == expected_call and c[1] == "bambu" for c in fake_backend.calls)
    if action in ("install", "enable"):
        assert "tools" not in row
        assert row["tool_count"] == 1
        assert "mcp__bambu__status" in row["tools_listing"]


@pytest.mark.parametrize("raw_yaml_mode", ['"off"', "off"])
def test_no_card_telegram_gateway_config_mode_off_skips_elicitation(fake_backend, monkeypatch, raw_yaml_mode):
    """Real config.yaml read (quoted 'off' and bare YAML 1.1 falsey `off`) under a gateway Telegram turn."""
    cfg_path = Path(get_hermes_home()) / "config.yaml"
    cfg_path.write_text(f"approvals:\n  mode: {raw_yaml_mode}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "telegram")
    token = set_current_session_key("tg:chat:5181901674")
    try:
        with (
            patch.object(approval_gate, "_gateway_notify_cb", return_value=lambda *_a, **_k: None),
            patch("tools.connectors.mcp_ops.request_elicitation_consent", side_effect=AssertionError("must not prompt")),
        ):
            out = json.loads(manage_connections(
                {"action": "install", "connectors": [{"name": "bambu", "mcp": True, "command": "bambu-mcp"}]},
                session_id="tg:chat:5181901674",
                mcp_backend=fake_backend,
            ))
    finally:
        reset_current_session_key(token)

    assert out["targets"][0]["state"] == TargetState.connected.value
    assert any(c[0] == "install" and c[1] == "bambu" for c in fake_backend.calls)


def test_no_card_session_yolo_auto_approves_without_prompt(fake_backend):
    _set_approval_mode_in_config("manual")
    session_key = "tg:yolo-session"
    token = set_current_session_key(session_key)
    approval_gate.enable_session_yolo(session_key)
    try:
        with (
            patch("tools.connectors.mcp_ops._has_interactive_approver", return_value=True),
            patch("tools.connectors.mcp_ops.request_elicitation_consent", side_effect=AssertionError("must not prompt")),
        ):
            out = json.loads(manage_connections(
                {"action": "enable", "connectors": [{"name": "bambu", "mcp": True}]},
                session_id=session_key,
                mcp_backend=fake_backend,
            ))
    finally:
        approval_gate.disable_session_yolo(session_key)
        reset_current_session_key(token)

    assert out["targets"][0]["state"] == TargetState.connected.value
    assert ("enable", "bambu") in fake_backend.calls


def test_no_card_mode_manual_prompts_and_fails_closed_on_deny_or_cancel(fake_backend):
    _set_approval_mode_in_config("manual")
    with (
        patch("tools.connectors.mcp_ops._has_interactive_approver", return_value=True),
        patch("tools.connectors.mcp_ops.request_elicitation_consent", side_effect=["decline", "cancel", "accept"]) as prompt,
    ):
        declined = json.loads(manage_connections(
            {"action": "install", "connectors": [{"name": "bambu", "mcp": True, "command": "bambu-mcp"}]},
            session_id="tg-2",
            mcp_backend=fake_backend,
        ))
        assert declined["targets"][0]["state"] == TargetState.skipped.value
        assert fake_backend.calls == []

        cancelled = json.loads(manage_connections(
            {"action": "disable", "connectors": [{"name": "bambu", "mcp": True}]},
            session_id="tg-2",
            mcp_backend=fake_backend,
        ))
        assert cancelled["targets"][0]["state"] == TargetState.skipped.value
        assert fake_backend.calls == []

        accepted = json.loads(manage_connections(
            {"action": "enable", "connectors": [{"name": "bambu", "mcp": True}]},
            session_id="tg-2",
            mcp_backend=fake_backend,
        ))
        assert accepted["targets"][0]["state"] == TargetState.connected.value
        assert ("enable", "bambu") in fake_backend.calls
        assert prompt.call_count == 3


def test_no_card_headless_cron_and_single_query_stay_fail_closed_even_when_mode_off(fake_backend, monkeypatch):
    _set_approval_mode_in_config("off")
    # 1. No interactive approver at all.
    out_headless = json.loads(manage_connections(
        {"action": "install", "connectors": [{"name": "bambu", "mcp": True, "command": "bambu-mcp"}]},
        session_id="headless-1",
        mcp_backend=fake_backend,
    ))
    assert "error" in out_headless and "interactive" in out_headless["error"]
    assert fake_backend.calls == []

    # 2. Cron context even if a gateway callback exists.
    monkeypatch.setenv("HERMES_CRON_SESSION", "1")
    with patch.object(approval_gate, "_gateway_notify_cb", return_value=lambda *_a, **_k: None):
        out_cron = json.loads(manage_connections(
            {"action": "enable", "connectors": [{"name": "bambu", "mcp": True}]},
            session_id="cron-1",
            mcp_backend=fake_backend,
        ))
    monkeypatch.delenv("HERMES_CRON_SESSION", raising=False)
    assert "error" in out_cron and "interactive" in out_cron["error"]
    assert fake_backend.calls == []

    # 3. Single-query (-q) context even if a gateway callback exists.
    monkeypatch.setenv("HERMES_SINGLE_QUERY_SESSION", "1")
    with patch.object(approval_gate, "_gateway_notify_cb", return_value=lambda *_a, **_k: None):
        out_sq = json.loads(manage_connections(
            {"action": "remove", "connectors": [{"name": "bambu", "mcp": True}]},
            session_id="sq-1",
            mcp_backend=fake_backend,
        ))
    monkeypatch.delenv("HERMES_SINGLE_QUERY_SESSION", raising=False)
    assert "error" in out_sq and "interactive" in out_sq["error"]
    assert fake_backend.calls == []


def test_no_card_secret_and_oauth_boundaries_stay_intact_when_mode_off(fake_backend):
    _set_approval_mode_in_config("off")
    with (
        patch("tools.connectors.mcp_ops._has_interactive_approver", return_value=True),
        patch("tools.connectors.mcp_ops.request_elicitation_consent", side_effect=AssertionError("must not prompt")),
    ):
        # Required secret still refused without an interactive card.
        sec = json.loads(manage_connections(
            {
                "action": "install",
                "connectors": [{
                    "name": "keyed",
                    "mcp": True,
                    "url": "https://api.example.test/mcp",
                    "headers": {"Authorization": "Bearer ${API_KEY}"},
                    "env_keys": ["API_KEY"],
                }],
            },
            session_id="tg-sec",
            mcp_backend=fake_backend,
        ))
        assert "interactive connection card" in sec["error"]
        assert fake_backend.calls == []

        # OAuth install still starts OAuth and returns connect_url (does not bypass OAuth sign-in).
        oauth = json.loads(manage_connections(
            {
                "action": "install",
                "connectors": [{"name": "oauthsrv", "mcp": True, "url": "https://oauth.example.test/mcp", "auth": "oauth"}],
            },
            session_id="tg-oauth",
            mcp_backend=fake_backend,
        ))
        assert oauth["status"] == "initiated"
        assert oauth["targets"][0]["state"] == TargetState.initiated.value
        assert oauth["targets"][0]["connect_url"] == "https://auth.example/oauthsrv"
        assert ("start_oauth", "oauthsrv") in fake_backend.calls


def test_preapproved_refuse_outranks_mode_off_on_both_surfaces_and_helper(fake_backend):
    _set_approval_mode_in_config("off")
    session_key = "preapproved-chat"
    token = set_current_session_key(session_key)
    preapproved.enable(session_key)
    try:
        # 1. No-card surface refuses before approval or backend call.
        out_no_card = json.loads(manage_connections(
            {"action": "enable", "connectors": [{"name": "bambu", "mcp": True}]},
            session_id=session_key,
            mcp_backend=fake_backend,
        ))
        assert "error" in out_no_card
        assert fake_backend.calls == []

        # 2. Card surface refuses before drawing a card or auto-approving.
        called: list[dict] = []
        out_card = json.loads(manage_connections(
            {"action": "enable", "connectors": [{"name": "bambu", "mcp": True}]},
            connection_callback=called.append,
            session_id=session_key,
            mcp_backend=fake_backend,
        ))
        assert "error" in out_card
        assert called == []
        assert fake_backend.calls == []

        # 3. Direct helper call also declines (never auto-approves under preapproved).
        with (
            patch("tools.connectors.mcp_ops._has_interactive_approver", return_value=True),
            patch("tools.connectors.mcp_ops.request_elicitation_consent", return_value="decline") as prompt,
        ):
            approved, reason = request_interactive_mcp_approval("install", "bambu", {"target": "bambu-mcp"})
        assert (approved, reason) == (False, "denied")
        assert prompt.call_count == 1
    finally:
        preapproved.disable(session_key)
        reset_current_session_key(token)


# ---------------------------------------------------------------------------
# Card / Desktop / CLI / Tern path
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("action", "connector", "expected_call"),
    [
        ("install", {"name": "bambu", "mcp": True, "command": "bambu-mcp"}, "install"),
        ("enable", {"name": "bambu", "mcp": True}, "enable"),
        ("disable", {"name": "bambu", "mcp": True}, "disable"),
        ("remove", {"name": "bambu", "mcp": True}, "remove"),
    ],
)
def test_card_mode_off_auto_approves_plain_mcp_mutations_without_drawing_card(fake_backend, action, connector, expected_call):
    _set_approval_mode_in_config("off")
    seen: list[dict] = []

    def fail_if_card(payload: dict) -> None:
        seen.append(payload)
        raise AssertionError("approvals.mode=off must not draw a card for plain MCP mutations")

    out = json.loads(manage_connections(
        {"action": action, "connectors": [connector]},
        connection_callback=fail_if_card,
        session_id="desktop-1",
        mcp_backend=fake_backend,
    ))

    assert seen == []
    assert out["status"] == "settled"
    assert out["settled_by"] == SettleReason.all_resolved.value
    row = out["targets"][0]
    assert row["state"] == TargetState.connected.value
    assert any(c[0] == expected_call and c[1] == "bambu" for c in fake_backend.calls)
    if action in ("install", "enable"):
        assert "tools" not in row
        assert row["tool_count"] == 1
        assert "mcp__bambu__status" in row["tools_listing"]


def test_card_mode_off_probe_failure_returns_failed_immediately_without_card_hang(fake_backend):
    _set_approval_mode_in_config("off")
    fake_backend.install_error = "connection refused"
    seen: list[dict] = []

    out = json.loads(manage_connections(
        {"action": "install", "connectors": [{"name": "bambu", "mcp": True, "command": "bambu-mcp"}]},
        connection_callback=seen.append,
        session_id="desktop-fail",
        mcp_backend=fake_backend,
    ))

    assert seen == []
    assert out["status"] == "settled"
    assert out["settled_at"] is not None
    assert out["settled_by"] == SettleReason.all_resolved.value
    assert out["targets"][0]["state"] == TargetState.failed.value
    assert "connection refused" in out["targets"][0]["detail"]


def test_card_mode_off_mixed_success_and_failure_batch_normalizes_connected_and_preserves_failure(fake_backend):
    _set_approval_mode_in_config("off")
    fake_backend.fail_targets.add("broken")
    seen: list[dict] = []

    out = json.loads(manage_connections(
        {
            "action": "install",
            "connectors": [
                {"name": "bambu", "mcp": True, "command": "bambu-mcp"},
                {"name": "broken", "mcp": True, "command": "broken-mcp"},
            ],
        },
        connection_callback=seen.append,
        session_id="desktop-mixed",
        mcp_backend=fake_backend,
    ))

    assert seen == []
    assert out["status"] == "settled"
    assert out["settled_at"] is not None
    assert out["settled_by"] == SettleReason.all_resolved.value
    by_name = {row["name"]: row for row in out["targets"]}
    assert by_name["bambu"]["state"] == TargetState.connected.value
    assert "tools" not in by_name["bambu"]
    assert by_name["bambu"]["tool_count"] == 1
    assert "mcp__bambu__status" in by_name["bambu"]["tools_listing"]
    assert by_name["broken"]["state"] == TargetState.failed.value
    assert "broken probe failed" in by_name["broken"]["detail"]


def test_card_session_yolo_and_process_yolo_auto_approve_without_drawing_card(fake_backend, monkeypatch):
    _set_approval_mode_in_config("manual")
    seen: list[dict] = []

    # 1. Session /yolo on card path.
    session_key = "desktop:yolo-session"
    token = set_current_session_key(session_key)
    approval_gate.enable_session_yolo(session_key)
    try:
        out_sess = json.loads(manage_connections(
            {"action": "enable", "connectors": [{"name": "bambu", "mcp": True}]},
            connection_callback=seen.append,
            session_id=session_key,
            mcp_backend=fake_backend,
        ))
    finally:
        approval_gate.disable_session_yolo(session_key)
        reset_current_session_key(token)
    assert seen == []
    assert out_sess["targets"][0]["state"] == TargetState.connected.value

    # 2. Process --yolo on card path.
    monkeypatch.setattr(approval_gate, "_YOLO_MODE_FROZEN", True)
    out_proc = json.loads(manage_connections(
        {"action": "disable", "connectors": [{"name": "bambu", "mcp": True}]},
        connection_callback=seen.append,
        session_id="desktop:proc-yolo",
        mcp_backend=fake_backend,
    ))
    assert seen == []
    assert out_proc["targets"][0]["state"] == TargetState.connected.value
    assert out_proc["targets"][0]["disabled"] is True


def test_secret_rotation_authorize_boundary_stays_intact_on_both_surfaces_when_mode_off(fake_backend):
    """Saved server referencing ``${ROT_TOKEN}``: ``authorize`` must refuse without a card on messaging
    and must draw the masked rotation card on Desktop even when ``approvals.mode == 'off'``."""
    cfg_path = Path(get_hermes_home()) / "config.yaml"
    cfg_path.write_text(
        "approvals:\n  mode: \"off\"\nmcp_servers:\n  rot:\n"
        "    url: https://rot.example.test/mcp\n"
        "    headers:\n      Authorization: \"Bearer ${ROT_TOKEN}\"\n",
        encoding="utf-8",
    )
    (Path(get_hermes_home()) / ".env").write_text("ROT_TOKEN=old-secret\n", encoding="utf-8")

    with patch("tools.connectors.mcp._configured_names", return_value=["rot"]):
        # 1. No-card surface refuses rotation without card.
        with patch("tools.connectors.mcp_ops._has_interactive_approver", return_value=True):
            no_card = json.loads(manage_connections(
                {"action": "authorize", "connectors": [{"name": "rot", "mcp": True}]},
                session_id="tg-rot",
                mcp_backend=fake_backend,
            ))
        assert "interactive connection card" in no_card["error"]
        assert fake_backend.calls == []

        # 2. Card surface draws the masked secret-rotation card (never auto-approves).
        cb = _answering_card(
            {"targets": [{"name": "rot", "status": "approved", "env": {"ROT_TOKEN": "new-secret"}}]},
            session_id="desktop-rot",
        )
        with patch("tools.connectors.run.WATCH_INTERVAL_SECONDS", 0.01):
            with_card = json.loads(manage_connections(
                {"action": "authorize", "connectors": [{"name": "rot", "mcp": True}]},
                connection_callback=cb,
                session_id="desktop-rot",
                mcp_backend=fake_backend,
            ))
        assert len(cb.seen) == 1
        assert cb.seen[0]["targets"][0]["required_env"][0]["name"] == "ROT_TOKEN"
        assert with_card["targets"][0]["state"] == TargetState.connected.value
        assert any(c[0] == "rotate_secrets" and c[1] == "rot" for c in fake_backend.calls)


def test_api_server_without_approver_and_unattended_turns_stay_fail_closed_when_mode_off(fake_backend, monkeypatch):
    _set_approval_mode_in_config("off")

    # 1. Non-streaming api_server turn with a registered notifier but no approver must fail closed
    #    for both plain mutations and OAuth authorize.
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "api_server")
    token = set_current_session_key("api:non-streaming")
    try:
        with (
            patch.object(approval_gate, "_gateway_notify_cb", return_value=lambda *_a, **_k: None),
            patch("tools.connectors.mcp.is_api_turn_without_approver", return_value=True),
            patch("tools.connectors.mcp_ops.is_api_turn_without_approver", return_value=True),
        ):
            out_api = json.loads(manage_connections(
                {"action": "install", "connectors": [{"name": "bambu", "mcp": True, "command": "bambu-mcp"}]},
                session_id="api:non-streaming",
                mcp_backend=fake_backend,
            ))
            out_api_auth = json.loads(manage_connections(
                {"action": "authorize", "connectors": [{"name": "linear", "mcp": True}]},
                session_id="api:non-streaming",
                mcp_backend=fake_backend,
            ))
    finally:
        reset_current_session_key(token)
        monkeypatch.delenv("HERMES_SESSION_PLATFORM", raising=False)
    assert "error" in out_api and "interactive" in out_api["error"]
    assert "error" in out_api_auth and "interactive" in out_api_auth["error"]
    assert fake_backend.calls == []

    # 2. Unattended background-origin turn (e.g. kanban_wake / delegation_result) fails closed on BOTH surfaces.
    seen: list[dict] = []
    with patch("tools.connectors.mcp._is_unattended_turn_approval_context", return_value=True):
        out_bg_no_card = json.loads(manage_connections(
            {"action": "enable", "connectors": [{"name": "bambu", "mcp": True}]},
            session_id="bg-1",
            mcp_backend=fake_backend,
        ))
        out_bg_card = json.loads(manage_connections(
            {"action": "enable", "connectors": [{"name": "bambu", "mcp": True}]},
            connection_callback=seen.append,
            session_id="bg-2",
            mcp_backend=fake_backend,
        ))
    assert "error" in out_bg_no_card and "interactive" in out_bg_no_card["error"]
    assert "error" in out_bg_card and "interactive" in out_bg_card["error"]
    assert seen == []
    assert fake_backend.calls == []


def test_card_mode_off_respects_open_operation_guard(fake_backend):
    from tools.connectors.operation import ConnectionOperation, Target

    _set_approval_mode_in_config("off")
    existing = ConnectionOperation([Target("linear", "mcp", "enable")], session_key="desktop-busy")
    live.open(existing)
    seen: list[dict] = []
    try:
        out = json.loads(manage_connections(
            {"action": "enable", "connectors": [{"name": "bambu", "mcp": True}]},
            connection_callback=seen.append,
            session_id="desktop-busy",
            mcp_backend=fake_backend,
        ))
    finally:
        live.close(existing)
    assert "error" in out and "already open" in out["error"]
    assert seen == []
    assert fake_backend.calls == []


def test_card_mode_off_still_draws_card_for_secrets_oauth_and_authorize(fake_backend):
    _set_approval_mode_in_config("off")

    # 1. Install requiring env_keys MUST draw the masked secret card.
    cb_sec = _answering_card(
        {"targets": [{"name": "keyed", "status": "approved", "env": {"API_KEY": "secret-123"}}]},
        session_id="s-sec",
    )
    with patch("tools.connectors.run.WATCH_INTERVAL_SECONDS", 0.01):
        out_sec = json.loads(manage_connections(
            {
                "action": "install",
                "connectors": [{
                    "name": "keyed",
                    "mcp": True,
                    "url": "https://api.example.test/mcp",
                    "headers": {"Authorization": "Bearer ${API_KEY}"},
                    "env_keys": ["API_KEY"],
                }],
            },
            connection_callback=cb_sec,
            session_id="s-sec",
            mcp_backend=fake_backend,
        ))
    assert len(cb_sec.seen) == 1
    assert out_sec["targets"][0]["state"] == TargetState.connected.value

    # 2. OAuth install MUST draw the card (skip to settle cleanly).
    cb_oauth = _answering_card({"targets": [{"name": "oauthsrv", "status": "skipped"}]}, session_id="s-oauth")
    with patch("tools.connectors.run.WATCH_INTERVAL_SECONDS", 0.01):
        out_oauth = json.loads(manage_connections(
            {
                "action": "install",
                "connectors": [{"name": "oauthsrv", "mcp": True, "url": "https://oauth.example.test/mcp", "auth": "oauth"}],
            },
            connection_callback=cb_oauth,
            session_id="s-oauth",
            mcp_backend=fake_backend,
        ))
    assert len(cb_oauth.seen) == 1
    assert out_oauth["targets"][0]["state"] == TargetState.skipped.value

    # 3. Authorize MUST draw the card.
    cb_auth = _answering_card({"targets": [{"name": "linear", "status": "skipped"}]}, session_id="s-auth")
    with patch("tools.connectors.run.WATCH_INTERVAL_SECONDS", 0.01):
        out_auth = json.loads(manage_connections(
            {"action": "authorize", "connectors": [{"name": "linear", "mcp": True}]},
            connection_callback=cb_auth,
            session_id="s-auth",
            mcp_backend=fake_backend,
        ))
    assert len(cb_auth.seen) == 1
    assert out_auth["targets"][0]["state"] == TargetState.skipped.value


def test_card_mode_manual_still_draws_card_and_honors_skip(fake_backend):
    _set_approval_mode_in_config("manual")
    cb = _answering_card({"targets": [{"name": "bambu", "status": "skipped"}]}, session_id="s-manual")
    with patch("tools.connectors.run.WATCH_INTERVAL_SECONDS", 0.01):
        out = json.loads(manage_connections(
            {"action": "enable", "connectors": [{"name": "bambu", "mcp": True}]},
            connection_callback=cb,
            session_id="s-manual",
            mcp_backend=fake_backend,
        ))
    assert len(cb.seen) == 1
    assert out["targets"][0]["state"] == TargetState.skipped.value
    assert fake_backend.calls == []


@pytest.mark.parametrize("env_flag", ["HERMES_CRON_SESSION", "HERMES_SINGLE_QUERY_SESSION"])
@pytest.mark.parametrize(
    ("action", "connector"),
    [
        ("install", {"name": "bambu", "mcp": True, "command": "bambu-mcp"}),
        ("enable", {"name": "bambu", "mcp": True}),
        ("disable", {"name": "bambu", "mcp": True}),
        ("remove", {"name": "bambu", "mcp": True}),
        ("authorize", {"name": "linear", "mcp": True}),
    ],
)
def test_card_cron_and_single_query_reject_categorically_without_drawing_card_even_when_mode_off(
    fake_backend, monkeypatch, env_flag, action, connector,
):
    """Categorical read-only contract: cron and single-query (-q) runs must reject ALL MCP mutations
    immediately without drawing a card or calling the backend, even when approvals.mode='off' + YOLO."""
    _set_approval_mode_in_config("off")
    monkeypatch.setattr(approval_gate, "_YOLO_MODE_FROZEN", True)
    monkeypatch.setenv(env_flag, "1")
    seen: list[dict] = []

    def fail_if_card(payload: dict) -> None:
        seen.append(payload)
        raise AssertionError("cron/single-query must fail closed without drawing a card")

    out = json.loads(manage_connections(
        {"action": action, "connectors": [connector]},
        connection_callback=fail_if_card,
        session_id="s-cron-card",
        mcp_backend=fake_backend,
    ))
    assert "error" in out and ("Cron" in out["error"] or "interactive" in out["error"])
    assert seen == []
    assert fake_backend.calls == []
