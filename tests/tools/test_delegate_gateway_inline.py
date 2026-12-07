"""A session's ``delegate_task`` schema decides whether its children join in the call.

The gateway builds a session's agent inside ``gateway_delegation_inline_scope`` when that session resolved
``delegation.gateway_mode`` to inline (``auto`` + interim assistant messages off, or ``inline``). The tool build
then carries the joined ``delegate_task`` variant (results return in the call, no live control), and dispatch
follows the variant the model actually sees, so schema and behaviour cannot disagree. The variant rides the
session's tools[] pin like every other schema byte: a config edit applies from the next session (``/new``),
the rule ``delegation.backend`` already follows, and a cache eviction or restart never flips a live chat.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from gateway.session_context import set_session_vars
from terminal_backends.process_registry import process_registry
from tests.agent.test_delegation_switch_next_session import options_backend

LIVE_CONTROL = {"action", "subagent_id", "message"}


@pytest.fixture(autouse=True)
def _clean_queue_and_context(monkeypatch):
    import gateway.session_context as sc

    monkeypatch.delenv("HERMES_SINGLE_QUERY_SESSION", raising=False)
    yield
    for var in sc._VAR_MAP.values():
        var.set(sc._UNSET)
    sc._SESSION_ASYNC_DELIVERY.set(sc._UNSET)
    sc._SESSION_HISTORY_DELIVERY.set(sc._UNSET)
    while not process_registry.completion_queue.empty():
        process_registry.completion_queue.get_nowait()


def _built(inline: bool):
    from agent.agent_init import _load_tools
    from agent.subagents.config import gateway_delegation_inline_scope

    agent = SimpleNamespace(platform="whatsapp", quiet_mode=True)
    with gateway_delegation_inline_scope(inline):
        _load_tools(agent, ["hermes-cli"], None)
    return agent


def _delegate(agent) -> dict:
    return next(t["function"] for t in agent.tools if t["function"]["name"] == "delegate_task")


def test_the_build_scope_picks_the_schema_and_the_agent_keeps_it():
    from tools import schemas as tool_schemas
    from tools.delegate_task_tool import oneshot_delegate_function
    from agent.tool_snapshot import refresh_agent_mcp_tools

    background = _built(inline=False)
    registry = next(t["function"] for t in tool_schemas.get_tool_definitions(
        enabled_toolsets=["hermes-cli"], disabled_toolsets=background.disabled_toolsets, quiet_mode=True)
        if t["function"]["name"] == "delegate_task")
    assert _delegate(background) == registry  # byte-identical to main

    inline = _built(inline=True)
    assert _delegate(inline) == oneshot_delegate_function(registry)
    assert "END YOUR TURN" not in _delegate(inline)["description"]
    assert not LIVE_CONTROL & set(_delegate(inline)["parameters"]["properties"])
    assert "clarify" in {t["function"]["name"] for t in inline.tools}  # nothing else of the one-shot footprint

    # A later rebuild outside any gateway scope (explicit reload, compaction) keeps the session's variant.
    refresh_agent_mcp_tools(inline, quiet_mode=True, content_aware=True)
    assert _delegate(inline) == oneshot_delegate_function(registry)


def test_a_session_keeps_its_mode_until_a_new_session():
    """Operator flips interim back on mid-session, then the cached agent is evicted: the fresh agent is built
    for background, but the session pin restores the joined schema the model has been seeing, and dispatch
    follows the pin. A new session (no pin) takes the new setting."""
    from tools.delegate_task_tool import session_joins_delegation
    from agent.tool_snapshot import restore_agent_tool_prefix, tool_pin_version

    first = _built(inline=True)
    fresh = _built(inline=False)
    restore_agent_tool_prefix(fresh, {"version": tool_pin_version(), "tools": first.tools})
    assert _delegate(fresh) == _delegate(first)
    assert session_joins_delegation(fresh) is True
    assert session_joins_delegation(_built(inline=False)) is False

    # And the other way round: a background session stays background after interim is turned off.
    background = _built(inline=False)
    rebuilt = _built(inline=True)
    restore_agent_tool_prefix(rebuilt, {"version": tool_pin_version(), "tools": background.tools})
    assert session_joins_delegation(rebuilt) is False


@pytest.mark.parametrize("refresh", [
    {"content_aware": True},  # the compaction boundary (agent/conversation_compression.py)
    {},  # /reload-mcp over the cached agents (gateway/run_turn.py)
], ids=["compaction-refresh", "reload-mcp"])
@pytest.mark.parametrize("pinned_inline", [True, False], ids=["pinned-inline", "pinned-background"])
def test_a_restored_mode_survives_a_later_tools_refresh(refresh, pinned_inline):
    """The pin is authoritative: a fresh agent built for the other mode restores the session's variant, and a later
    rebuild from fresh definitions (which reads the agent's frozen decision) keeps it instead of flipping the chat
    mid-conversation to whatever the current config says."""
    from tools.delegate_task_tool import session_joins_delegation
    from agent.tool_snapshot import refresh_agent_mcp_tools, restore_agent_tool_prefix, tool_pin_version

    first = _built(inline=pinned_inline)
    fresh = _built(inline=not pinned_inline)
    restore_agent_tool_prefix(fresh, {"version": tool_pin_version(), "tools": first.tools})
    assert session_joins_delegation(fresh) is pinned_inline

    refresh_agent_mcp_tools(fresh, quiet_mode=True, **refresh)
    assert session_joins_delegation(fresh) is pinned_inline
    assert _delegate(fresh) == _delegate(first)


def _parent(tools, depth=0):
    parent = MagicMock()
    parent._delegate_depth = depth
    parent.session_id = "sess"
    parent._interrupt_requested = False
    parent._active_children = []
    parent._active_children_lock = None
    parent._oneshot_session = False
    parent.tools = tools
    return parent


@pytest.fixture
def fast_children(monkeypatch):
    import agent.subagents.spawn as dt

    def build_child(**kw):
        child = MagicMock()
        child._delegate_role, child._subagent_id = "leaf", "s1"
        return child

    def run_child(task_index, goal, child=None, parent_agent=None, **kw):
        return {"task_index": task_index, "status": "completed", "summary": f"done: {goal}",
                "api_calls": 1, "duration_seconds": 0.1, "model": "m", "exit_reason": "completed"}

    creds = dict.fromkeys(("provider", "base_url", "api_key", "api_mode", "command", "args"), None)
    monkeypatch.setattr(dt, "_build_child_agent", build_child)
    monkeypatch.setattr(dt, "_run_single_child", run_child)
    monkeypatch.setattr("agent.subagents.routes._resolve_delegation_credentials", lambda *a, **k: {**creds, "model": "m"})
    set_session_vars(platform="whatsapp", chat_id="c1", session_key="agent:main:whatsapp:dm:c1", session_id="sess")
    return dt


def test_dispatch_follows_the_schema_the_session_carries(fast_children, monkeypatch):
    from agent.subagents import background as async_delegation

    dispatched = []
    monkeypatch.setattr(async_delegation, "dispatch_async_delegation_batch",
                        lambda **kw: dispatched.append(kw) or {"status": "dispatched", "delegation_id": "d1"})

    joined = json.loads(fast_children.delegate_task(
        goal="audit", background=True, parent_agent=_parent(_built(inline=True).tools)))
    assert joined["results"][0]["summary"] == "done: audit"
    assert "note" not in joined and dispatched == []  # no "end your turn", no async registry

    detached = json.loads(fast_children.delegate_task(
        goal="audit", background=True, parent_agent=_parent(_built(inline=False).tools)))
    assert detached["status"] == "dispatched" and "END YOUR TURN" in detached["note"]
    assert len(dispatched) == 1


def test_nested_and_one_shot_delegation_keep_their_own_paths(fast_children, monkeypatch):
    # An orchestrator child (depth > 0) was always synchronous; a one-shot session keeps its explanatory note.
    monkeypatch.setattr(fast_children, "_get_max_spawn_depth", lambda: 2)
    nested = json.loads(fast_children.delegate_task(
        goal="audit", background=False, parent_agent=_parent(_built(inline=False).tools, depth=1)))
    assert nested["results"][0]["status"] == "completed" and "note" not in nested

    oneshot = _parent(_built(inline=True).tools)
    oneshot._oneshot_session = True
    result = json.loads(fast_children.delegate_task(goal="audit", background=True, parent_agent=oneshot))
    assert "SYNCHRONOUSLY" in result["note"]


def test_live_control_degrades_to_plain_answers_in_an_inline_session(fast_children):
    parent = _parent(_built(inline=True).tools)
    listed = json.loads(fast_children.delegate_task(action="list", parent_agent=parent))
    assert isinstance(listed, dict)
    stopped = json.loads(fast_children.delegate_task(action="stop", subagent_id="nope", parent_agent=parent))
    assert "error" in stopped


def _built_explicit(inline: bool):
    from agent.agent_init import _load_tools
    from agent.subagents.config import gateway_delegation_inline_scope

    agent = SimpleNamespace(platform="telegram", quiet_mode=True)
    with gateway_delegation_inline_scope(inline, explicit=True):
        _load_tools(agent, ["hermes-cli"], None)
    return agent


@pytest.mark.parametrize("refresh", [
    {"content_aware": True},  # compaction boundary
    {},  # /reload-mcp
], ids=["compaction-refresh", "reload-mcp"])
@pytest.mark.parametrize(("pinned_inline", "explicit_inline"), [
    (True, False),  # stale inline pin overridden by explicit delegation.gateway_mode=background
    (False, True),  # stale background pin overridden by explicit delegation.gateway_mode=inline
], ids=["stale-inline-to-background", "stale-background-to-inline"])
def test_explicit_gateway_mode_overrides_stale_pin_and_survives_refresh(
    monkeypatch, refresh, pinned_inline, explicit_inline,
):
    """An explicit ``delegation.gateway_mode`` (``background`` / ``inline``) overrides a stale pinned
    ``delegate_task`` variant on session resume, re-pins the refreshed schema, and stays authoritative across
    later compaction / ``/reload mcp`` rebuilds."""
    from agent import tool_snapshot
    from agent.subagents.config import agent_joins_delegation
    from tools.delegate_task_tool import session_joins_delegation

    persisted = []
    monkeypatch.setattr(tool_snapshot, "persist_agent_tool_names", lambda a: persisted.append(list(a.tools)))

    stale = _built(inline=pinned_inline)
    fresh = _built_explicit(inline=explicit_inline)
    expected_delegate = _delegate(fresh)
    pinned_order = [t["function"]["name"] for t in stale.tools]

    tool_snapshot.restore_agent_tool_prefix(fresh, {"version": tool_snapshot.tool_pin_version(), "tools": stale.tools})
    assert session_joins_delegation(fresh) is explicit_inline
    assert agent_joins_delegation(fresh) is explicit_inline
    assert _delegate(fresh) == expected_delegate
    assert [t["function"]["name"] for t in fresh.tools] == pinned_order  # slot preserved
    assert len(persisted) == 1  # stale pin refreshed in DB

    tool_snapshot.refresh_agent_mcp_tools(fresh, quiet_mode=True, **refresh)
    assert session_joins_delegation(fresh) is explicit_inline
    assert agent_joins_delegation(fresh) is explicit_inline
    assert _delegate(fresh) == expected_delegate


@pytest.mark.parametrize("drop_unrelated", [False, True], ids=["same-tools", "with-dropped-tool"])
def test_explicit_mode_override_preserves_pinned_delegation_backend(options_backend, drop_unrelated):
    """Overriding a stale inline pin with explicit ``background`` preserves the session's pinned
    ``delegation_backend`` and its per-task parameters — even when resume also drops an unrelated tool."""
    from agent import tool_snapshot
    from agent.delegation_backends import set_global_backend
    from tests.agent.test_delegation_switch_next_session import _routed_on
    from tools import schemas as tool_schemas
    from tools.delegate_task_tool import session_joins_delegation

    before = _built(inline=True)
    assert _routed_on(before) == "probe-options"
    task_fields = lambda a: set(_delegate(a)["parameters"]["properties"]["tasks"]["items"]["properties"])
    assert "option" in task_fields(before)
    pinned_tools = list(before.tools)
    if drop_unrelated:
        pinned_tools.append({"type": "function", "function": {"name": "retired_tool_removed_at_resume", "parameters": {}}})
    old_pin = {
        "version": tool_snapshot.tool_pin_version(),
        "tools": pinned_tools,
        "delegation_backend": before._delegation_backend,
    }

    set_global_backend("default")
    tool_schemas._clear_tool_defs_cache()
    after = _built_explicit(inline=False)
    assert "option" not in task_fields(after)

    tool_snapshot.restore_agent_tool_prefix(after, old_pin)
    assert session_joins_delegation(after) is False
    assert _routed_on(after) == "probe-options"
    assert "option" in task_fields(after)
    assert LIVE_CONTROL <= set(_delegate(after)["parameters"]["properties"])


@pytest.mark.parametrize("pinned_inline", [False, True], ids=["pinned-background", "pinned-inline"])
def test_explicit_inline_aligns_carried_delegate_with_deferred_tool_describe(monkeypatch, pinned_inline):
    """When ``delegate_task`` is deferred via ``tool_search.defer``, ``tool_describe`` serves the background
    schema; explicit ``inline`` must keep any carried eager pin in background (both from background and from
    inline pins) so it never contradicts ``tool_describe``."""
    from agent import tool_snapshot
    from hermes_cli.config import atomic_config_write, get_config_path, read_user_config_raw
    from tools import deferral as ts, schemas as tool_schemas
    from tools.delegate_task_tool import session_joins_delegation

    monkeypatch.delenv("HERMES_IGNORE_USER_CONFIG", raising=False)
    old = _built(inline=pinned_inline)
    path = get_config_path()
    conf = read_user_config_raw(path)
    conf["tools"] = {"tool_search": {"enabled": "on", "defer": ["delegate_task"], "listing": "off"}}
    atomic_config_write(path, conf)
    monkeypatch.setattr(ts, "estimate_tokens_from_schemas", lambda d: 100)
    tool_schemas._clear_tool_defs_cache()

    fresh = _built_explicit(inline=True)
    assert "delegate_task" not in fresh.valid_tool_names
    tool_snapshot.restore_agent_tool_prefix(fresh, {"version": tool_snapshot.tool_pin_version(), "tools": old.tools})
    assert session_joins_delegation(fresh) is False


def test_oneshot_session_keeps_inline_even_with_explicit_background_scope():
    """Explicit ``delegation.gateway_mode: background`` never overrides a true one-shot session."""
    from agent import tool_snapshot

    oneshot = _built(inline=True)
    oneshot._oneshot_session = True
    oneshot._delegation_inline_explicit = False
    expected = _delegate(oneshot)

    tool_snapshot.restore_agent_tool_prefix(oneshot, {"version": tool_snapshot.tool_pin_version(), "tools": oneshot.tools})
    assert _delegate(oneshot) == expected
    tool_snapshot.refresh_agent_mcp_tools(oneshot, quiet_mode=True, content_aware=True)
    assert _delegate(oneshot) == expected
