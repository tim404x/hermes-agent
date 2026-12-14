"""Unit tests for Wave 4A adaptive per-hop reasoning effort (agent/adaptive_effort.py)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from agent.adaptive_effort import (
    inspect_turn_hop_context,
    is_read_only_mechanical_tool,
    record_warm_effort_level,
    resolve_adaptive_hop_effort,
)
from agent.chat_completion_helpers import _reasoning_config_for_wire


def _make_agent(
    *,
    effort: str = "high",
    enabled: bool = True,
    provider: str = "vertex",
    adaptive_cfg: dict | None = None,
    warm_levels: set[str] | None = None,
):
    cfg = {"enabled": True, "effort": effort} if enabled else {"enabled": False, "effort": "none"}
    agent = SimpleNamespace(
        provider=provider,
        model="google/gemini-4-neon",
        reasoning_config=cfg,
        _adaptive_effort_config=adaptive_cfg if adaptive_cfg is not None else {"enabled": True},
        _adaptive_warm_levels=set(warm_levels or ()),
        _ephemeral_reasoning_off=False,
        _reasoning_effort_rejected=False,
        _reasoning_disable_rejected=False,
        _reasoning_floor_required=False,
    )
    return agent


def _tool_round(tool_calls: list[tuple[str, dict]], results: list[str]) -> list[dict]:
    tcs = [
        {
            "id": f"call_{i}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)},
        }
        for i, (name, args) in enumerate(tool_calls)
    ]
    msgs = [{"role": "assistant", "content": "", "tool_calls": tcs}]
    for i, ((name, _), content) in enumerate(zip(tool_calls, results)):
        msgs.append({"role": "tool", "tool_call_id": f"call_{i}", "name": name, "content": content})
    return msgs


def test_opt_in_disabled_returns_none():
    agent = _make_agent(adaptive_cfg={"enabled": False})
    msgs = [{"role": "user", "content": "status?"}]
    assert resolve_adaptive_hop_effort(agent, messages=msgs, current_turn_user_idx=0, original_user_message="status?") is None


def test_default_hard_floor_never_below_medium():
    """Hard constraint: under default config, effective_effort is NEVER below 'medium'."""
    for bad_cfg in (
        {"enabled": True},
        {"enabled": True, "min_effort": "none", "readonly_hop_effort": "minimal"},
        {"enabled": True, "min_effort": "minimal", "readonly_hop_effort": "none"},
    ):
        agent = _make_agent(effort="high", adaptive_cfg=bad_cfg)
        # Hop 0 trivial
        rc0 = resolve_adaptive_hop_effort(
            agent,
            messages=[{"role": "user", "content": "hi, what's the status?"}],
            current_turn_user_idx=0,
            original_user_message="hi, what's the status?",
        )
        assert rc0 is not None and rc0["effort"] == "medium"

        # Hop 1 pure read-only continuation
        msgs = [{"role": "user", "content": "Check config.yaml"}] + _tool_round(
            [("read_file", {"path": "config.yaml"}), ("search_files", {"pattern": "foo"})],
            ['{"content": "ok"}', '{"matches": []}'],
        )
        rc1 = resolve_adaptive_hop_effort(
            agent,
            messages=msgs,
            current_turn_user_idx=0,
            original_user_message="Check config.yaml",
        )
        assert rc1 is not None and rc1["effort"] == "medium"


def test_explicit_low_opt_in_strictly_limited_to_pure_readonly_continuation_hops(monkeypatch):
    """Both boundaries: when low is opted in, ONLY pure mechanical read-only continuation
    hops may use low; Hop 0 / non-read-only never go below medium; write/send/code stay high."""
    import tools.mcp.policy as mcp_policy

    monkeypatch.setattr(
        mcp_policy,
        "_tool_is_read_only",
        lambda srv, tool: (srv, tool) == ("notion", "notion_search"),
    )
    low_cfg = {"enabled": True, "min_effort": "low", "readonly_hop_effort": "low"}
    agent = _make_agent(effort="high", adaptive_cfg=low_cfg)

    # 1. Hop 0 trivial turn NEVER drops below medium even with min_effort="low".
    rc_hop0 = resolve_adaptive_hop_effort(
        agent,
        messages=[{"role": "user", "content": "hey, quick status?"}],
        current_turn_user_idx=0,
        original_user_message="hey, quick status?",
    )
    assert rc_hop0 is not None and rc_hop0["effort"] == "medium"

    # 2. Pure mechanical read-only continuation hop -> allowed to step down to low.
    ro_msgs = [{"role": "user", "content": "Inspect the gateway cache keys"}] + _tool_round(
        [("read_file", {"path": "gateway/run_agent_cache.py"}), ("kanban_show", {})],
        ['{"content": "lines"}', '{"task": "t_1"}'],
    )
    rc_ro = resolve_adaptive_hop_effort(
        agent,
        messages=ro_msgs,
        current_turn_user_idx=0,
        original_user_message="Inspect the gateway cache keys",
    )
    assert rc_ro is not None and rc_ro["effort"] == "low"

    # 3. Deferred tool_call with ALL pure read-only MCP tools (non-high-stakes) -> read-only.
    deferred_ro = [{"role": "user", "content": "Look up Notion workspace pages"}] + _tool_round(
        [("tool_call", {"calls": [{"name": "mcp__notion__notion_search", "arguments": {}}]})],
        ['{"pages": []}'],
    )
    rc_def_ro = resolve_adaptive_hop_effort(
        agent,
        messages=deferred_ro,
        current_turn_user_idx=0,
        original_user_message="Look up Notion workspace pages",
    )
    assert rc_def_ro is not None and rc_def_ro["effort"] == "low"

    # 3b. Even a read-only Mercury lookup stays HIGH because Mercury is high-stakes (money/banking).
    mercury_ro = [{"role": "user", "content": "Look up Mercury accounts"}] + _tool_round(
        [("tool_call", {"calls": [{"name": "mcp__mercury__getAccounts", "arguments": {}}]})],
        ['{"accounts": []}'],
    )
    assert (
        resolve_adaptive_hop_effort(
            agent,
            messages=mercury_ro,
            current_turn_user_idx=0,
            original_user_message="Look up Mercury accounts",
        )
        is None
    )

    # 4. Deferred tool_call containing a mutating MCP tool -> stays HIGH (None override).
    deferred_mut = [{"role": "user", "content": "Update Airtable"}] + _tool_round(
        [("tool_call", {"calls": [{"name": "mcp__airtable__update_records_for_table", "arguments": {}}]})],
        ['{"ok": true}'],
    )
    assert (
        resolve_adaptive_hop_effort(
            agent,
            messages=deferred_mut,
            current_turn_user_idx=0,
            original_user_message="Update Airtable",
        )
        is None
    )


@pytest.mark.parametrize(
    "prompt",
    [
        "Send this Slack reply to Jackson",
        "Check the Figure invoice payment on Mercury",
        "Review the NDA legal clauses",
        "Rotate the OAuth secret in 1Password",
        "Delete the stale production rows",
        "THINK carefully about this architecture migration",
    ],
)
def test_high_stakes_turns_always_stay_at_configured_high_or_xhigh(prompt):
    for configured in ("high", "xhigh"):
        agent = _make_agent(
            effort=configured,
            adaptive_cfg={"enabled": True, "min_effort": "low", "readonly_hop_effort": "low"},
        )
        # Hop-0 high-stakes planning ALWAYS stays at configured high/xhigh.
        assert (
            resolve_adaptive_hop_effort(
                agent,
                messages=[{"role": "user", "content": prompt}],
                current_turn_user_idx=0,
                original_user_message=prompt,
            )
            is None
        )
        # Pure read-only continuation hop on a high-stakes turn steps down at most to "medium"
        # (never "low", even when min_effort="low" + readonly_hop_effort="low" are set).
        msgs = [{"role": "user", "content": prompt}] + _tool_round(
            [("read_file", {"path": "foo.py"})],
            ['{"content": "ok"}'],
        )
        rc = resolve_adaptive_hop_effort(
            agent,
            messages=msgs,
            current_turn_user_idx=0,
            original_user_message=prompt,
        )
        assert rc is not None and rc["effort"] == "medium"
        # Mutating continuation hop on a high-stakes turn stays at configured high/xhigh.
        mut_msgs = msgs + _tool_round(
            [("patch", {"path": "foo.py", "old_string": "a", "new_string": "b"})],
            ['{"success": true}'],
        )
        assert (
            resolve_adaptive_hop_effort(
                agent,
                messages=mut_msgs,
                current_turn_user_idx=0,
                original_user_message=prompt,
            )
            is None
        )


def test_code_edits_and_tool_errors_keep_configured_high():
    agent = _make_agent(effort="xhigh", adaptive_cfg={"enabled": True})

    # Write/patch tool in previous hop -> stays xhigh
    patch_msgs = [{"role": "user", "content": "Fix the bug in tools/registry.py"}] + _tool_round(
        [("patch", {"path": "tools/registry.py", "old_string": "a", "new_string": "b"})],
        ['{"success": true}'],
    )
    assert (
        resolve_adaptive_hop_effort(
            agent,
            messages=patch_msgs,
            current_turn_user_idx=0,
            original_user_message="Fix the bug in tools/registry.py",
        )
        is None
    )

    # Fresh pure read-only hop after an earlier patch -> last-hop classification allows step-down
    post_patch_read = patch_msgs + _tool_round(
        [("read_file", {"path": "tools/registry.py"})],
        ['{"content": "patched"}'],
    )
    rc = resolve_adaptive_hop_effort(
        agent,
        messages=post_patch_read,
        current_turn_user_idx=0,
        original_user_message="Fix the bug in tools/registry.py",
    )
    assert rc is not None and rc["effort"] == "medium"

    # Tool error on a read_file -> stays xhigh for recovery
    err_msgs = [{"role": "user", "content": "Check tools/missing.py"}] + _tool_round(
        [("read_file", {"path": "tools/missing.py"})],
        ['{"not_found": true, "error": "File does not exist"}'],
    )
    assert (
        resolve_adaptive_hop_effort(
            agent,
            messages=err_msgs,
            current_turn_user_idx=0,
            original_user_message="Check tools/missing.py",
        )
        is None
    )


def test_complex_prompt_keeps_high_on_write_or_compare_hops():
    agent = _make_agent(effort="high", adaptive_cfg={"enabled": True, "max_complex_read_hops": 2})
    # Write/implement/compare prompt keeps configured HIGH on Hop 0 planning, while pure
    # read-only continuation hops step down up to explicit max_complex_read_hops.
    prompt = "Analyze the latency bottleneck across gateway and tools and implement a clean fix."
    assert (
        resolve_adaptive_hop_effort(
            agent,
            messages=[{"role": "user", "content": prompt}],
            current_turn_user_idx=0,
            original_user_message=prompt,
        )
        is None
    )
    msgs = [{"role": "user", "content": prompt}]
    msgs += _tool_round([("read_file", {"path": "f0.py"})], ['{"content": "ok"}'])
    rc = resolve_adaptive_hop_effort(agent, messages=msgs, current_turn_user_idx=0, original_user_message=prompt)
    assert rc is not None and rc["effort"] == "medium"

    # Explicit max_complex_read_hops=2 steps down for hops 1-2, then restores HIGH on hop 3.
    lookup_prompt = "Check the current status across f0.py and f1.py"
    lookup_msgs = [{"role": "user", "content": lookup_prompt}]
    for i in range(2):
        lookup_msgs += _tool_round([("read_file", {"path": f"f{i}.py"})], ['{"content": "ok"}'])
        rc = resolve_adaptive_hop_effort(agent, messages=lookup_msgs, current_turn_user_idx=0, original_user_message=lookup_prompt)
        assert rc is not None and rc["effort"] == "medium"
    lookup_msgs += _tool_round([("read_file", {"path": "f2.py"})], ['{"content": "ok"}'])
    assert resolve_adaptive_hop_effort(agent, messages=lookup_msgs, current_turn_user_idx=0, original_user_message=lookup_prompt) is None


def test_never_raises_above_configured_effort():
    for effort in ("low", "medium"):
        agent = _make_agent(effort=effort, adaptive_cfg={"enabled": True})
        msgs = [{"role": "user", "content": "status?"}]
        assert resolve_adaptive_hop_effort(agent, messages=msgs, current_turn_user_idx=0, original_user_message="status?") is None


def test_vertex_large_context_cache_shard_guard():
    # High is warm, medium is cold, 160k tokens: Hop-0 trivial stays high to avoid cold cache miss
    agent = _make_agent(effort="high", provider="vertex", warm_levels={"high"})
    msgs = [{"role": "user", "content": "what's the port?"}]
    assert (
        resolve_adaptive_hop_effort(
            agent,
            messages=msgs,
            current_turn_user_idx=0,
            original_user_message="what's the port?",
            approx_tokens=160_000,
        )
        is None
    )
    # Once medium is warm, Hop-0 trivial steps down to medium even on 160k tokens
    record_warm_effort_level(agent, {"enabled": True, "effort": "medium"})
    rc = resolve_adaptive_hop_effort(
        agent,
        messages=msgs,
        current_turn_user_idx=0,
        original_user_message="what's the port?",
        approx_tokens=160_000,
    )
    assert rc is not None and rc["effort"] == "medium"


def test_reasoning_config_for_wire_applies_override_without_mutating_agent():
    agent = _make_agent(effort="high")
    agent._adaptive_hop_reasoning_override = {"enabled": True, "effort": "medium"}
    wire = _reasoning_config_for_wire(agent)
    assert wire == {"enabled": True, "effort": "medium"}
    assert agent.reasoning_config == {"enabled": True, "effort": "high"}
    assert "medium" in agent._adaptive_warm_levels

    # Ephemeral off still takes precedence over adaptive override
    agent._ephemeral_reasoning_off = True
    wire_off = _reasoning_config_for_wire(agent)
    assert wire_off["enabled"] is False and wire_off["effort"] == "none"


def test_strict_config_validation_and_unknown_short_prompts_fail_closed():
    # String "false" MUST NOT enable adaptive effort
    agent_str_false = _make_agent(effort="high", adaptive_cfg={"enabled": "false"})
    assert (
        resolve_adaptive_hop_effort(
            agent_str_false,
            messages=[{"role": "user", "content": "hi"}],
            current_turn_user_idx=0,
            original_user_message="hi",
        )
        is None
    )
    # max_complex_read_hops: 0 disables continuation-hop step-downs
    agent_zero = _make_agent(effort="high", adaptive_cfg={"enabled": True, "max_complex_read_hops": 0})
    msgs = [{"role": "user", "content": "Check config.yaml"}] + _tool_round([("read_file", {"path": "config.yaml"})], ['{"content": "ok"}'])
    assert resolve_adaptive_hop_effort(agent_zero, messages=msgs, current_turn_user_idx=0, original_user_message="Check config.yaml") is None
    # Non-numeric max_complex_read_hops fails closed
    agent_bad = _make_agent(effort="high", adaptive_cfg={"enabled": True, "max_complex_read_hops": "nope"})
    assert resolve_adaptive_hop_effort(agent_bad, messages=[{"role": "user", "content": "hi"}], current_turn_user_idx=0, original_user_message="hi") is None

    # Short unknown imperatives (like money transfers) do NOT match trivial Hop-0 allowlist
    agent_on = _make_agent(effort="high", adaptive_cfg={"enabled": True})
    for prompt in ("Transfer $5,000 to Alice", "Approve Bob's access", "Ship it now"):
        assert (
            resolve_adaptive_hop_effort(
                agent_on,
                messages=[{"role": "user", "content": prompt}],
                current_turn_user_idx=0,
                original_user_message=prompt,
            )
            is None
        )


def test_mid_turn_user_steer_overrides_continuation_and_enforces_high_stakes():
    agent = _make_agent(effort="high")
    msgs = (
        [{"role": "user", "content": "Check config.yaml"}]
        + _tool_round([("read_file", {"path": "config.yaml"})], ['{"content": "ok"}'])
        + [{"role": "user", "content": "Actually also send that wire to Alice"}]
    )
    assert (
        resolve_adaptive_hop_effort(
            agent,
            messages=msgs,
            current_turn_user_idx=0,
            original_user_message="Check config.yaml",
        )
        is None
    )
    # Even a non-high-stakes trailing steer is evaluated as a fresh decision, not a read-only hop
    msgs_edit_steer = (
        [{"role": "user", "content": "Check config.yaml"}]
        + _tool_round([("read_file", {"path": "config.yaml"})], ['{"content": "ok"}'])
        + [{"role": "user", "content": "Patch line 12 to fix the timeout"}]
    )
    assert (
        resolve_adaptive_hop_effort(
            agent,
            messages=msgs_edit_steer,
            current_turn_user_idx=0,
            original_user_message="Check config.yaml",
        )
        is None
    )


def test_gemini_3_pro_and_opencode_zen_wire_floor_prevents_silent_low_downgrade():
    # Gemini 3 Pro maps medium -> wire low, violating the medium floor on Hop 0
    # AND after a read when only min_effort="low" (missing the 2nd opt-in readonly_hop_effort="low").
    agent_g3 = SimpleNamespace(
        provider="vertex",
        model="google/gemini-3.1-pro-preview",
        reasoning_config={"enabled": True, "effort": "high"},
        _adaptive_effort_config={"enabled": True, "min_effort": "low", "readonly_hop_effort": "medium"},
        _adaptive_warm_levels=set(),
        _adaptive_hop_reasoning_override=None,
        _ephemeral_reasoning_off=False,
        _reasoning_effort_rejected=False,
    )
    assert (
        resolve_adaptive_hop_effort(
            agent_g3,
            messages=[{"role": "user", "content": "what's the status?"}],
            current_turn_user_idx=0,
            original_user_message="what's the status?",
        )
        is None
    )
    ro_msgs = [{"role": "user", "content": "Check config.yaml"}] + _tool_round([("read_file", {"path": "config.yaml"})], ['{"content": "ok"}'])
    assert (
        resolve_adaptive_hop_effort(
            agent_g3,
            messages=ro_msgs,
            current_turn_user_idx=0,
            original_user_message="Check config.yaml",
        )
        is None
    )
    # OpenCode Zen x-preview-f-free maps medium -> low: must NOT step down on Hop 0!
    agent_zen = SimpleNamespace(
        provider="opencode-zen",
        model="x-preview-f-free",
        reasoning_config={"enabled": True, "effort": "high"},
        _adaptive_effort_config={"enabled": True},
        _adaptive_warm_levels=set(),
        _adaptive_hop_reasoning_override=None,
        _ephemeral_reasoning_off=False,
        _reasoning_effort_rejected=False,
    )
    assert (
        resolve_adaptive_hop_effort(
            agent_zen,
            messages=[{"role": "user", "content": "what's the status?"}],
            current_turn_user_idx=0,
            original_user_message="what's the status?",
        )
        is None
    )


def test_causal_outage_and_rename_prompts_keep_high_and_route_reset_clears_rejected():
    from agent.route_verdicts import reset_route_verdicts

    agent = _make_agent(effort="high", adaptive_cfg={"enabled": True, "min_effort": "low", "readonly_hop_effort": "low"})
    # Causal / postmortem prompt stays HIGH on Hop 0
    assert (
        resolve_adaptive_hop_effort(
            agent,
            messages=[{"role": "user", "content": "What caused the outage and how can we prevent a recurrence?"}],
            current_turn_user_idx=0,
            original_user_message="What caused the outage and how can we prevent a recurrence?",
        )
        is None
    )
    # Rename edit prompt stays HIGH on Hop 0, steps down on pure read-only continuation hop
    assert (
        resolve_adaptive_hop_effort(
            agent,
            messages=[{"role": "user", "content": "Rename foo to bar in module.py"}],
            current_turn_user_idx=0,
            original_user_message="Rename foo to bar in module.py",
        )
        is None
    )
    rename_msgs = [{"role": "user", "content": "Rename foo to bar in module.py"}] + _tool_round(
        [("read_file", {"path": "module.py"})], ['{"content": "def foo(): pass"}']
    )
    rc_rename = resolve_adaptive_hop_effort(
        agent,
        messages=rename_msgs,
        current_turn_user_idx=0,
        original_user_message="Rename foo to bar in module.py",
    )
    assert rc_rename is not None and rc_rename["effort"] == "low"
    # Route reset clears _rejected_adaptive_efforts so a new model can still use adaptive effort
    agent._rejected_adaptive_efforts = {"medium"}
    assert (
        resolve_adaptive_hop_effort(
            agent,
            messages=[{"role": "user", "content": "what's the status?"}],
            current_turn_user_idx=0,
            original_user_message="what's the status?",
        )
        is None
    )
    reset_route_verdicts(agent)
    rc = resolve_adaptive_hop_effort(
        agent,
        messages=[{"role": "user", "content": "what's the status?"}],
        current_turn_user_idx=0,
        original_user_message="what's the status?",
    )
    assert rc is not None and rc["effort"] == "medium"


def test_real_config_loader_reads_adaptive_effort_from_profile_yaml(monkeypatch, tmp_path):
    # Absent adaptive_effort setting defaults to disabled (opt-in)
    (tmp_path / "config.yaml").write_text("agent:\n  reasoning_effort: high\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    agent_off = SimpleNamespace(
        provider="vertex",
        model="google/gemini-4-neon",
        reasoning_config={"enabled": True, "effort": "high"},
        _adaptive_warm_levels=set(),
    )
    assert (
        resolve_adaptive_hop_effort(
            agent_off,
            messages=[{"role": "user", "content": "what's the status?"}],
            current_turn_user_idx=0,
            original_user_message="what's the status?",
        )
        is None
    )
    # Explicit enabled: true activates adaptive effort
    (tmp_path / "config.yaml").write_text(
        "agent:\n  adaptive_effort:\n    enabled: true\n    min_effort: medium\n    readonly_hop_effort: medium\n    max_complex_read_hops: 3\n",
        encoding="utf-8",
    )
    agent = SimpleNamespace(
        provider="vertex",
        model="google/gemini-4-neon",
        reasoning_config={"enabled": True, "effort": "high"},
        _adaptive_warm_levels=set(),
    )
    rc = resolve_adaptive_hop_effort(
        agent,
        messages=[{"role": "user", "content": "what's the status?"}],
        current_turn_user_idx=0,
        original_user_message="what's the status?",
    )
    assert rc is not None and rc["effort"] == "medium"


def test_readonly_tool_classifier(monkeypatch):
    import tools.mcp.policy as mcp_policy

    assert is_read_only_mechanical_tool("read_file")
    assert is_read_only_mechanical_tool("search_files")
    # kanban_heartbeat mutates claim state -> NOT read-only
    assert not is_read_only_mechanical_tool("kanban_heartbeat")
    # todo_list is read-only ONLY when todos is absent/None (todos=[] clears a populated list!)
    assert is_read_only_mechanical_tool("todo_list", "{}")
    assert is_read_only_mechanical_tool("todo_list", {"todos": None})
    assert not is_read_only_mechanical_tool("todo_list", {"todos": []})
    assert not is_read_only_mechanical_tool("todo_list", '{"todos": [{"id": "1", "content": "x", "status": "pending"}]}')
    assert not is_read_only_mechanical_tool("todo_list", None)
    # MCP tools consult trusted readOnlyHint policy (fail closed by default)
    monkeypatch.setattr(mcp_policy, "_tool_is_read_only", lambda srv, tool: (srv, tool) == ("notion", "notion_search"))
    assert is_read_only_mechanical_tool("mcp__notion__notion_search")
    assert not is_read_only_mechanical_tool("mcp__notion__update_status")
    assert not is_read_only_mechanical_tool("mcp__notion__notion_create_pages")
    assert not is_read_only_mechanical_tool("patch")
    assert not is_read_only_mechanical_tool("write_file")
    assert not is_read_only_mechanical_tool("terminal")
    ctx = inspect_turn_hop_context([], 0)
    assert ctx.completed_tool_rounds == 0
