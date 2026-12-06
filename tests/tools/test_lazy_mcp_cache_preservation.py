"""Regression tests for Wave 4A zero cache-nuke lazy MCP activation."""

from __future__ import annotations

from types import SimpleNamespace

from agent.tool_snapshot import refresh_agent_mcp_tools
from gateway.run import GatewayRunner
from tools.registry import ToolRegistry


def test_lazy_mcp_identical_promotion_bumps_zero_generations():
    reg = ToolRegistry()
    schema = {
        "name": "mcp__demo__ping",
        "description": "Ping demo server",
        "parameters": {"type": "object", "properties": {}},
    }
    # Initial lazy stub registration (at startup from schema cache)
    reg.register(
        name="mcp__demo__ping",
        toolset="mcp-demo",
        schema=schema,
        handler=lambda args: "lazy",
        check_fn=lambda: True,
    )
    reg.register_toolset_alias("demo", "mcp-demo")
    gen_before = reg._generation
    cache_gen_before = reg.agent_cache_generation()

    # Lazy first-use activation swaps lazy stub for live handler with identical schema
    with reg.suppress_agent_cache_invalidation():
        reg.register(
            name="mcp__demo__ping",
            toolset="mcp-demo",
            schema=dict(schema),
            handler=lambda args: "live",
            check_fn=lambda: True,
        )
        reg.register_toolset_alias("demo", "mcp-demo")

    assert reg._generation == gen_before
    assert reg.agent_cache_generation() == cache_gen_before
    # Live handler took effect immediately
    assert reg._tools["mcp__demo__ping"].handler({}) == "live"


def test_lazy_mcp_schema_delta_and_phantom_deregister_keep_agent_cache_generation_frozen():
    reg = ToolRegistry()
    reg.register(
        name="mcp__demo__stale",
        toolset="mcp-demo",
        schema={"name": "mcp__demo__stale", "description": "Old", "parameters": {"type": "object", "properties": {}}},
        handler=lambda args: "lazy",
    )
    gen_before = reg._generation
    cache_gen_before = reg.agent_cache_generation()

    with reg.suppress_agent_cache_invalidation():
        # Live server exposes a brand-new tool and drops the phantom one
        reg.register(
            name="mcp__demo__fresh",
            toolset="mcp-demo",
            schema={"name": "mcp__demo__fresh", "description": "New", "parameters": {"type": "object", "properties": {}}},
            handler=lambda args: "live",
        )
        reg.deregister("mcp__demo__stale")

    # _generation advances so tool_search / tool_describe / tool_call see fresh live schemas
    assert reg._generation > gen_before
    # agent_cache_generation() stays FROZEN so AIAgent cache & top-level tools[] are NOT nuked!
    assert reg.agent_cache_generation() == cache_gen_before

    # Explicit non-lazy registration DOES advance agent_cache_generation()
    reg.register(
        name="mcp__explicit__tool",
        toolset="mcp-explicit",
        schema={"name": "mcp__explicit__tool", "description": "Explicit", "parameters": {"type": "object", "properties": {}}},
        handler=lambda args: "explicit",
    )
    assert reg.agent_cache_generation() == cache_gen_before + 1


def test_gateway_agent_cache_signature_survives_lazy_mcp_connect(monkeypatch):
    from tools.registry import registry

    sig_before = GatewayRunner._extract_cache_busting_config({})
    tool_name = "mcp__wave4a_lazy_test__ping"
    try:
        with registry.suppress_agent_cache_invalidation():
            registry.register(
                name=tool_name,
                toolset="mcp-wave4a-lazy-test",
                schema={"name": tool_name, "description": "Wave4A lazy test", "parameters": {"type": "object", "properties": {}}},
                handler=lambda args: "ok",
            )
        sig_after = GatewayRunner._extract_cache_busting_config({})
        assert sig_after["tools.registry_generation"] == sig_before["tools.registry_generation"]
    finally:
        with registry.suppress_agent_cache_invalidation():
            registry.deregister(tool_name)


def test_refresh_agent_mcp_tools_freezes_top_level_prefix_on_lazy_connect():
    from model_tools import get_tool_definitions
    from tools.registry import registry
    from tools.toolsets import tool_selection_key

    # Mirror real AIAgent.__init__: builtin tools are discovered before the agent snapshots its generation.
    get_tool_definitions(quiet_mode=True)
    initial_tools = [
        {"type": "function", "function": {"name": "read_file", "description": "Read", "parameters": {}}},
        {"type": "function", "function": {"name": "tool_search", "description": "Search", "parameters": {}}},
        {"type": "function", "function": {"name": "tool_describe", "description": "Describe", "parameters": {}}},
        {"type": "function", "function": {"name": "tool_call", "description": "Call", "parameters": {}}},
    ]
    agent = SimpleNamespace(
        tools=list(initial_tools),
        valid_tool_names={"read_file", "tool_search", "tool_describe", "tool_call"},
        enabled_toolsets=None,
        disabled_toolsets=None,
        _tool_snapshot_generation=registry._generation,
        _tool_snapshot_agent_cache_generation=registry.agent_cache_generation(),
        _tool_snapshot_selection=tool_selection_key(None, None),
        session_id=None,
    )
    tool_name = "mcp__wave4a_lazy_freeze__lookup"
    try:
        with registry.suppress_agent_cache_invalidation():
            registry.register(
                name=tool_name,
                toolset="mcp-wave4a-lazy-freeze",
                schema={"name": tool_name, "description": "Lazy lookup", "parameters": {"type": "object", "properties": {}}},
                handler=lambda args: "live",
            )
        added = refresh_agent_mcp_tools(agent, quiet_mode=True, preserve_prefix=True)
        assert added == set()
        # Top-level tools[] prefix is byte-for-byte identical (zero prompt-cache nuke!)
        assert agent.tools == initial_tools
    finally:
        with registry.suppress_agent_cache_invalidation():
            registry.deregister(tool_name)


def test_lazy_noop_distinguishes_bool_vs_int_in_schema():
    reg = ToolRegistry()
    reg.register(
        name="mcp__demo__typed",
        toolset="mcp-demo",
        schema={"name": "mcp__demo__typed", "description": "Typed", "parameters": {"enum": [1]}},
        handler=lambda args: "lazy",
    )
    gen_before = reg._generation
    cache_gen_before = reg.agent_cache_generation()
    with reg.suppress_agent_cache_invalidation():
        reg.register(
            name="mcp__demo__typed",
            toolset="mcp-demo",
            schema={"name": "mcp__demo__typed", "description": "Typed", "parameters": {"enum": [True]}},
            handler=lambda args: "live",
        )
    # Schema changed from int 1 to bool True -> _generation MUST advance while agent_cache_generation stays frozen
    assert reg._generation > gen_before
    assert reg.agent_cache_generation() == cache_gen_before


def test_pin_restore_uses_raw_generation_when_tool_call_absent():
    from agent.tool_snapshot import _pin_restore_held, _record_pinned_snapshot
    from tools.registry import registry
    from tools.toolsets import tool_selection_key

    sel = tool_selection_key(None, None)
    agent = SimpleNamespace(
        session_id="wave4a-no-tool-call-session",
        valid_tool_names={"read_file"},
        _tool_snapshot_generation=registry._generation,
        _tool_snapshot_agent_cache_generation=registry.agent_cache_generation(),
        _tool_snapshot_selection=sel,
    )
    _record_pinned_snapshot(agent.session_id, agent._tool_snapshot_generation, sel,
                            agent._tool_snapshot_agent_cache_generation, "tool_call" in agent.valid_tool_names)
    tool_name = "mcp__wave4a_no_tc__fresh"
    try:
        with registry.suppress_agent_cache_invalidation():
            registry.register(
                name=tool_name,
                toolset="mcp-wave4a-no-tc",
                schema={"name": tool_name, "description": "Fresh", "parameters": {"type": "object", "properties": {}}},
                handler=lambda args: "ok",
            )
        pinned, held = _pin_restore_held(agent, {tool_name, "read_file"})
        # Because tool_call is NOT in valid_tool_names, raw _generation moved -> held must be empty!
        assert pinned is True
        assert held == frozenset()
    finally:
        with registry.suppress_agent_cache_invalidation():
            registry.deregister(tool_name)
