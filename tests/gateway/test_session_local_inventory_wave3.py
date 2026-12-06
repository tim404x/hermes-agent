"""Wave 3 tests for slim session inventory & non-blocking update check."""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

from tui_gateway.contracts.registry import CANONICAL_METHODS as _CANONICAL_METHODS  # warm pydantic before home_io_guard


def test_session_inventory_update_check_is_non_blocking(monkeypatch):
    """session_inventory calls get_update_result(timeout=0) and never stalls 500ms."""
    from gateway import session_local_inventory as inv
    from hermes_cli import banner

    seen_timeouts: list[float] = []
    call_durations: list[float] = []
    never_set = threading.Event()
    monkeypatch.setattr(banner, "_update_check_done", never_set)
    monkeypatch.setattr(banner, "_update_result", None)
    monkeypatch.setattr(inv, "_start_update_prefetch", lambda: None)

    real_get = banner.get_update_result

    def spy_get_update_result(timeout=0.5):
        seen_timeouts.append(timeout)
        start = time.monotonic()
        res = real_get(timeout=timeout)
        call_durations.append(time.monotonic() - start)
        return res

    monkeypatch.setattr(banner, "get_update_result", spy_get_update_result)
    monkeypatch.setattr(banner, "compute_toolset_availability", lambda _e: {})
    monkeypatch.setattr("tools.mcp.manager.get_mcp_status", list)
    monkeypatch.setattr(inv, "_project", lambda cwd: None)
    monkeypatch.setattr("tui_gateway.git_probe.branch", lambda cwd: "")

    authority = SimpleNamespace(profile_id="p")
    monkeypatch.setattr("gateway.session_authorities.owner_scope", lambda _a: _NullCtx())

    t0 = time.monotonic()
    info = inv.session_inventory(authority, None, None, "", slim=True)
    elapsed = time.monotonic() - t0

    assert seen_timeouts == [0]
    assert info["update_behind"] is None
    assert call_durations and call_durations[0] < 0.05
    assert elapsed < 0.25, f"session_inventory blocked for {elapsed:.3f}s"


class _NullCtx:
    def __enter__(self):
        return self

    def __exit__(self, *_a):
        return False


def test_session_inventory_slim_omits_system_prompt_and_skills_without_scanning(monkeypatch):
    """slim=True skips the skills tree scan and omits system_prompt and skills."""
    from gateway import session_local_inventory as inv
    from hermes_cli import banner

    monkeypatch.setattr(inv, "_start_update_prefetch", lambda: None)
    monkeypatch.setattr(banner, "get_update_result", lambda timeout=0: 0)
    monkeypatch.setattr(inv, "_project", lambda cwd: None)
    monkeypatch.setattr("tui_gateway.git_probe.branch", lambda cwd: "main")
    monkeypatch.setattr("gateway.session_authorities.owner_scope", lambda _a: _NullCtx())

    def fail_skills():
        raise AssertionError("slim inventory must not scan skills")

    monkeypatch.setattr(banner, "get_available_skills", fail_skills)
    monkeypatch.setattr(inv, "_cli_skills", fail_skills)

    # Inventory reads the route snapshot, which requires a real context engine.
    from agent.compaction.context_compressor import ContextCompressor

    compressor = ContextCompressor(model="google/gemini-4-neon", config_context_length=1_000_000, quiet_mode=True)
    agent = SimpleNamespace(
        model="google/gemini-4-neon",
        provider="vertex",
        api_mode=None,
        base_url=None,
        tools=[{"function": {"name": "terminal"}}],
        _cached_system_prompt="X" * 70_000,
        enabled_toolsets=["terminal"],
        context_compressor=compressor,
    )
    info = inv.session_inventory(SimpleNamespace(profile_id="p"), None, agent, "", slim=True)
    assert "system_prompt" not in info
    assert "skills" not in info
    assert info["tools"] == {"terminal": ["terminal"]}
    assert info["context_length"] == 1_000_000
    assert info["update_behind"] == 0


@pytest.mark.asyncio
async def test_snapshot_info_digest_dedupes_unchanged_prompt_and_skills(monkeypatch):
    """Passing sent_digests sends heavy fields once, omits when unchanged, re-sends on change."""
    from gateway import session_local, session_local_inventory as inv, session_policy, session_usage
    from gateway.session_contract import SessionRef

    prompt_val = ["PROMPT-V1-" + ("A" * 1024)]
    skills_val = [{"research": ["arxiv"]}]

    monkeypatch.setattr(session_local, "local_session_info", lambda _a, _r: {"cwd": "", "lazy": False})
    monkeypatch.setattr(session_policy, "policy_for_source", lambda _r, _s: None)
    monkeypatch.setattr(session_usage, "snapshot_usage", lambda _a, _r, _ag: None)
    monkeypatch.setattr(
        inv,
        "session_inventory",
        lambda _a, _p, _ag, _cwd, *, slim=False: {
            "tools": {"terminal": ["terminal"]},
            **({} if slim else {"system_prompt": prompt_val[0], "skills": dict(skills_val[0])}),
        },
    )

    authority = SimpleNamespace(
        runner=SimpleNamespace(),
        sessions={"s1": SimpleNamespace(source=None)},
        agent=lambda _ref: SimpleNamespace(),
    )
    ref = SessionRef("p", "s1")
    digests: dict[str, str] = {}

    first = await inv.snapshot_info(authority, ref, sent_digests=digests)
    assert first["system_prompt"] == prompt_val[0]
    assert first["skills"] == {"research": ["arxiv"]}

    # Unchanged on second call -> omitted.
    second = await inv.snapshot_info(authority, ref, sent_digests=digests)
    assert "system_prompt" not in second
    assert "skills" not in second

    # Changed prompt -> re-sent, skills still unchanged -> still omitted.
    prompt_val[0] = "PROMPT-V2-" + ("B" * 1024)
    third = await inv.snapshot_info(authority, ref, sent_digests=digests)
    assert third["system_prompt"] == prompt_val[0]
    assert "skills" not in third


def test_publish_settled_info_is_viewer_scoped_and_delivers_baseline_to_late_viewers(monkeypatch):
    """Turn 1 publishes system_prompt to Viewer 1; Turn 2 omits for Viewer 1; when a late Viewer 2
    joins without the digest, Turn 3 delivers full baseline; Turn 4 omits once both have it."""
    from gateway import session_local, session_local_inventory as inv

    published: list[dict] = []
    viewer1 = SimpleNamespace(transport_id="viewer-1")
    viewer2 = SimpleNamespace(transport_id="viewer-2")
    live = SimpleNamespace(
        route="r1",
        source=None,
        subscribers={"sub-1": viewer1},
        event_stream=SimpleNamespace(observers=set()),
    )
    authority = SimpleNamespace(profile_id="p", sessions={"s1": live})
    turn = SimpleNamespace(
        _ctx=SimpleNamespace(inbound_message_id=None),
        _approval_owner=(authority, "s1", 1),
        _runner=SimpleNamespace(),
        _publish_execution=lambda kind, payload: (published.append(dict(payload)), True)[1],
    )
    agent = SimpleNamespace(
        model="google/gemini-4-neon",
        provider="vertex",
        tools=[],
        _cached_system_prompt="SYS-" + ("Z" * 60_000),
        context_compressor=None,
    )
    monkeypatch.setattr(session_local, "local_session_info", lambda *_a, **_k: {"model": "google/gemini-4-neon"})

    # Turn 1: Viewer 1 has not received the prompt yet -> full baseline sent (never stored on agent).
    inv.publish_settled_info(turn, agent)
    assert published[-1]["system_prompt"] == agent._cached_system_prompt
    assert not hasattr(agent, "_last_settled_system_prompt_digest")

    # Turn 2: only Viewer 1 is subscribed and already received that exact digest -> omitted.
    inv.publish_settled_info(turn, agent)
    assert "system_prompt" not in published[-1]

    # Late Viewer 2 subscribes without having seen the digest -> Turn 3 MUST deliver full baseline!
    live.subscribers["sub-2"] = viewer2
    inv.publish_settled_info(turn, agent)
    assert published[-1]["system_prompt"] == agent._cached_system_prompt

    # Turn 4: both Viewer 1 and Viewer 2 now have the digest -> omitted.
    inv.publish_settled_info(turn, agent)
    assert "system_prompt" not in published[-1]

    # Prompt changed: re-published to both viewers.
    agent._cached_system_prompt = "SYS-UPDATED"
    inv.publish_settled_info(turn, agent)
    assert published[-1]["system_prompt"] == "SYS-UPDATED"


@pytest.mark.asyncio
async def test_viewer_scoped_resume_baseline_warm_omission_and_late_viewer_baseline(tmp_path, monkeypatch):
    """Cold open with omit_messages=True delivers full baseline system_prompt & skills to Viewer 1;
    warm second switch on Viewer 1 omits unchanged fields; a late/new Viewer 2 gets full baseline."""
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_controls import AuthorityConnection
    from hermes_cli import banner

    home = tmp_path / "home"
    skill = home / "skills" / "research" / "arxiv"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: arxiv\ndescription: Search.\n---\nBody.\n")
    (home / "config.yaml").write_text(
        'model: {default: gpt-5.4, provider: custom, base_url: "http://127.0.0.1:9/v1"}\n'
    )
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(run, "_hermes_home", home)
    monkeypatch.setattr(banner, "_available_skills_cache", None)
    monkeypatch.setattr(banner, "get_update_result", lambda timeout=0: None)

    store = SessionStore(tmp_path / "sessions", GatewayConfig())
    agent = SimpleNamespace(
        model="gpt-5.4",
        provider="custom",
        api_mode="chat_completions",
        tools=[],
        _cached_system_prompt="BIG-" + ("P" * 60_000),
        enabled_toolsets=[],
        context_compressor=None,
    )
    runner = SimpleNamespace(
        session_store=store,
        _session_db=store.persistence,
        adapters={},
        _draining=False,
        _cached_agent_for=lambda route: agent,
    )
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    authority = await initialize_session_authority(runner, profile_id=str(home), instance_id="first")
    conn_creator = AuthorityConnection(authority, object(), {"user_id": "human"})
    conn_viewer1 = AuthorityConnection(authority, object(), {"user_id": "human"})
    conn_viewer2 = AuthorityConnection(authority, object(), {"user_id": "human"})
    try:
        created = (await conn_creator.dispatch({
            "id": 1, "method": "session.create",
            "params": {"request_id": "c1", "source": "gui", "cwd": str(tmp_path)},
        }))["result"]
        sid = created["session_id"]
        assert created["info"]["skills"].get("research") == ["arxiv"]
        assert created["info"]["system_prompt"].startswith("BIG-")

        # Cold open on Viewer 1 with omit_messages=True MUST still deliver full baseline system_prompt & skills!
        first_v1 = await conn_viewer1.dispatch({
            "id": 2, "method": "session.resume",
            "params": {"session_id": sid, "omit_messages": True},
        })
        assert "error" not in first_v1, first_v1
        _CANONICAL_METHODS["session.resume"].result.model_validate(first_v1["result"])
        assert first_v1["result"]["messages_omitted"] is True
        assert first_v1["result"]["info"]["system_prompt"].startswith("BIG-")
        assert first_v1["result"]["info"]["skills"].get("research") == ["arxiv"]

        # Second (warm) switch on Viewer 1 with unchanged digests omits heavy fields (passes wire contract).
        second_v1 = await conn_viewer1.dispatch({
            "id": 3, "method": "session.resume",
            "params": {"session_id": sid, "omit_messages": True},
        })
        assert "error" not in second_v1, second_v1
        _CANONICAL_METHODS["session.resume"].result.model_validate(second_v1["result"])
        assert "system_prompt" not in second_v1["result"]["info"]
        assert "skills" not in second_v1["result"]["info"]
        assert second_v1["result"]["info"]["model"] == "gpt-5.4"

        # Late/new Viewer 2 opening the same session with omit_messages=True MUST receive full baseline!
        first_v2 = await conn_viewer2.dispatch({
            "id": 4, "method": "session.resume",
            "params": {"session_id": sid, "omit_messages": True},
        })
        assert "error" not in first_v2, first_v2
        _CANONICAL_METHODS["session.resume"].result.model_validate(first_v2["result"])
        assert first_v2["result"]["info"]["system_prompt"].startswith("BIG-")
        assert first_v2["result"]["info"]["skills"].get("research") == ["arxiv"]

        # Second switch on Viewer 2 omits unchanged fields.
        second_v2 = await conn_viewer2.dispatch({
            "id": 5, "method": "session.resume",
            "params": {"session_id": sid, "omit_messages": True},
        })
        assert "error" not in second_v2, second_v2
        assert "system_prompt" not in second_v2["result"]["info"]
        assert "skills" not in second_v2["result"]["info"]

        # Prompt change on agent -> Viewer 1 gets the updated prompt on next switch (skills still omitted).
        agent._cached_system_prompt = "UPDATED-PROMPT"
        third_v1 = await conn_viewer1.dispatch({
            "id": 6, "method": "session.resume",
            "params": {"session_id": sid, "omit_messages": True},
        })
        assert "error" not in third_v1, third_v1
        assert third_v1["result"]["info"]["system_prompt"] == "UPDATED-PROMPT"
        assert "skills" not in third_v1["result"]["info"]
    finally:
        await conn_viewer2.close()
        await conn_viewer1.close()
        await conn_creator.close()
        # Closing connections cleans up their viewer-scoped digest entries.
        dmap = getattr(authority, "_viewer_inventory_digests", {})
        assert not dmap
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_snapshot_and_settled_info_populated_empty_original_redelivers_original(monkeypatch):
    """populated -> empty -> original MUST deliver [True, True, True] for both system_prompt and
    skills (updating the stored digest to the empty digest instead of retaining stale non-empty)."""
    from gateway import session_local, session_local_inventory as inv, session_policy, session_usage
    from gateway.session_contract import SessionRef

    prompt_val = ["PROMPT-ORIG"]
    skills_val: list[dict] = [{"research": ["arxiv"]}]

    monkeypatch.setattr(session_local, "local_session_info", lambda _a, _r: {"cwd": "", "lazy": False})
    monkeypatch.setattr(session_policy, "policy_for_source", lambda _r, _s: None)
    monkeypatch.setattr(session_usage, "snapshot_usage", lambda _a, _r, _ag: None)
    monkeypatch.setattr(
        inv,
        "session_inventory",
        lambda _a, _p, _ag, _cwd, *, slim=False: {
            "tools": {},
            **({} if slim else {"system_prompt": prompt_val[0], "skills": dict(skills_val[0])}),
        },
    )

    authority = SimpleNamespace(
        profile_id="p",
        runner=SimpleNamespace(),
        sessions={"s1": SimpleNamespace(source=None)},
        agent=lambda _ref: SimpleNamespace(),
    )
    ref = SessionRef("p", "s1")

    # 1. snapshot_info: populated -> empty -> original -> original
    prompt_delivered = []
    skills_delivered = []
    for p_v, s_v in [
        ("PROMPT-ORIG", {"research": ["arxiv"]}),
        ("", {}),
        ("PROMPT-ORIG", {"research": ["arxiv"]}),
        ("PROMPT-ORIG", {"research": ["arxiv"]}),
    ]:
        prompt_val[0] = p_v
        skills_val[0] = s_v
        snap = await inv.snapshot_info(authority, ref, viewer_id="viewer-1")
        prompt_delivered.append("system_prompt" in snap)
        skills_delivered.append("skills" in snap)

    assert prompt_delivered == [True, True, True, False]
    assert skills_delivered == [True, True, True, False]

    # 2. publish_settled_info: populated -> empty -> original -> original
    published: list[dict] = []
    viewer1 = SimpleNamespace(transport_id="viewer-settled")
    live = SimpleNamespace(
        route="r1",
        source=None,
        subscribers={"sub-1": viewer1},
        event_stream=SimpleNamespace(observers=set()),
    )
    authority_s = SimpleNamespace(profile_id="p", sessions={"s1": live})
    turn = SimpleNamespace(
        _ctx=SimpleNamespace(inbound_message_id=None),
        _approval_owner=(authority_s, "s1", 1),
        _runner=SimpleNamespace(),
        _publish_execution=lambda kind, payload: (published.append(dict(payload)), True)[1],
    )
    agent = SimpleNamespace(model="m", provider="custom", tools=[], _cached_system_prompt="", context_compressor=None)
    settled_delivered = []
    for p_v in ("PROMPT-ORIG", "", "PROMPT-ORIG", "PROMPT-ORIG"):
        agent._cached_system_prompt = p_v
        inv.publish_settled_info(turn, agent)
        settled_delivered.append("system_prompt" in published[-1])
    assert settled_delivered == [True, True, True, False]


def test_overflowed_viewer_does_not_get_cleared_digest_restamped_when_healthy_peer_receives(monkeypatch):
    """When Viewer 1 overflows during publish_settled_info while healthy Viewer 2 accepts the frame,
    _retire_overflowed clears Viewer 1's digest and publish_settled_info MUST NOT re-stamp it."""
    from gateway import session_local, session_local_inventory as inv
    from gateway.run_turn_runner import TurnRunner
    from gateway.session_authority import SessionAuthority
    from gateway.session_events import SessionEvents

    monkeypatch.setattr(session_local, "local_session_info", lambda *_a, **_k: {"model": "m"})
    monkeypatch.setattr("gateway.session_api_turn.publish_api_event", lambda *_a, **_k: False)

    # Set up a real SessionEvents + FanoutTransport with two viewers:
    # slow_transport is blocked mid-drain with a full pending byte budget so the next write overflows it;
    # healthy_transport accepts frames normally.
    slow_unblock = threading.Event()
    slow_entered = threading.Event()
    healthy_frames: list[dict] = []
    healthy_drained = threading.Event()

    class _SlowTransport:
        def write(self, frame):
            slow_entered.set()
            slow_unblock.wait(timeout=5.0)
            return True

        def close(self):
            pass

    class _HealthyTransport:
        def write(self, frame):
            healthy_frames.append(frame)
            healthy_drained.set()
            return True

        def close(self):
            pass

    slow_t = _SlowTransport()
    healthy_t = _HealthyTransport()

    stream = SessionEvents()
    stream.fanout._MAX_PENDING_FRAMES = 2
    stream.fanout.attach(slow_t)
    stream.fanout.attach(healthy_t)

    v_slow = SimpleNamespace(transport_id="viewer-slow")
    v_healthy = SimpleNamespace(transport_id="viewer-healthy")
    live = SimpleNamespace(
        route="r1",
        source=None,
        subscribers={"sub-slow": v_slow, "sub-healthy": v_healthy},
        event_stream=stream,
    )

    authority = object.__new__(SessionAuthority)
    authority.profile_id = "p"
    authority.sessions = {"s1": live}
    authority.events = {"viewer-slow": slow_t, "viewer-healthy": healthy_t}
    authority.executing = {"s1": 1}
    stream.on_overflow = lambda transport: authority._retire_overflowed("s1", transport)
    monkeypatch.setattr("gateway.session_presence.detached", lambda *_a, **_k: None)

    # Pre-seed viewer-slow with an older digest so we verify _retire_overflowed clears it AND it stays cleared.
    inv._viewer_digests_map(authority)[("viewer-slow", "s1")] = {"system_prompt": "stale-digest"}

    try:
        # Queue 1 frame to enter slow_t.write() (blocking drain), then 2 more frames to fill slow_t's
        # _MAX_PENDING_FRAMES=2 backlog!
        # Only the slow viewer should accumulate a backlog, regardless of thread scheduling.
        healthy_drained.clear()
        stream.publish("s1", {"i": 0}, event_type="message.delta")
        assert healthy_drained.wait(timeout=3.0)
        assert slow_entered.wait(timeout=3.0)
        healthy_drained.clear()
        stream.publish("s1", {"i": 1}, event_type="message.delta")
        assert healthy_drained.wait(timeout=3.0)
        healthy_drained.clear()
        stream.publish("s1", {"i": 2}, event_type="message.delta")
        assert healthy_drained.wait(timeout=3.0)

        # Now publish_settled_info: slow_t overflows (and _retire_overflowed clears its digest),
        # while healthy_t accepts the session.info frame.
        turn = object.__new__(TurnRunner)
        turn._ctx = SimpleNamespace(inbound_message_id=None)
        turn._approval_owner = (authority, "s1", 1)
        turn._runner = SimpleNamespace()
        agent = SimpleNamespace(
            model="m",
            provider="custom",
            tools=[],
            _cached_system_prompt="SYS-NEW-BASELINE",
            context_compressor=None,
        )

        inv.publish_settled_info(turn, agent)

        dmap = inv._viewer_digests_map(authority)
        assert ("viewer-slow", "s1") not in dmap, "overflowed viewer's cleared digest MUST NOT be re-stamped"
        assert dmap.get(("viewer-healthy", "s1"), {}).get("system_prompt") == inv._prompt_digest("SYS-NEW-BASELINE")
        assert "sub-slow" not in live.subscribers
        assert "sub-healthy" in live.subscribers
    finally:
        slow_unblock.set()
