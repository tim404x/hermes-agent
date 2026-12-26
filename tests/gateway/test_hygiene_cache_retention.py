"""Regression tests for gateway session hygiene cache retention & prepared compaction validation.

Verifies:
1. Deferred turn-hold (watermark-fenced AND non-fenced cancel) does NOT evict the warm cached agent
   and retains a valid prepared compaction summary on its compressor.
2. When a watermark-fenced deferred hygiene worker commits in the background, the cached agent for
   that session_id IS evicted (with ``release_after_turn=True``), while an unrelated session_id
   already cached under the same key (e.g. after ``/new``) is left untouched.
3. Committed inline hygiene compression (in-place or rotated) evicts the warm cached agent.
4. Changed history (rewound/edited/truncated) invalidates stale prepared summaries via
   ``validate_or_discard`` so stale summaries can never be spliced; drifted cached ``session_id``
   triggers eviction.
"""
from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent.conversation_compression import CompressionCommitFence
from agent.compaction.prepared_compaction import PreparedCompaction, PreparedSummary, prefix_identities
from gateway.run import GatewayRunner, HygieneTurnHoldExceeded


def _make_messages(count: int = 10, *, prefix: str = "msg") -> list[dict]:
    msgs = []
    for i in range(count):
        role = "user" if i % 2 == 0 else "assistant"
        msgs.append({"role": role, "content": f"{prefix}-{i}", "message_uid": f"uid-{i}"})
    return msgs


def _make_prepared_compaction(session_id: str, messages: list[dict], *, start: int = 0, end: int = 6) -> PreparedCompaction:
    pc = PreparedCompaction()
    pc._entry = PreparedSummary(
        session_id=session_id,
        compress_start=start,
        compress_end=end,
        identities=prefix_identities(messages, end),
        summary="[Prepared summary]",
        body="Prepared body",
    )
    return pc


def _make_runner(session_key: str, cached_agent) -> tuple[GatewayRunner, list[tuple]]:
    runner = object.__new__(GatewayRunner)
    runner._agent_cache = {session_key: (cached_agent, "sig")}
    runner._agent_cache_lock = threading.Lock()
    evictions: list[tuple] = []

    def _evict(key, *, commit_memory=False, release_after_turn=False, expected_session_id=None):
        with runner._agent_cache_lock:
            current = runner._agent_cache.get(key)
            cand = current[0] if isinstance(current, tuple) and current else None
            if expected_session_id is not None and (
                cand is None or getattr(cand, "session_id", None) not in (None, expected_session_id)
            ):
                return
            runner._agent_cache.pop(key, None)
        evictions.append((key, commit_memory, release_after_turn))

    runner._evict_cached_agent = _evict
    runner._cleanup_agent_resources_off_loop = AsyncMock()
    runner._defer_agent_cleanup_until_future_done = MagicMock()
    runner._track_deferred_agent_worker = MagicMock()
    runner._event_thread_metadata = MagicMock(return_value={})
    runner._hmwa_hygiene_notify = AsyncMock()
    runner._hmwa_hygiene_stamp = MagicMock()
    runner._hmwa_hygiene_record_failure_cooldown = AsyncMock()
    runner._resolve_session_agent_runtime = MagicMock(return_value=("gpt-6.2-sol", {"api_key": "k"}))
    runner._persistence = None
    return runner, evictions


@pytest.mark.asyncio
async def test_deferred_turn_hold_retains_warm_agent_and_valid_prepared_summary(monkeypatch):
    session_key = "agent:kepler:telegram:dm:1"
    session_id = "sess-kepler-1"
    history = _make_messages(10)
    prepared = _make_prepared_compaction(session_id, history, start=0, end=6)
    warm_agent = SimpleNamespace(
        session_id=session_id,
        _cached_system_prompt="warm-system-prompt",
        context_compressor=SimpleNamespace(prepared_compaction=prepared),
    )
    runner, evictions = _make_runner(session_key, warm_agent)

    hs = runner._hygiene_default_settings()
    hs.max_turn_hold_seconds = 0.05
    hs.hard_msg_limit = 5000
    runner._hmwa_hygiene_settings = AsyncMock(return_value=hs)
    runner._hmwa_hygiene_plan = AsyncMock(
        return_value=runner._HygienePlan(True, 100_000, len(history), 150_000),
    )

    gate = threading.Event()
    hyg_agent = SimpleNamespace(session_id=session_id, _last_compaction_in_place=False)

    def slow_compress(msgs, _prompt, *, approx_tokens=0, commit_fence=None, task_id="", trigger=""):
        # Mark watermark-fenced so turn-hold keeps commit admission.
        commit_fence.mark_commit_watermark_fenced()
        gate.wait(timeout=2.0)
        return msgs, False

    hyg_agent._compress_context = slow_compress
    runner._hmwa_hygiene_build_agent = AsyncMock(return_value=(hyg_agent, None))

    monkeypatch.setattr("gateway.run._record_hygiene_cooldown", lambda *a, **kw: None)
    monkeypatch.setattr("gateway.run._reset_hygiene_failure_streak", lambda *a, **kw: None)

    session_entry = SimpleNamespace(session_id=session_id, last_prompt_tokens=100_000)
    result = await runner._hmwa_run_session_hygiene(
        SimpleNamespace(), SimpleNamespace(), session_entry, session_key, history, "qk", 1,
    )

    assert result is history
    assert evictions == [], "Deferred turn-hold must NOT evict the warm cached agent"
    assert runner._agent_cache[session_key][0] is warm_agent
    # Valid prepared summary is retained and splices cleanly.
    taken = prepared.take(history, session_id, 0, eligible=True)
    assert taken is not None and taken.summary == "[Prepared summary]"

    # Release the background worker WITHOUT committing -> still no eviction.
    gate.set()
    await asyncio.sleep(0.05)
    assert evictions == []


@pytest.mark.asyncio
async def test_deferred_watermark_fenced_commit_evicts_matching_agent_only(monkeypatch):
    session_key = "agent:kepler:telegram:dm:2"
    session_id = "sess-kepler-2"
    history = _make_messages(8)
    warm_agent = SimpleNamespace(session_id=session_id, context_compressor=None)
    runner, evictions = _make_runner(session_key, warm_agent)

    hs = runner._hygiene_default_settings()
    hs.max_turn_hold_seconds = 0.05
    runner._hmwa_hygiene_settings = AsyncMock(return_value=hs)
    runner._hmwa_hygiene_plan = AsyncMock(
        return_value=runner._HygienePlan(True, 100_000, len(history), 150_000),
    )

    gate = threading.Event()
    hyg_agent = SimpleNamespace(session_id=session_id, _last_compaction_in_place=False)

    def commit_after_release(msgs, _prompt, *, approx_tokens=0, commit_fence=None, task_id="", trigger=""):
        commit_fence.mark_commit_watermark_fenced()
        gate.wait(timeout=2.0)
        hyg_agent._last_compaction_in_place = True
        return msgs[:2], True

    hyg_agent._compress_context = commit_after_release
    runner._hmwa_hygiene_build_agent = AsyncMock(return_value=(hyg_agent, None))

    monkeypatch.setattr("gateway.run._record_hygiene_cooldown", lambda *a, **kw: None)
    monkeypatch.setattr("gateway.run._reset_hygiene_failure_streak", lambda *a, **kw: None)

    session_entry = SimpleNamespace(session_id=session_id, last_prompt_tokens=100_000)
    await runner._hmwa_run_session_hygiene(
        SimpleNamespace(), SimpleNamespace(), session_entry, session_key, history, "qk", 1,
    )
    assert evictions == []

    # Now background worker commits in-place -> cached agent for sess-kepler-2 MUST be evicted with release_after_turn=True.
    gate.set()
    await asyncio.sleep(0.1)
    assert evictions == [(session_key, False, True)]
    assert session_key not in runner._agent_cache


@pytest.mark.asyncio
async def test_deferred_commit_does_not_evict_newer_session_after_reset(monkeypatch):
    session_key = "agent:kepler:telegram:dm:3"
    old_sid = "sess-old"
    new_sid = "sess-new"
    history = _make_messages(8)
    old_agent = SimpleNamespace(session_id=old_sid, context_compressor=None)
    runner, evictions = _make_runner(session_key, old_agent)

    hs = runner._hygiene_default_settings()
    hs.max_turn_hold_seconds = 0.05
    runner._hmwa_hygiene_settings = AsyncMock(return_value=hs)
    runner._hmwa_hygiene_plan = AsyncMock(
        return_value=runner._HygienePlan(True, 100_000, len(history), 150_000),
    )

    gate = threading.Event()
    hyg_agent = SimpleNamespace(session_id=old_sid, _last_compaction_in_place=False)

    def commit_after_release(msgs, _prompt, *, approx_tokens=0, commit_fence=None, task_id="", trigger=""):
        commit_fence.mark_commit_watermark_fenced()
        gate.wait(timeout=2.0)
        hyg_agent._last_compaction_in_place = True
        return msgs[:2], True

    hyg_agent._compress_context = commit_after_release
    runner._hmwa_hygiene_build_agent = AsyncMock(return_value=(hyg_agent, None))

    monkeypatch.setattr("gateway.run._record_hygiene_cooldown", lambda *a, **kw: None)
    monkeypatch.setattr("gateway.run._reset_hygiene_failure_streak", lambda *a, **kw: None)

    session_entry = SimpleNamespace(session_id=old_sid, last_prompt_tokens=100_000)
    await runner._hmwa_run_session_hygiene(
        SimpleNamespace(), SimpleNamespace(), session_entry, session_key, history, "qk", 1,
    )
    # Simulate /new replacing the cached agent with a newer session_id before the detached worker commits.
    new_agent = SimpleNamespace(session_id=new_sid, context_compressor=None)
    runner._agent_cache[session_key] = (new_agent, "sig-new")

    gate.set()
    await asyncio.sleep(0.1)
    assert evictions == []
    assert runner._agent_cache[session_key][0] is new_agent


@pytest.mark.asyncio
async def test_committed_inline_hygiene_evicts_cached_agent(monkeypatch):
    session_key = "agent:kepler:telegram:dm:4"
    session_id = "sess-inline-commit"
    history = _make_messages(10)
    warm_agent = SimpleNamespace(session_id=session_id, context_compressor=None)
    runner, evictions = _make_runner(session_key, warm_agent)

    hs = runner._hygiene_default_settings()
    runner._hmwa_hygiene_settings = AsyncMock(return_value=hs)
    runner._hmwa_hygiene_plan = AsyncMock(
        return_value=runner._HygienePlan(True, 100_000, len(history), 150_000),
    )

    compressed = history[:2]
    hyg_agent = SimpleNamespace(
        session_id=session_id,
        _last_compaction_in_place=True,
        context_compressor=SimpleNamespace(_last_compress_aborted=False),
        _compress_context=lambda msgs, *a, **kw: (compressed, True),
    )
    runner._hmwa_hygiene_build_agent = AsyncMock(return_value=(hyg_agent, None))
    monkeypatch.setattr("gateway.run._reset_hygiene_failure_streak", lambda *a, **kw: None)

    session_entry = SimpleNamespace(session_id=session_id, last_prompt_tokens=100_000)
    result = await runner._hmwa_run_session_hygiene(
        SimpleNamespace(), SimpleNamespace(), session_entry, session_key, history, "qk", 1,
    )

    assert result == compressed
    assert evictions == [(session_key, False, False)]
    assert session_key not in runner._agent_cache


@pytest.mark.asyncio
async def test_changed_history_invalidates_stale_prepared_summary_on_deferred_hold(monkeypatch):
    session_key = "agent:kepler:telegram:dm:5"
    session_id = "sess-stale-prepared"
    original_history = _make_messages(10, prefix="orig")
    prepared = _make_prepared_compaction(session_id, original_history, start=0, end=6)

    # Mutate stored history (rewound uid on index 2) before hygiene runs.
    mutated_history = _make_messages(10, prefix="orig")
    mutated_history[2] = {"role": "user", "content": "rewound", "message_uid": "uid-rewound"}

    warm_agent = SimpleNamespace(
        session_id=session_id,
        context_compressor=SimpleNamespace(prepared_compaction=prepared),
    )
    runner, evictions = _make_runner(session_key, warm_agent)

    hs = runner._hygiene_default_settings()
    hs.max_turn_hold_seconds = 0.05
    hs.hard_msg_limit = 5000
    runner._hmwa_hygiene_settings = AsyncMock(return_value=hs)
    runner._hmwa_hygiene_plan = AsyncMock(
        return_value=runner._HygienePlan(True, 100_000, len(mutated_history), 150_000),
    )

    hyg_agent = SimpleNamespace(session_id=session_id, _last_compaction_in_place=False)

    def slow_non_fenced(msgs, *a, **kw):
        threading.Event().wait(0.25)
        return msgs, False

    hyg_agent._compress_context = slow_non_fenced
    runner._hmwa_hygiene_build_agent = AsyncMock(return_value=(hyg_agent, None))
    monkeypatch.setattr("gateway.run._record_hygiene_cooldown", lambda *a, **kw: None)

    session_entry = SimpleNamespace(session_id=session_id, last_prompt_tokens=100_000)
    await runner._hmwa_run_session_hygiene(
        SimpleNamespace(), SimpleNamespace(), session_entry, session_key, mutated_history, "qk", 1,
    )

    # Warm agent stays cached (same session_id, no transcript mutation),
    # BUT the stale prepared summary MUST have been invalidated and can never splice.
    assert evictions == []
    assert runner._agent_cache[session_key][0] is warm_agent
    assert prepared._entry is None
    assert prepared.take(mutated_history, session_id, 0, eligible=True) is None


def test_reconcile_retained_agent_evicts_on_session_id_drift():
    session_key = "agent:kepler:telegram:dm:6"
    history = _make_messages(6)
    drifted_agent = SimpleNamespace(session_id="sess-old-drifted", context_compressor=None)
    runner, evictions = _make_runner(session_key, drifted_agent)

    runner._reconcile_retained_cached_agent_after_hygiene(session_key, "sess-current", history)

    assert evictions == [(session_key, False, False)]
    assert session_key not in runner._agent_cache


def test_real_evict_respects_checkout_reservation_and_expected_session_id():
    from gateway.session_execution import GatewaySessionAgentMixin
    from gateway.session_state import SessionState

    session_key = "agent:kepler:telegram:dm:7"
    sid_old = "sess-checked-out"
    sid_new = "sess-replacement"
    agent_old = SimpleNamespace(
        session_id=sid_old,
        max_iterations=10,
        _interrupt_requested=False,
    )
    runner = object.__new__(GatewayRunner)
    runner._agent_cache = {session_key: (agent_old, "sig-1", 4, sid_old)}
    runner._agent_cache_lock = threading.Lock()
    runner._sessions = {session_key: SessionState()}
    runner._running_agent_items = list
    runner._init_cached_agent_for_turn = lambda a, depth: None
    runner._persist_active_agents = lambda: None
    runner._is_session_run_current = lambda k, g: True

    released: list[object] = []
    runner._spawn_release_thread = lambda target, args, *a, **kw: released.append(args[0])

    # 1. Check out agent_old via REAL _lookup_cached_agent (before the 50ms tracker runs!).
    ctx = SimpleNamespace(session_key=session_key, session_id=sid_old, _interrupt_depth=0)
    exec_obj = object.__new__(GatewaySessionAgentMixin)
    exec_obj._runner = runner
    exec_obj._ctx = ctx
    lookup = exec_obj._lookup_cached_agent("sig-1", runner._agent_cache_lock, runner._agent_cache, 20, None, False, 4)
    assert lookup.reused is True and lookup.agent is agent_old

    # 2. Deferred hygiene commits for sid_old while agent_old is checked out: MUST NOT release immediately!
    runner._evict_cached_agent(session_key, release_after_turn=True, expected_session_id=sid_old)
    assert session_key not in runner._agent_cache
    assert released == [], "Checked-out agent must not be released mid-turn"
    assert runner._sessions[session_key].turn.retired_agents == [agent_old]

    # 3. Release running state at turn end -> NOW agent_old is soft-released cleanly.
    runner._release_running_agent_state(session_key)
    assert released == [agent_old]

    # 4. Atomic compare-and-evict: if a replacement agent for sid_new is cached, expected_session_id=sid_old is a no-op.
    agent_new = SimpleNamespace(session_id=sid_new)
    runner._agent_cache[session_key] = (agent_new, "sig-2", 0, sid_new)
    runner._evict_cached_agent(session_key, release_after_turn=True, expected_session_id=sid_old)
    assert runner._agent_cache[session_key][0] is agent_new
    assert released == [agent_old]


def test_reconcile_ignores_leading_system_and_observed_rows_when_validating_prepared():
    session_key = "agent:kepler:telegram:dm:8"
    session_id = "sess-sys-row"
    replayable = _make_messages(8)
    prepared = _make_prepared_compaction(session_id, replayable, start=0, end=6)
    warm_agent = SimpleNamespace(
        session_id=session_id,
        context_compressor=SimpleNamespace(prepared_compaction=prepared),
    )
    runner, _ = _make_runner(session_key, warm_agent)

    raw_stored = [
        {"role": "system", "content": "stored system"},
        {"role": "user", "content": "ambient group chatter", "observed": True},
        *replayable,
    ]
    runner._reconcile_retained_cached_agent_after_hygiene(session_key, session_id, raw_stored)
    assert prepared._entry is not None
    assert prepared.take(replayable, session_id, 0, eligible=True) is not None


def test_retained_cached_agent_preserves_hygiene_hard_payload_limit():
    from gateway.run_turn_runner import TurnRunner

    session_key = "agent:kepler:telegram:dm:9"
    session_id = "sess-hard-limit"
    full_live = _make_messages(10)
    # Case A: persisted history was itself <= limit (4), while live cached agent holds 10 messages.
    bounded_persisted = full_live[:4]

    runner = object.__new__(GatewayRunner)
    runner._hygiene_payload_bounds = {session_key: (session_id, 4, False)}
    runner._transcript_lag_streaks = {}

    agent = SimpleNamespace(session_id=session_id, _session_messages=list(full_live))
    ctx = SimpleNamespace(
        session_key=session_key,
        session_id=session_id,
        history=bounded_persisted,
        channel_prompt=None,
        user_config={},
        _interrupt_depth=0,
    )
    tr = object.__new__(TurnRunner)
    tr._runner = runner
    tr._ctx = ctx

    agent_history, _, _ = tr._load_turn_history(agent, reused_cached_agent=True)
    assert len(agent_history) <= 4
    # Live memory on agent was NOT mutated.
    assert len(agent._session_messages) == 10
