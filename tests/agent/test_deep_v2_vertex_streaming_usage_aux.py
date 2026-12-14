"""Reproducing regression tests for PR-A:
1. Vertex stream_function_call_arguments + _ToolCallAccumulator id merge & extra_content preservation.
2. Unified stale-stream attempt controller (httpx read = stale + 15s, StaleStreamError tagging,
   circuit-breaker check before every physical dispatch, max 2 physical stale attempts across
   inner + outer loops -> immediate failover, never replay partially emitted tool actions).
3. Vertex usage accounting (fold reasoning_tokens into output_tokens only when excluded from
   raw completion_tokens) & traffic_type -> CanonicalUsage.served_service_tier + API call log line.
4. Provider-scoped providers.vertex.default_headers (no leak to OpenAI/Codex/Gemini) +
   openai-api aux reasoning_effort translation & remember_reasoning_field_rejection.
"""

from __future__ import annotations

import logging
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import openai  # import at collection time before per-test home_io_guard activates
import pytest

from agent import auxiliary_client as aux
from agent.chat_completion_helpers import _StreamingCall
from agent.chat_completion_helpers_tool_calls import _ToolCallAccumulator
from agent.error_classifier import FailoverReason, classify_api_error
from agent.errors import StaleAttemptBudget, StaleStreamError
from agent.request_compat import apply_stream_policy, strip_vertex_stream_function_call_arguments
from agent.turn_api_error import settle_unrecovered_error
from agent.turn_retry_state import TurnRetryState
from agent.turn_usage import record_response_usage
from agent.usage_pricing import (
    CanonicalUsage,
    estimate_usage_cost,
    normalize_usage,
    with_served_service_tier,
)
from providers import get_provider_profile


def _tc_delta(*, index=0, id=None, name=None, arguments=None, extra_content=None):
    return SimpleNamespace(
        index=index,
        id=id,
        function=SimpleNamespace(name=name, arguments=arguments),
        extra_content=extra_content,
    )


# ── 1. Vertex stream_function_call_arguments + accumulator id merge ────────────


def test_tool_call_accumulator_merges_vertex_index1_thought_sig_to_index0_args():
    acc = _ToolCallAccumulator()
    # Documented Vertex drift: index=1 carries thought_signature, index=0 carries args with same id,
    # followed by nameless/id-less continuation chunks at index=0.
    first = acc.feed(
        _tc_delta(
            index=1,
            id="call_vtx_1",
            name="write_file",
            arguments="",
            extra_content={"google": {"thought_signature": "SIG_ABC"}},
        )
    )
    second = acc.feed(_tc_delta(index=0, id="call_vtx_1", name=None, arguments='{"path": "a.py", '))
    third = acc.feed(_tc_delta(index=0, id=None, name=None, arguments='"content": "ok"}'))

    assert first == "write_file"
    assert second is None
    assert third is None

    mat = acc.materialize()
    assert len(mat) == 1
    slot = next(iter(mat.values()))
    assert slot["id"] == "call_vtx_1"
    assert slot["function"]["name"] == "write_file"
    assert slot["function"]["arguments"] == '{"path": "a.py", "content": "ok"}'
    assert slot["extra_content"] == {"google": {"thought_signature": "SIG_ABC"}}


def test_tool_call_accumulator_merges_vertex_incrementing_index_and_parallel_calls():
    """Replay exact live Vertex stream_function_call_arguments wire chunks:
    each fragment increments index while keeping the call's id constant."""
    acc = _ToolCallAccumulator()
    chunks = [
        _tc_delta(index=0, id="d2tgr7IS", name="write_note", arguments="", extra_content={"google": {"thought_signature": "SIG1"}}),
        _tc_delta(index=1, id="d2tgr7IS", name="write_note", arguments='{"body":"alpha '),
        _tc_delta(index=2, id="d2tgr7IS", name="write_note", arguments='beta","title":"A"}'),
        _tc_delta(index=3, id="LK2cdXfP", name="write_note", arguments=""),
        _tc_delta(index=4, id="LK2cdXfP", name="write_note", arguments='{"body":"gamma","title":"B"}'),
    ]
    notified = [n for c in chunks if (n := acc.feed(c))]
    assert notified == ["write_note", "write_note"]

    mat = acc.materialize()
    ordered = [mat[k] for k in sorted(mat)]
    assert len(ordered) == 2
    assert ordered[0]["id"] == "d2tgr7IS"
    assert ordered[0]["function"]["name"] == "write_note"
    assert ordered[0]["function"]["arguments"] == '{"body":"alpha beta","title":"A"}'
    assert ordered[0]["extra_content"] == {"google": {"thought_signature": "SIG1"}}
    assert ordered[1]["id"] == "LK2cdXfP"
    assert ordered[1]["function"]["name"] == "write_note"
    assert ordered[1]["function"]["arguments"] == '{"body":"gamma","title":"B"}'


def test_tool_call_accumulator_preserves_thought_signature_on_empty_followup_extra_content():
    acc = _ToolCallAccumulator()
    acc.feed(
        _tc_delta(
            index=1,
            id="call_sig",
            name="terminal",
            arguments='{"command": "ls',
            extra_content={"google": {"thought_signature": "KEEP_ME"}},
        )
    )
    acc.feed(
        _tc_delta(
            index=0,
            id="call_sig",
            name="terminal",
            arguments='"}',
            extra_content={"google": {}},
        )
    )
    slot = next(iter(acc.materialize().values()))
    assert slot["extra_content"] == {"google": {"thought_signature": "KEEP_ME"}}
    assert slot["function"]["arguments"] == '{"command": "ls"}'


def test_vertex_profile_emits_stream_function_call_arguments_only_when_streaming():
    profile = get_provider_profile("vertex")
    assert profile is not None
    rc = {"enabled": True, "effort": "high"}

    streaming = profile.build_extra_body(model="google/gemini-4-neon", reasoning_config=rc, stream=True)
    assert streaming["extra_body"]["google"]["stream_function_call_arguments"] is True
    assert streaming["extra_body"]["google"]["thinking_config"]["thinking_level"] == "high"

    # Unary (stream=False or omitted) MUST NOT emit stream_function_call_arguments (Vertex 400s).
    unary = profile.build_extra_body(model="google/gemini-4-neon", reasoning_config=rc, stream=False)
    assert "stream_function_call_arguments" not in unary["extra_body"]["google"]
    default = profile.build_extra_body(model="google/gemini-4-neon", reasoning_config=rc)
    assert "stream_function_call_arguments" not in default["extra_body"]["google"]

    # Non-supported models (flash-lite, 2.5, non-Gemini) stay clean even when streaming.
    for model in ("google/gemini-3.1-flash-lite", "google/gemini-2.5-pro", "meta/llama-4"):
        res = profile.build_extra_body(model=model, reasoning_config=rc, stream=True)
        google_block = res.get("extra_body", {}).get("google", {})
        assert "stream_function_call_arguments" not in google_block


def test_apply_stream_policy_and_strip_unary_probe():
    agent = SimpleNamespace(
        provider="vertex",
        model="google/gemini-4-neon",
        base_url="https://aiplatform.googleapis.com/v1/projects/p/locations/global/endpoints/openapi",
    )
    orig_google = {"thinking_config": {"include_thoughts": True, "thinking_level": "high"}}
    base_kwargs = {"model": "google/gemini-4-neon", "extra_body": {"extra_body": {"google": orig_google}}}
    stream_kwargs = {**base_kwargs, "stream": True}

    apply_stream_policy(stream_kwargs, agent)
    assert stream_kwargs["extra_body"]["extra_body"]["google"]["stream_function_call_arguments"] is True
    assert stream_kwargs["extra_body"]["extra_body"]["google"]["thinking_config"] == orig_google["thinking_config"]
    # Caller's nested dict must not be mutated in place.
    assert "stream_function_call_arguments" not in orig_google

    stripped = strip_vertex_stream_function_call_arguments(stream_kwargs)
    assert "stream_function_call_arguments" not in stripped["extra_body"]["extra_body"]["google"]
    assert stripped["extra_body"]["extra_body"]["google"]["thinking_config"] == orig_google["thinking_config"]


# ── 2. Unified Stale-Stream Attempt Controller ─────────────────────────────────


def _fake_stream_agent(monkeypatch, *, stale_s=0.15, giveup=5, retries=2, max_stale=2):
    monkeypatch.setenv("HERMES_STREAM_STALE_TIMEOUT", str(stale_s))
    monkeypatch.setenv("HERMES_STREAM_STALE_GIVEUP", str(giveup))
    monkeypatch.setenv("HERMES_STREAM_RETRIES", str(retries))
    monkeypatch.setenv("HERMES_STREAM_STALE_MAX_ATTEMPTS", str(max_stale))
    monkeypatch.setattr("agent.chat_completion_helpers._cloud_stale_timeout_for", lambda _agent, _kw: float(stale_s))

    agent = SimpleNamespace(
        provider="vertex",
        model="google/gemini-4-neon",
        base_url="https://aiplatform.googleapis.com/v1/projects/p/locations/global/endpoints/openapi",
        api_mode="chat_completions",
        _interrupt_requested=False,
        _consecutive_stale_streams=0,
        _stream_5xx_probe_ts=None,
        _stream_options_unsupported=False,
        _stream_delivery_chars=0,
        stream_delta_callback=None,
        quiet_mode=True,
        _buffer_diagnostic_status=lambda *a, **kw: None,
        _buffer_status=lambda *a, **kw: None,
        _emit_diagnostic_wait=lambda *a, **kw: None,
        _emit_wait_notice=lambda *a, **kw: None,
        _touch_activity=lambda *a, **kw: None,
        _log_stream_retry=lambda *a, **kw: None,
        _reset_stream_delivery_tracking=lambda *a, **kw: None,
        _warning_presentation_enabled=lambda: False,
        _is_provider_stream_parse_error=lambda e: False,
        _fire_stream_delta=lambda *a, **kw: None,
        _mark_primary_client_for_rebuild=lambda *a, **kw: None,
        _close_request_client=lambda c, **kw: None,
        _create_request_openai_client=lambda **kw: MagicMock(),
        _check_interrupt=lambda: False,
        log_prefix="",
    )
    return agent


def test_stream_timeouts_gives_15s_headroom_above_stale_timeout(monkeypatch):
    monkeypatch.delenv("HERMES_STREAM_READ_TIMEOUT", raising=False)
    monkeypatch.delenv("HERMES_API_TIMEOUT", raising=False)
    agent = SimpleNamespace(
        provider="vertex",
        model="google/gemini-4-neon",
        base_url="https://aiplatform.googleapis.com/v1/projects/p/locations/global/endpoints/openapi",
        api_mode="chat_completions",
    )
    call = _StreamingCall(agent, {"model": "google/gemini-4-neon"}, None)
    for stale, expected_read in ((240.0, 255.0), (180.0, 195.0), (120.0, 135.0), (300.0, 315.0)):
        call._stream_stale_timeout = stale
        _write, read, _conn = call._stream_timeouts()
        assert read == expected_read

    # Explicit HERMES_STREAM_READ_TIMEOUT override is preserved.
    monkeypatch.setenv("HERMES_STREAM_READ_TIMEOUT", "90")
    call._stream_stale_timeout = 240.0
    assert call._stream_timeouts()[1] == 90.0


def test_stale_kill_tags_stale_stream_error_and_caps_at_2_physical_attempts(monkeypatch):
    agent = _fake_stream_agent(monkeypatch, stale_s=0.15, giveup=5, retries=2, max_stale=2)
    opened = []

    def fake_call_wire(self, attempt_id):
        opened.append(attempt_id)
        # Park until monitor kills this attempt, then raise ReadError like a real aborted socket.
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            with self.stream_attempt_lock:
                if attempt_id in self.stream_attempt_state["cancelled"]:
                    raise httpx.ReadError("socket shut down by stale monitor")
            time.sleep(0.02)
        raise AssertionError("stale monitor did not kill attempt")

    monkeypatch.setattr(_StreamingCall, "_call_wire", fake_call_wire)
    monkeypatch.setattr(_StreamingCall, "_retry_after_drop", lambda self, *a, **kw: None)

    with pytest.raises(StaleStreamError) as exc_info:
        _StreamingCall(agent, {"model": "google/gemini-4-neon"}, None).run()

    # HERMES_STREAM_RETRIES=2 would have opened 3 attempts; unified stale budget caps at 2.
    assert len(opened) == 2
    assert exc_info.value.stale_attempts == 2
    assert agent._consecutive_stale_streams == 2


def test_circuit_breaker_checked_before_inner_retry_dispatch(monkeypatch):
    # giveup=1 -> attempt 1 stalls and trips breaker; attempt 2 must NOT open a second socket.
    agent = _fake_stream_agent(monkeypatch, stale_s=0.15, giveup=1, retries=2, max_stale=2)
    opened = []

    def fake_call_wire(self, attempt_id):
        opened.append(attempt_id)
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            with self.stream_attempt_lock:
                if attempt_id in self.stream_attempt_state["cancelled"]:
                    raise httpx.ReadError("socket shut down by stale monitor")
            time.sleep(0.02)
        raise AssertionError("stale monitor did not kill attempt")

    monkeypatch.setattr(_StreamingCall, "_call_wire", fake_call_wire)
    monkeypatch.setattr(_StreamingCall, "_retry_after_drop", lambda self, *a, **kw: None)

    with pytest.raises(RuntimeError, match="consecutive stale attempts"):
        _StreamingCall(agent, {"model": "google/gemini-4-neon"}, None).run()

    assert len(opened) == 1


def test_unified_stale_budget_immediate_failover_without_outer_replay(monkeypatch):
    """After 2 physical stale attempts exhaust the shared StaleAttemptBudget, outer
    settle_unrecovered_error skips remaining outer retries AND skips _rebuild_primary_once
    and immediately activates the fallback route."""
    budget = StaleAttemptBudget(max_attempts=2)
    budget.record_stale_attempt()
    budget.record_stale_attempt()
    assert budget.exhausted

    retry = TurnRetryState(stale_budget=budget)
    fallback_activated = []
    rebuild_called = []

    agent = SimpleNamespace(
        log_prefix="",
        provider="vertex",
        model="google/gemini-4-neon",
        base_url="https://aiplatform.googleapis.com/v1/projects/p/locations/global/endpoints/openapi",
        _active_stale_budget=budget,
        _has_pending_fallback=lambda: True,
        _buffer_diagnostic_status=lambda *a, **kw: None,
        _try_activate_fallback=lambda **kw: (fallback_activated.append(kw), True)[1],
    )

    err = StaleStreamError("Provider stream stale for 240s", elapsed=240.0, threshold=240.0, stale_attempts=2)
    classified = classify_api_error(err, provider="vertex")
    assert classified.reason == FailoverReason.timeout
    assert classified.retryable is True

    with (
        patch("agent.turn_api_error._rebuild_primary_once", side_effect=lambda *a, **kw: (rebuild_called.append(True), True)[1]),
        patch("agent.conversation_loop._arm_fallback_restart", return_value="sys"),
    ):
        verdict = settle_unrecovered_error(
            agent,
            api_error=err,
            classified=classified,
            error_context={},
            status_code=None,
            error_msg=str(err),
            is_context_length_error=False,
            is_rate_limited=False,
            _is_zai_coding_overload=False,
            _retry=retry,
            retry_count=1,
            max_retries=3,  # Would normally retry outer attempts 2 and 3!
            compression_attempts=0,
            active_system_prompt="sys",
            api_messages=[{"role": "user", "content": "hi"}],
            messages=[{"role": "user", "content": "hi"}],
            conversation_history=[],
            api_call_count=1,
            approx_tokens=100,
            api_kwargs={"model": "google/gemini-4-neon"},
            current_turn_user_idx=0,
            _provider="vertex",
            _base=agent.base_url,
            _model="google/gemini-4-neon",
        )

    assert verdict.action == "break"
    assert len(fallback_activated) == 1
    assert fallback_activated[0]["reason"] == FailoverReason.timeout
    assert rebuild_called == [], "stale-budget exhaustion must NOT rebuild primary and replay on stalled route"


def test_stale_mid_tool_call_never_replays_partially_emitted_tool_action(monkeypatch):
    """When partial tool-call chunks have already been emitted and the stream stalls,
    never replay the partially emitted tool action (at most 1 physical attempt)."""
    agent = _fake_stream_agent(monkeypatch, stale_s=0.15, giveup=5, retries=2, max_stale=2)
    opened = []

    def fake_call_wire(self, attempt_id):
        opened.append(attempt_id)
        # Simulate tool-call chunks already emitted before stalling.
        self.provider_tool_in_flight["yes"] = True
        self.result["partial_tool_names"].append("write_file")
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            with self.stream_attempt_lock:
                if attempt_id in self.stream_attempt_state["cancelled"]:
                    raise httpx.ReadError("socket shut down by stale monitor")
            time.sleep(0.02)
        raise AssertionError("stale monitor did not kill attempt")

    monkeypatch.setattr(_StreamingCall, "_call_wire", fake_call_wire)
    monkeypatch.setattr(_StreamingCall, "_retry_after_drop", lambda self, *a, **kw: None)

    with pytest.raises(StaleStreamError) as exc_info:
        _StreamingCall(agent, {"model": "google/gemini-4-neon"}, None).run()

    assert len(opened) == 1
    assert exc_info.value.partial_tool_in_flight is True


def test_unified_stale_budget_spans_outer_loop_when_inner_retries_zero(monkeypatch):
    """Even when HERMES_STREAM_RETRIES=0 (1 inner attempt per outer call), the shared
    StaleAttemptBudget caps total physical stale attempts across outer iterations at 2."""
    agent = _fake_stream_agent(monkeypatch, stale_s=0.15, giveup=5, retries=0, max_stale=2)
    budget = StaleAttemptBudget(max_attempts=2)
    agent._active_stale_budget = budget
    opened = []

    def fake_call_wire(self, attempt_id):
        opened.append(attempt_id)
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            with self.stream_attempt_lock:
                if attempt_id in self.stream_attempt_state["cancelled"]:
                    raise httpx.ReadError("socket shut down by stale monitor")
            time.sleep(0.02)
        raise AssertionError("stale monitor did not kill attempt")

    monkeypatch.setattr(_StreamingCall, "_call_wire", fake_call_wire)
    monkeypatch.setattr(_StreamingCall, "_retry_after_drop", lambda self, *a, **kw: None)

    # Outer iteration 0 -> 1st physical stale attempt (budget 1/2, not yet exhausted).
    with pytest.raises(StaleStreamError):
        _StreamingCall(agent, {"model": "google/gemini-4-neon"}, None).run()
    assert len(opened) == 1
    assert budget.attempts == 1 and not budget.exhausted

    # Outer iteration 1 -> 2nd physical stale attempt (budget 2/2 -> exhausted).
    with pytest.raises(StaleStreamError):
        _StreamingCall(agent, {"model": "google/gemini-4-neon"}, None).run()
    assert len(opened) == 2
    assert budget.attempts == 2 and budget.exhausted

    # Any 3rd attempt sharing the same budget is blocked BEFORE opening a socket.
    with pytest.raises(StaleStreamError):
        _StreamingCall(agent, {"model": "google/gemini-4-neon"}, None).run()
    assert len(opened) == 2


# ── 3. Vertex Usage Accounting & traffic_type Telemetry ────────────────────────


def test_normalize_usage_folds_vertex_reasoning_tokens_and_extracts_traffic_type():
    # Live Vertex OpenAI-compat payload shape (prompt + completion < total; completion + reasoning == total - prompt).
    vertex_usage = {
        "prompt_tokens": 124,
        "completion_tokens": 40,
        "total_tokens": 210,
        "completion_tokens_details": {"reasoning_tokens": 46},
        "extra_properties": {"google": {"traffic_type": "ON_DEMAND_PRIORITY"}},
    }
    cu = normalize_usage(vertex_usage, provider="vertex", api_mode="chat_completions")
    assert cu.input_tokens == 124
    assert cu.reasoning_tokens == 46
    assert cu.output_tokens == 86
    assert cu.total_tokens == 210
    assert cu.served_service_tier == "ON_DEMAND_PRIORITY"

    # Google docs example: 27 / 45 / 504 / 576 -> output_tokens folds to 549, cost bills 549 output tokens.
    doc_usage = {
        "prompt_tokens": 27,
        "completion_tokens": 45,
        "total_tokens": 576,
        "completion_tokens_details": {"reasoning_tokens": 504},
        "extra_properties": {"google": {"traffic_type": "ON_DEMAND"}},
    }
    cu_doc = normalize_usage(doc_usage, provider="vertex", api_mode="chat_completions")
    assert cu_doc.output_tokens == 549
    assert cu_doc.total_tokens == 576
    assert cu_doc.served_service_tier == "ON_DEMAND"

    # Estimate cost reflects folded 549 output tokens vs raw 45 (~12x difference on output).
    folded_cost = estimate_usage_cost("google/gemini-3-pro-preview", cu_doc, provider="vertex")
    unfolded_cost = estimate_usage_cost(
        "google/gemini-3-pro-preview",
        CanonicalUsage(input_tokens=27, output_tokens=45, reasoning_tokens=504),
        provider="vertex",
    )
    assert folded_cost.amount_usd is not None and unfolded_cost.amount_usd is not None
    assert folded_cost.amount_usd > unfolded_cost.amount_usd * 5

    # Pydantic-style model_extra lookup works too, and CanonicalUsage.__add__ drops served_service_tier cleanly.
    pyd_like = SimpleNamespace(
        prompt_tokens=10,
        completion_tokens=20,
        total_tokens=60,
        completion_tokens_details=SimpleNamespace(reasoning_tokens=30),
        model_extra={"extra_properties": {"google": {"traffic_type": "ON_DEMAND_PRIORITY"}}},
    )
    cu_pyd = normalize_usage(pyd_like, provider="vertex", api_mode="chat_completions")
    assert cu_pyd.output_tokens == 50
    assert cu_pyd.served_service_tier == "ON_DEMAND_PRIORITY"
    summed = cu + cu_pyd
    assert summed.output_tokens == 86 + 50
    assert summed.served_service_tier is None


def test_normalize_usage_does_not_double_count_gemini_native_or_openai():
    # OpenAI / Gemini native: completion_tokens ALREADY includes reasoning_tokens (prompt + completion == total).
    native_usage = {
        "prompt_tokens": 100,
        "completion_tokens": 549,
        "total_tokens": 649,
        "completion_tokens_details": {"reasoning_tokens": 504},
    }
    cu = normalize_usage(native_usage, provider="gemini", api_mode="chat_completions")
    assert cu.output_tokens == 549
    assert cu.total_tokens == 649

    # Mismatched total gap smaller than reasoning_tokens must NOT double-count either.
    mismatched = {
        "prompt_tokens": 100,
        "completion_tokens": 549,
        "total_tokens": 660,
        "completion_tokens_details": {"reasoning_tokens": 504},
    }
    cu2 = normalize_usage(mismatched, provider="openai", api_mode="chat_completions")
    assert cu2.output_tokens == 549


def test_turn_usage_logs_served_service_tier_on_api_call_line(caplog):
    compressor = SimpleNamespace(
        threshold_tokens=100_000,
        last_prompt_tokens=0,
        update_from_response=lambda d: None,
    )
    agent = SimpleNamespace(
        model="google/gemini-4-neon",
        provider="vertex",
        base_url="https://aiplatform.googleapis.com/v1/projects/p/locations/global/endpoints/openapi",
        api_mode="chat_completions",
        billing_mode="api",
        api_key="",
        session_id="sess-tier-1",
        session_api_calls=0,
        session_prompt_tokens=0,
        session_completion_tokens=0,
        session_total_tokens=0,
        session_cache_read_tokens=0,
        session_cache_write_tokens=0,
        session_reasoning_tokens=0,
        session_input_tokens=0,
        session_output_tokens=0,
        session_estimated_cost_usd=0.0,
        session_cost_usd=0.0,
        session_cost_status="exact",
        session_totals_lock=threading.Lock(),
        _api_output_history=[],
        _session_db=None,
        _active_client=None,
        client=None,
        _moa_client=None,
        context_compressor=compressor,
        context_length=1_000_000,
        _budget_tracker=None,
        _last_usage_prompt_tokens=0,
        verbose_logging=False,
    )
    response = SimpleNamespace(
        id="chatcmpl-vtx-1",
        usage={
            "prompt_tokens": 124,
            "completion_tokens": 40,
            "total_tokens": 210,
            "completion_tokens_details": {"reasoning_tokens": 46},
            "extra_properties": {"google": {"traffic_type": "ON_DEMAND_PRIORITY"}},
        },
        choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))],
    )
    with (
        patch("agent.turn_usage.queue_usage", lambda *a, **kw: None),
        patch("agent.turn_usage.calibrate_from_usage", lambda *a, **kw: None),
        patch("agent.turn_usage.capture_usage_anchor", lambda *a, **kw: None),
        caplog.at_level(logging.INFO, logger="agent.conversation_loop"),
    ):
        record_response_usage(
            agent,
            response,
            messages=[{"role": "user", "content": "hi"}],
            api_call_count=1,
            api_duration=1.2,
            compression_attempts=0,
            max_compression_attempts=3,
        )

    lines = [r.getMessage() for r in caplog.records if "API call #1:" in r.getMessage()]
    assert len(lines) == 1
    assert "out=86" in lines[0]
    assert "total=210" in lines[0]
    assert "tier=ON_DEMAND_PRIORITY" in lines[0]

    # OpenAI response.service_tier also sets served_service_tier via with_served_service_tier.
    oai_cu = with_served_service_tier(CanonicalUsage(input_tokens=10, output_tokens=20), SimpleNamespace(service_tier="priority"))
    assert oai_cu.served_service_tier == "priority"


# ── 4. Provider-Scoped Vertex Priority Header + openai-api Aux HTTP 400 Fix ───


def test_provider_scoped_vertex_default_headers_propagate_without_leaking(monkeypatch):
    cfg = {
        "model": {},
        "providers": {
            "vertex": {
                "default_headers": {"X-Vertex-AI-LLM-Shared-Request-Type": "priority"},
            }
        },
    }
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: cfg)

    # Vertex gets providers.vertex.default_headers.
    vtx_headers = aux._apply_user_default_headers(
        None,
        provider="vertex",
        base_url="https://aiplatform.googleapis.com/v1/projects/p/locations/global/endpoints/openapi",
    )
    assert vtx_headers == {"X-Vertex-AI-LLM-Shared-Request-Type": "priority"}

    # Non-Vertex providers MUST NOT receive Vertex headers.
    for provider, base in (
        ("openai-api", "https://api.openai.com/v1"),
        ("openai-codex", "https://chatgpt.com/backend-api/codex"),
        ("gemini", "https://generativelanguage.googleapis.com/v1beta/openai"),
        ("openrouter", "https://openrouter.ai/api/v1"),
    ):
        other_headers = aux._apply_user_default_headers(None, provider=provider, base_url=base)
        assert not (other_headers and "X-Vertex-AI-LLM-Shared-Request-Type" in other_headers)

    # Legacy global model.default_headers with X-Vertex-AI-* MUST NOT leak onto non-Vertex clients either.
    legacy_cfg = {
        "model": {
            "default_headers": {
                "X-Vertex-AI-LLM-Shared-Request-Type": "priority",
                "X-Shared-Proxy": "keep",
            }
        }
    }
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: legacy_cfg)
    oai_headers = aux._apply_user_default_headers(None, provider="openai-api", base_url="https://api.openai.com/v1")
    assert oai_headers == {"X-Shared-Proxy": "keep"}
    vtx_legacy = aux._apply_user_default_headers(None, provider="vertex", base_url="https://aiplatform.googleapis.com/v1")
    assert vtx_legacy == {
        "X-Vertex-AI-LLM-Shared-Request-Type": "priority",
        "X-Shared-Proxy": "keep",
    }

    # _build_vertex_client propagates providers.vertex.default_headers into OpenAI(...).
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: cfg)
    captured = {}

    class _FakeOpenAI:
        def __init__(self, **kw):
            captured.update(kw)

    with (
        patch("agent.vertex_adapter.has_vertex_credentials", return_value=True),
        patch(
            "agent.vertex_adapter.get_vertex_config",
            return_value=("tok-123", "https://aiplatform.googleapis.com/v1/projects/p/locations/global/endpoints/openapi"),
        ),
        patch.object(openai, "OpenAI", _FakeOpenAI),
    ):
        client, final_model = aux._build_vertex_client("vertex", "google/gemini-4-hydrogen")
    assert client is not None
    assert final_model == "google/gemini-4-hydrogen"
    assert captured["default_headers"] == {"X-Vertex-AI-LLM-Shared-Request-Type": "priority"}


def test_providers_vertex_default_headers_produces_no_unknown_key_warning(caplog):
    from hermes_cli.config_providers import _PROVIDER_NORMALIZE_WARNED, _normalize_custom_provider_entry

    _PROVIDER_NORMALIZE_WARNED.clear()
    with caplog.at_level(logging.WARNING, logger="hermes_cli.config"):
        entry = _normalize_custom_provider_entry(
            {"default_headers": {"X-Vertex-AI-LLM-Shared-Request-Type": "priority"}},
            provider_key="vertex",
        )
    assert entry is None
    assert not any("unknown config keys" in r.getMessage() for r in caplog.records)


def test_openai_api_aux_translates_reasoning_effort_without_nested_reasoning():
    kwargs = aux._build_call_kwargs(
        provider="openai-api",
        model="gpt-6.2-sol",
        messages=[{"role": "user", "content": "compress"}],
        extra_body={"reasoning": {"enabled": True, "effort": "medium"}, "service_tier": "priority"},
        base_url="https://api.openai.com/v1",
        task="compression",
    )
    assert kwargs["reasoning_effort"] == "medium"
    assert kwargs["extra_body"] == {"service_tier": "priority"}
    assert "reasoning" not in kwargs["extra_body"]

    # Non-reasoning OpenAI chat models (gpt-4.1-mini) receive NO reasoning field at all.
    kwargs_41 = aux._build_call_kwargs(
        provider="openai-api",
        model="gpt-4.1-mini",
        messages=[{"role": "user", "content": "title"}],
        reasoning_config={"enabled": False},
        base_url="https://api.openai.com/v1",
        task="title_generation",
    )
    assert "reasoning_effort" not in kwargs_41
    assert "reasoning" not in (kwargs_41.get("extra_body") or {})


def test_reasoning_field_rejection_is_remembered_for_subsequent_aux_calls():
    reject_400 = "Error code: 400 - {'error': {'message': \"Unknown parameter: 'reasoning_effort'.\", 'type': 'invalid_request_error'}}"
    calls = []

    def fake_create(**kw):
        calls.append(dict(kw))
        if "reasoning_effort" in kw or "reasoning" in (kw.get("extra_body") or {}):
            raise RuntimeError(reject_400)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))])

    client = MagicMock(base_url="https://strict-relay.example/v1")
    client.chat.completions.create.side_effect = fake_create

    def invoke():
        with (
            patch(
                "agent.auxiliary_client._resolve_task_provider_model",
                return_value=("custom", "my-model", "https://strict-relay.example/v1", "sk-x", None),
            ),
            patch("agent.auxiliary_client._get_cached_client", return_value=(client, "my-model")),
            patch("agent.auxiliary_client._validate_llm_response", side_effect=lambda resp, _task, **_kw: resp),
            patch("agent.auxiliary_client._try_payment_fallback", return_value=None),
        ):
            return aux.call_llm(
                task="title_generation",
                messages=[{"role": "user", "content": "hi"}],
                reasoning_config={"enabled": False},
            )

    # First call pays one 400, strips reasoning_effort, succeeds on retry, and remembers the route.
    invoke()
    assert len(calls) == 2
    assert "reasoning_effort" in calls[0]
    assert "reasoning_effort" not in calls[1]

    # Second call omits reasoning_effort UP FRONT -> 1 single request, zero 400s!
    invoke()
    assert len(calls) == 3
    assert "reasoning_effort" not in calls[2]
    assert "reasoning" not in (calls[2].get("extra_body") or {})


def test_dual_field_reasoning_conflict_does_not_poison_route_memory():
    conflict_err = RuntimeError(
        'Error code: 400 - "reasoning_effort" and "reasoning.effort" are both provided with conflicting values'
    )
    aux.remember_reasoning_field_rejection(
        "custom", "https://conflict-relay.example/v1", {"model": "gpt-6.2-sol"}, conflict_err
    )
    assert not aux._reasoning_field_rejected_for_route(
        "custom", "https://conflict-relay.example/v1", "gpt-6.2-sol"
    )


def test_codex_completions_adapter_translates_top_level_reasoning_effort():
    fake_inner = MagicMock(base_url="https://api.openai.com/v1", api_key="sk-test")
    codex_aux = aux.CodexAuxiliaryClient(fake_inner, "gpt-6.2-sol")
    resp_kwargs, _model, _timeout = codex_aux.chat.completions._build_responses_kwargs(
        {
            "model": "gpt-6.2-sol",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "medium",
            "extra_body": {"service_tier": "priority"},
        }
    )
    assert resp_kwargs["reasoning"] == {"effort": "medium", "summary": "auto"}
    assert resp_kwargs["service_tier"] == "priority"


# ── Adversarial review regression tests (P0/P1/P2 fixes) ───────────────────────


def test_tool_call_accumulator_preserves_parallel_calls_reusing_placeholder_id_and_nonempty_sig():
    # Non-Vertex providers (vLLM/Ollama/SGLang) may emit distinct parallel calls at
    # index=0 and index=1 reusing id="call_0". They MUST NOT collapse into one slot.
    acc = _ToolCallAccumulator()
    acc.feed(_tc_delta(index=0, id="call_0", name="read_file", arguments='{"path": "a.py"}'))
    acc.feed(_tc_delta(index=1, id="call_0", name="write_file", arguments='{"path": "b.py"}'))
    mat = acc.materialize()
    assert len(mat) == 2
    names = [mat[k]["function"]["name"] for k in sorted(mat)]
    assert names == ["read_file", "write_file"]

    # Same tool name with closed args on slot 0 also splits when index=1 reuses id="call_0".
    acc2 = _ToolCallAccumulator()
    acc2.feed(_tc_delta(index=0, id="call_0", name="terminal", arguments='{"command": "pwd"}'))
    acc2.feed(_tc_delta(index=1, id="call_0", name="terminal", arguments='{"command": "ls"}'))
    mat2 = acc2.materialize()
    assert len(mat2) == 2
    assert [mat2[k]["function"]["arguments"] for k in sorted(mat2)] == ['{"command": "pwd"}', '{"command": "ls"}']

    # Empty string thought_signature on a later chunk MUST NOT clobber a non-empty signature.
    acc3 = _ToolCallAccumulator()
    acc3.feed(
        _tc_delta(
            index=1,
            id="call_vtx_sig",
            name="terminal",
            arguments='{"command": "echo ',
            extra_content={"google": {"thought_signature": "REAL_SIG"}},
        )
    )
    acc3.feed(
        _tc_delta(
            index=0,
            id="call_vtx_sig",
            name="terminal",
            arguments='ok"}',
            extra_content={"google": {"thought_signature": ""}},
        )
    )
    slot3 = next(iter(acc3.materialize().values()))
    assert slot3["extra_content"] == {"google": {"thought_signature": "REAL_SIG"}}


def test_bounded_chat_replay_strips_vertex_stream_function_call_arguments():
    from agent.prompt_cache_lifecycle.replay import bounded_chat_replay

    api_kwargs = {
        "model": "google/gemini-4-neon",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 4096,
        "stream": True,
        "extra_body": {
            "extra_body": {
                "google": {
                    "thinking_config": {"include_thoughts": True, "thinking_level": "high"},
                    "stream_function_call_arguments": True,
                }
            }
        },
    }
    replay = bounded_chat_replay(api_kwargs, "google/gemini-4-neon")
    assert "stream" not in replay
    google_block = replay["extra_body"]["extra_body"]["google"]
    assert "stream_function_call_arguments" not in google_block
    assert google_block["thinking_config"] == {"include_thoughts": True, "thinking_level": "high"}


def test_stale_stream_error_wrapping_peer_closed_classifies_as_timeout_not_overflow():
    err = StaleStreamError(
        "Provider stream stale for 240s: peer closed connection without sending complete message body",
        elapsed=240.0,
        threshold=240.0,
        stale_attempts=2,
    )
    # Even on a large non-reasoning session (where plain peer-closed disconnects would trigger
    # phantom context_overflow), StaleStreamError MUST always classify as timeout.
    classified = classify_api_error(
        err,
        provider="vertex",
        model="custom-non-reasoning-model",
        approx_tokens=180_000,
        context_length=200_000,
        num_messages=250,
    )
    assert classified.reason == FailoverReason.timeout


def test_stale_exhaustion_skips_auto_recover_when_no_fallback_available():
    budget = StaleAttemptBudget(max_attempts=2)
    budget.record_stale_attempt()
    budget.record_stale_attempt()
    retry = TurnRetryState(stale_budget=budget)
    autorecover_called = []

    agent = SimpleNamespace(
        log_prefix="",
        provider="vertex",
        model="google/gemini-4-neon",
        base_url="https://aiplatform.googleapis.com/v1/projects/p/locations/global/endpoints/openapi",
        _active_stale_budget=budget,
        _has_pending_fallback=lambda: False,
        _buffer_diagnostic_status=lambda *a, **kw: None,
        _try_activate_fallback=lambda **kw: False,
    )
    err = StaleStreamError("Provider stream stale for 240s", elapsed=240.0, threshold=240.0, stale_attempts=2)
    classified = classify_api_error(err, provider="vertex")

    with (
        patch(
            "agent.turn_recovery_autorecover.auto_recover_after_exhaustion",
            side_effect=lambda *a, **kw: (autorecover_called.append(True), {"action": "continue"})[1],
        ),
        patch("agent.turn_api_error.settle_delivered_partial", return_value=None),
        patch("agent.turn_api_error.max_retries_exhausted_result", return_value={"final_response": "exhausted"}),
    ):
        verdict = settle_unrecovered_error(
            agent,
            api_error=err,
            classified=classified,
            error_context={},
            status_code=None,
            error_msg=str(err),
            is_context_length_error=False,
            is_rate_limited=False,
            _is_zai_coding_overload=False,
            _retry=retry,
            retry_count=1,
            max_retries=3,
            compression_attempts=0,
            active_system_prompt="sys",
            api_messages=[{"role": "user", "content": "hi"}],
            messages=[{"role": "user", "content": "hi"}],
            conversation_history=[],
            api_call_count=1,
            approx_tokens=100,
            api_kwargs={"model": "google/gemini-4-neon"},
            current_turn_user_idx=0,
            _provider="vertex",
            _base=agent.base_url,
            _model="google/gemini-4-neon",
        )

    assert verdict.action == "return"
    assert autorecover_called == [], "exhausted StaleAttemptBudget must NOT enter auto_recover_after_exhaustion"


def test_stale_partial_tool_after_visible_text_returns_terminal_stop_stub(monkeypatch):
    agent = _fake_stream_agent(monkeypatch, stale_s=0.15, giveup=5, retries=2, max_stale=2)
    agent._consecutive_stale_streams = 1
    call = _StreamingCall(agent, {"model": "google/gemini-4-neon"}, None)
    call.result["partial_content"] = "Running the tool now..."
    call.result["partial_tool_names"] = ["terminal"]
    call.deltas_were_sent["yes"] = True
    err = StaleStreamError("Provider stream stale", elapsed=240.0, threshold=240.0, stale_attempts=1, partial_tool_in_flight=True)

    stub = call._partial_stream_stub(err)
    assert stub.choices[0].finish_reason == "stop"
    assert stub.choices[0].message.tool_calls is None
    assert getattr(stub, "_stale_tool_terminal", False) is True
    assert agent._consecutive_stale_streams == 1, "stale mid-tool-call must NOT clear the stale circuit breaker"


def test_normalize_usage_does_not_double_count_anthropic_cached_or_non_vertex_surplus():
    # Anthropic Messages shape: prompt_total excludes cache_read/cache_write, so total > prompt_total + output.
    # MUST NOT fold thinking_tokens into output_tokens.
    anth_usage = {
        "input_tokens": 10,
        "cache_read_input_tokens": 100,
        "cache_creation_input_tokens": 0,
        "output_tokens": 40,
        "total_tokens": 150,
        "output_tokens_details": {"thinking_tokens": 30},
    }
    cu_anth = normalize_usage(anth_usage, provider="anthropic", api_mode="anthropic_messages")
    assert cu_anth.output_tokens == 40
    assert cu_anth.cache_read_tokens == 100

    # Non-Vertex Chat Completions with unrelated total_tokens surplus MUST NOT double-count reasoning.
    surplus_usage = {
        "prompt_tokens": 100,
        "completion_tokens": 549,
        "total_tokens": 1200,
        "completion_tokens_details": {"reasoning_tokens": 504},
    }
    cu_oai = normalize_usage(surplus_usage, provider="openai", api_mode="chat_completions")
    assert cu_oai.output_tokens == 549
    cu_anon = normalize_usage(surplus_usage, provider="", api_mode="chat_completions")
    assert cu_anon.output_tokens == 549


def test_regional_vertex_headers_alias_case_insensitive_and_rotated_non_vertex_base(monkeypatch):
    cfg = {
        "model": {
            "default_headers": {
                "x-vertex-ai-llm-shared-request-type": "standard",
                "X-Shared": "base",
            }
        },
        "providers": {
            "google-vertex": {
                "default_headers": {"X-Vertex-AI-LLM-Shared-Request-Type": "priority"},
            }
        },
    }
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: cfg)

    # Regional Vertex host + alias lookup (providers.google-vertex) + case-insensitive override (no duplicate key).
    regional_headers = aux._apply_user_default_headers(
        None,
        provider="vertex",
        base_url="https://us-central1-aiplatform.googleapis.com/v1/projects/p/locations/us-central1/endpoints/openapi",
    )
    assert regional_headers == {
        "X-Shared": "base",
        "X-Vertex-AI-LLM-Shared-Request-Type": "priority",
    }

    # Rotated credential: stale provider="vertex" label with non-Vertex base_url MUST NOT leak Vertex headers.
    rotated_headers = aux._apply_user_default_headers(
        None,
        provider="vertex",
        base_url="https://api.openai.com/v1",
    )
    assert rotated_headers == {"X-Shared": "base"}


def test_openai_api_effort_only_extra_body_and_value_rejection_does_not_poison_route():
    # Effort-only extra_body.reasoning (without "enabled") must still translate to top-level reasoning_effort.
    kwargs = aux._build_call_kwargs(
        provider="openai-api",
        model="gpt-6.2-sol",
        messages=[{"role": "user", "content": "hi"}],
        extra_body={"reasoning": {"effort": "medium"}},
        base_url="https://api.openai.com/v1",
        task="compression",
    )
    assert kwargs["reasoning_effort"] == "medium"
    assert "reasoning" not in (kwargs.get("extra_body") or {})

    # Effort-value and thinking+tools rejections MUST NOT poison the route memory.
    for msg in (
        "Error code: 400 - {'error': {'code': 'unsupported_value', 'message': \"Invalid value: 'none'.\"}}",
        "Error code: 400 - function calling is not supported when thinking is enabled",
    ):
        aux.remember_reasoning_field_rejection(
            "custom", "https://value-test.example/v1", {"model": "o3-mini"}, RuntimeError(msg)
        )
    assert not aux._reasoning_field_rejected_for_route("custom", "https://value-test.example/v1", "o3-mini")
