"""A rejected Gemini signature must not strand a tool result or poison the next replay."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent.error_classifier import classify_api_error
from agent.reasoning_carriers import shape_wire_carriers
from agent.turn_recovery import _recover_format_errors, _repair_gemini_thought_signatures
from agent.turn_retry_state import TurnRetryState

SENTINEL = "skip_thought_signature_validator"
NATIVE = "hermes.native_assistant"


@pytest.fixture
def vertex():
    return SimpleNamespace(model="google/gemini-4-neon", provider="vertex", api_mode="chat_completions",
                           base_url="https://aiplatform.googleapis.com/v1", log_prefix="", _vprint=Mock())


def recover(agent, retry, messages, wire):
    from httpx import Request, Response
    from openai import BadRequestError

    error = BadRequestError("Invalid thought signature.", response=Response(400, request=Request("POST", agent.base_url)),
                            body=[{"error": {"code": 400, "message": "Invalid thought signature."}}])
    classified = classify_api_error(error, provider=agent.provider, model=agent.model)
    return _recover_format_errors(agent, error, classified, retry, messages, wire)


@pytest.mark.parametrize("completed", [False, True], ids=["active-tool-turn", "completed-turn"])
@pytest.mark.parametrize("slot", ["google", "flat", "function"])
def test_repairs_tool_replay_without_changing_arguments_or_unsigned_siblings(vertex, slot, completed, caplog):
    def history(sig):
        call = {"id": "a", "type": "function", "function": {"name": "read", "arguments": '{"path":"a"}'}}
        if slot == "google":
            call["extra_content"] = {"google": {"thought_signature": sig, "other": 1}}
        elif slot == "flat":
            call["extra_content"] = {"thought_signature": sig, "other": 1}
        else:
            call["function"]["thought_signature"] = sig
        sibling = {"id": "b", "type": "function", "function": {"name": "time", "arguments": "{}"}}
        turn = [{"role": "user", "content": "check both"}, {"role": "assistant", "tool_calls": [call, sibling]},
                {"role": "tool", "tool_call_id": "a", "content": "ok"},
                {"role": "tool", "tool_call_id": "b", "content": "noon"}]
        if completed:
            turn += [{"role": "assistant", "content": "done"}, {"role": "user", "content": "next"}]
        return turn

    messages, wire, retry = history("stale-opaque"), history("stale-opaque"), TurnRetryState()
    assert recover(vertex, retry, messages, wire)
    assert messages == wire == history(SENTINEL)
    assert "retrying same route" in caplog.text and "stale-opaque" not in caplog.text
    # Even if another rejected signature comes in, this repair is one-shot.
    assert not recover(vertex, retry, history("another"), history("another"))


def test_repaired_text_carrier_is_not_rehydrated_on_the_next_turn(vertex):
    messages = [{"role": "assistant", "content": "hello", "reasoning_details": [
        {"type": NATIVE, "extra_content": {"google": {"thought_signature": "stale"}}}]}]
    wire = shape_wire_carriers(messages, model=vertex.model, base_url=vertex.base_url)
    assert wire[0]["extra_content"]["google"]["thought_signature"] == "stale"
    assert recover(vertex, TurnRetryState(), messages, wire)
    assert messages == wire == [{"role": "assistant", "content": "hello"}]
    assert shape_wire_carriers(messages, model=vertex.model, base_url=vertex.base_url) == wire


def test_text_signature_strip_preserves_other_provider_data():
    foreign = {"type": "reasoning.text", "text": "visible"}
    other = {"role": "tool", "content": "result", "extra_content": {"thought_signature": "not replay metadata"}}
    messages = [{"role": "assistant", "extra_content": {"thought_signature": "stale", "x": 1},
                 "reasoning_details": [foreign, {"type": NATIVE, "extra_content": {
                     "google": {"thought_signature": "stale", "x": 2}}},
                     {"type": NATIVE, "extra_content": {"thought_signature": "stale"}, "other": "keep"}]},
                deepcopy(other)]
    assert _repair_gemini_thought_signatures(messages) == 3
    assert messages == [{"role": "assistant", "extra_content": {"x": 1}, "reasoning_details": [
        foreign, {"type": NATIVE, "extra_content": {"google": {"x": 2}}}, {"type": NATIVE, "other": "keep"}]}, other]


def test_nothing_to_repair_does_not_retry_or_drop_foreign_reasoning(vertex):
    messages = [{"role": "assistant", "tool_calls": [{"extra_content": {"google": {"thought_signature": SENTINEL}}}],
                 "reasoning_details": [{"type": "reasoning.text", "text": "keep"}]}]
    before, wire = deepcopy(messages), deepcopy(messages)
    assert not recover(vertex, TurnRetryState(), messages, wire)
    assert messages == wire == before
    vertex._vprint.assert_not_called()
