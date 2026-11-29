"""End-to-end regression: unmodified ContextCompressor output through native Gemini wire encoding.

When head protection has decayed on re-compaction, the shared compressor can retain a
leading tool group ahead of the merged summary/task user turn:
  [optional system, assistant(tool_calls), tool(result), user(summary + task), assistant, user]

The shared compressor stays provider-neutral and never drops, summarizes away, or relocates
tool history for Gemini's role grammar. Instead, the native Google wire encoders normalize
only the outgoing wire copy while keeping inputs unchanged and chronological evidence intact.
"""

from __future__ import annotations

import copy
import importlib
from unittest.mock import patch

import pytest

import providers
from agent.context_compressor import ContextCompressor, SUMMARY_PREFIX
from plugins.model_providers.google.native_adapter import (
    _INTERRUPTED_RESPONSE_PLACEHOLDER,
    _PRIOR_CONTEXT_BOUNDARY_PLACEHOLDER,
    build_gemini_request,
)
from tests.fakes.providers.gemini_native import validate_generate_request

_LEAD_SIG = "c3ludGhldGljLWxlYWQtc2ln"


def _tool_pair(call_id: str, payload: str, *, arg_pad: str = "", sig: str | None = None) -> list[dict]:
    tc: dict = {
        "id": call_id,
        "type": "function",
        "function": {"name": "read_file", "arguments": f'{{"id": "{call_id}", "note": "{arg_pad}"}}' if arg_pad else f'{{"id": "{call_id}"}}'},
    }
    if sig:
        tc["extra_content"] = {"google": {"thought_signature": sig}}
    return [
        {"role": "assistant", "content": None, "tool_calls": [tc]},
        {"role": "tool", "tool_call_id": call_id, "name": "read_file", "content": payload},
    ]


@pytest.mark.parametrize("with_system", [False, True], ids=["no-system", "with-system"])
def test_base_compressor_leading_tool_output_normalizes_at_gemini_wire_boundary(with_system: bool) -> None:
    """Real unmodified ContextCompressor output with leading tool history encodes cleanly on
    native Gemini (generateContent + Interactions) without mutating inputs or losing evidence."""
    compressor = ContextCompressor(
        model="test/model",
        threshold_percent=0.50,
        protect_first_n=3,
        protect_last_n=3,
        quiet_mode=True,
        config_context_length=100_000,
    )
    compressor.tail_token_budget = 60
    compressor.compression_count = 1  # decayed head protection on re-compaction

    messages: list[dict] = [{"role": "system", "content": "SYNTHETIC_SYSTEM"}] if with_system else []
    messages.extend(
        [
            {"role": "user", "content": "earlier task " + "e" * 300},
            {"role": "assistant", "content": "earlier answer " + "a" * 300},
        ]
    )
    for idx in range(5):
        messages.extend(_tool_pair(f"old_{idx}", f"OLD_PAYLOAD_{idx} " + "p" * 240, arg_pad="q" * 800))
    messages.extend(_tool_pair("lead_tc", "LEADING_TOOL_EVIDENCE", sig=_LEAD_SIG))
    messages.extend(
        [
            {"role": "user", "content": "ACTUAL_TASK_MARKER: follow up on result"},
            {"role": "assistant", "content": "Working on the follow-up."},
            {"role": "user", "content": "LATEST_HUMAN_REQUEST: ship final answer"},
        ]
    )
    original_snapshot = copy.deepcopy(messages)

    with patch.object(
        compressor,
        "_generate_summary",
        return_value=f"{SUMMARY_PREFIX}\nCompacted summary covering prior tool work.",
    ):
        compressed = compressor.compress(messages, current_tokens=90_000)

    assert messages == original_snapshot
    non_system = [m for m in compressed if m.get("role") != "system"]
    # Confirm the real base compressor actually produced the leading-tool compacted shape.
    assert non_system[0]["role"] == "assistant" and non_system[0].get("tool_calls")
    assert non_system[1]["role"] == "tool" and non_system[1]["tool_call_id"] == "lead_tc"

    compressed_snapshot = copy.deepcopy(compressed)
    req = build_gemini_request(messages=compressed, model="gemini-3.6-flash")
    assert compressed == compressed_snapshot
    if with_system:
        assert compressed[0]["role"] == "system" and "SYNTHETIC_SYSTEM" in compressed[0]["content"]
        assert req["systemInstruction"] == {"role": "system", "parts": [{"text": compressed[0]["content"]}]}
    else:
        assert "systemInstruction" not in req

    validate_generate_request(req, "v1beta", "gemini-3.6-flash", {_LEAD_SIG})
    contents = req["contents"]
    assert [c["role"] for c in contents] == ["user", "model", "user", "model", "user", "model", "user"]
    # Structural-only wire prefix (no tool evidence or fake human instruction).
    assert contents[0] == {"role": "user", "parts": [{"text": _PRIOR_CONTEXT_BOUNDARY_PLACEHOLDER}]}
    # Chronological evidence preserved: leading call + signature -> tool result -> summary/task -> reply -> current user.
    assert contents[1]["parts"] == [
        {"functionCall": {"name": "read_file", "args": {"id": "lead_tc"}, "id": "lead_tc"}, "thoughtSignature": _LEAD_SIG}
    ]
    assert contents[2]["parts"] == [
        {"functionResponse": {"name": "read_file", "response": {"output": "LEADING_TOOL_EVIDENCE"}, "id": "lead_tc"}}
    ]
    assert contents[3]["parts"] == [{"text": _INTERRUPTED_RESPONSE_PLACEHOLDER}]
    assert "Compacted summary covering prior tool work." in contents[4]["parts"][0]["text"]
    assert "ACTUAL_TASK_MARKER: follow up on result" in contents[4]["parts"][0]["text"]
    assert contents[5]["parts"] == [{"text": "Working on the follow-up."}]
    assert contents[6]["parts"] == [{"text": "LATEST_HUMAN_REQUEST: ship final answer"}]

    # Stateless Interactions surface preserves the same chronological sequence without mutating inputs.
    providers.get_provider_profile("gemini")
    wire = importlib.import_module("plugins.model_providers.google.interactions")
    ix_req = wire.build_interactions_request(model="gemini-4-neon", messages=compressed)
    assert compressed == compressed_snapshot
    steps = ix_req["input"]
    assert [s["type"] for s in steps] == [
        "user_input",
        "thought",
        "function_call",
        "function_result",
        "user_input",
        "model_output",
        "user_input",
    ]
    assert steps[0] == {"type": "user_input", "content": [{"type": "text", "text": _PRIOR_CONTEXT_BOUNDARY_PLACEHOLDER}]}
    assert steps[1] == {"type": "thought", "signature": _LEAD_SIG}
    assert steps[2] == {"type": "function_call", "id": "lead_tc", "name": "read_file", "arguments": {"id": "lead_tc"}}
    assert steps[3] == {"type": "function_result", "call_id": "lead_tc", "result": "LEADING_TOOL_EVIDENCE", "name": "read_file"}
    assert "ACTUAL_TASK_MARKER: follow up on result" in steps[4]["content"][0]["text"]
    assert steps[6] == {"type": "user_input", "content": [{"type": "text", "text": "LATEST_HUMAN_REQUEST: ship final answer"}]}
