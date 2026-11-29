"""Regression tests for Gemini wire-boundary leading-user normalization.

Native Gemini rejects a leading ``model/functionCall`` turn (including text+call
turns) with HTTP 400 ("Please ensure that function call turn comes immediately
after a user turn or after a function response turn."), while accepting a plain
assistant text prefill followed by a user turn.

Covers both native Google wire surfaces (``generateContent`` and stateless
``Interactions``): leading function-call normalization, plain assistant prefill
preservation, valid user-leading byte-identity, no-human preservation, parallel
calls/results with IDs/signatures/multimodal parts, text+call preamble order,
and idempotence.
"""

from __future__ import annotations

import copy
import importlib

import pytest

import providers
from plugins.model_providers.google.native_adapter import (
    _INTERRUPTED_RESPONSE_PLACEHOLDER,
    _PRIOR_CONTEXT_BOUNDARY_PLACEHOLDER,
    _SKIP_SIGNATURE,
    _build_gemini_contents,
    _ensure_leading_user_content,
    build_gemini_request,
)
from tests.fakes.providers.gemini_native import InvalidArgument, validate_generate_request

_SIG_A = "c3ludGhldGljLXNpZy1h"
_SIG_B = "c3ludGhldGljLXNpZy1i"
_SIG_TEXT = "c3ludGhldGljLXNpZy10ZXh0"
_PNG_DATA_URL = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)
_SUMMARY_AND_TASK = (
    "[CONTEXT COMPACTION SUMMARY]\nSynthetic compacted facts from prior work.\n\n"
    "[End of summary]\n\nACTUAL_TASK_MARKER: inspect widget state"
)
_LATEST_HUMAN = "LATEST_HUMAN_PROMPT_MARKER: summarize the widget result"


def _interactions_module():
    providers.get_provider_profile("gemini")
    return importlib.import_module("plugins.model_providers.google.interactions")


def _tool_call(call_id: str, name: str, args_json: str, sig: str) -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": args_json},
        "extra_content": {"google": {"thought_signature": sig}},
    }


def _affected_lineage(*, with_system: bool = False) -> list[dict]:
    rows: list[dict] = [{"role": "system", "content": "SYNTHETIC_SYSTEM_PROMPT"}] if with_system else []
    return rows + [
        {"role": "assistant", "content": "", "tool_calls": [_tool_call("fc_synth_1", "read_file", '{"path": "widget.txt"}', _SIG_A)]},
        {"role": "tool", "tool_call_id": "fc_synth_1", "name": "read_file", "content": '{"status": "ok", "secret_tool_payload": "TOOL_EVIDENCE_ALPHA"}'},
        {"role": "user", "content": _SUMMARY_AND_TASK},
        {"role": "assistant", "content": "Synthetic interim reply.", "extra_content": {"google": {"thought_signature": _SIG_TEXT}}},
        {"role": "user", "content": _LATEST_HUMAN},
    ]


def _parallel_affected_lineage(*, with_system: bool = False) -> list[dict]:
    rows: list[dict] = [{"role": "system", "content": "SYNTHETIC_SYSTEM_PROMPT"}] if with_system else []
    return rows + [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                _tool_call("fc_par_1", "read_file", '{"path": "a.txt"}', _SIG_A),
                _tool_call("fc_par_2", "vision_analyze", '{"path": "b.png"}', _SIG_B),
            ],
        },
        {"role": "tool", "tool_call_id": "fc_par_1", "name": "read_file", "content": '{"value": "PARALLEL_OUTPUT_ONE"}'},
        {
            "role": "tool",
            "tool_call_id": "fc_par_2",
            "name": "vision_analyze",
            "content": [{"type": "text", "text": "PARALLEL_OUTPUT_TWO"}, {"type": "image_url", "image_url": {"url": _PNG_DATA_URL}}],
        },
        {"role": "user", "content": _SUMMARY_AND_TASK},
        {"role": "assistant", "content": "Synthetic interim reply."},
        {"role": "user", "content": _LATEST_HUMAN},
    ]


def _valid_complete_history(*, with_system: bool = False) -> list[dict]:
    rows: list[dict] = [{"role": "system", "content": "SYNTHETIC_SYSTEM_PROMPT"}] if with_system else []
    return rows + [
        {"role": "user", "content": "INITIAL_USER_PROMPT"},
        {"role": "assistant", "content": "", "tool_calls": [_tool_call("fc_norm_1", "read_file", '{"path": "ok.txt"}', _SIG_A)]},
        {"role": "tool", "tool_call_id": "fc_norm_1", "name": "read_file", "content": '{"status": "ok"}'},
        {"role": "assistant", "content": "Done reading.", "extra_content": {"google": {"thought_signature": _SIG_TEXT}}},
        {"role": "user", "content": _LATEST_HUMAN},
    ]


def _assert_structural_only_marker(text: str) -> None:
    """Boundary marker is neutral structural context only — never fake human instruction or tool data."""
    assert text == _PRIOR_CONTEXT_BOUNDARY_PLACEHOLDER
    lowered = text.lower()
    for forbidden in (
        "tool_evidence_alpha", "parallel_output_one", "parallel_output_two",
        "actual_task_marker", "latest_human_prompt_marker",
        "please continue", "go ahead", "approved", "proceed",
    ):
        assert forbidden not in lowered


@pytest.mark.parametrize("with_system", [False, True], ids=["no-system", "with-system"])
def test_generate_content_normalizes_affected_lineage(with_system: bool) -> None:
    messages = _affected_lineage(with_system=with_system)
    snapshot = copy.deepcopy(messages)
    request = build_gemini_request(messages=messages, model="gemini-3.6-flash")

    assert messages == snapshot
    if with_system:
        assert request["systemInstruction"] == {"role": "system", "parts": [{"text": "SYNTHETIC_SYSTEM_PROMPT"}]}
    else:
        assert "systemInstruction" not in request
    validate_generate_request(request, "v1beta", "gemini-3.6-flash", {_SIG_A, _SIG_TEXT})

    contents = request["contents"]
    assert [c["role"] for c in contents] == ["user", "model", "user", "model", "user", "model", "user"]
    _assert_structural_only_marker(contents[0]["parts"][0]["text"])
    assert contents[1]["parts"] == [
        {"functionCall": {"name": "read_file", "args": {"path": "widget.txt"}, "id": "fc_synth_1"}, "thoughtSignature": _SIG_A}
    ]
    assert contents[2]["parts"] == [
        {"functionResponse": {"name": "read_file", "response": {"status": "ok", "secret_tool_payload": "TOOL_EVIDENCE_ALPHA"}, "id": "fc_synth_1"}}
    ]
    assert contents[3]["parts"] == [{"text": _INTERRUPTED_RESPONSE_PLACEHOLDER}]
    assert contents[4]["parts"] == [{"text": _SUMMARY_AND_TASK}]
    assert contents[5]["parts"] == [{"text": "Synthetic interim reply.", "thoughtSignature": _SIG_TEXT}]
    assert contents[6]["parts"] == [{"text": _LATEST_HUMAN}]


@pytest.mark.parametrize("with_system", [False, True], ids=["no-system", "with-system"])
def test_parallel_calls_and_matching_responses_on_both_surfaces(with_system: bool) -> None:
    messages = _parallel_affected_lineage(with_system=with_system)
    snapshot = copy.deepcopy(messages)

    gc_req = build_gemini_request(messages=messages, model="gemini-3.6-flash")
    assert messages == snapshot
    validate_generate_request(gc_req, "v1beta", "gemini-3.6-flash", {_SIG_A, _SIG_B})

    contents = gc_req["contents"]
    assert [c["role"] for c in contents] == ["user", "model", "user", "model", "user", "model", "user"]
    _assert_structural_only_marker(contents[0]["parts"][0]["text"])
    assert [(p["functionCall"]["id"], p["functionCall"]["name"], p["thoughtSignature"]) for p in contents[1]["parts"]] == [
        ("fc_par_1", "read_file", _SIG_A),
        ("fc_par_2", "vision_analyze", _SIG_B),
    ]
    assert [(p["functionResponse"]["id"], p["functionResponse"]["name"]) for p in contents[2]["parts"]] == [
        ("fc_par_1", "read_file"),
        ("fc_par_2", "vision_analyze"),
    ]
    assert contents[2]["parts"][0]["functionResponse"]["response"] == {"value": "PARALLEL_OUTPUT_ONE"}
    assert contents[2]["parts"][1]["functionResponse"]["response"] == {"output": "PARALLEL_OUTPUT_TWO"}
    assert contents[2]["parts"][1]["functionResponse"]["parts"][0]["inlineData"]["mimeType"] == "image/png"
    assert contents[-1]["parts"] == [{"text": _LATEST_HUMAN}]

    wire = _interactions_module()
    ix_req = wire.build_interactions_request(model="gemini-4-neon", messages=messages)
    assert messages == snapshot
    assert ix_req.get("system_instruction") == ("SYNTHETIC_SYSTEM_PROMPT" if with_system else None)
    steps = ix_req["input"]
    assert [s["type"] for s in steps] == [
        "user_input", "thought", "function_call", "thought", "function_call",
        "function_result", "function_result", "user_input", "model_output", "user_input",
    ]
    _assert_structural_only_marker(steps[0]["content"][0]["text"])
    assert steps[1:6] == [
        {"type": "thought", "signature": _SIG_A},
        {"type": "function_call", "id": "fc_par_1", "name": "read_file", "arguments": {"path": "a.txt"}},
        {"type": "thought", "signature": _SIG_B},
        {"type": "function_call", "id": "fc_par_2", "name": "vision_analyze", "arguments": {"path": "b.png"}},
        {"type": "function_result", "call_id": "fc_par_1", "result": {"value": "PARALLEL_OUTPUT_ONE"}, "name": "read_file"},
    ]
    assert steps[6]["call_id"] == "fc_par_2" and steps[6]["name"] == "vision_analyze"
    assert steps[7] == {"type": "user_input", "content": [{"type": "text", "text": _SUMMARY_AND_TASK}]}
    assert steps[9] == {"type": "user_input", "content": [{"type": "text", "text": _LATEST_HUMAN}]}


@pytest.mark.parametrize("with_system", [False, True], ids=["no-system", "with-system"])
def test_valid_complete_history_remains_byte_identical_on_both_surfaces(with_system: bool) -> None:
    messages = _valid_complete_history(with_system=with_system)
    snapshot = copy.deepcopy(messages)

    gc_req = build_gemini_request(messages=messages, model="gemini-3.6-flash")
    assert messages == snapshot
    validate_generate_request(gc_req, "v1beta", "gemini-3.6-flash", {_SIG_A, _SIG_TEXT})
    assert gc_req["contents"] == [
        {"role": "user", "parts": [{"text": "INITIAL_USER_PROMPT"}]},
        {"role": "model", "parts": [{"functionCall": {"name": "read_file", "args": {"path": "ok.txt"}, "id": "fc_norm_1"}, "thoughtSignature": _SIG_A}]},
        {"role": "user", "parts": [{"functionResponse": {"name": "read_file", "response": {"status": "ok"}, "id": "fc_norm_1"}}]},
        {"role": "model", "parts": [{"text": "Done reading.", "thoughtSignature": _SIG_TEXT}]},
        {"role": "user", "parts": [{"text": _LATEST_HUMAN}]},
    ]

    wire = _interactions_module()
    ix_req = wire.build_interactions_request(model="gemini-4-neon", messages=messages)
    assert ix_req["input"] == [
        {"type": "user_input", "content": [{"type": "text", "text": "INITIAL_USER_PROMPT"}]},
        {"type": "thought", "signature": _SIG_A},
        {"type": "function_call", "id": "fc_norm_1", "name": "read_file", "arguments": {"path": "ok.txt"}},
        {"type": "function_result", "call_id": "fc_norm_1", "result": {"status": "ok"}, "name": "read_file"},
        {"type": "thought", "signature": _SIG_TEXT},
        {"type": "model_output", "content": [{"type": "text", "text": "Done reading."}]},
        {"type": "user_input", "content": [{"type": "text", "text": _LATEST_HUMAN}]},
    ]


@pytest.mark.parametrize("surface", ["generate_content", "interactions"])
@pytest.mark.parametrize("signed", [False, True], ids=["unsigned-prefill", "signed-prefill"])
def test_plain_assistant_prefill_before_user_remains_byte_identical(surface: str, signed: bool) -> None:
    """Plain assistant prefill followed by a user turn is valid as-is and stays byte-identical."""
    prefill: dict = {"role": "assistant", "content": "Prior assistant summary."}
    if signed:
        prefill["extra_content"] = {"google": {"thought_signature": _SIG_TEXT}}
    messages = [{"role": "system", "content": "SYNTHETIC_SYSTEM_PROMPT"}, prefill, {"role": "user", "content": _LATEST_HUMAN}]
    snapshot = copy.deepcopy(messages)

    if surface == "generate_content":
        gc_req = build_gemini_request(messages=messages, model="gemini-3.6-flash")
        assert messages == snapshot
        validate_generate_request(gc_req, "v1beta", "gemini-3.6-flash", {_SIG_TEXT} if signed else set())
        expected_part = {"text": "Prior assistant summary.", **({"thoughtSignature": _SIG_TEXT} if signed else {})}
        assert gc_req["contents"] == [{"role": "model", "parts": [expected_part]}, {"role": "user", "parts": [{"text": _LATEST_HUMAN}]}]
    else:
        wire = _interactions_module()
        ix_req = wire.build_interactions_request(model="gemini-4-neon", messages=messages)
        assert messages == snapshot
        assert ix_req["input"] == [
            *([{"type": "thought", "signature": _SIG_TEXT}] if signed else []),
            {"type": "model_output", "content": [{"type": "text", "text": "Prior assistant summary."}]},
            {"type": "user_input", "content": [{"type": "text", "text": _LATEST_HUMAN}]},
        ]


@pytest.mark.parametrize("surface", ["generate_content", "interactions"])
def test_plain_assistant_prefill_ahead_of_later_tool_loop_remains_byte_identical(surface: str) -> None:
    """Pure prefill -> user -> assistant(tool_calls) -> tool -> user has no leading functionCall."""
    messages = [{"role": "assistant", "content": "Ready to help."}, *_valid_complete_history(with_system=False)]
    if surface == "generate_content":
        gc_req = build_gemini_request(messages=messages, model="gemini-3.6-flash")
        validate_generate_request(gc_req, "v1beta", "gemini-3.6-flash", {_SIG_A, _SIG_TEXT})
        assert gc_req["contents"][:2] == [
            {"role": "model", "parts": [{"text": "Ready to help."}]},
            {"role": "user", "parts": [{"text": "INITIAL_USER_PROMPT"}]},
        ]
    else:
        wire = _interactions_module()
        ix_req = wire.build_interactions_request(model="gemini-4-neon", messages=messages)
        assert ix_req["input"][:2] == [
            {"type": "model_output", "content": [{"type": "text", "text": "Ready to help."}]},
            {"type": "user_input", "content": [{"type": "text", "text": "INITIAL_USER_PROMPT"}]},
        ]


def test_no_human_fragment_does_not_fabricate_user_turn() -> None:
    """Fragments with zero real user turns (only functionCall/functionResponse) stay untouched."""
    messages = _affected_lineage(with_system=False)[:2]
    snapshot = copy.deepcopy(messages)

    gc_req = build_gemini_request(messages=messages, model="gemini-3.6-flash")
    assert messages == snapshot
    assert [c["role"] for c in gc_req["contents"]] == ["model", "user"]
    assert "functionCall" in gc_req["contents"][0]["parts"][0]
    assert "functionResponse" in gc_req["contents"][1]["parts"][0]

    wire = _interactions_module()
    ix_req = wire.build_interactions_request(model="gemini-4-neon", messages=messages)
    assert [s["type"] for s in ix_req["input"]] == ["thought", "function_call", "function_result"]


@pytest.mark.parametrize("shape", ["single-turn", "adjacent-merged"], ids=["single-text-plus-call", "adjacent-text-then-call"])
def test_leading_text_and_tool_call_shape_normalized_preserving_order_and_signatures(shape: str) -> None:
    """Leading assistant text + functionCall (same turn or adjacent merged turn) gets the neutral
    boundary on both surfaces while keeping preamble order and thought signatures intact."""
    messages = _affected_lineage(with_system=True)
    if shape == "single-turn":
        messages[1]["content"] = "SYNTHETIC_MODEL_PREAMBLE"
        messages[1]["extra_content"] = {"google": {"thought_signature": _SIG_TEXT}}
    else:
        messages.insert(1, {"role": "assistant", "content": "SYNTHETIC_MODEL_PREAMBLE"})
    snapshot = copy.deepcopy(messages)

    gc_req = build_gemini_request(messages=messages, model="gemini-3.6-flash")
    assert messages == snapshot
    validate_generate_request(gc_req, "v1beta", "gemini-3.6-flash", {_SIG_A, _SIG_TEXT})
    assert gc_req["contents"][0] == {"role": "user", "parts": [{"text": _PRIOR_CONTEXT_BOUNDARY_PLACEHOLDER}]}
    assert gc_req["contents"][1]["parts"] == [
        {"text": "SYNTHETIC_MODEL_PREAMBLE"},
        {"functionCall": {"name": "read_file", "args": {"path": "widget.txt"}, "id": "fc_synth_1"}, "thoughtSignature": _SIG_A},
    ]

    wire = _interactions_module()
    steps = wire.build_interactions_request(model="gemini-4-neon", messages=messages)["input"]
    expected_prefix = [
        {"type": "user_input", "content": [{"type": "text", "text": _PRIOR_CONTEXT_BOUNDARY_PLACEHOLDER}]},
        *([{"type": "thought", "signature": _SIG_TEXT}] if shape == "single-turn" else []),
        {"type": "model_output", "content": [{"type": "text", "text": "SYNTHETIC_MODEL_PREAMBLE"}]},
        {"type": "thought", "signature": _SIG_A},
        {"type": "function_call", "id": "fc_synth_1", "name": "read_file", "arguments": {"path": "widget.txt"}},
    ]
    assert steps[: len(expected_prefix)] == expected_prefix


def test_interactions_unsigned_text_plus_call_preserves_skip_signature_and_preamble() -> None:
    """Leading text+call without message signature preserves skip-thought ahead of preamble."""
    messages = _affected_lineage(with_system=False)
    messages[0]["content"] = "UNSIGNED_PREAMBLE"
    steps = _interactions_module().build_interactions_request(model="gemini-4-neon", messages=messages)["input"]
    assert steps[:5] == [
        {"type": "user_input", "content": [{"type": "text", "text": _PRIOR_CONTEXT_BOUNDARY_PLACEHOLDER}]},
        {"type": "thought", "signature": _SKIP_SIGNATURE},
        {"type": "model_output", "content": [{"type": "text", "text": "UNSIGNED_PREAMBLE"}]},
        {"type": "thought", "signature": _SIG_A},
        {"type": "function_call", "id": "fc_synth_1", "name": "read_file", "arguments": {"path": "widget.txt"}},
    ]


def test_normalization_is_idempotent_on_both_surfaces() -> None:
    messages = _affected_lineage(with_system=True)
    req1 = build_gemini_request(messages=messages, model="gemini-3.6-flash")
    assert build_gemini_request(messages=messages, model="gemini-3.6-flash") == req1

    already_prefixed = [messages[0], {"role": "user", "content": _PRIOR_CONTEXT_BOUNDARY_PLACEHOLDER}, *messages[1:]]
    assert build_gemini_request(messages=already_prefixed, model="gemini-3.6-flash") == req1

    contents, _ = _build_gemini_contents(messages, include_tool_call_ids=True, is_gemini3=True)
    assert _ensure_leading_user_content(contents) == contents

    wire = _interactions_module()
    ix1 = wire.build_interactions_request(model="gemini-4-neon", messages=messages)
    assert wire.build_interactions_request(model="gemini-4-neon", messages=already_prefixed) == ix1
    steps, _ = wire.build_input_steps(messages)
    assert wire._ensure_leading_user_step(steps) == steps


def test_gemini_fake_rejects_leading_function_call_but_accepts_plain_prefill() -> None:
    """Keep the fake aligned with Gemini's wire grammar."""
    bad = {
        "contents": [
            {"role": "model", "parts": [{"functionCall": {"name": "read_file", "args": {}, "id": "fc_1"}, "thoughtSignature": _SIG_A}]},
            {"role": "user", "parts": [{"functionResponse": {"name": "read_file", "response": {"ok": True}, "id": "fc_1"}}]},
            {"role": "model", "parts": [{"text": _INTERRUPTED_RESPONSE_PLACEHOLDER}]},
            {"role": "user", "parts": [{"text": _LATEST_HUMAN}]},
        ]
    }
    with pytest.raises(InvalidArgument, match="function call turn comes immediately after a user turn"):
        validate_generate_request(bad, "v1beta", "gemini-3.6-flash", {_SIG_A})

    prefill_ok = {"contents": [{"role": "model", "parts": [{"text": "Plain assistant prefill."}]}, {"role": "user", "parts": [{"text": _LATEST_HUMAN}]}]}
    validate_generate_request(prefill_ok, "v1beta", "gemini-3.6-flash", set())
