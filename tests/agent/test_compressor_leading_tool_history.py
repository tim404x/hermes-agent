"""Core compaction stays user-leading without the bundled Google plugin (#121880).

After head protection decays, a signed tool round immediately before a user turn must
reach the summarizer intact. If an assistant reply follows the round, a standalone
user summary can lead and the signed round must survive in the retained tail instead.
"""

from __future__ import annotations

import copy
import importlib
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

import providers
from agent.compaction.context_compressor import ContextCompressor, SUMMARY_PREFIX
from tools.schema_sanitizer import sanitize_tool_schemas

_LEAD_SIG = "c3ludGhldGljLWxlYWQtc2ln"
_REPO_ROOT = Path(__file__).resolve().parents[2]


def _tool_pair(call_id: str, payload: str, *, arg_pad: str = "", sig: str | None = None) -> list[dict]:
    tc: dict = {
        "id": call_id,
        "type": "function",
        "function": {
            "name": "read_file",
            "arguments": f'{{"id": "{call_id}", "note": "{arg_pad}"}}' if arg_pad else f'{{"id": "{call_id}"}}',
        },
    }
    if sig:
        tc["extra_content"] = {"google": {"thought_signature": sig}}
    return [
        {"role": "assistant", "content": None, "tool_calls": [tc]},
        {"role": "tool", "tool_call_id": call_id, "name": "read_file", "content": payload},
    ]


@pytest.mark.parametrize(
    ("with_system", "with_reply"),
    [
        pytest.param(False, False, id="no-system"),
        pytest.param(True, False, id="with-system"),
        pytest.param(False, True, id="no-system-retained"),
        pytest.param(True, True, id="with-system-retained"),
    ],
)
def test_base_compressor_preserves_leading_tool_history_and_signatures(
    with_system: bool, with_reply: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Account for the complete signed pair exactly once, without mutating the transcript."""
    monkeypatch.setitem(sys.modules, "plugins.model_providers.google", None)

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
    if with_reply:
        messages.append({"role": "assistant", "content": "Tool result ready."})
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
    ) as generate_summary:
        compressed = compressor.compress(messages, current_tokens=90_000)

    generate_summary.assert_called_once()
    window = generate_summary.call_args.args[0]
    assert messages == original_snapshot
    if with_system:
        assert compressed[0]["role"] == "system" and "SYNTHETIC_SYSTEM" in compressed[0]["content"]
    else:
        assert all(m.get("role") != "system" for m in compressed)

    non_system = [m for m in compressed if m.get("role") != "system"]
    if with_reply:
        assert [m["role"] for m in non_system[:-3]] == ["user", "assistant", "tool", "assistant"]
        assert non_system[3]["content"] == "Tool result ready."
        call, result = non_system[1:3]
    else:
        assert len(non_system) == 3  # summary merged into the first kept user turn
        call, result = window[-2:]
    history = [*window, *non_system]
    expected_ids = [f"old_{idx}" for idx in range(5)] + ["lead_tc"]
    assert [tc["id"] for m in history for tc in m.get("tool_calls", [])] == expected_ids
    assert [m["tool_call_id"] for m in history if m["role"] == "tool"] == expected_ids
    assert call["role"] == "assistant"
    lead_call = call["tool_calls"][0]
    assert lead_call["id"] == "lead_tc"
    assert lead_call["function"]["name"] == "read_file"
    assert lead_call["extra_content"] == {"google": {"thought_signature": _LEAD_SIG}}
    assert result["role"] == "tool" and result["tool_call_id"] == "lead_tc"
    assert result["content"] == "LEADING_TOOL_EVIDENCE"
    assert "Compacted summary covering prior tool work." in non_system[0]["content"]
    assert [m["role"] for m in non_system[-3:]] == ["user", "assistant", "user"]
    assert "ACTUAL_TASK_MARKER: follow up on result" in non_system[-3]["content"]
    assert non_system[-2]["content"] == "Working on the follow-up."
    assert non_system[-1]["content"] == "LATEST_HUMAN_REQUEST: ship final answer"


def test_core_paths_work_without_bundled_google_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bundled ``plugins/model-providers/google`` stays removed from core, while Vertex and
    core schema sanitization continue to function with the bundled module blocked."""
    assert not (_REPO_ROOT / "plugins" / "model-providers" / "google").exists()
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("plugins.model_providers.google.native_adapter")
    monkeypatch.setitem(sys.modules, "plugins.model_providers.google", None)
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("plugins.model_providers.google")

    vertex = providers.get_provider_profile("vertex")
    assert vertex is not None
    assert vertex.api_mode == "chat_completions"
    assert vertex.build_extra_body(
        model="google/gemini-4-neon",
        reasoning_config={"enabled": True, "effort": "high"},
    ) == {"extra_body": {"google": {"thinking_config": {"include_thoughts": True, "thinking_level": "high"}}}}

    sanitized = sanitize_tool_schemas(
        [
            {
                "type": "function",
                "function": {
                    "name": "sample",
                    "parameters": {
                        "type": "object",
                        "properties": {"until": {"type": ["string", "integer"]}},
                    },
                },
            }
        ]
    )
    assert sanitized[0]["function"]["parameters"]["properties"]["until"]["anyOf"] == [
        {"type": "string"},
        {"type": "integer"},
    ]
