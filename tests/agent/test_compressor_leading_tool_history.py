"""Core regression: unmodified ContextCompressor preserves leading tool history without bundled Google plugin.

When head protection has decayed on re-compaction, the shared compressor can retain a
leading tool group ahead of the merged summary/task user turn:
  [optional system, assistant(tool_calls), tool(result), user(summary + task), assistant, user]

The shared compressor stays provider-neutral and never drops, summarizes away, or relocates
tool history or thought signatures, and core helpers (ContextCompressor, Vertex profile,
schema_sanitizer) must operate cleanly after upstream 009e20cfc1d moved the bundled
``plugins/model-providers/google`` package out of core into the official external plugin.
"""

from __future__ import annotations

import copy
import importlib
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

import providers
from agent.context_compressor import ContextCompressor, SUMMARY_PREFIX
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


@pytest.mark.parametrize("with_system", [False, True], ids=["no-system", "with-system"])
def test_base_compressor_preserves_leading_tool_history_and_signatures(
    with_system: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real unmodified ContextCompressor preserves leading tool history, signatures, and
    chronological evidence on re-compaction without mutating inputs or requiring the removed
    bundled ``plugins.model_providers.google`` package."""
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
    if with_system:
        assert compressed[0]["role"] == "system" and "SYNTHETIC_SYSTEM" in compressed[0]["content"]
    else:
        assert all(m.get("role") != "system" for m in compressed)

    non_system = [m for m in compressed if m.get("role") != "system"]
    # Confirm the real base compressor retains the leading tool group and signature intact.
    assert non_system[0]["role"] == "assistant" and non_system[0].get("tool_calls")
    lead_call = non_system[0]["tool_calls"][0]
    assert lead_call["id"] == "lead_tc"
    assert lead_call["function"]["name"] == "read_file"
    assert lead_call["extra_content"] == {"google": {"thought_signature": _LEAD_SIG}}
    assert non_system[1]["role"] == "tool"
    assert non_system[1]["tool_call_id"] == "lead_tc"
    assert non_system[1]["content"] == "LEADING_TOOL_EVIDENCE"
    assert non_system[2]["role"] == "user"
    assert "Compacted summary covering prior tool work." in non_system[2]["content"]
    assert "ACTUAL_TASK_MARKER: follow up on result" in non_system[2]["content"]
    assert non_system[3]["role"] == "assistant"
    assert non_system[3]["content"] == "Working on the follow-up."
    assert non_system[4]["role"] == "user"
    assert non_system[4]["content"] == "LATEST_HUMAN_REQUEST: ship final answer"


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
