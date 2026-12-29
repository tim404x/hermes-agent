"""Wave 3 compression verification tests:

1. ``auxiliary.compression`` with ``provider='vertex'``, ``model='google/gemini-4-hydrogen'``,
   and ``reasoning_effort='medium'`` sends ``thinking_level='medium'`` on Vertex's OpenAI-compat
   wire (``extra_body.extra_body.google.thinking_config.thinking_level == 'medium'``) with no
   conflicting top-level ``reasoning_effort`` or stray ``extra_body.reasoning``.
2. ``ContextCompressor`` with ``threshold_percent=0.6`` and ``threshold_tokens_cap=300_000`` on
   ``google/gemini-4-neon`` (1M context) yields effective ``threshold_tokens == 300_000`` and
   starts prepared compaction at 75% (``225_000`` tokens) rather than below 75%.
"""
from __future__ import annotations

import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from agent import auxiliary_client as aux
from agent.compaction.modes import prepared as pc
from agent.compaction.context_compressor import ContextCompressor
from agent.compaction.modes.prepared import PreparedCompaction


VERTEX_BASE_URL = "https://aiplatform.googleapis.com/v1beta1/projects/test-proj/locations/global/endpoints/openapi"


def _write_vertex_compression_config(home) -> None:
    (home / "config.yaml").write_text(
        "auxiliary:\n"
        "  compression:\n"
        "    provider: vertex\n"
        "    model: google/gemini-4-hydrogen\n"
        "    reasoning_effort: medium\n",
        encoding="utf-8",
    )


def test_auxiliary_compression_vertex_hydrogen_medium_reaches_build_call_kwargs(tmp_path, monkeypatch):
    """_get_task_extra_body -> _build_call_kwargs -> VertexProfile.build_extra_body shape."""
    home = tmp_path / "home"
    home.mkdir()
    _write_vertex_compression_config(home)
    monkeypatch.setenv("HERMES_HOME", str(home))

    task_extra = aux._get_task_extra_body("compression")
    assert task_extra == {"reasoning": {"enabled": True, "effort": "medium"}}

    kwargs = aux._build_call_kwargs(
        provider="vertex",
        model="google/gemini-4-hydrogen",
        messages=[{"role": "user", "content": "summarize"}],
        extra_body=task_extra,
        base_url=VERTEX_BASE_URL,
        task="compression",
    )
    assert "reasoning_effort" not in kwargs
    assert "reasoning" not in kwargs.get("extra_body", {})
    thinking_cfg = kwargs["extra_body"]["extra_body"]["google"]["thinking_config"]
    assert thinking_cfg == {"include_thoughts": True, "thinking_level": "medium"}


def test_context_compressor_call_summary_llm_sends_vertex_medium_thinking_level(tmp_path, monkeypatch):
    """End-to-end ContextCompressor._call_summary_llm -> call_llm wire payload check."""
    home = tmp_path / "home"
    home.mkdir()
    _write_vertex_compression_config(home)
    monkeypatch.setenv("HERMES_HOME", str(home))

    captured: list[dict] = []

    class _FakeCompletions:
        def create(self, **kwargs):
            captured.append(dict(kwargs))
            msg = SimpleNamespace(content="Structured handoff summary.", reasoning_content=None, reasoning=None)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=msg, finish_reason="stop")],
                usage=SimpleNamespace(prompt_tokens=100, completion_tokens=40, total_tokens=140),
                model="google/gemini-4-hydrogen",
            )

    fake_client = SimpleNamespace(
        base_url=VERTEX_BASE_URL,
        api_key="ya29.test-token",
        chat=SimpleNamespace(completions=_FakeCompletions()),
    )

    with (
        patch.object(aux, "_get_cached_client", return_value=(fake_client, "google/gemini-4-hydrogen")),
        patch("agent.compaction.context_compressor.get_model_context_length", return_value=1_000_000),
    ):
        cc = ContextCompressor(
            model="google/gemini-4-neon",
            provider="vertex",
            base_url=VERTEX_BASE_URL,
            api_key="ya29.test-token",
            api_mode="chat_completions",
            threshold_percent=0.6,
            threshold_tokens_cap=300_000,
            config_context_length=1_000_000,
            quiet_mode=True,
        )
        summary = cc._call_summary_llm(
            [{"role": "system", "content": "summarize"}, {"role": "user", "content": "turns"}],
            prompt_started_at=time.monotonic(),
        )

    assert summary == "Structured handoff summary."
    assert len(captured) == 1
    wire = captured[0]
    assert wire["model"] == "google/gemini-4-hydrogen"
    assert "reasoning_effort" not in wire
    assert "reasoning" not in wire.get("extra_body", {})
    assert wire["extra_body"]["extra_body"]["google"]["thinking_config"] == {
        "include_thoughts": True,
        "thinking_level": "medium",
    }


def test_gemini4_neon_1m_context_300k_cap_and_225k_prepared_compaction_trigger():
    """threshold=0.6 + threshold_tokens_cap=300_000 on 1M context -> 300k trigger, 225k (75%) prepare band."""
    with patch("agent.compaction.context_compressor.get_model_context_length", return_value=1_000_000):
        cc = ContextCompressor(
            model="google/gemini-4-neon",
            provider="vertex",
            base_url=VERTEX_BASE_URL,
            api_key="ya29.test-token",
            api_mode="chat_completions",
            threshold_percent=0.6,
            threshold_tokens_cap=300_000,
            config_context_length=1_000_000,
            quiet_mode=True,
        )

    assert cc.context_length == 1_000_000
    assert cc.threshold_tokens == 300_000

    # Also verify update_model preserves the 300k cap on 1M context.
    cc.update_model(
        "google/gemini-4-neon",
        1_000_000,
        base_url=VERTEX_BASE_URL,
        api_key="ya29.test-token",
        provider="vertex",
        api_mode="chat_completions",
    )
    assert cc.threshold_tokens == 300_000

    # Prepared compaction band starts at 75% of 300_000 = 225_000.
    assert pc.PREPARE_BAND_RATIO == 0.25
    assert int(cc.threshold_tokens * (1 - pc.PREPARE_BAND_RATIO)) == 225_000

    cc.prepared_compaction = PreparedCompaction()
    cc._session_id = "S-neon"
    cc._generate_summary = MagicMock(return_value=cc._with_summary_prefix("Prepared summary."))
    agent = SimpleNamespace(
        context_compressor=cc, compression_enabled=True, api_mode="chat_completions",
        platform=None, _delegate_depth=0, _persist_disabled=False,
        _native_compaction_rejected=False,
    )

    # Below 75% (224_999): blocked.
    cc.last_prompt_tokens = 224_999
    assert cc.prepared_compaction._blocked(agent, cc, "tool-batch") is True

    # Exactly at 75% (225_000): unblocked and eligible to prepare.
    cc.last_prompt_tokens = 225_000
    assert cc.prepared_compaction._blocked(agent, cc, "tool-batch") is False
