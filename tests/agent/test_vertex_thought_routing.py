"""Synthetic replay tests for Vertex OpenAI-compat Gemini thought routing.

Vertex's OpenAI-compatible endpoint emits Gemini thought summaries in two shapes:
- ``stream=True``: ``delta.content`` with ``delta.extra_content.google.thought == True``
  (no ``<think>`` tags), followed by public answer chunks and ``thought_signature``.
- ``stream=False``: ``<think>...</think>`` inline in ``message.content`` (and/or
  ``extra_content.google.thought == True``).

Every test uses distinct PUBLIC vs PRIVATE placeholders and real OpenAI SDK JSON
deserialization over a loopback HTTP server so pydantic ``model_extra`` behavior is
exercised authentically.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest
from openai import OpenAI

from agent.agent_runtime_helpers import extract_reasoning
from agent.auxiliary_client import _ChatStreamAccumulator, extract_content_or_reasoning
from agent.chat_completion_helpers import _StreamingCall, _assistant_content_for_storage, _stream_final_text
from agent.chat_completion_helpers_relay import RelayChatAccumulator
from agent.oneshot import run_oneshot
from agent.reasoning_carriers import (
    carrier_record, is_google_thought, split_google_thought_content, strip_google_thought_flag, thought_signature,
)
from agent.transports.chat_completions import ChatCompletionsTransport
from agent.turn_truncation import handle_content_policy_refusal
from agent.turn_retry_state import TurnRetryState
from gateway.config import Platform
from gateway.run_turn_persistence import GatewayTurnPersistenceMixin
from gateway.session import SessionSource
from run_agent import AIAgent


PRIVATE_MARKER = "PRIVATE_THOUGHT_7f3a9"
PRIVATE_HEADING = "**Reconfiguring Atlas Plan**"
PUBLIC_MARKER = "PUBLIC_ANSWER_4c8b2"
TOOL_SIG = "SIG_TOOL_OPAQUE_9911=="
TEXT_SIG = "SIG_TEXT_OPAQUE_4422=="


def _start_fake_server(turn_handler):
    """Run a loopback OpenAI-compat HTTP server backed by ``turn_handler(req_index, body)``."""
    requests: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            if not self.path.endswith("/chat/completions"):
                self.send_response(404)
                self.end_headers()
                return
            idx = len(requests)
            requests.append(body)
            mode, payload = turn_handler(idx, body)
            if mode == "sse":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for chunk in payload:
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
            else:
                raw = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, f"http://127.0.0.1:{server.server_port}/v1", requests


def _sse_chunk(delta: dict, finish_reason: str | None = None) -> dict:
    return {
        "id": "chatcmpl-vertex-test",
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": "google/gemini-4-neon",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }


def _non_stream_resp(message: dict, finish_reason: str = "stop") -> dict:
    return {
        "id": "chatcmpl-vertex-ns",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "google/gemini-4-neon",
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 12, "total_tokens": 22},
    }


def _make_agent(tmp_path, monkeypatch, base_url: str, *, streaming: bool = True, **kwargs) -> AIAgent:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / ".env").write_text("", encoding="utf-8")
    (tmp_path / "config.yaml").write_text("{}\n", encoding="utf-8")
    agent = AIAgent(
        api_key="vertex-test",
        base_url=base_url,
        provider="custom",
        model="google/gemini-4-neon",
        platform="telegram",
        quiet_mode=True,
        skip_memory=True,
        skip_context_files=True,
        enabled_toolsets=[],
        save_trajectories=False,
        **kwargs,
    )
    agent._disable_streaming = not streaming
    return agent


class _TelegramGatewayStub(GatewayTurnPersistenceMixin):
    """Minimal gateway runner stub to exercise Telegram's ``_hmwa_prepend_reasoning`` gate."""

    def __init__(self, *, show_reasoning: bool):
        self._show_reasoning = show_reasoning


def _telegram_prepend(monkeypatch, result: dict, response: str, *, show_reasoning: bool) -> str:
    monkeypatch.setattr(
        "gateway.run._load_gateway_config",
        lambda: {"display": {"show_reasoning": show_reasoning}},
    )
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="12345")
    return _TelegramGatewayStub(show_reasoning=show_reasoning)._hmwa_prepend_reasoning(
        result, response, source, False
    )


def test_vertex_profile_keeps_high_effort_and_include_thoughts():
    """Reasoning effort stays high and opt-in thoughts stay enabled in the Vertex request."""
    from providers import get_provider_profile

    profile = get_provider_profile("vertex")
    assert profile is not None
    api_kwargs = ChatCompletionsTransport().build_kwargs(
        model="google/gemini-4-neon",
        messages=[{"role": "user", "content": "hi"}],
        provider_profile=profile,
        provider_name="vertex",
        reasoning_config={"effort": "high"},
    )
    assert api_kwargs["extra_body"]["extra_body"]["google"]["thinking_config"] == {
        "include_thoughts": True,
        "thinking_level": "high",
    }


def test_streaming_vertex_thought_routes_to_reasoning_and_preserves_signature(tmp_path, monkeypatch):
    """Streamed ``extra_content.google.thought: true`` stays out of chat bubbles and keeps signature."""
    chunks = [
        _sse_chunk({
            "role": "assistant",
            "content": f"{PRIVATE_HEADING}\n\n{PRIVATE_MARKER} part 1.",
            "extra_content": {"google": {"thought": True}},
        }),
        _sse_chunk({
            "content": f"**Checking Constraints**\n\n{PRIVATE_MARKER} part 2.",
            "extra_content": {"google": {"thought": True}},
        }),
        _sse_chunk({
            "content": f"Result: {PUBLIC_MARKER}",
            "extra_content": {"google": {"thought_signature": TEXT_SIG}},
        }),
        _sse_chunk({}, finish_reason="stop"),
    ]
    server, thread, base_url, requests = _start_fake_server(lambda _i, _b: ("sse", chunks))
    stream_deltas: list[str] = []
    reasoning_deltas: list[str] = []
    try:
        agent = _make_agent(
            tmp_path,
            monkeypatch,
            base_url,
            streaming=True,
            stream_delta_callback=stream_deltas.append,
            reasoning_callback=reasoning_deltas.append,
        )
        result = agent.run_conversation(user_message="Status?")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert requests and requests[0]["stream"] is True
    final_response = result["final_response"]
    assert PUBLIC_MARKER in final_response
    assert PRIVATE_MARKER not in final_response
    assert PRIVATE_HEADING not in final_response

    # Ordinary chat stream only saw the public answer, never the private heading/body.
    joined_stream = "".join(stream_deltas)
    assert PUBLIC_MARKER in joined_stream
    assert PRIVATE_MARKER not in joined_stream
    assert PRIVATE_HEADING not in joined_stream

    # Opt-in reasoning channel received both thought blocks cleanly separated.
    joined_reasoning = "".join(reasoning_deltas)
    assert PRIVATE_HEADING in joined_reasoning
    assert f"{PRIVATE_MARKER} part 1." in joined_reasoning
    assert f"{PRIVATE_MARKER} part 2." in joined_reasoning
    assert PUBLIC_MARKER not in joined_reasoning

    # Persisted assistant row separates content vs reasoning and keeps the replay signature.
    assistant_msgs = [m for m in result["messages"] if m.get("role") == "assistant"]
    assert len(assistant_msgs) == 1
    saved = assistant_msgs[0]
    assert saved["content"] == f"Result: {PUBLIC_MARKER}"
    assert PRIVATE_MARKER not in saved["content"]
    assert PRIVATE_MARKER in (saved.get("reasoning") or "")
    assert saved.get("extra_content") == {"google": {"thought_signature": TEXT_SIG}}

    # Telegram display gate hides reasoning by default and shows it only when opted in.
    hidden_out = _telegram_prepend(monkeypatch, result, final_response, show_reasoning=False)
    assert PUBLIC_MARKER in hidden_out
    assert PRIVATE_MARKER not in hidden_out

    shown_out = _telegram_prepend(monkeypatch, result, final_response, show_reasoning=True)
    assert PUBLIC_MARKER in shown_out
    assert PRIVATE_MARKER in shown_out


def test_non_streaming_vertex_think_tags_and_thought_flag(tmp_path, monkeypatch):
    """Non-streaming ``<think>...</think>`` strips from chat and preserves opt-in reasoning."""
    resp = _non_stream_resp({
        "role": "assistant",
        "content": f"<think>{PRIVATE_HEADING}\n\n{PRIVATE_MARKER}</think>{PUBLIC_MARKER}",
        "extra_content": {"google": {"thought_signature": TEXT_SIG}},
    })
    server, thread, base_url, requests = _start_fake_server(lambda _i, _b: ("json", resp))
    reasoning_events: list[str] = []
    try:
        agent = _make_agent(
            tmp_path,
            monkeypatch,
            base_url,
            streaming=False,
            reasoning_callback=reasoning_events.append,
        )
        result = agent.run_conversation(user_message="Status?")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert requests and not requests[0].get("stream")
    assert result["final_response"] == PUBLIC_MARKER
    assert PRIVATE_MARKER not in result["final_response"]
    assert PRIVATE_MARKER in "\n".join(reasoning_events)

    assistant_msgs = [m for m in result["messages"] if m.get("role") == "assistant"]
    assert assistant_msgs[0]["content"] == PUBLIC_MARKER
    assert PRIVATE_MARKER in (assistant_msgs[0].get("reasoning") or "")
    assert assistant_msgs[0].get("extra_content") == {"google": {"thought_signature": TEXT_SIG}}

    assert PRIVATE_MARKER not in _telegram_prepend(monkeypatch, result, result["final_response"], show_reasoning=False)
    assert PRIVATE_MARKER in _telegram_prepend(monkeypatch, result, result["final_response"], show_reasoning=True)

    # Non-streaming message with ``extra_content.google.thought: true`` normalizes into reasoning_content
    # while stripping the consumed ``thought`` flag and preserving ``thought_signature``.
    raw_msg = SimpleNamespace(
        content=PRIVATE_MARKER,
        tool_calls=None,
        model_extra={"extra_content": {"google": {"thought": True, "thought_signature": TEXT_SIG}}},
    )
    raw_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=raw_msg, finish_reason="stop")],
        usage=None,
        model="google/gemini-4-neon",
    )
    norm = ChatCompletionsTransport().normalize_response(raw_resp)
    assert norm.content is None
    assert norm.provider_data["reasoning_content"] == PRIVATE_MARKER
    assert norm.provider_data["extra_content"] == {"google": {"thought_signature": TEXT_SIG}}
    assert not is_google_thought(norm)

    # Fallback non-streaming replay must also route thought messages only to reasoning.
    replayed_text: list[str] = []
    replayed_reasoning: list[str] = []
    replay_agent = SimpleNamespace(
        _fire_stream_delta=replayed_text.append,
        _fire_reasoning_delta=replayed_reasoning.append,
        stream_delta_callback=replayed_text.append,
        reasoning_callback=replayed_reasoning.append,
    )
    runner = _StreamingCall(replay_agent, {}, None)
    runner._replay_final_response(raw_resp)
    assert replayed_text == []
    assert replayed_reasoning == [PRIVATE_MARKER]


@pytest.mark.parametrize("streaming", [True, False])
def test_thought_only_turn_never_leaks_to_chat(tmp_path, monkeypatch, streaming):
    """A thought-only response (streaming flag or non-streaming ``<think>``) never enters chat."""
    if streaming:
        def handler(_idx, _body):
            return ("sse", [
                _sse_chunk({
                    "role": "assistant",
                    "content": f"{PRIVATE_HEADING}\n\n{PRIVATE_MARKER}",
                    "extra_content": {"google": {"thought": True}},
                }),
                _sse_chunk({}, finish_reason="stop"),
            ])
    else:
        def handler(_idx, _body):
            return ("json", _non_stream_resp({
                "role": "assistant",
                "content": f"<think>{PRIVATE_HEADING}\n\n{PRIVATE_MARKER}</think>",
            }))

    server, thread, base_url, _requests = _start_fake_server(handler)
    stream_deltas: list[str] = []
    reasoning_deltas: list[str] = []
    try:
        agent = _make_agent(
            tmp_path,
            monkeypatch,
            base_url,
            streaming=streaming,
            stream_delta_callback=stream_deltas.append if streaming else None,
            reasoning_callback=reasoning_deltas.append,
        )
        # Keep retry count low so the terminal exhaustion path runs fast.
        agent._max_empty_content_retries = 1
        result = agent.run_conversation(user_message="Think silently.")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    final_response = result.get("final_response") or ""
    assert PRIVATE_MARKER not in final_response
    assert PRIVATE_HEADING not in final_response
    assert PRIVATE_MARKER not in "".join(stream_deltas)
    for msg in result.get("messages", []):
        if msg.get("role") == "assistant":
            assert PRIVATE_MARKER not in (msg.get("content") or "")


@pytest.mark.parametrize("mode", ["stream_content_filter", "non_stream_think_filter", "structured_refusal"])
def test_refusal_without_public_text_never_leaks_private_thought(tmp_path, monkeypatch, mode):
    """Refusals with private thoughts and no public text never surface private thoughts."""
    if mode == "stream_content_filter":
        streaming = True
        def handler(_idx, _body):
            return ("sse", [
                _sse_chunk({
                    "role": "assistant",
                    "content": f"{PRIVATE_HEADING}\n\n{PRIVATE_MARKER}",
                    "extra_content": {"google": {"thought": True}},
                }),
                _sse_chunk({}, finish_reason="content_filter"),
            ])
    elif mode == "non_stream_think_filter":
        streaming = False
        def handler(_idx, _body):
            return ("json", _non_stream_resp({
                "role": "assistant",
                "content": f"<think>{PRIVATE_HEADING}\n\n{PRIVATE_MARKER}</think>",
            }, finish_reason="content_filter"))
    else:
        streaming = False
        def handler(_idx, _body):
            return ("json", _non_stream_resp({
                "role": "assistant",
                "content": f"<think>{PRIVATE_HEADING}\n\n{PRIVATE_MARKER}</think>",
                "refusal": f"Refused: {PUBLIC_MARKER}",
            }, finish_reason="stop"))

    server, thread, base_url, _requests = _start_fake_server(handler)
    stream_deltas: list[str] = []
    try:
        agent = _make_agent(
            tmp_path,
            monkeypatch,
            base_url,
            streaming=streaming,
            stream_delta_callback=stream_deltas.append if streaming else None,
        )
        result = agent.run_conversation(user_message="Restricted ask")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    final_response = result.get("final_response") or ""
    assert PRIVATE_MARKER not in final_response
    assert PRIVATE_HEADING not in final_response
    assert PRIVATE_MARKER not in (result.get("error") or "")
    assert PRIVATE_MARKER not in "".join(stream_deltas)
    if mode == "structured_refusal":
        assert PUBLIC_MARKER in final_response


def test_signed_tool_call_in_same_chunk_as_buffered_public_update(tmp_path, monkeypatch):
    """A signed tool call arriving in the same chunk as buffered public text still runs and keeps its signature."""
    tool_calls_executed: list[tuple[str, dict]] = []

    def turn_handler(idx, _body):
        if idx == 0:
            # Chunk 1: private thought summary.
            # Chunk 2: public text starting with "Connect " (matches router-timeout-shim prefix,
            # so it is buffered in ``pending_text_parts``) AND a signed tool call in the SAME chunk.
            return ("sse", [
                _sse_chunk({
                    "role": "assistant",
                    "content": f"{PRIVATE_HEADING}\n\n{PRIVATE_MARKER}",
                    "extra_content": {"google": {"thought": True}},
                }),
                _sse_chunk({
                    "content": "Connect ",
                    "tool_calls": [{
                        "index": 0,
                        "id": "call_vertex_1",
                        "type": "function",
                        "function": {"name": "ping_tool", "arguments": '{"target": "atlas"}'},
                        "extra_content": {"google": {"thought_signature": TOOL_SIG}},
                    }],
                }),
                _sse_chunk({}, finish_reason="tool_calls"),
            ])
        return ("sse", [
            _sse_chunk({
                "role": "assistant",
                "content": f"**Wrapping Up**\n\n{PRIVATE_MARKER} after tool.",
                "extra_content": {"google": {"thought": True}},
            }),
            _sse_chunk({
                "content": f"Done: {PUBLIC_MARKER}",
                "extra_content": {"google": {"thought_signature": TEXT_SIG}},
            }),
            _sse_chunk({}, finish_reason="stop"),
        ])

    server, thread, base_url, requests = _start_fake_server(turn_handler)
    stream_deltas: list[str] = []
    reasoning_deltas: list[str] = []
    interim_messages: list[str] = []
    try:
        agent = _make_agent(
            tmp_path,
            monkeypatch,
            base_url,
            streaming=True,
            stream_delta_callback=stream_deltas.append,
            reasoning_callback=reasoning_deltas.append,
            step_callback=lambda _i, _t: None,
        )
        agent.tools = [{
            "type": "function",
            "function": {
                "name": "ping_tool",
                "description": "Synthetic tool for replay verification.",
                "parameters": {
                    "type": "object",
                    "properties": {"target": {"type": "string"}},
                    "required": ["target"],
                },
            },
        }]
        agent.valid_tool_names = {"ping_tool"}
        agent.interim_assistant_callback = lambda text, **_kw: interim_messages.append(text)

        def fake_execute_tool(name, args, **_kw):
            tool_calls_executed.append((name, args))
            return json.dumps({"ok": True, "target": args.get("target")})

        monkeypatch.setattr(agent, "_execute_single_tool", fake_execute_tool, raising=False)
        monkeypatch.setattr(
            "model_tools.handle_function_call",
            lambda name, args, *_a, **_kw: fake_execute_tool(name, args),
        )
        monkeypatch.setattr(
            "tools.calls.handle_function_call",
            lambda name, args, *_a, **_kw: fake_execute_tool(name, args),
        )

        result = agent.run_conversation(user_message="Run ping_tool")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert len(requests) == 2
    assert tool_calls_executed == [("ping_tool", {"target": "atlas"})]

    # Second API request replayed the signed tool call with the byte-exact thought_signature!
    second_req_assistant = next(m for m in requests[1]["messages"] if m.get("role") == "assistant")
    assert second_req_assistant["tool_calls"][0]["extra_content"] == {"google": {"thought_signature": TOOL_SIG}}

    # Public buffered update and final answer made it through; private thought stayed out of chat.
    joined_stream = "".join(d for d in stream_deltas if isinstance(d, str))
    assert PUBLIC_MARKER in result["final_response"]
    assert PRIVATE_MARKER not in result["final_response"]
    assert PRIVATE_MARKER not in joined_stream
    assert interim_messages == ["Connect"]
    assert PRIVATE_MARKER not in "\n".join(interim_messages)
    assert "Connect " in joined_stream
    assert PRIVATE_MARKER in "".join(reasoning_deltas)
    for msg in result["messages"]:
        if msg.get("role") == "assistant":
            assert PRIVATE_MARKER not in (msg.get("content") or "")


def test_critic_regressions_replay_namespaces_refusal_and_oneshot(tmp_path, monkeypatch):
    """Cover edge cases: typed thinking blocks, on_stream_end text, Relay SimpleNamespaces,
    EOF refusal without usage, tagged/list refusals, and /btw oneshot privacy."""
    # 1. Completed-response replay splits typed thinking blocks from visible text blocks,
    #    and _stream_final_text suppresses flagged thought messages.
    typed_resp = SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(
                content=[
                    {"type": "thinking", "thinking": PRIVATE_MARKER},
                    {"type": "text", "text": PUBLIC_MARKER},
                ],
                reasoning_content=None,
                reasoning=None,
            ),
            finish_reason="stop",
        )]
    )
    replayed_text: list[str] = []
    replayed_reasoning: list[str] = []
    replay_agent = SimpleNamespace(
        _fire_stream_delta=replayed_text.append,
        _fire_reasoning_delta=replayed_reasoning.append,
        stream_delta_callback=replayed_text.append,
        reasoning_callback=replayed_reasoning.append,
    )
    _StreamingCall(replay_agent, {}, None)._replay_final_response(typed_resp)
    assert replayed_text == [PUBLIC_MARKER]
    assert replayed_reasoning == [PRIVATE_MARKER]
    assert _stream_final_text(typed_resp) == PUBLIC_MARKER

    flagged_resp = SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(
                content=PRIVATE_MARKER,
                model_extra={"extra_content": {"google": {"thought": True}}},
            ),
            finish_reason="stop",
        )]
    )
    assert _stream_final_text(flagged_resp) == ""

    # 2. Nested SimpleNamespace extra_content (Relay rewrite shape) works for detection,
    #    signature extraction, flag stripping, and carrier persistence.
    ns_extra = SimpleNamespace(google=SimpleNamespace(thought=True, thought_signature=TEXT_SIG))
    ns_msg = SimpleNamespace(content=PRIVATE_MARKER, tool_calls=None, extra_content=ns_extra)
    assert is_google_thought(ns_msg)
    assert thought_signature(ns_extra) == TEXT_SIG
    assert strip_google_thought_flag(ns_extra) == {"google": {"thought_signature": TEXT_SIG}}
    norm_ns = ChatCompletionsTransport().normalize_response(
        SimpleNamespace(choices=[SimpleNamespace(message=ns_msg, finish_reason="stop")], usage=None, model="google/gemini-4-neon")
    )
    assert norm_ns.content is None
    assert not is_google_thought(norm_ns)
    assert carrier_record(norm_ns) == {"type": "hermes.native_assistant", "extra_content": {"google": {"thought_signature": TEXT_SIG}}}

    # 3. Stream with flagged thought + delta.refusal + [DONE] (no finish_reason, no usage)
    #    must terminate as a refusal rather than becoming a truncated length stub.
    def eof_refusal_handler(_idx, _body):
        return ("sse", [
            _sse_chunk({
                "role": "assistant",
                "content": f"{PRIVATE_HEADING}\n\n{PRIVATE_MARKER}",
                "extra_content": {"google": {"thought": True}},
            }),
            _sse_chunk({"refusal": f"Declined: {PUBLIC_MARKER}"}),
        ])

    server, thread, base_url, requests = _start_fake_server(eof_refusal_handler)
    try:
        agent = _make_agent(tmp_path, monkeypatch, base_url, streaming=True)
        result = agent.run_conversation(user_message="Restricted")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    assert len(requests) == 1
    assert PUBLIC_MARKER in (result.get("final_response") or "")
    assert PRIVATE_MARKER not in (result.get("final_response") or "")

    # 4. Refusal scrubbing: tagged refusal never leaks PRIVATE; list-block refusal keeps PUBLIC.
    fake_agent = _make_agent(tmp_path, monkeypatch, "http://127.0.0.1:1/v1", streaming=False)
    tagged_refusal_resp = SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(content=None, refusal=f"<think>{PRIVATE_MARKER}</think>"),
            finish_reason="content_filter",
        )],
        usage=None,
        model="google/gemini-4-neon",
    )
    verdict_tagged = handle_content_policy_refusal(
        fake_agent, tagged_refusal_resp, TurnRetryState(), thinking_spinner=None,
        messages=[], api_messages=[], api_kwargs={}, active_system_prompt=None,
        conversation_history=[], api_call_count=1, effective_task_id="t", turn_id="u",
        api_request_id="r", api_start_time=0.0, retry_count=0, max_retries=0,
    )
    assert verdict_tagged.action == "return"
    assert PRIVATE_MARKER not in (verdict_tagged.result.get("final_response") or "")
    assert PRIVATE_MARKER not in (verdict_tagged.result.get("error") or "")

    list_refusal_resp = SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(
                content=[{"type": "thinking", "thinking": PRIVATE_MARKER}, {"type": "text", "text": PUBLIC_MARKER}],
            ),
            finish_reason="content_filter",
        )],
        usage=None,
        model="google/gemini-4-neon",
    )
    verdict_list = handle_content_policy_refusal(
        fake_agent, list_refusal_resp, TurnRetryState(), thinking_spinner=None,
        messages=[], api_messages=[], api_kwargs={}, active_system_prompt=None,
        conversation_history=[], api_call_count=1, effective_task_id="t", turn_id="u",
        api_request_id="r", api_start_time=0.0, retry_count=0, max_retries=0,
    )
    assert verdict_list.action == "return"
    assert PUBLIC_MARKER in (verdict_list.result.get("final_response") or "")
    assert PRIVATE_MARKER not in (verdict_list.result.get("final_response") or "")

    # 5. Auxiliary/oneshot (/btw): explicit public refusal beats private thought, and
    #    run_oneshot never returns private reasoning as an answer.
    thought_plus_refusal = SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(
                content=PRIVATE_MARKER,
                refusal=f"Policy: {PUBLIC_MARKER}",
                model_extra={"extra_content": {"google": {"thought": True}}},
            ),
        )]
    )
    assert extract_content_or_reasoning(thought_plus_refusal) == f"Policy: {PUBLIC_MARKER}"

    thought_only = SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(
                content=PRIVATE_MARKER,
                refusal=None,
                model_extra={"extra_content": {"google": {"thought": True}}},
            ),
        )]
    )
    monkeypatch.setattr("agent.oneshot.call_llm", lambda **_kw: thought_only)
    assert run_oneshot(instructions="answer", user_input="q") == ""


def test_relay_and_auxiliary_helpers_route_google_thought():
    """Relay accumulator, auxiliary stream accumulator, and helper extractors separate thought chunks."""
    acc = RelayChatAccumulator()
    acc.observe(_sse_chunk({
        "role": "assistant",
        "content": f"{PRIVATE_HEADING}\n\n{PRIVATE_MARKER}",
        "extra_content": {"google": {"thought": True}},
    }))
    acc.observe(_sse_chunk({"content": PUBLIC_MARKER}))
    acc.observe(_sse_chunk({}, finish_reason="stop"))
    rec = acc.finalize()["choices"][0]["message"]
    assert rec["content"] == PUBLIC_MARKER
    assert PRIVATE_MARKER in rec["reasoning_content"]

    aux_acc = _ChatStreamAccumulator()
    aux_acc.feed(SimpleNamespace(
        choices=[SimpleNamespace(
            delta=SimpleNamespace(
                content=PRIVATE_MARKER,
                model_extra={"extra_content": {"google": {"thought": True}}},
            ),
            finish_reason=None,
        )]
    ))
    aux_acc.feed(SimpleNamespace(
        choices=[SimpleNamespace(
            delta=SimpleNamespace(content=PUBLIC_MARKER, model_extra={}),
            finish_reason="stop",
        )]
    ))
    assert "".join(aux_acc.content_parts) == PUBLIC_MARKER
    assert "".join(aux_acc.reasoning_parts) == PRIVATE_MARKER

    thought_only_msg = SimpleNamespace(
        content=PRIVATE_MARKER,
        model_extra={"extra_content": {"google": {"thought": True}}},
    )
    assert extract_content_or_reasoning(thought_only_msg, max_reasoning_chars=10) == PRIVATE_MARKER[:10]
    assert strip_google_thought_flag({"google": {"thought": True, "thought_signature": TEXT_SIG}}) == {
        "google": {"thought_signature": TEXT_SIG}
    }
    assert strip_google_thought_flag({"google": {"thought": True}}) is None


def test_non_streaming_vertex_thought_flag_with_inline_think_preserves_answer(tmp_path, monkeypatch):
    """Live Vertex ``stream=False`` sends BOTH ``extra_content.google.thought: true`` AND
    ``<think>...</think>\\n\\n<answer>`` on the same message; the answer must survive everywhere."""
    combined_content = f"<think>\n{PRIVATE_HEADING}\n\n{PRIVATE_MARKER}\n</think>\n\n391"
    resp = _non_stream_resp({
        "role": "assistant",
        "content": combined_content,
        "extra_content": {"google": {"thought": True, "thought_signature": TEXT_SIG}},
    })
    server, thread, base_url, requests = _start_fake_server(lambda _i, _b: ("json", resp))
    reasoning_events: list[str] = []
    try:
        agent = _make_agent(
            tmp_path,
            monkeypatch,
            base_url,
            streaming=False,
            reasoning_callback=reasoning_events.append,
        )
        result = agent.run_conversation(user_message="What is 17 * 23?")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert requests and not requests[0].get("stream")
    assert result["final_response"] == "391"
    assert PRIVATE_MARKER not in result["final_response"]
    joined_reasoning = "\n".join(reasoning_events)
    assert PRIVATE_MARKER in joined_reasoning
    assert "<think>" not in joined_reasoning
    assert "391" not in joined_reasoning

    assistant_msgs = [m for m in result["messages"] if m.get("role") == "assistant"]
    assert len(assistant_msgs) == 1
    assert assistant_msgs[0]["content"] == "391"
    assert PRIVATE_MARKER in (assistant_msgs[0].get("reasoning") or "")
    assert "<think>" not in (assistant_msgs[0].get("reasoning") or "")
    assert "391" not in (assistant_msgs[0].get("reasoning") or "")
    assert assistant_msgs[0].get("extra_content") == {"google": {"thought_signature": TEXT_SIG}}

    assert "391" in _telegram_prepend(monkeypatch, result, result["final_response"], show_reasoning=False)
    assert PRIVATE_MARKER not in _telegram_prepend(monkeypatch, result, result["final_response"], show_reasoning=False)
    shown = _telegram_prepend(monkeypatch, result, result["final_response"], show_reasoning=True)
    assert "391" in shown and PRIVATE_MARKER in shown

    # Direct unit checks on raw unnormalized message across every non-streaming boundary.
    raw_msg = SimpleNamespace(
        content=combined_content,
        tool_calls=None,
        model_extra={"extra_content": {"google": {"thought": True, "thought_signature": TEXT_SIG}}},
    )
    raw_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=raw_msg, finish_reason="stop")],
        usage=None,
        model="google/gemini-4-neon",
    )

    norm = ChatCompletionsTransport().normalize_response(raw_resp)
    assert norm.content == "391"
    assert norm.provider_data is not None
    assert norm.provider_data["reasoning_content"] == f"{PRIVATE_HEADING}\n\n{PRIVATE_MARKER}"
    assert norm.provider_data["extra_content"] == {"google": {"thought_signature": TEXT_SIG}}
    assert not is_google_thought(norm)

    replayed_text: list[str] = []
    replayed_reasoning: list[str] = []
    replay_agent = SimpleNamespace(
        _fire_stream_delta=replayed_text.append,
        _fire_reasoning_delta=replayed_reasoning.append,
        stream_delta_callback=replayed_text.append,
        reasoning_callback=replayed_reasoning.append,
    )
    _StreamingCall(replay_agent, {}, None)._replay_final_response(raw_resp)
    assert replayed_text == ["391"]
    assert replayed_reasoning == [f"{PRIVATE_HEADING}\n\n{PRIVATE_MARKER}"]

    assert _stream_final_text(raw_resp) == "391"
    assert _assistant_content_for_storage(agent, raw_msg) == "391"
    assert extract_reasoning(agent, raw_msg) == f"{PRIVATE_HEADING}\n\n{PRIVATE_MARKER}"
    assert extract_content_or_reasoning(raw_resp, allow_reasoning_fallback=False) == "391"
    assert extract_content_or_reasoning(raw_resp, allow_reasoning_fallback=True) == "391"
    monkeypatch.setattr("agent.oneshot.call_llm", lambda **_kw: raw_resp)
    assert run_oneshot(instructions="compute", user_input="17*23") == "391"


def test_streaming_vertex_exact_three_chunk_sequence_routes_thought_and_keeps_signature(tmp_path, monkeypatch):
    """Exact live Vertex 3-chunk stream: thought chunk -> answer chunk ('391') -> empty signature chunk."""
    chunks = [
        _sse_chunk({
            "role": "assistant",
            "content": f"{PRIVATE_HEADING}\n\n{PRIVATE_MARKER}",
            "extra_content": {"google": {"thought": True}},
        }),
        _sse_chunk({"content": "391"}),
        _sse_chunk(
            {"content": "", "extra_content": {"google": {"thought_signature": TEXT_SIG}}},
            finish_reason="stop",
        ),
    ]
    server, thread, base_url, _requests = _start_fake_server(lambda _i, _b: ("sse", chunks))
    stream_deltas: list[str] = []
    reasoning_deltas: list[str] = []
    try:
        agent = _make_agent(
            tmp_path,
            monkeypatch,
            base_url,
            streaming=True,
            stream_delta_callback=stream_deltas.append,
            reasoning_callback=reasoning_deltas.append,
        )
        result = agent.run_conversation(user_message="What is 17 * 23?")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert result["final_response"] == "391"
    assert "".join(stream_deltas) == "391"
    assert PRIVATE_MARKER not in "".join(stream_deltas)
    assert PRIVATE_MARKER in "".join(reasoning_deltas)
    saved = next(m for m in result["messages"] if m.get("role") == "assistant")
    assert saved["content"] == "391"
    assert PRIVATE_MARKER in (saved.get("reasoning") or "")
    assert saved.get("extra_content") == {"google": {"thought_signature": TEXT_SIG}}


def test_split_google_thought_content_edge_cases():
    """Cover truncated/unclosed think tags, empty tags, multiple blocks, and untagged prose mentions."""
    # Closed think block + whitespace-only tail (live max_tokens=20 / tool-call shape)
    assert split_google_thought_content(f"<think>\n{PRIVATE_MARKER}\n\n</think>\n\n") == ("", PRIVATE_MARKER)
    # Truncated unclosed think block never leaks
    assert split_google_thought_content(f"<think>\n{PRIVATE_MARKER} cut off") == ("", f"{PRIVATE_MARKER} cut off")
    # Multiple leading think blocks followed by answer
    assert split_google_thought_content("<think>step 1</think>\n\n<think>step 2</think>\n\n391") == (
        "391",
        "step 1\n\nstep 2",
    )
    # Empty think block followed by answer
    assert split_google_thought_content("<think></think>\n\n391") == ("391", "")
    # Untagged thought that mentions <think> in prose must NOT leak the surrounding prose
    prose_mention = f"User asked how to parse <think>foo</think>bar ({PRIVATE_MARKER})"
    assert split_google_thought_content(prose_mention) == ("", prose_mention)
    # Closed think block followed by truncated second think block never leaks
    assert split_google_thought_content("<think>step 1</think>\n<think>step 2 cut") == (
        "",
        "step 1\n\nstep 2 cut",
    )
    # None / empty
    assert split_google_thought_content(None) == ("", "")
    assert split_google_thought_content("") == ("", "")
    # Nested <think> inside a thought block must NOT close early and leak tail
    nested = f"<think>outer <think>inner</think> {PRIVATE_MARKER}</think>\n\n{PUBLIC_MARKER}"
    assert split_google_thought_content(nested) == (PUBLIC_MARKER, f"outer <think>inner</think> {PRIVATE_MARKER}")
    # Quoted </think> inside a thought block must NOT leak PRIVATE_TAIL
    quoted_close = f"<think>the tag </think> closes it. {PRIVATE_MARKER}</think>\n\n{PUBLIC_MARKER}"
    assert split_google_thought_content(quoted_close) == (
        PUBLIC_MARKER,
        f"the tag </think> closes it. {PRIVATE_MARKER}",
    )
    # Leading indentation on the first line of the visible answer is preserved
    indented = f"<think>{PRIVATE_MARKER}</think>\n\n    return x\n    return y"
    assert split_google_thought_content(indented) == ("    return x\n    return y", PRIVATE_MARKER)
    # Typed content lists preserve privacy labels both ways
    wrapped_plus_reasoning = [
        {"type": "text", "text": f"<think>{PRIVATE_HEADING}</think>\n\n{PUBLIC_MARKER}"},
        {"type": "reasoning", "text": PRIVATE_MARKER},
    ]
    assert split_google_thought_content(wrapped_plus_reasoning) == (
        PUBLIC_MARKER,
        f"{PRIVATE_HEADING}\n\n{PRIVATE_MARKER}",
    )
    typed_thinking_then_text = [
        {"type": "thinking", "thinking": PRIVATE_MARKER},
        {"type": "text", "text": PUBLIC_MARKER},
    ]
    assert split_google_thought_content(typed_thinking_then_text) == (PUBLIC_MARKER, PRIVATE_MARKER)


def test_critic_nonstream_regressions_lists_moa_tts_and_titles(monkeypatch):
    """Cover critic P1 findings: typed lists in /btw, unclosed think in aux, MoA adapter, TTS, and titles."""
    from agent.moa_loop import _completed_response_as_stream_chunk, _extract_text
    from agent.title_generator import _extract_title_text
    from speech.synthesis.providers import _auxiliary_reply_text

    # 1. /btw & extract_content_or_reasoning handle list content without str(list) leaks
    flagged_list_resp = SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(
                content=[{"type": "text", "text": f"<think>{PRIVATE_MARKER}</think>\n\n{PUBLIC_MARKER}"}],
                model_extra={"extra_content": {"google": {"thought": True}}},
            ),
        )]
    )
    assert extract_content_or_reasoning(flagged_list_resp, allow_reasoning_fallback=False) == PUBLIC_MARKER

    unflagged_typed_list = SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(
                content=[
                    {"type": "thinking", "thinking": PRIVATE_MARKER},
                    {"type": "text", "text": PUBLIC_MARKER},
                ],
            ),
        )]
    )
    out = extract_content_or_reasoning(unflagged_typed_list, allow_reasoning_fallback=False)
    assert out == PUBLIC_MARKER
    assert PRIVATE_MARKER not in out

    # Unclosed <think> after public text must not leak into extract_content_or_reasoning
    unclosed_tail = SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(content=f"{PUBLIC_MARKER}\n<think>{PRIVATE_MARKER}"),
        )]
    )
    assert extract_content_or_reasoning(unclosed_tail, allow_reasoning_fallback=False) == PUBLIC_MARKER

    # 2. MoA _extract_text must NOT fall back to raw <think> when normalized content is None
    thought_only_moa = SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(
                content=f"<think>{PRIVATE_MARKER}</think>\n\n",
                tool_calls=None,
                model_extra={"extra_content": {"google": {"thought": True, "thought_signature": TEXT_SIG}}},
            ),
            finish_reason="stop",
        )],
        usage=None,
    )
    assert _extract_text(thought_only_moa) == ""

    # MoA _completed_response_as_stream_chunk strips thought flag, splits thought, and keeps signature
    chunk = _completed_response_as_stream_chunk(thought_only_moa)
    delta = chunk.choices[0].delta
    assert delta.content is None
    assert delta.reasoning_content == PRIVATE_MARKER
    assert delta.extra_content == {"google": {"thought_signature": TEXT_SIG}}

    # 3. TTS auxiliary rewrite never passes <think> to speech synthesis
    tts_resp = SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(
                content=f"<think>{PRIVATE_MARKER}</think>\n\n{PUBLIC_MARKER}",
                model_extra={"extra_content": {"google": {"thought": True}}},
            ),
        )]
    )
    assert _auxiliary_reply_text(tts_resp) == PUBLIC_MARKER

    # 4. Title generator strips <think> BEFORE JSON scan so private JSON never beats public title
    title_raw = f'<think>{{"title": "{PRIVATE_MARKER}"}}</think>\n\n{{"title": "{PUBLIC_MARKER}"}}'
    assert _extract_title_text(title_raw) == PUBLIC_MARKER

    # 5. Quoted </think> followed by quoted <think> inside a thought never leaks middle prose
    quoted_both = f"<think>a </think> {PRIVATE_MARKER} <think> b</think>\n\n{PUBLIC_MARKER}"
    assert split_google_thought_content(quoted_both) == (
        PUBLIC_MARKER,
        f"a </think> {PRIVATE_MARKER} <think> b",
    )

    # 6. Bare-string response in extract_content_or_reasoning still scrubs <think>
    assert extract_content_or_reasoning(f"<think>{PRIVATE_MARKER}</think>\n\n{PUBLIC_MARKER}", allow_reasoning_fallback=False) == PUBLIC_MARKER

    # 7. Malformed list-valued block type in TTS does not raise or fall back to str(list)
    bad_tts_resp = SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(
                content=[
                    {"type": ["bad"], "text": "x"},
                    {"type": "thinking", "thinking": PRIVATE_MARKER},
                    {"type": "text", "text": PUBLIC_MARKER},
                ],
            ),
        )]
    )
    assert _auxiliary_reply_text(bad_tts_resp) == PUBLIC_MARKER

    # 8. Dict-shaped MoA choice.message with valid public content is preserved
    dict_moa = SimpleNamespace(
        choices=[SimpleNamespace(message={"content": PUBLIC_MARKER}, finish_reason="stop")],
        usage=None,
    )
    assert _extract_text(dict_moa) == PUBLIC_MARKER

    # 9. Unflagged typed reasoning block never leaks through normalize_response or MoA stream adapter
    unflagged_reasoning_resp = SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(
                content=[
                    {"type": "reasoning", "text": PRIVATE_MARKER},
                    {"type": "text", "text": PUBLIC_MARKER},
                ],
                tool_calls=None,
            ),
            finish_reason="stop",
        )],
        usage=None,
        model="google/gemini-4-neon",
    )
    norm_unflagged = ChatCompletionsTransport().normalize_response(unflagged_reasoning_resp)
    assert norm_unflagged.content == PUBLIC_MARKER
    assert norm_unflagged.provider_data is not None
    assert norm_unflagged.provider_data["reasoning_content"] == PRIVATE_MARKER
    moa_unflagged_delta = _completed_response_as_stream_chunk(unflagged_reasoning_resp).choices[0].delta
    assert moa_unflagged_delta.content == PUBLIC_MARKER
    assert moa_unflagged_delta.reasoning_content == PRIVATE_MARKER
