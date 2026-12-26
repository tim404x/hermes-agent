"""Empty / thinking-only final-response recovery ladder for the conversation turn loop.

Runs when the model returned no visible text after ``<think>`` blocks. Ladder order is
load-bearing: partial-stream recovery → reuse prior
turn content (housekeeping tools only) → one post-tool-call nudge → thinking-only
completion reminder (×2) → empty-response retries (budgeted, deterministic-empty
short-circuit) → fallback provider → terminal ``(empty)`` sentinel. Nothing here imports
``agent.conversation_loop`` at module level.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from agent import empty_response_guard as _empty_guard
from agent.message_metadata import append_message
from agent.message_sanitization import _sanitize_surrogates
from agent.compaction.turn.preflight_flow import _refund_api_call
from tools.results import is_guardrail_refusal
from agent.turn_interrupt_exit import interruptible_backoff_sleep
from agent.compaction.context_accounting import release_discarded_reply
from session_rules.display_kinds import MACHINERY_DISPLAY_KINDS
from session_rules.silence import is_intentional_silence_response, is_machinery_display_kind

logger = logging.getLogger("agent.conversation_loop")

_INLINE_THINK_RE = re.compile(r'<think>|<thinking>|<reasoning>', re.IGNORECASE)

# Loop exit stamped when a machinery turn ends with the model adding nothing.
NOTIFICATION_NO_REPLY_EXIT = "notification_no_reply"

# Assistant row persisted for that exit: the same marker a deliberate no-reply on a human
# turn already leaves in the transcript (gateway.response_filters.LIVE_GATEWAY_SILENT_MARKERS).
MACHINERY_NO_REPLY_ROW = "[SILENT]"


@dataclass
class NoticeWork:
    """Turn-local receipts for an unaddressed host wake; never reconstructed from replay."""

    pending: set[str] = field(default_factory=set)
    stop_withheld: bool = False

    @classmethod
    def for_turn(cls, display_kind: str | None, metadata: dict | None) -> NoticeWork | None:
        if is_unaddressed_machinery_turn(display_kind, metadata):
            return cls()
        return None

    def record_result(self, call_id: str, result: Any, *, executed: bool) -> None:
        if executed and call_id in self.pending and result is not None and not is_guardrail_refusal(result):
            self.pending.remove(call_id)
            self.stop_withheld = False


def _turn_has_active_user_intervention(agent: Any) -> bool:
    """True when a human interrupted, redirected, or had a steer delivered into THIS turn.

    A steer that arrived while a model call was in flight and is still sitting unconsumed
    in ``_pending_steer`` has NOT been shown to the model yet — the gateway will drain it
    as the next turn once this turn ends. Treating that unconsumed steer as active
    intervention would trap a finished internal notification in empty retries instead of
    yielding immediately to the user's waiting message.
    """
    if getattr(agent, "_interrupt_requested", False) or getattr(agent, "_turn_steer_delivered", False):
        return True
    if not getattr(agent, "_turn_user_intervened", False):
        return False
    return not bool(getattr(agent, "_pending_steer", None))


def is_unaddressed_machinery_turn(
    display_kind: Any = None, metadata: dict | None = None, *, agent: Any = None,
) -> bool:
    """Check initial turn metadata, or check a live agent for active human intervention too."""
    if agent is None:
        if display_kind is None or isinstance(display_kind, str):
            return is_machinery_display_kind(display_kind) and (metadata or {}).get("reply_expected") is not True
        agent = display_kind
    return (
        is_machinery_display_kind(getattr(agent, "_turn_display_kind", None))
        and not getattr(agent, "_turn_reply_expected", False)
        and not _turn_has_active_user_intervention(agent)
    )


def _settled_notice(agent: Any) -> bool:
    notice = getattr(agent, "_notice_work", None)
    return (
        notice is not None
        and not notice.pending
        and not notice.stop_withheld
        and not _turn_has_active_user_intervention(agent)
    )


def _current_turn_had_tool(agent: Any, messages: list[dict[str, Any]]) -> bool:
    """True when a tool result landed within the current turn (ignoring prior turns,
    while never letting an in-turn delivered steer row hide an earlier tool result)."""
    from agent.prompt_builder import STEER_DISPLAY_KIND

    turn_start = getattr(agent, "_current_turn_user_idx", None)
    if isinstance(turn_start, int) and 0 <= turn_start < len(messages):
        window = messages[max(turn_start + 1, len(messages) - 5):]
        return any(isinstance(m, dict) and m.get("role") == "tool" for m in window)
    for msg in reversed(messages[-5:]):
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role == "tool":
            return True
        if role == "user" and msg.get("display_kind") != STEER_DISPLAY_KIND:
            return False
    return False


def _strip_reasoning_only(text: str) -> str:
    """Strip ONLY reasoning/thinking blocks using the shared tag set (preserving malformed
    ``<tool_call>`` / ``<function>`` XML so dropped tool output never looks like a quiet blank)."""
    if not text:
        return ""
    from agent.agent_runtime_helpers import (
        _ORPHAN_REASONING_TAG_PATTERN,
        _REASONING_BLOCK_PATTERNS,
        _UNTERMINATED_REASONING_BLOCK_PATTERN,
    )
    cleaned = text
    for pattern in (
        *_REASONING_BLOCK_PATTERNS,
        _UNTERMINATED_REASONING_BLOCK_PATTERN,
        _ORPHAN_REASONING_TAG_PATTERN,
    ):
        cleaned = pattern.sub("", cleaned)
    return cleaned

def notice_silence_marker(agent: Any, visible: str) -> bool:
    return (is_machinery_display_kind(getattr(agent, "_turn_display_kind", None))
            and is_intentional_silence_response(visible))


def _confirmed_notice_stop(response: Any, finish_reason: str) -> bool:
    """Transport normalizers can default missing or unknown reasons to 'stop'."""
    status = getattr(response, "status", None)
    choices = getattr(response, "choices", None)
    if (finish_reason != "stop" or status not in (None, "completed")
            or (choices and not getattr(choices[0], "finish_reason", None))):
        return False
    if isinstance(response, dict):
        return response.get("stopReason") in {"end_turn", "stop_sequence"}
    if hasattr(response, "stop_reason"):
        return response.stop_reason in {"end_turn", "stop_sequence"}
    return bool(choices) or status == "completed"


def notice_final_text(agent: Any, message: Any, text: str, response: Any, finish_reason: str, *,
                      unfinished: bool) -> tuple[str, bool]:
    """Normalize a proven blank to the ordinary marker before any stop gate or durable write."""
    if not is_machinery_display_kind(getattr(agent, "_turn_display_kind", None)):
        return text, False
    if unfinished or not _confirmed_notice_stop(response, finish_reason):
        agent._notice_work = None
    if not _settled_notice(agent):
        return ("" if is_intentional_silence_response(agent._strip_think_blocks(text)) else text), False
    if _strip_reasoning_only(text).strip():
        return text, False
    streamed = (agent._current_streamed_assistant_text or "").strip()
    if streamed:
        visible = agent._strip_think_blocks(streamed).strip()
        if is_intentional_silence_response(visible):
            message.content = visible
            return visible, False
        return text, False
    reasoning_fields = ("reasoning", "reasoning_content", "reasoning_details", "codex_reasoning_items")
    if agent._last_content_with_tools or agent._post_tool_empty_retried:
        return text, False
    # Thinking/reasoning models (Gemini adaptive thinking, GPT Responses API, inline <think>/<thought>/<mm:think>)
    # emit reasoning even when intentionally stopping quietly on an internal wake. Keep PR #64's
    # safety check on the first attempt (so a mid-thought cutoff gets one completion reminder),
    # then settle quietly if the model still produces a confirmed-stop blank after that reminder.
    has_reasoning = (
        any(getattr(message, key, None) for key in reasoning_fields)
        or (bool((text or "").strip()) and not _strip_reasoning_only(text or "").strip())
    )
    if agent._thinking_prefill_retries == 0 and has_reasoning:
        return text, False
    message.content = MACHINERY_NO_REPLY_ROW
    return message.content, True


@dataclass
class EmptyResponseVerdict:
    """Outcome of ``recover_empty_response``.

    ``action``: ``"break"`` (turn is done — ``final_response`` is set), ``"continue"``
    (re-enter the OUTER turn loop: a request-only hint was queued, a retry wait
    elapsed, or a fallback was activated and preflight must re-run), ``"return"``
    (interrupted during a retry wait — return ``result``) or ``"fallthrough"``
    (unreachable: every path exits; kept for the contract)."""

    action: str
    result: Optional[dict[str, Any]]
    final_response: Any
    turn_exit_reason: Any
    active_system_prompt: Any
    preflight_compression_blocked: bool
    api_call_count: int


def add_empty_response_retry_hint(agent: Any, api_messages: list[dict[str, Any]]) -> str:
    """Decorate only the outgoing tail; retain the hint across preflight rebuilds.

    Canonical user/tool content and the earlier cache prefix stay unchanged. Response
    intake clears the pending hint, so a recovered tool round cannot replay it.
    """
    hint = getattr(agent, "_empty_response_retry_hint", None)
    if not hint or not api_messages or api_messages[-1].get("role") not in {"user", "tool"}:
        return ""
    tail = api_messages[-1]
    content = tail.get("content")
    suffix = "\n\n" + hint
    if isinstance(content, list):
        content = [*content, {"type": "text", "text": suffix}]
    else:
        content = (content or "") + suffix
    api_messages[-1] = {**tail, "content": content}
    return suffix


def _retry_empty(
    agent: Any, response: Any, finish_reason: str, empty_candidate: bool, *, messages: Any,
    conversation_history: Any, api_call_count: int, observed_generation: bool = False,
) -> tuple:
    """Budgeted empty-response retry. Each empty attempt re-bills the full input, so the
    signature is recorded and deterministic empties stop burning paid retries (fails
    open: missing usage or any output keeps the budget). Returns
    ``(action_or_None, interrupt_result, deterministic_empty)``."""
    from agent.retry_utils import jittered_backoff

    if empty_candidate:
        _empty_guard.record_empty_attempt(
            agent, finish_reason=finish_reason, response=response, observed_generation=observed_generation,
        )
    budget = (
        _empty_guard.empty_retry_budget(agent, response)
        if empty_candidate else _empty_guard.DEFAULT_EMPTY_RETRY_BUDGET
    )
    deterministic = empty_candidate and _empty_guard.deterministic_empty(agent)
    if not (empty_candidate and agent._empty_content_retries < budget and not deterministic):
        return None, None, deterministic
    agent._empty_content_retries += 1
    n = agent._empty_content_retries
    wait_time = jittered_backoff(n, base_delay=5.0, max_delay=60.0)
    logger.warning(
        "Empty response (%s) — retry %d/%d in %.1fs (model=%s)",
        "reasoning but no visible content" if observed_generation else "no content or reasoning",
        n, budget, wait_time, agent.model,
    )
    _budget_note = (
        " — large request, reduced retry budget"
        if budget < _empty_guard.DEFAULT_EMPTY_RETRY_BUDGET else ""
    )
    agent._buffer_diagnostic_status(
        f"⚠️ Empty response from model — retrying ({n}/{budget}) in {wait_time:.0f}s{_budget_note}"
    )
    _interrupted = interruptible_backoff_sleep(
        agent, wait_time, None,
        messages=messages,
        conversation_history=conversation_history,
        api_call_count=api_call_count,
        abort_message="Interrupt detected during empty-response retry wait, aborting.",
        interrupt_text=(
            f"Operation interrupted: retrying empty response from model (retry {n}/{budget})."
        ),
        activity_label=f"empty response retry backoff ({n}/{budget})",
    )
    if _interrupted is not None:
        return "return", _interrupted, deterministic
    return "continue", None, deterministic


def _terminal_empty(agent: Any, assistant_message: Any, finish_reason: str, messages: Any) -> str:
    """Retries and fallback exhausted: persist the ``(empty)`` sentinel row and return the
    delivery text. Reasoning is never copied into the delivery text here — the persisted row
    keeps the sentinel so later "continue" turns don't replay it and loop on empties."""
    _streak_tokens = _empty_guard.streak_input_tokens(agent)
    if is_unaddressed_machinery_turn(agent):
        if _streak_tokens:
            logger.info(
                "Unaddressed machinery turn exhausted empty replies (%d input tokens); "
                "suppressing chat diagnostics (model=%s provider=%s)",
                _streak_tokens, agent.model, agent.provider,
            )
        if callable(getattr(agent, "_clear_status_buffer", None)):
            agent._clear_status_buffer()
        agent._drop_trailing_empty_response_scaffolding(messages)
        assistant_msg = agent._build_assistant_message(assistant_message, finish_reason)
        assistant_msg["content"] = "(empty)"
        assistant_msg["_empty_terminal_sentinel"] = True
        append_message(messages, assistant_msg)
        logger.warning(
            "Empty response after %d retries on unaddressed machinery turn (%s). "
            "model=%s provider=%s",
            agent._empty_content_retries, getattr(agent, "_turn_display_kind", None),
            agent.model, agent.provider,
        )
        return "(empty)"

    if _streak_tokens:
        agent._buffer_diagnostic_status(
            f"ℹ️ These empty attempts sent {_streak_tokens:,} input tokens (input counts toward your usage "
            f"on every attempt, even when no answer is produced)"
        )
    agent._flush_status_buffer()
    reasoning_text = agent._extract_reasoning(assistant_message)
    agent._drop_trailing_empty_response_scaffolding(messages)
    assistant_msg = agent._build_assistant_message(assistant_message, finish_reason)
    assistant_msg["content"] = "(empty)"
    assistant_msg["_empty_terminal_sentinel"] = True
    append_message(messages, assistant_msg)

    if not reasoning_text:
        logger.warning(
            "Empty response (no content or reasoning) after %d retries. No fallback available. "
            "model=%s provider=%s",
            agent._empty_content_retries, agent.model,
            agent.provider,
        )
        # The gateway's final reply explains this turn's empty result, so a chat drops this copy.
        from gateway.warning_notifications import TerminalFailureText
        agent._emit_diagnostic_status(TerminalFailureText(
            "❌ Model returned no content after all retries"
            + (" and fallback attempts." if agent._fallback_chain else
               ". No fallback providers configured.")
        ))
        return "(empty)"

    logger.warning(
        "Reasoning-only response after %d retries; keeping it out of the terminal result "
        "(model=%s provider=%s)",
        agent._empty_content_retries, agent.model, agent.provider,
    )
    from gateway.warning_notifications import TerminalFailureText
    agent._emit_diagnostic_status(TerminalFailureText(
        "⚠️ Model produced reasoning but no visible response after all retries. Returning empty."
    ))
    return "(empty)"


def housekeeping_reply_line(agent: Any) -> Optional[str]:
    """The line written beside a housekeeping-only tool round (think blocks stripped), the turn's
    reply when the follow-up adds nothing; None when there is none (substantive tools mean it was
    narration)."""
    fallback = getattr(agent, '_last_content_with_tools', None)
    if not (fallback and getattr(agent, '_last_content_tools_all_housekeeping', False)):
        return None
    return _sanitize_surrogates(agent._strip_think_blocks(fallback).strip())


def take_housekeeping_reply_line(agent: Any) -> Optional[str]:
    """Consume ``housekeeping_reply_line`` as the turn's final response."""
    final_response = housekeeping_reply_line(agent)
    if final_response is None or notice_silence_marker(agent, final_response):
        return None
    agent._last_content_with_tools = None
    agent._last_content_tools_all_housekeeping = False
    # Do NOT modify the assistant message content (injected text poisoned history).
    # The final IS the response streamed before the housekeeping tool: name that identity
    # so a client settles the text it already shows instead of painting it a second time.
    # A held turn never showed it: its rewrite goes out as a new final.
    from agent.reply_delivery import reply_held
    if not reply_held(agent):
        agent._response_was_previewed = True
        agent._reused_response_text = final_response
    return final_response


def _partial_stream_reply(agent: Any) -> Optional[str]:
    """The visible text streamed before the connection died, as the turn's reply; None if none."""
    partial = getattr(agent, "_current_streamed_assistant_text", "") or ""
    recovered = agent._strip_think_blocks(partial).strip() if partial else ""
    if not recovered or notice_silence_marker(agent, recovered):
        return None
    logger.info("Partial stream content delivered (%d chars) — using as final response", len(recovered))
    agent._emit_diagnostic_status("↻ Stream interrupted — using delivered content " "as final response")
    # A streamed fragment isn't a confirmed preview: gateway fallback delivery
    # sends the text plus the abnormal-turn explanation.
    agent._response_was_previewed = False
    return recovered


def recover_empty_response(
    agent: Any, assistant_message: Any, response: Any, finish_reason: str, *, final_response: Any,
    messages: list[dict[str, Any]], api_messages: Any, conversation_history: Any,
    active_system_prompt: Any, api_call_count: int, turn_exit_reason: Any,
    preflight_compression_blocked: bool,
) -> EmptyResponseVerdict:
    """Recover without storing failed reasoning or synthetic conversation turns."""
    from agent.conversation_loop import (
        _CODEX_INCOMPLETE_NUDGE, _EMPTY_TOOL_RESPONSE_NUDGE,
    )

    _turn_exit_reason = turn_exit_reason
    _preflight_compression_blocked = preflight_compression_blocked

    def _verdict(action: str, result: Optional[dict[str, Any]] = None) -> EmptyResponseVerdict:
        if action == "continue":
            # Retried without appending this reply: its output must not stay in the context anchor.
            release_discarded_reply(agent, messages)
        return EmptyResponseVerdict(
            action=action, result=result, final_response=final_response,
            turn_exit_reason=_turn_exit_reason, active_system_prompt=active_system_prompt,
            preflight_compression_blocked=_preflight_compression_blocked,
            api_call_count=api_call_count,
        )

    # Partial stream recovery: content streamed before the connection died becomes the
    # final response instead of fallback or retries.
    if (_recovered := _partial_stream_reply(agent)) is not None:
        _turn_exit_reason = "partial_stream_recovery"
        final_response = _recovered
        return _verdict("break")

    # Prior turn had real content + ONLY housekeeping tools: model is done, reuse it.
    # With substantive tools it was mid-task narration and the empty reply is a choke;
    # let the post-tool nudge handle it.
    if (final := take_housekeeping_reply_line(agent)) is not None:
        _turn_exit_reason = "fallback_prior_turn_content"
        logger.info("Empty follow-up after tool calls — using prior turn content as final response")
        agent._emit_diagnostic_status("↻ Empty response after tool calls — using earlier content as final answer")
        agent._empty_content_retries = 0
        final_response = final
        return _verdict("break")

    # Post-tool-call empty (no prior content, or only mid-task narration): nudge once.
    _prior_was_tool = _current_turn_had_tool(agent, messages)
    # Ollama and other open models put reasoning tags (<think>/<thought>/<mm:think>) in content,
    # not reasoning_content, so detect using the shared reasoning-only stripper (ignoring malformed
    # <tool_call> blocks).
    _raw_final = final_response or ""
    _has_inline_thinking = bool(
        _INLINE_THINK_RE.search(_raw_final)
        or (bool(_raw_final.strip()) and not _strip_reasoning_only(_raw_final).strip())
    )
    _has_structured = bool(
        getattr(assistant_message, "reasoning", None)
        or getattr(assistant_message, "reasoning_content", None)
        or getattr(assistant_message, "reasoning_details", None)
        or getattr(assistant_message, "codex_reasoning_items", None)
        or _has_inline_thinking
    )
    # On a settled machinery notice with no prior mid-task narration, route a reasoning-only
    # blank to the thinking reminder first instead of setting _post_tool_empty_retried (which
    # would block quiet settlement on the follow-up).
    _settled_reasoning_notice = (
        _settled_notice(agent)
        and _has_structured
        and not agent._last_content_with_tools
    )
    if (
        _prior_was_tool
        and not getattr(agent, "_post_tool_empty_retried", False)
        and not _has_inline_thinking
        and not _settled_reasoning_notice
    ):
        agent._post_tool_empty_retried = True
        # Clear stale narration so it doesn't resurface on a later empty response.
        agent._last_content_with_tools = None
        agent._last_content_tools_all_housekeeping = False
        logger.info("Empty response after tool calls — nudging model " "to continue processing")
        agent._buffer_diagnostic_status("⚠️ Model returned empty after tool calls — " "nudging to continue")
        agent._empty_response_retry_hint = _EMPTY_TOOL_RESPONSE_NUDGE
        final_response = None
        return _verdict("continue")

    # A thinking-only assistant prefill is stripped by the send-time sanitizer, making
    # that retry byte-identical. Send a completion reminder on the input instead.
    if _has_structured and agent._thinking_prefill_retries < 2:
        agent._thinking_prefill_retries += 1
        logger.info(
            "Thinking-only response (no visible content) — requesting completion (%d/2)",
            agent._thinking_prefill_retries,
        )
        agent._buffer_diagnostic_status(
            f"↻ Thinking-only response — requesting completion ({agent._thinking_prefill_retries}/2)"
        )
        agent._empty_response_retry_hint = _CODEX_INCOMPLETE_NUDGE
        final_response = None
        return _verdict("continue")

    # Empty-response retries: truly empty replies AND reasoning-only replies after
    # completion-reminder exhaustion.
    _truly_empty = not agent._strip_think_blocks(final_response).strip()
    _empty_candidate = _truly_empty and (not _has_structured or agent._thinking_prefill_retries >= 2)
    action, interrupt_result, _deterministic_empty = _retry_empty(
        agent, response, finish_reason, _empty_candidate, messages=messages,
        conversation_history=conversation_history, api_call_count=api_call_count,
        observed_generation=_has_structured,
    )
    if action is not None:
        return _verdict(action, interrupt_result)

    if _truly_empty and _deterministic_empty:
        logger.warning(
            "Repeated empty response detected (model=%s provider=%s finish_reason=%s) — "
            "skipping remaining retries",
            agent.model, agent.provider, finish_reason,
        )
        agent._buffer_diagnostic_status(
            "⚠️ Model is repeatedly returning empty content — skipping further retries "
            "to avoid repeat charges"
        )

    # Exhausted retries — try the next provider in the chain before "(empty)".
    if _truly_empty and agent._fallback_chain:
        logger.warning(
            "Empty response after %d retries — attempting fallback (model=%s, provider=%s)",
            agent._empty_content_retries, agent.model, agent.provider,
        )
        agent._buffer_diagnostic_status("⚠️ Model returning empty responses — " "switching to fallback provider...")
        if agent._try_activate_fallback():
            agent._empty_content_retries = 0
            agent._buffer_diagnostic_status(f"↻ Switched to fallback: {agent.model} " f"({agent.provider})")
            logger.info(
                "Fallback activated after empty responses: now using %s on %s",
                agent.model, agent.provider,
            )
            # OUTER loop: `continue` re-runs preflight against the fallback's window;
            # `break` would end the turn without calling the fallback.
            _preflight_compression_blocked = False
            # The fallback hop is a provider switch, not a model turn: refund the empty
            # call so a mid-turn fallback doesn't eat the iteration budget (#77305).
            api_call_count = _refund_api_call(agent, api_call_count)
            return _verdict("continue")

    _turn_exit_reason = "empty_response_exhausted"
    final_response = _terminal_empty(agent, assistant_message, finish_reason, messages)
    return _verdict("break")
