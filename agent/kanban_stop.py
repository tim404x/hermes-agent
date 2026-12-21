"""Turn-end guard for kanban workers, which must end with a terminal board tool that hands
the card to whoever owns it next (``kanban_complete``, ``kanban_block``,
``kanban_request_review``, ``kanban_request_changes``). Some models narrate the next step
and stop with no tool calls; Hermes treats that as a clean exit → ``rc=0`` → dispatcher
``protocol_violation``. Policy-only: return a bounded synthetic nudge so the loop continues
instead of exiting.
"""

from __future__ import annotations

import json
import os
from typing import Any, Iterable, Optional

from agent.delegation_context import owned_kanban_task


# Every tool that ends this worker's responsibility for the card, not just the two that
# close it out: ``kanban_request_review`` moves it to ``review`` (hermes_cli/goals/kanban_loop.py's continuation /
# finalize prompts tell builders to call it) and ``kanban_request_changes`` returns it to
# ``ready`` (the sdlc-review skill tells reviewers to). Nudging after either asks a worker
# that did the right thing to ``kanban_complete`` a card it must not close.
_TERMINAL_KANBAN_TOOLS = frozenset({
    "kanban_complete",
    "kanban_block",
    "kanban_schedule",
    "kanban_request_review",
    "kanban_request_changes",
})

_DEFAULT_MAX_ATTEMPTS = 2


def kanban_stop_nudge_enabled() -> bool:
    """On when ``HERMES_KANBAN_TASK`` is set for the dispatcher-owned worker, unless
    ``HERMES_KANBAN_STOP_NUDGE`` disables it. In-process delegate_task children and cron runs
    inherit the env var but own no board task and carry no kanban toolset."""
    if (os.environ.get("HERMES_KANBAN_STOP_NUDGE") or "").strip().lower() in {"0", "false", "no", "off"}:
        return False
    return bool(owned_kanban_task())


def _tool_call_name(tc: Any) -> str:
    """Tool name from a dict or object tool call (``function.name`` first, then ``name``)."""
    if isinstance(tc, dict):
        fn = tc.get("function")
        return str((fn.get("name") if isinstance(fn, dict) else tc.get("name")) or "")
    fn = getattr(tc, "function", None)
    return str((getattr(fn, "name", "") if fn is not None else getattr(tc, "name", "")) or "")


def peer_worker() -> bool:
    task = owned_kanban_task()
    return bool(task and os.getenv("HERMES_KANBAN_PEER_TASK") == task)


def worker_guidance(default: str) -> str:
    if not peer_worker():
        return default
    return (
        "# Peer Kanban worker protocol\nFirst call swarm_board(action='read'). Read the goal, log and "
        "file manifest. Use only your own $HERMES_KANBAN_WORKSPACE linked checkout. Never write "
        "outside your manifest. The verifier checks the submitted commit independently. Coordinate "
        "only on swarm_board. Use kanban_heartbeat during long work. End a turn with one standalone "
        "handoff, verified, or escalate call with the latest seen cursor. A successful park ends the "
        "claim: stop, no polling. If displaced, escalate your last progress to yield. Only the "
        "coordinator may kanban_complete after checking the outcome or kanban_block for human input. "
        "Never enter same-card review or use ordinary schedule for peer waits."
    )


def _park_receipt(content) -> bool:
    try:
        obj = json.loads(content)
        if isinstance(obj, dict) and isinstance(obj.get("content"), list) and not obj.get("isError"):
            items = obj["content"]
            if len(items) != 1 or not isinstance(items[0], dict):
                return False
            obj = json.loads(items[0].get("text"))
    except (ValueError, TypeError, RecursionError):
        return False
    return isinstance(obj, dict) and obj.get("ok") is True and obj.get("peer_parked") is True


def peer_parked(messages) -> bool:
    """Accept only the named tool's successful receipt, not a read or a pasted log."""
    ids = set()
    for msg in messages:
        if msg.get("role") == "assistant":
            ids = {tc["id"] for tc in msg.get("tool_calls") or []
                   if isinstance(tc, dict) and tc.get("id") and _tool_call_name(tc) in
                   ("swarm_board", "mcp.hermes-tools.swarm_board")}
        elif msg.get("role") == "tool" and (msg.get("name") == "swarm_board" or msg.get("tool_call_id") in ids):
            if _park_receipt(msg.get("content")):
                return True
    return False


def session_called_kanban_terminal(messages: Iterable[dict] | None) -> bool:
    """True if this conversation already invoked a terminal kanban tool."""
    rows = [msg for msg in messages or () if isinstance(msg, dict)]
    if peer_parked(rows):
        return True
    for msg in rows:
        role = msg.get("role")
        if role == "assistant" and any(
            _tool_call_name(tc) in _TERMINAL_KANBAN_TOOLS for tc in msg.get("tool_calls") or []
        ):
            return True
        if role == "tool" and str(msg.get("name") or "") in _TERMINAL_KANBAN_TOOLS:
            return True
    return False


def build_kanban_stop_nudge(
    *,
    messages: Iterable[dict] | None = None,
    attempts: int = 0,
    max_attempts: int = _DEFAULT_MAX_ATTEMPTS,
    task_id: Optional[str] = None,
) -> Optional[str]:
    """Synthetic follow-up when a kanban worker exits without a terminal tool; ``None`` when
    the guard should not fire (not a kanban worker, already completed/blocked, budget exhausted)."""
    if (
        not kanban_stop_nudge_enabled()
        or attempts >= max_attempts
        or session_called_kanban_terminal(messages)
    ):
        return None

    tid = (task_id or os.environ.get("HERMES_KANBAN_TASK") or "").strip() or "this task"
    if peer_worker():
        return "[System: peer claim still open. Reread swarm_board and follow the peer handoff protocol.]"
    # The transcript is the status source: this text is only reached when the session made no
    # handoff call, so it never tells a worker to close a card it already sent to review.
    return (
        "[System: You are a Hermes kanban worker. A plain-text reply is NOT a "
        "terminal state for the board.\n\n"
        f"Task `{tid}` has not been handed off: this session made no terminal board "
        "call (`kanban_complete` / `kanban_request_review` / `kanban_block`). Ending now "
        "causes a protocol violation (clean exit with the card still `running`).\n\n"
        "Do this immediately in your next response — do not narrate intent:\n"
        "1. Finish any remaining deliverable (write the required file(s) now).\n"
        "2. Call `kanban_complete(summary=..., artifacts=[...])` if the work is done "
        "and needs no review, `kanban_request_review(summary=...)` if it is a code "
        "change that needs same-card review, OR `kanban_block(reason=...)` if you are "
        "blocked. Reviewers approve with `kanban_complete` or send the card back with "
        "`kanban_request_changes(reason=...)`.\n\n"
        "Never end a turn with only a promise of future action. Repeated "
        "protocol violations will block this task and require manual intervention.]"
    )


__all__ = ["build_kanban_stop_nudge", "kanban_stop_nudge_enabled", "session_called_kanban_terminal"]
