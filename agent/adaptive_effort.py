"""Adaptive per-hop reasoning effort selection (Wave 4A).

Steps down configured ``high``/``xhigh`` reasoning effort on mechanical intermediate
read-only tool-continuation hops and trivial status turns while preserving full
configured effort on planning, coding/writes, error recovery, external sends,
money/legal/security turns, and final synthesis.

Hard safety & quality invariants:
- Opt-in via ``agent.adaptive_effort.enabled`` (default ``False`` in upstream
  defaults; enabled in profile configs).
- Default hard floor is ``"medium"`` (empirically verified on live Vertex
  ``google/gemini-4-neon`` ~22.5k & ~160k cached contexts: ``medium`` beats
  ``low`` on TTFT, total latency, cache hit rate, and parallel tool batching,
  and avoids 3rd-tier Vertex implicit-cache sharding).
- ``"none"`` and ``"minimal"`` are ALWAYS forbidden by adaptive step-down.
- ``"low"`` is permitted ONLY when explicitly opted into via both
  ``min_effort: "low"`` AND ``readonly_hop_effort: "low"``, and STRICTLY on
  pure mechanical read-only tool-continuation hops — never on Hop 0, never on
  non-read-only/coding/synthesis/high-stakes hops.
- Never raises effort above the user's configured ``agent.reasoning_config``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

from agent.reasoning_effort import EFFORT_LADDER

# Allowed adaptive step-down targets (``none`` and ``minimal`` are strictly forbidden).
_ALLOWED_STEPDOWN_EFFORTS = frozenset({"low", "medium"})
_DEFAULT_MIN_EFFORT = "medium"
_DEFAULT_READONLY_HOP_EFFORT = "medium"
_DEFAULT_MAX_COMPLEX_READ_HOPS = 4
_VERTEX_LARGE_CONTEXT_TOKENS = 100_000

# Strictly pure read-only / inspection / discovery built-in tools.
# Any tool NOT matching this set (or the read-only MCP prefix allowlist below)
# is treated as mutating/substantive and keeps full configured effort.
READ_ONLY_MECHANICAL_TOOLS: frozenset[str] = frozenset(
    {
        "read_file",
        "search_files",
        "web_search",
        "web_extract",
        "skills_list",
        "skill_view",
        "tool_search",
        "tool_describe",
        "session_search",
        "kanban_show",
        "kanban_attachments",
        "kanban_heartbeat",
        "todo_list",
        "process_list",
    }
)

# Pure read-only verb prefixes on deferred MCP / connector tool names:
# e.g. ``mcp__notion__notion_search``, ``mcp__mercury__getAccount``, ``mcp__gbrain__list_pages``.
_READ_ONLY_MCP_ACTION_RE = re.compile(
    r"^(?:mcp|connectors)__[a-z0-9_-]+__(?:[a-z0-9]+_)?(?:"
    r"get|list|search|read|describe|query|retrieve|find|fetch|view|resolve|ping|check|inspect|status|show"
    r")(?:$|_|[A-Z])"
)

# High-stakes keywords: external sends, money/finance, legal/compliance, security/auth,
# destructive ops, deploys/restarts, or explicit deep-thinking asks.
_HIGH_STAKES_RE = re.compile(
    r"\b(?:"
    r"send|reply|email|gmail|slack|whatsapp|linkedin|imessage|dm|outbox|broadcast|"
    r"wire|invoice|payment|payout|budget|mercury|stripe|porter|tax|safe|cap\s*table|payroll|reimburse|"
    r"contract|sow|nda|legal|counsel|visa|compliance|license|"
    r"password|secret|token|credential|oauth|rotate|security|auth|1password|"
    r"delete|remove|drop|purge|wipe|rm\s+-rf|truncate|destroy|"
    r"deploy|release|restart|reload|migration|rollback|"
    r"think|deep\s+research|full\s+research|adversarial|postmortem|architecture"
    r")\b",
    re.IGNORECASE,
)

# Substantive engineering/planning/synthesis cues that merit full configured effort on Hop 0
# (and limit read-only step-downs before restoring high for synthesis).
_COMPLEX_TASK_RE = re.compile(
    r"\b(?:"
    r"implement|build|create|write|edit|patch|fix|refactor|debug|design|architect|"
    r"plan|spec|review|audit|benchmark|optimize|compare|analyze|analyse|diagnose|"
    r"investigate|synthesize|summarize\s+all|draft|rewrite|migrate|upgrade|pr\s*#?\d+"
    r")\b",
    re.IGNORECASE,
)

# Tool result error indicators — any match restores full configured effort on the next hop.
_TOOL_ERROR_KEY_RE = re.compile(
    r'"(?:error|traceback)"\s*:\s*(?!null\b|false\b|""\s*[,}])'
    r'|"success"\s*:\s*false\b'
    r'|"not_found"\s*:\s*true\b'
    r'|"exit_code"\s*:\s*(?!0\b)-?\d+',
    re.IGNORECASE,
)


@dataclass(frozen=True)
class HopContext:
    """Factual summary of the current turn's tool execution history."""

    completed_tool_rounds: int
    last_hop_tools: tuple[str, ...]
    last_hop_had_error: bool
    turn_has_mutating_tool: bool


def _effort_rank(effort: Optional[str]) -> int:
    if not effort:
        return -1
    norm = str(effort).strip().lower()
    if norm == "max":
        return len(EFFORT_LADDER)
    try:
        return EFFORT_LADDER.index(norm)
    except ValueError:
        return -1


def _normalize_stepdown_level(raw: Any, *, default: str) -> str:
    """Clamp adaptive target/floor strictly to ``{"low", "medium"}`` (never ``none``/``minimal``)."""
    val = str(raw or "").strip().lower()
    if val in _ALLOWED_STEPDOWN_EFFORTS:
        return val
    return default


def is_read_only_mechanical_tool(tool_name: str) -> bool:
    """Return True iff *tool_name* is a strictly read-only mechanical inspection tool."""
    if not tool_name:
        return False
    name = str(tool_name).strip()
    if name in READ_ONLY_MECHANICAL_TOOLS:
        return True
    return bool(_READ_ONLY_MCP_ACTION_RE.match(name))


def _extract_effective_tool_names(tool_calls: Any) -> list[str]:
    """Return concrete tool names invoked in *tool_calls*, unwrapping deferred ``tool_call`` batches."""
    if not isinstance(tool_calls, Sequence) or isinstance(tool_calls, (str, bytes)):
        return []
    names: list[str] = []
    for tc in tool_calls:
        if isinstance(tc, Mapping):
            fn = tc.get("function") or {}
            tname = str(fn.get("name") or tc.get("name") or "").strip()
            raw_args = fn.get("arguments")
        else:
            fn = getattr(tc, "function", None)
            tname = str(getattr(fn, "name", None) or getattr(tc, "name", "") or "").strip()
            raw_args = getattr(fn, "arguments", None)
        if not tname:
            continue
        if tname == "tool_call":
            # Unwrap deferred tool_call invocations; if unparseable or empty, keep "tool_call"
            # (fail-closed: treated as non-read-only).
            inner = _unwrap_deferred_tool_call_names(raw_args)
            if inner:
                names.extend(inner)
            else:
                names.append("tool_call")
        else:
            names.append(tname)
    return names


def _unwrap_deferred_tool_call_names(raw_args: Any) -> list[str]:
    parsed = raw_args
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
        except Exception:
            return []
    if not isinstance(parsed, Mapping):
        return []
    calls = parsed.get("calls")
    if not isinstance(calls, list) or not calls:
        return []
    out: list[str] = []
    for entry in calls:
        if isinstance(entry, Mapping) and isinstance(entry.get("name"), str) and entry["name"].strip():
            out.append(entry["name"].strip())
        else:
            return []  # Fail closed if any entry lacks a valid tool name
    return out


def _tool_result_indicates_error(content: Any) -> bool:
    """Fail-closed check whether a tool result message reports an error or failure."""
    if isinstance(content, list):
        text = "\n".join(
            str(part.get("text") or "") for part in content if isinstance(part, Mapping)
        )
    elif isinstance(content, str):
        text = content
    else:
        return False
    if not text:
        return False
    head = text[:2048]
    if _TOOL_ERROR_KEY_RE.search(head):
        return True
    lowered = head.lstrip().lower()
    if lowered.startswith(("error:", "traceback (most recent call last):", "tool error")):
        return True
    return False


def _flatten_user_text(user_message: Any) -> str:
    if isinstance(user_message, str):
        return user_message.strip()
    if isinstance(user_message, list):
        parts = [
            str(p.get("text") or "").strip()
            for p in user_message
            if isinstance(p, Mapping) and p.get("type") == "text"
        ]
        return "\n".join(p for p in parts if p)
    return ""


def _is_trivial_hop0_prompt(text: str) -> bool:
    """True for short, non-code, non-high-stakes greetings/status/lookup asks."""
    if not text or len(text) > 140:
        return False
    if "```" in text or "\n\n" in text:
        return False
    if _HIGH_STAKES_RE.search(text) or _COMPLEX_TASK_RE.search(text):
        return False
    return True


def inspect_turn_hop_context(
    messages: Sequence[Mapping[str, Any]],
    current_turn_user_idx: int,
) -> HopContext:
    """Inspect the active turn slice of *messages* to classify the upcoming API hop."""
    if not messages:
        return HopContext(0, (), False, False)
    start = max(0, min(int(current_turn_user_idx or 0), len(messages)))
    turn_slice = messages[start:]

    completed_rounds = 0
    turn_has_mutating = False
    last_tools: tuple[str, ...] = ()
    last_had_error = False

    idx = 0
    n = len(turn_slice)
    while idx < n:
        msg = turn_slice[idx]
        if isinstance(msg, Mapping) and msg.get("role") == "assistant" and msg.get("tool_calls"):
            tools = tuple(_extract_effective_tool_names(msg.get("tool_calls")))
            if any(not is_read_only_mechanical_tool(t) for t in tools):
                turn_has_mutating = True
            # Collect immediately following tool result rows for this assistant round.
            j = idx + 1
            round_error = False
            saw_tool_result = False
            while j < n and isinstance(turn_slice[j], Mapping) and turn_slice[j].get("role") == "tool":
                saw_tool_result = True
                if _tool_result_indicates_error(turn_slice[j].get("content")):
                    round_error = True
                j += 1
            if saw_tool_result:
                completed_rounds += 1
                last_tools = tools
                last_had_error = round_error
            idx = j
            continue
        idx += 1

    return HopContext(
        completed_tool_rounds=completed_rounds,
        last_hop_tools=last_tools,
        last_hop_had_error=last_had_error,
        turn_has_mutating_tool=turn_has_mutating,
    )


def _read_adaptive_effort_config(agent: Any) -> dict[str, Any]:
    """Read ``agent.adaptive_effort`` config (explicit agent attribute wins over config.yaml)."""
    override = getattr(agent, "_adaptive_effort_config", None)
    if isinstance(override, Mapping):
        return dict(override)
    cached = getattr(agent, "_cached_adaptive_effort_config", None)
    if isinstance(cached, Mapping):
        return dict(cached)
    try:
        from hermes_cli.config import load_config_readonly

        cfg = load_config_readonly() or {}
        raw = (cfg.get("agent") or {}).get("adaptive_effort")
        result = dict(raw) if isinstance(raw, Mapping) else {}
    except Exception:
        result = {}
    try:
        agent._cached_adaptive_effort_config = result
    except Exception:
        pass
    return result


def record_warm_effort_level(agent: Any, reasoning_config: Optional[Mapping[str, Any]]) -> None:
    """Record the wire effort level used on a request so Vertex cache-shard guards stay accurate."""
    if not isinstance(reasoning_config, Mapping) or reasoning_config.get("enabled") is False:
        return
    effort = str(reasoning_config.get("effort") or "").strip().lower()
    if not effort:
        return
    warm = getattr(agent, "_adaptive_warm_levels", None)
    if not isinstance(warm, set):
        warm = set()
        try:
            agent._adaptive_warm_levels = warm
        except Exception:
            return
    warm.add(effort)


def resolve_adaptive_hop_effort(
    agent: Any,
    *,
    messages: Sequence[Mapping[str, Any]],
    current_turn_user_idx: int,
    original_user_message: Any,
    approx_tokens: int = 0,
) -> Optional[dict[str, Any]]:
    """Return a per-hop ``reasoning_config`` override dict, or ``None`` to keep configured effort.

    Never mutates ``agent.reasoning_config``. Never raises effort above configured.
    Never returns ``none`` or ``minimal``. Enforces ``medium`` default hard floor.
    """
    adaptive_cfg = _read_adaptive_effort_config(agent)
    if not adaptive_cfg.get("enabled", False):
        return None

    base_rc = getattr(agent, "reasoning_config", None)
    if not isinstance(base_rc, Mapping) or base_rc.get("enabled") is False:
        return None

    configured_effort = str(base_rc.get("effort") or "").strip().lower()
    configured_rank = _effort_rank(configured_effort)
    if configured_rank < _effort_rank("medium"):
        # Already at or below low/none: never raise and never step down further.
        return None

    min_effort = _normalize_stepdown_level(
        adaptive_cfg.get("min_effort"), default=_DEFAULT_MIN_EFFORT
    )
    readonly_effort = _normalize_stepdown_level(
        adaptive_cfg.get("readonly_hop_effort"), default=_DEFAULT_READONLY_HOP_EFFORT
    )
    # Clamp readonly_effort >= min_effort (hard floor cannot be bypassed).
    if _effort_rank(readonly_effort) < _effort_rank(min_effort):
        readonly_effort = min_effort

    # Non-readonly / Hop-0 floor is ALWAYS at least "medium" even if user opted into
    # min_effort="low" for pure mechanical read-only continuation hops.
    general_floor = "medium"

    user_text = _flatten_user_text(original_user_message)
    if _HIGH_STAKES_RE.search(user_text):
        return None

    hop = inspect_turn_hop_context(messages, current_turn_user_idx)
    provider = str(getattr(agent, "provider", "") or "").strip().lower()
    warm_levels = getattr(agent, "_adaptive_warm_levels", None)
    if not isinstance(warm_levels, set):
        warm_levels = set()

    target_effort: Optional[str] = None
    if hop.completed_tool_rounds == 0:
        # Hop 0: keep HIGH/XHIGH for any substantive/planning prompt; only step down to
        # MEDIUM on trivial/short greetings or quick status lookups.
        if _is_trivial_hop0_prompt(user_text):
            # Vertex implicit prompt cache is sharded by thinking_level: on >=100k contexts
            # where configured effort is already warm and medium is cold, avoid eating a
            # 160k cold cache miss for a single short status reply.
            if (
                provider == "vertex"
                and int(approx_tokens or 0) >= _VERTEX_LARGE_CONTEXT_TOKENS
                and configured_effort in warm_levels
                and general_floor not in warm_levels
            ):
                return None
            target_effort = general_floor
    else:
        # Tool-continuation hop (iteration >= 1):
        # Restore full configured HIGH/XHIGH on errors, after any mutating/coding/send tool,
        # or if last hop had no identifiable pure read-only tools.
        if hop.last_hop_had_error or hop.turn_has_mutating_tool or not hop.last_hop_tools:
            return None
        if not all(is_read_only_mechanical_tool(t) for t in hop.last_hop_tools):
            return None
        # For complex analysis/architecture prompts, restore configured HIGH after
        # max_complex_read_hops so deep final synthesis runs at full reasoning.
        max_complex_hops = int(adaptive_cfg.get("max_complex_read_hops", _DEFAULT_MAX_COMPLEX_READ_HOPS) or _DEFAULT_MAX_COMPLEX_READ_HOPS)
        if _COMPLEX_TASK_RE.search(user_text) and hop.completed_tool_rounds > max_complex_hops:
            return None
        target_effort = readonly_effort

    if not target_effort:
        return None
    # Strictly step-down only: never raise or emit a no-op identical override.
    if _effort_rank(target_effort) >= configured_rank:
        return None

    override_rc = dict(base_rc)
    override_rc["effort"] = target_effort
    return override_rc
