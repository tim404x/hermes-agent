"""Adaptive per-hop reasoning effort selection (Wave 4A).

Steps down configured ``high``/``xhigh`` reasoning effort on verified trivial
Hop-0 status/lookup turns and mechanical intermediate read-only tool-continuation
hops while preserving full configured effort on planning, coding/writes,
comparisons/synthesis, error recovery, external sends, money/legal/security
turns, and mid-turn high-stakes steers.

Hard safety & quality invariants:
- Opt-in via ``agent.adaptive_effort.enabled: true`` (strict boolean; default
  ``False`` in upstream defaults, enabled in profile configs).
- Default hard floor is ``"medium"``, verified against the actual provider wire
  mapping (e.g., Gemini 3 Pro maps ``medium`` -> wire ``low``, so it retains
  configured ``high`` unless ``low`` is explicitly opted in for a pure read-only
  continuation hop).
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
_DEFAULT_MAX_COMPLEX_READ_HOPS: Optional[int] = None  # unlimited unless explicitly configured
_VERTEX_LARGE_CONTEXT_TOKENS = 100_000

# Strictly pure read-only / inspection / discovery built-in tools (zero side effects).
# Note: ``kanban_heartbeat`` mutates claim state and is excluded; ``todo_list`` and
# ``process_manage`` are checked by argument below.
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
        "vision_analyze",
        "kanban_show",
        "kanban_list",
        "kanban_attachments",
        "process_list",
    }
)
_READ_ONLY_PROCESS_MANAGE_ACTIONS: frozenset[str] = frozenset({"list", "poll", "log"})

# High-stakes keywords: external sends, money/finance, legal/compliance, security/auth,
# destructive ops, deploys/restarts, or explicit deep-thinking asks.
# Applied to Hop-0 / mutating / synthesis hops (and caps high-stakes read-only continuations
# at "medium" rather than "low"). Deliberately excludes generic engineering words (token,
# release, adversarial, wire, safe, contract, budget) and shell positional variables ($0..$9, foo$1).
_HIGH_STAKES_RE = re.compile(
    r"(?:(?<!\w)\$\s*(?:0\.\d{2}|[1-9]\d+(?:,\d{3})*(?:\.\d{1,2})?(?:[kmb])?|"
    r"[1-9](?:,\d{3})+(?:\.\d{1,2})?|[1-9]\.\d{1,2}(?:[kmb])?|[1-9][kmb])\b|\b(?:"
    r"send|reply|email|gmail|slack|whatsapp|linkedin|imessage|dm|outbox|broadcast|"
    r"transfer|pay|paid|invoice|payment|payout|mercury|stripe|porter|"
    r"tax|cap\s*table|payroll|reimburse|usd|brl|eur|dollar|dollars|"
    r"sow|nda|legal|counsel|visa|compliance|license|"
    r"password|secret|credential|oauth|rotate|security|auth|1password|"
    r"delete|remove|drop|purge|wipe|rm\s+-rf|truncate|destroy|"
    r"deploy|restart|reload|migration|rollback|"
    r"think|deep\s+research|full\s+research|postmortem|architecture"
    r")\b)",
    re.IGNORECASE,
)

# Write / coding / comparison / synthesis tasks: keeps Hop-0 planning at full configured effort
# (pure read-only continuation hops still step down while gathering context).
_WRITE_OR_SYNTHESIS_RE = re.compile(
    r"\b(?:"
    r"implement|build|create|write|edit|patch|fix|refactor|debug|design|architect|"
    r"rename|move|update|modify|change|replace|revert|"
    r"plan|spec|review|audit|benchmark|optimize|compare|contrast|analyze|analyse|"
    r"diagnose|investigate|synthesize|summarize\s+all|draft|rewrite|migrate|upgrade|"
    r"prevent|cause|caused|outage|incident|why|explain|recurrence|pr\s*#?\d+"
    r")\b",
    re.IGNORECASE,
)

# Positive allowlist for trivial Hop-0 prompts (greetings, acks, short status/fact lookups).
# Unknown short imperatives (e.g. "Transfer $5,000 to Alice" or "Approve Bob's request")
# do NOT match and therefore default safely to full configured effort.
_TRIVIAL_GREETING_RE = re.compile(
    r"^(?:hi|hello|hey|yo|sup|gm|good\s+(?:morning|afternoon|evening)|thanks|thank\s+you|thx|ok|okay|ping|test|status)\b[\s!?.]*$",
    re.IGNORECASE,
)
_TRIVIAL_LOOKUP_RE = re.compile(
    r"^(?:what(?:'s|\s+is|\s+are|\s+port|\s+version|\s+file|\s+path|\s+time|\s+the\s+status)?|"
    r"which\s+(?:file|method|function|class|port|branch|model|bot|service|url|line)|"
    r"where\s+(?:is|are|does)|"
    r"when\s+(?:did|was|is)|"
    r"who\s+(?:owns|runs|is)|"
    r"how\s+(?:many|much|big|long)|"
    r"is\s+(?:the\s+)?[a-z0-9_.-]+\s+(?:running|active|up|enabled|installed|passing|clean|live)|"
    r"(?:hey|hi),?\s+(?:quick\s+|what(?:'s|\s+is)\s+the\s+)?status|"
    r"quick\s+status|check\s+(?:the\s+)?status|show\s+(?:me\s+)?(?:the\s+)?status)\b",
    re.IGNORECASE,
)

# Fallback regex for non-JSON / truncated tool output only (structured JSON parsing runs first).
# Uses (?=\S) after \s* so the regex engine can NEVER backtrack across whitespace after ':'
# and falsely treat `{"error": null}` / `{"error": false}` / `{"error": ""}` as an error.
_TOOL_ERROR_KEY_RE = re.compile(
    r'"(?:error|traceback)"\s*:\s*(?=\S)(?!null\b|false\b|""\s*[,}])'
    r'|"errors"\s*:\s*(?:\{[^}]+\}|\[[^\]]+\])'
    r'|"not_found"\s*:\s*(?:true\b|\[[^\]]+\])'
    r'|"success"\s*:\s*false\b'
    r'|"exit_code"\s*:\s*(?=\S)(?!0\b)-?\d+',
    re.IGNORECASE,
)


@dataclass(frozen=True)
class HopContext:
    """Factual summary of the current turn's tool execution history and steers."""

    completed_tool_rounds: int
    last_hop_tools: tuple[tuple[str, Any], ...]
    last_hop_had_error: bool
    turn_has_mutating_tool: bool
    has_trailing_user_steer: bool
    latest_user_text: str
    all_user_texts: tuple[str, ...]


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


_INVALID_INT = object()


def _parse_non_negative_int(raw: Any, *, default: Optional[int]) -> Any:
    """Parse a non-negative int while preserving ``0`` and ``None`` default; returns ``_INVALID_INT`` on bad input."""
    if raw is None:
        return default
    if isinstance(raw, bool):
        return _INVALID_INT
    if isinstance(raw, int):
        return raw if raw >= 0 else _INVALID_INT
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return default
        try:
            val = int(stripped)
            return val if val >= 0 else _INVALID_INT
        except ValueError:
            return _INVALID_INT
    return _INVALID_INT


def _parse_json_mapping(raw_args: Any) -> Optional[Mapping[str, Any]]:
    if isinstance(raw_args, Mapping):
        return raw_args
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, Mapping):
                return parsed
        except Exception:
            return None
    return None


def _mcp_tool_is_trusted_read_only(tool_name: str) -> bool:
    """Check MCP's fail-closed read-only policy (trusted server + readOnlyHint=True)."""
    if not tool_name.startswith("mcp__"):
        return False
    parts = tool_name.split("__", 2)
    if len(parts) != 3:
        return False
    _, server_name, raw_tool = parts
    if not server_name or not raw_tool:
        return False
    try:
        from tools.mcp.policy import _tool_is_read_only

        return bool(_tool_is_read_only(server_name, raw_tool))
    except Exception:
        return False


def is_read_only_mechanical_tool(tool_name: str, raw_args: Any = None) -> bool:
    """Return True iff *(tool_name, raw_args)* is a strictly read-only mechanical tool call."""
    if not tool_name:
        return False
    name = str(tool_name).strip()
    if name in READ_ONLY_MECHANICAL_TOOLS:
        return True
    if name == "todo_list":
        # todo_list mutates state whenever `todos` is passed (including `todos: []`, which clears
        # the list and increments its revision). Only reading with todos absent/None is read-only.
        parsed = _parse_json_mapping(raw_args)
        if parsed is None:
            return False  # fail closed if args unreadable
        return "todos" not in parsed or parsed.get("todos") is None
    if name == "process_manage":
        parsed = _parse_json_mapping(raw_args)
        if parsed is None:
            return False
        action = str(parsed.get("action") or "").strip().lower()
        if action not in _READ_ONLY_PROCESS_MANAGE_ACTIONS:
            return False
        # poll/log with acknowledge=True mutates session acknowledgement state; treat as non-read-only.
        if action in {"poll", "log"} and parsed.get("acknowledge"):
            return False
        return True
    if name.startswith("mcp__"):
        return _mcp_tool_is_trusted_read_only(name)
    return False


def _extract_effective_tool_calls(tool_calls: Any) -> list[tuple[str, Any]]:
    """Return ``(tool_name, raw_args)`` pairs invoked in *tool_calls*, unwrapping ``tool_call``."""
    if not isinstance(tool_calls, Sequence) or isinstance(tool_calls, (str, bytes)):
        return []
    out: list[tuple[str, Any]] = []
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
            inner = _unwrap_deferred_tool_calls(raw_args)
            if inner:
                out.extend(inner)
            else:
                out.append(("tool_call", raw_args))
        else:
            out.append((tname, raw_args))
    return out


def _unwrap_deferred_tool_calls(raw_args: Any) -> list[tuple[str, Any]]:
    parsed = _parse_json_mapping(raw_args)
    if parsed is None:
        return []
    calls = parsed.get("calls")
    if isinstance(calls, str):
        try:
            calls = json.loads(calls)
        except Exception:
            return []
    if isinstance(calls, Mapping):
        calls = [calls]
    if not isinstance(calls, list) or not calls:
        single_name = parsed.get("name")
        if isinstance(single_name, str) and single_name.strip():
            return [(single_name.strip(), parsed.get("arguments"))]
        return []
    out: list[tuple[str, Any]] = []
    for entry in calls:
        if isinstance(entry, Mapping) and isinstance(entry.get("name"), str) and entry["name"].strip():
            out.append((entry["name"].strip(), entry.get("arguments")))
        else:
            return []  # Fail closed if any entry lacks a valid tool name
    return out


def _mapping_indicates_tool_error(obj: Mapping[str, Any]) -> bool:
    """Structured inspection of a parsed JSON tool-result envelope."""
    for key in ("error", "traceback"):
        if key in obj:
            val = obj[key]
            if val is None or val is False:
                continue
            if isinstance(val, str) and not val.strip():
                continue
            if isinstance(val, (list, dict)) and not val:
                continue
            return True
    if "errors" in obj:
        errs = obj["errors"]
        if isinstance(errs, (list, dict)) and len(errs) > 0:
            return True
        if isinstance(errs, str) and errs.strip():
            return True
    if "not_found" in obj:
        nf = obj["not_found"]
        if nf is True or (isinstance(nf, list) and len(nf) > 0):
            return True
    if obj.get("success") is False or obj.get("isError") is True:
        return True
    if "exit_code" in obj:
        ec = obj["exit_code"]
        if isinstance(ec, int) and not isinstance(ec, bool) and ec != 0:
            return True
    nested_res = obj.get("result")
    if isinstance(nested_res, Mapping) and _mapping_indicates_tool_error(nested_res):
        return True
    return False


def _tool_result_indicates_error(content: Any) -> bool:
    """Fail-closed check whether a tool result message reports an error or failure.

    Parses JSON envelopes structurally first so benign values like ``{"error": null}``,
    ``{"error": false}``, ``{"error": ""}``, or source code inside ``"content"`` never
    trigger false-positive error classification.
    """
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
    stripped = text.lstrip()
    if stripped.startswith("{") and len(stripped) <= 262_144:
        try:
            parsed = json.loads(stripped)
        except Exception:
            parsed = None
        if isinstance(parsed, Mapping):
            if _mapping_indicates_tool_error(parsed):
                return True
            # Check batched tool_call results (e.g. {"results": [{"error": "..."}]})
            results = parsed.get("results")
            if isinstance(results, list):
                for item in results:
                    if isinstance(item, Mapping) and _mapping_indicates_tool_error(item):
                        return True
            return False
    head = text[:2048]
    if _TOOL_ERROR_KEY_RE.search(head):
        return True
    lowered = stripped[:256].lower()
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
    """Positively recognize short, safe greetings/acks/simple factual status lookups.

    Unknown short imperatives (e.g. "Transfer $5,000 to Alice") and compound / causal
    questions fail to match and default to full configured reasoning effort.
    """
    if not text or len(text) > 140:
        return False
    if "```" in text or "\n\n" in text:
        return False
    if _HIGH_STAKES_RE.search(text) or _WRITE_OR_SYNTHESIS_RE.search(text):
        return False
    if re.search(r"\b(?:and|how\s+(?:can|do|should|to))\b", text, re.IGNORECASE):
        return False
    stripped = text.strip()
    return bool(_TRIVIAL_GREETING_RE.match(stripped) or _TRIVIAL_LOOKUP_RE.match(stripped))


def inspect_turn_hop_context(
    messages: Sequence[Mapping[str, Any]],
    current_turn_user_idx: int,
    original_user_message: Any = "",
) -> HopContext:
    """Inspect the active turn slice of *messages* (including mid-turn user steers)."""
    orig_text = _flatten_user_text(original_user_message)
    if not messages:
        return HopContext(0, (), False, False, False, orig_text, (orig_text,) if orig_text else ())
    start = max(0, min(int(current_turn_user_idx or 0), len(messages)))
    turn_slice = messages[start:]

    completed_rounds = 0
    turn_has_mutating = False
    last_tools: tuple[tuple[str, Any], ...] = ()
    last_had_error = False
    last_tool_round_end_idx = -1
    last_user_idx = -1
    user_texts: list[str] = []

    idx = 0
    n = len(turn_slice)
    while idx < n:
        msg = turn_slice[idx]
        if isinstance(msg, Mapping):
            role = msg.get("role")
            if role == "user":
                utext = _flatten_user_text(msg.get("content"))
                if utext:
                    user_texts.append(utext)
                last_user_idx = idx
            elif role == "assistant" and msg.get("tool_calls"):
                tools = tuple(_extract_effective_tool_calls(msg.get("tool_calls")))
                if any(not is_read_only_mechanical_tool(t, a) for t, a in tools):
                    turn_has_mutating = True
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
                    last_tool_round_end_idx = j - 1
                idx = j
                continue
        idx += 1

    if orig_text and (not user_texts or user_texts[0] != orig_text):
        user_texts.insert(0, orig_text)

    has_trailing_steer = completed_rounds > 0 and last_user_idx > last_tool_round_end_idx
    latest_text = user_texts[-1] if user_texts else orig_text

    return HopContext(
        completed_tool_rounds=completed_rounds,
        last_hop_tools=last_tools,
        last_hop_had_error=last_had_error,
        turn_has_mutating_tool=turn_has_mutating,
        has_trailing_user_steer=has_trailing_steer,
        latest_user_text=latest_text,
        all_user_texts=tuple(user_texts),
    )


def _extract_wire_effort_strings(payload: Any) -> list[str]:
    """Collect translated wire effort level strings from provider kwargs / extra_body dicts."""
    found: list[str] = []
    if not isinstance(payload, Mapping):
        return found
    for key in ("reasoning_effort", "thinkingLevel", "effort"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            found.append(val.strip().lower())
    for nested_key in ("reasoning", "thinkingConfig", "thinking_config", "extra_body"):
        nested = payload.get(nested_key)
        if isinstance(nested, Mapping):
            found.extend(_extract_wire_effort_strings(nested))
    return found


def _effective_wire_effort_meets_floor(agent: Any, target_effort: str, required_floor: str) -> bool:
    """Ensure provider wire translation does not silently downgrade *target_effort* below *required_floor*.

    Checks both Gemini/Vertex ``thinkingLevel`` translation (e.g., Gemini 3 Pro maps
    ``medium`` -> wire ``low``) and registered provider profiles (e.g., OpenCode Zen
    ``x-preview-f-free`` maps ``medium`` -> ``low``).
    """
    floor_rank = _effort_rank(required_floor)
    if _effort_rank(target_effort) < floor_rank:
        return False
    provider = str(getattr(agent, "provider", "") or "").strip().lower()
    model = str(getattr(agent, "model", "") or "").strip().lower()
    rc = {"enabled": True, "effort": target_effort}
    if provider in {"vertex", "gemini", "google"} or "gemini" in model:
        try:
            from agent.gemini_model_family import build_gemini_thinking_config

            tc = build_gemini_thinking_config(model, rc)
            wire_level = tc.get("thinkingLevel") if isinstance(tc, Mapping) else None
            if isinstance(wire_level, str) and wire_level:
                if _effort_rank(wire_level) < floor_rank:
                    return False
        except Exception:
            return False
    # Check provider profile wire translation (e.g. opencode-zen ox_alpha / x-preview-f-free).
    if provider:
        try:
            from providers import get_provider_profile

            profile = get_provider_profile(provider)
            if profile is not None and hasattr(profile, "build_api_kwargs_extras"):
                top_extra, body_extra = profile.build_api_kwargs_extras(
                    reasoning_config=rc, model=model
                )
                for wire_lvl in _extract_wire_effort_strings(top_extra) + _extract_wire_effort_strings(body_extra):
                    if _effort_rank(wire_lvl) >= 0 and _effort_rank(wire_lvl) < floor_rank:
                        return False
        except Exception:
            pass
    # Also guard ox_alpha / x-preview-f-free even when provider name is an alias or unset.
    try:
        from agent.reasoning_effort import ox_alpha_reasoning_extras

        top_ox, body_ox = ox_alpha_reasoning_extras(rc, model)
        for wire_lvl in _extract_wire_effort_strings(top_ox) + _extract_wire_effort_strings(body_ox):
            if _effort_rank(wire_lvl) >= 0 and _effort_rank(wire_lvl) < floor_rank:
                return False
    except Exception:
        pass
    return True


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
    Never returns ``none`` or ``minimal``. Enforces ``medium`` default hard floor
    including after provider wire translation.
    """
    adaptive_cfg = _read_adaptive_effort_config(agent)
    # Fail closed on non-boolean enabled values (e.g. enabled: "false" must NOT enable).
    if adaptive_cfg.get("enabled") is not True:
        return None

    base_rc = getattr(agent, "reasoning_config", None)
    if not isinstance(base_rc, Mapping) or base_rc.get("enabled") is False:
        return None

    configured_effort = str(base_rc.get("effort") or "").strip().lower()
    configured_rank = _effort_rank(configured_effort)
    if configured_rank < _effort_rank("medium"):
        return None

    min_effort = _normalize_stepdown_level(
        adaptive_cfg.get("min_effort"), default=_DEFAULT_MIN_EFFORT
    )
    readonly_effort = _normalize_stepdown_level(
        adaptive_cfg.get("readonly_hop_effort"), default=_DEFAULT_READONLY_HOP_EFFORT
    )
    if _effort_rank(readonly_effort) < _effort_rank(min_effort):
        readonly_effort = min_effort

    max_hops = _parse_non_negative_int(
        adaptive_cfg.get("max_complex_read_hops"), default=_DEFAULT_MAX_COMPLEX_READ_HOPS
    )
    if max_hops is _INVALID_INT:
        return None  # fail closed on invalid config value

    vertex_threshold = _parse_non_negative_int(
        adaptive_cfg.get("vertex_large_context_tokens"), default=_VERTEX_LARGE_CONTEXT_TOKENS
    )
    if vertex_threshold is _INVALID_INT:
        return None  # fail closed on invalid config value

    vertex_cont_guard_raw = adaptive_cfg.get("vertex_continuation_cache_guard", True)
    if not isinstance(vertex_cont_guard_raw, bool):
        return None  # fail closed on non-boolean config value
    vertex_cont_guard = vertex_cont_guard_raw

    general_floor = "medium"

    hop = inspect_turn_hop_context(messages, current_turn_user_idx, original_user_message)
    provider = str(getattr(agent, "provider", "") or "").strip().lower()
    warm_levels = getattr(agent, "_adaptive_warm_levels", None)
    if not isinstance(warm_levels, set):
        warm_levels = set()

    def _vertex_cache_shard_blocked(candidate_effort: str, *, is_continuation: bool) -> bool:
        if provider != "vertex" or not vertex_threshold:
            return False
        if is_continuation and not vertex_cont_guard:
            return False
        return (
            int(approx_tokens or 0) >= vertex_threshold
            and configured_effort in warm_levels
            and candidate_effort not in warm_levels
        )

    target_effort: Optional[str] = None
    required_floor = general_floor

    if hop.completed_tool_rounds == 0 or hop.has_trailing_user_steer:
        # High-stakes guard applies to Hop-0 and fresh mid-turn user steers (every user message
        # in the turn so an earlier high-stakes ask is never bypassed by a short follow-up).
        if any(_HIGH_STAKES_RE.search(t) for t in hop.all_user_texts):
            return None
        # Hop 0 or fresh mid-turn user steer: classify the latest user text positively.
        if _is_trivial_hop0_prompt(hop.latest_user_text):
            if _vertex_cache_shard_blocked(general_floor, is_continuation=False):
                return None
            target_effort = general_floor
            required_floor = general_floor
    else:
        # Pure read-only tool-continuation hop (iteration >= 1, no intervening user steer):
        # Classify by the LAST hop's tools + error state (not sticky turn_has_mutating_tool or
        # whole-prompt regexes) so read-only context gathering steps down while mutating,
        # error-recovery, and Hop-0/steer hops stay at full configured effort.
        if hop.last_hop_had_error or not hop.last_hop_tools:
            return None
        if not all(is_read_only_mechanical_tool(t, a) for t, a in hop.last_hop_tools):
            return None
        if max_hops is not None and (max_hops == 0 or hop.completed_tool_rounds > max_hops):
            return None
        # On high-stakes turns (money/sends/legal/security/deletes/deploys/architecture), keep
        # pure read-only continuation hops at least at "medium" (never "low") so the hop that
        # follows context gathering retains strong reasoning quality.
        turn_is_high_stakes = any(_HIGH_STAKES_RE.search(t) for t in hop.all_user_texts)
        effective_readonly_effort = (
            "medium"
            if turn_is_high_stakes and _effort_rank(readonly_effort) < _effort_rank("medium")
            else readonly_effort
        )
        if _vertex_cache_shard_blocked(effective_readonly_effort, is_continuation=True):
            return None
        target_effort = effective_readonly_effort
        # Enforce the documented two-key opt-in for "low": wire floor stays "medium" unless
        # BOTH min_effort == "low" AND effective_readonly_effort == "low".
        required_floor = (
            "low"
            if (min_effort == "low" and effective_readonly_effort == "low")
            else "medium"
        )

    if not target_effort:
        return None
    if _effort_rank(target_effort) >= configured_rank:
        return None

    # Skip levels previously rejected on this route without suppressing configured effort.
    rejected_adaptive = getattr(agent, "_rejected_adaptive_efforts", None)
    if isinstance(rejected_adaptive, set) and target_effort in rejected_adaptive:
        return None

    # Verify provider wire translation does not silently downgrade below required_floor.
    if not _effective_wire_effort_meets_floor(agent, target_effort, required_floor):
        return None

    override_rc = dict(base_rc)
    override_rc["effort"] = target_effort
    return override_rc
