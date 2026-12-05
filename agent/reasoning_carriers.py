"""Provider-native assistant reasoning carriers outside the standard reasoning fields.

* Gemini text-turn ``thought_signature`` (message-level ``extra_content.google`` on the OpenAI-compat
  and Vertex endpoints; the non-functionCall ``thoughtSignature`` part on the native API). Replaying it
  makes the server rehydrate the turn's thoughts (live: 31 -> 237/250 prompt tokens).
* Top-level assistant keys a provider profile declares (``ProviderProfile.message_carrier_opaque`` /
  ``message_carrier_text``: an opaque reasoning blob and its readable text), plus the tool-call
  ``function.thought_signature`` some gateways sign Gemini 3 calls with.

Capture stores them top-level on the live assistant dict AND as ONE private ``reasoning_details`` record,
so they persist in the existing column and survive gateway/resume replay. Its type ends in ``.native_assistant``, which no profile declares, so
the chat-completions transport never forwards the record itself; ``shape_wire_carriers`` lifts each
field back onto the wire copy only for the route that reads it (the endpoint profile's
``replay_message_carriers``) and strips it everywhere else, including keys of records whose declaring
plugin is no longer installed.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any, NamedTuple, Optional

from agent.think_scrubber import THINK_TAG_NAMES

CARRIER_TYPE = "hermes.native_assistant"
_GEMINI_KEY = "extra_content"
_THINK_TAG_ALT = "|".join(re.escape(name) for name in THINK_TAG_NAMES)
_THINK_OPEN_RE = re.compile(
    rf"^\s*<(?P<tag>{_THINK_TAG_ALT})(?:\s+[^>]*)?>",
    re.IGNORECASE,
)
_POST_CLOSE_SEP_RE = re.compile(r"^[ \t]*(?:\r?\n[ \t]*(?=\r?\n))*\r?\n|^[ \t]+")
_TAG_PAIR_RES: dict[str, re.Pattern[str]] = {
    name.lower(): re.compile(
        rf"<(?P<close>/?){re.escape(name)}(?(close)|(?:\s+[^>]*)?)>",
        re.IGNORECASE,
    )
    for name in THINK_TAG_NAMES
}
_TYPED_THINKING_BLOCK_TYPES = frozenset({"thinking", "reasoning", "thought", "redacted_thinking"})
_TYPED_TEXT_BLOCK_TYPES = frozenset({None, "text", "output_text"})


def declared_carrier_keys() -> tuple[tuple[str, ...], tuple[str, ...]]:
    """``(opaque keys, text keys)`` declared by the registered profiles, in registration order. Call once per
    message/stream/request, never per delta."""
    from providers import list_providers

    profiles = list_providers()
    opaque = (p.message_carrier_opaque for p in profiles if p.message_carrier_opaque)
    text = (p.message_carrier_text for p in profiles if p.message_carrier_text)
    return tuple(dict.fromkeys(opaque)), tuple(dict.fromkeys(text))


def _message_keys() -> tuple[str, ...]:
    opaque, text = declared_carrier_keys()
    return (_GEMINI_KEY, *dict.fromkeys(opaque + text))


def field(obj: Any, name: str) -> Any:
    """``obj.<name>``, else the same key from pydantic ``model_extra`` (unknown SDK fields park there)."""
    value = getattr(obj, name, None)
    for side in ("model_extra", "provider_data"):  # pydantic unknown fields / normalized responses
        if value is None and isinstance(getattr(obj, side, None), dict):
            value = getattr(obj, side).get(name)
    dump = getattr(value, "model_dump", None)
    return dump() if callable(dump) else value


def _dump_mapping(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        try:
            value = value.model_dump(warnings=False)
        except TypeError:
            value = value.model_dump()
    elif isinstance(value, SimpleNamespace):
        value = vars(value)
    if isinstance(value, dict):
        return {k: _dump_mapping(v) for k, v in value.items()}
    return value


def thought_signature(extra: Any) -> Optional[str]:
    """Gemini signature inside an ``extra_content`` mapping/namespace (``google.thought_signature`` or flat)."""
    extra = _dump_mapping(extra)
    if not isinstance(extra, dict):
        return None
    google = _dump_mapping(extra.get("google"))
    sig = google.get("thought_signature") if isinstance(google, dict) else extra.get("thought_signature")
    return sig if isinstance(sig, str) and sig.strip() else None


def extra_content_is_thought(extra: Any) -> bool:
    """True when Gemini/Vertex OpenAI-compat ``extra_content`` marks a thought-summary payload
    (``extra_content.google.thought is True``, or flat ``extra_content.thought is True``)."""
    extra = _dump_mapping(extra)
    if extra is None:
        return False
    google = _dump_mapping(extra.get("google") if isinstance(extra, Mapping) else getattr(extra, "google", None))
    if isinstance(google, Mapping):
        return google.get("thought") is True
    if google is not None:
        return getattr(google, "thought", None) is True
    return extra.get("thought") is True if isinstance(extra, Mapping) else getattr(extra, "thought", None) is True


def is_google_thought(obj: Any) -> bool:
    """True when a chat-completions ``delta`` or ``message`` carries ``extra_content.google.thought is True``."""
    if obj is None:
        return False
    extra = obj.get(_GEMINI_KEY) if isinstance(obj, Mapping) else field(obj, _GEMINI_KEY)
    return extra_content_is_thought(extra)


def is_google_thought_delta(delta: Any) -> bool:
    """True when a Google/Vertex OpenAI-compat stream delta marks ``content`` as internal thinking
    (``delta.extra_content.google.thought is True``, or flat ``extra_content.thought is True``)."""
    return is_google_thought(delta)


def route_google_thought(delta: Any, content: Any, reasoning: Any) -> tuple[str, Any]:
    """``(content, reasoning)`` for one stream delta: thought-flagged content joins (never replaces) the delta's own
    reasoning and leaves visible content empty; any other content is just flattened."""
    from session_rules.turns import flatten_message_text

    text = flatten_message_text(content, sep="")
    if text and is_google_thought_delta(delta):
        return "", (reasoning or "") + text
    return text, reasoning


def _replay_reasoning(message: Any) -> tuple[str, str]:
    """``(field, text)`` of a completed message's readable reasoning, as the live stream reads a delta's."""
    extra = getattr(message, "model_extra", None)
    for name in ("reasoning_content", "reasoning"):
        value = getattr(message, name, None)
        if value is None and isinstance(extra, dict):
            value = extra.get(name)
        if isinstance(value, str) and value:
            return name, value
    return "reasoning_content", ""


def typed_block_reasoning(content: Any, *, include_signed: bool = False, fragment: bool = False) -> str:
    """Decode inline thinking (#21944). Never strip signatures into plain replay fields.

    ``fragment`` reads one streamed delta (Mistral's native /v1 streams its reasoning as typed ``thinking``
    parts of ``delta.content``): the text is kept exact, unstripped and unjoined, so fragments concatenate."""
    from agent.reasoning_promotion import is_signed_thinking_block
    from session_rules.turns import flatten_message_text

    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for block in content:
        if not include_signed and is_signed_thinking_block(block):
            return ""
        if isinstance(block, dict) and block.get("type") in ("thinking", "reasoning"):
            # Some compatible backends send an array rather than a string (#106006).
            text = flatten_message_text(block.get("thinking") or block.get("text") or "", sep="")
            if fragment or ((text := text.strip()) and text not in parts):
                parts.append(text)
    return ("" if fragment else "\n\n").join(parts)


def replay_message_parts(message: Any) -> tuple[str, str]:
    """``(visible text, reasoning)`` a completed reply replays as deltas. Text is decoded exactly as final
    intake stores the answer (``coerce_content_text``), so the replay never shows text history lacks. A Google
    thought-flagged reply is moved IN PLACE onto the message's reasoning field (after its own reasoning) with
    ``content`` cleared, as the live stream files it, so the thought never becomes the answer or history.
    Typed thinking blocks replay as reasoning when the message has none, as intake stores them. Content
    the transport replaces with a structured refusal is never replayed, its typed thinking included."""
    from agent.stream_diag import has_kept_tool_call
    from agent.transports.chat_completions import _attr_or_model_extra, refusal_replaces_content
    from agent.turn_response_intake import coerce_content_text

    name, reasoning = _replay_reasoning(message)
    content = getattr(message, "content", None)
    # Do not stream arbitrary objects via the intake decoder's JSON/str fallback.
    text = coerce_content_text(content) if isinstance(content, (str, list)) else ""
    if is_google_thought_delta(message):
        visible, thought = split_google_thought_content(content)
        if visible:
            return visible, "\n\n".join(filter(None, (reasoning, thought)))
        reasoning = (reasoning or typed_block_reasoning(content)) + (thought or text)
        setattr(message, name, reasoning)
        # Keep extra_content intact: the transport uses the same thought marker to veto promotion.
        message.content = None
        return "", reasoning
    if refusal_replaces_content(content, _attr_or_model_extra(message, "refusal"),
                                has_kept_tool_call(getattr(message, "tool_calls", None))):
        # The transport swaps the whole list for the refusal: intake never sees its typed thinking.
        return "", reasoning
    # Typed thinking blocks are reasoning, as intake stores them (never the replayed text).
    return text, reasoning or typed_block_reasoning(content)


def strip_google_thought_flag(extra: Any) -> Any:
    """Drop the consumed ``google.thought`` boolean from ``extra_content`` while keeping signatures/other keys."""
    extra = _dump_mapping(extra)
    if not isinstance(extra, dict):
        return extra
    google = _dump_mapping(extra.get("google"))
    if not isinstance(google, dict) or "thought" not in google:
        return extra
    remaining_google = {k: v for k, v in google.items() if k != "thought"}
    cleaned = {k: v for k, v in extra.items() if k != "google"}
    if remaining_google:
        cleaned["google"] = remaining_google
    return cleaned or None


def _split_typed_content_blocks_with_flag(raw_content: Any) -> tuple[str, str, bool]:
    """Split typed content blocks into ``(visible_text, thinking_text, saw_typed_thinking)``."""
    if isinstance(raw_content, str):
        return raw_content, "", False
    if not isinstance(raw_content, list):
        return "", "", False
    text_bits: list[str] = []
    think_bits: list[str] = []
    saw_typed_thinking = False
    for block in raw_content:
        if isinstance(block, str):
            text_bits.append(block)
            continue
        if isinstance(block, dict):
            btype = block.get("type")
            btype_norm = btype.strip().lower() if isinstance(btype, str) else (None if btype is None else "")
            if btype_norm in _TYPED_THINKING_BLOCK_TYPES:
                saw_typed_thinking = True
                val = block.get("thinking") or block.get("reasoning") or block.get("text")
                if isinstance(val, str) and val:
                    think_bits.append(val)
            elif btype_norm in _TYPED_TEXT_BLOCK_TYPES:
                val = block.get("text")
                if isinstance(val, str) and val:
                    text_bits.append(val)
            continue
        btype = getattr(block, "type", None)
        btype_norm = btype.strip().lower() if isinstance(btype, str) else (None if btype is None else "")
        if btype_norm in _TYPED_THINKING_BLOCK_TYPES:
            saw_typed_thinking = True
            val = getattr(block, "thinking", None) or getattr(block, "reasoning", None) or getattr(block, "text", None)
            if isinstance(val, str) and val:
                think_bits.append(val)
        elif btype_norm in _TYPED_TEXT_BLOCK_TYPES:
            val = getattr(block, "text", None)
            if isinstance(val, str) and val:
                text_bits.append(val)
    return "".join(text_bits), "\n\n".join(think_bits), saw_typed_thinking


def split_typed_content_blocks(raw_content: Any) -> tuple[str, str]:
    """Split a response ``content`` value into ``(visible_text, thinking_text)``."""
    visible, thinking, _ = _split_typed_content_blocks_with_flag(raw_content)
    return visible, thinking


def _scan_leading_think_blocks(raw: str) -> tuple[bool, str, list[str]]:
    """Consume one or more leading inline think blocks using nesting-depth and orphan-close tracking.

    Preserves leading indentation on the first visible answer line (only blank separator lines
    after ``</tag>`` are stripped). An unclosed leading think block consumes the remainder so
    truncated thoughts never leak.
    """
    rest = raw
    thought_parts: list[str] = []
    matched_tag = False
    while True:
        open_match = _THINK_OPEN_RE.match(rest)
        if open_match is None:
            break
        matched_tag = True
        tag = open_match.group("tag")
        body_start = open_match.end()
        tag_re = _TAG_PAIR_RES.get(tag.lower())
        if tag_re is None:
            tag_re = re.compile(rf"<(?P<close>/?){re.escape(tag)}(?(close)|(?:\s+[^>]*)?)>", re.IGNORECASE)
        depth = 1
        close_match = None
        for match in tag_re.finditer(rest, body_start):
            if match.group("close"):
                if depth > 0:
                    depth -= 1
                    if depth == 0:
                        close_match = match
                else:
                    # Another closing tag before any new opening tag: the earlier close was
                    # quoted inside the thought, so extend through this outer close.
                    close_match = match
            else:
                if depth == 0:
                    # Break only for a genuinely separate consecutive leading think block
                    # (whitespace-only between the prior close and this opening tag). If
                    # prose sits between them, the earlier close was quoted inside the thought.
                    if close_match is not None and not rest[close_match.end():match.start()].strip():
                        break
                    close_match = None
                depth += 1
        if close_match is None:
            body = rest[body_start:].strip()
            if body:
                thought_parts.append(body)
            rest = ""
            break
        body = rest[body_start:close_match.start()].strip()
        if body:
            thought_parts.append(body)
        rest = rest[close_match.end():]
        sep = _POST_CLOSE_SEP_RE.match(rest)
        if sep is not None:
            rest = rest[sep.end():]
    visible = rest if rest.strip() else ""
    return matched_tag, visible, thought_parts


def split_google_thought_content(content: Any) -> tuple[str, str]:
    """Split a non-streaming ``extra_content.google.thought=True`` message's ``content`` into
    ``(visible_text, thought_text)``.

    Vertex AI's non-streaming OpenAI-compat endpoint returns BOTH ``extra_content.google.thought: true``
    AND ``content = "<think>...</think>\\n\\n<answer>"`` on the same message. When ``content`` is a
    typed content list, thinking/reasoning blocks stay strictly private and text blocks are scanned
    for leading inline think tags. When ``content`` begins with inline think tags (closed, nested,
    or truncated-unclosed), extract the inner thought text and preserve the visible answer that
    follows (including leading indentation). When ``content`` has neither typed thinking blocks nor
    leading think tags, treat the entire payload as private thought so nothing leaks even if the
    thought mentions ``<think>`` in prose.
    """
    if content is None:
        return "", ""
    typed_thinking = ""
    saw_typed_thinking = False
    if isinstance(content, list):
        raw, typed_thinking, saw_typed_thinking = _split_typed_content_blocks_with_flag(content)
    elif isinstance(content, str):
        raw = content
    else:
        from session_rules.turns import flatten_message_text

        raw = flatten_message_text(content, sep="")
    thought_parts: list[str] = []
    if not raw:
        if typed_thinking:
            thought_parts.append(typed_thinking)
        return "", "\n\n".join(thought_parts)
    matched_tag, visible, tag_thoughts = _scan_leading_think_blocks(raw)
    if matched_tag:
        thought_parts.extend(tag_thoughts)
        if typed_thinking:
            thought_parts.append(typed_thinking)
        return visible, "\n\n".join(thought_parts)
    if saw_typed_thinking:
        if typed_thinking:
            thought_parts.append(typed_thinking)
        return (raw if raw.strip() else ""), "\n\n".join(thought_parts)
    return "", raw


def carrier_record(assistant_message: Any) -> Optional[dict]:
    """The private ``reasoning_details`` record for one response message, or None when it has no carrier."""
    record: dict[str, Any] = {}
    if sig := thought_signature(field(assistant_message, _GEMINI_KEY)):
        record[_GEMINI_KEY] = {"google": {"thought_signature": sig}}
    for key in _message_keys()[1:]:
        value = field(assistant_message, key)
        if isinstance(value, str) and value:
            record[key] = value
    return {"type": CARRIER_TYPE, **record} if record else None


class StreamCarriers:
    """Accumulates the carriers from streamed deltas: the latest signature / opaque blob per declared key (a
    provider may send a new opaque before each tool call and expect only the latest back) and the concatenated
    text of each declared text key. Keys are resolved once per stream."""

    def __init__(self) -> None:
        self.opaque_keys, self.text_keys = declared_carrier_keys()
        self.signature: Optional[str] = None
        self.opaque: dict[str, str] = {}
        self.text_parts: dict[str, list[str]] = {}

    def feed(self, delta: Any, reasoning: Optional[str]) -> Optional[str]:
        """Absorb one delta; returns ``reasoning``, else its first declared text-carrier fragment, else the typed
        ``thinking`` parts of ``delta.content`` (Mistral's native /v1 streams its reasoning there): readable reasoning."""
        self.signature = thought_signature(field(delta, _GEMINI_KEY)) or self.signature
        for key in self.opaque_keys:
            opaque = field(delta, key)
            if isinstance(opaque, str) and opaque:
                self.opaque[key] = opaque
        for key in self.text_keys:
            text = field(delta, key)
            if isinstance(text, str) and text:
                self.text_parts.setdefault(key, []).append(text)
                reasoning = text if reasoning is None else reasoning
        return reasoning if reasoning is not None else typed_block_reasoning(field(delta, "content"), fragment=True) or None

    def apply(self, response: Any) -> None:
        choices = getattr(response, "choices", None)
        message = getattr(choices[0], "message", None) if choices else None
        if message is None:
            return
        if self.signature:
            message.extra_content = {"google": {"thought_signature": self.signature}}
        for key, value in self.opaque.items():
            setattr(message, key, value)
        for key, parts in self.text_parts.items():
            setattr(message, key, "".join(parts))


class _WireRoute(NamedTuple):
    model: Any
    base_url: str
    gemini: bool  # the route consumes the Gemini text-turn signature
    profile: Any  # profile serving the host (``providers.profile_for_host``) or None
    keep_fn_sig: bool  # replayed tool calls keep ``function.thought_signature``
    keys: tuple[str, ...]  # every message-level carrier key core knows about
    scope: Any  # who remembers a failed hook (``provider_route_hooks.ask_profile``): the agent, or None


def _wire_route(model: Any, base_url: Any, scope: Any = None, *, provider: Any = None) -> _WireRoute:
    from providers import profile_for_host
    from agent.provider_route_hooks import ask_profile
    from agent.transports.chat_completions import _model_consumes_thought_signature

    url = str(base_url or "")
    profile = profile_for_host(url)
    keep_fn_sig = profile is not None and bool(ask_profile(
        profile, "replays_function_thought_signature", False, model=model, base_url=url, scope=scope))
    gemini = _model_consumes_thought_signature(model, url, provider, tool_call=False)
    return _WireRoute(model, url, gemini, profile, keep_fn_sig, _message_keys(), scope)


# ``replay_message_carriers`` answers by which carrier keys are present (providers/base.py), so its answer
# for one key set is kept as a key mapping and applied to every message with that key set: one hook call
# per (route, key set) instead of one per carrier-bearing message per request.
_REPLAY_PLANS: dict[tuple, Any] = {}
_REPLAY_PLANS_MAX = 512
_REWRITES = object()  # the hook rewrites values: ask it per message
_FAILED = object()


def _replay_plan(answer: Any, values: dict) -> Any:
    """``((out key, source key), ...)`` reproducing *answer* from *values*; None when ambiguous."""
    if not isinstance(answer, dict):
        return _REWRITES
    plan = []
    for out_key, out_value in answer.items():
        sources = [k for k, v in values.items() if v == out_value]
        if not sources:
            return _REWRITES
        if len(sources) > 1:
            return None
        plan.append((out_key, sources[0]))
    return tuple(plan)


def _replay_carriers(route: _WireRoute, values: dict) -> dict:
    from providers import registry_generation
    from agent.provider_route_hooks import ask_profile, hook_failed

    if hook_failed(route.profile, "replay_message_carriers", route.scope):
        return {}
    key = (registry_generation(), id(route.profile), type(route.profile), route.model, route.base_url,
           tuple(sorted(values)))
    plan = _REPLAY_PLANS.get(key)
    if plan is not None and plan is not _REWRITES:
        return {out: values[src] for out, src in plan}
    answer = ask_profile(route.profile, "replay_message_carriers", _FAILED, values, model=route.model,
                         base_url=route.base_url, scope=route.scope)
    if answer is _FAILED:
        return {}
    if plan is None and (plan := _replay_plan(answer, values)) is not None:
        if len(_REPLAY_PLANS) >= _REPLAY_PLANS_MAX:
            _REPLAY_PLANS.clear()
        _REPLAY_PLANS[key] = plan
    return dict(answer or {})


def _strip_function_signature(tool_calls: list) -> list:
    return [
        {**tc, "function": {k: v for k, v in tc["function"].items() if k != "thought_signature"}}
        if isinstance(tc, dict) and isinstance(tc.get("function"), dict) and "thought_signature" in tc["function"]
        else tc
        for tc in tool_calls
    ]


def _shape(msg: Any, route: _WireRoute) -> Any:
    if not isinstance(msg, dict) or msg.get("role") != "assistant":
        return msg
    details = msg.get("reasoning_details")
    details = details if isinstance(details, list) else []
    record = next((d for d in details if isinstance(d, dict) and d.get("type") == CARRIER_TYPE), None)
    tool_calls = msg.get("tool_calls")
    tool_calls = tool_calls if isinstance(tool_calls, list) else []
    fn_sig = not route.keep_fn_sig and any(
        isinstance(tc, dict) and isinstance(tc.get("function"), dict) and "thought_signature" in tc["function"]
        for tc in tool_calls)
    # A persisted record's own keys are stripped too, so rows from an uninstalled provider plugin never leak.
    keys = route.keys if record is None else (*route.keys, *(k for k in record if k != "type" and k not in route.keys))
    if record is None and not fn_sig and not any(k in msg for k in keys):
        return msg
    out = {k: v for k, v in msg.items() if k not in keys}
    # Live history carries the keys top-level; a resumed row only has the persisted record.
    values = {**(record or {}), **{k: msg[k] for k in keys if k in msg}}
    if record is not None:
        rest = [d for d in details if d is not record]
        if rest:
            out["reasoning_details"] = rest
        else:
            out.pop("reasoning_details", None)
    if route.gemini and values.get(_GEMINI_KEY):
        out[_GEMINI_KEY] = values[_GEMINI_KEY]
    if route.profile is not None:
        out.update(_replay_carriers(route, values))
    if fn_sig:
        out["tool_calls"] = _strip_function_signature(tool_calls)
    return out


def chat_wire_messages(agent, api_messages):
    """Resolve the same carrier profile for projection and dispatch."""
    import contextlib

    _profile = None
    with contextlib.suppress(Exception):
        from providers import get_provider_profile
        _profile = get_provider_profile(agent.provider)

    api_messages = shape_wire_carriers(api_messages, model=agent.model, base_url=agent.base_url,
        provider=getattr(_profile, "name", None) or agent.provider, scope=agent)
    return _profile, api_messages


def shape_wire_carriers(messages: list, *, model: Any, base_url: Any, provider: Any = None, scope: Any = None) -> list:
    """Wire copy of ``messages`` with each carrier on the route that reads it and nowhere else.
    Never mutates the input; unchanged messages are returned by identity. *scope* is the agent (failed
    profile hooks stay failed for it; see ``provider_route_hooks.ask_profile``)."""
    from agent.provider_route_hooks import hook_failed

    route = _wire_route(model, base_url, scope, provider=provider)
    failed_before = route.profile is None or hook_failed(route.profile, "replay_message_carriers", scope)
    shaped = [_shape(m, route) for m in messages]
    if not failed_before and hook_failed(route.profile, "replay_message_carriers", scope):
        # Failed mid-request: reshape so every message takes the fallback, as every later request will.
        shaped = [_shape(m, route) for m in messages]
    return messages if all(a is b for a, b in zip(shaped, messages)) else shaped
