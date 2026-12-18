"""Lean transcript pages for clients that render references themselves (the Desktop).

A REST transcript page carries every row verbatim, so a chat Tim pasted screenshots into
re-ships each screenshot's base64 bytes on every page read (a Bot Chat switch: 615 KB gzip for
one 439 KB PNG; base64 PNG does not compress). Two opt-in projections, display-only — the
stored rows the agent replays are never touched:

``image_refs``
    A user row persists a pasted image twice: as an ``@image:<path>`` (or
    ``[Image attached at: <path>]``) line in its text part AND as a ``data:`` image part
    (``tui_gateway/session_history.py::_build_persist_user_message``). A client that renders
    the reference loads the file through the authenticated media route on demand, so the inline
    copy is pure weight (and the Desktop painted it as a second thumbnail). Drop the data parts
    only when the row's references cover every one of them and each referenced file still
    exists; anything else keeps its bytes, so no image is ever lost from the page.

``replay_fields=False``
    Provider replay blobs (thinking ``signature``, redacted-thinking ``data``, ``projection``,
    Responses ``encrypted_content``) are opaque, incompressible, and only matter when a turn is
    replayed to the provider from the stored row. The Desktop already skips them
    (``lib/chat-messages/parts.ts``); dropping them saved ~100 KB gzip on the same page. The
    readable reasoning text next to them stays.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

_IMAGE_PART_KINDS = frozenset({"image_url", "input_image", "image"})
_TEXT_PART_KINDS = frozenset({"text", "input_text"})
# Whole-line references, the forms the persist path and native ingress write.
_IMAGE_REF_LINE_RE = re.compile(r"^@image:(`[^`\n]+`|\"[^\"\n]+\"|'[^'\n]+'|\S+)[ \t]*$", re.MULTILINE)
_IMAGE_HINT_LINE_RE = re.compile(r"^\[Image attached(?: at)?: ([^\n\]]+)\][ \t]*$", re.MULTILINE)
_REPLAY_KEYS = frozenset({
    "signature", "data", "projection", "encrypted_content", "thought_signature",
})
_TOOL_CALL_REPLAY_KEYS = frozenset({"thought_signature"})
_TOOL_CALL_OPAQUE_KEYS = frozenset({"arguments", "args", "input"})
_PRUNABLE_REPLAY_WRAPPERS = frozenset({"google", "extra_content"})
_WEB_SEARCH_PREVIEW_TOP_HITS = 6
_WEB_SEARCH_PREVIEW_SNIPPET_CHARS = 320
_WEB_SEARCH_URL_KEYS = frozenset({"url", "href", "link"})
_WEB_SEARCH_META_KEYS = ("url", "href", "link", "title", "name", "position")
_WEB_SEARCH_SNIPPET_KEYS = ("snippet", "description", "body", "content", "markdown")


def _part_data_url(part: Any) -> bool:
    """True for an image part whose payload is an inline ``data:`` URL."""
    if not isinstance(part, dict) or part.get("type") not in _IMAGE_PART_KINDS:
        return False
    url = part.get("image_url")
    if isinstance(url, dict):
        url = url.get("url")
    if url is None:
        url = part.get("url")
    return isinstance(url, str) and url[:5].lower() == "data:"


def _referenced_image_paths(text: str) -> list[str]:
    refs = [m.group(1) for m in _IMAGE_REF_LINE_RE.finditer(text)]
    refs = [r[1:-1] if len(r) > 1 and r[0] == r[-1] and r[0] in "`\"'" else r for r in refs]
    return refs + [m.group(1).strip() for m in _IMAGE_HINT_LINE_RE.finditer(text)]


def _format_at_image_ref(path: str) -> str:
    if any(ch.isspace() for ch in path):
        return f'@image:"{path}"'
    return f"@image:{path}"


def _rewrite_hint_lines_to_at_image(text: str) -> str:
    if "[Image attached" not in text:
        return text
    return _IMAGE_HINT_LINE_RE.sub(lambda m: _format_at_image_ref(m.group(1).strip()), text)


def _is_servable_file(path: str) -> bool:
    try:
        return Path(path).expanduser().is_file()
    except (OSError, ValueError):
        return False


def _without_referenced_images(message: dict) -> dict:
    content = message.get("content")
    if message.get("role") != "user" or not isinstance(content, list):
        return message
    inline = [part for part in content if _part_data_url(part)]
    if not inline:
        return message
    text = "\n".join(str(part.get("text") or "") for part in content
                     if isinstance(part, dict) and part.get("type") in _TEXT_PART_KINDS)
    refs = _referenced_image_paths(text)
    # Every inline copy must have its own reference, and every reference must still load.
    if len(refs) < len(inline) or not all(_is_servable_file(ref) for ref in refs):
        return message
    new_parts = []
    for part in content:
        if _part_data_url(part):
            continue
        if isinstance(part, dict) and part.get("type") in _TEXT_PART_KINDS and isinstance(part.get("text"), str):
            rewritten = _rewrite_hint_lines_to_at_image(part["text"])
            if rewritten != part["text"]:
                part = {**part, "text": rewritten}
        new_parts.append(part)
    return {**message, "content": new_parts}


def _strip_replay_tracked(
    value: Any,
    *,
    replay_keys: frozenset[str] = _REPLAY_KEYS,
    opaque_keys: frozenset[str] = frozenset(),
) -> tuple[Any, bool]:
    if isinstance(value, list):
        changed = False
        out_list = []
        for item in value:
            stripped, item_changed = _strip_replay_tracked(
                item, replay_keys=replay_keys, opaque_keys=opaque_keys,
            )
            if item_changed:
                changed = True
            out_list.append(stripped)
        return (out_list, True) if changed else (value, False)
    if isinstance(value, dict):
        changed = False
        out_dict = {}
        for key, item in value.items():
            if key in replay_keys:
                changed = True
                continue
            if key in opaque_keys:
                out_dict[key] = item
                continue
            stripped, item_changed = _strip_replay_tracked(
                item, replay_keys=replay_keys, opaque_keys=opaque_keys,
            )
            if item_changed:
                changed = True
                # Only prune empty provider wrapper dicts when stripping a replay key emptied them.
                if key in _PRUNABLE_REPLAY_WRAPPERS and stripped == {}:
                    continue
            out_dict[key] = stripped
        return (out_dict, True) if changed else (value, False)
    return value, False


def _strip_replay(value: Any) -> Any:
    stripped, _ = _strip_replay_tracked(value)
    return stripped


def _stripped_replay_column(
    value: Any,
    *,
    replay_keys: frozenset[str] = _REPLAY_KEYS,
    opaque_keys: frozenset[str] = frozenset(),
) -> Any:
    """Strip one replay column, keeping its wire type: the store ships these as JSON TEXT."""
    if isinstance(value, (list, dict)):
        stripped, changed = _strip_replay_tracked(
            value, replay_keys=replay_keys, opaque_keys=opaque_keys,
        )
        return stripped if changed else value
    if not isinstance(value, str) or not value.lstrip()[:1] in ("[", "{"):
        return value
    # Fast path: skip JSON parse+re-encode when none of the replay keys appear in the text.
    if not any(k in value for k in replay_keys):
        return value
    try:
        decoded = json.loads(value)
    except ValueError:
        return value
    stripped, changed = _strip_replay_tracked(
        decoded, replay_keys=replay_keys, opaque_keys=opaque_keys,
    )
    if not changed:
        return value
    return json.dumps(stripped, separators=(",", ":"))


def _without_replay_fields(message: dict) -> dict:
    out = message
    for key in ("reasoning_details", "codex_reasoning_items"):
        value = message.get(key)
        if value is None:
            continue
        stripped = _stripped_replay_column(value)
        if stripped is not value:
            if out is message:
                out = dict(message)
            out[key] = stripped
    tool_calls = message.get("tool_calls")
    if tool_calls is not None:
        # Tool call arguments/args/input are opaque tool inputs (may legitimately contain
        # keys named "data", "signature", or "projection"); strip only Gemini's thought_signature
        # replay metadata outside argument payloads.
        stripped_tc = _stripped_replay_column(
            tool_calls,
            replay_keys=_TOOL_CALL_REPLAY_KEYS,
            opaque_keys=_TOOL_CALL_OPAQUE_KEYS,
        )
        if stripped_tc is not tool_calls:
            if out is message:
                out = dict(message)
            out["tool_calls"] = stripped_tc
    if message.get("api_content") is not None:
        if out is message:
            out = dict(message)
        out["api_content"] = None
    return out


def _slim_web_search_items(items: list) -> list:
    slim = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            slim.append(item)
            continue
        entry: dict[str, Any] = {}
        for key in _WEB_SEARCH_META_KEYS:
            if key in item:
                val = item[key]
                if key not in _WEB_SEARCH_URL_KEYS and isinstance(val, str) and len(val) > 512:
                    entry[key] = val[:512]
                else:
                    entry[key] = val
        if idx < _WEB_SEARCH_PREVIEW_TOP_HITS:
            for key in _WEB_SEARCH_SNIPPET_KEYS:
                val = item.get(key)
                if isinstance(val, str) and val.strip():
                    if len(val) > _WEB_SEARCH_PREVIEW_SNIPPET_CHARS:
                        entry[key] = val[:_WEB_SEARCH_PREVIEW_SNIPPET_CHARS] + "…"
                    else:
                        entry[key] = val
                    break
        slim.append(entry)
    return slim


def preview_web_search_result(message: dict, max_chars: int) -> dict:
    """Bound oversized ``web_search`` JSON payloads on display preview pages while keeping
    Desktop's structured search card intact (hit count + top 6 titles/URLs/snippets) and
    marking ``content_truncated=True`` so expanding the card fetches the full row on demand."""
    if (
        message.get("role") != "tool"
        or message.get("tool_name") != "web_search"
        or message.get("content_truncated")
    ):
        return message
    content = message.get("content")
    if not isinstance(content, str) or len(content) <= max_chars:
        return message
    start = content.find("{")
    end = content.rfind("}")
    if start < 0 or end <= start:
        return message
    try:
        parsed = json.loads(content[start : end + 1])
    except ValueError:
        return message
    if not isinstance(parsed, dict):
        return message
    slim_payload = None
    data = parsed.get("data")
    if isinstance(data, dict) and isinstance(data.get("web"), list):
        slim_payload = {**parsed, "data": {**data, "web": _slim_web_search_items(data["web"])}}
    elif isinstance(parsed.get("results"), list):
        slim_payload = {**parsed, "results": _slim_web_search_items(parsed["results"])}
    elif isinstance(parsed.get("web"), list):
        slim_payload = {**parsed, "web": _slim_web_search_items(parsed["web"])}
    if slim_payload is None:
        return message
    encoded = json.dumps(slim_payload, separators=(",", ":"))
    if len(encoded) >= len(content):
        return message
    out = dict(message)
    out["content"] = encoded
    out["content_truncated"] = True
    out["content_bytes"] = len(content.encode("utf-8"))
    out["content_chars"] = len(content)
    return out


def lean_page_message(message: dict, *, image_refs: bool = False, replay_fields: bool = True) -> dict:
    """*message* (a wire row) with the opted-in display projections applied; unchanged otherwise."""
    if image_refs:
        message = _without_referenced_images(message)
    if not replay_fields:
        message = _without_replay_fields(message)
    return message
