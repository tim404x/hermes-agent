"""Streamed tool-call delta assembly for the chat-completions stream (and Relay's accumulator)."""

import json
from typing import Optional

from agent.reasoning_carriers import field
from agent.repetition_guard import ToolArgsWhitespaceWatch


class _ToolCallAccumulator:
    """Assemble streamed tool-call deltas into complete ``tool_calls`` entries
    (``acc``: slot index -> entry dict). Ollama-compatible endpoints reuse index 0
    for every call in a parallel batch, distinguishing them only by id, so a new
    id at an already-seen raw index is redirected to a fresh slot. Conversely,
    Vertex AI's ``stream_function_call_arguments`` mode shifts or increments
    ``index`` across chunks of the SAME tool call while keeping ``id`` constant,
    so a previously seen ``id`` merges back into its canonical slot."""

    def __init__(self, *, abort_degenerate_args: bool = False):
        # Live stream only (Relay's accumulator replays observed chunks and must not raise).
        self._abort_degenerate_args = abort_degenerate_args
        self._ws_watch: dict[int, ToolArgsWhitespaceWatch] = {}
        self.acc: dict = {}
        self._notified: set = set()
        self._last_id_at_idx: dict = {}      # raw_index -> last seen non-empty id
        self._active_slot_by_idx: dict = {}  # raw_index -> current slot in acc
        self._slot_by_id: dict[str, int] = {}  # non-empty tc_id -> canonical slot in acc
        # Argument deltas are collected per slot and joined once in ``materialize`` —
        # ``+=`` per chunk rebuilds the whole string every delta (quadratic on big args).
        self._argument_parts: dict[int, list[str]] = {}
        # slot -> (parts scanned, depth, in_string, escaped, started); see ``_arguments_closed``.
        self._arg_scan: dict[int, tuple] = {}

    def materialize(self) -> dict:
        """Join buffered argument deltas into each entry's ``arguments``; idempotent. Returns ``acc``."""
        for idx, parts in self._argument_parts.items():
            self.acc[idx]["function"]["arguments"] = "".join(parts)
        return self.acc

    def _starts_new_call(self, tc_delta, slot: int) -> bool:
        """Whether a fresh id at a reused raw index opens a new call (Ollama parallel batch) or
        continues the current one. LM Studio and Kimi send a fresh id on every argument fragment
        with no name, and some MiniMax routes resend the same name on each fragment too: only a
        named delta can start a call, and a same-name one only once the current call's arguments
        have closed (two parallel calls of one tool must still split)."""
        name = getattr(getattr(tc_delta, "function", None), "name", None)
        if not name:
            return False
        if name != self.acc.get(slot, {}).get("function", {}).get("name"):
            return True
        return self._arguments_closed(slot)

    def _arguments_closed(self, slot: int) -> bool:
        """Structural completion (brackets balanced outside strings), not strict JSON validity, so a
        repairable call with a trailing comma still ends its slot. Scans only fragments added since
        the last check: linear over the call, and free for providers that never reach here."""
        parts = self._argument_parts.get(slot, [])
        done, depth, in_string, escaped, started = self._arg_scan.get(slot, (0, 0, False, False, False))
        for ch in "".join(parts[done:]):
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
            elif ch == '"':
                in_string = True
            elif ch in "{[":
                depth, started = depth + 1, True
            elif ch in "}]":
                depth -= 1
        self._arg_scan[slot] = (len(parts), depth, in_string, escaped, started)
        return started and depth == 0 and not in_string

    def feed(self, tc_delta) -> Optional[str]:
        """Merge one delta; return the tool name the first time it is complete."""
        raw_idx = getattr(tc_delta, "index", None)
        if raw_idx is None:
            raw_idx = 0
        tc_id = getattr(tc_delta, "id", None)
        if isinstance(tc_id, int) and not isinstance(tc_id, bool):  # Poolside sends integer ids
            tc_id = str(tc_id)
        delta_id = tc_id if isinstance(tc_id, str) and tc_id else ""

        # Vertex AI's stream_function_call_arguments emits the same tool-call id across
        # shifting/incrementing chunk indices (e.g. index=1 thought_signature -> index=0 args,
        # or index=0,1,2,... per fragment). Merge by canonical id first ONLY when the delta
        # continues that call (not a new call on providers that reuse a placeholder id like
        # "call_0" across distinct parallel calls with different names or already-closed args).
        if delta_id and delta_id in self._slot_by_id and not self._starts_new_call(tc_delta, self._slot_by_id[delta_id]):
            idx = self._slot_by_id[delta_id]
            self._active_slot_by_idx[raw_idx] = idx
            self._last_id_at_idx[raw_idx] = delta_id
        else:
            if raw_idx not in self._active_slot_by_idx:
                self._active_slot_by_idx[raw_idx] = (
                    max(self.acc, default=-1) + 1 if raw_idx in self.acc else raw_idx
                )
            if (
                delta_id and raw_idx in self._last_id_at_idx and delta_id != self._last_id_at_idx[raw_idx]
                and self._starts_new_call(tc_delta, self._active_slot_by_idx[raw_idx])
            ):
                self._active_slot_by_idx[raw_idx] = max(self.acc, default=-1) + 1
            elif (
                delta_id and delta_id in self._slot_by_id
                and self._active_slot_by_idx[raw_idx] == self._slot_by_id[delta_id]
                and self._starts_new_call(tc_delta, self._slot_by_id[delta_id])
            ):
                self._active_slot_by_idx[raw_idx] = max(self.acc, default=-1) + 1
            idx = self._active_slot_by_idx[raw_idx]
            if delta_id:
                self._last_id_at_idx[raw_idx] = delta_id
                self._slot_by_id[delta_id] = idx

        entry = self.acc.setdefault(
            idx, {"id": tc_id or "", "type": "function", "function": {"name": "", "arguments": ""}, "extra_content": None},
        )
        parts = self._argument_parts.setdefault(idx, [])
        if tc_id:
            entry["id"] = tc_id
        tc_function = getattr(tc_delta, "function", None)
        if tc_function:
            if getattr(tc_function, "name", None):
                # Assignment, not +=: names arrive complete and some providers (MiniMax via
                # NVIDIA NIM, Vertex stream_function_call_arguments) resend the full name
                # every chunk — += gives "read_fileread_file".
                entry["function"]["name"] = tc_function.name
            if args := getattr(tc_function, "arguments", None):
                if not isinstance(args, str):  # some servers stream the decoded object, not JSON text
                    args = json.dumps(args, ensure_ascii=False)
                parts.append(args)
                if self._abort_degenerate_args:
                    self._ws_watch.setdefault(idx, ToolArgsWhitespaceWatch()).feed(args)
            # Some gateways sign Gemini 3 calls inside ``function``.
            if isinstance(fn_sig := field(tc_function, "thought_signature"), str) and fn_sig:
                entry["thought_signature"] = fn_sig
        extra = getattr(tc_delta, "extra_content", None)
        if extra is None and hasattr(tc_delta, "model_extra"):
            extra = (tc_delta.model_extra if isinstance(tc_delta.model_extra, dict) else {}).get("extra_content")
        if extra is not None:
            from agent.chat_completion_helpers import _dump_if_model
            dumped = _dump_if_model(extra)
            if isinstance(dumped, dict) and isinstance(entry.get("extra_content"), dict):
                merged_extra = dict(entry["extra_content"])
                for k, v in dumped.items():
                    if isinstance(v, dict) and isinstance(merged_extra.get(k), dict):
                        sub = dict(merged_extra[k])
                        for nk, nv in v.items():
                            if nv is None:
                                continue
                            if nv == "" and isinstance(sub.get(nk), str) and sub[nk]:
                                continue
                            sub[nk] = nv
                        merged_extra[k] = sub
                    elif v is not None:
                        if v == "" and isinstance(merged_extra.get(k), str) and merged_extra[k]:
                            continue
                        merged_extra[k] = v
                entry["extra_content"] = merged_extra
            elif dumped or entry.get("extra_content") is None:
                entry["extra_content"] = dumped
        name = entry["function"]["name"]
        if name and idx not in self._notified:
            self._notified.add(idx)
            return name
        return None
