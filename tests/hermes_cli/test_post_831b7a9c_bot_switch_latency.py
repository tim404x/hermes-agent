"""Regression tests for post-831b7a9c Mac Bot Chat switch latency fixes (t_3329f1b9).

Covers:
1. Restricting the SQL/reference MEDIA: tool_preview_chars exemption to non-generic tools.
2. Stripping Gemini thought_signature (tool_calls + reasoning_details), api_content,
   codex_reasoning_items, hidden/projected compaction summary content, and oversized
   web_search snippets on display preview pages, defaulting replay_fields=False when
   tool_preview_chars is set (while keeping non-preview and explicit replay_fields=true
   verbatim), and pre-compressing _MESSAGES_CACHE at gzip level 6.
3. Bounded, debounced, single-flight async Bot Chat _MESSAGES_CACHE refresh and
   change-watcher minimum broadcast floor short-circuit.
4. Lightweight resolve_by_title + get_metadata path avoiding flush_for_read() and
   prompt/model_config blob reads during session.list(title='Bot Chat').
"""

from __future__ import annotations

import gzip
import json
import threading
import time
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from hermes_cli.session_page_lean import (
    lean_page_message,
    preview_web_search_result,
)
from hermes_cli.web_routers import sessions as sessions_router
from persistence.conversation.messages import (
    GENERIC_LARGE_TEXT_TOOL_NAMES,
    TranscriptRead,
    TranscriptView,
)
from persistence.sqlite.conversation._store.core import CANONICAL_BOT_CHAT_TITLE
from tests.contracts._reference.conversation._tool_preview import apply_tool_preview_python
from tests.hermes_cli.test_session_tool_output_previews import (
    _append_batch,
    preview_client,  # noqa: F401
)


# ── 1. MEDIA: tool_preview_chars bypass fix + SQL/Python reference parity ────


@pytest.mark.parametrize("tool_name", ["skill_view", "session_search", "execute_code", "read_file", "terminal"])
def test_generic_tools_mentioning_media_are_truncated_by_tool_preview(preview_client, tool_name):  # noqa: F811
    """Generic text/doc/log tools mentioning 'MEDIA:' in prose/code must NEVER bypass tool_preview_chars."""
    db, client, _ = preview_client
    big_body = ("doc line explaining MEDIA:/abs/path/example.png usage\n" * 200) + "END_MARKER"
    assert len(big_body) > 4096

    _append_batch(db, "preview-sess", [
        {"role": "user", "content": "read docs"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": f"c-{tool_name}", "type": "function", "function": {"name": tool_name, "arguments": "{}"}},
        ]},
        {"role": "tool", "content": big_body, "tool_call_id": f"c-{tool_name}", "tool_name": tool_name},
    ])

    resp = client.get(
        "/api/sessions/preview-sess/messages?limit=120&order=latest&include_compacted=true&tool_preview_chars=2048"
    )
    assert resp.status_code == 200
    rows = resp.json()["messages"]
    tool_row = next(m for m in rows if m.get("tool_call_id") == f"c-{tool_name}")
    assert tool_row["content_truncated"] is True
    assert tool_row["content_chars"] == len(big_body)
    assert tool_row["content_bytes"] == len(big_body.encode("utf-8"))
    assert len(tool_row["content"]) <= 2048

    # Verify exact SQL vs Python contract reference parity.
    raw_rows = [
        {"role": "user", "content": "read docs"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": f"c-{tool_name}", "type": "function", "function": {"name": tool_name, "arguments": "{}"}},
        ]},
        {"role": "tool", "content": big_body, "tool_call_id": f"c-{tool_name}", "tool_name": tool_name},
    ]
    ref_rows = apply_tool_preview_python(raw_rows, limit=2048)
    assert ref_rows[2]["content_truncated"] is True
    assert ref_rows[2]["content"] == tool_row["content"]


def test_non_generic_media_tool_stays_whole(preview_client):  # noqa: F811
    """Non-generic media-producing plugin tools with MEDIA: in their body remain whole."""
    db, client, _ = preview_client
    assert "sfx_make" not in GENERIC_LARGE_TEXT_TOOL_NAMES
    body = json.dumps({"path": "/tmp/boom.wav", "note": "MEDIA:/tmp/boom.wav " + ("X" * 4000)})
    _append_batch(db, "preview-sess", [
        {"role": "user", "content": "make sound"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c-sfx", "type": "function", "function": {"name": "sfx_make", "arguments": "{}"}},
        ]},
        {"role": "tool", "content": body, "tool_call_id": "c-sfx", "tool_name": "sfx_make"},
    ])
    resp = client.get(
        "/api/sessions/preview-sess/messages?limit=120&order=latest&include_compacted=true&tool_preview_chars=2048"
    )
    assert resp.status_code == 200
    tool_row = next(m for m in resp.json()["messages"] if m.get("tool_call_id") == "c-sfx")
    assert tool_row["content"] == body
    assert "content_truncated" not in tool_row


# ── 2. Replay stripping, compaction content elision, web_search preview, gzip-6 ──


def test_lean_page_strips_thought_signature_from_tool_calls_and_api_content():
    """Gemini thought_signature in tool_calls/reasoning_details and api_content are stripped
    when replay_fields=False while preserving wire types and unrelated empty dicts."""
    sig = "A" * 2048
    tool_calls = [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "read_file", "arguments": '{"path":"a.py"}'},
            "extra_content": {"google": {"thought_signature": sig}},
        },
        {
            "id": "call_2",
            "type": "function",
            "function": {"name": "noop", "arguments": {}},
            "extra_content": {"google": {"thought_signature": sig, "keep_me": 1}},
        },
    ]
    msg = {
        "role": "assistant",
        "content": "done",
        "tool_calls": json.dumps(tool_calls),
        "reasoning_details": json.dumps([
            {"type": "reasoning.text", "text": "visible thought", "thought_signature": sig, "signature": "S" * 512},
        ]),
        "api_content": [{"type": "text", "text": "server-only replay copy"}],
    }

    # Verbatim when replay_fields=True
    verbatim = lean_page_message(msg, replay_fields=True)
    assert verbatim is msg

    # Stripped when replay_fields=False
    lean = lean_page_message(msg, replay_fields=False)
    assert isinstance(lean["tool_calls"], str)  # wire type preserved
    decoded_tc = json.loads(lean["tool_calls"])
    assert "extra_content" not in decoded_tc[0]  # emptied wrapper pruned
    assert decoded_tc[0]["function"]["name"] == "read_file"
    assert decoded_tc[1]["function"]["arguments"] == {}  # unrelated empty dict preserved
    assert decoded_tc[1]["extra_content"] == {"google": {"keep_me": 1}}

    decoded_rd = json.loads(lean["reasoning_details"])
    assert decoded_rd == [{"type": "reasoning.text", "text": "visible thought"}]
    assert lean["api_content"] is None
    assert "thought_signature" not in json.dumps(lean)


def test_preview_web_search_preserves_hit_count_and_top_six_cards():
    """Oversized wrapped web_search payloads are slimmed cleanly while preserving hit count
    and top 6 titles/URLs/snippets, and setting content_truncated=True."""
    hits = [
        {
            "url": f"https://example.com/{i}",
            "title": f"Result {i}",
            "description": f"Desc {i}: " + ("word " * 800),
            "position": i + 1,
        }
        for i in range(8)
    ]
    wrapped = (
        '<untrusted_tool_result source="web_search">\n'
        + json.dumps({"success": True, "data": {"web": hits}})
        + "\n</untrusted_tool_result>"
    )
    msg = {"role": "tool", "tool_name": "web_search", "tool_call_id": "c-ws", "content": wrapped}
    out = preview_web_search_result(msg, 2048)
    assert out["content_truncated"] is True
    assert out["content_chars"] == len(wrapped)
    assert out["content_bytes"] == len(wrapped.encode("utf-8"))
    parsed = json.loads(out["content"])
    web = parsed["data"]["web"]
    assert len(web) == 8  # exact hit count preserved for toolResultCount
    for i in range(6):
        assert web[i]["url"] == f"https://example.com/{i}"
        assert web[i]["title"] == f"Result {i}"
        assert len(web[i]["description"]) <= 321
        assert web[i]["description"].endswith("…")
    # Hits beyond index 6 drop verbose descriptions
    assert "description" not in web[6]
    assert web[6]["url"] == "https://example.com/6"


def test_tool_preview_chars_defaults_replay_fields_false_and_preserves_explicit_opt_in(preview_client):  # noqa: F811
    """Display preview pages (tool_preview_chars set) default replay_fields=False, dropping
    thought_signature/codex_reasoning_items/compaction blobs; explicit replay_fields=true
    and non-preview requests remain verbatim."""
    from session_rules.turns import _HISTORICAL_SUMMARY_PREFIXES, _SUMMARY_END_MARKER

    db, client, _ = preview_client
    sig = "Z" * 1500
    compaction_body = (
        _HISTORICAL_SUMMARY_PREFIXES[0]
        + "\n"
        + ("Summary detail line.\n" * 3000)
        + f"\n{_SUMMARY_END_MARKER}\n\n"
        + "What is our live status?"
    )
    _append_batch(db, "preview-sess", [
        {"role": "user", "content": compaction_body},
        {
            "role": "assistant",
            "content": "Checking now.",
            "tool_calls": [
                {
                    "id": "c-ts",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path":"x.py"}'},
                    "extra_content": {"google": {"thought_signature": sig}},
                }
            ],
            "codex_reasoning_items": json.dumps([
                {"type": "reasoning", "summary": [{"type": "summary_text", "text": "plan"}], "encrypted_content": "E" * 2000}
            ]),
        },
        {"role": "tool", "content": "ok", "tool_call_id": "c-ts", "tool_name": "read_file"},
    ])

    # 1. Non-preview request: verbatim default (replay_fields=True)
    r_verbatim = client.get("/api/sessions/preview-sess/messages?limit=120&order=latest&include_compacted=true")
    assert r_verbatim.status_code == 200
    txt_verbatim = r_verbatim.text
    assert sig in txt_verbatim
    assert "encrypted_content" in txt_verbatim
    comp_v = r_verbatim.json()["messages"][0]
    assert len(comp_v["content"]) > 50_000
    assert comp_v["display_content"] == "What is our live status?"

    # 2. Preview request without explicit replay_fields: defaults replay_fields=False
    r_preview = client.get(
        "/api/sessions/preview-sess/messages?limit=120&order=latest&include_compacted=true&tool_preview_chars=2048"
    )
    assert r_preview.status_code == 200
    txt_preview = r_preview.text
    assert sig not in txt_preview
    assert "thought_signature" not in txt_preview
    assert "encrypted_content" not in txt_preview
    comp_p = r_preview.json()["messages"][0]
    assert comp_p["content"] == ""
    assert comp_p["display_content"] == "What is our live status?"

    # 3. Preview request with explicit replay_fields=true: opts back in
    r_opt_in = client.get(
        "/api/sessions/preview-sess/messages?limit=120&order=latest&include_compacted=true"
        "&tool_preview_chars=2048&replay_fields=true"
    )
    assert r_opt_in.status_code == 200
    assert sig in r_opt_in.text
    assert "encrypted_content" in r_opt_in.text


def test_messages_cache_uses_gzip_level_6():
    """Cached HTTP /messages responses use gzip level 6 rather than level 1."""
    assert sessions_router._MESSAGES_CACHE_GZIP_LEVEL == 6
    sample = json.dumps({"messages": [{"role": "assistant", "content": "alpha beta gamma " * 200} for _ in range(30)]}).encode()
    gz1 = gzip.compress(sample, compresslevel=1)
    gz6 = gzip.compress(sample, compresslevel=sessions_router._MESSAGES_CACHE_GZIP_LEVEL)
    assert len(gz6) <= len(gz1)


# ── 3. Bounded, debounced, single-flight async Bot Chat cache refresh ────────


def test_async_bot_chat_refresh_coalesces_and_rechecks_cleanly():
    """schedule_bot_chat_refresh is gated when disabled, coalesces burst triggers,
    runs off-loop in a single worker, and rechecks trailing writes during in-flight."""
    sessions_router.stop_bot_chat_refresh()
    assert sessions_router.schedule_bot_chat_refresh("default") is False

    calls: list[tuple[object, bool]] = []
    started = threading.Event()
    release = threading.Event()
    second_done = threading.Event()

    def fake_prewarm(profile, *, warm_projection=True):
        calls.append((profile, warm_projection))
        if len(calls) == 1:
            started.set()
            release.wait(timeout=2.0)
        elif len(calls) >= 2:
            second_done.set()
        return True

    sessions_router.enable_bot_chat_auto_refresh()
    try:
        with patch.object(sessions_router, "prewarm_bot_chat_page", side_effect=fake_prewarm):
            # Burst of 5 triggers within debounce window coalesces into 1 worker call
            for _ in range(5):
                assert sessions_router.schedule_bot_chat_refresh("apex", debounce_s=0.05, max_wait_s=0.2) is True
            assert started.wait(timeout=2.0)
            # Trigger while first refresh is in-flight -> sets recheck and runs a 2nd pass after release
            assert sessions_router.schedule_bot_chat_refresh("apex", debounce_s=0.02, max_wait_s=0.2) is True
            release.set()
            assert second_done.wait(timeout=2.0)
        assert len(calls) == 2
        assert all(p == "apex" and wp is False for p, wp in calls)
    finally:
        sessions_router.stop_bot_chat_refresh()


# ── 4. Lightweight resolve_by_title + get_metadata (no flush_for_read) ───────


def test_get_metadata_and_resolve_by_title_skip_flush_and_prompt_blobs(tmp_path):
    """get_metadata and resolve_by_title return accurate scalar identity/state without
    calling flush_for_read() or loading multi-hundred-KB system_prompt/model_config blobs."""
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session

    with open_persistence(profile_scope(home=tmp_path)) as store:
        seed_session(
            store,
            "bot-root-1",
            "desktop",
            system_prompt="P" * 50_000,
            model_config={"huge": "M" * 50_000},
        )
        store.sessions.set_title("bot-root-1", CANONICAL_BOT_CHAT_TITLE)
        seed_session(store, "bot-branch-2", "desktop")
        store.sessions.set_title("bot-branch-2", f"{CANONICAL_BOT_CHAT_TITLE} #2")
        seed_session(store, "reg-1", "desktop")
        store.sessions.set_title("reg-1", "Project Sync")
        seed_session(store, "reg-2", "desktop")
        store.sessions.set_title("reg-2", "Project Sync #2")

        holder = store.sessions._store.holder()
        with patch.object(holder, "flush_for_read", side_effect=AssertionError("must not flush_for_read")):
            assert store.sessions.resolve_by_title(CANONICAL_BOT_CHAT_TITLE) == "bot-root-1"
            assert store.sessions.resolve_by_title("Project Sync") == "reg-2"
            meta = store.sessions.get_metadata("bot-root-1")
            assert meta is not None
            assert meta.session_id == "bot-root-1"
            assert meta.title == CANONICAL_BOT_CHAT_TITLE
            assert meta.source == "desktop"
            assert meta.system_prompt is None
            assert meta.model_config == {}

        # Deliberately archived Bot Chat still releases canonical title
        store.sessions.set_archived("bot-root-1", True)
        with patch.object(holder, "flush_for_read", side_effect=AssertionError("must not flush_for_read")):
            assert store.sessions.resolve_by_title(CANONICAL_BOT_CHAT_TITLE) is None


# ── 5. Adversarial-review regression guards ──────────────────────────────────


def test_sidecar_steer_display_content_survives_replay_stripping(preview_client):  # noqa: F811
    """Sidecar mid-turn steer rows (#132165) store the steer marker only in api_content;
    _project_for_display must extract display_content BEFORE stripping api_content."""
    from agent.prompt_builder import STEER_DISPLAY_KIND, format_steer_marker

    db, client, _ = preview_client
    _append_batch(db, "preview-sess", [
        {
            "role": "user",
            "content": "original opener prompt",
            "api_content": format_steer_marker("actually stop and check auth.py").lstrip(),
            "display_kind": STEER_DISPLAY_KIND,
        },
        {"role": "assistant", "content": "Checking auth.py now."},
    ])
    resp = client.get(
        "/api/sessions/preview-sess/messages?limit=120&order=latest&include_compacted=true&tool_preview_chars=2048"
    )
    assert resp.status_code == 200
    user_row = resp.json()["messages"][0]
    assert user_row["display_kind"] == STEER_DISPLAY_KIND
    assert user_row["display_content"] == "actually stop and check auth.py"
    assert user_row.get("api_content") is None


def test_tool_call_dict_arguments_keep_data_signature_and_projection_keys():
    """Tool-call arguments/args/input are opaque; replay stripping must never delete
    legitimate 'data', 'signature', or 'projection' keys from tool inputs."""
    sig = "T" * 1024
    msg = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call_dict_args",
                "type": "function",
                "function": {
                    "name": "custom_tool",
                    "arguments": {"data": {"email": "a@b.com"}, "signature": "Tim", "projection": "v2"},
                },
                "args": {"data": 1, "signature": "s"},
                "input": {"projection": "p", "data": [1, 2]},
                "extra_content": {"google": {"thought_signature": sig}},
            }
        ],
    }
    lean = lean_page_message(msg, replay_fields=False)
    tc = lean["tool_calls"][0]
    assert "extra_content" not in tc
    assert tc["function"]["arguments"] == {"data": {"email": "a@b.com"}, "signature": "Tim", "projection": "v2"}
    assert tc["args"] == {"data": 1, "signature": "s"}
    assert tc["input"] == {"projection": "p", "data": [1, 2]}


def test_image_refs_rewrites_whole_line_hints_and_ignores_inline_prose(tmp_path):
    """Whole-line [Image attached at: ...] hints are rewritten to @image:... so Desktop
    renders thumbnails; inline prose mentioning [Image attached at: ...] never strips a
    pasted screenshot."""
    shot = tmp_path / "my shot.png"
    shot.write_bytes(b"\x89PNG fake")
    data_uri = "data:image/png;base64," + "A" * 128

    native_msg = {
        "role": "user",
        "content": [
            {"type": "text", "text": f"Caption\n\n[Image attached at: {shot}]"},
            {"type": "image_url", "image_url": {"url": data_uri}},
        ],
    }
    lean = lean_page_message(native_msg, image_refs=True, replay_fields=True)
    assert len(lean["content"]) == 1
    assert lean["content"][0]["text"] == f'Caption\n\n@image:"{shot}"'

    prose_msg = {
        "role": "user",
        "content": [
            {"type": "text", "text": f"See how [Image attached at: {shot}] works in logs"},
            {"type": "image_url", "image_url": {"url": data_uri}},
        ],
    }
    kept = lean_page_message(prose_msg, image_refs=True, replay_fields=True)
    assert len(kept["content"]) == 2
    assert kept["content"][1]["image_url"]["url"] == data_uri


def test_preview_web_search_keeps_full_urls_skips_blank_snippets_and_escapes_surrogates():
    """web_search preview never truncates URLs, skips whitespace-only snippet to pick
    description, and serializes safely even when input contains escaped lone surrogates."""
    long_url = "https://example.com/" + ("a" * 600)
    raw = json.dumps({
        "results": [
            {"url": long_url, "title": "Hit 1", "snippet": "   ", "description": "Real desc " + ("x" * 2500)},
        ]
    }).replace("Hit 1", "Hit 1 \\ud800")
    msg = {"role": "tool", "tool_name": "web_search", "tool_call_id": "c-ws-edge", "content": raw}
    out = preview_web_search_result(msg, 2048)
    assert out["content_truncated"] is True
    # Must encode cleanly as UTF-8 for HTTP response bytes
    out["content"].encode("utf-8")
    parsed = json.loads(out["content"])
    hit = parsed["results"][0]
    assert hit["url"] == long_url
    assert hit["description"].startswith("Real desc ")


def test_stop_bot_chat_refresh_clears_cancelled_queued_profiles_and_preserves_default():
    """Cancelling queued futures in stop_bot_chat_refresh must never strand profiles in
    _BOT_CHAT_REFRESH_INFLIGHT, and explicit 'default' must not be coerced to None."""
    sessions_router.stop_bot_chat_refresh()
    started = threading.Event()
    release = threading.Event()
    seen_profiles: list[object] = []

    def blocking_prewarm(profile, *, warm_projection=True):
        seen_profiles.append(profile)
        if profile == "prof_a":
            started.set()
            release.wait(timeout=2.0)
        return True

    sessions_router.enable_bot_chat_auto_refresh()
    try:
        with patch.object(sessions_router, "prewarm_bot_chat_page", side_effect=blocking_prewarm):
            assert sessions_router.schedule_bot_chat_refresh("prof_a", debounce_s=0.0, max_wait_s=0.0) is True
            assert started.wait(timeout=2.0)
            # Queue prof_b behind blocked prof_a in the 1-worker pool
            assert sessions_router.schedule_bot_chat_refresh("prof_b", debounce_s=0.0, max_wait_s=0.0) is True
            time.sleep(0.05)
            # Stop cancels queued prof_b and bumps generation
            sessions_router.stop_bot_chat_refresh()
            release.set()
            time.sleep(0.05)

            # Re-enabling and scheduling prof_b + explicit "default" must run both cleanly
            done_b = threading.Event()
            done_def = threading.Event()
            seen_after: list[object] = []

            def second_prewarm(profile, *, warm_projection=True):
                seen_after.append(profile)
                if profile == "prof_b":
                    done_b.set()
                elif profile == "default":
                    done_def.set()
                return True

            sessions_router.enable_bot_chat_auto_refresh()
            with patch.object(sessions_router, "prewarm_bot_chat_page", side_effect=second_prewarm):
                assert sessions_router.schedule_bot_chat_refresh("prof_b", debounce_s=0.0, max_wait_s=0.0) is True
                assert sessions_router.schedule_bot_chat_refresh("default", debounce_s=0.0, max_wait_s=0.0) is True
                assert done_b.wait(timeout=2.0)
                assert done_def.wait(timeout=2.0)
            assert "prof_b" in seen_after
            assert "default" in seen_after
    finally:
        sessions_router.stop_bot_chat_refresh()


def test_legacy_local_target_loads_full_model_config_for_adoption(tmp_path):
    """_prepare_local_target must load the full flushed row (including model_config) on the
    cold legacy adoption branch so runtime overrides are preserved."""
    from types import SimpleNamespace
    from gateway.session_local_title import _prepare_local_target
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session

    with open_persistence(profile_scope(home=tmp_path)) as store:
        seed_session(
            store,
            "legacy-sess-1",
            "desktop",
            model_config={"provider": "openrouter", "base_url": "https://custom.invalid/v1"},
        )
        target = _prepare_local_target(SimpleNamespace(persistence=store), "legacy-sess-1")
        assert target.kind == "legacy"
        assert target.legacy_row is not None
        assert target.legacy_row.model_config == {
            "provider": "openrouter",
            "base_url": "https://custom.invalid/v1",
        }

