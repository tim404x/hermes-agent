"""Session dashboard routes.

Three routers because global route order matters: ``list_router`` (GET
/api/sessions) mounts before the profiles ``sessions_router``, ``search_router``
right after it, ``manage_router`` (mutation/detail) much later.  web_server-owned
helpers are reached via the late-binding seam so monkeypatching keeps working.
"""

import asyncio
import contextlib
import contextvars
import functools
import gzip
import hashlib
import json
import os
import re
import sqlite3
import threading
import time
import weakref
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Callable, Optional

from fastapi import APIRouter, HTTPException, Query, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.responses import Response, StreamingResponse

from tui_gateway import git_probe

from agent.display_row_typing import find_bot_brief
from hermes_cli.session_listing import subagent_listing_scope, with_internal_listing_excludes
from hermes_cli.web_deps import late
from hermes_cli.web_server_gateway import _strip_session_list_rows
from hermes_cli.web_server_sessions import (
    _session_count, _session_latest_descendant, _session_rows, drop_dead_turn_clock)
from hermes_cli.web_models import (
    BulkDeleteSessions, SessionImport, SessionOwnerBackfill, SessionPrune, SessionRename)
from hermes_cli.web_routers._common import (
    CORRUPT_STORE_DETAIL, corrupt_store_as_status, corrupt_store_status, log as _log, destructive_profile, http_failure,
    is_transient_store_error,
)
from persistence.conversation.messages import TranscriptCursor, TranscriptRead, TranscriptView
from persistence.conversation.sessions import (
    CANONICAL_BOT_CHAT_TITLE, SessionCountQuery, SessionOrder, SessionQuery, SessionWindow)
from persistence.core.errors import AuthorityRefusal, CorruptStoreError, PersistenceError, SearchIndexCorrupt, StoreReplaced
from session_rules.activity import session_is_active
from persistence.core.health import StorageState
from persistence.housekeeping.maintenance import PruneCriteria
from persistence_assembly import profile_scope, storage_health, store_location
from session_retention import prune_with_cleanup
from storage_errors import is_malformed_db_error

list_router = APIRouter()
search_router = APIRouter()
manage_router = APIRouter()

_cron_default_profile = late("_cron_default_profile", "hermes_cli.web_server_cron")
_cron_profile_home = late("_cron_profile_home", "hermes_cli.web_server_cron")
_open_session_db_for_profile = late("_open_session_db_for_profile", "hermes_cli.web_server_sessions")
_session_db_path_for_profile = late("_session_db_path_for_profile", "hermes_cli.web_server_sessions")
_REAL_LATE_OPEN_SESSION_DB_FOR_PROFILE = _open_session_db_for_profile
_REAL_LATE_SESSION_DB_PATH_FOR_PROFILE = _session_db_path_for_profile

_NOT_FOUND = "Session not found"

# Annotated keeps the Python default a real None, so an in-process call that omits
# it reads full rows instead of handing a Query object to TranscriptRead.
_ToolPreviewChars = Annotated[Optional[int], Query(ge=1, le=65536)]

# CRITICAL — every literal-path route on ``manage_router`` MUST be declared
# BEFORE the templated ``/api/sessions/{session_id}`` family. Starlette matches
# in registration order and ``{session_id}`` is unconstrained, so e.g.
# ``DELETE /api/sessions/empty`` would otherwise be taken as "the session with
# id 'empty'" (404, or worse, deleting the wrong row). Move the block as a unit.

# Stream-safe import: FastAPI otherwise buffers an arbitrarily large JSON body
# before the store can enforce its own per-session and transaction limits.
_SESSION_IMPORT_MAX_BYTES = 25 * 1024 * 1024


async def _read_session_import_body(request: Request) -> bytes:
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > _SESSION_IMPORT_MAX_BYTES:
            raise HTTPException(status_code=413, detail="Session import payload is too large")
        body.extend(chunk)
    return bytes(body)


# Prune filters forwarded to the store; string filters map "" -> None.
_PRUNE_STR_FILTERS = (
    "source", "title_like", "end_reason", "cwd_prefix", "model_like", "provider",
    "user_id", "chat_id", "chat_type", "branch_like")
_PRUNE_NUM_FILTERS = (
    "min_messages", "max_messages", "min_tokens", "max_tokens",
    "min_tool_calls", "max_tool_calls")


_PRUNE_ROW_KEYS = ("id", "source", "title", "model", "started_at", "last_active", "message_count")


def _prune_plan(body: SessionPrune) -> tuple[Optional[float], Optional[str], dict]:
    """``(older_than_days, source, PruneCriteria fields)`` for *body*; 400 on a bad cutoff."""
    has_window = body.started_before is not None or body.started_after is not None
    if body.older_than_days is not None and body.older_than_days < 1 and not has_window:
        raise HTTPException(status_code=400, detail="older_than_days must be >= 1")
    # Mirror the CLI: the implicit 90-day cutoff only applies to a truly bare
    # prune. Any attribute filter suppresses it unless older_than_days was
    # explicitly sent.
    attr_filters_set = any(
        getattr(body, f) is not None for f in _PRUNE_STR_FILTERS + _PRUNE_NUM_FILTERS)
    effective_older_than = body.older_than_days
    if has_window or (attr_filters_set and "older_than_days" not in body.model_fields_set):
        effective_older_than = None
    return effective_older_than, body.source or None, dict(
        started_before=body.started_before, started_after=body.started_after,
        archived=None if body.include_archived else False,
        **{f: (getattr(body, f) or None) for f in _PRUNE_STR_FILTERS if f != "source"},
        **{f: getattr(body, f) for f in _PRUNE_NUM_FILTERS})


def _prune_sessions(body: SessionPrune):
    """Delete ended sessions matching filters (mirrors `hermes sessions prune`)."""
    from hermes_cli.config import get_hermes_home
    effective_older_than, source, fields = _prune_plan(body)
    profile_home = _cron_profile_home(body.profile)[1] if body.profile else get_hermes_home()
    with _profile_store(body.profile, read_only=body.dry_run) as store:
        criteria = PruneCriteria(**fields)
        skipped_open = store.maintenance.count_open_prune_matches(effective_older_than, source, criteria=criteria)
        if body.dry_run:
            # Same whole-lineage selection prune_sessions applies, so the preview lists what it deletes.
            rows = store.maintenance.list_prune_candidates(
                effective_older_than, source, criteria=criteria, whole_lineages=True)
            return {
                "ok": True,
                "removed": 0,
                "matched": len(rows),
                "skipped_open": skipped_open,
                # Rows are ordered by last activity, not creation time.
                "oldest_last_active": rows[0].last_active if rows else None,
                "newest_last_active": rows[-1].last_active if rows else None,
                "oldest_started_at": min(r.started_at for r in rows) if rows else None,
                "newest_started_at": max(r.started_at for r in rows) if rows else None,
                "sessions": [{k: getattr(r, "session_id" if k == "id" else k) for k in _PRUNE_ROW_KEYS}
                             for r in rows]}
        sessions_dir = profile_home / "sessions"
        outcome = prune_with_cleanup(
            store, store.scope.profile_dir, sessions_dir if sessions_dir.exists() else None,
            effective_older_than, source, criteria=criteria, exclude_active_write_guards=True,
            media_root=_media_root())
        return {"ok": True, "removed": outcome.count, "skipped_open": skipped_open}


def _csv(value: Optional[str]) -> list[str]:
    """Split a comma-separated query param into stripped, non-empty items."""
    return [s.strip() for s in (value or "").split(",") if s.strip()]


def _is_active(row: dict, now: float) -> bool:
    last_active = row["last_active"] if "last_active" in row else row.get("started_at")
    return session_is_active(row.get("ended_at"), last_active, now)


def _encode_conditional_list(payload: dict) -> tuple[bytes, str]:
    """Serialize a list payload to compact UTF-8 JSON bytes and its raw SHA-256 hex digest.

    Encoded identically to FastAPI's default JSON response (trying ``json.dumps`` directly
    for plain-JSON payloads and falling back to ``jsonable_encoder`` only on ``TypeError``).
    Storing the raw digest without the ``-gzip`` suffix lets one cached encoding serve both
    compressed and identity callers.
    """
    try:
        encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=None, separators=(",", ":"))
    except TypeError:
        encoded = ""
    # jsonable_encoder defaults to sqlalchemy_safe=True and strips dict keys starting with "_sa".
    # Scan the encoded text in C; fall back only when `"_sa` appears (matches nested keys verbatim).
    if not encoded or '"_sa' in encoded:
        encoded = json.dumps(jsonable_encoder(payload), ensure_ascii=False, allow_nan=False,
                             indent=None, separators=(",", ":"))
    body = encoded.encode("utf-8")
    return body, hashlib.sha256(body).hexdigest()


def _conditional_response_from_encoded(request: Optional[Request], body: bytes, digest: str) -> Response:
    """Build a 200 or 304 response from pre-encoded bytes and their SHA-256 hex digest."""
    minimum = request.scope.get("hermes.gzip_minimum") if request is not None else None
    variant = "-gzip" if minimum is not None and len(body) >= minimum else ""
    etag = f'"{digest}{variant}"'
    headers = {"ETag": etag, "Cache-Control": "no-cache"}

    if _if_none_match_hits(request, etag):
        return Response(status_code=304, headers={**headers, "Vary": "Accept-Encoding"})

    return Response(content=body, media_type="application/json", headers=headers)


def _conditional_list_response(request: Optional[Request], payload: dict) -> Response:
    """Serialize a list payload with a content ETag; honor If-None-Match (#165247).

    A reconnect refreshes session lists even when nothing moved. The ETag covers
    the EXACT response bytes — every volatile field (rows, totals, ``is_active``,
    storage flags) is inside the hashed body, so a 304 can never hide a change —
    and a matching conditional GET answers 304 with no body: zero JSON crosses
    the wire and the client keeps its list.

    ``no-cache`` (store, but always revalidate) is the deliberate pairing: this
    is private per-profile state that any session mutation can change, so a
    heuristic browser freshness window is wrong for it, while revalidation with
    the saved ETag is exactly the cheap path this route offers. The body is
    encoded exactly as FastAPI's default JSON response would encode it.
    """
    body, digest = _encode_conditional_list(payload)
    return _conditional_response_from_encoded(request, body, digest)


def _conditional_bytes_response(request: Optional[Request], body: bytes) -> Response:
    return _conditional_response_from_encoded(request, body, hashlib.sha256(body).hexdigest())


def _if_none_match_hits(request: Optional[Request], etag: str) -> bool:
    """RFC 9110 If-None-Match: ``*`` always hits; otherwise any listed
    entity-tag matching our current one hits (weak comparison, so ``W/`` is ignored)."""
    header = request.headers.get("if-none-match") if request is not None else None

    if not header:
        return False

    if header.strip() == "*":
        return True

    return any(token.strip().removeprefix("W/") == etag for token in header.split(","))


def _can_use_ro_pool() -> bool:
    from hermes_cli import web_server_sessions as _wss
    return (
        _open_session_db_for_profile is _REAL_LATE_OPEN_SESSION_DB_FOR_PROFILE
        and _session_db_path_for_profile is _REAL_LATE_SESSION_DB_PATH_FOR_PROFILE
        and _wss._open_session_db_for_profile is _wss._REAL_OPEN_SESSION_DB_FOR_PROFILE
        and _wss._open_session_db_at_path is _wss._REAL_OPEN_SESSION_DB_AT_PATH
    )


@contextlib.contextmanager
def _profile_store(profile: Optional[str], *, read_only: bool):
    """The profile's storage interface handle (a pooled reader when ``read_only``), released on exit."""
    if read_only and _can_use_ro_pool():
        from hermes_cli import web_server_sessions as _wss
        with _wss._borrow_ro_session_db(_wss._session_db_path_for_profile(profile)) as store:
            yield store
        return
    store = _open_session_db_for_profile(profile, read_only=read_only)
    try:
        yield store
    finally:
        store.close()


def _media_root() -> str:
    """The retained media root a delete's retired admissions are checked against."""
    from gateway.session_ingress_media import native_inputs_root

    return str(native_inputs_root())


async def _write_or_hand_to_owner(profile: Optional[str], fn: Callable, owner_params: dict):
    """``fn(store)`` under the exclusive owner lock, or *owner_params* run by the gateway owning the
    home (``_maintain_via_gateway_owner``): ``(via_owner, result)``."""
    def run():
        with _profile_store(profile, read_only=False) as store:
            return fn(store)
    from hermes_cli.web_server_sessions import _maintain_via_gateway_owner
    return await _maintain_via_gateway_owner(profile, owner_params, run)


def _with_db(profile: Optional[str], fn: Callable, *, read_only: bool):
    """Open the profile's storage interface handle, run ``fn(store)``, always close."""
    def run():
        with _profile_store(profile, read_only=read_only) as store:
            return fn(store)
    if read_only:
        return run()
    from hermes_cli.web_server_sessions import _with_session_maintenance
    return _with_session_maintenance(profile, run)


# One background backfill at a time, never on a request: a damaged segment's first read is served by
# the unindexed path and only queues its heal; the segments queued or running now, by home.
_DISPLAY_INDEX_HEALER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="display-index-heal")
_DISPLAY_INDEX_HEALS: dict[tuple[str, str], asyncio.Future] = {}


def _owner_stopping(authority) -> bool:
    return bool(getattr(authority, "retiring", False) or getattr(authority, "_stopping", False))


def _heal_display_index(authority, profile: Optional[str], home: Path, segment: str) -> None:
    """Backfill *segment*'s missing display slots (``ensure_display_index``, the write the gateway's
    ``session.transcript`` makes) so its pages stop scanning the whole session: on the live owner's own
    store when this process's gateway serves the home, else under this heal's own maintenance
    reservation, held for the whole write (a home anyone else holds raises ``OwnershipConflict``)."""
    from gateway.runtime_ownership import exclusive_maintenance
    if authority is not None:
        if not _owner_stopping(authority):  # queued before the owner stopped, reached after: skipped
            from gateway.session_persistence import authority_persistence
            authority_persistence(authority).messages.ensure_display_index(segment)
        return
    with exclusive_maintenance([home]):
        with _profile_store(profile, read_only=False) as store:
            store.messages.ensure_display_index(segment)


async def _run_display_index_heal(authority, profile: Optional[str], home: Path, segment: str) -> None:
    from gateway.runtime_ownership import OwnershipConflict
    # ``submit`` queues the work before it starts a worker thread, so one whose thread failed to start
    # stays queued and a later submission's worker would run it untracked: it runs only once its own
    # submission returned. The request's profile scope travels with it (``_profile_store(None)``).
    submitted, decided, run = [], threading.Event(), contextvars.copy_context().run

    def heal() -> None:
        decided.wait()
        if submitted:
            run(_heal_display_index, authority, profile, home, segment)
    try:
        try:
            pending = asyncio.get_running_loop().run_in_executor(_DISPLAY_INDEX_HEALER, heal)
            submitted.append(True)
        finally:
            decided.set()
        await pending
    except OwnershipConflict:
        pass  # held elsewhere: pages read the unindexed path until that holder backfills it
    except (PersistenceError, OSError, sqlite3.Error, RuntimeError):  # contention, an unreadable lock, no thread
        _log.debug("display index backfill of %s skipped", segment, exc_info=True)


def _queue_display_index_heal(request: Optional[Request], profile: Optional[str], home: Path, segment: str) -> None:
    """Queue *segment*'s backfill unless it is already queued (on the event loop, so this check and an
    owner's stop never interleave). When this process's gateway serves *home* the heal is that owner's
    tracked work (``track_mutation``): its retirement and shutdown wait for it before the store closes or
    the reservation is released, and a stopping owner queues none. Any failure leaves the unindexed path."""
    from gateway.session_authorities import authority_for_home
    from gateway.session_runtime_workers import track_mutation
    key = (str(home), segment)
    runner = None if request is None else getattr(request.app.state, "gateway_runner", None)
    authority = None if runner is None else authority_for_home(runner, home)
    if key in _DISPLAY_INDEX_HEALS or (authority is not None and _owner_stopping(authority)):
        return
    heal = _run_display_index_heal(authority, profile, home, segment)
    task = asyncio.ensure_future(heal) if authority is None else track_mutation(authority, heal)
    _DISPLAY_INDEX_HEALS[key] = task
    task.add_done_callback(lambda _done: _DISPLAY_INDEX_HEALS.pop(key, None))


# Transcript reads (a page, a prompt window, the timeline, one message) scale with the chat, not the
# request: a long compaction lineage can still cost seconds, and on the loop's default executor a few of
# them in flight held every other endpoint's ``asyncio.to_thread`` call (status, profiles, config) behind
# them (#164919). Their own pool bounds that to transcript reads; a pool thread starts on first use.
_TRANSCRIPT_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="transcript-read")


async def _on_transcript_pool(fn: Callable, *args, **kwargs):
    """``fn(*args, **kwargs)`` on the transcript pool, in this request's context (its profile scope), as
    ``asyncio.to_thread`` would run it on the default executor."""
    context = contextvars.copy_context()
    return await asyncio.get_running_loop().run_in_executor(
        _TRANSCRIPT_POOL, functools.partial(context.run, fn, *args, **kwargs))


def _serving_profile(profile: Optional[str]) -> str:
    """The profile name rows are stamped with: the requested one, else the
    serving process's own — so default-profile rows never circulate unowned."""
    return _cron_profile_home(profile)[0] if profile else _cron_default_profile()


def _resolve_session_id(store, session_id: str) -> Optional[str]:
    """Resolve *session_id*; a corrupt store (prefix scan raises "malformed") is
    reported as 503 with the actual problem instead of a misleading 404."""
    try:
        return store.sessions.resolve_id(session_id)
    except CorruptStoreError as exc:
        if isinstance(exc.__cause__, sqlite3.DatabaseError) and not is_malformed_db_error(exc.__cause__):
            raise
        _log.error("state.db is corrupt while resolving session %s: %s", session_id, exc)
        raise HTTPException(
            status_code=503,
            detail=(
                "Session store is corrupt (database disk image is malformed). "
                "Sessions cannot be read until it is repaired — run "
                "`hermes doctor` for diagnosis."),
        ) from exc
    except StoreReplaced:
        # Same 503 payload as the analytics reads (#110054).
        with corrupt_store_as_status(store_location(store.scope)):
            raise


# ``le=100`` on limit: an unbounded limit lets one request drag every session
# row (plus correlated-subquery preview work) out of SQLite in a single hit.
@list_router.get("/api/sessions")
def get_sessions(
    request: Request,
    limit: int = Query(20, ge=0, le=100), offset: int = Query(0, ge=0), min_messages: int = 0,
    archived: str = "exclude", order: str = "created", source: str | None = None, sources: str | None = None,
    exclude_sources: str | None = None, cwd_prefix: str | None = None, full: bool = False,
    profile: Optional[str] = None):
    """List sessions.

    ``order=recent`` sorts by latest activity across the compression chain, so
    a long-running chat stays on page one after it auto-compresses onto a fresh
    id.  Rows omit ``system_prompt`` / ``model_config`` unless ``full=1``.
    """
    if archived not in ("exclude", "only", "include"):
        raise HTTPException(
            status_code=400, detail="archived must be one of: exclude, only, include")
    if order not in ("created", "recent"):
        raise HTTPException(status_code=400, detail="order must be one of: created, recent")
    profile_name = _cron_profile_home(profile)[0] if profile else None
    try:
        store = _open_session_db_for_profile(profile, read_only=True)
        try:
            home = _session_db_path_for_profile(profile).parent
            min_message_count = max(0, min_messages)
            archived_only = archived == "only"
            include_archived = archived == "include"
            # Source scoping: the desktop splits recents (exclude=cron) from
            # the cron-jobs section (source=cron) into two independent lists.
            source_list = _csv(sources)
            caller_exclude = _csv(exclude_sources) or None
            include_subagents, exclude_list = subagent_listing_scope(
                home, source=source or None, sources=source_list or None,
                exclude_sources=caller_exclude)
            # Unscoped callers (no source/sources/exclude_sources) don't see internal worker runs.
            if not caller_exclude:
                exclude_list = with_internal_listing_excludes(
                    exclude_list, source=source or None, sources=source_list or None)
            scope = dict(
                source=source or None, sources=source_list or None,
                exclude_sources=exclude_list or None, cwd_prefix=(cwd_prefix or None),
                min_message_count=min_message_count, include_archived=include_archived,
                archived_only=archived_only, include_subagents=include_subagents)
            sessions = _session_rows(
                store,
                limit=limit,
                offset=offset,
                order_by_last_active=order == "recent",
                # Skip the system_prompt blob inside SQLite too (pairs with
                # _strip_session_list_rows below).
                compact_rows=not full,
                include_pinned=True,
                **scope)
            total = _session_count(store, **scope)
            now = time.time()
            row_profile = profile_name or _cron_default_profile()
            for s in sessions:
                s["is_active"] = _is_active(s, now)
                drop_dead_turn_clock(s)
                s["profile"] = row_profile
                s["is_default_profile"] = row_profile == "default"
                # SQLite stores the flags as 0/1; expose real JSON booleans.
                s["archived"] = bool(s.get("archived"))
                s["pinned"] = bool(s.get("pinned"))
            if not full:
                _strip_session_list_rows(sessions)
            # ``storage`` tells an empty page apart from an unreadable store (#72046); same
            # ``{profile: "corrupt"}`` shape as the /api/profiles/sessions* lists.
            health = storage_health(profile_scope(home=home))
            storage = {row_profile: StorageState.CORRUPT.value} if health.storage_state() is StorageState.CORRUPT else {}
            return _conditional_list_response(
                request,
                {"sessions": sessions, "total": total, "limit": limit, "offset": offset,
                 "storage": storage})
        finally:
            store.close()
    except HTTPException:
        raise
    except StoreReplaced as exc:
        # RuntimeError family, not sqlite3: same 503 payload as the analytics reads (#110054).
        raise corrupt_store_status(_session_db_path_for_profile(profile), exc) from exc
    except PersistenceError as exc:
        cause = exc.__cause__ if isinstance(exc.__cause__, sqlite3.Error) else None
        if is_transient_store_error(exc) or isinstance(cause, sqlite3.OperationalError):
            _log.exception("GET /api/sessions failed")
            # 503, not 500: the store is busy, not gone — the desktop keeps its
            # sidebar instead of reading a 500 as an authoritative empty list.
            transient = is_transient_store_error(exc)
            raise HTTPException(
                status_code=503 if transient else 500,
                detail=(
                    "Session store is busy (disk I/O or lock). Retry; the list was not cleared."
                    if transient
                    else "Internal server error"),
            ) from exc
        # A damaged store is unavailable, not empty and not an internal error (#72046). Damage SQLite scopes to
        # the search index counts only when it reads as a malformed image.
        db_path = _session_db_path_for_profile(profile)
        if not (isinstance(exc, CorruptStoreError) and (
                cause is None or not isinstance(exc, SearchIndexCorrupt) or is_malformed_db_error(cause))):
            _log.exception("GET /api/sessions failed")
            raise HTTPException(status_code=500, detail="Internal server error") from exc
        _log.error("GET /api/sessions: state.db at %s is corrupt: %s", db_path, exc)
        raise HTTPException(status_code=503, detail=dict(CORRUPT_STORE_DETAIL)) from exc
    except Exception:
        _log.exception("GET /api/sessions failed")
        raise HTTPException(status_code=500, detail="Internal server error")


def _is_compression_edge(child, parent) -> bool:
    parent_ended_at = parent.ended_at
    started_at = child.started_at
    return (
        parent.end_reason == "compression"
        and parent_ended_at is not None
        and started_at is not None
        and started_at >= parent_ended_at)


@search_router.get("/api/sessions/search")
async def search_sessions(
    q: str = "", limit: int = 20, profile: Optional[str] = None, source: str | None = None,
    sources: str | None = None, exclude_sources: str | None = None):
    """Search sessions by ID (first) plus FTS5 message content.

    Results are deduped by compression lineage, not raw ``session_id``:
    auto-compression rotates a chat onto a fresh id and leaves the old segment
    in the FTS index.  Branches also use ``parent_session_id`` but are real
    alternate conversations — they are NOT collapsed into the parent.
    """
    if not q or not q.strip():
        return {"results": []}
    with http_failure("GET /api/sessions/search failed", 500, detail="Search failed"):
        row_profile = _serving_profile(profile)

        def _search(store):
            safe_limit = max(1, min(int(limit or 20), 100))
            source_filter = source or None
            source_list = _csv(sources)
            include_sources = [source_filter] if source_filter else (source_list or None)
            exclude_list = _csv(exclude_sources)
            now = time.time()

            def get_session(sid):
                try:
                    return store.sessions.get(sid)
                except Exception:
                    return None

            # Walk parent_session_id to the compression root, memoized per
            # chain; stops at branch/delegate edges (those stay searchable).
            root_cache: dict = {}

            def compression_root(session_id: str) -> str:
                chain, cur, root = [], session_id, session_id
                while cur and cur not in chain:  # ``not in chain`` guards parent cycles
                    if cur in root_cache:
                        root = root_cache[cur]
                        break
                    chain.append(cur)
                    s = get_session(cur)
                    parent = s.parent_session_id if s is not None else None
                    parent_session = get_session(parent) if parent else None
                    if not parent_session or not _is_compression_edge(s, parent_session):
                        root = cur
                        break
                    cur = parent
                for node in chain:
                    root_cache[node] = root
                return root

            tip_cache: dict = {}

            def lineage_tip(session_id: str) -> str:
                # Resolve the tip from the MATCHED id, never from the lineage
                # root: the forward chain walk is defensively bounded, so a
                # lineage deeper than the bound truncates to a stale mid id
                # when started at the root. Resuming from the matched id is
                # what the CLI does and always reaches the live tip (#125041).
                if session_id not in tip_cache:
                    try:
                        tip_cache[session_id] = store.lineage.tip(session_id)
                    except Exception:
                        tip_cache[session_id] = session_id
                return tip_cache[session_id]

            # One keyspace for id-hits and content-hits, keyed by lineage root;
            # first hit wins, and ID matches run first.
            seen: dict = {}

            def add_lineage_result(raw_sid: str, payload: dict) -> None:
                if not raw_sid:
                    return
                root = compression_root(raw_sid)
                if root in seen or len(seen) >= safe_limit:
                    return
                payload = dict(payload)
                sid = lineage_tip(raw_sid)
                payload["session_id"] = sid
                payload["lineage_root"] = root
                payload["profile"] = row_profile
                payload["is_default_profile"] = row_profile == "default"
                try:
                    entry = store.sessions.summary(sid)
                except Exception:
                    entry = None
                if entry:
                    row = entry.session
                    last_active = entry.last_active or row.started_at
                    payload.update({
                        "id": row.session_id or sid,
                        "source": row.source,
                        "model": row.model,
                        "title": row.title,
                        "started_at": row.started_at,
                        "ended_at": row.ended_at,
                        "last_active": last_active,
                        "is_active": (
                            row.ended_at is None and (now - (last_active or 0)) < 300),
                        "message_count": row.message_count or 0,
                        "tool_call_count": row.tool_call_count or 0,
                        "input_tokens": row.input_tokens or 0,
                        "output_tokens": row.output_tokens or 0,
                        "preview": entry.preview or None,
                        "parent_session_id": row.parent_session_id,
                        "profile": _serving_profile(profile),
                        "archived": row.archived})
                else:
                    payload["id"] = sid
                seen[root] = payload

            def hit_payload(snippet: str, role, source, model, session_started, last_active=None) -> dict:
                # `last_active` rides only on id-match rows (sessions table); FTS
                # hits have no row recency and leave it null so the desktop can
                # fall back to session_started instead of inventing one.
                return {
                    "snippet": snippet, "role": role, "source": source,
                    "model": model, "session_started": session_started,
                    "last_active": last_active}

            # Direct ID matches first (pasted ids never appear in message text).
            for entry in store.sessions.search_by_id(
                q, limit=safe_limit, include_archived=True, sources=include_sources,
                exclude_sources=exclude_list):
                row = entry.session
                sid = row.session_id
                preview = entry.preview.strip()
                snippet = preview or f"Session ID: {sid}"
                add_lineage_result(sid, hit_payload(
                    snippet, None, row.source, row.model, row.started_at, entry.last_active))

            # Prefix wildcards so partial words match ("nimb" -> "nimb*");
            # quoted phrases and existing wildcards are kept as-is.
            prefix_query = " ".join(
                tok if tok.startswith('"') or tok.endswith("*") else tok + "*"
                for tok in re.findall(r'"[^"]*"|\S+', q.strip()))
            # Over-fetch so lineage dedup can still surface `limit` distinct
            # conversations when several hits collapse onto one root.
            matches = store.search.search_messages(
                prefix_query, source_filter=include_sources,
                exclude_sources=exclude_list or None, limit=max(safe_limit * 5, 50),
                fields=("session_id", "role", "snippet", "source", "model", "session_started"))
            for m in matches:
                if len(seen) >= safe_limit:
                    break
                add_lineage_result(
                    m.session_id,
                    hit_payload(m.snippet, m.role, m.source, m.model, m.session_started))

            # Title matches fill any remaining slots (#66242): the FTS index
            # only covers message content, so a term that lives solely in a
            # manually-set sessions.title would otherwise return nothing. The
            # DB layer already knows how to LIKE-match titles across the whole
            # compression chain (the listing's ``search_text``, the same
            # helper the sidebar listing uses), so reuse it rather than adding
            # a second title query path here. Best-effort: an old/odd store
            # that rejects the call just skips the lane.
            if len(seen) < safe_limit:
                try:
                    title_rows = store.sessions.list_sessions(
                        SessionQuery(search_text=q.strip(), include_archived=True, order=SessionOrder.LAST_ACTIVE,
                                     sources=tuple(include_sources) if include_sources else None,
                                     exclude_sources=tuple(exclude_list)),
                        SessionWindow(limit=safe_limit))
                except Exception:  # health: allow BLE001 -- best-effort supplement lane: an old/odd store that rejects the search_query read must not fail the id+content results already collected
                    _log.debug("Title-match supplement skipped for %r", q[: 200])
                    title_rows = []
                for entry in title_rows:
                    if len(seen) >= safe_limit:
                        break
                    row = entry.session
                    sid = row.session_id
                    if not sid:
                        continue
                    preview = entry.preview.strip()
                    add_lineage_result(
                        sid, hit_payload(preview or f"Session title matched: {q.strip()}",
                                         None, row.source, row.model, row.started_at, entry.last_active))
            return {"results": list(seen.values())}

        # FTS over a large state.db is the slowest read here; keep it (and the uninitialized-store
        # stat fallback) off the event loop (#60747). A profile whose gateway has never run yet has
        # no state.db at all — treat that as zero matches rather than failing search with a 503.
        def _run_search():
            try:
                return _with_db(profile, _search, read_only=True)
            except HTTPException as exc:
                if exc.status_code == 503:
                    try:
                        db_path = _session_db_path_for_profile(profile)
                        empty = db_path is not None and db_path.stat().st_size == 0
                    except FileNotFoundError:
                        empty = True
                    except (OSError, HTTPException):
                        empty = False
                    if empty:
                        return {"results": []}
                raise

        return await asyncio.to_thread(_run_search)


@manage_router.post("/api/sessions/bulk-delete")
async def bulk_delete_sessions_endpoint(body: BulkDeleteSessions):
    """Delete every session in ``body.ids`` in one transaction (POST: many
    clients refuse a DELETE body).

    Per ``SessionRepository.delete_many``: unknown ids are skipped (``deleted``
    reports what really happened), children are orphaned, active/archived rows
    ARE deleted (hand-picked), on-disk cleanup is left to the next prune.

    Compression chains are deleted whole: the sessions list shows one row per
    logical conversation carrying the chain *tip's* id, so deleting only that
    row would leave the root to resurface as the previous chain link on the
    next reload (#57543). ``deleted`` still counts the selected rows, not the
    expanded chain links.
    """
    # Hard cap so a runaway selection can't lock the writer for long.
    if len(body.ids) > 500:
        raise HTTPException(status_code=400, detail="ids must contain at most 500 entries")
    profile = destructive_profile(body.profile, "POST /api/sessions/bulk-delete")

    def _delete(store):
        from session_retention import after_sessions_removed

        unique_ids = list({sid for sid in body.ids or () if isinstance(sid, str) and sid})
        if not unique_ids:
            return 0, []
        outcome = store.sessions.delete_many(
            body.ids, skip_guarded=True, include_compression_chain=True, media_root=_media_root())
        after_sessions_removed(store, store.scope.profile_dir, outcome.removed_ids, reason="delete",
                               primary=unique_ids[0] if len(unique_ids) == 1 else None)
        return outcome.deleted, list(outcome.skipped_guarded)

    # skipped: rows a live turn/compression still owns; the UI must keep them listed
    ids = [sid for sid in body.ids or () if isinstance(sid, str) and sid]
    via_owner, result = await _write_or_hand_to_owner(profile, _delete, {"ids": ids})
    deleted, skipped = (result["deleted"], result.get("skipped_ids") or []) if via_owner else result
    return {"ok": True, "deleted": deleted, "skipped_active": skipped}


@manage_router.post("/api/sessions/import")
async def import_sessions_endpoint(request: Request):
    """Import sessions exported from the dashboard or CLI (session rows only —
    ``/api/ops/import`` restores a whole backup archive)."""
    try:
        raw_body = await _read_session_import_body(request)
        body = SessionImport.model_validate_json(raw_body)
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid session import payload") from exc

    from hermes_cli.web_server_sessions import _mutate_session_request
    anchor = body.sessions[0].get('id', '') if body.sessions else ''
    return await _mutate_session_request(request, body.profile, anchor,
        request_id=body.request_id, expected_revision=body.expected_revision,
        operation='import', payload={'sessions': body.sessions})


@manage_router.get("/api/sessions/empty/count")
async def count_empty_sessions_endpoint(profile: Optional[str] = None):
    """Count of empty, ended, non-archived sessions (the "Delete empty (N)" button)."""
    count = await asyncio.to_thread(
        _with_db, profile, lambda store: store.sessions.count_empty(), read_only=True)
    return {"count": count}


@manage_router.delete("/api/sessions/empty")
async def delete_empty_sessions_endpoint(profile: Optional[str] = None):
    """Delete every empty, ended, non-archived session in one transaction.

    "Empty" means NO ``messages`` rows at all — a rewound/compacted chat reads
    ``message_count == 0`` while its soft-archived rows are the only transcript
    copy (see ``SessionRepository.delete_empty``).

    * Active sessions are skipped (``ended_at IS NULL``) so a live agent isn't yanked mid-handshake. *
    Archived sessions are skipped — the user explicitly chose to keep those rows. * Children of deleted
    parents are orphaned, not cascade-deleted. See #95868.
    """
    profile = destructive_profile(profile, "DELETE /api/sessions/empty")

    def _delete_empty(store):
        from session_retention import after_sessions_removed

        removed = store.sessions.delete_empty(media_root=_media_root())
        after_sessions_removed(store, store.scope.profile_dir, removed, reason="empty_sweep",
                               sessions_dir=_session_files_dir(profile))
        return len(removed)

    via_owner, deleted = await _write_or_hand_to_owner(profile, _delete_empty, {"empty": True})
    return {"ok": True, "deleted": deleted["deleted"] if via_owner else deleted}


@manage_router.get("/api/sessions/stats")
async def get_session_stats(profile: Optional[str] = None):
    """Session-store statistics (mirrors `hermes sessions stats`)."""
    def _stats(store):
        count = store.sessions.count_sessions
        out = {
            # exclude_children=True: the dashboard Sessions page pairs these counts with
            # listing rows, which collapse compression chains to one row carrying
            # the tip's id — the raw row count is inflated by the hidden chain links (#54298).
            "total": count(SessionCountQuery(include_archived=True, exclude_children=True)),
            "active_store": count(SessionCountQuery(include_archived=False, exclude_children=True)),
            "archived": count(SessionCountQuery(archived_only=True, exclude_children=True)),
            "messages": store.messages.count_all(),
            "by_source": {}}
        try:
            out["by_source"] = dict(store.sessions.count_by_source(
                include_archived=True, exclude_children=True))
        except Exception:
            pass
        return out

    return await asyncio.to_thread(_with_db, profile, _stats, read_only=True)


@manage_router.get("/api/sessions/{session_id}")
async def get_session_detail(session_id: str, profile: Optional[str] = None, request: Request = None):  # type: ignore[assignment]  # None when awaited in-process
    def _detail(store):
        sid = _resolve_session_id(store, session_id)
        entry = store.sessions.summary(sid) if sid and hasattr(store.sessions, "summary") else None
        if entry is not None:
            session = entry.as_list_row()
            # Unprojected, so say here what the listing says: this parent is the segment the chat was
            # compacted from. Desktop otherwise reads it as a branch.
            if store.lineage.is_compression_child(entry.session):
                session["continuation_kind"] = "compression"
            session["is_active"] = _is_active(session, time.time())
            drop_dead_turn_clock(session)
        else:
            record = store.sessions.get(sid) if sid else None
            if record is None:
                raise HTTPException(status_code=404, detail=_NOT_FOUND)
            session = record.as_session_row()
        # Always stamp the owner: unowned default-profile rows made multi-profile
        # clients resolve them to whichever gateway happened to be active.
        session["profile"] = _serving_profile(profile)
        session["is_default_profile"] = session["profile"] == "default"
        # Single-row delta refreshes need the same live-turn signal as projects.tree
        # so mid-turn deltas keep a separate-process turn in Working and end-of-turn
        # deltas clear it immediately instead of falling back to the 300s is_active window.
        from tui_gateway.project_tree_paging import session_is_running_for_home

        session["is_running"] = session_is_running_for_home(
            session, str(_history_profile_home(profile)), persistence=store
        )
        # A cron run's liveness is scheduler ownership, not the 300s activity
        # window (#88443): a run inside a long tool call is still owned. A
        # unified-runtime run's local id names no job, so stamp its identity first.
        from hermes_cli.web_routers.cron import cron_run_scheduler_owned

        if session.get("source") == "cron" and (identity := store.sessions.cron_run_identity(sid)) is not None:
            session.update(cron_job_id=identity.cron_job_id, cron_execution_id=identity.cron_execution_id)
        owned = cron_run_scheduler_owned(session, profile)
        if owned is not None:
            session["scheduler_owned"] = owned
        return session

    def _detail_with_repo_root():
        session = _with_db(profile, _detail, read_only=True)
        if str(session.get("source") or "").strip().lower() == "subagent":
            from hermes_cli.session_listing import show_subagent_sessions

            session["show_subagents"] = bool(show_subagent_sessions(_history_profile_home(profile)))
        cwd = (session.get("cwd") or "").strip()
        if cwd and "\x00" not in cwd and os.path.isabs(cwd):
            # Mirror `tui_gateway/project_tree.py:_session_repo_root` outside the
            # SQLite connection so single-row S5 delta reads on linked worktrees
            # carry the common repo root even when SQLite `git_repo_root` is NULL.
            info = git_probe.resolve(cwd)
            if info and info.get("repo_root"):
                session["git_repo_root"] = info["repo_root"]
        return session

    detail = await asyncio.to_thread(_detail_with_repo_root)
    return detail if request is None else await asyncio.to_thread(_conditional_list_response, request, detail)


@manage_router.get("/api/sessions/{session_id}/mutation-snapshot")
async def get_session_mutation_snapshot(session_id: str, request: Request, profile: Optional[str] = None):
    from hermes_cli.web_server_sessions import _session_mutation_context
    authority, _actor = _session_mutation_context(request, profile)
    if authority is None:  # standalone serve: the counters the offline receipt checks
        record = await asyncio.to_thread(
            _with_db, profile, lambda store: store.sessions.get(session_id), read_only=True)
    else:
        from gateway.session_persistence import authority_persistence
        record = authority_persistence(authority).sessions.get(session_id)
    row = None if record is None else {
        'runtime_revision': record.runtime_revision, 'runtime_generation': record.runtime_generation,
        'project_id': record.project_id}
    # An absent import anchor has revision zero by the owner's storage contract,
    # not by a client guessing after a failed or stale detail request.
    return {'session_id': session_id, 'exists': row is not None,
            'runtime_revision': row['runtime_revision'] if row else 0,
            'runtime_generation': row['runtime_generation'] if row else None,
            'project_id': row['project_id'] if row else None}


@manage_router.get("/api/sessions/{session_id}/latest-descendant")
async def get_session_latest_descendant(session_id: str, profile: Optional[str] = None):
    latest, path = await asyncio.to_thread(
        _with_db, profile, lambda store: _session_latest_descendant(session_id, store), read_only=True)
    if not latest:
        raise HTTPException(status_code=404, detail=_NOT_FOUND)
    return {
        "requested_session_id": path[0] if path else session_id, "session_id": latest, "path": path,
        "changed": bool(path and latest != path[0])}


def _stored_tool_call_labels(message: dict) -> dict:
    from agent.display import tool_labels_for_call
    from tools.tool_labels import BRIDGE_TOOL_NAMES

    out = {}
    for call in message.get("tool_calls") or ():
        if not isinstance(call, dict):
            continue
        fn = call.get("function") if isinstance(call.get("function"), dict) else {}
        call_id, name = str(call.get("id") or ""), str(fn.get("name") or "")
        if not call_id or name not in BRIDGE_TOOL_NAMES:
            continue
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except (TypeError, ValueError):
            args = {}
        labels = [label.as_payload() for label in tool_labels_for_call(name, args if isinstance(args, dict) else {})]
        if labels:
            out[call_id] = labels
    return out


def _with_tool_call_labels(message: dict) -> dict:
    labels = _stored_tool_call_labels(message)
    return {**message, "tool_call_labels": labels} if labels else message


def _history_profile_home(profile):
    if profile:
        return _cron_profile_home(profile)[1]
    # An omitted profile reads this process's DB (including custom HERMES_HOME),
    # not necessarily the registered default profile used by cron routes.
    from hermes_cli.config import get_hermes_home

    return get_hermes_home()


def _session_files_dir(profile) -> Path:
    """Transcript dir of the profile whose store a delete targets: a delete only unlinks the
    session's on-disk artifacts when handed this, and a row-only delete leaves the
    (secret-bearing) ``session_<id>.json`` snapshots and ``request_dump_<id>_*.json`` readable after
    the user removed the session (#55088, #60207)."""
    return _history_profile_home(profile) / "sessions"


def _is_untyped_scaffold_notice(message) -> bool:
    """A ``[System: …]`` role=user row persisted without a ``display_kind``.

    ``[System:`` is a reserved gateway-notice namespace — it must never render as a user
    bubble (the gateway's own history projection drops these rows outright) — but recovery
    scaffolding written before typing existed carries no kind. Rows WITH a kind
    (``model_switch``, …) are timeline entries and keep flowing.
    """
    if not isinstance(message, dict) or message.get("role") != "user" or message.get("display_kind"):
        return False
    content = message.get("content")
    return isinstance(content, str) and content.lstrip().startswith("[System:")


def _project_for_display(messages: list, *, home=None, inline_images: bool = True, bot_brief=None,
                         silence_ok_session: bool = False, opener: Optional[dict] = None,
                         image_refs: bool = False, replay_fields: bool = True,
                         tool_preview_chars: Optional[int] = None) -> list:
    """Replace compaction summaries with their display-only projection and hide untyped
    gateway-scaffold notices.

    Recovery scaffolding (e.g. the stream-timeout nudge appended when a tool call's stream
    is cut) persists as a ``[System: …]`` ``role=user`` row with no ``display_kind``. This
    projection feeds the Desktop's transcript prefetch, which addresses VISIBLE user rows by
    durable row id — and the gateway truncation resolver refuses scaffold rows fail-closed,
    so a shipped scaffold row can never resolve as a rewind/regenerate target and dead-ends
    every retry (``refusing truncation without fallback``). Hide them the same way the
    Desktop collapses other display-only rows; typed notices stay for the timeline.
    """
    from agent.compaction.ui.display import project_compaction_message_for_display
    from agent.display_row_typing import mark_bot_brief, type_display_row
    from session_rules.bot_chat_cron import cron_notice_view
    from session_rules.typed_ask import typed_ask_view
    from session_rules.turns import (
        describe_skill_invocation, is_compaction_summary_message, is_compression_continuation_marker,
        steer_display_text, withheld_prompt_text,
    )
    from agent.history_commentary import project_history_commentary
    from agent.prompt_builder import STEER_DISPLAY_KIND
    from agent.turn_failure_copy import CONTENT_REFUSED_DISPLAY_KIND, untyped_failed_turn_display_kind

    # inline_images=False (#116511): render content through the gateway's ``_coerce_message_text``
    # projection so a data-URI image part becomes ``[image]`` — the same branch session.resume's
    # ``inline_images=false`` uses, kilobytes instead of re-transmitting every stored attachment.
    coerce = None
    if not inline_images:
        from tui_gateway.session_history import _coerce_message_text

        def coerce(message: dict) -> dict:
            if message.get("content") is not None:
                return {**message, "content": _coerce_message_text(message["content"], image_urls=False)}
            return message

    from session_rules.voice_transcripts import without_voice_transcript
    from hermes_cli.session_page_lean import lean_page_message, preview_web_search_result

    projected_messages = []
    for message in messages:
        message = _with_tool_call_labels(without_voice_transcript(message))  # model-only speech stays off display
        # Unwrap compaction before cutting the image turn's injected context, while the
        # original parts are still available.
        sent = (typed_ask_view(project_compaction_message_for_display(message))
                if message.get("role") == "user" else None)
        if sent is not None:
            sent = lean_page_message(sent, image_refs=image_refs, replay_fields=replay_fields)
        if coerce is not None:
            message = coerce(message)
            sent = None if sent is None else coerce(sent)
        # Machine rows typed for display (job titles, cron deliveries, interrupt sentinels), as session.resume does;
        # ``bot_brief`` (``find_bot_brief``) types a bot's self-seeded task brief.
        message = mark_bot_brief(type_display_row(message), bot_brief, message.get("id"))
        # Same read-side typing as session.resume (tui_gateway/session_history.py).
        failed_turn = not message.get("display_kind") and untyped_failed_turn_display_kind(
            message.get("role"), message.get("content"))
        if failed_turn:
            message = {**message, "display_kind": failed_turn}
        if _is_untyped_scaffold_notice(message) or is_compression_continuation_marker(message):
            projected = message.copy()
            projected["display_kind"] = "hidden"
            projected = lean_page_message(projected, image_refs=image_refs, replay_fields=replay_fields)
            projected_messages.append(projected)
            continue
        # Derive display overrides BEFORE stripping replay sidecars (api_content) or clearing large
        # hidden compaction/continuation bodies: sidecar mid-turn steer rows (#132165) store the
        # user's steer marker only in api_content, and continuation-merged steers may sit on a
        # large merged user row.
        elide_raw_content = False
        if message.get("role") == "user" and not is_compaction_summary_message(message):
            projected_compaction = project_compaction_message_for_display(message)
            if projected_compaction is not None and projected_compaction["content"] != message.get("content"):
                message = {**message, "display_content": projected_compaction["content"]}
                if not replay_fields and isinstance(message.get("content"), str) and len(message["content"]) > 2048:
                    elide_raw_content = True
        if sent is not None:
            message = {**message, "display_content": sent["content"]}
        if (notice := cron_notice_view(message)) is not None:
            message = {**notice, "content": message["content"], "display_content": notice["content"]}
        # A /skill, /plan, /learn, /init or /blueprint turn shows the command, not its prompt (same as session.resume).
        if message.get("role") == "user" and (command := describe_skill_invocation(
                message.get("display_content", message.get("content")), separator=" ")):
            message = {**message, "display_content": command}
        # Mid-turn steer: the user's own words, not the model-facing marker (same as session.resume).
        if message.get("role") == "user" and message.get("display_kind") == STEER_DISPLAY_KIND and (
                steer_text := steer_display_text(message)):
            message = {**message, "display_content": steer_text}
        # A pre_llm_call veto stores a placeholder; the transcript shows what the user typed.
        if message.get("role") == "user" and (typed := withheld_prompt_text(message)) is not None:
            message = {**message, "display_content": typed}
        if is_compaction_summary_message(message):
            display_view = project_compaction_message_for_display(message)
            projected = message.copy()
            if display_view is None:
                if not projected.get("display_kind"):
                    projected["display_kind"] = "hidden"
            else:
                # Keep the physical content for inspection/export compatibility;
                # Desktop consumes this display-only projection. A legacy hidden
                # wrapper must not hide a successfully recovered live ask.
                projected["display_content"] = (sent or display_view).get("content")
                # A refused ask embedded in a carrier keeps its content_refused tag so the reopened
                # transcript still renders the greyed refused block (#149708 review).
                if projected.get("display_kind") != CONTENT_REFUSED_DISPLAY_KIND:
                    projected.pop("display_kind", None)
            if not replay_fields and isinstance(projected.get("content"), str):
                projected["content"] = ""
            message = projected
        elif elide_raw_content:
            message = {**message, "content": ""}
        # Opt-in lean page (the Desktop): no inline copy of a referenced image, no replay blobs,
        # and bounded web_search preview cards — applied AFTER all display overrides are extracted.
        message = lean_page_message(message, image_refs=image_refs, replay_fields=replay_fields)
        if not replay_fields and tool_preview_chars is not None:
            message = preview_web_search_result(message, tool_preview_chars)
        projected_messages.append(message)
    return _mark_silent_turns(project_history_commentary(projected_messages, home=home), silence_ok_session, opener)


def _mark_silent_turns(messages: list, silence_ok_session: bool, opener: Optional[dict] = None) -> list:
    """Rows a silent turn showed nothing for (``session_rules.silent_turns``) are marked ``silent_turn``,
    not dropped: the Desktop pages these transcripts by backend row offset and counts every row. A reply in
    a turn that may end silent carries its closing-marker-free text as ``display_content``."""
    from gateway.response_filters import strip_trailing_silence_marker
    from session_rules.silent_turns import reply_text, silent_turns

    # A page cut mid-turn judges its leading rows by the turn's real opener, read just outside the page.
    lead = 1 if opener is not None else 0
    turns = silent_turns([opener, *messages] if lead else messages, silence_ok_session=silence_ok_session)
    projected = []
    for index, message in enumerate(messages, start=lead):
        if index in turns.hidden:
            message = {**message, "silent_turn": True}
        elif index in turns.silence_ok and (text := reply_text(message)) != (
                stripped := strip_trailing_silence_marker(text)):
            message = {**message, "display_content": stripped}
        projected.append(message)
    return projected


def _parse_before_cursor(
    before_cursor: Optional[str],
    *,
    order: Optional[str],
    offset: int,
    view: TranscriptView,
) -> Optional[TranscriptCursor]:
    if before_cursor is None:
        return None
    if order == "oldest":
        raise HTTPException(status_code=400, detail="before_cursor is incompatible with order=oldest")
    if offset > 0:
        raise HTTPException(status_code=400, detail="before_cursor is incompatible with offset")
    try:
        parsed = TranscriptCursor.decode(before_cursor)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    if parsed.view is not view:
        raise HTTPException(status_code=400, detail="before_cursor view does not match include_compacted")
    return parsed


def _bound_local_target(store, sid: str, owner: str) -> Optional[str]:
    """The validated physical transcript, or None if unbound.

    Reset ends the logical row, so the generic resume resolver does not follow it.
    An invalid creation receipt must never fall back to that parent's old history.
    """
    try:
        if not store.bindings.binding_marks(sid).policy:
            return None
        receipt = store.bindings.receipt(sid)
        if receipt.session_id != sid:
            raise AuthorityRefusal("storage_unavailable")
        target = store.bindings.restorable(receipt).current_target
    except (AuthorityRefusal, ValueError, KeyError, TypeError) as exc:
        _log.warning("invalid local-owner receipt for session %s: %s", sid, exc)
        raise HTTPException(status_code=503, detail="storage_unavailable") from exc
    segments = tuple(dict.fromkeys(store.lineage.resume_lineage_ids(target)))
    if not segments:
        return target
    holder_fn = getattr(getattr(store.sessions, "_store", None), "holder", None)
    if callable(holder_fn):
        try:
            holder = holder_fn()
            marks = ",".join("?" * len(segments))
            with holder._read_ctx() as conn:
                rows = conn.execute(
                    f"SELECT id, profile_name FROM sessions WHERE id IN ({marks})",
                    segments,
                ).fetchall()
            if len(rows) != len(segments) or any(row[1] not in (None, owner) for row in rows):
                raise HTTPException(status_code=404, detail=_NOT_FOUND)
            return target
        except HTTPException:
            raise
        except Exception:
            pass
    for segment in segments:
        row = store.sessions.get(segment)
        if row is None or row.profile_name not in (None, owner):
            raise HTTPException(status_code=404, detail=_NOT_FOUND)
    return target


def _history_session_id(store, sid: str, owner: str) -> tuple[str, str]:
    row = store.sessions.get(sid)
    if row is None or row.profile_name not in (None, owner):
        raise HTTPException(status_code=404, detail=_NOT_FOUND)
    target = _bound_local_target(store, sid, owner)
    if target is not None:
        return sid, target
    sid = store.lineage.resolve_resume_target(sid)
    return sid, sid


# Read contracts this route honours, named in its own reply: the process serving REST may be older than the
# gateway a client's socket reaches. ``session-history-reads-v1``: the default (active) view keeps the live
# ``model_only`` rows of a rotated chat, and ``omit_tool_outputs`` works.
_MESSAGE_READ_CAPABILITIES = ["session-history-reads-v1"]

_OPENER_LOOKBACK = 200


def _page_opener(store, sid: str, page: list, read, *, next_cursor: Optional[TranscriptCursor] = None) -> Optional[dict]:
    """The user row that opened the turn a page starts inside of, read from the rows just before the page.

    Silence permission is the opener's (a wake, an unaddressed message): a page whose first rows continue
    a turn opened outside it must judge them by that row, never as a person's turn by default. ``None``
    when the page opens with a user row, starts the transcript, or no opener is within reach.
    """
    if not page or page[0].get("role") == "user":
        return None
    omit_tools = bool(getattr(read, "omit_tool_outputs", False))
    if next_cursor is not None:
        before = TranscriptRead(view=read.view, limit=_OPENER_LOOKBACK, latest=True,
                                before_cursor=next_cursor, include_lineage=read.include_lineage,
                                omit_tool_outputs=omit_tools)
    elif getattr(read, "before_cursor", None) is not None:
        return None
    elif read.latest:
        before = TranscriptRead(view=read.view, limit=_OPENER_LOOKBACK, offset=read.offset + len(page),
                                latest=True, include_lineage=read.include_lineage,
                                omit_tool_outputs=omit_tools)
    elif read.offset:
        start = max(0, read.offset - _OPENER_LOOKBACK)
        before = TranscriptRead(view=read.view, limit=read.offset - start, offset=start,
                                include_lineage=read.include_lineage,
                                omit_tool_outputs=omit_tools)
    else:
        return None
    rows = [row.as_wire_row() for row in store.messages.read_transcript_page(sid, before).rows]
    return next((row for row in reversed(rows) if row.get("role") == "user"), None)


# The Desktop's Bot Chat page: GET /api/sessions/<id>/messages?limit=120&order=latest&include_compacted=true&tool_preview_chars=2048.
_BOT_CHAT_PAGE = TranscriptRead(
    view=TranscriptView.DISPLAY, limit=120, offset=0, latest=True,
    include_lineage=True, tool_preview_chars=2048,
)
_GZIP_MIN_BYTES = 500


@dataclass
class _MessagesCacheEntry:
    validator: tuple
    raw_json: bytes
    gz_json: Optional[bytes]
    depends_on_config: bool
    config_ver: Any
    pinned: bool
    sid: str
    read_sid: str
    ids: tuple[str, ...]
    segment_meta: tuple
    receipt_raw: Optional[str]
    page_msg_ids: tuple[int, ...]
    aux_digest: bytes
    verified_vrev: Any
    verified_conn_ref: Any = None
    verified_dv: Optional[int] = None
    unindexed_heal: Optional[tuple[Path, str]] = None

    def byte_size(self) -> int:
        return len(self.raw_json) + (len(self.gz_json) if self.gz_json is not None else 0)


_MESSAGES_CACHE_LOCK = threading.Lock()
_MESSAGES_CACHE_MAX_ENTRIES = 64
_MESSAGES_CACHE_MAX_BYTES = 64 * 1024 * 1024
_MESSAGES_CACHE_MAX_ENTRY_BYTES = 8 * 1024 * 1024
_MESSAGES_CACHE: "OrderedDict[tuple, _MessagesCacheEntry]" = OrderedDict()
_MESSAGES_CACHE_TOTAL_BYTES = 0
_MESSAGES_CACHE_EPOCH = 0
_MESSAGES_INFLIGHT: dict[tuple, threading.Event] = {}
_MESSAGES_CACHE_HOOK_REGISTERED = False
_MSG_AUX_COLS_CACHE: dict[int, tuple[str, ...]] = {}
_MSG_AUX_CANDIDATES = (
    "token_count",
    "finish_reason",
    "observed",
    "effect_disposition",
    "platform_message_id",
    "tool_call_id",
    "tool_name",
)


def _message_aux_columns(conn: sqlite3.Connection, holder: Any) -> tuple[str, ...]:
    """Non-trigger-covered wire columns on ``messages`` (cached per holder id)."""
    key = id(holder)
    cached = _MSG_AUX_COLS_CACHE.get(key)
    if cached is not None:
        return cached
    present = {row[1] for row in conn.execute("PRAGMA table_info(messages)").fetchall()}
    cols = tuple(c for c in _MSG_AUX_CANDIDATES if c in present)
    if len(_MSG_AUX_COLS_CACHE) >= 128:
        _MSG_AUX_COLS_CACHE.clear()
    _MSG_AUX_COLS_CACHE[key] = cols
    return cols


def _page_rows_aux_digest(conn: sqlite3.Connection, holder: Any, msg_ids: tuple[int, ...]) -> bytes:
    """Compact digest of non-triggered ``messages`` wire columns for the page's exact row ids (~0.3 ms)."""
    if not msg_ids:
        return b""
    cols = _message_aux_columns(conn, holder)
    if not cols:
        return b""
    marks = ",".join("?" * len(msg_ids))
    sel = ", ".join(cols)
    rows = conn.execute(
        f"SELECT id, {sel} FROM messages WHERE id IN ({marks}) ORDER BY id",
        msg_ids,
    ).fetchall()
    hasher = hashlib.blake2b(digest_size=16)
    for row in rows:
        hasher.update(repr(tuple(row)).encode("utf-8", "backslashreplace"))
        hasher.update(b"\0")
    return hasher.digest()


def _sessions_segment_meta(
    conn: sqlite3.Connection,
    holder: Any,
    check_ids: tuple[str, ...],
) -> Optional[tuple]:
    """Read authoritative segment metadata across every segment in *check_ids* inside an active snapshot."""
    from persistence.sqlite.conversation._store.side_windows import has_side_window_cell

    if not check_ids:
        return None
    sw_col = "side_window_json" if has_side_window_cell(holder, conn=conn) else "NULL"
    marks = ",".join("?" * len(check_ids))
    rows = conn.execute(
        f"SELECT id, profile_name, parent_session_id, end_reason, user_id, title, origin_json, {sw_col} "
        f"FROM sessions WHERE id IN ({marks})",
        check_ids,
    ).fetchall()
    if len(rows) != len(check_ids):
        return None
    by_id = {
        r[0]: (r[0], r[1], r[2], r[3], r[4], r[5] or "", r[6] or "", r[7] or "")
        for r in rows
    }
    return tuple(by_id[sid] for sid in check_ids if sid in by_id)


def _has_side_window_stamp_meta(meta_row: tuple) -> bool:
    """True if ``meta_row`` carries a side-window stamp in ``side_window_json`` or legacy ``origin_json``."""
    origin_raw = meta_row[6]
    sw_raw = meta_row[7]
    return bool(sw_raw) or ("side_window" in origin_raw)


def _messages_config_version(profile_home: Path) -> Optional[tuple[Any, Any]]:
    from hermes_cli.config_backend import config_cache_version_or_none, supports_file_tooling
    from hermes_cli.managed_scope import get_managed_dir
    if not supports_file_tooling():
        return None
    user_ver = config_cache_version_or_none(profile_home / "config.yaml")
    managed_dir = get_managed_dir()
    managed_ver = config_cache_version_or_none(managed_dir / "config.yaml") if managed_dir is not None else None
    return (user_ver, managed_ver)


def _display_policy_has_env_ref(profile_home: Path) -> bool:
    """True if ``display.show_commentary`` or ``display.interim_assistant_messages`` uses ``${VAR}``."""
    from hermes_cli.config import read_user_config_raw
    from hermes_cli.managed_scope import get_managed_dir
    managed_dir = get_managed_dir()
    paths = [profile_home / "config.yaml"]
    if managed_dir is not None:
        paths.append(managed_dir / "config.yaml")
    for cfg_path in paths:
        try:
            raw = read_user_config_raw(cfg_path)
        except Exception:
            return True
        display = raw.get("display") if isinstance(raw, dict) else None
        if isinstance(display, dict):
            for key in ("show_commentary", "interim_assistant_messages"):
                val = display.get(key)
                if isinstance(val, str) and "${" in val:
                    return True
    return False


def _fast_validate_messages_entry(
    conn: sqlite3.Connection,
    holder: Any,
    entry: _MessagesCacheEntry,
    *,
    serving_profile: str,
) -> bool:
    """Validate a cached entry inside ONE atomic ``BEGIN ... ROLLBACK`` RO SQLite snapshot (~1.5 ms)."""
    from persistence.sqlite.conversation._store.lineage_revision import lineage_revision_token
    from persistence.sqlite.conversation._store.list_revision import POLICY_PREFIX, visible_list_revision

    own = not conn.in_transaction
    if own:
        conn.execute("BEGIN")
    try:
        # Ultra-fast exact check (~0.05 ms): on a read-only SQLite connection, PRAGMA data_version
        # is guaranteed by SQLite to advance whenever ANY other connection commits ANY write to
        # the database. Paired with weakref.ref(conn) identity (no ABA reuse), an unchanged
        # data_version proves zero rows in any table changed since this entry was last validated.
        dv_row = conn.execute("PRAGMA data_version").fetchone()
        dv_now = int(dv_row[0]) if dv_row is not None else None
        if (
            dv_now is not None
            and entry.verified_dv == dv_now
            and entry.verified_conn_ref is not None
            and entry.verified_conn_ref() is conn
        ):
            return True

        lin_tok = lineage_revision_token(conn, entry.ids, holder=holder)
        if lin_tok is None or lin_tok != entry.validator[0]:
            return False
        # Exact local-policy receipt check for entry.sid (1 PK lookup in state_meta).
        rrow = conn.execute(
            "SELECT value FROM state_meta WHERE key = ?",
            (f"{POLICY_PREFIX}{entry.sid}",),
        ).fetchone()
        receipt_now = rrow[0] if rrow is not None else None
        if receipt_now != entry.receipt_raw:
            return False
        # Verify authoritative metadata across every segment in entry.ids + sid + read_sid
        # (profile_name, parent_session_id, end_reason, user_id, title, origin_json, side_window_json).
        check_ids = tuple(dict.fromkeys((*entry.ids, entry.sid, entry.read_sid)))
        seg_meta = _sessions_segment_meta(conn, holder, check_ids)
        if seg_meta is None or seg_meta != entry.segment_meta:
            return False
        if any(row[1] not in (None, serving_profile) for row in seg_meta):
            return False
        # Ensure no compression continuation child was attached to read_sid (ignoring known
        # non-continuation tool/delegate/branch/reset children, fail-closed on \u escapes).
        if conn.execute(
            "SELECT 1 FROM sessions WHERE parent_session_id = ? "
            "AND COALESCE(source, '') != 'tool' "
            "AND COALESCE(model_config, '') NOT LIKE '%\"_delegate_from\"%' "
            "AND COALESCE(model_config, '') NOT LIKE '%\"_branched_from\"%' "
            "AND COALESCE(model_config, '') NOT LIKE '%\"_reset_from\"%' "
            "LIMIT 1",
            (entry.read_sid,),
        ).fetchone() is not None:
            return False
        # Non-triggered message wire columns (token_count, finish_reason, observed, etc.):
        # messages_visible_list_rev_v1_update is an unqualified AFTER UPDATE ON messages for
        # every non-internal session, so if visible_list_revision is unchanged (0.03 ms),
        # NO message column was modified in place. Only scan the 120 page rows when vrev moved.
        vrev_now = visible_list_revision(conn)
        if vrev_now is None or entry.verified_vrev is None or vrev_now != entry.verified_vrev:
            if _page_rows_aux_digest(conn, holder, entry.page_msg_ids) != entry.aux_digest:
                return False
            if vrev_now is not None:
                with _MESSAGES_CACHE_LOCK:
                    entry.verified_vrev = vrev_now
        if dv_now is not None:
            with contextlib.suppress(TypeError):
                conn_ref = weakref.ref(conn)
                with _MESSAGES_CACHE_LOCK:
                    entry.verified_conn_ref = conn_ref
                    entry.verified_dv = dv_now
        return True
    finally:
        if own and conn.in_transaction:
            conn.execute("ROLLBACK")


def clear_messages_response_cache(under_canonical: Optional[str] = None) -> int:
    """Clear cached ``GET /api/sessions/{sid}/messages`` responses (all, or under *under_canonical*)."""
    global _MESSAGES_CACHE_TOTAL_BYTES, _MESSAGES_CACHE_EPOCH
    if under_canonical is None:
        _cancel_pending_bot_chat_refresh_timers()
    with _MESSAGES_CACHE_LOCK:
        _MESSAGES_CACHE_EPOCH += 1
        if under_canonical is None:
            removed = len(_MESSAGES_CACHE)
            _MESSAGES_CACHE.clear()
            _MESSAGES_CACHE_TOTAL_BYTES = 0
            return removed
        prefix = under_canonical.rstrip(os.sep) + os.sep
        removed = 0
        for key in list(_MESSAGES_CACHE.keys()):
            db_canon = key[0][0]
            if db_canon == under_canonical or db_canon.startswith(prefix):
                evicted = _MESSAGES_CACHE.pop(key, None)
                if evicted is not None:
                    _MESSAGES_CACHE_TOTAL_BYTES = max(0, _MESSAGES_CACHE_TOTAL_BYTES - evicted.byte_size())
                    removed += 1
        return removed


def _ensure_messages_cache_hook() -> None:
    global _MESSAGES_CACHE_HOOK_REGISTERED
    if _MESSAGES_CACHE_HOOK_REGISTERED:
        return
    with _MESSAGES_CACHE_LOCK:
        if _MESSAGES_CACHE_HOOK_REGISTERED:
            return
        from hermes_cli.web_server_sessions import register_ro_pool_clear_hook
        register_ro_pool_clear_hook(clear_messages_response_cache)
        _MESSAGES_CACHE_HOOK_REGISTERED = True


def _encode_messages_json(payload: dict) -> bytes:
    try:
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError):
        import math

        def _sanitize_nonfinite(val):
            if isinstance(val, float) and not math.isfinite(val):
                return None
            if isinstance(val, dict):
                return {k: _sanitize_nonfinite(v) for k, v in val.items()}
            if isinstance(val, list):
                return [_sanitize_nonfinite(v) for v in val]
            return val

        safe_payload = _sanitize_nonfinite(jsonable_encoder(payload))
        return json.dumps(safe_payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


_MESSAGES_CACHE_GZIP_LEVEL = 6
_BOT_CHAT_REFRESH_DEBOUNCE_S = 1.5
_BOT_CHAT_REFRESH_MAX_WAIT_S = 5.0
_BOT_CHAT_REFRESH_MAX_QUEUED = 32
_BOT_CHAT_REFRESH_LOCK = threading.Lock()
_BOT_CHAT_REFRESH_ENABLED = False
_BOT_CHAT_REFRESH_GEN = 0
_BOT_CHAT_REFRESH_TOKEN_SEQ = 0
_BOT_CHAT_REFRESH_POOL: Optional[ThreadPoolExecutor] = None
_BOT_CHAT_REFRESH_TIMERS: dict[str, threading.Timer] = {}
_BOT_CHAT_REFRESH_TOKENS: dict[str, int] = {}
_BOT_CHAT_REFRESH_FIRST_SEEN: dict[str, float] = {}
_BOT_CHAT_REFRESH_INFLIGHT: set[str] = set()
_BOT_CHAT_REFRESH_RECHECK: set[str] = set()


def _cancel_pending_bot_chat_refresh_timers() -> None:
    with _BOT_CHAT_REFRESH_LOCK:
        timers = list(_BOT_CHAT_REFRESH_TIMERS.values())
        _BOT_CHAT_REFRESH_TIMERS.clear()
        _BOT_CHAT_REFRESH_TOKENS.clear()
        _BOT_CHAT_REFRESH_FIRST_SEEN.clear()
        _BOT_CHAT_REFRESH_RECHECK.clear()
    for timer in timers:
        timer.cancel()


def enable_bot_chat_auto_refresh() -> None:
    """Enable debounced, single-flight background refresh of Bot Chat /messages cache."""
    global _BOT_CHAT_REFRESH_ENABLED
    with _BOT_CHAT_REFRESH_LOCK:
        _BOT_CHAT_REFRESH_ENABLED = True


def stop_bot_chat_refresh() -> None:
    """Disable background Bot Chat cache refreshes and cancel pending timers/pool."""
    global _BOT_CHAT_REFRESH_ENABLED, _BOT_CHAT_REFRESH_POOL, _BOT_CHAT_REFRESH_GEN
    with _BOT_CHAT_REFRESH_LOCK:
        _BOT_CHAT_REFRESH_ENABLED = False
        _BOT_CHAT_REFRESH_GEN += 1
        timers = list(_BOT_CHAT_REFRESH_TIMERS.values())
        _BOT_CHAT_REFRESH_TIMERS.clear()
        _BOT_CHAT_REFRESH_TOKENS.clear()
        _BOT_CHAT_REFRESH_FIRST_SEEN.clear()
        _BOT_CHAT_REFRESH_INFLIGHT.clear()
        _BOT_CHAT_REFRESH_RECHECK.clear()
        pool = _BOT_CHAT_REFRESH_POOL
        _BOT_CHAT_REFRESH_POOL = None
    for timer in timers:
        timer.cancel()
    if pool is not None:
        pool.shutdown(wait=False, cancel_futures=True)


def _run_bot_chat_refresh_worker(key: str, profile: Optional[str], gen: int) -> None:
    try:
        with contextlib.suppress(Exception):
            prewarm_bot_chat_page(profile, warm_projection=False)
    finally:
        reschedule = False
        with _BOT_CHAT_REFRESH_LOCK:
            if gen == _BOT_CHAT_REFRESH_GEN:
                _BOT_CHAT_REFRESH_INFLIGHT.discard(key)
                if key in _BOT_CHAT_REFRESH_RECHECK:
                    _BOT_CHAT_REFRESH_RECHECK.discard(key)
                    reschedule = _BOT_CHAT_REFRESH_ENABLED
        if reschedule:
            schedule_bot_chat_refresh(profile)


def _fire_bot_chat_refresh_timer(key: str, profile: Optional[str], gen: int, token: int) -> None:
    global _BOT_CHAT_REFRESH_POOL
    with _BOT_CHAT_REFRESH_LOCK:
        # Stale/superseded timer callback: never touch a replacement timer or submit.
        if (
            not _BOT_CHAT_REFRESH_ENABLED
            or gen != _BOT_CHAT_REFRESH_GEN
            or _BOT_CHAT_REFRESH_TOKENS.get(key) != token
        ):
            return
        _BOT_CHAT_REFRESH_TIMERS.pop(key, None)
        _BOT_CHAT_REFRESH_TOKENS.pop(key, None)
        _BOT_CHAT_REFRESH_FIRST_SEEN.pop(key, None)
        if key in _BOT_CHAT_REFRESH_INFLIGHT:
            _BOT_CHAT_REFRESH_RECHECK.add(key)
            return
        _BOT_CHAT_REFRESH_INFLIGHT.add(key)
        pool = _BOT_CHAT_REFRESH_POOL
        if pool is None:
            pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hermes-bot-cache-refresh")
            _BOT_CHAT_REFRESH_POOL = pool
    try:
        pool.submit(_run_bot_chat_refresh_worker, key, profile, gen)
    except RuntimeError:
        with _BOT_CHAT_REFRESH_LOCK:
            if gen == _BOT_CHAT_REFRESH_GEN:
                _BOT_CHAT_REFRESH_INFLIGHT.discard(key)


def schedule_bot_chat_refresh(
    profile: Optional[str],
    *,
    debounce_s: float = _BOT_CHAT_REFRESH_DEBOUNCE_S,
    max_wait_s: float = _BOT_CHAT_REFRESH_MAX_WAIT_S,
) -> bool:
    """Coalesce and schedule an off-loop, single-flight Bot Chat /messages cache refresh.

    Uses a dedicated 1-worker thread pool so refreshes never touch the asyncio event loop,
    the WS RPC pool, or the live request ``_TRANSCRIPT_POOL``. Returns True when queued.
    """
    global _BOT_CHAT_REFRESH_TOKEN_SEQ
    # Preserve explicit "default" rather than coercing to None so a server running under
    # a named profile / custom HERMES_HOME still refreshes the requested profile's DB.
    norm_profile = profile or None
    key = norm_profile if norm_profile is not None else _cron_default_profile()
    now = time.monotonic()
    old_timer = None
    with _BOT_CHAT_REFRESH_LOCK:
        if not _BOT_CHAT_REFRESH_ENABLED:
            return False
        if key in _BOT_CHAT_REFRESH_INFLIGHT:
            _BOT_CHAT_REFRESH_RECHECK.add(key)
            return True
        if key not in _BOT_CHAT_REFRESH_TIMERS and len(_BOT_CHAT_REFRESH_TIMERS) >= _BOT_CHAT_REFRESH_MAX_QUEUED:
            return False
        first = _BOT_CHAT_REFRESH_FIRST_SEEN.get(key)
        if first is None:
            first = now
            _BOT_CHAT_REFRESH_FIRST_SEEN[key] = first
        remaining_max = max(0.0, max_wait_s - (now - first))
        delay = min(max(0.0, debounce_s), remaining_max)
        gen = _BOT_CHAT_REFRESH_GEN
        _BOT_CHAT_REFRESH_TOKEN_SEQ += 1
        token = _BOT_CHAT_REFRESH_TOKEN_SEQ
        old_timer = _BOT_CHAT_REFRESH_TIMERS.pop(key, None)
        timer = threading.Timer(
            delay, _fire_bot_chat_refresh_timer, args=(key, norm_profile, gen, token),
        )
        timer.daemon = True
        _BOT_CHAT_REFRESH_TIMERS[key] = timer
        _BOT_CHAT_REFRESH_TOKENS[key] = token
        timer.start()
    if old_timer is not None:
        old_timer.cancel()
    return True


def _entry_response_bytes(entry: _MessagesCacheEntry, *, wants_gzip: bool) -> tuple[bytes, bool]:
    global _MESSAGES_CACHE_TOTAL_BYTES
    if wants_gzip and len(entry.raw_json) >= _GZIP_MIN_BYTES:
        gz = entry.gz_json
        if gz is None:
            gz = gzip.compress(entry.raw_json, compresslevel=_MESSAGES_CACHE_GZIP_LEVEL, mtime=0)
            with _MESSAGES_CACHE_LOCK:
                if entry.gz_json is None:
                    entry.gz_json = gz
                    _MESSAGES_CACHE_TOTAL_BYTES += len(gz)
        return gz, True
    return entry.raw_json, False


def _cache_put_messages_entry(slot_key: tuple, entry: _MessagesCacheEntry, *, expected_epoch: int) -> None:
    global _MESSAGES_CACHE_TOTAL_BYTES
    entry_bytes = entry.byte_size()
    if entry_bytes > _MESSAGES_CACHE_MAX_ENTRY_BYTES:
        return
    with _MESSAGES_CACHE_LOCK:
        if _MESSAGES_CACHE_EPOCH != expected_epoch:
            return
        old = _MESSAGES_CACHE.pop(slot_key, None)
        if old is not None:
            _MESSAGES_CACHE_TOTAL_BYTES = max(0, _MESSAGES_CACHE_TOTAL_BYTES - old.byte_size())
        _MESSAGES_CACHE[slot_key] = entry
        _MESSAGES_CACHE.move_to_end(slot_key)
        _MESSAGES_CACHE_TOTAL_BYTES += entry_bytes
        while (
            (len(_MESSAGES_CACHE) > _MESSAGES_CACHE_MAX_ENTRIES or _MESSAGES_CACHE_TOTAL_BYTES > _MESSAGES_CACHE_MAX_BYTES)
            and len(_MESSAGES_CACHE) > 1
        ):
            victim = next(
                (k for k, v in _MESSAGES_CACHE.items() if not v.pinned and k != slot_key),
                next((k for k in _MESSAGES_CACHE if k != slot_key), None),
            )
            if victim is None:
                break
            evicted = _MESSAGES_CACHE.pop(victim, None)
            if evicted is not None:
                _MESSAGES_CACHE_TOTAL_BYTES = max(0, _MESSAGES_CACHE_TOTAL_BYTES - evicted.byte_size())


def _cache_get_messages_entry(
    slot_key: tuple,
    validator: tuple,
    profile_home: Path,
    *,
    vrev_now: Any,
) -> Optional[_MessagesCacheEntry]:
    with _MESSAGES_CACHE_LOCK:
        entry = _MESSAGES_CACHE.get(slot_key)
        if entry is None or entry.validator != validator:
            return None
        if vrev_now is None or entry.verified_vrev is None or entry.verified_vrev != vrev_now:
            return None
        if entry.depends_on_config:
            cfg_ver = _messages_config_version(profile_home)
            if cfg_ver is None or entry.config_ver != cfg_ver:
                return None
        _MESSAGES_CACHE.move_to_end(slot_key)
        return entry


def _read_validator_fields(
    store,
    holder,
    sid: str,
    read_sid: str,
    *,
    serving_profile: str,
    ids: Optional[tuple[str, ...]] = None,
):
    """Read atomic snapshot metadata for ``(sid, read_sid)``.

    Returns ``None`` if the session is uncacheable (e.g., triggerless store, side-window stamped
    session whose bot brief depends on ``session_admissions``, or missing/unauthorized segment).
    """
    from bots.roster_probe import BOT_CHAT_TITLE
    from persistence.sqlite.conversation._store.lineage_revision import lineage_revision_token
    from persistence.sqlite.conversation._store.list_revision import POLICY_PREFIX, visible_list_revision

    if ids is None:
        ids = tuple(dict.fromkeys(store.lineage.resume_lineage_ids(read_sid)))
    check_ids = tuple(dict.fromkeys((*ids, sid, read_sid)))
    with holder._read_ctx() as conn:
        own = not conn.in_transaction
        if own:
            conn.execute("BEGIN")
        try:
            dv_row = conn.execute("PRAGMA data_version").fetchone()
            dv_now = int(dv_row[0]) if dv_row is not None else None
            conn_ref = None
            if dv_now is not None:
                with contextlib.suppress(TypeError):
                    conn_ref = weakref.ref(conn)
            lin_tok = lineage_revision_token(conn, ids, holder=holder)
            if lin_tok is None:
                return None
            rrow = conn.execute(
                "SELECT value FROM state_meta WHERE key = ?",
                (f"{POLICY_PREFIX}{sid}",),
            ).fetchone()
            receipt_raw = rrow[0] if rrow is not None else None
            seg_meta = _sessions_segment_meta(conn, holder, check_ids)
            vrev_now = visible_list_revision(conn)
        finally:
            if own and conn.in_transaction:
                conn.execute("ROLLBACK")
    if seg_meta is None:
        return None
    if any(row[1] not in (None, serving_profile) for row in seg_meta):
        return None
    sid_meta = next((row for row in seg_meta if row[0] == sid), None)
    if sid_meta is None:
        return None
    # Side-window stamped tabs depend on session_admissions and author profiles: bypass cache.
    if _has_side_window_stamp_meta(sid_meta):
        return None
    bot_chat = sid_meta[5].strip() == BOT_CHAT_TITLE
    return (lin_tok, bot_chat, ids, seg_meta, receipt_raw, vrev_now, conn_ref, dv_now)


def _messages_slot_key(
    *,
    canonical: str,
    file_ident: tuple[int, int],
    sid: str,
    serving_profile: str,
    profile_home: Path,
    view: TranscriptView,
    _limit: int,
    offset: int,
    order_norm: str,
    before_cursor_norm: Optional[str],
    inline_images: bool,
    tool_preview_chars: Optional[int],
    image_refs: bool,
    replay_fields: bool,
    omit_tool_outputs: bool = False,
) -> tuple:
    return (
        (canonical, file_ident),
        sid,
        serving_profile,
        str(profile_home),
        view.value,
        _limit,
        offset,
        order_norm,
        before_cursor_norm,
        inline_images,
        tool_preview_chars,
        image_refs,
        replay_fields,
        omit_tool_outputs,
    )


def _resolve_messages_snapshot(
    store,
    *,
    db_path: Path,
    session_id: str,
    serving_profile: str,
    profile_home: Path,
    view: TranscriptView,
    _limit: int,
    offset: int,
    order_norm: str,
    before_cursor_norm: Optional[str],
    inline_images: bool,
    tool_preview_chars: Optional[int],
    image_refs: bool,
    replay_fields: bool,
    omit_tool_outputs: bool = False,
):
    """Resolve session + compute exact lineage validator on the borrowed RO store.

    Checks exact-id cache hits in ONE atomic ~1.5 ms SQLite snapshot before falling back to
    full lineage resolution.
    """
    from hermes_cli import web_server_sessions as _wss
    from persistence.sqlite._state.health import STORAGE_OK, storage_state

    holder_fn = getattr(getattr(store.sessions, "_store", None), "holder", None)
    if not callable(holder_fn):
        return ("uncacheable",)
    file_ident = _wss._ro_file_ident(db_path)
    holder_ident = _wss._ro_holder_file_ident(store)
    if file_ident is None or holder_ident != file_ident or storage_state(db_path) != STORAGE_OK:
        return ("uncacheable",)
    holder = holder_fn()
    canonical = _wss._ro_canonical(db_path)

    # Fast path for exact-id requests already warm in _MESSAGES_CACHE: 1 atomic RO snapshot (~1.5 ms).
    fast_key = _messages_slot_key(
        canonical=canonical,
        file_ident=file_ident,
        sid=session_id,
        serving_profile=serving_profile,
        profile_home=profile_home,
        view=view,
        _limit=_limit,
        offset=offset,
        order_norm=order_norm,
        before_cursor_norm=before_cursor_norm,
        inline_images=inline_images,
        tool_preview_chars=tool_preview_chars,
        image_refs=image_refs,
        replay_fields=replay_fields,
        omit_tool_outputs=omit_tool_outputs,
    )
    with _MESSAGES_CACHE_LOCK:
        candidate = _MESSAGES_CACHE.get(fast_key)
    if candidate is not None and candidate.sid == session_id:
        cfg_ok = True
        if candidate.depends_on_config:
            cfg_ver = _messages_config_version(profile_home)
            cfg_ok = cfg_ver is not None and candidate.config_ver == cfg_ver
        if cfg_ok:
            try:
                with holder._read_ctx() as conn:
                    if _fast_validate_messages_entry(conn, holder, candidate, serving_profile=serving_profile):
                        with _MESSAGES_CACHE_LOCK:
                            if _MESSAGES_CACHE.get(fast_key) is candidate:
                                _MESSAGES_CACHE.move_to_end(fast_key)
                        return ("hit", candidate)
            except Exception:
                pass
        # Stale or config-invalidated candidate: evict immediately so slow path cannot reuse it.
        global _MESSAGES_CACHE_TOTAL_BYTES
        with _MESSAGES_CACHE_LOCK:
            if _MESSAGES_CACHE.get(fast_key) is candidate:
                _MESSAGES_CACHE.pop(fast_key, None)
                _MESSAGES_CACHE_TOTAL_BYTES = max(0, _MESSAGES_CACHE_TOTAL_BYTES - candidate.byte_size())

    sid = _resolve_session_id(store, session_id)
    if not sid:
        return ("not_found",)
    sid, read_sid = _history_session_id(store, sid, serving_profile)
    fields = _read_validator_fields(store, holder, sid, read_sid, serving_profile=serving_profile)
    if fields is None:
        return ("uncacheable",)
    lin_tok, bot_chat, _ids, seg_meta, receipt_raw, vrev_now, _cref, _dv = fields
    slot_key = _messages_slot_key(
        canonical=canonical,
        file_ident=file_ident,
        sid=sid,
        serving_profile=serving_profile,
        profile_home=profile_home,
        view=view,
        _limit=_limit,
        offset=offset,
        order_norm=order_norm,
        before_cursor_norm=before_cursor_norm,
        inline_images=inline_images,
        tool_preview_chars=tool_preview_chars,
        image_refs=image_refs,
        replay_fields=replay_fields,
        omit_tool_outputs=omit_tool_outputs,
    )
    validator = (lin_tok, bot_chat, seg_meta, receipt_raw)
    return ("cacheable", slot_key, validator, sid, read_sid, bot_chat, file_ident, vrev_now)


def _load_session_messages_cached(
    *,
    profile: Optional[str],
    session_id: str,
    view: TranscriptView,
    limit: Optional[int],
    offset: int,
    order: Optional[str],
    parsed_cursor: Optional[TranscriptCursor],
    before_cursor_raw: Optional[str],
    inline_images: bool,
    tool_preview_chars: Optional[int],
    image_refs: bool,
    replay_fields: bool,
    encode_http: bool,
    wants_gzip: bool,
    heal_out: Optional[list] = None,
    omit_tool_outputs: bool = False,
):
    """Cached, single-flight loader for ``GET /api/sessions/{sid}/messages``."""
    from bots.roster_probe import BOT_CHAT_TITLE
    from hermes_cli import web_server_sessions as _wss
    from persistence.sqlite._state.health import STORAGE_OK, storage_state

    profile_home = _history_profile_home(profile)
    serving_profile = _serving_profile(profile)
    default_page = limit is None and parsed_cursor is None
    latest_page = order == "latest" or parsed_cursor is not None or (order is None and default_page)
    _limit = 500 if limit is None else min(limit, 5000 if omit_tool_outputs else 500)
    order_norm = order or ("latest" if latest_page else "oldest")
    before_cursor_norm = parsed_cursor.encode() if parsed_cursor is not None else before_cursor_raw

    def _build_payload_uncached():
        def _read(store):
            sid = _resolve_session_id(store, session_id)
            if not sid:
                return None
            sid, read_sid = _history_session_id(store, sid, serving_profile)
            # This read scans an unindexed segment; once it is backfilled the next pages the index.
            heal = read_sid if view == TranscriptView.DISPLAY and not store.messages.display_index_complete(read_sid) else None
            if heal and heal_out is not None:
                heal_out.append((store.scope.profile_dir, heal))
            read_req = TranscriptRead(
                view=view, limit=_limit, offset=offset, latest=latest_page,
                before_cursor=parsed_cursor, include_lineage=True,
                tool_preview_chars=tool_preview_chars, omit_tool_outputs=omit_tool_outputs)
            page = store.messages.read_transcript_page(read_sid, read_req)
            bot_chat = (store.sessions.get_title(sid) or "").strip() == BOT_CHAT_TITLE
            wire = [row.as_wire_row() for row in page.rows]
            opener = None if bot_chat else _page_opener(
                store, read_sid, wire, read_req, next_cursor=page.next_cursor,
            )
            return (
                sid, _limit, latest_page, wire,
                page.has_more, page.next_cursor, find_bot_brief(store, sid), bot_chat, opener,
            )

        result = _with_db(profile, _read, read_only=True)
        if result is None:
            return None
        sid, lim, is_latest, messages, has_more, next_cursor, brief, bot_chat, opener = result
        projected_messages = _project_for_display(
            messages, home=profile_home,
            inline_images=inline_images, bot_brief=brief, silence_ok_session=bot_chat, opener=opener,
            image_refs=image_refs, replay_fields=replay_fields, tool_preview_chars=tool_preview_chars,
        )
        pagination = {
            "limit": lim,
            "offset": offset,
            "order": order_norm,
            "returned": len(projected_messages),
        }
        if is_latest:
            pagination["has_more"] = has_more
            pagination["next_cursor"] = next_cursor.encode() if next_cursor is not None else None
        payload = {
            "session_id": sid,
            "profile": serving_profile,
            "messages": projected_messages,
            "pagination": pagination,
            "capabilities": _MESSAGE_READ_CAPABILITIES,
        }
        if not encode_http:
            return payload
        return (_encode_messages_json(payload), False)

    if not _can_use_ro_pool():
        return _build_payload_uncached()

    _ensure_messages_cache_hook()
    db_path = _wss._session_db_path_for_profile(profile)

    for _attempt in range(3):
        with _MESSAGES_CACHE_LOCK:
            epoch_before = _MESSAGES_CACHE_EPOCH
        with _wss._borrow_ro_session_db(db_path) as store:
            probe = _resolve_messages_snapshot(
                store,
                db_path=db_path,
                session_id=session_id,
                serving_profile=serving_profile,
                profile_home=profile_home,
                view=view,
                _limit=_limit,
                offset=offset,
                order_norm=order_norm,
                before_cursor_norm=before_cursor_norm,
                inline_images=inline_images,
                tool_preview_chars=tool_preview_chars,
                image_refs=image_refs,
                replay_fields=replay_fields,
                omit_tool_outputs=omit_tool_outputs,
            )
        status = probe[0]
        if status == "not_found":
            return None
        if status == "uncacheable":
            return _build_payload_uncached()
        if status == "hit":
            hit = probe[1]
            if hit.unindexed_heal is not None and heal_out is not None:
                heal_out.append(hit.unindexed_heal)
            if not encode_http:
                return json.loads(hit.raw_json)
            return _entry_response_bytes(hit, wants_gzip=wants_gzip)

        _, slot_key, validator, sid, read_sid, bot_chat, file_ident, vrev_now = probe
        hit = _cache_get_messages_entry(slot_key, validator, profile_home, vrev_now=vrev_now)
        if hit is not None:
            if hit.unindexed_heal is not None and heal_out is not None:
                heal_out.append(hit.unindexed_heal)
            if not encode_http:
                return json.loads(hit.raw_json)
            return _entry_response_bytes(hit, wants_gzip=wants_gzip)

        # Single-flight coordination OUTSIDE any SQLite transaction or RO pool borrow.
        wait_event: Optional[threading.Event] = None
        own_event: Optional[threading.Event] = None
        with _MESSAGES_CACHE_LOCK:
            wait_event = _MESSAGES_INFLIGHT.get(slot_key)
            if wait_event is None:
                own_event = threading.Event()
                _MESSAGES_INFLIGHT[slot_key] = own_event
        if wait_event is not None:
            wait_event.wait(timeout=30.0)
            continue

        retry_after_drift = False
        try:
            # Re-check cache once we own the single-flight slot.
            hit = _cache_get_messages_entry(slot_key, validator, profile_home, vrev_now=vrev_now)
            if hit is not None:
                if hit.unindexed_heal is not None and heal_out is not None:
                    heal_out.append(hit.unindexed_heal)
                if not encode_http:
                    return json.loads(hit.raw_json)
                return _entry_response_bytes(hit, wants_gzip=wants_gzip)

            read_req = TranscriptRead(
                view=view, limit=_limit, offset=offset, latest=latest_page,
                before_cursor=parsed_cursor, include_lineage=True,
                tool_preview_chars=tool_preview_chars,
                omit_tool_outputs=omit_tool_outputs,
            )
            publishable = True
            verified_vrev = None
            verified_conn_ref = None
            verified_dv = None
            heal_pair: Optional[tuple[Path, str]] = None
            with _wss._borrow_ro_session_db(db_path) as store:
                # Revalidate file identity AND re-resolve/authorize ownership on the ACTUAL borrow-2
                # handle so a DB replacement or receipt/ownership change between borrows can NEVER
                # deliver cross-profile or unauthorized history.
                if (
                    _wss._ro_file_ident(db_path) != file_ident
                    or _wss._ro_holder_file_ident(store) != file_ident
                    or storage_state(db_path) != STORAGE_OK
                ):
                    retry_after_drift = True
                else:
                    sid2 = _resolve_session_id(store, session_id)
                    if not sid2:
                        return None
                    sid2, read_sid2 = _history_session_id(store, sid2, serving_profile)
                    holder = store.sessions._store.holder()
                    fields_before = _read_validator_fields(
                        store, holder, sid2, read_sid2, serving_profile=serving_profile,
                    )
                    if fields_before is None or sid2 != sid or read_sid2 != read_sid:
                        publishable = False
                        sid, read_sid = sid2, read_sid2
                        bot_chat = (store.sessions.get_title(sid) or "").strip() == BOT_CHAT_TITLE
                        brief = find_bot_brief(store, sid)
                        ids = ()
                        seg_meta = ()
                        receipt_raw = None
                    else:
                        lin_tok_before, bot_chat, ids, seg_meta, receipt_raw, verified_vrev, _cref0, _dv0 = fields_before
                        validator = (lin_tok_before, bot_chat, seg_meta, receipt_raw)
                        brief = None
                    if view == TranscriptView.DISPLAY and not store.messages.display_index_complete(read_sid):
                        heal_pair = (store.scope.profile_dir, read_sid)
                        if heal_out is not None:
                            heal_out.append(heal_pair)
                    page = store.messages.read_transcript_page(read_sid, read_req)
                    wire = [row.as_wire_row() for row in page.rows]
                    opener = None if bot_chat else _page_opener(
                        store, read_sid, wire, read_req, next_cursor=page.next_cursor,
                    )
                    page_msg_ids = tuple(
                        int(row["id"])
                        for row in wire
                        if isinstance(row, dict) and isinstance(row.get("id"), int)
                    )
                    aux_digest = b""
                    if publishable:
                        fields_after = _read_validator_fields(
                            store, holder, sid, read_sid, serving_profile=serving_profile, ids=ids,
                        )
                        if (
                            fields_after is None
                            or (fields_after[0], fields_after[1], fields_after[3], fields_after[4]) != validator
                        ):
                            publishable = False
                        else:
                            with holder._read_ctx() as conn:
                                aux_digest = _page_rows_aux_digest(conn, holder, page_msg_ids)
                            fields_final = _read_validator_fields(
                                store, holder, sid, read_sid, serving_profile=serving_profile, ids=ids,
                            )
                            if (
                                fields_final is None
                                or (fields_final[0], fields_final[1], fields_final[3], fields_final[4]) != validator
                            ):
                                publishable = False
                            else:
                                verified_vrev = fields_final[5]
                                verified_conn_ref = fields_final[6]
                                verified_dv = fields_final[7]
                    if (
                        _wss._ro_file_ident(db_path) != file_ident
                        or _wss._ro_holder_file_ident(store) != file_ident
                        or storage_state(db_path) != STORAGE_OK
                    ):
                        publishable = False

            if retry_after_drift:
                continue

            # Codex commentary pages depend on config.yaml display policy: cache with file-version
            # validation unless display.show_commentary / interim_assistant_messages uses ${VAR}.
            has_codex_items = any(
                isinstance(msg, dict) and bool(msg.get("codex_message_items"))
                for msg in wire
            )
            config_ver = None
            if has_codex_items and publishable:
                config_ver = _messages_config_version(profile_home)
                if config_ver is None or _display_policy_has_env_ref(profile_home):
                    publishable = False

            projected_messages = _project_for_display(
                wire, home=profile_home,
                inline_images=inline_images, bot_brief=brief, silence_ok_session=bot_chat, opener=opener,
                image_refs=image_refs, replay_fields=replay_fields, tool_preview_chars=tool_preview_chars,
            )
            pagination = {
                "limit": _limit,
                "offset": offset,
                "order": order_norm,
                "returned": len(projected_messages),
            }
            if latest_page:
                pagination["has_more"] = page.has_more
                pagination["next_cursor"] = page.next_cursor.encode() if page.next_cursor is not None else None
            payload = {
                "session_id": sid,
                "profile": serving_profile,
                "messages": projected_messages,
                "pagination": pagination,
                "capabilities": _MESSAGE_READ_CAPABILITIES,
            }
            raw_json = _encode_messages_json(payload)
            gz_json = (
                gzip.compress(raw_json, compresslevel=_MESSAGES_CACHE_GZIP_LEVEL, mtime=0)
                if wants_gzip and len(raw_json) >= _GZIP_MIN_BYTES
                else None
            )
            if publishable and _wss._ro_file_ident(db_path) == file_ident and storage_state(db_path) == STORAGE_OK:
                canonical_bot_switch = (
                    bot_chat
                    and view == TranscriptView.DISPLAY
                    and _limit == 120
                    and offset == 0
                    and order_norm == "latest"
                    and before_cursor_norm is None
                    and not omit_tool_outputs
                )
                entry = _MessagesCacheEntry(
                    validator=validator,
                    raw_json=raw_json,
                    gz_json=gz_json,
                    depends_on_config=has_codex_items,
                    config_ver=config_ver,
                    pinned=canonical_bot_switch,
                    sid=sid,
                    read_sid=read_sid,
                    ids=ids,
                    segment_meta=seg_meta,
                    receipt_raw=receipt_raw,
                    page_msg_ids=page_msg_ids,
                    aux_digest=aux_digest,
                    verified_vrev=verified_vrev,
                    verified_conn_ref=verified_conn_ref,
                    verified_dv=verified_dv,
                    unindexed_heal=heal_pair,
                )
                _cache_put_messages_entry(slot_key, entry, expected_epoch=epoch_before)
            if not encode_http:
                return payload
            if gz_json is not None:
                return (gz_json, True)
            return (raw_json, False)
        finally:
            if own_event is not None:
                with _MESSAGES_CACHE_LOCK:
                    _MESSAGES_INFLIGHT.pop(slot_key, None)
                own_event.set()

    return _build_payload_uncached()


def _effective_replay_fields(
    replay_fields: Optional[bool],
    tool_preview_chars: Optional[int],
) -> bool:
    """Default ``replay_fields`` to False on opt-in display preview pages (``tool_preview_chars``),
    while keeping full verbatim replay fields on non-preview / export / explicit callers."""
    if isinstance(replay_fields, bool):
        return replay_fields
    return tool_preview_chars is None


def prewarm_bot_chat_page(profile: Optional[str], *, warm_projection: bool = True) -> bool:
    """Read *profile*'s canonical Bot Chat page off any request so both its display
    projection and its HTTP response cache (raw + gzip-6) are warm before a switch.

    When ``warm_projection=False`` (background change-watcher refresh), resolves the
    Bot Chat id cheaply and lets ``_load_session_messages_cached`` short-circuit via
    ``_fast_validate_messages_entry`` (<0.5 ms) if the Bot Chat itself did not change.
    """
    def _find_bot_chat(store):
        if not warm_projection:
            return store.sessions.resolve_by_title(CANONICAL_BOT_CHAT_TITLE)
        record = store.sessions.get_by_title(CANONICAL_BOT_CHAT_TITLE)
        if record is None:
            return None
        tip = store.lineage.resolve_resume_target(record.session_id)
        # Always populate & pin the lineage display projection first so Bot Chats with >=120
        # messages do not bypass _projections via the cold-tail fast path during prewarm.
        store.messages.read_transcript(tip, _BOT_CHAT_PAGE)
        with contextlib.suppress(Exception):
            store.messages.display_count(tip)
        return record.session_id

    sid = _with_db(profile, _find_bot_chat, read_only=True)
    if not sid:
        return False
    # Warm both the updated Desktop slot (image_refs=True) and the legacy/probe slot (image_refs=False),
    # both with display-only replay_fields=False and pre-compressed gzip-6 bytes.
    for _img_refs in (True, False):
        with contextlib.suppress(Exception):
            _load_session_messages_cached(
                profile=profile,
                session_id=sid,
                view=TranscriptView.DISPLAY,
                limit=120,
                offset=0,
                order="latest",
                parsed_cursor=None,
                before_cursor_raw=None,
                inline_images=True,
                tool_preview_chars=2048,
                image_refs=_img_refs,
                replay_fields=False,
                encode_http=True,
                wants_gzip=True,
            )
    return True


@manage_router.get("/api/sessions/{session_id}/messages")
async def get_session_messages(
    session_id: str, profile: Optional[str] = None, limit: Optional[int] = Query(None, ge=0),
    offset: int = Query(0, ge=0), order: Optional[str] = Query(None),
    include_compacted: bool = Query(False), inline_images: bool = Query(True),
    tool_preview_chars: _ToolPreviewChars = None,
    before_cursor: Optional[str] = None, omit_tool_outputs: bool = False,
    image_refs: bool = Query(False), replay_fields: Optional[bool] = Query(None),
    request: Request = None,  # ty: ignore[invalid-parameter-default]  # None when awaited in-process
):
    if order not in (None, "oldest", "latest"):
        raise HTTPException(status_code=400, detail="order must be one of: oldest, latest")
    view = TranscriptView.DISPLAY if include_compacted else TranscriptView.ACTIVE
    parsed_cursor = _parse_before_cursor(before_cursor, order=order, offset=offset, view=view)
    effective_replay = _effective_replay_fields(replay_fields, tool_preview_chars)
    encode_http = request is not None
    wants_gzip = False
    if encode_http and not request.headers.get("range"):
        from hermes_cli.web_server_gzip import _accepts_gzip
        wants_gzip = _accepts_gzip(request.headers.get("accept-encoding", ""))
    heal_out: list = []

    def _run():
        return _load_session_messages_cached(
            profile=profile,
            session_id=session_id,
            view=view,
            limit=limit,
            offset=offset,
            order=order,
            parsed_cursor=parsed_cursor,
            before_cursor_raw=before_cursor,
            inline_images=inline_images,
            tool_preview_chars=tool_preview_chars,
            image_refs=image_refs,
            replay_fields=effective_replay,
            encode_http=encode_http,
            wants_gzip=wants_gzip,
            heal_out=heal_out,
            omit_tool_outputs=omit_tool_outputs,
        )

    try:
        outcome = await _on_transcript_pool(_run)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    if outcome is None:
        raise HTTPException(status_code=404, detail=_NOT_FOUND)
    if heal_out:
        _queue_display_index_heal(request, profile, *heal_out[-1])
    if encode_http:
        body, is_gzip = outcome
        response = _conditional_bytes_response(request, body)
        if is_gzip and response.status_code != 304:
            response.headers["Content-Encoding"] = "gzip"
            response.headers["Vary"] = "Accept-Encoding"
        return response
    return outcome


def _timeline_session_id(store, session_id: str, owner: str) -> tuple[str, str]:
    """Return the IDs to report and read, respectively."""
    # Durable jump addresses are exact ids, never title/prefix guesses. A NULL
    # legacy owner belongs to this profile's store, just like /messages pages.
    def owned(sid):
        row = store.sessions.get(sid)
        return row is not None and row.profile_name in (None, owner)

    if not owned(session_id):
        raise HTTPException(status_code=404, detail=_NOT_FOUND)
    target = _bound_local_target(store, session_id, owner)
    if target is not None:
        if not owned(target):
            raise HTTPException(status_code=404, detail=_NOT_FOUND)
        return session_id, target
    sid = store.lineage.resolve_resume_target(session_id)
    if not owned(sid):
        raise HTTPException(status_code=404, detail=_NOT_FOUND)
    return sid, sid


@manage_router.get("/api/sessions/{session_id}/timeline")
async def get_session_timeline(
    session_id: str, profile: Optional[str] = None,
    limit: int = Query(500, ge=1, le=500), after_row_id: int = Query(0, ge=0),
):
    """Prompt metadata only, including compacted display history (never rewind rows).

    ``next_cursor`` is a stable logical first-row id; pass it as ``after_row_id``.
    Entry ``row_id`` addresses the current representative for /messages/around.
    """
    owner = _serving_profile(profile)

    def _read(store):
        sid, read_sid = _timeline_session_id(store, session_id, owner)
        timeline = store.messages.read_session_timeline(read_sid, limit=limit, after_row_id=after_row_id)
        return {"session_id": sid, "profile": owner,
                "entries": [{"row_id": e.row_id, "preview": e.preview, "timestamp": e.timestamp}
                            for e in timeline.entries],
                "pagination": {"limit": timeline.limit, "after_row_id": timeline.after_row_id,
                               "returned": timeline.returned, "total": timeline.total,
                               "has_more": timeline.has_more, "next_cursor": timeline.next_cursor}}

    return await _on_transcript_pool(_with_db, profile, _read, read_only=True)


@manage_router.get("/api/sessions/{session_id}/messages/around")
async def get_session_messages_around(
    session_id: str, row_id: int = Query(..., ge=1), profile: Optional[str] = None,
    limit: int = Query(120, ge=1, le=120),
    tool_preview_chars: _ToolPreviewChars = None,
    image_refs: bool = Query(False), replay_fields: Optional[bool] = Query(None),
):
    """Bounded display page starting at a timeline prompt; no intervening payloads."""
    owner = _serving_profile(profile)
    effective_replay = _effective_replay_fields(replay_fields, tool_preview_chars)

    def _read(store):
        sid, read_sid = _timeline_session_id(store, session_id, owner)
        page = store.messages.read_prompt_page(
            read_sid, row_id, limit=limit, tool_preview_chars=tool_preview_chars)
        if page is None:
            raise HTTPException(status_code=404, detail="Prompt not found")
        return {"session_id": sid, "profile": owner,
                "messages": [row.as_wire_row() for row in page.messages],
                "bot_brief": find_bot_brief(store, sid),
                "pagination": {"row_id": page.row_id, "limit": page.limit, "returned": page.returned,
                               "order": "oldest", "offset": page.offset, "total": page.total,
                               "has_older": page.has_older, "has_newer": page.has_newer}}

    result = await _on_transcript_pool(_with_db, profile, _read, read_only=True)
    brief = result.pop("bot_brief", None)
    result["messages"] = await _on_transcript_pool(
        _project_for_display, result["messages"], home=_history_profile_home(profile), bot_brief=brief,
        image_refs=image_refs, replay_fields=effective_replay, tool_preview_chars=tool_preview_chars)
    return result


@manage_router.get("/api/sessions/{session_id}/messages/{message_id}")
async def get_session_message(
    session_id: str,
    message_id: int,
    profile: Optional[str] = None,
    inline_images: bool = Query(True),
):
    """Fetch one display-visible message row with its full, untruncated content (Show all)."""
    if message_id < 1:
        raise HTTPException(status_code=404, detail="Message not found")

    def _read(store):
        sid = _resolve_session_id(store, session_id)
        if not sid:
            return None
        sid, read_sid = _history_session_id(store, sid, _serving_profile(profile))
        row = store.messages.read_display_message(read_sid, message_id, include_lineage=True)
        if row is None:
            return None
        return sid, row.as_wire_row()

    result = await _on_transcript_pool(_with_db, profile, _read, read_only=True)
    if result is None:
        raise HTTPException(status_code=404, detail="Message not found")
    sid, wire_row = result
    projected = await _on_transcript_pool(
        _project_for_display, [wire_row], home=_history_profile_home(profile),
        inline_images=inline_images)
    if not projected:
        raise HTTPException(status_code=404, detail="Message not found")
    return {
        "session_id": sid,
        "profile": _serving_profile(profile),
        "message": projected[0],
    }


@manage_router.delete("/api/sessions/{session_id}")
async def delete_session_endpoint(session_id: str, request: Request, profile: Optional[str] = None,
                                  request_id: Optional[str] = None, expected_revision: Optional[int] = None,
                                  expected_generation: Optional[int] = None, keep_pinned: bool = False):
    """``keep_pinned``: a bulk clean-up's delete, refused (409 ``session_pinned``) when any row it would remove is pinned."""
    from hermes_cli.web_server_sessions import _mutate_session_request
    from session_retention import remove_session_files
    try:
        result = await _mutate_session_request(request, profile, session_id,
            request_id=request_id, expected_revision=expected_revision,
            expected_generation=expected_generation, operation='delete',
            payload={'keep_pinned': True} if keep_pinned else {})
    except HTTPException as exc:
        # Already-absent is an idempotent success: the desktop optimistically removes the row
        # and RESTORES it on any error, so a 404 resurrected ghost rows (a row deleted by
        # another client between the sidebar snapshot and this DELETE). An exact retry of the
        # caller's own committed request never reaches here: mutate_session checks the receipt
        # before resolving the id, so it replays that receipt (or 409s on a changed digest).
        # The authority also answers ``not_found`` for an EXISTING cold row it cannot restore
        # (e.g. an API-server row without its binding); that row was not deleted, so only a
        # genuinely absent id is the idempotent success.
        if exc.status_code == 404 and exc.detail == 'not_found' and await asyncio.to_thread(
                _with_db, profile, lambda store: store.sessions.get(session_id) is None, read_only=True):
            return {"ok": True, "already_absent": True}
        raise
    # The canonical delete retires rows only: scrub each deleted session's on-disk artifacts
    # (secret-bearing ``session_<id>.json`` snapshots, ``request_dump_<id>_*.json``) as the CLI
    # delete path does (#60207). Idempotent, so an exact retry of the receipt repeats it safely.
    sessions_dir = _session_files_dir(profile)
    await asyncio.to_thread(remove_session_files, sessions_dir, [str(sid) for sid in result.get('deleted_ids') or ()])
    return result


def _owner_store_for(request: Request, profile: Optional[str]):
    """The live owner's own storage handle for *profile* when a composed gateway serves it, else None."""
    runner = getattr(request.app.state, "gateway_runner", None)
    if runner is None:
        return None
    from gateway.session_authorities import authority_for_home
    from gateway.session_persistence import authority_persistence
    home = Path(_cron_profile_home(profile)[1]) if profile else profile_scope().profile_dir
    authority = authority_for_home(runner, home)
    return None if authority is None else authority_persistence(authority)


@manage_router.post("/api/sessions/owner-backfill")
async def backfill_session_owner_profiles(body: SessionOwnerBackfill, request: Request):
    """Stamp legacy ``profile_name = NULL`` rows with the serving-profile identity.

    A multi-connection Desktop fails closed on unowned rows.  Each ``state.db``
    belongs to exactly one profile, so this is a single-match, idempotent
    backfill (non-NULL owners are never overwritten).

    That was fine while one backend served everything, but a Desktop with registry topology (≥2 registered
    connections) fails closed on unowned rows by design — leaving every pre-campaign session unresumable
    with no migration path. Each profile's ``state.db`` belongs to exactly one profile, so stamping that
    store's own name is a single-match backfill, never a guess; the value written is the SAME
    serving-profile identity the list endpoints already stamp onto outgoing rows (``row_profile`` in
    ``get_sessions``). See #95407.
    """
    stamp = _serving_profile(body.profile)

    with http_failure(
        "POST /api/sessions/owner-backfill failed", 500, detail="Internal server error"):
        owner_store = _owner_store_for(request, body.profile)
        if owner_store is not None:
            # A live gateway owns this store: it is the only writer (the offline maintenance lock
            # would 409 every Desktop boot), so the idempotent stamp runs on its own connection.
            stamped = await asyncio.to_thread(owner_store.sessions.backfill_session_owners, stamp=stamp)
        else:
            stamped = await asyncio.to_thread(
                _with_db, body.profile, lambda store: store.sessions.backfill_session_owners(stamp=stamp),
                read_only=False)

    if stamped:
        _log.info(
            "owner-backfill: stamped %d legacy NULL-profile session row(s) with profile %r",
            stamped, stamp)
    return {"ok": True, "stamped": stamped, "profile": stamp}


@manage_router.patch("/api/sessions/{session_id}")
async def rename_session_endpoint(session_id: str, body: SessionRename, request: Request):
    """Title and sidebar flags share one authoritative revision and receipt."""
    from hermes_cli.web_server_sessions import _mutate_session_request
    # ``project_pinned`` is an ordering hint inside the project (stored as the pin time), not a
    # keep flag; it rides the same sidebar receipt as the durable flags.
    payload = {key: getattr(body, key)
               for key in ('title', 'archived', 'hidden', 'pinned', 'project_pinned', 'unread')
               if getattr(body, key) is not None}
    if 'project_membership' in body.model_fields_set:
        if body.project_membership is None:
            raise HTTPException(status_code=400, detail='invalid_params')
        payload['project_membership'] = body.project_membership.model_dump(exclude_none=True)
    return await _mutate_session_request(request, body.profile, session_id,
        request_id=body.request_id, expected_revision=body.expected_revision,
        expected_generation=body.expected_generation, operation='sidebar', payload=payload)


def _compact_json(obj) -> str:
    return json.dumps(jsonable_encoder(obj), ensure_ascii=False, separators=(",", ":"))


@manage_router.get("/api/sessions/{session_id}/export")
async def export_session_endpoint(session_id: str, profile: Optional[str] = None):
    """Stream a single session (metadata + messages) as JSON."""
    def _prepare_export(store):
        sid = _resolve_session_id(store, session_id)
        record = store.sessions.get(sid) if sid else None
        if record is None:
            return None
        session = record.as_session_row()
        if session["turn_started_at"] is not None and not _is_active(
                {"ended_at": session["ended_at"], "last_active": store.sessions.last_active(sid)}, time.time()):
            session["turn_started_at"] = None  # its process was killed mid-turn
        return sid, session

    prepared = await asyncio.to_thread(_with_db, profile, _prepare_export, read_only=True)
    if prepared is None:
        raise HTTPException(status_code=404, detail=_NOT_FOUND)

    sid, session = prepared

    def _stream_export():
        with _profile_store(profile, read_only=True) as store:
            yield _compact_json(session)[:-1] + ',"messages":['
            # Keyset pagination (id > last_seen): O(n) total over the
            # transcript, vs OFFSET's O(n²) on huge sessions. Every row with its
            # active/compacted flags, so re-importing restores compacted history as archived.
            last_id, first = 0, True
            while True:
                messages = [row.as_wire_row() for row in store.messages.read_transcript(
                    sid, TranscriptRead(view=TranscriptView.ALL, limit=500, after_id=last_id))]
                for message in messages:
                    yield ("" if first else ",") + _compact_json(message)
                    first = False
                last_id = messages[-1].get("id") if len(messages) == 500 else None
                if last_id is None:  # short page, or cannot keyset without row ids
                    break
            yield "]}"

    return StreamingResponse(_stream_export(), media_type="application/json")


@manage_router.post("/api/sessions/prune")
async def prune_sessions_endpoint(body: SessionPrune):
    """Delete ended sessions matching filters without blocking the event loop."""
    if body.dry_run:
        return await asyncio.to_thread(_prune_sessions, body)
    # Same destructive rule as the rest of the family; a dry run deletes nothing, so it
    # keeps working unnamed (it is the preview the confirm dialog reads).
    body = body.model_copy(update={
        "profile": destructive_profile(body.profile, "POST /api/sessions/prune")})
    older_than, source, fields = _prune_plan(body)  # a bad cutoff is a 400 before any lock or forward
    # older_than_days stays even when None: an attribute-only prune has no age bound, and the owner's
    # prune_sessions would otherwise put its 90-day default back.
    filters = {"older_than_days": older_than,
               **{key: value for key, value in (("source", source), *fields.items()) if value is not None}}
    from hermes_cli.web_server_sessions import _maintain_via_gateway_owner
    via_owner, result = await _maintain_via_gateway_owner(body.profile, {"filters": filters}, _prune_sessions, body)
    if not via_owner:
        return result

    def _open_matches():  # what the owner's prune left: open sessions are never pruned
        with _profile_store(body.profile, read_only=True) as store:
            return store.maintenance.count_open_prune_matches(older_than, source, criteria=PruneCriteria(**fields))
    return {"ok": True, "removed": result["deleted"], "skipped_open": await asyncio.to_thread(_open_matches)}
