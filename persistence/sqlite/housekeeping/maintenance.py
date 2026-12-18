"""``SessionMaintenance`` on SQLite: the prune selection and delete, the ghost and orphan sweeps, the idle archive,
backend heartbeats, the export bound, the session projection digest and the retained-worktree reads, each one
transaction or read through the store holder. The export and import verbs come from ``SessionPortability``.

Post-commit effects of a delete (the delete hook, retired media, transcript files) are not run here: callers run
them over the ids ``prune_sessions`` and ``prune_empty_ghost_sessions`` return."""

from __future__ import annotations

import hashlib
import itertools
import json
import logging
import os
import sqlite3
import threading
import time
import weakref
from collections.abc import Collection, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Optional

from storage_errors import is_sqlite_lock_error

from persistence.conversation.sessions import CANONICAL_BOT_CHAT_TITLE, INTERNAL_LISTING_SOURCES
from persistence.core.errors import ExportTooLarge
from persistence.core.identity import SessionId
from persistence.housekeeping.maintenance import (
    SESSION_CHANGE_JOURNAL, SESSION_COUNTER_FIELDS, SESSION_PROJECTION_FIELDS,
    STALE_OPEN_EMPTY_MIN_AGE, STALE_OPEN_EMPTY_SOURCES,
    PruneCandidate, PruneCriteria, PruneReclaimEstimate, PruneResult,
    SessionChangeDigests, SessionChangeWindow, SessionFingerprint, TreeServeFacts,
    session_fingerprints,
)

from .._backend import SQLiteStore, register_repository, translated
from .._schema_ddl import SESSIONS_LIST_REVISION_KEY, SESSIONS_LIST_REVISION_TRIGGERS, _sql_json_extract, _sql_literal
from ..conversation._store.core import _delete_unreferenced_system_prompts
from ..conversation._store.retirement import _local_conversations, retire_prunable
from ..conversation._store.sessions import _cwd_prefix_clause, _set_lineage_column_in_transaction
from ..conversation._store.sql_common import _CONTINUATION_EDGE_SQL, _not_pinned_sql
from ..conversation._store.write_guards import _guarded_ids, _write_guards_reject
from ..gateway._routes import _sql_session_last_active
from ._portability import SessionPortability
from ._retirement import prune_retired_tombstones
from ._settled_results import compact_settled_results, settled_results_due

# concat_ws() is SQLite 3.44+; an older library keeps the per-row Python digest.
_CONCAT_WS_SQLITE = (3, 44, 0)

__all__ = ["SQLiteSessionMaintenance"]

# The prune and archive selection SQL.
_LAST_ACTIVE_SQL = _sql_session_last_active("s")
_TOKENS_SQL = "(COALESCE(s.input_tokens, 0) + COALESCE(s.output_tokens, 0))"

# Ids per ``IN (?,...)`` list: SQLite caps bound parameters at SQLITE_MAX_VARIABLE_NUMBER (999 on builds
# < 3.32, 32766 after), and a bulk prune of a cron-heavy store binds tens of thousands of ids.
_SQL_IN_CHUNK = 900


# Sessions deleted per write transaction during bulk prunes: keeps each writer-mutex hold brief
# (tens of milliseconds instead of minutes on multi-GB stores) so turn-lease refreshes, heartbeats,
# and live session turns interleave without hitting SQLITE_BUSY / WriterMutexTimeout.
logger = logging.getLogger("hermes_state")
_PRUNE_TX_BATCH = 200


def _group_lineage_batches(
    session_ids: list[str],
    conversations: dict[str, tuple[str, ...]],
    parents: Optional[Mapping[str, Optional[str]]] = None,
    batch_size: Optional[int] = None,
) -> list[list[str]]:
    """Pack *session_ids* into write-transaction batches of up to *batch_size* without splitting
    any local reset/compression conversation or ``parent_session_id`` compression chain across two
    transactions. A single lineage larger than *batch_size* stays together in one batch."""
    limit = _PRUNE_TX_BATCH if batch_size is None else batch_size
    candidate_set = set(session_ids)
    uf: dict[str, str] = {sid: sid for sid in session_ids}

    def find(x: str) -> str:
        while uf[x] != x:
            uf[x] = uf[uf[x]]
            x = uf[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            uf[rb] = ra

    seen_conversations: set[int] = set()
    for sid in session_ids:
        whole = conversations.get(sid)
        if whole is not None and id(whole) not in seen_conversations:
            seen_conversations.add(id(whole))
            present = [member for member in whole if member in candidate_set]
            for member in present[1:]:
                union(present[0], member)
        if parents:
            parent_id = parents.get(sid)
            if parent_id and parent_id in candidate_set:
                union(sid, parent_id)

    groups: dict[str, list[str]] = {}
    for sid in session_ids:
        groups.setdefault(find(sid), []).append(sid)

    batches: list[list[str]] = []
    current: list[str] = []
    for unit in groups.values():
        if current and len(current) + len(unit) > limit:
            batches.append(current)
            current = []
        current.extend(unit)
    if current:
        batches.append(current)
    return batches


def _continuation_parents(conn, candidate_ids: list[str]) -> dict[str, str]:
    """Map candidate child id -> parent id ONLY along compression continuation edges
    (``_CONTINUATION_EDGE_SQL``), so independent subagent/branch trees never collapse into one batch."""
    if not candidate_ids:
        return {}
    edges: dict[str, str] = {}
    for chunk in _id_chunks(candidate_ids):
        rows = conn.execute(
            f"SELECT c.id, p.id FROM sessions c JOIN sessions p ON p.id = c.parent_session_id "
            f"WHERE c.id IN ({_placeholders(chunk)}) AND {_CONTINUATION_EDGE_SQL}",
            chunk,
        ).fetchall()
        for child_id, parent_id in rows:
            edges[child_id] = parent_id
    return edges


def _drop_parents_with_surviving_continuations(conn, candidate_ids: list[str]) -> list[str]:
    """Exclude any session in *candidate_ids* that has a compression continuation child outside
    *candidate_ids* (or an ancestor of one) in a single recursive CTE. Prevents severing a
    compression lineage if a continuation was imported after discovery, excluded by write
    guards/busy ledger, or survived a ghost sweep while its empty root qualified."""
    if not candidate_ids:
        return []
    payload = json.dumps(list(candidate_ids))
    kept = {
        row[0]
        for row in conn.execute(
            "WITH RECURSIVE cand(id) AS (SELECT value FROM json_each(?1)), "
            "kept(id) AS ("
            "  SELECT p.id FROM sessions c JOIN sessions p ON p.id = c.parent_session_id "
            f" WHERE p.id IN (SELECT id FROM cand) AND {_CONTINUATION_EDGE_SQL} "
            "  AND c.id NOT IN (SELECT id FROM cand) "
            "  UNION "
            "  SELECT p.id FROM kept k JOIN sessions c ON c.id = k.id "
            "  JOIN sessions p ON p.id = c.parent_session_id "
            f" WHERE p.id IN (SELECT id FROM cand) AND {_CONTINUATION_EDGE_SQL}"
            ") SELECT id FROM kept",
            (payload,),
        ).fetchall()
    }
    if not kept:
        return list(candidate_ids)
    return [sid for sid in candidate_ids if sid not in kept]


def _select_matching_ids(conn, batch: list[str], sql_template: str, extra_params: tuple = ()) -> list[str]:
    """Run a chunked ``IN (...)`` re-verification query so lineages larger than SQLite's variable
    limit never abort a sweep."""
    matched: list[str] = []
    for chunk in _id_chunks(batch):
        rows = conn.execute(sql_template.format(ph=_placeholders(chunk)), (*chunk, *extra_params)).fetchall()
        matched.extend(row[0] for row in rows)
    return matched


@contextmanager
def _prune_progress(removed_ids: list[str]):
    """Record progress on the translated exception, not its SQLite cause."""
    try:
        yield
    except BaseException as exc:
        if removed_ids:
            exc.__dict__["committed_ids"] = tuple(SessionId(sid) for sid in removed_ids)
        raise


_GHOST_PREDICATE = (
    "source = 'tui' AND title IS NULL AND ended_at IS NOT NULL AND started_at < ? "
    f"AND {_not_pinned_sql('sessions')} "
    "AND NOT EXISTS (SELECT 1 FROM messages WHERE messages.session_id = sessions.id)"
)


def _id_chunks(ids, size: int = _SQL_IN_CHUNK):
    """Yield *ids* (any iterable) as lists of at most *size* elements."""
    ids = list(ids)
    for start in range(0, len(ids), size):
        yield ids[start:start + size]


def _placeholders(items) -> str:
    """``?,?,?`` for one bound parameter per element of *items* (a sequence or an int count)."""
    return ",".join("?" for _ in range(items if isinstance(items, int) else len(items)))


def _escape_like(text: str) -> str:
    """Escape LIKE wildcards (``%``, ``_``) so derived text matches literally; pair with ``ESCAPE '\\'``."""
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _like(value: str) -> str:
    return f"%{_escape_like(value.lower())}%"


def _cwd_prefix_filter(value: str) -> tuple[list[str], list]:
    clause, params = _cwd_prefix_clause(value)
    return [clause], list(params)


def _one(clause: str, conv=None):
    return lambda v: ([clause], [conv(v) if conv else v])


# Prune/archive filters in evaluation order: (kwarg, applies-when, builder -> (clauses, params)).
# ``applies-when``: "notnone" (numeric/time bounds; 0 is a real bound) or "truthy" ("" = unset).
_PRUNE_FILTERS = (
    # Orphan-swept rows age from the sweep, not old activity, or the next prune deletes them before recovery.
    ("last_active_before", "notnone", lambda v: (
        [_LAST_ACTIVE_SQL + " < ?",
         "(COALESCE(s.end_reason, '') != 'startup_orphan_reap' OR s.ended_at < ?)"],
        [v, v])),
    ("last_active_after", "notnone", _one(_LAST_ACTIVE_SQL + " >= ?")),
    ("started_before", "notnone", _one("s.started_at < ?")),
    ("started_after", "notnone", _one("s.started_at >= ?")),
    ("source", "truthy", _one("s.source = ?")),
    ("title_like", "truthy", _one("LOWER(COALESCE(s.title, '')) LIKE ? ESCAPE '\\'", _like)),
    ("end_reason", "truthy", _one("s.end_reason = ?")),
    ("cwd_prefix", "truthy", _cwd_prefix_filter),
    ("min_messages", "notnone", _one("s.message_count >= ?")),
    ("max_messages", "notnone", _one("s.message_count <= ?")),
    ("model_like", "truthy", _one("LOWER(COALESCE(s.model, '')) LIKE ? ESCAPE '\\'", _like)),
    ("provider", "truthy", _one("LOWER(COALESCE(s.billing_provider, '')) = ?", str.lower)),
    ("user_id", "truthy", _one("s.user_id = ?")),
    ("chat_id", "truthy", _one("s.chat_id = ?")),
    ("chat_type", "truthy", _one("s.chat_type = ?")),
    ("branch_like", "truthy", _one("LOWER(COALESCE(s.git_branch, '')) LIKE ? ESCAPE '\\'", _like)),
    ("min_tokens", "notnone", _one(_TOKENS_SQL + " >= ?")),
    ("max_tokens", "notnone", _one(_TOKENS_SQL + " <= ?")),
    ("min_tool_calls", "notnone", _one("COALESCE(s.tool_call_count, 0) >= ?")),
    ("max_tool_calls", "notnone", _one("COALESCE(s.tool_call_count, 0) <= ?")),
)



def _continued_ancestors_sql(candidates_where: str) -> str:
    """Compression ancestors of every row *candidates_where* (alias ``s``) does not select."""
    return ("WITH RECURSIVE kept(id) AS ("
            " SELECT p.id FROM sessions c JOIN sessions p ON p.id = c.parent_session_id"
            f" WHERE {_CONTINUATION_EDGE_SQL}"
            f" AND NOT EXISTS (SELECT 1 FROM sessions s WHERE s.id = c.id AND {candidates_where})"
            " UNION"
            " SELECT p.id FROM kept k JOIN sessions c ON c.id = k.id JOIN sessions p ON p.id = c.parent_session_id"
            f" WHERE {_CONTINUATION_EDGE_SQL}"
            ") SELECT id FROM kept")


_PRUNE_FILTER_NAMES = frozenset(name for name, _, _ in _PRUNE_FILTERS) | {"archived", "include_pinned", "lineage_tips_only"}


def _prune_filter_where(*, archived: Optional[bool] = None, include_pinned: bool = False,
                        lineage_tips_only: bool = False, include_open: bool = False,
                        **filters) -> tuple[str, list]:
    """Shared WHERE clause for bulk prune/archive selection (alias ``s``): ``_PRUNE_FILTERS``
    AND together, only ended sessions are ever candidates, ``archived`` is tri-state
    (None = both), ``*_like`` are case-insensitive substrings, the rest exact.
    ``lineage_tips_only`` (bulk archive) drops compression ancestors: they are archived with
    their tip, never on their own age, and the canonical Bot Chat (the idle sweep's exemption).
    ``include_open`` lifts the ended guard for reversible archive only, never for prune/delete."""
    unknown = set(filters) - _PRUNE_FILTER_NAMES
    if unknown:
        raise TypeError("SessionMaintenanceMixin._prune_filter_where() got an unexpected "
                        f"keyword argument {min(unknown)!r}")
    clauses = [] if include_open else ["s.ended_at IS NOT NULL"]
    if lineage_tips_only:
        clauses.append("COALESCE(s.end_reason, '') <> 'compression'")
        # Bulk archive is housekeeping, like the idle sweep: it never retires the canonical Bot Chat (archiving
        # releases its name). Only a per-chat Archive may. Matched by title alone: compression moves the title
        # onto a visible continuation tip.
        clauses.append("COALESCE(s.title, '') <> 'Bot Chat'")
    params: list = []
    for name, applies, build in _PRUNE_FILTERS:
        value = filters.get(name)
        if (value is not None) if applies == "notnone" else bool(value):
            new_clauses, new_params = build(value)
            clauses.extend(new_clauses)
            params.extend(new_params)
    if isinstance(archived, bool):
        clauses.append(f"s.archived = {int(archived)}")
    # Pinned is a durable "keep" flag: bulk prune/delete/archive exclude pinned rows unless opted in.
    if not include_pinned:
        clauses.append(_not_pinned_sql())
    return " AND ".join(clauses), params


def _prune_where(older_than_days, source, filters, *, whole_lineages: bool = False) -> tuple[str, list]:
    """Translate the legacy age window into the shared activity filter, then build WHERE.
    ``whole_lineages`` (prune) keeps a compression ancestor while any continuation after it
    is unmatched."""
    if (older_than_days is not None and filters.get("last_active_before") is None
            and filters.get("started_before") is None):
        if older_than_days < 0:
            raise ValueError(
                f"older_than_days must be >= 0, got {older_than_days!r}: a negative "
                "retention builds a future cutoff that matches every ended session.")
        filters["last_active_before"] = time.time() - (older_than_days * 86400)
    where, params = _prune_filter_where(source=source, **filters)
    if not whole_lineages:
        return where, params
    # A compressed-away segment ages with its conversation, not on its own: while any later
    # segment stays, deleting it would cut the start off a chat that is still in use.
    return f"{where} AND s.id NOT IN ({_continued_ancestors_sql(where)})", [*params, *params]


def _row_bytes_sql(holder) -> str:
    """Stored size of one ``messages`` row: the byte length of every text/blob column (read from
    the live schema, so a column added later is counted without touching this)."""
    cols = [r[1] for r in holder._read_all("PRAGMA table_info(messages)", [])
            if str(r[2]).upper() in {"TEXT", "BLOB", ""}]
    return " + ".join(f'COALESCE(LENGTH(CAST(m."{c}" AS BLOB)), 0)' for c in cols) or "0"


# The worktree reads wait at most this long on a busy store (less than the store's default read wait).
_WORKTREE_READ_BUSY_S = 2.0


def _inside_tree(worktree_path: str):
    """``inside(path) -> 0/1``: *path* is the tree or under it (native path identity: Windows is
    case-insensitive, either separator; the tree's own spelling and its resolved one)."""
    def key(value) -> str:
        return os.path.normcase(str(value)).replace("\\", "/").rstrip("/")

    roots = {key(Path(worktree_path)), key(Path(worktree_path).resolve())}

    def inside(cwd) -> int:
        return int(bool(cwd) and any(key(cwd) == r or key(cwd).startswith(r + "/") for r in roots))
    return inside


# Whether the tree still serves a session: the gateway's own records that it will still act in a session after its
# last viewer quits (an active /loop, /heartbeat or /goal row, status ``active`` when the field is absent) and a row
# no viewer close ended.
_SERVED_TREE_SQL = (
    "SELECT 1 FROM sessions s WHERE hermes_inside_tree(s.cwd) AND (s.ended_at IS NULL OR EXISTS ("
    "SELECT 1 FROM state_meta m WHERE m.key IN ('loop:'||s.id, 'heartbeat:'||s.id, 'goal:'||s.id) "
    "AND (json_valid(m.value)=0 OR COALESCE(json_extract(m.value,'$.status'),'active')='active'))) LIMIT 1")


def _delegate_sql(available: set[str], alias: str) -> str:
    """Whether ``alias``'s row is a delegate run (``source`` subagent, or a child carrying ``_delegate_from``); ``0``
    when the store has neither column. A missing row (a LEFT JOIN miss) is not one."""
    terms = ([f"coalesce({alias}.source, '') = 'subagent'"] if "source" in available else []) + (
        [f"({alias}.parent_session_id IS NOT NULL AND "
         f"{_sql_json_extract(f'{alias}.model_config', '$._delegate_from')} IS NOT NULL)"]
        if {"parent_session_id", "model_config"} <= available else [])
    return f"({' OR '.join(terms)})" if terms else "0"


def _change_partition_sql(available: set[str], include_subagents: bool) -> tuple[str, str, str, str]:
    """``(with, listed, watched, running)`` for ``session_change_digests``, over ``sessions s``.

    ``listed``: the human session lists' own cut (no internal source; no delegate run unless ``include_subagents``).
    ``watched``: a hidden delegate run whose chain starts at a listed row (a Desktop chat's subagent): no list shows
    it, but a window can watch its transcript. A delegate chain started by a worker (a one-shot, kanban or tool run)
    is internal like its root. ``with`` is the recursive chain walk they need (empty when there is none);
    ``running`` binds ``:running`` (a JSON array of ids)."""
    internal = ", ".join(_sql_literal(source) for source in INTERNAL_LISTING_SOURCES)
    internal_source = f"coalesce(s.source, '') IN ({internal})" if "source" in available else "0"
    delegate = _delegate_sql(available, "s")
    listed = f"NOT ({internal_source})" + ("" if include_subagents or delegate == "0" else f" AND NOT {delegate}")
    running = "s.id IN (SELECT value FROM json_each(:running))" if "id" in available else "0"
    if include_subagents or delegate == "0" or not {"id", "parent_session_id"} <= available:
        return "", listed, "0", running
    # Each delegate run's chain root: the first row up its parent links that is not a delegate run. UNION (not
    # UNION ALL) ends a corrupt cycle; a chain with no such root is watched (the safe side).
    with_sql = (
        "WITH RECURSIVE _delegate_root(id, root_source) AS ("
        f"SELECT s.id, coalesce(p.source, '') FROM sessions s LEFT JOIN sessions p ON p.id = s.parent_session_id "
        f"WHERE {delegate} AND NOT {_delegate_sql(available, 'p')} "
        "UNION SELECT s.id, r.root_source FROM sessions s JOIN _delegate_root r ON s.parent_session_id = r.id "
        f"WHERE {delegate}) ")
    watched = (f"NOT ({internal_source}) AND {delegate} AND s.id NOT IN "
               f"(SELECT id FROM _delegate_root WHERE id IS NOT NULL AND root_source IN ({internal}))")
    return with_sql, listed, watched, running


def _change_digest_columns(fields: tuple[str, ...], declared: Optional[dict[str, str]] = None,
                           ) -> tuple[list[str], list[str], list[str]]:
    """``(listed, counts, internal)`` cell expressions; NULL renders as char(0), apart from ''. REAL-declared
    columns render a real with 17 significant digits, as ``session_projection_digest`` (before SQLite 3.52 the
    text conversion keeps 15: a timestamp moved by microseconds would not move the digest)."""
    declared = declared or {}

    def cell(field: str) -> str:
        kind = declared.get(field, "")
        if "REAL" in kind or "FLOA" in kind or "DOUB" in kind:
            return (f"CASE typeof(s.{field}) WHEN 'real' THEN printf('%!.17g', s.{field}) WHEN 'null' THEN char(0) "
                    f"ELSE s.{field} END")
        return f"coalesce(s.{field}, char(0))"

    listed = [cell(field) for field in fields if field not in SESSION_COUNTER_FIELDS]
    if "message_count" in fields:
        listed.append("(coalesce(s.message_count, 0) > 0)")
    counts = [cell(field) for field in ("id", *SESSION_COUNTER_FIELDS) if field in fields]
    return listed, counts, [cell(field) for field in fields]


def _change_digest_plan(available: set[str], fields: tuple[str, ...], include_subagents: bool,
                        declared: Optional[dict[str, str]] = None):
    """``(with, digests)``: per ``SessionChangeDigests`` digest, its ``(where, cells)`` branches in order."""
    with_sql, listed, watched, running = _change_partition_sql(available, include_subagents)
    listed_cells, count_cells, all_cells = _change_digest_columns(fields, declared)
    return with_sql, (
        ((listed, listed_cells),),
        # ``running`` first where it can cut a partition short: it holds for a handful of rows at most.
        ((f"({listed}) AND NOT ({running})", count_cells), (watched, all_cells)),
        ((f"({running}) AND ({listed})", count_cells),),
        ((f"NOT ({listed}) AND NOT ({watched})", all_cells),),
    )


_WATCHER_REVISION_TRIGGERS = (
    *SESSIONS_LIST_REVISION_TRIGGERS,
    "sessions_list_revision_model_config_update",
)


def sessions_list_revision_on_conn(conn: sqlite3.Connection) -> Optional[tuple[int, int]]:
    """Read ``(sessions_list_revision, schema_version)`` on an existing SQLite connection when all
    four watcher revision triggers (projected columns + ``model_config``) are installed on
    ``sessions``, else None."""
    own_snapshot = not conn.in_transaction
    if own_snapshot:
        conn.execute("BEGIN")
    try:
        if conn.execute(
            "SELECT 1 FROM sqlite_schema WHERE type='table' AND name='state_meta'"
        ).fetchone() is None:
            return None
        row = conn.execute(
            "SELECT COALESCE((SELECT value FROM state_meta WHERE key=?), '0') "
            "WHERE (SELECT COUNT(*) FROM sqlite_schema WHERE type='trigger' AND tbl_name='sessions' "
            "AND name IN (?, ?, ?, ?)) = ?",
            (SESSIONS_LIST_REVISION_KEY, *_WATCHER_REVISION_TRIGGERS, len(_WATCHER_REVISION_TRIGGERS)),
        ).fetchone()
        if row is None:
            return None
        cookie = conn.execute("PRAGMA main.schema_version").fetchone()[0]
        return int(row[0]), int(cookie)
    finally:
        if own_snapshot and conn.in_transaction:
            conn.rollback()


class _WatcherPathLock:
    """Weakref-able per-path mutex serializing SQLite ops & closes on one shared watcher ro conn."""

    __slots__ = ("__weakref__", "_lock")

    def __init__(self) -> None:
        self._lock = threading.Lock()

    def __enter__(self) -> _WatcherPathLock:
        self._lock.acquire()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._lock.release()


_watcher_conn_lock = threading.Lock()
_watcher_conn_gen = itertools.count(1)
# path_str -> per-path lock guarding BEGIN/execute/rollback/close on that path's shared ro conn.
# WeakValueDictionary reclaims lock entries automatically once no thread holds a reference.
_watcher_path_locks: weakref.WeakValueDictionary[str, _WatcherPathLock] = weakref.WeakValueDictionary()
# path_str -> (identity, conn_gen, tracked_sqlite_conn)
_watcher_ro_conns: dict[str, tuple[tuple[int, int], int, sqlite3.Connection]] = {}
# path_str -> (identity, (include_subagents, sorted_running_ids), visible_list_revision, full_scan_monotonic)
_watcher_last_full_vrev: dict[str, tuple[tuple[int, int], tuple[bool, tuple[str, ...]], tuple[int, int], float]] = {}


def _watcher_path_lock(db_path: Path | str) -> _WatcherPathLock:
    key = str(db_path)
    with _watcher_conn_lock:
        lock = _watcher_path_locks.get(key)
        if lock is None:
            lock = _WatcherPathLock()
            _watcher_path_locks[key] = lock
        return lock


# path_str -> (identity, has_sessions_table)
_watcher_has_sessions_table: dict[str, tuple[tuple[int, int], bool]] = {}


def _close_watcher_ro_conn_locked(key: str) -> None:
    """Close and evict *key*'s cached watcher connection. Caller MUST hold ``_watcher_path_lock(key)``."""
    with _watcher_conn_lock:
        entry = _watcher_ro_conns.pop(key, None)
        _watcher_last_full_vrev.pop(key, None)
        _watcher_has_sessions_table.pop(key, None)
    if entry is not None:
        try:
            entry[2].close()
        except Exception:
            pass


def close_watcher_ro_conn(db_path: Path | str) -> None:
    key = str(db_path)
    with _watcher_path_lock(key):
        _close_watcher_ro_conn_locked(key)


def _get_tracked_watcher_conn_locked(db_path: Path, identity: tuple[int, int]) -> tuple[int, sqlite3.Connection]:
    """Return ``(conn_gen, tracked_ro_conn)`` registered with ``sqlite_safe_read`` so
    ``has_live_connection(db_path)`` stays True and raw preopen header probes never cancel POSIX locks.
    Caller MUST hold ``_watcher_path_lock(db_path)``."""
    from urllib.parse import quote
    from hermes_cli.sqlite_safe_read import connect_tracked

    key = str(db_path)
    with _watcher_conn_lock:
        existing = _watcher_ro_conns.get(key)
        if existing is not None:
            if existing[0] == identity:
                return existing[1], existing[2]
            _watcher_ro_conns.pop(key, None)
            old_conn = existing[2]
        else:
            old_conn = None
    if old_conn is not None:
        try:
            old_conn.close()
        except Exception:
            pass
    uri = f"file:{quote(key, safe='/:')}?mode=ro"
    conn = connect_tracked(
        uri, tracking_path=db_path, uri=True, timeout=0.05, check_same_thread=False,
    )
    try:
        conn.execute("PRAGMA query_only = ON")
        conn.execute("PRAGMA busy_timeout = 50")
    except Exception:
        try:
            conn.close()
        except Exception:
            pass
        raise
    gen = next(_watcher_conn_gen)
    with _watcher_conn_lock:
        _watcher_ro_conns[key] = (identity, gen, conn)
    return gen, conn


def _get_tracked_watcher_conn(db_path: Path, identity: tuple[int, int]) -> tuple[int, sqlite3.Connection]:
    with _watcher_path_lock(db_path):
        return _get_tracked_watcher_conn_locked(db_path, identity)


def watcher_probe_data_version(db_path: Path, identity: tuple[int, int]) -> Optional[tuple[int, int]]:
    """Read ``(conn_gen, PRAGMA data_version)`` on the tracked read-only connection (~0.06 ms).
    Pairing with ``conn_gen`` guarantees a reopened connection's version never matches a prior one."""
    key = str(db_path)
    with _watcher_path_lock(key):
        try:
            gen, conn = _get_tracked_watcher_conn_locked(db_path, identity)
            try:
                row = conn.execute("PRAGMA data_version").fetchone()
                return (gen, int(row[0])) if row is not None else None
            finally:
                if conn.in_transaction:
                    conn.rollback()
        except Exception:
            _close_watcher_ro_conn_locked(key)
            return None


def watcher_room_change_rows(
    db_path: Path,
    identity: tuple[int, int],
    *,
    statuses: Optional[Sequence[str]] = None,
) -> Optional[dict]:
    """Read hosted-room change rows on the shared tracked read-only watcher connection
    (zero per-tick ``open_persistence_reader`` open/pragma/close churn). Fast-paths empty
    ``hosted_rooms`` tables in ~0.06 ms / ~100 B instead of ~80 ms / ~4 MB while preserving
    exact schema-readiness and empty-``statuses`` semantics."""
    from persistence.gateway.hosted_rooms import RoomChangeRows, SHOWN_TASK_STATUSES

    eff_statuses = SHOWN_TASK_STATUSES if statuses is None else tuple(statuses)
    key = str(db_path)
    with _watcher_path_lock(key):
        try:
            _gen, conn = _get_tracked_watcher_conn_locked(db_path, identity)
            conn.execute("BEGIN")
            try:
                tables = {
                    row[0]
                    for row in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table' "
                        "AND name IN ('hosted_rooms', 'hosted_room_driver_tasks', 'hosted_room_events')"
                    )
                }
                if "hosted_rooms" not in tables:
                    return {}
                # A rooms table that is present must be on the current schema (cursor index present);
                # otherwise fall back to the canonical reader for schema-readiness handling.
                if "hosted_room_events" not in tables:
                    return None
                has_events_idx = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='index' "
                    "AND tbl_name='hosted_room_events' AND name='idx_hosted_room_events_cursor'"
                ).fetchone()
                if not has_events_idx:
                    return None
                rooms = conn.execute(
                    "SELECT room_id, next_seq, revision FROM hosted_rooms WHERE disbanded_at IS NULL"
                ).fetchall()
                if not rooms:
                    return {}
                if "hosted_room_driver_tasks" not in tables or not eff_statuses:
                    return {room_id: RoomChangeRows(next_seq, revision, ()) for room_id, next_seq, revision in rooms}
                query = (
                    f"SELECT task_id, status, execution_generation, cancel_generation "
                    f"FROM hosted_room_driver_tasks WHERE room_id=? AND status IN ({','.join('?' * len(eff_statuses))})"
                )
                return {
                    room_id: RoomChangeRows(
                        next_seq,
                        revision,
                        tuple(sorted(tuple(row) for row in conn.execute(query, (room_id, *eff_statuses)))),
                    )
                    for room_id, next_seq, revision in rooms
                }
            finally:
                if conn.in_transaction:
                    conn.rollback()
        except Exception:
            _close_watcher_ro_conn_locked(key)
            raise


_EMPTY_DIGEST = hashlib.blake2b(b"", digest_size=16).digest()


def watcher_running_counts_digest(
    db_path: Path,
    identity: tuple[int, int],
    *,
    include_subagents: bool = False,
    running_ids: Sequence[str] = (),
) -> Optional[bytes]:
    """Compute ONLY ``SessionChangeDigests.running_counts`` via primary-key lookup on the
    tracked watcher RO connection, ordered by ``s.rowid`` so it matches ``session_change_digests_on_conn``
    byte-for-byte for any number of active sessions."""
    sorted_ids = tuple(sorted(str(sid) for sid in running_ids))
    key = str(db_path)
    if not sorted_ids:
        with _watcher_conn_lock:
            has_tbl = _watcher_has_sessions_table.get(key)
        if has_tbl is not None and has_tbl[0] == identity:
            return _EMPTY_DIGEST if has_tbl[1] else None
    with _watcher_path_lock(key):
        try:
            _gen, conn = _get_tracked_watcher_conn_locked(db_path, identity)
            conn.execute("BEGIN")
            try:
                declared = {row[1]: str(row[2] or "").upper() for row in conn.execute("PRAGMA table_info(sessions)")}
                available = set(declared)
                fields = tuple(field for field in SESSION_PROJECTION_FIELDS if field in available)
                valid_table = bool(fields) and "id" in available
                with _watcher_conn_lock:
                    _watcher_has_sessions_table[key] = (identity, valid_table)
                if not valid_table:
                    return None
                if not sorted_ids:
                    return _EMPTY_DIGEST
                _with_sql, listed, _watched, _running = _change_partition_sql(available, include_subagents)
                _listed_cells, count_cells, _all_cells = _change_digest_columns(fields, declared)
                params = {"running": json.dumps(list(sorted_ids))}
                if sqlite3.sqlite_version_info >= _CONCAT_WS_SQLITE:
                    # Order by s.rowid to match session_change_digests_on_conn's full-table scan order.
                    cell_expr = f"concat_ws(char(31), {', '.join(count_cells)})"
                    row = conn.execute(
                        "SELECT CAST(group_concat(cell, char(30)) AS BLOB) FROM ("
                        f"SELECT CASE WHEN ({listed}) THEN {cell_expr} END AS cell "
                        "FROM sessions s WHERE s.id IN (SELECT value FROM json_each(:running)) "
                        "ORDER BY s.rowid)",
                        params,
                    ).fetchone()
                    return hashlib.blake2b((row[0] if row else None) or b"", digest_size=16).digest()
                select = ", ".join(count_cells)
                hasher = hashlib.blake2b(digest_size=16)
                for row in conn.execute(
                    f"SELECT {select} FROM sessions s WHERE s.id IN (SELECT value FROM json_each(:running)) "
                    f"AND ({listed}) ORDER BY s.rowid",
                    params,
                ):
                    hasher.update(repr(tuple(row)).encode("utf-8", "backslashreplace"))
                    hasher.update(b"\0")
                return hasher.digest()
            finally:
                if conn.in_transaction:
                    conn.rollback()
        except Exception:
            _close_watcher_ro_conn_locked(key)
            raise


def watcher_session_change_digests(
    db_path: Path,
    identity: tuple[int, int],
    *,
    include_subagents: bool = False,
    running_ids: Sequence[str] = (),
    cached_rev_cookie: Optional[tuple[int, int]] = None,
    cached_digests: Optional[SessionChangeDigests] = None,
    internal_churn_cooldown_s: float = 0.0,
    now_monotonic: Optional[float] = None,
) -> tuple[Optional[SessionChangeDigests], Optional[tuple[int, int]], Optional[tuple[int, int]]]:
    """Single-snapshot watcher read: inside ONE ``BEGIN`` read transaction, reads
    ``(conn_gen, data_version)`` and ``sessions_list_revision`` BEFORE running
    ``session_change_digests_on_conn``, eliminating both cross-commit version races and
    reopen overhead. Returns ``(digests, (conn_gen, data_version), rev_cookie)``.

    When ``internal_churn_cooldown_s > 0`` and ``sessions_list_revision`` moved ONLY because
    of internal worker writes (``visible_list_revision`` unchanged within the cooldown window),
    reuses ``cached_digests`` without scanning the whole ``sessions`` table, while still
    reacting immediately (<1 s) to any human-visible session change."""
    from persistence.sqlite.conversation._store.list_revision import visible_list_revision

    key = str(db_path)
    salt_key = (bool(include_subagents), tuple(sorted(str(sid) for sid in running_ids)))
    now = time.monotonic() if now_monotonic is None else float(now_monotonic)
    with _watcher_path_lock(key):
        try:
            gen, conn = _get_tracked_watcher_conn_locked(db_path, identity)
            conn.execute("BEGIN")
            try:
                dv_row = conn.execute("PRAGMA data_version").fetchone()
                dv_token = (gen, int(dv_row[0])) if dv_row is not None else None
                rev_cookie = sessions_list_revision_on_conn(conn)
                if (
                    rev_cookie is not None
                    and cached_rev_cookie is not None
                    and rev_cookie == cached_rev_cookie
                    and cached_digests is not None
                ):
                    return cached_digests, dv_token, rev_cookie
                if (
                    internal_churn_cooldown_s > 0.0
                    and not include_subagents
                    and cached_digests is not None
                ):
                    with _watcher_conn_lock:
                        prev_vrev = _watcher_last_full_vrev.get(key)
                    if (
                        prev_vrev is not None
                        and prev_vrev[0] == identity
                        and prev_vrev[1] == salt_key
                        and 0.0 <= (now - prev_vrev[3]) < internal_churn_cooldown_s
                    ):
                        vrev_now = visible_list_revision(conn)
                        if vrev_now is not None and vrev_now == prev_vrev[2]:
                            # Return dv_token=None so the caller marks this pass deferred/racy and
                            # does NOT freeze file_sig/data_version on stale digests: trailing-edge
                            # internal/cron/watched-subagent changes will be scanned once cooldown ends.
                            return cached_digests, None, cached_rev_cookie
                digests = session_change_digests_on_conn(
                    conn, include_subagents=include_subagents, running_ids=running_ids,
                )
                if digests is not None and not include_subagents:
                    vrev_full = visible_list_revision(conn)
                    with _watcher_conn_lock:
                        if vrev_full is not None:
                            _watcher_last_full_vrev[key] = (identity, salt_key, vrev_full, now)
                        else:
                            _watcher_last_full_vrev.pop(key, None)
                return digests, dv_token, rev_cookie
            finally:
                if conn.in_transaction:
                    conn.rollback()
        except Exception:
            _close_watcher_ro_conn_locked(key)
            raise


def session_change_digests_on_conn(
    conn: sqlite3.Connection,
    *,
    include_subagents: bool = False,
    running_ids: Sequence[str] = (),
) -> Optional[SessionChangeDigests]:
    """Compute :class:`SessionChangeDigests` directly on an existing read-only connection."""
    declared = {row[1]: str(row[2] or "").upper() for row in conn.execute("PRAGMA table_info(sessions)")}
    available = set(declared)
    fields = tuple(field for field in SESSION_PROJECTION_FIELDS if field in available)
    if not fields:
        return None
    with_sql, plan = _change_digest_plan(available, fields, include_subagents, declared)
    params = {"running": json.dumps(sorted(str(sid) for sid in running_ids))}
    if sqlite3.sqlite_version_info >= _CONCAT_WS_SQLITE:
        aggregates = ", ".join(
            "CAST(group_concat(CASE " + " ".join(
                f"WHEN {where} THEN concat_ws(char(31), {', '.join(cells)})" for where, cells in branches)
            + " END, char(30)) AS BLOB)" for branches in plan)
        rendered = conn.execute(f"{with_sql}SELECT {aggregates} FROM sessions s", params).fetchone()
        digests = [hashlib.blake2b(blob or b"", digest_size=16).digest() for blob in rendered]
    else:
        flags = ", ".join(
            "CASE " + " ".join(f"WHEN {where} THEN {index}" for index, (where, _cells) in enumerate(branches, 1))
            + " ELSE 0 END" for branches in plan)
        select = ", ".join(cell for branches in plan for _where, cells in branches for cell in cells)
        hashers = [hashlib.blake2b(digest_size=16) for _ in plan]
        for row in conn.execute(f"{with_sql}SELECT {flags}, {select} FROM sessions s", params):
            offset = len(plan)
            for index, branches in enumerate(plan):
                for branch, (_where, cells) in enumerate(branches, 1):
                    if row[index] == branch:
                        hashers[index].update(
                            repr(tuple(row[offset:offset + len(cells)])).encode("utf-8", "backslashreplace"))
                        hashers[index].update(b"\0")
                    offset += len(cells)
        digests = [hasher.digest() for hasher in hashers]
    return SessionChangeDigests(fields, *digests)


class SQLiteSessionMaintenance(SessionPortability):
    """Maintenance verbs on the bound profile's ``state.db``."""

    def __init__(self, store: SQLiteStore) -> None:
        self._store = store

    # ── prune and sweeps ──────────────────────────────────────────────────

    def prune_sessions(self, older_than_days: Optional[float] = 90, source: Optional[str] = None, *,
                       criteria: PruneCriteria = PruneCriteria(), exclude_active_write_guards: bool = False,
                       media_root: str) -> PruneResult:
        filters = asdict(criteria)
        if filters.get("include_open"):
            # Deletion is not reversible, so the ended-session guard is structural here: the
            # archive-only escape hatch must never reach the delete path.
            raise ValueError("prune_sessions() never deletes open sessions: include_open is archive-only")
        where, where_params = _prune_where(older_than_days, source, filters, whole_lineages=True)
        removed_ids: list[str] = []
        incomplete = False
        with _prune_progress(removed_ids):
            with translated():
                holder = self._store.holder()
                # Phase 1: scan candidates and lineage map on a pooled read connection (no writer mutex).
                with holder._read_ctx() as rconn:
                    rows = rconn.execute(f"SELECT s.id FROM sessions s WHERE {where}", where_params).fetchall()
                    candidate_ids = sorted({row["id"] for row in rows})
                    parents = _continuation_parents(rconn, candidate_ids)
                    conversations = _local_conversations(rconn)[0] if candidate_ids else {}
                batches = _group_lineage_batches(candidate_ids, conversations, parents=parents)
                # Phase 2: commit each batch in its own short write transaction so concurrent writers
                # (turn-lease refreshes, heartbeats, active turns) interleave between batches.
                try:
                    for batch in batches:
                        def _do_batch(conn, _batch=batch):
                            # Re-verify the prune predicate inside the write transaction so a session
                            # pinned, reopened, or updated since the read scan is never deleted.
                            ids = set(_select_matching_ids(
                                conn, _batch,
                                f"SELECT s.id FROM sessions s WHERE s.id IN ({{ph}}) AND ({where})",
                                tuple(where_params),
                            ))
                            if exclude_active_write_guards:
                                ids -= _guarded_ids(holder, conn, ids)
                            if not ids:
                                return []
                            retired = retire_prunable(
                                conn, sorted(ids), media_root=media_root,
                                filter_quiet=_drop_parents_with_surviving_continuations,
                            )
                            if not retired:
                                return []
                            for chunk in _id_chunks(retired):
                                ph = _placeholders(chunk)
                                conn.execute(f"UPDATE sessions SET parent_session_id = NULL WHERE parent_session_id IN ({ph})", chunk)
                                conn.execute(f"DELETE FROM messages WHERE session_id IN ({ph})", chunk)
                                conn.execute(f"DELETE FROM sessions WHERE id IN ({ph})", chunk)
                            return retired
                        removed_ids.extend(holder._execute_write(_do_batch))
                except sqlite3.OperationalError as exc:
                    if not removed_ids or not is_sqlite_lock_error(exc):
                        raise
                    incomplete = True
                    logger.warning("prune_sessions stopped early after %d committed deletes due to lock contention", len(removed_ids))
                # Phase 3: reclaim expired tombstones and any newly unreferenced system prompts.
                def _do_cleanup(conn):
                    prune_retired_tombstones(conn)
                    # A previous pass may have committed its last delete but not this cleanup.
                    _delete_unreferenced_system_prompts(conn)
                try:
                    holder._execute_write(_do_cleanup)
                except sqlite3.OperationalError as exc:
                    if not removed_ids or not is_sqlite_lock_error(exc):
                        raise
                    incomplete = True
                    logger.warning("prune_sessions deferred post-delete cleanup after %d committed deletes", len(removed_ids))
        return PruneResult(count=len(removed_ids), deleted_ids=tuple(SessionId(sid) for sid in removed_ids),
                           incomplete=incomplete)

    def prune_stale_state_meta(
        self, *, max_age_s: float = 86400.0, keep_recent_per_session: int = 5, batch_size: int = 200,
    ) -> int:
        from ._retirement import apply_stale_state_meta_batch, collect_stale_state_meta_candidates
        from ..workers._runtime_workers import prune_terminal_worker_receipts

        holder = self._store.holder()
        scan_now = time.time()
        with translated():
            # Phase 1: scan candidates under a read-only transaction (never blocks concurrent writers).
            with holder._read_ctx() as conn:
                del_adm, cmp_adm, cmp_lp, del_lp = collect_stale_state_meta_candidates(
                    conn, max_age_s=max_age_s, keep_recent_per_session=keep_recent_per_session, now=scan_now,
                )
            delete_keys = del_adm + del_lp
            # Phase 2: apply in bounded batches so concurrent turns never wait behind a large sweep.
            step = max(1, int(batch_size))
            total = 0
            for i in range(0, len(delete_keys), step):
                chunk = delete_keys[i:i + step]
                total += int(holder._execute_write(
                    lambda conn, c=chunk: apply_stale_state_meta_batch(
                        conn, delete_keys=c, max_age_s=max_age_s, now=scan_now,
                    )
                ) or 0)
            for i in range(0, len(cmp_adm), step):
                chunk = cmp_adm[i:i + step]
                total += int(holder._execute_write(
                    lambda conn, c=chunk: apply_stale_state_meta_batch(
                        conn, compact_adm_ids=c, max_age_s=max_age_s,
                        keep_recent_per_session=keep_recent_per_session, now=scan_now,
                    )
                ) or 0)
            for i in range(0, len(cmp_lp), step):
                chunk = cmp_lp[i:i + step]
                total += int(holder._execute_write(
                    lambda conn, c=chunk: apply_stale_state_meta_batch(
                        conn, compact_lp_keys=c, max_age_s=max_age_s, now=scan_now,
                    )
                ) or 0)
            # Phase 3: prune terminal worker_receipts older than max_age_s in bounded chunks.
            while True:
                pruned = int(holder._execute_write(
                    lambda conn: prune_terminal_worker_receipts(
                        conn, max_age_s=max_age_s, now=scan_now, limit=step,
                    )
                ) or 0)
                total += pruned
                if pruned < step:
                    break
            return total

    def prune_empty_ghost_sessions(self, *, media_root: str) -> tuple[SessionId, ...]:
        cutoff = time.time() - 86400
        removed_ids: list[str] = []
        with _prune_progress(removed_ids), translated():
            holder = self._store.holder()
            with holder._read_ctx() as rconn:
                candidate_ids = [r[0] for r in rconn.execute(
                    f"SELECT id FROM sessions WHERE {_GHOST_PREDICATE}", (cutoff,)
                ).fetchall()]
                parents = _continuation_parents(rconn, candidate_ids)
                conversations = _local_conversations(rconn)[0] if candidate_ids else {}
            try:
                for batch in _group_lineage_batches(candidate_ids, conversations, parents=parents):
                    def _do_batch(conn, _batch=batch):
                        still_empty = _select_matching_ids(
                            conn, _batch,
                            f"SELECT id FROM sessions WHERE id IN ({{ph}}) AND {_GHOST_PREDICATE}",
                            (cutoff,),
                        )
                        if not still_empty:
                            return []
                        retired = retire_prunable(
                            conn, still_empty, media_root=media_root,
                            filter_quiet=_drop_parents_with_surviving_continuations,
                        )
                        if not retired:
                            return []
                        for chunk in _id_chunks(retired):
                            cph = _placeholders(chunk)
                            conn.execute(f"UPDATE sessions SET parent_session_id = NULL WHERE parent_session_id IN ({cph})", chunk)
                            conn.execute(f"DELETE FROM sessions WHERE id IN ({cph})", chunk)
                        return retired
                    removed_ids.extend(holder._execute_write(_do_batch))
            except sqlite3.OperationalError as exc:
                if not removed_ids or not is_sqlite_lock_error(exc):
                    raise
                logger.warning("prune_empty_ghost_sessions stopped early after %d committed deletes", len(removed_ids))
            if removed_ids:
                try:
                    holder._execute_write(_delete_unreferenced_system_prompts)
                except sqlite3.OperationalError as exc:
                    if not is_sqlite_lock_error(exc):
                        raise
                    logger.warning("prune_empty_ghost_sessions deferred prompt cleanup after %d deletes", len(removed_ids))
        return tuple(SessionId(sid) for sid in removed_ids)

    def prune_stale_open_empty_sessions(self, *, media_root: str) -> tuple[SessionId, ...]:
        cutoff = time.time() - STALE_OPEN_EMPTY_MIN_AGE.total_seconds()
        srcs = STALE_OPEN_EMPTY_SOURCES
        removed_ids: list[str] = []
        with _prune_progress(removed_ids), translated():
            holder = self._store.holder()
            stale_predicate = (
                f"ended_at IS NULL AND {_not_pinned_sql('sessions')} AND title IS NULL "
                f"AND source IN ({_placeholders(srcs)}) AND started_at < ? "
                f"AND {_sql_session_last_active('sessions')} < ? "
                "AND NOT EXISTS (SELECT 1 FROM messages WHERE messages.session_id = sessions.id)"
            )
            stale_params = (*srcs, cutoff, cutoff)
            with holder._read_ctx() as rconn:
                candidate_ids = [r[0] for r in rconn.execute(
                    f"SELECT id FROM sessions WHERE {stale_predicate}", stale_params
                ).fetchall()]
                parents = _continuation_parents(rconn, candidate_ids)
                conversations = _local_conversations(rconn)[0] if candidate_ids else {}
            try:
                for batch in _group_lineage_batches(candidate_ids, conversations, parents=parents):
                    def _do_batch(conn, _batch=batch):
                        still_stale = _select_matching_ids(
                            conn, _batch,
                            f"SELECT id FROM sessions WHERE id IN ({{ph}}) AND {stale_predicate}",
                            stale_params,
                        )
                        if not still_stale:
                            return []
                        # A live turn lease or compression lock means a process is acting in the row right
                        # now; retire_prunable then skips any row whose ledger holds work (one busy row
                        # cannot abort the sweep) and fences reset/compression conversations whole.
                        ids = [sid for sid in still_stale if not _write_guards_reject(holder, conn, sid)]
                        retired = retire_prunable(conn, ids, media_root=media_root)
                        if not retired:
                            return []
                        for chunk in _id_chunks(retired):
                            cph = _placeholders(chunk)
                            conn.execute(f"UPDATE sessions SET parent_session_id = NULL WHERE parent_session_id IN ({cph})", chunk)
                            conn.execute(f"DELETE FROM sessions WHERE id IN ({cph})", chunk)
                        return retired
                    removed_ids.extend(holder._execute_write(_do_batch))
            except sqlite3.OperationalError as exc:
                if not removed_ids or not is_sqlite_lock_error(exc):
                    raise
                logger.warning("prune_stale_open_empty_sessions stopped early after %d committed deletes", len(removed_ids))
            if removed_ids:
                try:
                    holder._execute_write(_delete_unreferenced_system_prompts)
                except sqlite3.OperationalError as exc:
                    if not is_sqlite_lock_error(exc):
                        raise
                    logger.warning("prune_stale_open_empty_sessions deferred prompt cleanup after %d deletes", len(removed_ids))
        return tuple(SessionId(sid) for sid in removed_ids)

    def sweep_orphaned_sessions(
        self, *, max_idle_seconds: float, sources: tuple[str, ...] = ("tui", "desktop", "subagent"),
        exclude_ids: tuple[str, ...] = (), exclude_pinned: bool = False,
        heartbeat_staleness_seconds: Optional[float] = None,
        heartbeat_ownership_grace_seconds: Optional[float] = None, respect_gateway_heartbeats: bool = True,
    ) -> tuple[SessionId, ...]:
        srcs = tuple(s for s in sources if s)
        if max_idle_seconds <= 0 or not srcs:
            return ()
        hb_staleness, hb_grace = heartbeat_staleness_seconds, heartbeat_ownership_grace_seconds
        if not (hb_staleness and hb_staleness > 0):
            hb_staleness = max_idle_seconds * 2
        if not (hb_grace is not None and hb_grace >= 0):
            hb_grace = hb_staleness
        cutoff = (now := time.time()) - max_idle_seconds
        pin_scope = f" AND {_not_pinned_sql('sessions')}" if exclude_pinned else ""
        orphan_predicate = f"started_at < ? AND {_sql_session_last_active('sessions')} < ?"
        heartbeat_params: tuple[float, ...] = ()
        if respect_gateway_heartbeats:
            orphan_predicate += (" AND NOT EXISTS (SELECT 1 FROM gateway_heartbeats h WHERE"
                                 " h.last_heartbeat >= ? AND h.started_at <= sessions.started_at + ?)")
            heartbeat_params = (now - hb_staleness, hb_grace)
        scope_sql = f" AND source IN ({_placeholders(srcs)}){pin_scope} AND {orphan_predicate}"
        scope_params = (*srcs, cutoff, cutoff, *heartbeat_params)
        def _do(conn):
            rows = conn.execute(f"SELECT id FROM sessions WHERE ended_at IS NULL{scope_sql}",
                                scope_params).fetchall()
            excluded = {str(x) for x in exclude_ids if x}
            victims = [sid for sid in (str(row["id"]) for row in rows)
                       if sid not in excluded and not _write_guards_reject(holder, conn, sid)]
            if not victims:
                return []
            # Re-apply every predicate under the write lock.
            conn.execute(
                f"UPDATE sessions SET ended_at = ?, end_reason = 'startup_orphan_reap'"
                f" WHERE id IN ({_placeholders(victims)}) AND ended_at IS NULL{scope_sql}",
                (time.time(), *victims, *scope_params))
            return victims
        with translated():
            holder = self._store.holder()
            return tuple(SessionId(sid) for sid in holder._execute_write(_do) or [])

    def compact_settled_results(self) -> int:
        with translated():
            holder = self._store.holder()
            with holder._read_ctx() as conn:
                if not settled_results_due(conn):
                    return 0
            return holder._execute_write(compact_settled_results)

    # ── selection reads and the idle archive ──────────────────────────────

    def list_prune_candidates(self, older_than_days: Optional[float] = None, source: Optional[str] = None, *,
                              criteria: PruneCriteria = PruneCriteria(), whole_lineages: bool = False,
                              ) -> tuple[PruneCandidate, ...]:
        where, params = _prune_where(older_than_days, source, asdict(criteria), whole_lineages=whole_lineages)
        with translated():
            rows = self._store.holder()._read_all(
                f"""SELECT s.id, s.source, s.title, s.model, s.started_at,
                           {_LAST_ACTIVE_SQL} AS last_active,
                           s.ended_at, s.message_count, s.archived
                    FROM sessions s WHERE {where}
                    ORDER BY last_active ASC, s.started_at ASC""", params)
        return tuple(PruneCandidate(
            session_id=SessionId(row["id"]), source=row["source"], title=row["title"], model=row["model"],
            started_at=row["started_at"], last_active=row["last_active"], ended_at=row["ended_at"],
            message_count=row["message_count"], archived=row["archived"]) for row in rows)

    def count_prune_matches(self, older_than_days: Optional[float] = None, source: Optional[str] = None, *,
                            criteria: PruneCriteria = PruneCriteria(), pinned_only: bool = False) -> int:
        filters = asdict(criteria)
        if pinned_only:
            filters["include_pinned"] = True
        where, params = _prune_where(older_than_days, source, filters)
        if pinned_only:
            where += " AND COALESCE(s.pinned, 0) = 1"
        with translated():
            row = self._store.holder()._read_one(f"SELECT COUNT(*) FROM sessions s WHERE {where}", params)
            return int(row[0]) if row is not None else 0

    def count_open_prune_matches(self, older_than_days: Optional[float] = None, source: Optional[str] = None, *,
                                 criteria: PruneCriteria = PruneCriteria()) -> int:
        filters = asdict(criteria)
        if filters.get("include_open"):
            return 0
        where, params = _prune_where(older_than_days, source, filters)
        ended_guard = "s.ended_at IS NOT NULL"
        if not where.startswith(ended_guard):
            raise RuntimeError("prune filter lost its ended-session safety guard")
        open_where = f"s.ended_at IS NULL{where[len(ended_guard):]}"
        with translated():
            row = self._store.holder()._read_one(f"SELECT COUNT(*) FROM sessions s WHERE {open_where}", params)
            return int(row[0]) if row is not None else 0

    def prune_reclaim_estimate(self, older_than_days: Optional[float], source: Optional[str] = None, *,
                               criteria: PruneCriteria = PruneCriteria(), whole_lineages: bool = True,
                               measure_total_bytes: bool = True) -> PruneReclaimEstimate:
        where, params = _prune_where(older_than_days, source, asdict(criteria), whole_lineages=whole_lineages)
        prunable_bytes, total_bytes = 0, None
        with translated():
            holder = self._store.holder()
            prunable, total = tuple(holder._read_one(
                f"SELECT (SELECT COUNT(*) FROM sessions s WHERE {where}), (SELECT COUNT(*) FROM sessions)",
                params) or (0, 0))
            if prunable:
                # Weight by stored bytes, not message_count: old messages are far smaller than recent
                # ones, and message_count skips the soft-archived rows a prune also deletes.
                row_bytes = _row_bytes_sql(holder)
                prunable_bytes = (holder._read_one(
                    f"SELECT COALESCE(SUM({row_bytes}), 0) FROM messages m WHERE m.session_id IN "
                    f"(SELECT s.id FROM sessions s WHERE {where})", params) or (0,))[0]
                if measure_total_bytes:
                    total_bytes = (holder._read_one(
                        f"SELECT COALESCE(SUM({row_bytes}), 0) FROM messages m", []) or (0,))[0]
        return PruneReclaimEstimate(prunable=int(prunable), total=int(total), prunable_bytes=int(prunable_bytes),
                                    total_bytes=None if total_bytes is None else int(total_bytes))

    def list_idle_archive_candidates(self, idle_days: float, *, exclude_pinned: bool = True) -> tuple[SessionId, ...]:
        if idle_days is None or idle_days < 0:
            return ()
        cutoff = time.time() - float(idle_days) * 86400.0
        pin_clause = f"AND {_not_pinned_sql()}" if exclude_pinned else ""
        with translated():
            rows = self._store.holder()._read_all(
                f"""
                SELECT s.id FROM sessions s
                WHERE s.archived = 0
                  AND COALESCE(s.end_reason, '') <> 'compression'
                  {pin_clause}
                  AND NOT (COALESCE(s.hidden, 0) <> 0 AND COALESCE(s.title, '') = ?)
                  AND {_LAST_ACTIVE_SQL} < ?
                ORDER BY s.started_at ASC
                """, (CANONICAL_BOT_CHAT_TITLE, cutoff))
        return tuple(SessionId(row[0]) for row in rows)

    def auto_archive_lineage(self, session_id: SessionId) -> bool:
        # A row already archived keeps its provenance, so a deliberately archived ancestor is never relabelled
        # as sweep-owned (SQLite evaluates every SET expression against the pre-update row).
        with translated():
            holder = self._store.holder()
            return bool(holder._execute_write(
                lambda conn: _set_lineage_column_in_transaction(
                    holder, conn, "archived", session_id, 1,
                    extra_set_sql=", auto_archived = CASE WHEN archived = 0 THEN 1 ELSE auto_archived END")
            ))

    # ── backend heartbeats ────────────────────────────────────────────────

    def register_backend_heartbeat(self, *, backend_id: str, pid: int, started_at: float,
                                   last_heartbeat: Optional[float] = None, profile: str = "", host: str = "") -> None:
        if not backend_id:
            return
        ts = time.time() if last_heartbeat is None else float(last_heartbeat)
        with translated():
            self._store.holder()._write_sql(
                "INSERT INTO gateway_heartbeats (backend_id, pid, started_at, last_heartbeat, profile, host)"
                " VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(backend_id) DO UPDATE SET pid = excluded.pid,"
                " started_at = excluded.started_at, last_heartbeat = excluded.last_heartbeat,"
                " profile = excluded.profile, host = excluded.host",
                (str(backend_id), int(pid), float(started_at), ts, str(profile), str(host)))

    def clear_backend_heartbeat(self, backend_id: str) -> bool:
        if not backend_id:
            return False
        with translated():
            return self._store.holder()._write_rowcount(
                "DELETE FROM gateway_heartbeats WHERE backend_id = ?", (str(backend_id),)) > 0

    # ── read-only probes ──────────────────────────────────────────────────

    def assert_export_safe(self, session_id: SessionId, max_messages: int) -> int:
        if max_messages < 0:
            raise ValueError("max_messages must be non-negative")
        if max_messages == 0:
            return 0
        with translated():
            row = self._store.holder()._read_one(
                "SELECT COUNT(*) FROM (SELECT 1 FROM messages WHERE session_id = ? LIMIT ?)",
                (session_id, max_messages + 1),
            )
        message_count = int(row[0] if row else 0)
        if message_count > max_messages:
            raise ExportTooLarge(session_id, message_count, max_messages)
        return message_count

    def session_projection_revision(self, *, busy_timeout_s: float = 0.05) -> Optional[tuple[int, int]]:
        with translated(), self._store.holder()._read_ctx_with_timeout(busy_timeout_s) as conn:
            own_snapshot = not conn.in_transaction
            if own_snapshot:
                conn.execute("BEGIN")
            try:
                if conn.execute(
                    "SELECT 1 FROM sqlite_schema WHERE type='table' AND name='state_meta'"
                ).fetchone() is None:
                    return None
                row = conn.execute(
                    "SELECT COALESCE((SELECT value FROM state_meta WHERE key=?), '0') "
                    "WHERE (SELECT COUNT(*) FROM sqlite_schema WHERE type='trigger' AND tbl_name='sessions' "
                    "AND name IN (?, ?, ?)) = ?",
                    (SESSIONS_LIST_REVISION_KEY, *SESSIONS_LIST_REVISION_TRIGGERS, len(SESSIONS_LIST_REVISION_TRIGGERS)),
                ).fetchone()
                if row is None:
                    return None
                # SQLite backup() changes the destination cookie, even when the copied revision ties.
                # Read it in the same snapshot so a concurrent commit cannot mix generations.
                cookie = conn.execute("PRAGMA main.schema_version").fetchone()[0]
                return int(row[0]), int(cookie)
            finally:
                if own_snapshot and conn.in_transaction:
                    conn.rollback()

    def session_projection_digest(self, *, busy_timeout_s: float = 0.05) -> Optional[tuple[tuple[str, ...], bytes]]:
        with translated(), self._store.holder()._read_ctx_with_timeout(busy_timeout_s) as conn:
            declared = {row[1]: str(row[2] or "").upper() for row in conn.execute("PRAGMA table_info(sessions)")}
            available = set(declared)
            fields = tuple(field for field in SESSION_PROJECTION_FIELDS if field in available)
            if not fields:
                return None
            if sqlite3.sqlite_version_info >= _CONCAT_WS_SQLITE:
                # Every row's projected cells joined inside SQLite (the GIL is released while it works), then
                # hashed by hashlib (which releases it too for a large buffer). The change watcher runs this on
                # every commit to every served store; the Python walk below held the GIL for ~75-140 ms per
                # store and stalled every request meanwhile. NULL renders as char(0), apart from ''. Rows come
                # in table order: the digest is only ever compared with this store's previous one.
                # REAL columns render with 17 significant digits: before SQLite 3.52 the text conversion keeps
                # only 15, and a timestamp moved by microseconds would not move the digest.
                cells = ", ".join(
                    f"CASE typeof({field}) WHEN 'real' THEN printf('%!.17g', {field}) WHEN 'null' THEN char(0) "
                    f"ELSE {field} END"
                    if "REAL" in declared[field] or "FLOA" in declared[field] or "DOUB" in declared[field]
                    else f"coalesce({field}, char(0))"
                    for field in fields)
                rendered = conn.execute(
                    f"SELECT CAST(group_concat(concat_ws(char(31), {cells}), char(30)) AS BLOB) FROM sessions",
                ).fetchone()[0]
                return fields, hashlib.blake2b(rendered or b"", digest_size=16).digest()
            order = " ORDER BY id" if "id" in available else ""
            rows = conn.execute(f"SELECT {', '.join(fields)} FROM sessions{order}")
            digest = hashlib.blake2b(digest_size=16)
            for row in rows:
                digest.update(repr(tuple(row)).encode("utf-8", "backslashreplace"))
                digest.update(b"\0")
            return fields, digest.digest()

    def session_change_window(self, *, max_rows: int, named_ids: Collection[str] = (), since_revision: Optional[int] = None, max_outside: int, touched_only: bool = False, busy_timeout_s: float = 0.05) -> Optional[SessionChangeWindow]:
        if max_rows < 0 or max_outside < 0:
            raise ValueError("max_rows and max_outside must be non-negative")
        with translated(), self._store.holder()._read_ctx_with_timeout(busy_timeout_s) as conn:
            own_snapshot = not conn.in_transaction
            if own_snapshot:
                conn.execute("BEGIN")
            try:
                available = {row[1] for row in conn.execute("PRAGMA table_info(sessions)")}
                if "id" not in available:
                    return None
                fields = tuple(col for col in SESSION_PROJECTION_FIELDS if col in available)
                return _change_window(conn, fields, available, named_ids, since_revision, max_rows, max_outside, touched_only)
            finally:
                if own_snapshot and conn.in_transaction:
                    conn.rollback()

    def session_change_digests(
        self, *, include_subagents: bool = False, running_ids: Sequence[str] = (), busy_timeout_s: float = 0.05,
    ) -> Optional[SessionChangeDigests]:
        with translated(), self._store.holder()._read_ctx_with_timeout(busy_timeout_s) as conn:
            return session_change_digests_on_conn(
                conn, include_subagents=include_subagents, running_ids=running_ids,
            )

    def retained_tree_is_live(self, worktree_path: str, *, pending_only: bool = False) -> bool:
        inside = _inside_tree(worktree_path)
        with translated(), self._store.holder()._read_ctx_with_timeout(_WORKTREE_READ_BUSY_S) as conn:
            conn.create_function("hermes_inside_tree", 1, inside, deterministic=True)
            try:
                row = conn.execute(
                    "SELECT 1 FROM sessions s WHERE hermes_inside_tree(s.cwd) AND ("
                    + ("" if pending_only else "s.message_count>0 OR ")
                    + "EXISTS (SELECT 1 FROM session_admissions a WHERE a.target_session_id=s.id "
                    "AND a.status!='terminal')) LIMIT 1").fetchone()
            finally:
                conn.create_function("hermes_inside_tree", 1, None)
        return row is not None

    def tree_served_sessions(self, worktree_path: str) -> TreeServeFacts:
        with translated(), self._store.holder()._read_ctx_with_timeout(_WORKTREE_READ_BUSY_S) as conn:
            conn.create_function("hermes_inside_tree", 1, _inside_tree(worktree_path), deterministic=True)
            try:
                if conn.execute(_SERVED_TREE_SQL).fetchone():
                    return TreeServeFacts(served=True)
                chats = {row[0] for row in conn.execute(
                    "SELECT chat_id FROM sessions WHERE hermes_inside_tree(cwd) AND chat_id IS NOT NULL")}
            finally:
                conn.create_function("hermes_inside_tree", 1, None)
        return TreeServeFacts(served=False, chat_ids=frozenset(chats))


# Well under SQLite's bound-parameter limit, so any ``max_outside`` reads in whole queries.
_OUTSIDE_IDS_PER_QUERY = 500


def _journal_revision(conn: sqlite3.Connection) -> Optional[int]:
    """The list revision, when the store keeps the change journal and every trigger that bumps and journals it."""
    names = (SESSION_CHANGE_JOURNAL, *SESSIONS_LIST_REVISION_TRIGGERS)
    found = conn.execute(
        f"SELECT COUNT(*) FROM sqlite_schema WHERE name IN ({', '.join('?' * len(names))})", names,
    ).fetchone()[0]
    if found != len(names):  # an older build or an interrupted trigger replacement: bumps may go unjournaled
        return None
    row = conn.execute("SELECT CAST(value AS INTEGER) FROM state_meta WHERE key = ?", (SESSIONS_LIST_REVISION_KEY,)).fetchone()
    return 0 if row is None else int(row[0])


def _journaled_ids(conn: sqlite3.Connection, since: Optional[int], revision: Optional[int]) -> Optional[frozenset[str]]:
    """Rows touched in revisions ``(since, revision]``; None unless every bump in that span is still journaled."""
    if since is None or revision is None or revision < since:
        return None
    rows = conn.execute(
        f"SELECT session_id FROM {SESSION_CHANGE_JOURNAL} WHERE revision > ? AND revision <= ?", (since, revision),
    ).fetchall()
    return frozenset(row[0] for row in rows) if len(rows) == revision - since else None


def _fingerprints_by_id(tuples: sqlite3.Cursor, columns: str, fields: tuple[str, ...], ids: Sequence[str], branch_idx: Optional[int]) -> dict[str, SessionFingerprint]:
    """Fingerprint the ``ids`` rows still present, in whole queries of at most ``_OUTSIDE_IDS_PER_QUERY``."""
    rows: dict[str, SessionFingerprint] = {}
    for start in range(0, len(ids), _OUTSIDE_IDS_PER_QUERY):
        chunk = ids[start:start + _OUTSIDE_IDS_PER_QUERY]
        rows.update(session_fingerprints(tuples.execute(
            f"SELECT {columns} FROM sessions WHERE id IN ({', '.join('?' * len(chunk))})", chunk,
        ), fields, branch_idx=branch_idx))
    return rows


def _change_window(
    conn: sqlite3.Connection, fields: tuple[str, ...], available: set[str], named_ids: Collection[str],
    since_revision: Optional[int], max_rows: int, max_outside: int, touched_only: bool = False,
) -> Optional[SessionChangeWindow]:
    has_branch_col = "model_config" in available
    branch_expr = ", CASE WHEN json_valid(model_config) AND json_extract(model_config, '$._branched_from') IS NOT NULL THEN 1 ELSE 0 END" if has_branch_col else ""
    branch_idx = len(fields) if has_branch_col else None
    columns = ", ".join(fields) + branch_expr
    revision = _journal_revision(conn)
    cookie = int(conn.execute("PRAGMA main.schema_version").fetchone()[0]) if revision is not None else None
    # Plain tuples for the fingerprinted reads: the pool's Row factory costs a conversion per row.
    tuples = conn.cursor()
    tuples.row_factory = None
    # Index-only existence probe at OFFSET max_rows: does the table outgrow the window?
    overflow = conn.execute("SELECT 1 FROM sessions LIMIT 1 OFFSET ?", (max_rows,)).fetchone() is not None
    if overflow and not {"last_activity_at", "started_at"} <= available:
        return None  # Legacy store without the activity index columns: no stable window to diff.
    touched = _journaled_ids(conn, since_revision, revision) if overflow or touched_only else None
    if touched_only and touched is not None and len(touched) <= max_outside:
        # The journal proves every bump since the caller's revision: only the sessions it names can have changed.
        return SessionChangeWindow(
            _fingerprints_by_id(tuples, columns, fields, sorted(touched), branch_idx),
            {}, overflow, revision, touched, True, schema_cookie=cookie,
        )
    if not overflow:
        return SessionChangeWindow(
            session_fingerprints(tuples.execute(f"SELECT {columns} FROM sessions"), fields, branch_idx=branch_idx),
            {}, False, revision, schema_cookie=cookie,
        )
    # Walks idx_sessions_effective_activity, so only the window's rows are read and hashed.
    rows = session_fingerprints(tuples.execute(
        f"SELECT {columns} FROM sessions ORDER BY COALESCE(last_activity_at, started_at) DESC, started_at DESC LIMIT ?",
        (max_rows,),
    ), fields, branch_idx=branch_idx)
    # A row that left the window is usually just older than newer activity, not deleted; a journaled
    # row outside it is a write the window cannot see.
    missing = sorted({sid for sid in (*named_ids, *(touched or ())) if sid not in rows})
    if len(missing) > max_outside:
        return SessionChangeWindow(rows, None, True, revision, touched, schema_cookie=cookie)
    outside = _fingerprints_by_id(tuples, columns, fields, missing, branch_idx)
    return SessionChangeWindow(rows, outside, True, revision, touched, schema_cookie=cookie)

register_repository("maintenance", SQLiteSessionMaintenance)
