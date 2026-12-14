"""Paged display reads of a compression lineage, without deduping the whole transcript per page.

A long-lived chat is a lineage of compression segments (a Bot Chat: 6 to 25 of them, 2k to 15k rows,
5 to 40 MB of bodies). Display identity is not comparable across segments, so a page of one is "read
and dedupe every row of the lineage, then slice": each ``GET /api/sessions/<id>/messages?limit=120``
cost 0.6 to 2.8 s of CPU on a 14k-row lineage, on every chat switch and every tab reconcile.

Which rows are shown, and in which order, only moves when the lineage's rows do. That projection is
kept per (store file, lineage) as the ordered ids of the shown rows, under a stamp read in the same
read transaction as the rows it was built from:

- while the stamp holds, a page is the stamp query plus its own rows by id (a few ms);
- when the lineage only GREW (a turn appending rows nothing earlier can be a copy of), the new rows are
  deduped alone and appended to the kept order;
- when only the tip segment's ``transcript_revision`` moved (a live turn writing ``api_content``,
  pruning ``codex_reasoning_items`` on older assistant rows, or stamping non-visibility
  ``display_metadata`` on an assistant row), re-digesting the tip's rows with ``id <= old top`` over
  ``_DIGEST_COLUMNS`` proves whether every projection input on earlier rows is unchanged: if so, the
  kept projection is re-stamped (and extended with any appended rows above old top) instead of rebuilt.
  Exactness: page bodies are always re-read fresh by id; the projection (which ids, in what order)
  depends only on ``_DIGEST_COLUMNS`` of the lineage's rows; sessions whose revision did not move had
  no trigger-covered column rewritten (non-trigger columns stay guarded by the index aggregates in the
  stamp); the tip's rows up to old top are verified by digest; rows above old top are read fresh;
- anything else (a compaction, rewind, undo, delete, in-place rewrite of a projection input or a
  non-tip segment, display-slot or uid backfill, or a new row that could be a copy of an earlier one)
  rebuilds the projection from the whole lineage, single-flight per lineage and bounded process-wide.

Process-wide on purpose: the REST transcript routes open a fresh read-only handle per request.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import logging
import os
import sqlite3
import threading
from array import array
from bisect import bisect_left, insort
from collections import OrderedDict
from contextlib import closing
from typing import Any, NamedTuple, Optional

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store import messages as _messages
from persistence.sqlite.conversation._store.core import CANONICAL_BOT_CHAT_TITLE
from persistence.sqlite.conversation._store.identity import _uid_list
from persistence.sqlite.conversation._store.lineage_revision import lineage_revision_token
from persistence.sqlite.conversation._store.list_revision import _internal_core, visible_list_revision
from persistence.sqlite.conversation._store.tool_preview import (
    _quote_ident,
    cached_table_columns,
    fetch_rows_by_ids_with_preview,
    fetch_rows_single_step,
)

_MAX_LINEAGES = 64
# A lineage that grew by more rows than this since it was last read is rebuilt, not extended.
_MAX_APPENDED_ROWS = 2000
# A tip segment larger than this is rebuilt on a revision bump rather than digested row-by-row.
_MAX_VERIFY_ROWS = 4000
# Process-wide bound on concurrent full lineage rebuilds (prevents GIL storms across tabs/bots).
_MAX_CONCURRENT_REBUILDS = 2
_REBUILD_WAIT_TIMEOUT_S = 20.0
_MAX_BG_WARM_QUEUE = 16
_MAX_COLD_TAIL_HITS = 256
_log = logging.getLogger(__name__)

# Every messages column the display projection reads (except ``id``, which is always hashed first):
# _dedupe_display_generations (_display_dedupe_key, _stable_tool_key, _is_model_only_row,
# _fold_summary_carrier, later_tool_copy_ids, split_user_originated_turn) and _with_removed_identities.
_DIGEST_COLUMN_ORDER = (
    "session_id",
    "role",
    "content",
    "api_content",
    "timestamp",
    "tool_call_id",
    "tool_calls",
    "tool_name",
    "display_kind",
    "display_metadata",
    "display_identity",
    "display_order",
    "message_uid",
    "absorbed_message_uids",
    "_compressed_summary",
    "active",
    "compacted",
)
_DIGEST_COLUMNS = frozenset(_DIGEST_COLUMN_ORDER)


class _Projection(NamedTuple):
    stamp: tuple
    order: array                  # ids of the shown rows, in display order
    timestamps: array             # sorted: every row's timestamp (a display key carries it: copies share one)
    uids: array                   # sorted: hash of every row's message uid and of each uid it absorbed
    tip: str                      # tip session id whose rows <= stamp[_TOP] were digested
    revisions: tuple[int, ...]    # per-session transcript_revision in lineage ids order
    digest_cols: tuple[str, ...]  # store-present subset of _DIGEST_COLUMN_ORDER hashed into digest
    digest: Optional[Any]         # running blake2b hash over tip rows <= stamp[_TOP] (never mutate)
    first_ids: array              # durable first row id per shown row, aligned with order
    sort_positions: array         # lineage sort position per shown row, aligned with order
    visible_rev: Optional[tuple[int, int]] = None  # visible_list_revision when every lineage segment is non-internal
    pinned: bool = False          # Bot Chat projections stay protected from routine LRU eviction
    lineage_rev: Optional[tuple] = None  # per-lineage (schema_ver, ((sid, tr_rev, meta_rev), ...)) fast-path token


# (store file identity, lineage ids) -> _Projection
_projections: OrderedDict[tuple, _Projection] = OrderedDict()
# (store file identity, lineage ids) -> Event set when the active full-rebuild flight finishes
_inflight: dict[tuple, threading.Event] = {}
# Flights owned by opportunistic background warms (must not force cold tail readers to block)
_bg_flights: set[threading.Event] = set()
# Keys currently queued/running in the bounded background warm executor
_bg_warm_pending: set[tuple] = set()
_bg_warm_executor: Optional[concurrent.futures.ThreadPoolExecutor] = None
# Recently observed cold-tail or evicted lineage keys: a repeat top-page open triggers background warm
_cold_tail_hits: OrderedDict[tuple, None] = OrderedDict()
_lock = threading.RLock()
_rebuild_slots = threading.BoundedSemaphore(_MAX_CONCURRENT_REBUILDS)


class _PageHit(NamedTuple):
    initial_kept: Optional[_Projection]
    grown: Optional[_Projection]
    page: list[Any]
    has_more: bool
    oldest_meta: Optional[tuple[int, int]]
    publishable: bool = True


class _RebuildInput(NamedTuple):
    initial_kept: Optional[_Projection]
    stamp: tuple
    revisions: tuple[int, ...]
    digest_cols: tuple[str, ...]
    digest: Optional[Any]
    rows: list[Any]
    visible_rev: Optional[tuple[int, int]] = None
    publishable: bool = True
    pinned: bool = False
    lineage_rev: Optional[tuple] = None


class _WaitFlight(NamedTuple):
    event: threading.Event


_NEED_SLOT = object()
_RETRY_READ = object()

_STAMP_COLUMNS = frozenset({"active", "compacted", "display_order", "message_uid", "absorbed_message_uids"})

# Everything the display projection reads, as index-only aggregates over the lineage:
#   [0]       the highest row id       an append (ids are AUTOINCREMENT: never reused);
#   [1] [2]   live rows: count, SUM(id)      a compaction, rewind, undo or delete (``transcript_cursor_state``),
#   [3] [4]   inactive rows: count, SUM(id)  and WHICH rows, not only how many;
#   [5] [6]   shown rows: count, SUM(id)     an archive flag flip;
#   [7] [8]   their display slots: count, SUM  a display-slot backfill or re-fold
#                                              (``later_tool_copy_ids`` reads ``display_order``);
#   [9]       live rows with a uid     a ``message_uid`` backfill;
#   [10]      SUM(transcript_revision) an in-place rewrite of any row's content or display columns, bumped
#                                      by the ``messages_*_revision_update`` triggers (``conversation_revision``).
_STAMP_SQL = (
    "SELECT"
    " COALESCE(MAX(id), 0),"
    " COALESCE(SUM(CASE WHEN active = 1 THEN 1 ELSE 0 END), 0),"
    " COALESCE(SUM(CASE WHEN active = 1 THEN id ELSE 0 END), 0),"
    " COALESCE(SUM(CASE WHEN active = 0 THEN 1 ELSE 0 END), 0),"
    " COALESCE(SUM(CASE WHEN active = 0 THEN id ELSE 0 END), 0),"
    " COALESCE(SUM(CASE WHEN active = 1 OR compacted = 1 THEN 1 ELSE 0 END), 0),"
    " COALESCE(SUM(CASE WHEN active = 1 OR compacted = 1 THEN id ELSE 0 END), 0),"
    " COALESCE(SUM(CASE WHEN (active = 1 OR compacted = 1) AND display_order IS NOT NULL THEN 1 ELSE 0 END), 0),"
    " COALESCE(SUM(CASE WHEN (active = 1 OR compacted = 1) AND display_order IS NOT NULL THEN display_order ELSE 0 END), 0),"
    " COALESCE(SUM(CASE WHEN active = 1 AND message_uid IS NOT NULL THEN 1 ELSE 0 END), 0),"
    " (SELECT COALESCE(SUM(transcript_revision), 0) FROM sessions WHERE id IN ({ids}))"
    " FROM messages WHERE session_id IN ({ids})")
_STAMP_PARTS = _STAMP_SQL.count("{ids}")
# Split covering-index equivalent of _STAMP_SQL: avoids heap table fetches over 20k+ message rows
# by evaluating active/compacted, display_order, MAX(id), and message_uid on their dedicated indexes.
_COVERING_STAMP_SQL = (
    "SELECT"
    " (SELECT COALESCE(MAX(id), 0) FROM messages WHERE session_id IN ({ids})),"
    " a.c1, a.s1, a.c0, a.s0, a.ca, a.sa,"
    " d.dc, d.ds,"
    " (SELECT COUNT(*) FROM messages WHERE session_id IN ({ids}) AND active = 1 AND message_uid IS NOT NULL),"
    " (SELECT COALESCE(SUM(transcript_revision), 0) FROM sessions WHERE id IN ({ids}))"
    " FROM ("
    "  SELECT"
    "   COALESCE(SUM(CASE WHEN active = 1 THEN 1 ELSE 0 END), 0) AS c1,"
    "   COALESCE(SUM(CASE WHEN active = 1 THEN id ELSE 0 END), 0) AS s1,"
    "   COALESCE(SUM(CASE WHEN active = 0 THEN 1 ELSE 0 END), 0) AS c0,"
    "   COALESCE(SUM(CASE WHEN active = 0 THEN id ELSE 0 END), 0) AS s0,"
    "   COALESCE(SUM(CASE WHEN active = 1 OR compacted = 1 THEN 1 ELSE 0 END), 0) AS ca,"
    "   COALESCE(SUM(CASE WHEN active = 1 OR compacted = 1 THEN id ELSE 0 END), 0) AS sa"
    "  FROM messages WHERE session_id IN ({ids})"
    " ) a, ("
    "  SELECT COUNT(*) AS dc, COALESCE(SUM(display_order), 0) AS ds"
    "  FROM messages INDEXED BY idx_messages_display_page"
    "  WHERE session_id IN ({ids}) AND (active = 1 OR compacted = 1) AND display_order IS NOT NULL"
    " ) d"
)
_COVERING_STAMP_PARTS = _COVERING_STAMP_SQL.count("{ids}")
_COVERING_STAMP_INDEXES = frozenset({
    "idx_messages_session_id",
    "idx_messages_session_active_compacted",
    "idx_messages_display_page",
    "idx_messages_session_uid",
})
_TOP, _INACTIVE, _REVISION = 0, slice(3, 5), 10


def _covering_stamp_available(holder: StoreHolder, conn) -> bool:
    """True when the store carries all four covering indexes required by ``_COVERING_STAMP_SQL``."""
    try:
        schema_ver = int(conn.execute("PRAGMA main.schema_version").fetchone()[0])
    except sqlite3.Error:
        return False
    cached = holder.__dict__.get("_lineage_page_covering_stamp")
    if cached is not None and cached[0] == schema_ver:
        return bool(cached[1])
    try:
        names = {
            row[0] for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = 'messages'"
            ).fetchall()
        }
        ok = _COVERING_STAMP_INDEXES <= names
    except sqlite3.Error:
        ok = False
    holder.__dict__["_lineage_page_covering_stamp"] = (schema_ver, ok)
    return ok


def _lineage_visible_rev(conn, ids: tuple[str, ...]) -> Optional[tuple[int, int]]:
    """``visible_list_revision(conn)`` when every segment in *ids* is non-internal (trigger-covered), else None."""
    rev = visible_list_revision(conn)
    if rev is None:
        return None
    has_internal = conn.execute(
        f"SELECT 1 FROM sessions _lrq WHERE _lrq.id IN ({_marks(ids)}) AND ({_internal_core('_lrq')}) LIMIT 1",
        ids,
    ).fetchone()
    if has_internal is not None:
        return None
    # Verify every segment in ids actually exists in sessions so an orphan message row cannot evade triggers.
    present = conn.execute(
        f"SELECT COUNT(*) FROM sessions WHERE id IN ({_marks(ids)})",
        ids,
    ).fetchone()[0]
    return rev if present == len(ids) else None


def _is_bot_chat_lineage_conn(holder: StoreHolder, conn, ids: tuple[str, ...]) -> bool:
    """True when any segment in *ids* holds the canonical Bot Chat title."""
    if not ids or "title" not in cached_table_columns(conn, "sessions", holder=holder):
        return False
    row = conn.execute(
        f"SELECT 1 FROM sessions WHERE id IN ({_marks(ids)}) AND title = ? LIMIT 1",
        (*ids, CANONICAL_BOT_CHAT_TITLE),
    ).fetchone()
    return row is not None


def _is_bot_chat_lineage(holder: StoreHolder, ids: tuple[str, ...]) -> bool:
    return bool(holder._read_retrying_ioerr(lambda conn: _is_bot_chat_lineage_conn(holder, conn, ids)))


def _marks(values) -> str:
    return ",".join("?" * len(values))


def _page(order, limit: int, offset: int, latest: bool):
    return order[::-1][offset:][:limit][::-1] if latest else order[offset:][:limit]


def _slice_indices(
    order: array,
    first_ids: array,
    sort_positions: array,
    *,
    limit: Optional[int],
    offset: int,
    latest: bool,
    before_cursor: Optional[Any] = None,
) -> tuple[list[int], bool, Optional[tuple[int, int]]]:
    """Slice indices matching ``transcript_paging._slice_lineage_rows`` plus ``(sort_pos, durable_id)`` of oldest."""
    n = len(order)
    if before_cursor is not None:
        durable_target = int(before_cursor.durable_id)
        exact = next((idx for idx, fid in enumerate(first_ids) if fid == durable_target), None)
        if exact is not None:
            end = exact
        else:
            end = next(
                (idx for idx, pos in enumerate(sort_positions) if pos >= before_cursor.position),
                n,
            )
        start = 0 if limit is None else max(0, end - limit)
        sel = list(range(start, end))
        has_more = start > 0
    elif (limit is not None and limit < 0) or offset < 0:
        idxs = list(range(n))
        sel = idxs[::-1][offset:][:limit][::-1] if latest else idxs[offset:][:limit]
        has_more = False
    elif latest:
        end = max(0, n - offset)
        start = 0 if limit is None else max(0, end - limit)
        sel = list(range(start, end))
        has_more = start > 0
    else:
        start = min(offset, n)
        end = n if limit is None else min(n, offset + limit)
        sel = list(range(start, end))
        has_more = limit is not None and (offset + limit) < n
    oldest_meta = (int(sort_positions[sel[0]]), int(first_ids[sel[0]])) if sel else None
    return sel, has_more, oldest_meta


def _store_identity(holder: StoreHolder) -> Optional[tuple]:
    """The store FILE this holder reads: a recovered or recreated state.db at the same path is another."""
    path = getattr(holder, "db_path", None)
    if path is None:
        return None
    try:
        stat = os.stat(path)
    except OSError:
        return None
    return str(path), stat.st_dev, stat.st_ino


def _stampable(holder: StoreHolder, conn) -> bool:
    """Whether this store carries every column the stamp reads (a legacy read-only store may not)."""
    known = holder.__dict__.get("_lineage_page_stampable")
    if known is None:
        known = (
            _STAMP_COLUMNS <= set(_messages._message_column_names(holder, conn))
            and "transcript_revision" in cached_table_columns(conn, "sessions", holder=holder)
        )
        holder.__dict__["_lineage_page_stampable"] = known
    return known


def _digest_columns(holder: StoreHolder, conn) -> tuple[str, ...]:
    """Projection-input columns (except ``id``) present in this store, in deterministic order."""
    cols = holder.__dict__.get("_lineage_page_digest_columns")
    if cols is None:
        available = set(_messages._message_column_names(holder, conn))
        cols = tuple(col for col in _DIGEST_COLUMN_ORDER if col in available)
        holder.__dict__["_lineage_page_digest_columns"] = cols
    return cols


def _digest_update(hasher, rows, cols: tuple[str, ...], *, positional: bool = False) -> None:
    """Feed *rows* (ascending ``id``) into *hasher*.

    Non-user rows feed ``display_metadata`` only to ``_is_model_only_row`` (truthiness of
    ``MODEL_ONLY_DISPLAY_METADATA_KEY``); user rows also pass it into ``split_user_originated_turn``,
    so user rows digest the raw stored value while non-user rows digest ``bool(model_only)``.
    ``api_content`` is read by ``_display_dedupe_key`` only on ``steer`` user rows, so non-steer rows
    digest ``None`` (mid-turn ``api_content`` backfills on ordinary user rows never bust the cache).
    """
    role_idx = cols.index("role") + 1 if "role" in cols else -1
    kind_idx = cols.index("display_kind") + 1 if "display_kind" in cols else -1
    api_idx = cols.index("api_content") + 1 if "api_content" in cols else -1
    meta_idx = cols.index("display_metadata") + 1 if "display_metadata" in cols else -1
    decode_meta = _messages._decode_display_metadata
    model_only_key = _messages.MODEL_ONLY_DISPLAY_METADATA_KEY
    steer_kind = _messages.STEER_DISPLAY_KIND
    for row in rows:
        values = list(row) if positional else [row["id"], *(row[col] for col in cols)]
        if meta_idx >= 0 and (role_idx < 0 or values[role_idx] != "user"):
            raw_meta = values[meta_idx]
            values[meta_idx] = bool(
                raw_meta is not None and (decode_meta(raw_meta) or {}).get(model_only_key)
            )
        if api_idx >= 0 and (
            role_idx < 0 or kind_idx < 0 or values[role_idx] != "user" or values[kind_idx] != steer_kind
        ):
            values[api_idx] = None
        hasher.update(repr(tuple(values)).encode("utf-8", "surrogatepass"))
        hasher.update(b"\n")


def _tip_digest(conn, tip: str, top_id: int, cols: tuple[str, ...]):
    """Running blake2b digest over all rows of *tip* with ``id <= top_id``, or None if too large."""
    count = conn.execute(
        "SELECT COUNT(*) FROM (SELECT 1 FROM messages WHERE session_id = ? AND id <= ? LIMIT ?)",
        (tip, top_id, _MAX_VERIFY_ROWS + 1),
    ).fetchone()[0]
    if count > _MAX_VERIFY_ROWS:
        return None
    hasher = hashlib.blake2b(digest_size=16)
    has_role_and_kind = "role" in cols and "display_kind" in cols
    steer_kind = _messages.STEER_DISPLAY_KIND
    select_exprs = [
        (f"CASE WHEN role = 'user' AND display_kind = '{steer_kind}' THEN api_content END AS api_content"
         if col == "api_content" and has_role_and_kind else col)
        for col in ("id", *cols)
    ]
    select_cols = ", ".join(select_exprs)
    with closing(conn.execute(
        f"SELECT {select_cols} FROM messages WHERE session_id = ? AND id <= ? ORDER BY id ASC",
        (tip, top_id),
    )) as cursor:
        _digest_update(hasher, cursor.fetchall(), cols, positional=True)
    return hasher


def _session_revisions(conn, ids: tuple[str, ...]) -> tuple[int, ...]:
    """Per-session ``transcript_revision`` in *ids* order."""
    by_id = {
        row[0]: int(row[1] or 0)
        for row in conn.execute(
            f"SELECT id, transcript_revision FROM sessions WHERE id IN ({_marks(ids)})",
            ids,
        ).fetchall()
    }
    return tuple(by_id.get(sid, 0) for sid in ids)


def _row_uids(row) -> list[int]:
    absorbed = row["absorbed_message_uids"]
    if absorbed:
        return [hash(uid) for uid in (row["message_uid"], *_uid_list(absorbed)) if uid]
    return [hash(row["message_uid"])] if row["message_uid"] else []


def _has(values: array, value) -> bool:
    at = bisect_left(values, value)
    return at < len(values) and values[at] == value


def _identities(rows) -> tuple[array, array]:
    """``(sorted timestamps, sorted uid hashes)`` of *rows*: what a later row must not share to be new."""
    timestamps = array("d", sorted({row["timestamp"] for row in rows if row["timestamp"] is not None}))
    uids = array("q", sorted({uid for row in rows for uid in _row_uids(row)}))
    return timestamps, uids


def _verify_tip_rewrite(
    holder: StoreHolder, conn, kept: _Projection, stamp: tuple, ids: tuple[str, ...]
) -> Optional[tuple[int, ...]]:
    """Verify a revision-moving change touched no projection input <= kept top; return new revisions or None."""
    if kept.digest is None or kept.tip != ids[-1]:
        return None
    cols = _digest_columns(holder, conn)
    if cols != kept.digest_cols:
        return None
    revisions = _session_revisions(conn, ids)
    if revisions[:-1] != kept.revisions[:-1]:
        return None
    current = _tip_digest(conn, kept.tip, kept.stamp[_TOP], cols)
    if current is None or current.digest() != kept.digest.digest():
        return None
    return revisions


def _extend_digest(holder: StoreHolder, conn, kept: _Projection, new) -> tuple[bool, Optional[Any]]:
    """Extend a copy of *kept*'s tip digest with newly appended tip rows; ``(False, None)`` on schema drift."""
    if kept.digest is None:
        return True, None
    cols = _digest_columns(holder, conn)
    if cols != kept.digest_cols:
        return False, None
    digest = kept.digest.copy()
    tip_new = [row for row in new if row["session_id"] == kept.tip]
    if tip_new:
        _digest_update(digest, tip_new, cols, positional=False)
    return True, digest


def _has_identity_collision(kept: _Projection, new) -> bool:
    for row in new:
        stamped = row["timestamp"]
        if stamped is None or _has(kept.timestamps, stamped) or any(_has(kept.uids, uid) for uid in _row_uids(row)):
            return True
    return False


def _appended_within_limit(conn, old: tuple, stamp: tuple, ids: tuple) -> bool:
    """Cheap pre-check before materializing appended bodies: stamp deltas + covering-index id probe."""
    live_delta = stamp[1] - old[1]
    if live_delta <= 0 or live_delta > _MAX_APPENDED_ROWS or stamp[5] - old[5] != live_delta:
        return False
    new_ids = [
        row[0]
        for row in conn.execute(
            f"SELECT id FROM messages WHERE session_id IN ({_marks(ids)}) AND id > ? ORDER BY id ASC LIMIT ?",
            (*ids, old[_TOP], _MAX_APPENDED_ROWS + 1),
        ).fetchall()
    ]
    return len(new_ids) == live_delta and len(new_ids) <= _MAX_APPENDED_ROWS and sum(new_ids) == stamp[2] - old[2]


def _extended(holder: StoreHolder, conn, kept: _Projection, stamp: tuple, ids: tuple) -> Optional[_Projection]:
    """*kept* brought to *stamp* when the lineage only grew (or only rewrote non-projection columns of the
    tip segment), else None (rebuild). Every display key carries its row's timestamp, and every other
    identity is a message uid: a new live row that shares neither with any earlier row has its own key and
    identities, sorts after every kept row (ordered by first row id), and neither hides nor revives one.
    So the projection of the grown lineage is the kept order followed by the new rows' own projection."""
    old = kept.stamp
    if stamp[_TOP] < old[_TOP] or stamp[_INACTIVE] != old[_INACTIVE]:
        return None  # shrank/deleted top, or a row went inactive
    if stamp[_TOP] == old[_TOP]:
        # Nothing appended: valid only when every non-revision stamp part holds and the tip digest matched.
        if stamp[:_REVISION] != old[:_REVISION] or stamp[_REVISION] == old[_REVISION]:
            return None
        revisions = _verify_tip_rewrite(holder, conn, kept, stamp, ids)
        if revisions is None:
            return None
        return _Projection(
            stamp, kept.order, kept.timestamps, kept.uids, kept.tip, revisions, kept.digest_cols, kept.digest,
            kept.first_ids, kept.sort_positions, pinned=kept.pinned,
        )
    if not _appended_within_limit(conn, old, stamp, ids):
        return None
    revisions: Optional[tuple[int, ...]] = None
    if stamp[_REVISION] != old[_REVISION]:
        revisions = _verify_tip_rewrite(holder, conn, kept, stamp, ids)
        if revisions is None:
            return None
    new = conn.execute(
        f"SELECT * FROM messages WHERE session_id IN ({_marks(ids)}) AND id > ? ORDER BY id ASC",
        (*ids, old[_TOP]),
    ).fetchall()
    if not new or len(new) > _MAX_APPENDED_ROWS or not all(row["active"] for row in new):
        return None
    count, id_sum = len(new), sum(row["id"] for row in new)
    slots = [row["display_order"] for row in new if row["display_order"] is not None]
    grown = (
        new[-1]["id"], old[1] + count, old[2] + id_sum, old[3], old[4], old[5] + count, old[6] + id_sum,
        old[7] + len(slots), old[8] + sum(slots),
        old[9] + sum(1 for row in new if row["message_uid"] is not None), stamp[_REVISION],
    )
    if stamp != grown or _has_identity_collision(kept, new):
        return None  # earlier row moved (deleted, re-slotted, given a uid) or new row may copy an earlier one
    if revisions is None:
        revisions = _session_revisions(conn, ids)
        if revisions != kept.revisions:
            return None
    ok, digest = _extend_digest(holder, conn, kept, new)
    if not ok:
        return None
    # Copies AMONG the new rows are folded by their own projection below.
    timestamps, uids = array("d", kept.timestamps), array("q", kept.uids)
    for stamped in {row["timestamp"] for row in new}:
        insort(timestamps, stamped)
    for uid in {uid for row in new for uid in _row_uids(row)}:
        insort(uids, uid)
    order = array("q", kept.order)
    first_arr = array("q", kept.first_ids)
    sort_arr = array("q", kept.sort_positions)
    new_first_ids: dict[int, int] = {}
    new_sort_positions: dict[int, int] = {}
    added = _messages._dedupe_display_generations(
        holder, new, drop_removed=True, drop_model_only=True,
        first_ids=new_first_ids, sort_positions=new_sort_positions,
    )
    order.extend(row["id"] for row in added)
    first_arr.extend(new_first_ids.get(row["id"], row["id"]) for row in added)
    sort_arr.extend(new_sort_positions.get(row["id"], row["id"]) for row in added)
    return _Projection(
        stamp, order, timestamps, uids, kept.tip, revisions, kept.digest_cols, digest, first_arr, sort_arr,
        pinned=kept.pinned,
    )


def _remember_cold_hit_locked(key: tuple) -> None:
    _cold_tail_hits[key] = None
    _cold_tail_hits.move_to_end(key)
    while len(_cold_tail_hits) > _MAX_COLD_TAIL_HITS:
        _cold_tail_hits.popitem(last=False)


def _is_ancestor_lineage(older: tuple[str, ...], newer: tuple[str, ...]) -> bool:
    """True when *newer* is a strict forward rotation of *older* (including 100-segment sliding windows)."""
    if not older or len(newer) < 2 or older == newer:
        return False
    old_tip = older[-1]
    try:
        idx = newer.index(old_tip, 0, len(newer) - 1)
    except ValueError:
        return False
    overlap = idx + 1
    return overlap <= len(older) and older[len(older) - overlap:] == newer[:overlap]


def _has_warm_prefix_locked(store: tuple, ids: tuple[str, ...]) -> bool:
    """True when an earlier rotation of *ids* (same store) is currently cached."""
    if len(ids) <= 1:
        return False
    for old_store, old_ids in _projections:
        if old_store == store and _is_ancestor_lineage(old_ids, ids):
            return True
    return False


def _publish(key: tuple, projection: _Projection) -> None:
    store, ids = key
    with _lock:
        # Fence stale out-of-order publishes: never re-insert an older rotation once a newer one is cached.
        if any(
            existing_key != key and existing_key[0] == store and _is_ancestor_lineage(ids, existing_key[1])
            for existing_key in _projections
        ):
            return
        # Drop any superseded earlier rotation of this lineage so rotations never leak LRU/pinned slots.
        if len(ids) > 1:
            superseded = [
                old_key for old_key in _projections
                if old_key != key
                and old_key[0] == store
                and _is_ancestor_lineage(old_key[1], ids)
            ]
            for old_key in superseded:
                _projections.pop(old_key, None)
        _cold_tail_hits.pop(key, None)
        _projections[key] = projection
        _projections.move_to_end(key)
        while len(_projections) > _MAX_LINEAGES:
            # Prefer evicting the oldest non-pinned entry so Bot Chat projections survive transient opens.
            evict_key = next((k for k, v in _projections.items() if not v.pinned), None)
            if evict_key is None:
                evict_key = next(iter(_projections))
            _projections.pop(evict_key, None)
            _remember_cold_hit_locked(evict_key)


def _publish_for_flight(key: tuple, projection: _Projection, flight: threading.Event) -> bool:
    """Publish *projection* and clear *flight* only if *flight* is still the active builder for *key*."""
    with _lock:
        if _inflight.get(key) is not flight:
            return False
        _publish(key, projection)
        del _inflight[key]
        _bg_flights.discard(flight)
        return True


def _publish_if_unchanged(key: tuple, projection: _Projection, expected: Optional[_Projection]) -> bool:
    """Publish *projection* only if the cached entry is still *expected* (possibly None)."""
    with _lock:
        if _projections.get(key) is not expected:
            return False
        _publish(key, projection)
        return True


def _fetch_page_rows(
    conn,
    wanted: list[int],
    *,
    holder: Optional[StoreHolder] = None,
    tool_preview_chars: Optional[int] = None,
    extra_whole_tool_names: frozenset[str] = frozenset(),
) -> Optional[list[Any]]:
    if not wanted:
        return []
    if tool_preview_chars is not None:
        rows = fetch_rows_by_ids_with_preview(
            conn, wanted, tool_preview_chars=tool_preview_chars, extra_whole_tool_names=extra_whole_tool_names,
            holder=holder,
        )
        return rows if len(rows) == len(wanted) else None
    col_names = cached_table_columns(conn, "messages", holder=holder)
    cols_sql = ", ".join(_quote_ident(c) for c in col_names)
    found: dict[int, Any] = {}
    for start in range(0, len(wanted), 900):  # SQLite's bound-variable ceiling
        chunk = wanted[start:start + 900]
        rows = fetch_rows_single_step(
            conn,
            f"SELECT {cols_sql} FROM messages WHERE id IN ({_marks(chunk)})",
            chunk,
            col_names,
        )
        for row in rows:
            found[row["id"]] = row
    if len(found) != len(wanted):
        return None
    return [found[row_id] for row_id in wanted]


def _try_fast_page(
    holder: StoreHolder, conn, key: tuple, stamp: tuple, ids: tuple[str, ...],
    *, limit: Optional[int], offset: int, latest: bool, before_cursor: Optional[Any] = None,
    tool_preview_chars: Optional[int] = None,
    extra_whole_tool_names: frozenset[str] = frozenset(),
    current_visible_rev: Optional[tuple[int, int]] = None,
) -> tuple[Optional[_Projection], Optional[_Projection], Optional[list[Any]], bool, Optional[tuple[int, int]]]:
    """Return ``(initial_kept, grown, page, has_more, oldest_meta)``; *page* is None when a full rebuild is needed."""
    with _lock:
        kept = _projections.get(key)
        if kept is not None:
            _projections.move_to_end(key)
    initial_kept = kept
    grown = None
    if kept is not None and kept.stamp != stamp:
        kept = grown = _extended(holder, conn, kept, stamp, ids)
        if grown is not None:
            # Always re-verify trigger coverage on grow: a lineage reclassified to internal must drop visible_rev.
            grown = kept = grown._replace(
                visible_rev=_lineage_visible_rev(conn, ids),
                lineage_rev=lineage_revision_token(conn, ids, holder=holder),
            )
    elif kept is not None:
        # Stamp matched, but verify lineage_rev if we had one: if lineage_rev moved while the
        # coarser stamp collided (e.g. an archived tool message_uid rewrite), rebuild instead of
        # blessing the old projection with the new token.
        refreshed_lin = lineage_revision_token(conn, ids, holder=holder)
        if kept.lineage_rev is not None and refreshed_lin is not None and refreshed_lin != kept.lineage_rev:
            return initial_kept, None, None, False, None
        if (
            kept.visible_rev is not None
            and current_visible_rev is not None
            and kept.visible_rev != current_visible_rev
        ):
            refreshed_vis = _lineage_visible_rev(conn, ids)
            if refreshed_vis != kept.visible_rev or refreshed_lin != kept.lineage_rev:
                kept = grown = kept._replace(visible_rev=refreshed_vis, lineage_rev=refreshed_lin)
        elif refreshed_lin != kept.lineage_rev:
            kept = grown = kept._replace(lineage_rev=refreshed_lin)
    if kept is None:
        return initial_kept, None, None, False, None
    # Refresh Bot Chat pin state whenever the fast visible_rev path was bypassed (rename/archive/grow/no triggers).
    refreshed_pinned = _is_bot_chat_lineage_conn(holder, conn, ids)
    if refreshed_pinned != kept.pinned:
        kept = grown = kept._replace(pinned=refreshed_pinned)
    sel, has_more, oldest_meta = _slice_indices(
        kept.order, kept.first_ids, kept.sort_positions,
        limit=limit, offset=offset, latest=latest, before_cursor=before_cursor,
    )
    wanted = [kept.order[i] for i in sel]
    page = _fetch_page_rows(
        conn,
        wanted,
        holder=holder,
        tool_preview_chars=tool_preview_chars,
        extra_whole_tool_names=extra_whole_tool_names,
    )
    return initial_kept, grown, page, has_more, oldest_meta


def _ensure_flight(
    key: tuple,
    initial_kept: Optional[_Projection],
    own_flight: Optional[threading.Event],
    *,
    background: bool = False,
) -> tuple[Optional[threading.Event], Any]:
    """Keep *own_flight* if still registered, else claim a new flight or return a retry/wait action."""
    with _lock:
        if own_flight is not None and _inflight.get(key) is own_flight:
            return own_flight, None
        fresh = _projections.get(key)
        if fresh is not None and fresh is not initial_kept:
            return None, _RETRY_READ
        existing = _inflight.get(key)
        if existing is not None:
            return None, _WaitFlight(existing)
        flight = threading.Event()
        _inflight[key] = flight
        if background:
            _bg_flights.add(flight)
        return flight, None


def _takeover_flight(key: tuple, timed_out: threading.Event, *, background: bool = False) -> Optional[threading.Event]:
    """Replace *timed_out* with a new flight owned by this thread and wake displaced waiters."""
    with _lock:
        if _inflight.get(key) is not timed_out:
            return None
        _bg_flights.discard(timed_out)
        replacement = threading.Event()
        _inflight[key] = replacement
        if background:
            _bg_flights.add(replacement)
    timed_out.set()
    return replacement


def _release_flight(key: tuple, flight: Optional[threading.Event]) -> None:
    if flight is None:
        return
    with _lock:
        if _inflight.get(key) is flight:
            del _inflight[key]
        _bg_flights.discard(flight)
    flight.set()


def can_probe_cold_display_tail(holder: StoreHolder, session_ids: list[str]) -> bool:
    """Leave a warm or foreground-rebuilding projection to its verifier and a legacy store to its full reader.

    An opportunistic background warm flight never forces live tail reads (including ``_page_opener`` within
    the same HTTP request) to wait on ``_rebuild_slots``.
    """
    store = _store_identity(holder)
    if store is None:
        return False
    key = (store, tuple(session_ids))
    with _lock:
        if key in _projections:
            return False
        flight = _inflight.get(key)
        if flight is not None and flight not in _bg_flights:
            return False
    return holder._read_retrying_ioerr(lambda conn: _stampable(holder, conn))


def _run_background_warm(
    key: tuple,
    db_path: Any,
    sql: str,
    session_ids: tuple[str, ...],
    *,
    require_bot_chat: bool,
) -> None:
    """Classify (when needed) and build/publish *key*'s display projection off the request thread."""
    try:
        with _lock:
            if key in _projections or key in _inflight:
                return
        try:
            stat = os.stat(db_path)
        except OSError:
            return
        if (str(db_path), stat.st_dev, stat.st_ino) != key[0]:
            return
        with StoreHolder(db_path, read_only=True) as bg_holder:
            if require_bot_chat and not _is_bot_chat_lineage(bg_holder, session_ids):
                return
            lineage_display_page_with_cursor(
                bg_holder,
                sql,
                list(session_ids),
                limit=1,
                offset=0,
                latest=True,
                _background=True,
            )
    except Exception:  # health: allow BLE001 -- background warm is opportunistic; request already succeeded
        _log.debug("background lineage projection warm failed for %s", session_ids[-1], exc_info=True)
    finally:
        with _lock:
            _bg_warm_pending.discard(key)


def schedule_background_lineage_warm(
    holder: StoreHolder,
    sql: str,
    session_ids: list[str],
    *,
    is_top_page: bool = True,
) -> bool:
    """Schedule a bounded background single-flight projection warm after a cold display-tail hit.

    Performs zero SQLite I/O on the request thread: Bot Chat classification runs on the bounded worker
    with its own read-only holder. Rotations of already-warm lineages and repeat top-page opens warm
    unconditionally; first-time cold opens warm only if the worker confirms the lineage is a Bot Chat.
    """
    global _bg_warm_executor
    store = _store_identity(holder)
    db_path = getattr(holder, "db_path", None)
    if store is None or db_path is None or len(session_ids) <= 1:
        return False
    ids = tuple(session_ids)
    key = (store, ids)
    with _lock:
        if key in _projections or key in _inflight or key in _bg_warm_pending:
            return False
        if len(_bg_warm_pending) >= _MAX_BG_WARM_QUEUE:
            return False
        rotated_from_warm = _has_warm_prefix_locked(store, ids)
        seen_before = key in _cold_tail_hits
        force_warm = rotated_from_warm or (is_top_page and seen_before)
        if not force_warm:
            if not is_top_page and seen_before:
                # An earlier top-page open in the same request already queued the Bot Chat classification.
                return False
            if is_top_page:
                _remember_cold_hit_locked(key)
        if _bg_warm_executor is None:
            _bg_warm_executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=_MAX_CONCURRENT_REBUILDS,
                thread_name_prefix="lineage-warm",
            )
        _bg_warm_pending.add(key)
        try:
            _bg_warm_executor.submit(
                _run_background_warm,
                key,
                db_path,
                sql,
                ids,
                require_bot_chat=not force_warm,
            )
        except RuntimeError:
            _bg_warm_pending.discard(key)
            return False
        return True


def lineage_display_page_with_cursor(
    holder: StoreHolder,
    sql: str,
    session_ids: list[str],
    *,
    limit: Optional[int],
    offset: int,
    latest: bool,
    before_cursor: Optional[Any] = None,
    tool_preview_chars: Optional[int] = None,
    extra_whole_tool_names: frozenset[str] = frozenset(),
    _background: bool = False,
) -> Optional[tuple[list[Any], bool, Optional[tuple[int, int]]]]:
    """One page of the lineage's deduped display rows with ``(rows, has_more, oldest_meta)``
    where *oldest_meta* is ``(sort_position, durable_first_id)`` of ``rows[0]`` (or None when empty).
    Returns None when this store cannot be stamped: the caller reads the whole lineage as before.
    When *tool_preview_chars* is set, returned rows already carry SQL preview slicing from a single fetch."""
    store = _store_identity(holder)
    if store is None:
        return None
    ids = tuple(session_ids)
    if not ids:
        return None
    key = (store, ids)
    marks = _marks(ids)
    stamp_sql = _STAMP_SQL.format(ids=marks)
    covering_stamp_sql = _COVERING_STAMP_SQL.format(ids=marks)

    own_flight: Optional[threading.Event] = None
    has_slot = False

    def read(conn):
        nonlocal own_flight, has_slot
        if not _stampable(holder, conn):
            return None
        began = not conn.in_transaction  # inside a transcript_read_snapshot or write tx: caller owns the transaction
        # A caller-owned transaction on a writable holder may hold uncommitted writes that can later
        # roll back — never trust visible_rev and never publish its view into the shared projection cache.
        publishable = began or holder.read_only
        if began:
            conn.execute("BEGIN")
        try:
            # Fast path Tier 1A: when every segment in the lineage is trigger-covered and the store's visible
            # revision has not moved since the projection was validated, no row in the lineage changed —
            # skip the full-lineage _STAMP_SQL scan completely (~0.03 ms vs ~55-90 ms).
            with _lock:
                kept_fast = _projections.get(key)
                if kept_fast is not None:
                    _projections.move_to_end(key)
            cur_vis = (
                visible_list_revision(conn)
                if publishable and kept_fast is not None and kept_fast.visible_rev is not None
                else None
            )
            fast_valid = False
            fast_grown: Optional[_Projection] = None
            if publishable and kept_fast is not None and kept_fast.visible_rev is not None and cur_vis == kept_fast.visible_rev:
                fast_valid = True
            elif publishable and kept_fast is not None and kept_fast.lineage_rev is not None:
                # Fast path Tier 1B: unrelated visible sessions moved store-wide visible_list_revision,
                # so verify ONLY this lineage's own per-session mutation token + transcript_revision (~0.3 ms).
                cur_lin = lineage_revision_token(conn, ids, holder=holder)
                if cur_lin is not None and cur_lin == kept_fast.lineage_rev:
                    fast_valid = True
                    refreshed_vis = _lineage_visible_rev(conn, ids) if cur_vis != kept_fast.visible_rev else kept_fast.visible_rev
                    refreshed_pinned = _is_bot_chat_lineage_conn(holder, conn, ids)
                    if refreshed_vis != kept_fast.visible_rev or refreshed_pinned != kept_fast.pinned:
                        fast_grown = kept_fast._replace(visible_rev=refreshed_vis, pinned=refreshed_pinned)
            if fast_valid and kept_fast is not None:
                sel, has_more, oldest_meta = _slice_indices(
                    kept_fast.order, kept_fast.first_ids, kept_fast.sort_positions,
                    limit=limit, offset=offset, latest=latest, before_cursor=before_cursor,
                )
                wanted = [kept_fast.order[i] for i in sel]
                fast_page = _fetch_page_rows(
                    conn,
                    wanted,
                    holder=holder,
                    tool_preview_chars=tool_preview_chars,
                    extra_whole_tool_names=extra_whole_tool_names,
                )
                if fast_page is not None:
                    return _PageHit(kept_fast, fast_grown, fast_page, has_more, oldest_meta, publishable=True)
            # The stamp and the rows below are one snapshot: the stamp names exactly these rows.
            if _covering_stamp_available(holder, conn):
                stamp = tuple(conn.execute(covering_stamp_sql, ids * _COVERING_STAMP_PARTS).fetchone())
            else:
                stamp = tuple(conn.execute(stamp_sql, ids * _STAMP_PARTS).fetchone())
            initial_kept, grown, page, has_more, oldest_meta = _try_fast_page(
                holder, conn, key, stamp, ids,
                limit=limit, offset=offset, latest=latest, before_cursor=before_cursor,
                tool_preview_chars=tool_preview_chars,
                extra_whole_tool_names=extra_whole_tool_names,
                current_visible_rev=cur_vis if publishable else None,
            )
            if page is not None:
                return _PageHit(
                    initial_kept, grown if publishable else None, page, has_more, oldest_meta,
                    publishable=publishable,
                )
            if began:
                # Register our flight BEFORE waiting for a rebuild slot so same-key callers queue on us.
                own_flight, wait_action = _ensure_flight(key, initial_kept, own_flight, background=_background)
                if own_flight is None:
                    return wait_action
                if not has_slot:
                    has_slot = _rebuild_slots.acquire(blocking=False)
                    if not has_slot:
                        return _NEED_SLOT
            elif not has_slot:
                # Caller owns the transaction (cannot end it to wait): build inline, taking a slot only if free.
                has_slot = _rebuild_slots.acquire(blocking=False)
            revisions = _session_revisions(conn, ids)
            digest_cols = _digest_columns(holder, conn)
            digest = _tip_digest(conn, ids[-1], stamp[_TOP], digest_cols)
            vis_rev = _lineage_visible_rev(conn, ids) if publishable else None
            lin_rev = lineage_revision_token(conn, ids, holder=holder) if publishable else None
            pinned = _is_bot_chat_lineage_conn(holder, conn, ids) if publishable else False
            rows = _messages._with_removed_identities(holder, conn.execute(sql, ids).fetchall(), list(ids), conn)
            return _RebuildInput(initial_kept, stamp, revisions, digest_cols, digest, rows, vis_rev, publishable, pinned, lin_rev)
        finally:
            if began and conn.in_transaction:
                conn.execute("ROLLBACK")

    try:
        while True:
            result = holder._read_retrying_ioerr(read)
            if result is None:
                return None
            if isinstance(result, _PageHit):
                if result.publishable and result.grown is not None:
                    _publish_if_unchanged(key, result.grown, result.initial_kept)
                return result.page, result.has_more, result.oldest_meta
            if isinstance(result, _RebuildInput):
                first_ids: dict[int, int] = {}
                sort_positions: dict[int, int] = {}
                shown = _messages._dedupe_display_generations(
                    holder, result.rows, drop_removed=True, drop_model_only=True,
                    first_ids=first_ids, sort_positions=sort_positions,
                )
                order = array("q", (row["id"] for row in shown))
                first_arr = array("q", (first_ids.get(row["id"], row["id"]) for row in shown))
                sort_arr = array("q", (sort_positions.get(row["id"], row["id"]) for row in shown))
                if result.publishable:
                    projection = _Projection(
                        result.stamp, order, *_identities(result.rows),
                        ids[-1], result.revisions, result.digest_cols, result.digest,
                        first_arr, sort_arr, result.visible_rev, result.pinned, result.lineage_rev,
                    )
                    if own_flight is not None:
                        _publish_for_flight(key, projection, own_flight)
                    else:
                        _publish_if_unchanged(key, projection, result.initial_kept)
                sel, has_more, oldest_meta = _slice_indices(
                    order, first_arr, sort_arr,
                    limit=limit, offset=offset, latest=latest, before_cursor=before_cursor,
                )
                page_rows = [shown[i] for i in sel]
                if tool_preview_chars is not None and page_rows:
                    wanted_ids = [int(r["id"]) for r in page_rows]
                    page_rows = holder._read_retrying_ioerr(
                        lambda conn: fetch_rows_by_ids_with_preview(
                            conn,
                            wanted_ids,
                            tool_preview_chars=tool_preview_chars,
                            extra_whole_tool_names=extra_whole_tool_names,
                            holder=holder,
                        )
                    )
                return page_rows, has_more, oldest_meta
            if isinstance(result, _WaitFlight):
                if has_slot:
                    has_slot = False
                    _rebuild_slots.release()
                if not result.event.wait(_REBUILD_WAIT_TIMEOUT_S):
                    own_flight = _takeover_flight(key, result.event, background=_background)
            elif result is _NEED_SLOT:
                has_slot = _rebuild_slots.acquire()
    finally:
        if has_slot:
            has_slot = False
            _rebuild_slots.release()
        if own_flight is not None:
            _release_flight(key, own_flight)
            own_flight = None


def lineage_display_page(
    holder: StoreHolder, sql: str, session_ids: list[str], *, limit: int, offset: int,
    latest: bool,
    tool_preview_chars: Optional[int] = None,
    extra_whole_tool_names: frozenset[str] = frozenset(),
) -> Optional[list[Any]]:
    """One page of the lineage's deduped display rows (``messages.get_messages`` multi-segment semantics:
    *sql* is its full-lineage display read). None when this store cannot be stamped: the caller reads
    the whole lineage as before."""
    res = lineage_display_page_with_cursor(
        holder, sql, session_ids, limit=limit, offset=offset, latest=latest,
        tool_preview_chars=tool_preview_chars, extra_whole_tool_names=extra_whole_tool_names,
    )
    return None if res is None else res[0]
