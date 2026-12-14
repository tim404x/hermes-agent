"""Message search over the FTS5 and trigram indexes with the LIKE fallbacks, and the index rebuild."""


import logging
import re
import sqlite3
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Collection, Mapping, Optional, TypedDict
from persistence.conversation.search import SenderScope
from persistence.sqlite._state.common import fts_rebuild_admission
from persistence.sqlite._state.errors import _DISK_IO_ERROR_MARKER
from persistence.sqlite._state.health import note_storage_error
from sqlite_support import routed_sessions_setting
from storage_errors import is_fts_scoped_corruption_error, is_malformed_db_error
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._schema import _enter_fts_fail_open, _mark_fts_detached, _meta_row, _present_fts_tables
from persistence.sqlite._schema_ddl import (
    FTS_STALE_KEY, FTS_TOOL_CONTENT_PREFIX_CHARS, FTS_TRIGRAM_EXCLUDED_SOURCES, fts_trigram_session_sql,
)
from persistence.sqlite.conversation._store.messages import _decode_content, _row_to_message_dict, get_messages_around
from persistence.sqlite.conversation._store.uid_projection import recall_visible_sql, search_representative_sql, search_timestamp_sql
from persistence.sqlite.conversation._store.uid_rows import uid_source
from persistence.sqlite.conversation._store.sessions import list_sessions_rich
from persistence.sqlite.conversation._store.sql_common import (
    MAX_FTS5_QUERY_CHARS, _in_one_read, escape_like as _escape_like, sender_scope_sql,
)


logger = logging.getLogger("hermes_state")


@dataclass
class _BackfillProgress:
    """How many messages a backfill pass (``backfill`` = base + trigram) has
    indexed out of the messages at or below its high water. Counts rows, never ids: a pruned
    store's id gaps would otherwise read 0% then jump to 99%. The step engine adds the rows each
    window covered (:meth:`_FtsStorageOptimizer.fts_rebuild_step`)."""

    phase: str
    total: int = 0
    indexed: int = 0

    def info(self) -> dict[str, Any]:
        done, total = self.indexed, self.total
        return {"phase": self.phase, "percent": min(100, 100 * done // total) if total else 100,
                "indexed": min(done, total), "total": total}


def _search_slow_ms() -> float:
    """``sessions.search_slow_ms`` for the served profile (default 1000; 0 logs every call)."""
    value = routed_sessions_setting("search_slow_ms", "HERMES_SEARCH_SLOW_MS")
    try:
        return 1000.0 if value is None or str(value).strip() == "" else float(value)
    except (TypeError, ValueError):
        return 1000.0


_FTS5_SPECIAL_CHARS = '+{}():"^@/#&|~[]<>,;!?$=\\\''


_FTS5_SPECIAL_RE = re.compile(f"[{re.escape(_FTS5_SPECIAL_CHARS)}]")


_FTS_OPERATORS = frozenset({"AND", "OR", "NOT"})
_LIKE_SKIP_TOKENS = _FTS_OPERATORS | {"NEAR"}


_LIKE_TOKEN_RE = re.compile(r'"[^"]+"|\S+')


_QUOTED_PHRASE_RE = re.compile(r'"[^"]*"')


_SEARCH_SELECT_TAIL = "m.timestamp, m.tool_name, s.source, s.model, s.started_at AS session_started"


_LIKE_SNIPPET_SQL = "substr(m.content, max(1, instr(m.content, ?) - 40), 120) AS snippet"


_LIKE_ANY_COLUMN_SQL = (
    "(m.content LIKE ? ESCAPE '\\' OR m.tool_name LIKE ? ESCAPE '\\' OR m.tool_calls LIKE ? ESCAPE '\\')"
)


_LIKE_COALESCED_COLUMN_SQL = (
    "(COALESCE(m.content, '') LIKE ? ESCAPE '\\' OR "
    "COALESCE(m.tool_name, '') LIKE ? ESCAPE '\\' OR "
    "COALESCE(m.tool_calls, '') LIKE ? ESCAPE '\\')"
)


_FTS_RANK_ORDER_BY = "ORDER BY rank"
_FTS_ORDER_BY = {
    "newest": "ORDER BY m.timestamp DESC, m.id DESC",
    "oldest": "ORDER BY m.timestamp ASC, m.id ASC",
}


_CONTEXT_WINDOW_SQL = """WITH target AS (
    SELECT session_id, timestamp, id FROM messages WHERE id IN ({ids})
)
SELECT t.id AS match_id, m.role, m.content
FROM target t JOIN messages m ON m.id IN (
    t.id,
    (SELECT p.id FROM messages p
     WHERE p.session_id = t.session_id AND (p.timestamp, p.id) < (t.timestamp, t.id)
     ORDER BY p.timestamp DESC, p.id DESC LIMIT 1),
    (SELECT n.id FROM messages n
     WHERE n.session_id = t.session_id AND (n.timestamp, n.id) > (t.timestamp, t.id)
     ORDER BY n.timestamp, n.id LIMIT 1)
)
ORDER BY t.id, m.timestamp, m.id"""


_CJK_RANGES = (
    (0x4E00, 0x9FFF), (0x3400, 0x4DBF), (0x20000, 0x2A6DF), (0x3000, 0x303F), (0x3040, 0x309F),
    (0x30A0, 0x30FF), (0xAC00, 0xD7AF),
)


def _is_cjk(cp: int) -> bool:
    return any(lo <= cp <= hi for lo, hi in _CJK_RANGES)


def _non_operator_tokens(raw_query: str) -> list[str]:
    return [t for t in raw_query.split() if t.upper() not in _FTS_OPERATORS]


def _quote_fts_tokens(raw_query: str) -> str:
    """Quote each non-operator token (neutralising FTS5 special characters), keeping AND/OR/NOT."""
    return " ".join(
        tok if tok.upper() in _FTS_OPERATORS else '"' + tok.replace('"', '""') + '"' for tok in raw_query.split()
    )


def _like_params(term: str) -> list[str]:
    """One ``%term%`` bind per column of ``_LIKE_ANY_COLUMN_SQL``."""
    return [f"%{_escape_like(term)}%"] * 3


def _strip_cjk_wildcards(raw_query: str) -> str:
    """Drop the trailing prefix wildcard callers append for ASCII ("nimb" -> "nimb*").

    None of the CJK routes can honour that star: the trigram route
    quotes every token before MATCH (so ``*`` matches a literal asterisk) and
    LIKE has no ``*`` wildcard at all (only ``%``/``_``). Left in place, every
    CJK search arriving from the web/desktop search box — which appends the
    star to each unquoted token so partial English words match — searches for
    a term ending in a literal ``*`` and returns nothing (#90636). Only
    TRAILING stars go: a star written inside a quoted phrase is the user's
    own text, and a token that is ALL stars keeps its original form so it
    cannot degrade to a match-everything empty term.
    """
    if "*" not in raw_query:
        return raw_query
    stripped: list[str] = []
    for token in raw_query.split():
        if token.upper() in _FTS_OPERATORS:
            stripped.append(token)
        else:
            stripped.append(token.rstrip("*") or token)
    return " ".join(stripped) or raw_query


def _flatten_text(decoded: Any) -> str:
    """Multimodal part list -> joined text (or the placeholder); str passes through; else ''."""
    if isinstance(decoded, list):
        parts = [p.get("text", "") for p in decoded if isinstance(p, dict) and p.get("type") == "text"]
        return " ".join(t for t in parts if t).strip() or "[multimodal content]"
    return decoded if isinstance(decoded, str) else ""


def _search_select_sql(snippet_sql: str, from_sql: str, where: list[str], order_by: str, limit_sql: str, conn=None) -> str:
    """Display search orders by the projected timestamp; audit keeps physical clocks."""
    tail = _SEARCH_SELECT_TAIL
    if _displayed(where):
        stamp, join = search_timestamp_sql(conn)
        from_sql += join
        tail = tail.replace("m.timestamp", f"{stamp} AS timestamp")
        order_by = order_by.replace("m.timestamp", "timestamp")
    return f"""
            SELECT m.id, m.session_id, m.role,
                   {snippet_sql},
                   {tail}
            FROM {from_sql}
            JOIN sessions s ON s.id = m.session_id
            WHERE {' AND '.join(where)}
            {order_by}
            {limit_sql}
        """


def _displayed(where: list[str]) -> bool:
    """A display-scoped search (live and compaction-archived rows): one hit per message uid. Audit
    (``include_inactive``) and archive-scoped (``compacted_in_session``) reads stay raw."""
    return "(m.active = 1 OR m.compacted = 1)" in where


# A rewound row whose text survives nowhere else: compaction replaced it with a rewritten copy (same uid, different
# content; a demoted tool result's stub), live or archived by a later compaction. Undo rows and verbatim carried
# copies have no such twin.
SUPERSEDED_ORIGINAL_SQL = (
    "(m.active = 0 AND m.compacted = 0 AND m.message_uid IS NOT NULL AND EXISTS ("
    "SELECT 1 FROM messages twin WHERE twin.session_id = m.session_id AND twin.message_uid = m.message_uid "
    "AND twin.id <> m.id AND (twin.active = 1 OR twin.compacted = 1) AND twin.content IS NOT m.content))")


def _search_filter_clauses(
    where: list[str], params: list, *, include_inactive: bool, source_filter: Optional[list[str]],
    exclude_sources: Optional[list[str]], role_filter: Optional[list[str]],
    after_ts: Optional[int] = None, before_ts: Optional[int] = None,
    session_ids: Optional[list[str]] = None, compacted_in_session: str | list[str] | None = None,
    sender_scope: Optional[SenderScope] = None) -> None:
    """Append the visibility/source/role/session-start predicates every search route shares. Live
    rows (active=1) AND compaction-archived rows (compacted=1) are discoverable; only
    rewind/undo rows (active=0, compacted=0) are hidden. ``after_ts``/``before_ts`` bound
    ``sessions.started_at`` (inclusive / exclusive) and ``session_ids`` scopes to those
    sessions, both inside the query so LIMIT cannot be filled by out-of-scope hits. ``compacted_in_session``
    keeps only that session's rows that left its live transcript: compaction-archived rows plus
    superseded originals (``SUPERSEDED_ORIGINAL_SQL``)."""
    if compacted_in_session is not None:
        owners = [compacted_in_session] if isinstance(compacted_in_session, str) else compacted_in_session
        where.append(f"m.session_id IN ({','.join('?' for _ in owners) or 'NULL'}) "
                     f"AND (m.compacted = 1 OR {SUPERSEDED_ORIGINAL_SQL})")
        params.extend(owners)
    elif not include_inactive:
        where.append("(m.active = 1 OR m.compacted = 1)")
    # display_kind="hidden" rows are model-facing scaffolding the person never saw; a hit would confuse.
    where.append("COALESCE(m.display_kind, '') <> 'hidden'")
    if source_filter is not None:
        where.append(f"s.source IN ({','.join('?' for _ in source_filter)})")
        params.extend(source_filter)
    if exclude_sources is not None:
        where.append(f"s.source NOT IN ({','.join('?' for _ in exclude_sources)})")
        params.extend(exclude_sources)
    if role_filter:
        where.append(f"m.role IN ({','.join('?' for _ in role_filter)})")
        params.extend(role_filter)
    if after_ts is not None:
        where.append("s.started_at >= ?")
        params.append(int(after_ts))
    if before_ts is not None:
        where.append("s.started_at < ?")
        params.append(int(before_ts))
    if session_ids is not None:
        where.append(f"m.session_id IN ({','.join('?' for _ in session_ids) or 'NULL'})")
        params.extend(session_ids)
    if sender_scope is not None:
        clause, scope_params = sender_scope_sql(sender_scope)
        where.append(clause)
        params.extend(scope_params)


def _one_copy_terms(where: list[str], conn) -> list[str]:
    """The one-hit-per-message filter for the scope *where* selects; applied before LIMIT so copies can't fill it."""
    if not (shown := _displayed(where)) and not any(SUPERSEDED_ORIGINAL_SQL in term for term in where):
        return []
    # An undone message's archived copies are no hits either; without a uid lookup that check would rescan the session per match.
    return [search_representative_sql(conn, left_live=not shown), *([recall_visible_sql(conn)] if conn is not None and uid_source(conn) else [])]


_SEARCH_MESSAGE_RESULT_FIELDS = (
    "id", "session_id", "role", "snippet", "timestamp", "tool_name", "source", "model", "session_started", "context"
)


def _search_message_fields(fields: Optional[Collection[str]]) -> Optional[tuple[str, ...]]:
    """Validate and canonically order an optional result projection."""
    if fields is None:
        return None
    if isinstance(fields, str):
        raise TypeError("search fields must be a collection of field names, not a string")
    requested = set(fields)
    unknown = requested.difference(_SEARCH_MESSAGE_RESULT_FIELDS)
    if unknown:
        raise ValueError(f"unknown search result field(s): {', '.join(sorted(unknown))}")
    return tuple(field for field in _SEARCH_MESSAGE_RESULT_FIELDS if field in requested)


def fts_rebuild_status(holder: StoreHolder) -> Optional[dict[str, Any]]:
    """Deferred-rebuild progress ``{"pending", "total", "indexed", "percent"}`` or None. Reads
    via the pooled reader (not get_meta/self._lock) so search never blocks on the writer."""
    rows = holder._read_all("SELECT key, value FROM state_meta WHERE key IN (?, ?)",
                          ("fts_rebuild_high_water", "fts_rebuild_progress"))
    meta = {r["key"]: r["value"] for r in rows}
    high_water = meta.get("fts_rebuild_high_water")
    if high_water is None or int(high_water) <= 0:
        return None
    total, progress = int(high_water), int(meta.get("fts_rebuild_progress") or 0)
    return {"pending": True, "total": total, "indexed": progress, "percent": min(100, int(100 * progress / total))}


_BASE_BOUNDARY_SWEEP_SQL = (
    "INSERT INTO messages_fts(rowid, content, tool_name, tool_calls) "
    "SELECT m.id, CASE WHEN m.role = 'tool' THEN substr(COALESCE(m.content, ''), 1, ?) "
    "ELSE m.content END, m.tool_name, m.tool_calls FROM messages m WHERE m.id > ? AND m.id <= ? "
    "AND NOT EXISTS (SELECT 1 FROM messages_fts_docsize d WHERE d.id = m.id)"
)


_TRIGRAM_BOUNDARY_SWEEP_SQL = (
    "INSERT INTO messages_fts_trigram(rowid, content, tool_name) "
    "SELECT m.id, m.content, m.tool_name FROM messages m JOIN sessions s ON s.id = m.session_id "
    f"WHERE m.id > ? AND m.id <= ? AND m.role <> 'tool' AND {fts_trigram_session_sql('s')} "
    "AND NOT EXISTS (SELECT 1 FROM messages_fts_trigram_docsize d WHERE d.id = m.id)"
)


_CHUNK_INSERT_SQL = (
    "INSERT INTO messages_fts(rowid, content, tool_name, tool_calls) "
    "SELECT id, CASE WHEN role = 'tool' "
    f"THEN substr(COALESCE(content, ''), 1, {FTS_TOOL_CONTENT_PREFIX_CHARS}) "
    "ELSE content END, tool_name, tool_calls FROM messages WHERE id > ? AND id <= ?"
)


_TRIGRAM_CHUNK_INSERT_SQL = (
    "INSERT INTO messages_fts_trigram(rowid, content, tool_name) "
    "SELECT m.id, m.content, m.tool_name FROM messages m JOIN sessions s ON s.id = m.session_id "
    f"WHERE m.id > ? AND m.id <= ? AND m.role <> 'tool' AND {fts_trigram_session_sql('s')}"
)


def _backfill_progress(holder: StoreHolder, phase: str) -> Optional[_BackfillProgress]:
    """Messages at or below the rebuild high water, and how many of them the resume marker already
    covers (one scan per pass); None when the pass has nothing pending."""
    st = fts_rebuild_status(holder)
    if st is None:
        return None
    with holder._read_ctx() as conn:
        # ``+id`` keeps the planner off the rowid range: counting from a covering index reads
        # far fewer pages (1.97M messages, cold: 73 s on the table b-tree, 1.9 s here).
        total, done = conn.execute("SELECT COUNT(*), COALESCE(SUM(id <= ?), 0) FROM messages WHERE +id <= ?",
                                   (st["indexed"], st["total"])).fetchone()
    return _BackfillProgress(phase=phase, total=int(total), indexed=int(done))


_OPTIMIZE_CHUNK_ATTEMPTS = 3


_VACUUM_TICK_S = 1.0


_HOLDER_SCAN_INTERVAL_S = 2.0


def get_anchored_view(
    holder: StoreHolder, session_id: str, around_message_id: int, window: int = 5, bookend: int = 3,
    keep_roles: Optional[tuple[str, ...]] = ("user", "assistant"), *, exclude_rewound: bool = False) -> dict[str, Any]:
    """Anchored window (``get_messages_around``) plus session bookends, so one call yields the
    goal and the resolution of a long session. ``window`` is filtered to ``keep_roles``
    (None disables) EXCEPT the anchor; ``bookend_start`` / ``bookend_end`` are the
    first/last ``bookend`` non-empty-content messages with ids strictly outside the
    window (empty when it overlaps the head/tail). Empty result when the anchor isn't
    in the session."""
    bookend = max(bookend, 0)
    primitive = get_messages_around(holder, session_id, around_message_id, window=window, exclude_rewound=exclude_rewound)
    window_rows = primitive["window"]
    if not window_rows:
        return {"window": [], "messages_before": 0, "messages_after": 0, "bookend_start": [], "bookend_end": []}

    filtered_window = window_rows
    if keep_roles is not None:
        keep_set = set(keep_roles)
        filtered_window = [m for m in window_rows if m.get("id") == around_message_id or m.get("role") in keep_set]
    bookend_start_rows: list[Any] = []
    bookend_end_rows: list[Any] = []
    if bookend > 0:
        role_clause = "" if keep_roles is None else f" AND role IN ({','.join('?' for _ in keep_roles)})"
        role_params = [] if keep_roles is None else list(keep_roles)
        with holder._read_ctx() as conn:
            visible = f" AND {recall_visible_sql(conn)}" if exclude_rewound else ""

            def _bookend(op: str, boundary_id: int, order: str):
                return conn.execute(
                    f"SELECT m.* FROM messages m "
                    f"WHERE session_id = ? AND id {op} ?{role_clause}{visible} "
                    f"AND length(content) > 0 "
                    f"ORDER BY id {order} LIMIT ?",
                    (session_id, boundary_id, *role_params, bookend),
                ).fetchall()
            bookend_start_rows = _bookend("<", window_rows[0]["id"], "ASC")
            # End rows come back DESC for the LIMIT cap; flip to ASC.
            bookend_end_rows = list(reversed(_bookend(">", window_rows[-1]["id"], "DESC")))

    def _hydrate(row) -> dict[str, Any]:
        return _row_to_message_dict(holder, row, warn_context="get_anchored_view", summary_flag=False)
    return {
        "window": filtered_window, "messages_before": primitive["messages_before"],
        "messages_after": primitive["messages_after"],
        "bookend_start": [_hydrate(r) for r in bookend_start_rows],
        "bookend_end": [_hydrate(r) for r in bookend_end_rows],
    }


def _sanitize_fts5_query(query: str) -> str:
    """Sanitize user input for FTS5 MATCH (raw special characters raise): preserve paired
    quoted phrases, strip unmatched special characters, and quote hyphenated/dotted
    terms so FTS5 matches them as phrases (``chat-send``, ``P2.2``, ``my-app.config.ts``)."""
    # Cap before any regex processing so adversarial input stays bounded.
    query = query[:MAX_FTS5_QUERY_CHARS]

    # 1. Protect balanced quoted phrases via numbered placeholders (``"[^"]*"`` pairs
    # left-to-right without backtracking); a leftover unmatched quote becomes whitespace.
    _quoted_parts: list = []

    def _hold(m: re.Match[str]) -> str:
        _quoted_parts.append(m.group(0))
        return f"\x00Q{len(_quoted_parts) - 1}\x00"

    sanitized = _QUOTED_PHRASE_RE.sub(_hold, query).replace('"', " ")

    # 2. Strip FTS5-special characters (an unquoted ``TODO: fix`` parses as
    # ``column:term``). ``%`` is only spared for the CJK LIKE fallback.
    sanitized = _FTS5_SPECIAL_RE.sub(" ", sanitized)
    if "%" in sanitized and not _contains_cjk(sanitized):
        sanitized = sanitized.replace("%", " ")
    # 3. Collapse repeated * and drop leading * (prefix needs a char).
    sanitized = re.sub(r"\*+", "*", sanitized)
    sanitized = re.sub(r"(^|\s)\*", r"\1", sanitized)
    # 4. Drop dangling boolean operators at start/end (syntax errors).
    sanitized = re.sub(r"(?i)^(AND|OR|NOT)\b\s*", "", sanitized.strip())
    sanitized = re.sub(r"(?i)\s+(AND|OR|NOT)\s*$", "", sanitized.strip())
    # 5. Quote dotted/hyphenated/underscored terms in ONE pass (sequential passes
    # double-quote ``my-app.config``).
    sanitized = re.sub(r"\b(\w+(?:[._-]\w+)+)\b", r'"\1"', sanitized)
    # 6. Restore preserved quoted phrases.
    for i, quoted in enumerate(_quoted_parts):
        sanitized = sanitized.replace(f"\x00Q{i}\x00", quoted)
    return sanitized.strip()


def _contains_cjk(text: str) -> bool:
    return any(_is_cjk(ord(ch)) for ch in text)


def _count_cjk(text: str) -> int:
    return sum(1 for ch in text if _is_cjk(ord(ch)))


_PROGRESS_HANDLER_VM_STEPS = 10_000


class SearchDeadlineExceeded(sqlite3.OperationalError):
    """Raised when the cooperative SQLite progress handler interrupts a timed-out search."""


_OR_TOKEN_RE = re.compile(r'"[^"]+"\*?|\S+')
_OR_BARE_TOKEN_RE = re.compile(r"^[^\W_]+\*?$", re.UNICODE)


@contextmanager
def _progress_deadline(conn: sqlite3.Connection, deadline_monotonic: Optional[float]):
    """Attach a cooperative SQLite VM progress handler to abort queries past *deadline_monotonic*."""
    if deadline_monotonic is None:
        yield
        return
    if time.monotonic() >= deadline_monotonic:
        raise SearchDeadlineExceeded("session search deadline already expired before query start")

    def _check_deadline() -> int:
        return 1 if time.monotonic() >= deadline_monotonic else 0

    conn.set_progress_handler(_check_deadline, _PROGRESS_HANDLER_VM_STEPS)
    try:
        yield
    except sqlite3.OperationalError as exc:
        if "interrupted" in str(exc).lower() and time.monotonic() >= deadline_monotonic:
            raise SearchDeadlineExceeded(f"session search interrupted after deadline: {exc}") from exc
        raise
    finally:
        conn.set_progress_handler(None, 0)


def _quote_or_unit(token: str) -> Optional[str]:
    """Quote an FTS5 token for OR-relaxation so punctuation never triggers FTS5 syntax errors,
    while preserving valid quoted phrases, Unicode word stems, and trailing ``*`` wildcards."""
    stripped = token.strip()
    if not stripped or stripped == "*":
        return None
    if len(stripped) >= 3 and stripped[0] == '"' and stripped.endswith('"*'):
        inner = stripped[1:-2].strip()
        return stripped if inner else None
    if len(stripped) >= 2 and stripped[0] == '"' and stripped[-1] == '"':
        inner = stripped[1:-1].strip()
        return stripped if inner else None
    if _OR_BARE_TOKEN_RE.match(stripped):
        return stripped
    # Preserve trailing prefix wildcard outside quotes (`foo-bar*` -> `"foo-bar"*`).
    wildcard = stripped.endswith("*") and len(stripped) > 1
    stem = stripped[:-1] if wildcard else stripped
    if not stem:
        return None
    escaped = stem.replace('"', '""')
    return f'"{escaped}"*' if wildcard else f'"{escaped}"'


def _or_relaxed_query(query: str) -> Optional[str]:
    """The sanitized implicit-AND query rewritten as an any-term OR query, or ``None`` when
    relaxation does not apply: fewer than two searchable units (a single term cannot relax)
    or explicit ``OR``/``NOT`` (the caller expressed exact semantics). Quoted phrases (with
    optional trailing ``*``) stay whole units and punctuated tokens are FTS5-quoted so
    ``foo-bar baz:qux`` becomes ``"foo-bar" OR "baz:qux"``."""
    units: list[str] = []
    for raw_token in _OR_TOKEN_RE.findall(query):
        upper = raw_token.upper()
        if upper in {"OR", "NOT"}:
            return None
        if upper != "AND":
            quoted = _quote_or_unit(raw_token)
            if quoted is not None:
                units.append(quoted)
    return " OR ".join(units) if len(units) >= 2 else None


def _trigram_eligible_tokens(query: str) -> bool:
    """True when every non-operator token is >=3 chars: a shorter token produces no
    trigrams, and with FTS5's implicit AND one such token empties the whole MATCH."""
    tokens = _non_operator_tokens(query.strip('"').strip())
    return bool(tokens) and all(len(t) >= 3 for t in tokens)


def _has_short_cjk_token(raw_query: str) -> bool:
    """True when any non-operator CJK token has fewer than 3 CJK chars — the trigram
    tokenizer needs >=3 per token, so such a query must take the LIKE route."""
    return any(_count_cjk(t) < 3 for t in _non_operator_tokens(raw_query) if _contains_cjk(t))


def _trigram_route_ok(holder: StoreHolder, raw_query: str) -> bool:
    """Per-token CJK length gate for the trigram index: ``广西 OR 桂林 OR 漓江`` has 6
    CJK chars total but 2 per token, so trigram returns 0."""
    return (_count_cjk(raw_query) >= 3 and not _has_short_cjk_token(raw_query)
            and holder._trigram_available)


def _describe_search_path(holder: StoreHolder, query: str) -> str:
    """Best-effort name of the routing path a query takes (log-only)."""
    try:
        if holder._fts_stale:
            return "like_scan_fts_stale"
        sanitized = _sanitize_fts5_query(query or "")
        if not sanitized:
            return "empty"
        if not _contains_cjk(sanitized):
            return "fts5"
        raw = sanitized.strip('"').strip()
        return "trigram" if _trigram_route_ok(holder, raw) else "like_scan"
    except Exception:  # health: allow BLE001 -- the route is diagnostic; a failure reads unknown
        return "unknown"


def _fts_match_sql(table: str, match_query: str, order_by_sql: str, *, limit: int, offset: int,
                   conn=None, **filters) -> tuple[str, list]:
    """MATCH query + params against one FTS5 index joined to messages/sessions.

    For chronological sorts (``newest``/``oldest``), uses a two-phase materialized CTE so
    SQLite sorts only ``(m.id, timestamp, rank)`` and evaluates ``snippet()`` + reads full
    message columns ONLY on the final ``<= limit`` rows instead of every FTS match.
    """
    where = [f"{table} MATCH ?"]
    params: list = [match_query]
    _search_filter_clauses(where, params, **filters)
    displayed = _displayed(where)
    where.extend(_one_copy_terms(where, conn))
    params.extend([limit, offset])
    if order_by_sql != _FTS_RANK_ORDER_BY:
        ts_dir = "ASC" if "ASC" in order_by_sql else "DESC"
        stamp_expr, stamp_join = search_timestamp_sql(conn) if displayed else ("m.timestamp", "")
        cte_order = order_by_sql.replace("m.timestamp", "timestamp") if displayed else order_by_sql
        outer_tail = _SEARCH_SELECT_TAIL.replace("m.timestamp", "matched.msg_ts AS timestamp")
        sql = f"""
            WITH matched AS MATERIALIZED (
                SELECT m.id AS msg_id, {stamp_expr} AS timestamp, {stamp_expr} AS msg_ts, rank AS msg_rank
                FROM {table}
                JOIN messages m ON m.id = {table}.rowid{stamp_join}
                JOIN sessions s ON s.id = m.session_id
                WHERE {' AND '.join(where)}
                {cte_order}
                LIMIT ? OFFSET ?
            )
            SELECT m.id, m.session_id, m.role,
                   (SELECT snippet({table}, -1, '>>>', '<<<', '...', 40)
                    FROM {table}
                    WHERE {table}.rowid = matched.msg_id AND {table} MATCH ?) AS snippet,
                   {outer_tail}
            FROM matched
            JOIN messages m ON m.id = matched.msg_id
            JOIN sessions s ON s.id = m.session_id
            ORDER BY matched.msg_ts {ts_dir}, matched.msg_id {ts_dir}
        """
        params.append(match_query)
        return sql, params
    sql = _search_select_sql(
        f"snippet({table}, -1, '>>>', '<<<', '...', 40) AS snippet",
        f"{table}\n            JOIN messages m ON m.id = {table}.rowid", where, order_by_sql, "LIMIT ? OFFSET ?", conn,
    )
    return sql, params


class _FtsBackfillPending(Exception):
    """The search must use the original query against the messages, even on a trigram or relaxed retry."""


class _RankProbeIoerr(sqlite3.OperationalError):
    """A disk I/O error from the rank probe, carrying the corruption error it was diagnosing:
    ``_read_retrying_ioerr`` replays it as an IOERR, and ``_fts_match_read`` fails closed with the
    carried error once the retry budget is spent."""

    def __init__(self, ioerr: sqlite3.OperationalError, unattributed: sqlite3.DatabaseError):
        super().__init__(str(ioerr))
        self.unattributed = unattributed


def _attribute_ranked_corruption(
    conn: sqlite3.Connection, table: str, match_query: str, order_by_sql: str, exc: sqlite3.DatabaseError,
) -> sqlite3.DatabaseError:
    """The error to raise for a failed MATCH read: FTS5 runs ``ORDER BY rank`` in a nested sorter
    statement whose error SQLite masks to the primary code, so index damage bm25 reports as
    ``SQLITE_CORRUPT_VTAB`` arrives as bare ``SQLITE_CORRUPT`` and would latch the whole store.
    For that case only, re-ask the index on the same connection without the sort, which keeps the
    extended code. A disk I/O error from that probe raises ``_RankProbeIoerr`` for a replay; any other
    outcome keeps *exc*, so damage the index does not reproduce fails closed."""
    if order_by_sql != _FTS_RANK_ORDER_BY or getattr(exc, "sqlite_errorcode", None) != sqlite3.SQLITE_CORRUPT:
        return exc
    try:
        # bm25() is refused inside an aggregate, so stream the rows.
        for _ in conn.execute(f"SELECT bm25({table}) FROM {table} WHERE {table} MATCH ?", (match_query,)):
            pass
    except sqlite3.OperationalError as probe_exc:
        if _DISK_IO_ERROR_MARKER in str(probe_exc).lower():
            raise _RankProbeIoerr(probe_exc, exc) from probe_exc  # _read_retrying_ioerr replays the read
        logger.debug("%s rank-corruption probe could not run; keeping the original error", table, exc_info=True)
    except sqlite3.DatabaseError as probe_exc:
        if is_fts_scoped_corruption_error(probe_exc):
            logger.warning("%s ranked MATCH reported bare SQLITE_CORRUPT; the index alone reports %s, "
                           "so this is index damage, not a corrupt state.db", table, probe_exc)
            return probe_exc
        logger.debug("%s rank-corruption probe failed another way; keeping the original error", table, exc_info=True)
    return exc


def _fts_match_read(
    holder: StoreHolder, table: str, match_query: str, order_by_sql: str, *,
    deadline_monotonic: Optional[float] = None, **kwargs,
) -> list[dict[str, Any]]:
    """One MATCH read whose corruption error is attributed inside ``_read_retrying_ioerr``'s callback,
    before the storage-health latch sees it (see ``_attribute_ranked_corruption``). A probe IOERR that
    outlasts the retry budget is published and raised here as the original, unattributed error."""
    def read(conn: sqlite3.Connection) -> list[sqlite3.Row]:
        sql, params = _fts_match_sql(table, match_query, order_by_sql, conn=conn, **kwargs)
        with _progress_deadline(conn, deadline_monotonic):
            try:
                return conn.execute(sql, params).fetchall()
            except sqlite3.OperationalError:
                raise
            except sqlite3.DatabaseError as exc:
                attributed = _attribute_ranked_corruption(conn, table, match_query, order_by_sql, exc)
                if attributed is exc:
                    raise
                raise attributed from exc

    def read_indexed(conn: sqlite3.Connection) -> list[sqlite3.Row]:
        # The marker and MATCH must see the same snapshot. A rebuild can replace the index between reads.
        if _meta_row(conn, "fts_rebuild_high_water") is not None:
            raise _FtsBackfillPending
        return read(conn)

    try:
        # One snapshot for the failed read and its probe: a peer rebuild in between must not hide the damage.
        return [dict(row) for row in _in_one_read(holder, read_indexed)]
    except _RankProbeIoerr as exc:
        # The probe's IOERR outlasted the retry budget: the corruption it was diagnosing stays unattributed,
        # so it fails closed as the read reported it.
        note_storage_error(holder.db_path, exc.unattributed)
        raise exc.unattributed from exc


def _detach_fts_for_search(holder: StoreHolder, exc: sqlite3.DatabaseError) -> bool:
    """``_enter_fts_fail_open`` for a search read. A read-only handle cannot write the stale
    breadcrumb: it stops using the indexes for its own lifetime only. Nothing is persisted, so the
    damage stays on disk until a writable handle reaches it (a search or a write that hits it detaches
    the index for repair) or ``optimize-storage`` rebuilds."""
    if not holder.read_only:
        return _enter_fts_fail_open(holder, exc)
    if not holder._fts_enabled or not is_fts_scoped_corruption_error(exc):
        return False
    logger.warning("FTS search on a read-only handle hit index damage (%s); this handle answers from canonical "
                   "rows. A writable handle that hits it detaches the index for repair, or run `hermes sessions optimize-storage`.",
                   exc)
    _mark_fts_detached(holder)
    return True


def _store_unreadable(exc: sqlite3.OperationalError) -> bool:
    """The store could not be read (busy, disk trouble), as opposed to a query FTS5 rejects, which
    SQLite reports as plain ``SQLITE_ERROR``. The code decides: the text repeats the query's words."""
    code = getattr(exc, "sqlite_errorcode", None)
    return code is not None and code & 0xFF != sqlite3.SQLITE_ERROR


def _match_rows(holder: StoreHolder, table: str, match_query: str, order_by_sql: str, *, fail_open: Optional[str] = None,
                operational_debug: Optional[str] = None, deadline_monotonic: Optional[float] = None,
                **kwargs) -> Optional[list[dict[str, Any]]]:
    """Run one MATCH against *table*; ``None`` when the query cannot execute (tokenizer /
    syntax) and, with *fail_open*, after a corruption-class ``DatabaseError`` detached the
    derived indexes; the caller decides the fallback. A live search never runs the unbounded
    rebuild. An unreadable store and deadlines and other ``DatabaseError``s propagate."""
    try:
        return _fts_match_read(holder, table, match_query, order_by_sql,
                               deadline_monotonic=deadline_monotonic, **kwargs)
    except SearchDeadlineExceeded:
        raise
    except sqlite3.OperationalError as exc:
        if _store_unreadable(exc):
            raise  # not a tokenizer/syntax miss: falling back would report "no matches"
        if operational_debug:
            logger.debug(operational_debug, exc_info=True)
        return None
    except sqlite3.DatabaseError as exc:
        if fail_open is None or not _detach_fts_for_search(holder, exc):
            raise
        logger.warning(
            "%s FTS search hit a corruption error (%s); detached FTS and falling back to canonical LIKE.",
            fail_open, exc)
        return None


def _like_rows(
    holder: StoreHolder, where: list[str], params: list, *, order_by: str, limit_sql: str,
    deadline_monotonic: Optional[float] = None,
) -> list[dict[str, Any]]:
    """Canonical-table LIKE scan; ``params[0]`` is the snippet anchor term."""

    def read(conn: sqlite3.Connection) -> list[sqlite3.Row]:
        terms = [*where, *_one_copy_terms(where, conn)]
        sql = _search_select_sql(_LIKE_SNIPPET_SQL, "messages m", terms, order_by, limit_sql, conn)
        with _progress_deadline(conn, deadline_monotonic):
            return conn.execute(sql, params).fetchall()

    return [dict(row) for row in holder._read_retrying_ioerr(read)]


def _compile_like_boolean_query(query: str) -> tuple[str, list[Any], Optional[str]]:
    """Compile the supported FTS boolean subset into LIKE predicates: terms within an OR
    group are ANDed (FTS5's implicit conjunction) and ``NOT`` negates the next term."""
    groups: list[list[tuple[str, bool]]] = [[]]
    negate_next = False
    for raw_token in _LIKE_TOKEN_RE.findall(query):
        operator = raw_token.upper()
        if operator == "OR":
            if groups[-1]:
                groups.append([])
            negate_next = False
            continue
        if operator in {"AND", "NEAR"}:
            continue
        if operator == "NOT":
            negate_next = True
            continue
        term = raw_token.strip('"').strip("*").strip()
        if term:
            groups[-1].append((term, negate_next))
            negate_next = False

    compiled_groups: list[str] = []
    params: list[Any] = []
    snippet_term: Optional[str] = None
    for group in groups:
        if not group or not any(not negated for _, negated in group):
            continue
        clauses: list[str] = []
        for term, negated in group:
            clauses.append(f"NOT {_LIKE_COALESCED_COLUMN_SQL}" if negated else _LIKE_COALESCED_COLUMN_SQL)
            params.extend(_like_params(term))
            if snippet_term is None and not negated:
                snippet_term = term
        compiled_groups.append(f"({' AND '.join(clauses)})")
    return " OR ".join(compiled_groups), params, snippet_term


def _search_messages_like_fallback(
    holder: StoreHolder, query: str, *, limit: int, offset: int, sort: Optional[str],
    deadline_monotonic: Optional[float] = None, **filters,
) -> list[dict[str, Any]]:
    """Search canonical messages via LIKE (stale FTS or explicitly session-scoped fallback)."""
    predicate, params, snippet_term = _compile_like_boolean_query(query)
    if not predicate or snippet_term is None:
        return []
    where = [f"({predicate})"]
    _search_filter_clauses(where, params, **filters)
    order = "ASC" if isinstance(sort, str) and sort.strip().lower() == "oldest" else "DESC"
    return _like_rows(holder, where, [snippet_term, *params, limit, offset],
                      order_by=f"ORDER BY m.timestamp {order}, m.id {order}", limit_sql="LIMIT ? OFFSET ?",
                      deadline_monotonic=deadline_monotonic)


def _refresh_fts_stale_state(holder: StoreHolder) -> None:
    """Observe fail-open initiated by another process sharing state.db."""
    if holder._fts_stale or not holder._fts_enabled:
        return
    try:
        stale = holder._read_one("SELECT 1 FROM state_meta WHERE key = ? LIMIT 1", (FTS_STALE_KEY,))
    except sqlite3.Error:
        return
    if stale is not None:
        _mark_fts_detached(holder)


def _finalize_search_matches(
    holder: StoreHolder, matches: list[dict[str, Any]], result_fields: Optional[Collection[str]] = None) -> list[dict[str, Any]]:
    """Attach neighboring messages in bounded batches, only when context is requested."""
    if result_fields is None or "context" in result_fields:
        for start in range(0, len(matches), 500):
            batch = matches[start:start + 500]
            contexts = {match["id"]: [] for match in batch}
            try:
                sql = _CONTEXT_WINDOW_SQL.format(ids=",".join("?" for _ in contexts))
                with holder._read_ctx() as conn:
                    rows = conn.execute(sql, list(contexts)).fetchall()
                for row in rows:
                    contexts[row["match_id"]].append(row)
            except Exception:  # health: allow BLE001 -- context is optional; a failed read drops it
                contexts = {}
            for match in batch:
                try:
                    match["context"] = [
                        {"role": row["role"], "content": _flatten_text(_decode_content(row["content"]))[:200]}
                        for row in contexts.get(match["id"], [])]
                except Exception:  # health: allow BLE001 -- an undecodable context is empty
                    match["context"] = []
    # No route selects full content; the pop guards any future one that does.
    for match in matches:
        match.pop("content", None)
    if result_fields is not None:
        matches = [{field: match[field] for field in result_fields if field in match} for match in matches]
    return matches


@contextmanager
def _search_admission(holder: StoreHolder):
    """Hold one of the file's search permits around a message search, so long searches leave pooled readers for
    ordinary reads. No permit is needed by a handle that never borrows a pooled reader (read-only, non-WAL), or by a
    thread that already holds one: its search reads on that reader, and waiting for a permit while holding it could
    leave the admitted searches without a reader to run on."""
    if not holder._wal_active or holder.read_only or getattr(holder._thread_read_conn, "conn", None) is not None:
        yield
        return
    with holder._read_budget.search_permits:
        yield


def search_messages(
    holder: StoreHolder, query: str, source_filter: list[str] | None = None, exclude_sources: list[str] | None = None,
    role_filter: list[str] | None = None, limit: int = 20, offset: int = 0, sort: str | None = None,
    include_inactive: bool = False, fields: Optional[Collection[str]] = None,
    after_ts: Optional[int] = None, before_ts: Optional[int] = None, session_ids: Optional[list[str]] = None,
    compacted_in_session: str | list[str] | None = None,
    sender_scope: Optional[SenderScope] = None,
    allow_or_relax: bool = True,
    deadline_monotonic: Optional[float] = None,
    search_meta: Optional[dict[str, Any]] = None,
) -> list[dict[str, Any]]:
    """:meth:`_search_messages_impl` plus one log line per slow search with the true routing
    path taken. Threshold HERMES_SEARCH_SLOW_MS (default 1000; 0 logs every call)."""
    started = time.time()
    searching_from = None
    rows = None
    meta: dict[str, Any] = search_meta if search_meta is not None else {}
    try:
        with _search_admission(holder):
            searching_from = time.time()
            rows = _search_messages_impl(
                holder, query, source_filter=source_filter, exclude_sources=exclude_sources, role_filter=role_filter,
                limit=limit, offset=offset, sort=sort, include_inactive=include_inactive, fields=fields,
                after_ts=after_ts, before_ts=before_ts, session_ids=session_ids,
                compacted_in_session=compacted_in_session, sender_scope=sender_scope,
                allow_or_relax=allow_or_relax, deadline_monotonic=deadline_monotonic, search_meta=meta)
        return rows
    finally:
        # The slow-search line times the search itself; the wait for admission is reported beside it, so a fast
        # query that queued behind long ones is not logged as a slow query.
        ended = time.time()
        elapsed_ms = (ended - (searching_from or ended)) * 1000.0
        waited_ms = ((searching_from or ended) - started) * 1000.0
        if elapsed_ms >= _search_slow_ms():
            executed_path = meta.get("path") or _describe_search_path(holder, query)
            logger.info("slow session search: path=%s elapsed=%.0fms admission_wait=%.0fms rows=%s query=%r",
                        executed_path, elapsed_ms, waited_ms,
                        len(rows) if rows is not None else "err", query[: 200])


def _search_messages_stale(
    holder: StoreHolder, query: str, limit: int, offset: int, sort: Optional[str],
    filters: Mapping[str, Any], result_fields: Optional[tuple[str, ...]], *,
    allow_or_relax: bool = True, deadline_monotonic: Optional[float] = None,
    search_meta: Optional[dict[str, Any]] = None,
) -> list[dict[str, Any]]:
    """Search canonical rows while FTS is detached. Latin retries use this path on the
    triggering and later requests: exact terms, then any term on a miss. A triggering
    CJK trigram failure uses the separate any-term fallback in _search_cjk."""
    if search_meta is not None:
        search_meta["path"] = "like_scan_fts_stale"
    matches = _search_messages_like_fallback(
        holder, query, limit=limit, offset=offset, sort=sort,
        deadline_monotonic=deadline_monotonic, **filters)
    relaxed = None if (matches or not allow_or_relax or _contains_cjk(query)) else _or_relaxed_query(query)
    if relaxed is not None:
        matches = _search_messages_like_fallback(
            holder, relaxed, limit=limit, offset=offset, sort=sort,
            deadline_monotonic=deadline_monotonic, **filters)
        if matches and search_meta is not None:
            search_meta["relaxed_from"] = query
            search_meta["relaxed_query"] = relaxed
            search_meta["path"] = "like_scan_fts_stale_or_relaxed"
    return _finalize_search_matches(holder, matches, result_fields=result_fields)


class _SearchFilters(TypedDict):
    include_inactive: bool
    source_filter: list[str] | None
    exclude_sources: list[str] | None
    role_filter: list[str] | None
    after_ts: Optional[int]
    before_ts: Optional[int]
    session_ids: Optional[list[str]]
    compacted_in_session: str | list[str] | None
    sender_scope: Optional[SenderScope]


class _SearchRoute(_SearchFilters):
    order_by_sql: str
    limit: int
    offset: int


_active_search_opts: ContextVar[
    Optional[tuple[bool, Optional[float], Optional[dict[str, Any]], str, Optional[str]]]
] = ContextVar("_active_search_opts", default=None)


def _search_messages_impl(
    holder: StoreHolder, query: str, source_filter: list[str] | None = None, exclude_sources: list[str] | None = None,
    role_filter: list[str] | None = None, limit: int = 20, offset: int = 0, sort: str | None = None,
    include_inactive: bool = False, fields: Optional[Collection[str]] = None,
    after_ts: Optional[int] = None, before_ts: Optional[int] = None, session_ids: Optional[list[str]] = None,
    compacted_in_session: str | list[str] | None = None,
    sender_scope: Optional[SenderScope] = None,
    allow_or_relax: bool = True,
    deadline_monotonic: Optional[float] = None,
    search_meta: Optional[dict[str, Any]] = None,
) -> list[dict[str, Any]]:
    """FTS5 search across session messages (keywords, ``"phrases"``, AND/OR/NOT, ``prefix*``).
    Returns snippet + session metadata + 1-message context per hit; ``fields`` selects a
    projection. ``sort``: None = BM25 rank; "newest"/"oldest" = timestamp then rank (the
    CJK LIKE fallback ignores it). Rewound rows (``active=0, compacted=0``) are excluded
    by default; compaction-archived rows ARE included; ``include_inactive`` = every row.
    ``after_ts``/``before_ts`` bound ``sessions.started_at`` on every route (FTS5, CJK,
    trigram, LIKE fallback); so does ``session_ids`` (search
    inside those sessions only)."""
    meta = search_meta if search_meta is not None else {}
    result_fields = _search_message_fields(fields)
    if not query or not query.strip():
        meta["path"] = "empty"
        return []
    if compacted_in_session is not None and not isinstance(compacted_in_session, str):
        return _search_left_live_pages(
            holder, query, compacted_in_session, limit=limit, offset=offset, sort=sort, fields=fields,
            include_inactive=include_inactive, source_filter=source_filter, exclude_sources=exclude_sources,
            role_filter=role_filter, after_ts=after_ts, before_ts=before_ts, session_ids=session_ids,
            sender_scope=sender_scope, allow_or_relax=allow_or_relax,
            deadline_monotonic=deadline_monotonic, search_meta=meta)
    # Only an inactive row can have left a session's live transcript. In-session search asks once per lineage
    # segment, and each full-text query below visits every match in the store before the session filter applies.
    if compacted_in_session is not None and holder._read_one(
            "SELECT 1 FROM messages WHERE session_id = ? AND active = 0 LIMIT 1", (compacted_in_session,)) is None:
        return []
    raw_input_query = query
    query = _sanitize_fts5_query(query)
    if not query:
        meta["path"] = "empty"
        return []
    filters: _SearchFilters = {
        "include_inactive": include_inactive,
        "source_filter": source_filter,
        "exclude_sources": exclude_sources,
        "role_filter": role_filter,
        "after_ts": after_ts,
        "before_ts": before_ts,
        "session_ids": session_ids,
        "compacted_in_session": compacted_in_session,
        "sender_scope": sender_scope,
    }
    _refresh_fts_stale_state(holder)
    try:
        try:
            if holder._fts_stale:
                return _search_messages_stale(
                    holder, query, limit, offset, sort, filters, result_fields,
                    allow_or_relax=allow_or_relax, deadline_monotonic=deadline_monotonic, search_meta=meta)
            if not holder._fts_enabled:
                meta["path"] = "fts_disabled"
                return []

            order_by_sql = _FTS_ORDER_BY.get(sort.strip().lower() if isinstance(sort, str) else None, _FTS_RANK_ORDER_BY)
            route: _SearchRoute = {
                "order_by_sql": order_by_sql,
                "limit": limit,
                "offset": offset,
                "include_inactive": include_inactive,
                "source_filter": source_filter,
                "exclude_sources": exclude_sources,
                "role_filter": role_filter,
                "after_ts": after_ts,
                "before_ts": before_ts,
                "session_ids": session_ids,
                "compacted_in_session": compacted_in_session,
                "sender_scope": sender_scope,
            }
            opts_token = _active_search_opts.set((allow_or_relax, deadline_monotonic, meta, raw_input_query, sort))
            try:
                matches = _search_indexed(holder, query, route)
            finally:
                _active_search_opts.reset(opts_token)
            if not matches and holder._fts_stale:
                # A retry or primary read detached the indexes: answer as every later request on this store will.
                return _search_messages_stale(
                    holder, query, limit, offset, sort, filters, result_fields,
                    allow_or_relax=allow_or_relax, deadline_monotonic=deadline_monotonic, search_meta=meta)
            return _finalize_search_matches(holder, matches, result_fields=result_fields)
        except _FtsBackfillPending:
            # Apply filters and pagination once over all rows in a rebuilding store.
            return _search_messages_stale(
                holder, query, limit, offset, sort, filters, result_fields,
                allow_or_relax=allow_or_relax, deadline_monotonic=deadline_monotonic, search_meta=meta)
    except SearchDeadlineExceeded:
        meta["path"] = "timeout"
        meta["timed_out"] = True
        logger.warning("session search aborted by SQLite progress handler deadline (query=%r)", raw_input_query[:200])
        return []


def _left_live_attempts(
    holder: StoreHolder, query: str, filters: Mapping[str, Any], *, allow_or_relax: bool = True,
) -> Optional[list[tuple[str, str]]]:
    """The (index, MATCH) sequence ``_search_indexed`` tries for one session, each step only when the previous
    matched nothing; None when a stored-row scan answers, which the session index already bounds."""
    if filters["role_filter"] and "tool" in filters["role_filter"]:
        return None
    _refresh_fts_stale_state(holder)
    if holder._fts_stale or not holder._fts_enabled:
        return None
    if _contains_cjk(query):
        raw = _strip_cjk_wildcards(query).strip('"').strip()
        unindexed = any(src in FTS_TRIGRAM_EXCLUDED_SOURCES for src in filters["source_filter"] or ())
        return [("messages_fts_trigram", _quote_fts_tokens(raw))] if _trigram_route_ok(holder, raw) and not unindexed else None
    attempts = [("messages_fts", query)]
    if holder._trigram_available and _trigram_eligible_tokens(query):
        attempts.append(("messages_fts_trigram", _quote_fts_tokens(query.strip('"').strip())))
    if allow_or_relax and (relaxed := _or_relaxed_query(query)) is not None:
        attempts.append(("messages_fts", relaxed))
    return attempts


def _search_left_live_pages(
    holder: StoreHolder, query: str, owners: list[str], *, limit: int, offset: int,
    sort: Optional[str], fields: Optional[Collection[str]],
    allow_or_relax: bool = True, deadline_monotonic: Optional[float] = None,
    search_meta: Optional[dict[str, Any]] = None, **filters,
) -> list[dict[str, Any]]:
    """``compacted_in_session`` for several sessions: each one's own page, joined in the given order. A MATCH visits
    every hit in the store before the session filter, so one ranked pass serves all the sessions instead of one each."""
    meta = search_meta if search_meta is not None else {}
    owners = [sid for sid in owners if holder._read_one(
        "SELECT 1 FROM messages WHERE session_id = ? AND active = 0 LIMIT 1", (sid,)) is not None]
    sanitized = _sanitize_fts5_query(query)
    attempts = (
        _left_live_attempts(holder, sanitized, filters, allow_or_relax=allow_or_relax)
        if sanitized and len(owners) > 1 and limit >= 0 else None
    )
    order_by = _FTS_ORDER_BY.get(sort.strip().lower() if isinstance(sort, str) else None, _FTS_RANK_ORDER_BY)

    def read(conn: sqlite3.Connection) -> dict[str, list[dict[str, Any]]]:
        if _meta_row(conn, "fts_rebuild_high_water") is not None:
            raise _FtsBackfillPending
        pages: dict[str, list[dict[str, Any]]] = {}
        with _progress_deadline(conn, deadline_monotonic):
            for table, match_query in attempts or ():
                if not (waiting := [sid for sid in owners if sid not in pages]):
                    break
                where, params = [f"{table} MATCH ?"], [match_query]
                _search_filter_clauses(where, params, compacted_in_session=waiting, **filters)
                where.extend(_one_copy_terms(where, conn))
                source = f"{table} JOIN messages m ON m.id = {table}.rowid"
                ranked: dict[str, list[int]] = {}
                unfilled = len(waiting)
                for row in conn.execute(f"SELECT m.id, m.session_id FROM {source} JOIN sessions s ON s.id = m.session_id "
                                        f"WHERE {' AND '.join(where)} {order_by}", params):
                    ids = ranked.setdefault(row[1], [])
                    ids.append(row[0])
                    if len(ids) == offset + limit and not (unfilled := unfilled - 1):
                        break  # rows arrive in page order: every page is full
                chosen = {sid: page for sid, ids in ranked.items() if (page := ids[offset:offset + limit])}
                wanted = [i for page in chosen.values() for i in page]
                # Snippets only for the rows a page keeps.
                rows = {row["id"]: dict(row) for start in range(0, len(wanted), 500) for row in conn.execute(_search_select_sql(
                    f"snippet({table}, -1, '>>>', '<<<', '...', 40) AS snippet", source,
                    [f"{table} MATCH ?", f"{table}.rowid IN ({','.join('?' for _ in wanted[start:start + 500])})"], "", ""),
                    (match_query, *wanted[start:start + 500]))}
                pages.update({sid: [rows[i] for i in page] for sid, page in chosen.items()})
        return pages

    def attempt(conn: sqlite3.Connection) -> Optional[dict[str, list[dict[str, Any]]]]:
        try:
            return read(conn)
        except SearchDeadlineExceeded:
            raise
        except (sqlite3.DatabaseError, _FtsBackfillPending):
            # Not judged here: the per-session reads below attribute index damage before the storage-health latch.
            logger.debug("grouped left-live search failed; searching each session", exc_info=True)
            return None

    try:
        if attempts is not None and (pages := _in_one_read(holder, attempt)) is not None:
            meta["path"] = "fts5_left_live_grouped"
            return _finalize_search_matches(holder, [row for sid in owners for row in pages.get(sid, ())],
                                            result_fields=_search_message_fields(fields))
    except SearchDeadlineExceeded:
        meta["path"] = "timeout"
        meta["timed_out"] = True
        logger.warning("grouped left-live search aborted by SQLite progress handler deadline (query=%r)", query[:200])
        return []
    return [row for sid in owners for row in _search_messages_impl(
        holder, query, limit=limit, offset=offset, sort=sort, fields=fields, compacted_in_session=sid,
        allow_or_relax=allow_or_relax, deadline_monotonic=deadline_monotonic, search_meta=meta, **filters)]


def _search_indexed(holder: StoreHolder, query: str, route: _SearchRoute) -> list[dict[str, Any]]:
    opts = _active_search_opts.get()
    if opts is not None:
        allow_or_relax, deadline_monotonic, meta, raw_input_query, sort = opts
        if meta is None:
            meta = {}
    else:
        allow_or_relax, deadline_monotonic, meta, raw_input_query, sort = True, None, {}, query, None
    role_filter, source_filter = route["role_filter"], route["source_filter"]
    limit, offset = route["limit"], route["offset"]
    filters: _SearchFilters = {
        "include_inactive": route["include_inactive"],
        "source_filter": source_filter,
        "exclude_sources": route["exclude_sources"],
        "role_filter": role_filter,
        "after_ts": route["after_ts"],
        "before_ts": route["before_ts"],
        "session_ids": route["session_ids"],
        "compacted_in_session": route["compacted_in_session"],
        "sender_scope": route["sender_scope"],
    }
    # Tool rows and FTS_TRIGRAM_EXCLUDED_SOURCES sessions are excluded from the trigram
    # index (see FTS_TRIGRAM_SQL); ``messages_fts`` DOES index tool rows (8 KiB prefix +
    # tool_name + tool_calls), so tool searches always run FTS5 first and only fall back
    # to full-body LIKE when explicitly scoped to ``session_ids`` or ``compacted_in_session``.
    wants_unindexed_trigram = (bool(role_filter) and "tool" in role_filter) or (
        bool(source_filter) and any(src in FTS_TRIGRAM_EXCLUDED_SOURCES for src in source_filter))
    is_cjk = _contains_cjk(query)
    if is_cjk:
        matches = _search_cjk(
            holder, query, wants_unindexed_trigram, route,
            deadline_monotonic=deadline_monotonic, search_meta=meta)
    else:
        meta["path"] = "fts5"
        try:
            matches = _fts_match_read(
                holder, "messages_fts", query, deadline_monotonic=deadline_monotonic, **route)
        except SearchDeadlineExceeded:
            raise
        except sqlite3.OperationalError as exc:
            if _store_unreadable(exc):
                raise  # "could not search", never "no matches"
            meta["path"] = "fts5_syntax_error"
            return []  # FTS5 syntax error despite sanitization
        except sqlite3.DatabaseError as exc:
            if not _detach_fts_for_search(holder, exc):
                raise
            return []

    # Full-body LIKE supplement for explicit tool-role searches ONLY when scoped to explicit
    # ``session_ids`` or ``compacted_in_session`` (bounded session set; merges indexed prefix hits
    # and deep matches past the 8 KiB FTS tool prefix BEFORE sorting and paginating so newer deep
    # rows are never masked and pagination never duplicates rows across offsets).
    if not is_cjk and role_filter and "tool" in role_filter and (route["session_ids"] or route["compacted_in_session"]):
        fetch_n = limit + offset
        fts_full = matches
        if offset > 0 or len(matches) < limit:
            try:
                fts_route: _SearchRoute = {**route, "limit": fetch_n, "offset": 0}
                fts_full = _fts_match_read(
                    holder, "messages_fts", query, deadline_monotonic=deadline_monotonic,
                    **fts_route,
                )
            except SearchDeadlineExceeded:
                raise
            except sqlite3.DatabaseError:
                fts_full = matches
        like_hits = _search_messages_like_fallback(
            holder, query, limit=fetch_n, offset=0, sort=sort,
            deadline_monotonic=deadline_monotonic, **filters)
        if like_hits:
            merged_by_id: dict[int, dict[str, Any]] = {}
            for row in fts_full:
                merged_by_id[row["id"]] = row
            added_deep = False
            for row in like_hits:
                if row["id"] not in merged_by_id:
                    merged_by_id[row["id"]] = row
                    added_deep = True
            combined = list(merged_by_id.values())
            sort_key = sort.strip().lower() if isinstance(sort, str) else "relevance"
            if sort_key in ("newest", "oldest"):
                combined.sort(
                    key=lambda r: (float(r.get("timestamp") or 0.0), int(r["id"])),
                    reverse=(sort_key == "newest"),
                )
            matches = combined[offset : offset + limit]
            if added_deep or not fts_full:
                meta["path"] = "like_scoped_tool"

    # Deferred-rebuild supplement: while the backfill is pending the FTS indexes miss
    # the (progress, high_water] gap; top up with a bounded LIKE scan so old messages
    # never vanish mid-rebuild. Cost decays to zero as the backfill advances.
    if fts_rebuild_status(holder) is not None and len(matches) < limit:
        try:
            gap_matches = _search_unindexed_gap(
                holder, query, limit - len(matches),
                deadline_monotonic=deadline_monotonic, **filters)
            seen_ids = {m["id"] for m in matches}
            matches.extend(m for m in gap_matches if m["id"] not in seen_ids)
        except SearchDeadlineExceeded:
            raise
        except sqlite3.OperationalError as exc:
            logger.debug("Unindexed-gap supplement skipped: %s", exc)

    # unicode61 puts no boundary between Latin and adjacent CJK ("修改youer服务端" is
    # one token, so MATCH "youer" misses). On a zero-result Latin miss retry the
    # trigram index (>=3-char tokens). Gated on a miss so hits keep their ranking ("cat"
    # may then match "concatenate"). Skipped for tool-only searches (trigram excludes tool
    # rows), while mixed role filters like ["user", "tool"] still benefit for non-tool roles.
    if not matches and not is_cjk and not (bool(role_filter) and set(role_filter) == {"tool"}):
        fb_query = _quote_fts_tokens(query.strip('"').strip())
        if holder._trigram_available and _trigram_eligible_tokens(query):
            trigram_matches = _match_rows(
                holder, "messages_fts_trigram", fb_query, fail_open="Trigram",
                deadline_monotonic=deadline_monotonic, **route)
            if trigram_matches:
                matches = trigram_matches
                meta["path"] = "trigram"

    # OR-relaxed retry (only when caller permits per-store relaxation; multi-store search
    # runs global strict-AND across all authorized stores first before any OR pass).
    if not matches and allow_or_relax and not is_cjk and not holder._fts_stale:
        relaxed = _or_relaxed_query(query)
        if relaxed is not None:
            or_matches = _match_rows(
                holder, "messages_fts", relaxed, fail_open="OR-relaxed",
                operational_debug="OR-relaxed FTS retry failed; keeping empty result",
                deadline_monotonic=deadline_monotonic, **route)
            if or_matches:
                matches = or_matches
                meta["path"] = "fts5_or_relaxed"
                meta["relaxed_from"] = raw_input_query
                meta["relaxed_query"] = relaxed
    return matches


def _search_cjk(
    holder: StoreHolder, query: str, wants_unindexed_rows: bool, route: _SearchRoute, *,
    deadline_monotonic: Optional[float] = None, search_meta: Optional[dict[str, Any]] = None,
) -> list[dict[str, Any]]:
    """CJK routing: the unicode61 table splits CJK into single characters (false positives,
    missed phrases). Trigram serves >=3 CJK chars per token unless the query wants rows it
    excludes (role='tool', cron/subagent/kanban sources); everything else is a LIKE substring scan
    with one clause per non-operator token so "广西 OR 桂林 OR 漓江" matches each term."""
    raw_query = _strip_cjk_wildcards(query).strip('"').strip()
    match_query = _quote_fts_tokens(raw_query)
    if _trigram_route_ok(holder, raw_query) and not wants_unindexed_rows:
        matches = _match_rows(
            holder, "messages_fts_trigram", match_query, fail_open="Trigram",
            deadline_monotonic=deadline_monotonic, **route)
        if matches is not None:
            if search_meta is not None:
                search_meta["path"] = "trigram"
            return matches
    # Tool-role CJK queries without explicit session_ids/compacted_in_session must NOT trigger an
    # unscoped full-table LIKE scan: query the base `messages_fts` index instead and restrict
    # full-body LIKE to explicitly scoped sessions.
    role_filter = route["role_filter"]
    if role_filter and "tool" in role_filter and not (route["session_ids"] or route["compacted_in_session"]):
        if search_meta is not None:
            search_meta["path"] = "fts5_cjk_tool"
        fts_hits = _match_rows(
            holder, "messages_fts", match_query, fail_open="CJK tool FTS",
            deadline_monotonic=deadline_monotonic, **route)
        return fts_hits or []
    if search_meta is not None:
        search_meta["path"] = "like_scan_cjk"
    non_op_tokens = _non_operator_tokens(raw_query) or [raw_query]
    like_params: list = [p for tok in non_op_tokens for p in _like_params(tok)]
    like_where = [f"({' OR '.join([_LIKE_ANY_COLUMN_SQL] * len(non_op_tokens))})"]
    _search_filter_clauses(
        like_where,
        like_params,
        include_inactive=route["include_inactive"],
        source_filter=route["source_filter"],
        exclude_sources=route["exclude_sources"],
        role_filter=route["role_filter"],
        after_ts=route["after_ts"],
        before_ts=route["before_ts"],
        session_ids=route["session_ids"],
        compacted_in_session=route["compacted_in_session"],
        sender_scope=route["sender_scope"],
    )
    # instr() for the snippet uses the first search token.
    return _like_rows(
        holder, like_where, [non_op_tokens[0], *like_params, route["limit"], route["offset"]],
        order_by="ORDER BY m.timestamp DESC, m.id DESC", limit_sql="LIMIT ? OFFSET ?",
        deadline_monotonic=deadline_monotonic)


def _search_unindexed_gap(
    holder: StoreHolder, fts_query: str, limit: int, *,
    deadline_monotonic: Optional[float] = None, **filters,
) -> list[dict[str, Any]]:
    """LIKE-scan ids in (fts_rebuild_progress, fts_rebuild_high_water] — rows the deferred
    rebuild hasn't indexed yet. The FTS query degrades to AND-joined substring terms
    (quoted phrases kept whole): recall-over-precision mid-rebuild."""
    status = fts_rebuild_status(holder)
    if status is None or limit <= 0:
        return []
    terms = [tok for tok in (t.strip('"').strip("*").strip() for t in _LIKE_TOKEN_RE.findall(fts_query))
             if tok and tok.upper() not in _LIKE_SKIP_TOKENS]
    if not terms:
        return []
    where = ["m.id > ? AND m.id <= ?", *([_LIKE_ANY_COLUMN_SQL] * len(terms))]
    params: list = [status["indexed"], status["total"], *(p for term in terms for p in _like_params(term))]
    _search_filter_clauses(where, params, **filters)
    return _like_rows(
        holder, where, [terms[0], *params, limit], order_by="ORDER BY m.timestamp DESC",
        limit_sql="LIMIT ?", deadline_monotonic=deadline_monotonic)


def search_sessions_by_id(
    holder: StoreHolder, query: str, limit: int = 20, include_archived: bool = True, source: str | None = None,
    sources: list[str] | None = None, exclude_sources: list[str] | None = None) -> list[dict[str, Any]]:
    """Search surfaced sessions by exact/prefix/substring session id. Also matches
    ``_lineage_root_id`` so an old compression root id resolves to the live continuation."""
    needle = (query or "").strip().lower()
    if not needle or limit <= 0:
        return []
    # list_sessions_rich pushes the id LIKE filter (own id + forward compression
    # chain) into SQL; over-fetch so the in-Python ranking has candidates.
    candidates = list_sessions_rich(holder,
        source=source, sources=sources, exclude_sources=exclude_sources, limit=max(limit * 4, limit),
        offset=0, include_archived=include_archived, order_by_last_active=True, id_query=needle)

    def score(row: dict[str, Any]) -> int:
        normalized = [v.lower() for v in (str(row.get("id") or ""), str(row.get("_lineage_root_id") or "")) if v]
        if any(value == needle for value in normalized):
            return 0
        return 1 if any(value.startswith(needle) for value in normalized) else 2
    ranked = sorted(enumerate(candidates), key=lambda item: (score(item[1]), item[0]))
    return [row for _, row in ranked[:limit]]


def rebuild_fts(holder: StoreHolder) -> int:
    """Rebuild FTS5 indexes from ``messages`` (``'rebuild'``) — the recovery for a corrupt index
    that rejects writes while reads succeed. Two processes rebuilding one state.db
    concurrently corrupted production DBs, so this admits through
    ``fts_rebuild_admission`` and FAILS CLOSED, returning 0 on deferral (callers treat 0
    as "no progress" and use the stale-FTS breadcrumb path). Returns indexes rebuilt.

    Uses the FTS5 ``'rebuild'`` command, which rewrites the internal b-tree segments from the content
    rows. Unlike ``optimize_fts`` (which merges existing segments), ``rebuild`` discards and recreates
    the index data entirely — the more destructive of the two, so it is quarantined the same way. See
    #50502.
    A full structural rebuild must never run concurrently in two processes sharing one state.db — that
    interleaving has structurally corrupted the database in production (PR #93200) — so this admits
    through the cross-process ``fts_rebuild_admission`` authority and FAILS CLOSED: if another process
    holds the rebuild lock beyond the bounded wait, this call defers (returns 0) rather than racing it.
    Callers already treat 0 as "rebuild made no progress" and fall back to the stale-FTS breadcrumb
    path, which retries in-process from the gateway housekeeping tick (``retry_deferred_fts_recovery``)
    and at next startup.
    """
    holder._raise_if_db_corrupt()
    rebuilt = 0
    with fts_rebuild_admission(holder.db_path) as admitted:
        if not admitted:
            logger.warning(
                "Deferred in-place FTS rebuild: another process holds the rebuild authority for this state.db.")
            return 0
        with holder._lock:
            holder._raise_if_db_replaced()
            conn = holder._conn if holder._conn is not None else holder._reopen_after_close_locked(context="write")
            for tbl in _present_fts_tables(holder):
                try:
                    conn.execute(f"INSERT INTO {tbl}({tbl}) VALUES('rebuild')")
                    conn.commit()
                    rebuilt += 1
                except sqlite3.DatabaseError as exc:  # SQLITE_CORRUPT is not an OperationalError (#133375)
                    conn.rollback()
                    if is_malformed_db_error(exc):
                        logger.error(
                            "FTS rebuild failed with a corruption-class error for %s: %s; "
                            "run 'hermes sessions repair' (or 'hermes doctor --fix') to rebuild the index offline",
                            tbl, exc)
                    else:
                        logger.warning("FTS rebuild failed for %s: %s", tbl, exc)
    return rebuilt
