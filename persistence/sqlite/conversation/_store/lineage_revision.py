"""Per-session lineage message-mutation revisions (fork carry, post-cutover speed pass).

``visible_list_revision`` is store-wide: any write to any unrelated visible session (Telegram, Slack,
another Desktop tab) invalidates ``lineage_page``'s 0.03 ms fast path and forces a full-lineage stamp
scan across all 38-41 segments of a Bot Chat.

These lightweight triggers maintain a per-session counter ``lineage_rev:<session_id>`` in ``state_meta``
for strictly row-local non-internal sessions (zero write amplification on kanban/oneshot/tool/cron/
subagent worker runs, and zero ancestor/child cross-row dependency so flipping a parent or child
cannot silently hide a mutation). Paired with ``sessions.transcript_revision``, a monotonic
``lineage_delete_epoch`` tombstone (preventing delete+recreate counter collisions without retaining
deleted session keys), and ``PRAGMA schema_version``, ``lineage_revision_token(conn, ids)`` proves
in ~0.3 ms that no row in *ids* changed even while other visible sessions write continuously to
``state.db``.
"""

from __future__ import annotations

import re
import sqlite3
from typing import Any, Optional

from persistence.sqlite.conversation._store.list_revision import (
    POLICY_PREFIX,
    _internal_source,
    _receipt_lineage_len,
)

KEY_PREFIX = "lineage_rev:"
DELETE_EPOCH_KEY = "lineage_delete_epoch"
LOCAL_LINEAGE_REV_KEY = "local_lineage_revision"
TRIGGER_VERSION = 1
TRIGGER_NAMES = (
    f"messages_lineage_rev_v{TRIGGER_VERSION}_insert",
    f"messages_lineage_rev_v{TRIGGER_VERSION}_delete",
    f"messages_lineage_rev_v{TRIGGER_VERSION}_update",
    f"sessions_lineage_rev_v{TRIGGER_VERSION}_delete",
    f"sessions_lineage_rev_v{TRIGGER_VERSION}_update",
)
LOCAL_LINEAGE_TRIGGER_NAMES = (
    f"state_meta_local_lineage_rev_v{TRIGGER_VERSION}_insert",
    f"state_meta_local_lineage_rev_v{TRIGGER_VERSION}_delete",
    f"state_meta_local_lineage_rev_v{TRIGGER_VERSION}_update",
)
_ANY_VERSION_LIKE = r"%\_lineage\_rev\_v%"


def _bump_counter(key: str) -> str:
    return (
        f"INSERT INTO state_meta(key, value) VALUES ('{key}', '1')"
        " ON CONFLICT(key) DO UPDATE SET value = CAST(value AS INTEGER) + 1;"
    )


def _row_delegate_marker(alias: str) -> str:
    """Strictly row-local ``$._delegate_from`` extraction (handles JSON ``\\u`` escapes)."""
    col = f"{alias}.model_config"
    return (
        f"(CASE WHEN instr({col}, '_delegate_from') OR instr({col}, '\\u')"
        f" THEN json_extract((CASE WHEN json_valid({col}) THEN {col} ELSE json_object() END), '$._delegate_from') END)"
    )


def _row_local_non_internal(alias: str) -> str:
    """True when session row *alias* is non-internal based strictly on its OWN ``source`` and
    ``model_config`` columns (no ancestor/child table lookup, so mutations to other rows in
    ``sessions`` can never flip this predicate behind a cached token's back)."""
    return f"(NOT {_internal_source(f'{alias}.source')} AND {_row_delegate_marker(alias)} IS NULL)"


def _session_non_internal(sid_expr: str) -> str:
    return (
        f"NOT EXISTS (SELECT 1 FROM sessions _lrs WHERE _lrs.id = {sid_expr}"
        f" AND NOT {_row_local_non_internal('_lrs')})"
    )


def _bump_session(sid_expr: str) -> str:
    return (
        f"INSERT INTO state_meta(key, value) VALUES ('{KEY_PREFIX}' || {sid_expr}, '1')"
        " ON CONFLICT(key) DO UPDATE SET value = CAST(value AS INTEGER) + 1;"
    )


# Fires whenever a session row changes `source` or touches `_delegate_from` (or `\u` escape) in
# `model_config`. Short-circuits on column equality so routine heartbeats / `_usage_anchor` writes
# never evaluate JSON, and catches `_delegate_from: null -> "p" -> null` at the same offset.
_SOURCE_OR_DELEGATE_CHANGED_WHEN = (
    "old.source IS NOT new.source"
    " OR (old.model_config IS NOT new.model_config"
    "     AND (instr(COALESCE(old.model_config, ''), '_delegate_from') > 0"
    "          OR instr(COALESCE(new.model_config, ''), '_delegate_from') > 0"
    "          OR instr(COALESCE(old.model_config, ''), '\\u') > 0"
    "          OR instr(COALESCE(new.model_config, ''), '\\u') > 0))"
)


LINEAGE_REVISION_SQL = "\n".join((
    f"CREATE TRIGGER IF NOT EXISTS messages_lineage_rev_v{TRIGGER_VERSION}_insert",
    "AFTER INSERT ON messages",
    f"WHEN {_session_non_internal('new.session_id')}",
    "BEGIN",
    f"    {_bump_session('new.session_id')}",
    "END;",
    f"CREATE TRIGGER IF NOT EXISTS messages_lineage_rev_v{TRIGGER_VERSION}_delete",
    "AFTER DELETE ON messages",
    f"WHEN {_session_non_internal('old.session_id')}",
    "BEGIN",
    f"    {_bump_session('old.session_id')}",
    "END;",
    f"CREATE TRIGGER IF NOT EXISTS messages_lineage_rev_v{TRIGGER_VERSION}_update",
    "AFTER UPDATE OF id, session_id, active, compacted, display_order, display_identity,"
    " message_uid, absorbed_message_uids, _compressed_summary, timestamp ON messages",
    f"WHEN {_session_non_internal('new.session_id')}"
    f" OR (old.session_id != new.session_id AND {_session_non_internal('old.session_id')})",
    "BEGIN",
    f"    INSERT INTO state_meta(key, value) SELECT '{KEY_PREFIX}' || new.session_id, '1'"
    f" WHERE {_session_non_internal('new.session_id')}"
    " ON CONFLICT(key) DO UPDATE SET value = CAST(value AS INTEGER) + 1;",
    f"    INSERT INTO state_meta(key, value) SELECT '{KEY_PREFIX}' || old.session_id, '1'"
    f" WHERE old.session_id != new.session_id AND {_session_non_internal('old.session_id')}"
    " ON CONFLICT(key) DO UPDATE SET value = CAST(value AS INTEGER) + 1;",
    "END;",
    f"CREATE TRIGGER IF NOT EXISTS sessions_lineage_rev_v{TRIGGER_VERSION}_delete",
    "AFTER DELETE ON sessions",
    f"WHEN {_row_local_non_internal('old')}"
    f" OR EXISTS (SELECT 1 FROM state_meta WHERE key = '{KEY_PREFIX}' || old.id)",
    "BEGIN",
    f"    DELETE FROM state_meta WHERE key = '{KEY_PREFIX}' || old.id;",
    f"    {_bump_counter(DELETE_EPOCH_KEY)}",
    "END;",
    f"CREATE TRIGGER IF NOT EXISTS sessions_lineage_rev_v{TRIGGER_VERSION}_update",
    "AFTER UPDATE OF source, model_config ON sessions",
    f"WHEN {_SOURCE_OR_DELEGATE_CHANGED_WHEN}",
    "BEGIN",
    f"    {_bump_session('new.id')}",
    "END;",
    # Note: fires on ANY local-policy receipt insert (not only len > 1) because with SQLite's
    # default recursive_triggers=OFF, INSERT OR REPLACE replacing a multi-segment receipt with a
    # 1-segment receipt does not fire AFTER DELETE and would otherwise miss the len > 1 guard.
    f"CREATE TRIGGER IF NOT EXISTS state_meta_local_lineage_rev_v{TRIGGER_VERSION}_insert",
    "AFTER INSERT ON state_meta",
    f"WHEN new.key GLOB '{POLICY_PREFIX}*'",
    "BEGIN",
    f"    {_bump_counter(LOCAL_LINEAGE_REV_KEY)}",
    "END;",
    f"CREATE TRIGGER IF NOT EXISTS state_meta_local_lineage_rev_v{TRIGGER_VERSION}_delete",
    "AFTER DELETE ON state_meta",
    f"WHEN {_receipt_lineage_len('old')} > 1",
    "BEGIN",
    f"    {_bump_counter(LOCAL_LINEAGE_REV_KEY)}",
    "END;",
    f"CREATE TRIGGER IF NOT EXISTS state_meta_local_lineage_rev_v{TRIGGER_VERSION}_update",
    "AFTER UPDATE ON state_meta",
    f"WHEN {_receipt_lineage_len('old')} > 1 OR {_receipt_lineage_len('new')} > 1",
    "BEGIN",
    f"    {_bump_counter(LOCAL_LINEAGE_REV_KEY)}",
    "END;",
    "",
))


def drop_lineage_revision_triggers(cursor: sqlite3.Cursor, table: Optional[str] = None) -> list[str]:
    """Drop every version of the per-session lineage-revision triggers whose SQL names *table*
    (or all of them when *table* is None) before a table rebuild or recovery copy."""
    rows = cursor.execute(
        "SELECT name, sql FROM sqlite_master WHERE type = 'trigger' AND name LIKE ? ESCAPE '\\'",
        (_ANY_VERSION_LIKE,),
    ).fetchall()
    names_table = None if table is None else re.compile(rf"(?<![\w$]){re.escape(table)}(?![\w$])", re.IGNORECASE)
    dropped: list[str] = []
    for name, sql in rows:
        if names_table is None or sql is None or names_table.search(sql):
            cursor.execute('DROP TRIGGER IF EXISTS "{}"'.format(name.replace('"', '""')))
            dropped.append(name)
    return dropped


_TOKEN_REQUIRED_TRIGGERS = TRIGGER_NAMES + (
    "messages_transcript_revision_update",
    "messages_display_revision_update",
)
_SESSIONS_LIST_TRIGGER_NAMES = (
    "sessions_list_revision_insert",
    "sessions_list_revision_delete",
    "sessions_list_revision_update",
    "sessions_list_revision_model_config_update",
)
_SESSIONS_AND_LINEAGE_TRIGGERS = _SESSIONS_LIST_TRIGGER_NAMES + LOCAL_LINEAGE_TRIGGER_NAMES


def _triggers_present(
    conn: sqlite3.Connection,
    needed: tuple[str, ...],
    *,
    holder: Optional[Any] = None,
    cache_attr: str = "",
) -> Optional[int]:
    """Return ``PRAGMA main.schema_version`` when every trigger in *needed* is installed, else None.

    Caches the boolean answer per ``(holder, schema_version)`` so warm reads skip ``sqlite_master``
    while any DDL (including trigger drops/rebuilds) invalidates immediately via ``schema_version``.
    """
    schema_ver = int(conn.execute("PRAGMA main.schema_version").fetchone()[0])
    if holder is not None and cache_attr:
        cached = holder.__dict__.get(cache_attr)
        if cached is not None and cached[0] == schema_ver:
            return schema_ver if cached[1] else None
    t_marks = ",".join("?" * len(needed))
    present = conn.execute(
        f"SELECT COUNT(*) FROM sqlite_master WHERE type = 'trigger' AND name IN ({t_marks})",
        needed,
    ).fetchone()[0]
    ok = present == len(needed)
    if holder is not None and cache_attr:
        holder.__dict__[cache_attr] = (schema_ver, ok)
    return schema_ver if ok else None


def lineage_revision_token(
    conn: sqlite3.Connection,
    ids: tuple[str, ...],
    *,
    holder: Optional[Any] = None,
) -> Optional[tuple[int, int, tuple[tuple[str, int, int], ...]]]:
    """Per-lineage ``(schema_version, delete_epoch, ((sid, transcript_revision, lineage_rev), ...))``
    when every trigger in ``_TOKEN_REQUIRED_TRIGGERS`` is installed and every segment in *ids* exists
    and is strictly row-local non-internal; otherwise ``None`` (caller falls back to stamp/direct read)."""
    if not ids:
        return None
    marks = ",".join("?" * len(ids))
    try:
        schema_ver = _triggers_present(
            conn, _TOKEN_REQUIRED_TRIGGERS, holder=holder, cache_attr="_lineage_rev_triggers_ok",
        )
        if schema_ver is None:
            return None
        sess_rows = conn.execute(
            f"SELECT _lrq.id, COALESCE(_lrq.transcript_revision, 0) FROM sessions _lrq"
            f" WHERE _lrq.id IN ({marks}) AND {_row_local_non_internal('_lrq')}",
            ids,
        ).fetchall()
        if len(sess_rows) != len(ids):
            return None
        tr_by_id = {row[0]: int(row[1]) for row in sess_rows}
        meta_keys = (DELETE_EPOCH_KEY, *(f"{KEY_PREFIX}{sid}" for sid in ids))
        meta_marks = ",".join("?" * len(meta_keys))
        meta_rows = conn.execute(
            f"SELECT key, CAST(value AS INTEGER) FROM state_meta WHERE key IN ({meta_marks})",
            meta_keys,
        ).fetchall()
        meta_by_key = {row[0]: int(row[1]) for row in meta_rows}
    except (sqlite3.Error, TypeError, ValueError):
        return None
    return (
        schema_ver,
        meta_by_key.get(DELETE_EPOCH_KEY, 0),
        tuple((sid, tr_by_id[sid], meta_by_key.get(f"{KEY_PREFIX}{sid}", 0)) for sid in ids),
    )


def sessions_and_lineage_revision(
    conn: sqlite3.Connection,
    *,
    holder: Optional[Any] = None,
) -> Optional[tuple[int, int, int]]:
    """``(schema_version, sessions_list_revision, local_lineage_revision)`` when both trigger sets
    are present, else ``None``. Proves neither ``sessions`` projection fields nor any multi-segment
    local-policy receipt moved, without touching ``messages`` or file mtimes."""
    own = not conn.in_transaction
    try:
        if own:
            conn.execute("BEGIN")
        try:
            schema_ver = _triggers_present(
                conn,
                _SESSIONS_AND_LINEAGE_TRIGGERS,
                holder=holder,
                cache_attr="_sessions_lineage_rev_triggers_ok",
            )
            if schema_ver is None:
                return None
            rows = conn.execute(
                "SELECT key, CAST(value AS INTEGER) FROM state_meta WHERE key IN ('sessions_list_revision', ?)",
                (LOCAL_LINEAGE_REV_KEY,),
            ).fetchall()
            vals = {r[0]: int(r[1]) for r in rows}
            return (schema_ver, vals.get("sessions_list_revision", 0), vals.get(LOCAL_LINEAGE_REV_KEY, 0))
        finally:
            if own and conn.in_transaction:
                conn.execute("ROLLBACK")
    except (sqlite3.Error, TypeError, ValueError):
        return None
