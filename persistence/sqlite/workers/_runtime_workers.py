"""Worker exclusion follows the logical conversation and its physical transcript lineage."""

import json

from persistence.core.errors import AuthorityRefusal
from persistence.workers.vocabulary import CHILD_SEPARATOR


def runtime_lineage(conn, session_id):
    from ..authority._local import local_physical_target
    from ..conversation._store.local import POLICY_PREFIX
    from ..conversation._store.compression import _CHAIN_CAP
    from ..conversation._store.sessions import _expand_compression_lineage_ids
    targets = {session_id, local_physical_target(conn, session_id)}
    row = conn.execute('SELECT chat_id FROM sessions WHERE id=?', (session_id,)).fetchone()
    if row and row['chat_id']:
        saved = conn.execute('SELECT value FROM state_meta WHERE key=?', (POLICY_PREFIX + row['chat_id'],)).fetchone()
        if saved is not None and session_id in json.loads(saved[0]).get('lineage', [row['chat_id']]):
            targets.update({row['chat_id'], local_physical_target(conn, row['chat_id'])})
    frontier = list(targets)
    for _ in range(_CHAIN_CAP):
        frontier = [sid for sid in _expand_compression_lineage_ids(conn, frontier) if sid not in targets]
        if not frontier:
            return targets
        targets.update(frontier)
    raise AuthorityRefusal('storage_unavailable')


def worker_states(conn, session_id):
    # One indexed probe for the whole lineage (json_each: no bound-parameter limit on long chains).
    return {row[0] for row in conn.execute(
        "SELECT DISTINCT status FROM worker_executions WHERE session_id IN (SELECT value FROM json_each(?)) "
        "AND status IN ('registered','running','unknown')", (json.dumps(sorted(runtime_lineage(conn, session_id))),))}


def discard_orphan_workers_on_reset(conn, session_ids):
    """An explicit reset revokes unlinked unknown compute; it never replays its side effects.

    Admission-linked work still requires its own Discard receipt. A running/registered worker
    remains a hard reset refusal, and transaction rollback preserves all fences on refusal.
    """
    for sid in session_ids:
        orphans = conn.execute("SELECT execution_id FROM worker_executions WHERE session_id=? AND status='unknown' "
                               "AND execution_id NOT LIKE 'admission-worker:%'", (sid,)).fetchall()
        for (execution_id,) in orphans:
            conn.execute("UPDATE worker_executions SET status='terminal' WHERE execution_id=?", (execution_id,))
            compact_terminal_receipts(conn, execution_id)


RETIRED_RECEIPT = {'retired': True}


def retire_child_executions(conn, execution_id):
    """A child never outlives the execution that reserved it: every live descendant goes terminal
    with it, its read receipts shrink and its open session row is ended. A late child write is
    then refused ``stale_generation`` like any write after retirement."""
    _retire_children(conn, conn.execute("SELECT execution_id,session_id FROM worker_executions "
                                        "WHERE execution_id>=? AND execution_id<? AND status!='terminal'",
                                        descendant_range(execution_id)).fetchall())


def descendant_range(execution_id):
    """``(low, high)`` bounds every descendant id of ``execution_id`` on the primary key index
    (';' sorts right after the separator's ':'), so a no-child finish costs one index probe."""
    return execution_id + CHILD_SEPARATOR, execution_id + CHILD_SEPARATOR[:-1] + ';'


def retire_stale_children(conn, epoch):
    """Owner restart: a child dies with its worker, which dies with its owner, so it is never
    adoptable; only its root execution can be recovered as ``unknown``."""
    _retire_children(conn, conn.execute("SELECT execution_id,session_id FROM worker_executions WHERE kind='child' "
                                        "AND status!='terminal' AND owner_epoch!=?", (epoch,)).fetchall())


def _retire_children(conn, rows):
    import sqlite3 as _sqlite3
    import time as _time
    now = _time.time()
    for child, _session_id in rows:
        try:
            conn.execute(
                "UPDATE worker_executions SET status='terminal', terminal_at = COALESCE(terminal_at, ?) "
                "WHERE execution_id=?",
                (now, child),
            )
        except _sqlite3.OperationalError:
            conn.execute("UPDATE worker_executions SET status='terminal' WHERE execution_id=?", (child,))
        _compact(conn, child)
        _end_child_row(conn, child)


def _end_child_row(conn, execution_id):
    import time
    conn.execute("UPDATE sessions SET ended_at=?,end_reason='agent_close' WHERE ended_at IS NULL "
                 "AND id=(SELECT session_id FROM worker_executions WHERE execution_id=?)", (time.time(), execution_id))


def compact_terminal_receipts(conn, execution_id):
    """Every terminal transition calls this, so it also retires the execution's delegated children.
    Once an execution is terminal its read receipts are dead weight: a ``compression.history``
    read stores the whole transcript and a context read a full session row, so keeping them leaves
    one full-history copy per managed turn and ``state.db`` grows quadratically. They shrink to a
    marker in the closing transaction (an exact late replay is refused ``stale_generation``, as
    after retirement); ``payload_digest`` stays, so a late duplicate with other content still
    conflicts. Mutation acknowledgements (counts, row annotations, assignments) stay replayable.
    Also stamps ``terminal_at`` so 24h retention pruning can reclaim aged terminal receipts."""
    import sqlite3 as _sqlite3
    import time as _time
    try:
        conn.execute(
            "UPDATE worker_executions SET terminal_at = COALESCE(terminal_at, ?) WHERE execution_id = ?",
            (_time.time(), execution_id),
        )
    except _sqlite3.OperationalError:
        pass
    retire_child_executions(conn, execution_id)
    _compact(conn, execution_id)
    if CHILD_SEPARATOR in execution_id:
        # A child that finished itself (an early close: failed constructor, refused sibling) never
        # reaches _retire_children, which only selects live children: its row ends here.
        _end_child_row(conn, execution_id)


def prune_terminal_worker_receipts(
    conn,
    *,
    max_age_s: float = 86_400.0,
    now: float | None = None,
    limit: int = 5_000,
) -> int:
    """Delete ``worker_receipts`` rows for terminal executions older than *max_age_s* (default 24h).

    Keeps the ``worker_executions`` row itself so execution status stays auditable while reclaiming
    unbounded receipt rows once the 24h replay window has expired.
    """
    import time as _time
    tables = {
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name IN ('worker_receipts', 'worker_executions', 'sessions')"
        )
    }
    if not {"worker_receipts", "worker_executions", "sessions"} <= tables:
        return 0
    cutoff = (_time.time() if now is None else float(now)) - float(max_age_s)
    cols = {row[1] for row in conn.execute("PRAGMA table_info(worker_executions)")}
    has_terminal_at = "terminal_at" in cols
    ts_expr = (
        "COALESCE(we.terminal_at, s.ended_at, s.last_activity_at, s.started_at, 0)"
        if has_terminal_at
        else "COALESCE(s.ended_at, s.last_activity_at, s.started_at, 0)"
    )
    if has_terminal_at:
        sql = f"""
            SELECT wr.rowid
            FROM worker_executions we
            JOIN worker_receipts wr ON wr.execution_id = we.execution_id
            LEFT JOIN sessions s ON s.id = we.session_id
            WHERE we.status = 'terminal'
              AND (
                  (we.terminal_at IS NOT NULL AND we.terminal_at < ?)
                  OR (we.terminal_at IS NULL AND s.id IS NOT NULL AND s.ended_at IS NOT NULL AND {ts_expr} < ?)
              )
            LIMIT ?
        """
        params = (cutoff, cutoff, max(1, int(limit)))
    else:
        sql = f"""
            SELECT wr.rowid
            FROM worker_receipts wr
            JOIN worker_executions we ON we.execution_id = wr.execution_id
            LEFT JOIN sessions s ON s.id = we.session_id
            WHERE we.status = 'terminal'
              AND (
                  (s.id IS NOT NULL AND s.ended_at IS NOT NULL AND {ts_expr} < ?)
                  OR s.id IS NULL
              )
            LIMIT ?
        """
        params = (cutoff, max(1, int(limit)))
    rows = conn.execute(sql, params).fetchall()
    if not rows:
        return 0
    rowids = [r[0] for r in rows]
    deleted = 0
    for i in range(0, len(rowids), 900):
        chunk = rowids[i:i + 900]
        ph = ",".join("?" for _ in chunk)
        cur = conn.execute(f"DELETE FROM worker_receipts WHERE rowid IN ({ph})", chunk)
        deleted += int(cur.rowcount or 0)
    return deleted


def _compact(conn, execution_id):
    conn.execute("UPDATE worker_receipts SET result_json=? WHERE execution_id=? AND json_valid(result_json) "
                 "AND (json_type(result_json, '$.messages') IS NOT NULL "
                 "OR json_type(result_json, '$.session') IS NOT NULL)",
                 (json.dumps(RETIRED_RECEIPT), execution_id))


def retired_receipt(result_json):
    return json.loads(result_json) == RETIRED_RECEIPT
