"""The reclaim of aged-out deletion tombstones the prune runs inside its deleting transaction, a module function on the
open connection. The deletion fence itself is the conversation store's (``conversation._store.retirement``)."""

from __future__ import annotations

import json
import time

from ..conversation._store.retirement import RETIRED_PREFIX
from ..conversation._store.terminal import ADMISSION_PREFIX, RESULT_PREFIX, WORKER_PREFIX, identity_key, steer_evidence_key
from ..gateway._revision import ROUTE_FENCE_PREFIX
from ..gateway._routes import _EXPIRED, RETRY_HORIZON_S, _reclaim_expired

__all__ = ["prune_retired_tombstones", "prune_stale_state_meta"]


_FINITE_INTERNAL_SOURCES = ("oneshot", "cron", "kanban", "tool", "subagent")
_STALE_STATE_META_TTL_S = 86400.0
_KEEP_RECENT_ADMISSION_RESULTS_PER_SESSION = 5


def _compact_local_policy_blob(raw: str) -> str | None:
    """Drop heavy ``policy.skills_prompt`` and ``policy.config_json`` snapshots from an ended
    finite worker's ``gateway.local_policy.v1:*`` receipt while preserving its full identity,
    route, entry, lineage, and lightweight policy fields so cold recovery never breaks."""
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    policy = data.get("policy")
    if not isinstance(policy, dict):
        return None
    if "skills_prompt" not in policy and "config_json" not in policy:
        return None
    trimmed_policy = {k: v for k, v in policy.items() if k not in ("skills_prompt", "config_json")}
    updated = {**data, "policy": trimmed_policy}
    return json.dumps(updated, separators=(",", ":"), sort_keys=True)


def collect_stale_state_meta_candidates(
    conn,
    *,
    max_age_s: float = _STALE_STATE_META_TTL_S,
    keep_recent_per_session: int = _KEEP_RECENT_ADMISSION_RESULTS_PER_SESSION,
    now: float | None = None,
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Read-only scan for stale ``state_meta`` entries (#163521):
    returns ``(delete_adm_keys, compact_adm_ids, compact_lp_keys, delete_orphan_lp_keys)``.

    - Never deletes a live/API/hosted-room admission result; compacts large (>4 KiB) older terminal
      results in place so exact-retry ``final_response`` remains intact without multi-MB ``messages``.
    - Deletes terminal admission results ONLY for ended finite worker sessions older than *max_age_s*
      or truly orphaned results with neither a ``session_admissions`` row nor a retirement tombstone.
    - Never deletes a ``gateway.local_policy.v1:*`` receipt whose session row still exists; instead
      compacts ended >*max_age_s* finite-worker receipts by dropping ``skills_prompt`` / ``config_json``,
      and deletes only well-formed orphaned receipts whose session & lineage no longer exist.
    """
    from ..conversation._store.local import POLICY_PREFIX

    tables = {
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name IN ('state_meta', 'sessions', 'session_admissions', 'worker_executions')"
        )
    }
    if not {"state_meta", "sessions", "session_admissions"} <= tables:
        return [], [], [], []
    has_workers = "worker_executions" in tables
    cutoff = (time.time() if now is None else float(now)) - float(max_age_s)
    keep_n = max(1, int(keep_recent_per_session))
    sources_sql = ", ".join(f"'{s}'" for s in _FINITE_INTERNAL_SOURCES)

    delete_adm_keys: list[str] = []
    compact_adm_ids: list[str] = []
    for key, adm_id, status, source, ended_at, sess_ts, rn, sz in conn.execute(
        f"""
        WITH ranked AS (
            SELECT
                sm.key,
                sa.admission_id,
                sa.status,
                s.source,
                s.ended_at,
                COALESCE(s.last_activity_at, s.started_at, 0) AS sess_ts,
                ROW_NUMBER() OVER (PARTITION BY sa.target_session_id ORDER BY sa.seq DESC) AS rn,
                LENGTH(COALESCE(sm.value, '')) AS sz
            FROM state_meta sm
            LEFT JOIN session_admissions sa ON sa.admission_id = substr(sm.key, ?)
            LEFT JOIN sessions s ON s.id = sa.target_session_id
            WHERE sm.key GLOB ?
        )
        SELECT key, admission_id, status, source, ended_at, sess_ts, rn, sz
        FROM ranked
        WHERE (
            admission_id IS NOT NULL
            AND status = 'terminal'
            AND NOT (COALESCE(source, '') = 'webhook' AND ended_at IS NULL)
            AND (
                (source IN ({sources_sql}) AND ended_at IS NOT NULL AND ended_at < ? AND sess_ts < ?)
                OR (sz > 4096 AND (sess_ts < ? OR rn > ?))
            )
        ) OR (
            admission_id IS NULL
            AND NOT EXISTS (
                SELECT 1 FROM state_meta ta
                WHERE ta.key = ? || substr(ranked.key, ?)
            )
        )
        """,
        (
            len(RESULT_PREFIX) + 1,
            RESULT_PREFIX + "*",
            cutoff,
            cutoff,
            cutoff,
            keep_n,
            ADMISSION_PREFIX,
            len(RESULT_PREFIX) + 1,
        ),
    ).fetchall():
        if adm_id is None or (
            source in _FINITE_INTERNAL_SOURCES
            and ended_at is not None
            and ended_at < cutoff
            and sess_ts < cutoff
        ):
            delete_adm_keys.append(key)
        elif sz > 4096:
            compact_adm_ids.append(adm_id)

    worker_active_clause = (
        "AND NOT EXISTS (SELECT 1 FROM worker_executions we WHERE we.session_id = s.id AND we.status != 'terminal')"
        if has_workers
        else ""
    )
    worker_orphan_clause = (
        "AND NOT EXISTS (SELECT 1 FROM worker_executions we WHERE we.session_id = substr(sm.key, ?))"
        if has_workers
        else ""
    )
    compact_lp_keys = [
        row[0]
        for row in conn.execute(
            f"""
            SELECT sm.key
            FROM state_meta sm
            JOIN sessions s ON s.id = substr(sm.key, ?)
            WHERE sm.key GLOB ?
              AND s.source IN ({sources_sql})
              AND s.ended_at IS NOT NULL AND s.ended_at < ?
              AND COALESCE(s.last_activity_at, s.started_at, 0) < ?
              AND (instr(sm.value, '"skills_prompt"') > 0 OR instr(sm.value, '"config_json"') > 0)
              AND COALESCE(CASE WHEN json_valid(sm.value) THEN json_extract(sm.value, '$.request_id') END, '') NOT LIKE 'bot-chat:%'
              AND COALESCE(CASE WHEN json_valid(sm.value) THEN json_extract(sm.value, '$.request_id') END, '') NOT LIKE 'a2a:%'
              AND NOT EXISTS (SELECT 1 FROM session_admissions sa WHERE sa.target_session_id = s.id AND sa.status != 'terminal')
              {worker_active_clause}
            """,
            (len(POLICY_PREFIX) + 1, POLICY_PREFIX + "*", cutoff, cutoff),
        ).fetchall()
    ]

    orphan_params: list = [len(POLICY_PREFIX) + 1, POLICY_PREFIX + "*", len(POLICY_PREFIX) + 1]
    if has_workers:
        orphan_params.append(len(POLICY_PREFIX) + 1)
    delete_orphan_lp_keys = [
        row[0]
        for row in conn.execute(
            f"""
            SELECT sm.key
            FROM state_meta sm
            LEFT JOIN sessions s ON s.id = substr(sm.key, ?)
            WHERE sm.key GLOB ?
              AND s.id IS NULL
              AND json_valid(sm.value)
              AND json_type(sm.value) = 'object'
              AND json_type(sm.value, '$.session_id') = 'text'
              AND NOT EXISTS (SELECT 1 FROM session_admissions sa WHERE sa.target_session_id = substr(sm.key, ?))
              {worker_orphan_clause}
              AND NOT EXISTS (
                  SELECT 1 FROM json_each(sm.value, '$.lineage') je
                  JOIN sessions ls ON ls.id = je.value
              )
            """,
            orphan_params,
        ).fetchall()
    ]
    return delete_adm_keys, compact_adm_ids, compact_lp_keys, delete_orphan_lp_keys


def apply_stale_state_meta_batch(
    conn,
    *,
    delete_keys: list[str] = (),
    compact_adm_ids: list[str] = (),
    compact_lp_keys: list[str] = (),
) -> int:
    """Apply one bounded batch of ``state_meta`` evictions / compactions inside a write tx."""
    from ..conversation._store.retirement import _compact_result

    touched = 0
    if delete_keys:
        cur = conn.executemany("DELETE FROM state_meta WHERE key = ?", [(k,) for k in delete_keys])
        touched += cur.rowcount or 0
    for adm_id in compact_adm_ids:
        before = conn.execute(
            "SELECT LENGTH(value) FROM state_meta WHERE key = ?", (RESULT_PREFIX + adm_id,)
        ).fetchone()
        _compact_result(conn, adm_id)
        after = conn.execute(
            "SELECT LENGTH(value) FROM state_meta WHERE key = ?", (RESULT_PREFIX + adm_id,)
        ).fetchone()
        if before is not None and after is not None and after[0] < before[0]:
            touched += 1
    for lp_key in compact_lp_keys:
        row = conn.execute("SELECT value FROM state_meta WHERE key = ?", (lp_key,)).fetchone()
        if row is None or not isinstance(row[0], str):
            continue
        compacted = _compact_local_policy_blob(row[0])
        if compacted is not None and len(compacted) < len(row[0]):
            conn.execute("UPDATE state_meta SET value = ? WHERE key = ?", (compacted, lp_key))
            touched += 1
    return touched


def prune_stale_state_meta(
    conn,
    *,
    max_age_s: float = _STALE_STATE_META_TTL_S,
    keep_recent_per_session: int = _KEEP_RECENT_ADMISSION_RESULTS_PER_SESSION,
    now: float | None = None,
) -> int:
    """Single-connection entry point (used by tests/tools) for stale ``state_meta`` eviction & compaction."""
    del_adm, cmp_adm, cmp_lp, del_lp = collect_stale_state_meta_candidates(
        conn, max_age_s=max_age_s, keep_recent_per_session=keep_recent_per_session, now=now,
    )
    return apply_stale_state_meta_batch(
        conn, delete_keys=del_adm + del_lp, compact_adm_ids=cmp_adm, compact_lp_keys=cmp_lp,
    )


def prune_retired_tombstones(conn, older_than=RETRY_HORIZON_S):
    """Reclaim deletion tombstones retired more than *older_than* seconds ago: the terminal admission
    with its identity pointer and compacted result, terminal workers and a sweep's (``expires``)
    retired-session marker or shared routing fence. An admission's interrupted-steer evidence goes with its tombstone. A user delete's marker is the deletion fence itself and is never
    reclaimed: it holds only ``retired_at``, and without it a deleted id could be recreated,
    re-admitted or reissued as a Bot Chat generation.
    Tombstones written before ``retired_at`` existed are stamped now and age from this pass."""
    prefixes = (ADMISSION_PREFIX, WORKER_PREFIX)
    now = time.time()
    for prefix in prefixes:
        conn.execute("UPDATE state_meta SET value=json_set(value, '$.retired_at', ?) WHERE key GLOB ? "
                     "AND json_valid(value) AND json_extract(value, '$.retired_at') IS NULL", (now, prefix + '*'))
    cutoff = now - older_than
    for key, raw in conn.execute(f'SELECT key,value FROM state_meta WHERE key GLOB ? AND {_EXPIRED}',
                                 (ADMISSION_PREFIX + '*', cutoff)).fetchall():
        row = json.loads(raw)
        conn.execute('DELETE FROM state_meta WHERE key IN (?,?,?,?)', (key, RESULT_PREFIX + row['admission_id'],
                     identity_key(row['principal_id'], row['target_session_id'], row['request_id']),
                     steer_evidence_key(row['admission_id'])))
    conn.execute(f'DELETE FROM state_meta WHERE key GLOB ? AND {_EXPIRED}', (WORKER_PREFIX + '*', cutoff))
    for prefix in (RETIRED_PREFIX, ROUTE_FENCE_PREFIX):
        _reclaim_expired(conn, prefix, cutoff)
