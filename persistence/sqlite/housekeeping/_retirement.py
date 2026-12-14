"""The reclaim of aged-out deletion tombstones the prune runs inside its deleting transaction, a module function on the
open connection. The deletion fence itself is the conversation store's (``conversation._store.retirement``)."""

from __future__ import annotations

from collections.abc import Sequence
import hashlib
import json
import time

from .._schema_ddl import _non_continuation_child_sql
from ..conversation._store.local import (
    POLICY_CONFIG_REF_PREFIX,
    POLICY_PREFIX,
    POLICY_SKILLS_REF_PREFIX,
    policy_config_ref_key,
    policy_skills_ref_key,
)
from ..conversation._store.retirement import RETIRED_PREFIX, _compact_result
from ..conversation._store.terminal import ADMISSION_PREFIX, RESULT_PREFIX, WORKER_PREFIX, identity_key, steer_evidence_key
from ..gateway._revision import ROUTE_FENCE_PREFIX
from ..gateway._routes import _EXPIRED, RETRY_HORIZON_S, _reclaim_expired

__all__ = ["prune_retired_tombstones", "prune_stale_state_meta"]


_FINITE_INTERNAL_SOURCES = ("oneshot", "cron", "kanban", "tool", "subagent")
_STALE_STATE_META_TTL_S = 86400.0
_KEEP_RECENT_ADMISSION_RESULTS_PER_SESSION = 5
_SQL_IN_CHUNK = 900
# Minimum inline string length where replacing "<field>":"<blob>" with "<field>_ref":"<64-hex>"
# is guaranteed to shrink even already-minified JSON (4-byte "_ref" suffix + 64-byte SHA-256 hex).
_MIN_EXTERNALIZE_BLOB_LEN = 68

_POLICY_REF_SPECS = (
    ("config_json", "config_json_ref", POLICY_CONFIG_REF_PREFIX, "$.policy.config_json_ref", policy_config_ref_key),
    ("skills_prompt", "skills_prompt_ref", POLICY_SKILLS_REF_PREFIX, "$.policy.skills_prompt_ref", policy_skills_ref_key),
)


def _safe_json_type(col: str, path: str | None = None) -> str:
    args = col if path is None else f"{col}, '{path}'"
    return f"(CASE WHEN json_valid({col}) THEN json_type({args}) END)"


def _safe_json_text(col: str, path: str) -> str:
    return (
        f"(CASE WHEN json_valid({col}) THEN "
        f"CASE WHEN json_type({col}, '{path}') = 'text' THEN json_extract({col}, '{path}') END "
        f"END)"
    )


def _safe_json_array_for_each(col: str, path: str) -> str:
    fallback = "[]" if path == "$" else "{}"
    return (
        f"(CASE WHEN json_valid({col}) THEN "
        f"CASE WHEN json_type({col}, '{path}') = 'array' THEN {col} ELSE '{fallback}' END "
        f"ELSE '{fallback}' END)"
    )


def _lineage_ids_cte_sql(
    session_alias: str,
    *,
    lp_alias: str | None = None,
    sa_alias: str | None = None,
) -> str:
    """Recursive CTE yielding every session id in ``session_alias``'s lineage/continuation:
    the session itself, its local creation receipt's current target (``$.entry.session_id``) and
    ``$.lineage`` members (via direct receipt or ``chat_id`` owner), any ``sa.lineage_json`` ids,
    and any compression continuation descendants in ``sessions``."""
    terms = [f"SELECT {session_alias}.id"]
    if lp_alias is not None:
        target_expr = _safe_json_text(f"{lp_alias}.value", "$.entry.session_id")
        terms.append(f"SELECT {target_expr} WHERE {target_expr} IS NOT NULL")
        terms.append(
            f"SELECT je.value FROM json_each({_safe_json_array_for_each(f'{lp_alias}.value', '$.lineage')}, '$.lineage') je "
            "WHERE je.type = 'text'"
        )
    else:
        lp_target = _safe_json_text("lp.value", "$.entry.session_id")
        lp_lineage_each = _safe_json_array_for_each("lp.value", "$.lineage")
        terms.append(
            f"SELECT {lp_target} FROM state_meta lp "
            f"WHERE lp.key = '{POLICY_PREFIX}' || {session_alias}.id AND {lp_target} IS NOT NULL"
        )
        terms.append(
            f"SELECT je.value FROM state_meta lp, json_each({lp_lineage_each}, '$.lineage') je "
            f"WHERE lp.key = '{POLICY_PREFIX}' || {session_alias}.id AND je.type = 'text'"
        )
        # If ``session_alias`` is a child segment whose ``chat_id`` owns the local receipt,
        # include that logical owner, its current target, and every sibling in its lineage.
        owner_match = (
            f"{session_alias}.chat_id IS NOT NULL "
            f"AND {session_alias}.chat_id != '' "
            f"AND {session_alias}.chat_id != {session_alias}.id "
            f"AND lp.key = '{POLICY_PREFIX}' || {session_alias}.chat_id "
            f"AND ({lp_target} = {session_alias}.id OR EXISTS ("
            f"SELECT 1 FROM json_each({lp_lineage_each}, '$.lineage') je_m "
            f"WHERE je_m.type = 'text' AND je_m.value = {session_alias}.id))"
        )
        terms.append(f"SELECT {session_alias}.chat_id FROM state_meta lp WHERE {owner_match}")
        terms.append(
            f"SELECT {lp_target} FROM state_meta lp WHERE {owner_match} AND {lp_target} IS NOT NULL"
        )
        terms.append(
            f"SELECT je2.value FROM state_meta lp, json_each({lp_lineage_each}, '$.lineage') je2 "
            f"WHERE {owner_match} AND je2.type = 'text'"
        )
    if sa_alias is not None:
        terms.append(
            f"SELECT je_sa.value FROM json_each({_safe_json_array_for_each(f'{sa_alias}.lineage_json', '$')}, '$') je_sa "
            "WHERE je_sa.type = 'text'"
        )
    terms.append(
        "SELECT c.id FROM lineage_ids li "
        "JOIN sessions p ON p.id = li.id "
        "JOIN sessions c ON c.parent_session_id = p.id "
        f"WHERE p.end_reason = 'compression'\n{_non_continuation_child_sql('c.', 'p.id')}"
    )
    return "WITH RECURSIVE lineage_ids(id) AS (\n    " + "\n    UNION\n    ".join(terms) + "\n)"


def _lineage_has_active_sql(
    session_alias: str,
    *,
    lp_alias: str | None = None,
    sa_alias: str | None = None,
    has_workers: bool,
    sources_sql: str,
) -> str:
    """EXISTS predicate (consumes 2 ``cutoff`` bound params) that is TRUE whenever any member of
    ``session_alias``'s lineage or continuation chain is still open, recently active/ended,
    non-finite, or has non-terminal admissions/worker executions."""
    cte = _lineage_ids_cte_sql(session_alias, lp_alias=lp_alias, sa_alias=sa_alias)
    worker_or = (
        " OR EXISTS (SELECT 1 FROM worker_executions we_act "
        "WHERE we_act.session_id = li.id AND we_act.status != 'terminal')"
        if has_workers
        else ""
    )
    return (
        f"EXISTS (\n{cte}\n"
        "SELECT 1 FROM lineage_ids li "
        "WHERE EXISTS ("
        "    SELECT 1 FROM sessions ms "
        "    WHERE ms.id = li.id "
        "      AND ("
        "          ms.ended_at IS NULL "
        "          OR ms.ended_at >= ? "
        "          OR COALESCE(ms.last_activity_at, ms.started_at, 0) >= ? "
        f"          OR ms.source NOT IN ({sources_sql})"
        "      )"
        ") "
        "OR EXISTS ("
        "    SELECT 1 FROM session_admissions sa_act "
        "    WHERE sa_act.target_session_id = li.id AND sa_act.status != 'terminal'"
        ")"
        f"{worker_or}"
        ")"
    )


def _lineage_effective_ts_sql(
    session_alias: str,
    *,
    lp_alias: str | None = None,
    sa_alias: str | None = None,
) -> str:
    """Latest activity timestamp across ``session_alias`` and all of its lineage/continuation rows."""
    cte = _lineage_ids_cte_sql(session_alias, lp_alias=lp_alias, sa_alias=sa_alias)
    return (
        f"COALESCE((\n{cte}\n"
        "SELECT MAX(COALESCE(ms.last_activity_at, ms.started_at, 0)) "
        "FROM lineage_ids li JOIN sessions ms ON ms.id = li.id"
        f"), COALESCE({session_alias}.last_activity_at, {session_alias}.started_at, 0))"
    )


def _lineage_has_open_sql(
    session_alias: str,
    *,
    lp_alias: str | None = None,
    sa_alias: str | None = None,
) -> str:
    cte = _lineage_ids_cte_sql(session_alias, lp_alias=lp_alias, sa_alias=sa_alias)
    return (
        f"EXISTS (\n{cte}\n"
        "SELECT 1 FROM lineage_ids li JOIN sessions ms ON ms.id = li.id WHERE ms.ended_at IS NULL)"
    )


def _orphan_lp_referenced_exists_sql(lp_alias: str, sid_expr: str, *, has_workers: bool) -> str:
    """EXISTS predicate that is TRUE if the receipt's key id, ``$.session_id``, ``$.entry.session_id``,
    or any ``$.lineage`` member still exists in ``sessions``, ``session_admissions``, or ``worker_executions``."""
    sid_json = _safe_json_text(f"{lp_alias}.value", "$.session_id")
    target_json = _safe_json_text(f"{lp_alias}.value", "$.entry.session_id")
    lineage_each = _safe_json_array_for_each(f"{lp_alias}.value", "$.lineage")
    worker_or = (
        " OR EXISTS (SELECT 1 FROM worker_executions we WHERE we.session_id = li.id)"
        if has_workers
        else ""
    )
    return (
        "EXISTS (\n"
        "    WITH lp_ids(id) AS (\n"
        f"        SELECT {sid_expr}\n"
        f"        UNION SELECT {sid_json} WHERE {sid_json} IS NOT NULL\n"
        f"        UNION SELECT {target_json} WHERE {target_json} IS NOT NULL\n"
        f"        UNION SELECT je.value FROM json_each({lineage_each}, '$.lineage') je WHERE je.type = 'text'\n"
        "    )\n"
        "    SELECT 1 FROM lp_ids li\n"
        "    WHERE EXISTS (SELECT 1 FROM sessions ls WHERE ls.id = li.id)\n"
        "       OR EXISTS (SELECT 1 FROM session_admissions sa WHERE sa.target_session_id = li.id)\n"
        f"{worker_or}\n"
        ")"
    )


def _referenced_policy_refs_cte_sql(json_path: str) -> str:
    """CTE extracting normalized ``state_meta`` ref keys referenced by any ``gateway.local_policy.v1:*``
    row's decoded ``json_path``. Consumes 4 bound params: ``(len(prefix), prefix, prefix, POLICY_PREFIX + '*')``."""
    raw_ref = _safe_json_text("lp.value", json_path)
    return (
        "WITH referenced_refs AS (\n"
        "    SELECT DISTINCT\n"
        "        CASE\n"
        "            WHEN substr(raw_ref, 1, ?) = ? THEN raw_ref\n"
        "            ELSE ? || raw_ref\n"
        "        END AS ref_key\n"
        "    FROM (\n"
        f"        SELECT {raw_ref} AS raw_ref\n"
        "        FROM state_meta lp\n"
        "        WHERE lp.key GLOB ?\n"
        "    )\n"
        "    WHERE raw_ref IS NOT NULL AND raw_ref != ''\n"
        ")"
    )


def _compact_local_policy_blob(raw: str) -> tuple[str, list[tuple[str, str]]] | None:
    """Compact an ended finite worker's ``gateway.local_policy.v1:*`` receipt losslessly:

    - Externalizes inline string ``policy.config_json`` into ``gateway.policy_config_ref.v1:<sha256>``
      and replaces it with ``policy.config_json_ref``.
    - Externalizes inline string ``policy.skills_prompt`` into ``gateway.policy_skills_ref.v1:<sha256>``
      and replaces it with ``policy.skills_prompt_ref`` so resumed finite workers never lose ``-s``
      launch instructions.

    Identical configs / skills prompts across thousands of worker runs are stored once and
    rehydrated transparently on cold recovery.

    Returns ``(compacted_json, [(ref_key, blob), ...])`` or ``None`` if nothing changed."""
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    policy = data.get("policy")
    if not isinstance(policy, dict):
        return None
    trimmed_policy = dict(policy)
    ref_entries: list[tuple[str, str]] = []
    changed = False
    for field, ref_field, _prefix, _json_path, key_fn in _POLICY_REF_SPECS:
        blob = trimmed_policy.get(field)
        if isinstance(blob, str):
            digest = hashlib.sha256(blob.encode("utf-8")).hexdigest()
            trimmed_policy.pop(field, None)
            trimmed_policy[ref_field] = digest
            ref_entries.append((key_fn(digest), blob))
            changed = True
    if not changed:
        return None
    updated = {**data, "policy": trimmed_policy}
    return json.dumps(updated, separators=(",", ":"), sort_keys=True), ref_entries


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
      with no active admissions/workers or active continuation/lineage tips, or truly orphaned results
      with neither a ``session_admissions`` row nor a retirement tombstone.
    - Never deletes a ``gateway.local_policy.v1:*`` receipt whose session row or any lineage/target
      member still exists; instead compacts ended >*max_age_s* finite-worker receipts losslessly by
      deduplicating ``config_json`` and ``skills_prompt`` via ``gateway.policy_config_ref.v1:<sha256>``
      and ``gateway.policy_skills_ref.v1:<sha256>``, and deletes only well-formed orphaned receipts
      whose session & lineage no longer exist plus unreferenced ``policy_*_ref`` entries."""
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

    adm_has_active_sql = _lineage_has_active_sql("s", sa_alias="sa", has_workers=has_workers, sources_sql=sources_sql)
    adm_effective_ts_sql = _lineage_effective_ts_sql("s", sa_alias="sa")
    adm_has_open_sql = _lineage_has_open_sql("s", sa_alias="sa")

    delete_adm_keys: list[str] = []
    compact_adm_ids: list[str] = []
    for key, adm_id, status, source, ended_at, sess_ts, rn, sz, has_active in conn.execute(
        f"""
        WITH ranked AS (
            SELECT
                sm.key,
                sa.admission_id,
                sa.status,
                s.source,
                s.ended_at,
                {adm_effective_ts_sql} AS sess_ts,
                ROW_NUMBER() OVER (PARTITION BY sa.target_session_id ORDER BY sa.seq DESC) AS rn,
                LENGTH(COALESCE(sm.value, '')) AS sz,
                CASE WHEN s.id IS NOT NULL AND {adm_has_active_sql} THEN 1 ELSE 0 END AS has_active,
                CASE WHEN COALESCE(s.source, '') = 'webhook'
                      AND (s.ended_at IS NULL OR {adm_has_open_sql})
                     THEN 1 ELSE 0 END AS webhook_open
            FROM state_meta sm
            LEFT JOIN session_admissions sa ON sa.admission_id = substr(sm.key, ?)
            LEFT JOIN sessions s ON s.id = sa.target_session_id
            WHERE sm.key GLOB ?
        )
        SELECT key, admission_id, status, source, ended_at, sess_ts, rn, sz, has_active
        FROM ranked
        WHERE (
            admission_id IS NOT NULL
            AND status = 'terminal'
            AND webhook_open = 0
            AND (
                (source IN ({sources_sql}) AND ended_at IS NOT NULL AND ended_at < ? AND sess_ts < ? AND has_active = 0)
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
            cutoff,
            cutoff,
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
            and not has_active
        ):
            delete_adm_keys.append(key)
        elif sz > 4096:
            compact_adm_ids.append(adm_id)

    lp_has_active_sql = _lineage_has_active_sql("s", lp_alias="sm", has_workers=has_workers, sources_sql=sources_sql)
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
              AND (
                  LENGTH(COALESCE({_safe_json_text('sm.value', '$.policy.skills_prompt')}, '')) > {_MIN_EXTERNALIZE_BLOB_LEN}
                  OR LENGTH(COALESCE({_safe_json_text('sm.value', '$.policy.config_json')}, '')) > {_MIN_EXTERNALIZE_BLOB_LEN}
              )
              AND COALESCE({_safe_json_text('sm.value', '$.request_id')}, '') NOT LIKE 'bot-chat:%'
              AND COALESCE({_safe_json_text('sm.value', '$.request_id')}, '') NOT LIKE 'a2a:%'
              AND NOT {lp_has_active_sql}
            """,
            (len(POLICY_PREFIX) + 1, POLICY_PREFIX + "*", cutoff, cutoff, cutoff, cutoff),
        ).fetchall()
    ]

    orphan_lp_ref_sql = _orphan_lp_referenced_exists_sql("sm", "substr(sm.key, ?)", has_workers=has_workers)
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
              AND {_safe_json_type('sm.value')} = 'object'
              AND {_safe_json_type('sm.value', '$.session_id')} = 'text'
              AND NOT {orphan_lp_ref_sql}
            """,
            (len(POLICY_PREFIX) + 1, POLICY_PREFIX + "*", len(POLICY_PREFIX) + 1),
        ).fetchall()
    ]

    # Collect unreferenced policy_config_ref / policy_skills_ref blobs using decoded JSON extraction.
    for _field, _ref_field, ref_prefix, json_path, _key_fn in _POLICY_REF_SPECS:
        cte = _referenced_policy_refs_cte_sql(json_path)
        unreferenced_ref_keys = [
            row[0]
            for row in conn.execute(
                f"""
                {cte}
                SELECT ref.key
                FROM state_meta ref
                WHERE ref.key GLOB ?
                  AND LENGTH(ref.key) > ?
                  AND NOT EXISTS (
                      SELECT 1 FROM referenced_refs rr WHERE rr.ref_key = ref.key
                  )
                """,
                (
                    len(ref_prefix),
                    ref_prefix,
                    ref_prefix,
                    POLICY_PREFIX + "*",
                    ref_prefix + "*",
                    len(ref_prefix),
                ),
            ).fetchall()
        ]
        delete_orphan_lp_keys.extend(unreferenced_ref_keys)
    return delete_adm_keys, compact_adm_ids, compact_lp_keys, delete_orphan_lp_keys


def _partition_stale_delete_keys(
    delete_keys: Sequence[str],
) -> tuple[list[str], list[str], dict[str, list[str]]]:
    adm_delete_keys: list[str] = []
    lp_delete_keys: list[str] = []
    ref_delete_keys_by_prefix: dict[str, list[str]] = {
        ref_prefix: [] for _f, _rf, ref_prefix, _jp, _kf in _POLICY_REF_SPECS
    }
    for k in delete_keys:
        if k.startswith(RESULT_PREFIX):
            adm_delete_keys.append(k)
        elif k.startswith(POLICY_PREFIX):
            lp_delete_keys.append(k)
        else:
            for _f, _rf, ref_prefix, _jp, _kf in _POLICY_REF_SPECS:
                if k.startswith(ref_prefix) and len(k) > len(ref_prefix):
                    ref_delete_keys_by_prefix[ref_prefix].append(k)
                    break
    return adm_delete_keys, lp_delete_keys, ref_delete_keys_by_prefix


def _apply_admission_compactions(
    conn,
    compact_adm_ids: Sequence[str],
    *,
    cutoff: float,
    keep_n: int,
    adm_effective_ts_sql: str,
    adm_has_open_sql: str,
) -> int:
    touched = 0
    for adm_id in compact_adm_ids:
        result_key = RESULT_PREFIX + adm_id
        eligible = conn.execute(
            f"""
            SELECT LENGTH(COALESCE(sm.value, ''))
            FROM state_meta sm
            JOIN session_admissions sa ON sa.admission_id = ?
            LEFT JOIN sessions s ON s.id = sa.target_session_id
            WHERE sm.key = ?
              AND sa.status = 'terminal'
              AND LENGTH(COALESCE(sm.value, '')) > 4096
              AND NOT (
                  COALESCE(s.source, '') = 'webhook'
                  AND (s.ended_at IS NULL OR {adm_has_open_sql})
              )
              AND (
                  {adm_effective_ts_sql} < ?
                  OR (
                      SELECT COUNT(*)
                      FROM session_admissions sa2
                      JOIN state_meta sm2 ON sm2.key = ? || sa2.admission_id
                      WHERE sa2.target_session_id = sa.target_session_id
                        AND sa2.seq > sa.seq
                  ) >= ?
              )
            """,
            (adm_id, result_key, cutoff, RESULT_PREFIX, keep_n),
        ).fetchone()
        if eligible is None:
            continue
        before_len = eligible[0]
        _compact_result(conn, adm_id)
        after = conn.execute(
            "SELECT LENGTH(value) FROM state_meta WHERE key = ?", (result_key,)
        ).fetchone()
        if after is not None and after[0] < before_len:
            touched += 1
    return touched


def _apply_local_policy_compactions(
    conn,
    compact_lp_keys: Sequence[str],
    *,
    cutoff: float,
    sources_sql: str,
    lp_has_active_sql: str,
) -> int:
    touched = 0
    for lp_key in compact_lp_keys:
        if not lp_key.startswith(POLICY_PREFIX):
            continue
        sid = lp_key[len(POLICY_PREFIX):]
        row = conn.execute(
            f"""
            SELECT sm.value
            FROM state_meta sm
            JOIN sessions s ON s.id = ?
            WHERE sm.key = ?
              AND s.source IN ({sources_sql})
              AND s.ended_at IS NOT NULL AND s.ended_at < ?
              AND COALESCE(s.last_activity_at, s.started_at, 0) < ?
              AND COALESCE({_safe_json_text('sm.value', '$.request_id')}, '') NOT LIKE 'bot-chat:%'
              AND COALESCE({_safe_json_text('sm.value', '$.request_id')}, '') NOT LIKE 'a2a:%'
              AND NOT {lp_has_active_sql}
            """,
            (sid, lp_key, cutoff, cutoff, cutoff, cutoff),
        ).fetchone()
        if row is None or not isinstance(row[0], str):
            continue
        result = _compact_local_policy_blob(row[0])
        if result is None:
            continue
        compacted, ref_entries = result
        if len(compacted) < len(row[0]):
            for ref_key, blob in ref_entries:
                conn.execute(
                    "INSERT OR IGNORE INTO state_meta (key, value) VALUES (?, ?)",
                    (ref_key, blob),
                )
            conn.execute("UPDATE state_meta SET value = ? WHERE key = ?", (compacted, lp_key))
            touched += 1
    return touched


def _reclaim_unreferenced_policy_refs(
    conn,
    ref_delete_keys_by_prefix: dict[str, list[str]],
) -> int:
    touched = 0
    for _field, _ref_field, ref_prefix, json_path, _key_fn in _POLICY_REF_SPECS:
        candidates = ref_delete_keys_by_prefix[ref_prefix]
        if not candidates:
            continue
        cte = _referenced_policy_refs_cte_sql(json_path)
        for i in range(0, len(candidates), _SQL_IN_CHUNK):
            chunk = candidates[i:i + _SQL_IN_CHUNK]
            placeholders = ",".join("?" for _ in chunk)
            conn.execute(
                f"""
                {cte}
                DELETE FROM state_meta AS sm
                WHERE sm.key IN ({placeholders})
                  AND sm.key GLOB ?
                  AND LENGTH(sm.key) > ?
                  AND NOT EXISTS (
                      SELECT 1 FROM referenced_refs rr WHERE rr.ref_key = sm.key
                  )
                """,
                (
                    len(ref_prefix),
                    ref_prefix,
                    ref_prefix,
                    POLICY_PREFIX + "*",
                    *chunk,
                    ref_prefix + "*",
                    len(ref_prefix),
                ),
            )
            touched += int(conn.execute("SELECT changes()").fetchone()[0] or 0)
    return touched


def apply_stale_state_meta_batch(
    conn,
    *,
    delete_keys: Sequence[str] = (),
    compact_adm_ids: Sequence[str] = (),
    compact_lp_keys: Sequence[str] = (),
    max_age_s: float = _STALE_STATE_META_TTL_S,
    keep_recent_per_session: int = _KEEP_RECENT_ADMISSION_RESULTS_PER_SESSION,
    now: float | None = None,
) -> int:
    """Apply one bounded batch of ``state_meta`` evictions / compactions inside a write tx.

    Every eviction and compaction re-verifies full eligibility inside the write transaction so a
    concurrent turn, reopen, continuation tip, new admission, worker execution, or new
    ``config_json_ref`` / ``skills_prompt_ref`` reference arriving after the read-only scan is
    never raced or clobbered."""
    tables = {
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name IN ('state_meta', 'sessions', 'session_admissions', 'worker_executions')"
        )
    }
    if not {"state_meta", "sessions", "session_admissions"} <= tables:
        return 0
    has_workers = "worker_executions" in tables
    cutoff = (time.time() if now is None else float(now)) - float(max_age_s)
    keep_n = max(1, int(keep_recent_per_session))
    sources_sql = ", ".join(f"'{s}'" for s in _FINITE_INTERNAL_SOURCES)

    adm_has_active_sql = _lineage_has_active_sql("s", sa_alias="sa", has_workers=has_workers, sources_sql=sources_sql)
    adm_effective_ts_sql = _lineage_effective_ts_sql("s", sa_alias="sa")
    adm_has_open_sql = _lineage_has_open_sql("s", sa_alias="sa")
    lp_has_active_sql = _lineage_has_active_sql("s", lp_alias="sm", has_workers=has_workers, sources_sql=sources_sql)
    orphan_lp_ref_sql = _orphan_lp_referenced_exists_sql("sm", "?", has_workers=has_workers)

    adm_delete_keys, lp_delete_keys, ref_delete_keys_by_prefix = _partition_stale_delete_keys(delete_keys)

    touched = 0
    for k in adm_delete_keys:
        adm_id = k[len(RESULT_PREFIX):]
        cur = conn.execute(
            f"""
            DELETE FROM state_meta
            WHERE key = ?
              AND (
                EXISTS (
                    SELECT 1
                    FROM session_admissions sa
                    JOIN sessions s ON s.id = sa.target_session_id
                    WHERE sa.admission_id = ?
                      AND sa.status = 'terminal'
                      AND s.source IN ({sources_sql})
                      AND s.ended_at IS NOT NULL
                      AND s.ended_at < ?
                      AND COALESCE(s.last_activity_at, s.started_at, 0) < ?
                      AND NOT {adm_has_active_sql}
                )
                OR (
                    NOT EXISTS (SELECT 1 FROM session_admissions sa WHERE sa.admission_id = ?)
                    AND NOT EXISTS (SELECT 1 FROM state_meta ta WHERE ta.key = ?)
                )
              )
            """,
            (k, adm_id, cutoff, cutoff, cutoff, cutoff, adm_id, ADMISSION_PREFIX + adm_id),
        )
        touched += cur.rowcount or 0

    for k in lp_delete_keys:
        sid = k[len(POLICY_PREFIX):]
        cur = conn.execute(
            f"""
            DELETE FROM state_meta AS sm
            WHERE sm.key = ?
              AND json_valid(sm.value)
              AND {_safe_json_type('sm.value')} = 'object'
              AND {_safe_json_type('sm.value', '$.session_id')} = 'text'
              AND NOT {orphan_lp_ref_sql}
            """,
            (k, sid),
        )
        touched += cur.rowcount or 0

    touched += _apply_admission_compactions(
        conn,
        compact_adm_ids,
        cutoff=cutoff,
        keep_n=keep_n,
        adm_effective_ts_sql=adm_effective_ts_sql,
        adm_has_open_sql=adm_has_open_sql,
    )
    touched += _apply_local_policy_compactions(
        conn,
        compact_lp_keys,
        cutoff=cutoff,
        sources_sql=sources_sql,
        lp_has_active_sql=lp_has_active_sql,
    )
    touched += _reclaim_unreferenced_policy_refs(conn, ref_delete_keys_by_prefix)
    return touched


def prune_stale_state_meta(
    conn,
    *,
    max_age_s: float = _STALE_STATE_META_TTL_S,
    keep_recent_per_session: int = _KEEP_RECENT_ADMISSION_RESULTS_PER_SESSION,
    now: float | None = None,
) -> int:
    """Single-connection entry point (used by tests/tools) for stale ``state_meta`` eviction & compaction,
    plus 24h retention pruning of terminal ``worker_receipts`` rows."""
    from ..workers._runtime_workers import prune_terminal_worker_receipts

    scan_now = time.time() if now is None else float(now)
    del_adm, cmp_adm, cmp_lp, del_lp = collect_stale_state_meta_candidates(
        conn, max_age_s=max_age_s, keep_recent_per_session=keep_recent_per_session, now=scan_now,
    )
    touched = apply_stale_state_meta_batch(
        conn,
        delete_keys=del_adm + del_lp,
        compact_adm_ids=cmp_adm,
        compact_lp_keys=cmp_lp,
        max_age_s=max_age_s,
        keep_recent_per_session=keep_recent_per_session,
        now=scan_now,
    )
    touched += prune_terminal_worker_receipts(conn, max_age_s=max_age_s, now=scan_now)
    return touched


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
