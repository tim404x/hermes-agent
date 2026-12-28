"""Local conversation lineages: owners, segments and receipts."""


import json
import threading
from collections import OrderedDict

from persistence.sqlite._schema_ddl import (
    LOCAL_LINEAGE_LEN_EXPR, LOCAL_POLICY_GLOB_LITERAL, POLICY_PREFIX, local_policy_target_expr,
)
from persistence.sqlite._state.packed_rows import fetch_rows


# The receipts ``local_lineage_index`` selects (a lineage of more than one segment), as the indexed expression
# ``idx_state_meta_local_lineage`` (_schema_ddl.DEFERRED_INDEX_SQL) is built on: ``<expr> > 1`` is then an index
# seek over those few receipts instead of a JSON parse of every receipt (#152507). It must stay structurally
# identical to the index's expression (SQLite compares parsed expressions) or the planner falls back to the scan.
LOCAL_LINEAGE_INDEX = 'idx_state_meta_local_lineage'
LOCAL_LINEAGE_INDEX_SQL = f'CREATE INDEX IF NOT EXISTS {LOCAL_LINEAGE_INDEX} ON state_meta({LOCAL_LINEAGE_LEN_EXPR})'
# Owner and lineage extracted by SQLite (C, GIL released) rather than ``json.loads`` of a whole ~40 KB policy in
# Python. Same reading as before: an owner that is not a JSON string is no owner. No ORDER BY: sorting by key in SQL
# makes the planner walk the key index and evaluate the expression on every receipt instead of seeking this one;
# the caller sorts the few rows by key (the order the key scan had).
_MULTI_SEGMENT_RECEIPTS_SQL = (
    "SELECT key, CASE WHEN json_type(value, '$.session_id') = 'text' THEN json_extract(value, '$.session_id') END,"
    f" json_extract(value, '$.lineage') FROM state_meta WHERE {LOCAL_LINEAGE_LEN_EXPR} > 1")


API_BINDING_PREFIX = 'gateway.api.binding.v1.'


API_DECLARED_PREFIX = 'gateway.api.conversation.v1.'


POLICY_CONFIG_REF_PREFIX = 'gateway.policy_config_ref.v1:'
POLICY_SKILLS_REF_PREFIX = 'gateway.policy_skills_ref.v1:'

_POLICY_REF_FIELDS = (
    ('config_json', 'config_json_ref', POLICY_CONFIG_REF_PREFIX),
    ('skills_prompt', 'skills_prompt_ref', POLICY_SKILLS_REF_PREFIX),
)


def policy_config_ref_key(digest: str) -> str:
    """``state_meta`` key for a deduplicated ``policy.config_json`` blob."""
    return POLICY_CONFIG_REF_PREFIX + digest


def policy_skills_ref_key(digest: str) -> str:
    """``state_meta`` key for a deduplicated ``policy.skills_prompt`` blob."""
    return POLICY_SKILLS_REF_PREFIX + digest


def rehydrate_local_policy_receipt(conn, receipt):
    """Transparently resolve ``policy.config_json_ref`` and ``policy.skills_prompt_ref`` back to
    ``policy.config_json`` and ``policy.skills_prompt``.

    Compacted ended finite-worker receipts store deduplicated ``config_json`` and ``skills_prompt``
    blobs once under ``gateway.policy_config_ref.v1:<sha256>`` and
    ``gateway.policy_skills_ref.v1:<sha256>`` and replace the inline fields with ``*_ref`` digests.
    Returns a receipt dict with each referenced field restored (and its ``*_ref`` stripped) when
    present; returns *receipt* unchanged when no ref needs rehydration. Raises ``KeyError`` if any
    referenced blob is missing from ``state_meta``."""
    if not isinstance(receipt, dict):
        return receipt
    policy = receipt.get('policy')
    if not isinstance(policy, dict):
        return receipt
    restored_policy = None
    for field, ref_field, prefix in _POLICY_REF_FIELDS:
        if field in policy or ref_field not in policy:
            continue
        ref = policy.get(ref_field)
        if not isinstance(ref, str) or not ref:
            raise KeyError(f'invalid {ref_field}')
        if ref.startswith(prefix):
            digest = ref[len(prefix):]
            ref_key = ref
        else:
            digest = ref
            ref_key = prefix + ref
        if not digest:
            raise KeyError(f'invalid {ref_field}')
        row = conn.execute('SELECT value FROM state_meta WHERE key=?', (ref_key,)).fetchone()
        if row is None or not isinstance(row[0], str):
            raise KeyError(f'missing policy {field} ref: {ref_key}')
        if restored_policy is None:
            restored_policy = dict(policy)
        restored_policy.pop(ref_field, None)
        restored_policy[field] = row[0]
    if restored_policy is None:
        return receipt
    return {**receipt, 'policy': restored_policy}


def load_local_policy_receipt(conn, session_id):
    """Read and decode ``gateway.local_policy.v1:<session_id>`` from *conn* inside a single read
    snapshot, transparently rehydrating ``policy.config_json_ref`` and ``policy.skills_prompt_ref``
    back into ``policy.config_json`` and ``policy.skills_prompt``."""
    began = not conn.in_transaction
    if began:
        conn.execute('BEGIN')
    try:
        row = conn.execute('SELECT value FROM state_meta WHERE key=?', (POLICY_PREFIX + session_id,)).fetchone()
        if row is None:
            return None
        receipt = json.loads(row[0])
        return rehydrate_local_policy_receipt(conn, receipt)
    finally:
        if began and conn.in_transaction:
            conn.rollback()


def _policy_target(raw):
    """Current physical target a creation receipt routes to; None for a malformed receipt, which
    then stays (its own reads already refuse it as ``storage_unavailable``) and cannot abort
    the delete of an unrelated session."""
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return None
    entry = value.get('entry') if isinstance(value, dict) else None
    return entry.get('session_id') if isinstance(entry, dict) else None


def retire_local_receipts(conn, session_ids):
    """Deletion fence half for owner receipts. A local creation policy carries the launch request
    (``request_json``: a cron fire's job and raw prompt), so it goes exactly when its route does:
    when the receipt's current physical target is deleted (a pruned reset ancestor whose logical
    session lives on in a child keeps it). An API binding and the declared conversation key that
    resolves to it go with their id, so that key starts a fresh session."""
    targets = set(session_ids)
    if not targets:
        return
    # Prefix scans (GLOB uses the key index), not one LIKE per id: a prune retires thousands.
    from persistence.sqlite.conversation._store.receipt_scan_memo import enabled, receipt_projections
    if enabled():
        # apexfix: memoized retire_prunable receipt scan. Read-only use: this runs after the caller's
        # own writes, so moved receipts are parsed fresh but never remembered.
        gone = [key for key, (_ids, _derived, target) in receipt_projections(conn, remember=False)
                if target in targets]
    else:
        target_expr = local_policy_target_expr('value')
        gone = [key for (key,) in conn.execute(
            f"SELECT key FROM state_meta WHERE key GLOB {LOCAL_POLICY_GLOB_LITERAL} "
            f"AND {target_expr} IN (SELECT value FROM json_each(?))",
            (json.dumps(sorted(targets)),),
        )]
    gone += [key for key, value in conn.execute('SELECT key,value FROM state_meta WHERE key GLOB ?',
                                                (API_DECLARED_PREFIX + '*',)) if value in targets]
    gone += [API_BINDING_PREFIX + sid for sid in targets]
    conn.executemany('DELETE FROM state_meta WHERE key=?', [(key,) for key in gone])


def local_lineage_owner(conn, session_id):
    """The creation id whose receipt lineage holds physical segment *session_id* (a reset or
    compression child, which carries the owner as ``chat_id``); *session_id* itself otherwise."""
    row = conn.execute('SELECT chat_id FROM sessions WHERE id=?', (session_id,)).fetchone()
    owner = row[0] if row else None
    if not owner or owner == session_id:
        return session_id
    saved = conn.execute('SELECT value FROM state_meta WHERE key=?', (POLICY_PREFIX + owner,)).fetchone()
    try:
        lineage = json.loads(saved[0]).get('lineage') if saved else None
    except (TypeError, ValueError, AttributeError):
        return session_id
    return owner if isinstance(lineage, list) and session_id in lineage else session_id


def _is_local_route(route):
    """Whether *route* is a LOCAL chat's session key (``agent:<namespace>:local:...``)."""
    return isinstance(route, str) and route.startswith('agent:') and ':local:' in route


def _reset_from(model_config):
    try:
        config = json.loads(model_config or '{}')
    except (TypeError, ValueError):
        return None
    return config.get('_reset_from') if isinstance(config, dict) else None


def recovered_local_lineage(conn, owner):
    """The segments of the local chat *owner* rebuilt from its rows, for a delete when its creation receipt is gone:
    from *owner* (a local root, which carries itself as ``chat_id``), each ``/new`` child that names its parent in
    ``_reset_from`` and each compression chain step, carrying the owner's ``chat_id``, route and user. A fork is
    neither. None for a row that is not a local chat's root; ``storage_unavailable`` when the walk cannot be
    established (two children each claiming the next step, or a chain past the cap)."""
    from persistence.core.errors import AuthorityRefusal
    from .compression import _CHAIN_CAP, _CHAIN_STEP_SQL
    root = conn.execute('SELECT chat_id, session_key, user_id FROM sessions WHERE id=?', (owner,)).fetchone()
    if root is None or root[0] != owner or not _is_local_route(root[1]):
        return None
    same = 'chat_id=? AND session_key IS ? AND user_id IS ?'
    lineage = [owner]
    for _ in range(_CHAIN_CAP):
        tip = lineage[-1]
        ended = conn.execute('SELECT end_reason FROM sessions WHERE id=?', (tip,)).fetchone()[0]
        steps = []
        if ended == 'session_reset':
            steps = [sid for sid, config in conn.execute(
                f'SELECT id, model_config FROM sessions WHERE parent_session_id=? AND {same}', (tip, *root))
                if _reset_from(config) == tip]
        elif ended == 'compression':
            step = conn.execute(_CHAIN_STEP_SQL, (tip,)).fetchone()
            if step is not None and conn.execute(f'SELECT 1 FROM sessions WHERE id=? AND {same}',
                                                 (step[0], *root)).fetchone():
                steps = [step[0]]
        if len(steps) > 1:
            raise AuthorityRefusal('storage_unavailable')
        if not steps or steps[0] in lineage:
            return lineage
        lineage.append(steps[0])
    raise AuthorityRefusal('storage_unavailable')


def delete_lineage_owner(conn, session_id):
    """The creation id a delete of *session_id* answers for: ``local_lineage_owner``, except that a segment of a local
    chat (its ``chat_id`` names a root that carries itself) whose owner receipt cannot vouch for it still answers for
    that owner: when the receipt is gone and the rows' verified lineage (``recovered_local_lineage``) holds the
    segment, and whenever the receipt does not read as a receipt, so the delete refuses instead of taking the lone
    segment. A readable receipt whose lineage leaves the segment out (a fork) keeps it its own."""
    from persistence.core.errors import AuthorityRefusal
    owner = local_lineage_owner(conn, session_id)
    row = conn.execute('SELECT chat_id FROM sessions WHERE id=?', (session_id,)).fetchone()
    root = row[0] if row else None
    if owner != session_id or not root or root == session_id:
        return owner
    if conn.execute('SELECT 1 FROM sessions WHERE id=? AND chat_id=?', (root, root)).fetchone() is None:
        return session_id
    saved = conn.execute('SELECT value FROM state_meta WHERE key=?', (POLICY_PREFIX + root,)).fetchone()
    if saved is None:
        try:
            recovered = recovered_local_lineage(conn, root)
        except AuthorityRefusal:
            return root
        return root if recovered and session_id in recovered else session_id
    from persistence.sqlite.conversation._store.local_lineage import validate_local_lineage
    try:
        receipt = json.loads(saved[0])
        if not isinstance(receipt, dict):
            return root
        validate_local_lineage(conn, receipt)
    except (AuthorityRefusal, KeyError, TypeError, ValueError):
        return root
    return session_id


def owned_lineage_ids(conn, session_id):
    """[session_id] for any row outside a local reset/compression lineage, else the whole
    conversation (*session_id* first). Any segment deletes as all of it: the owner's policy goes
    with its current target, and an earlier segment's gap breaks the lineage, so a lone segment
    delete strands the rest (and the owner's queued work) readable but never continuable."""
    return list(dict.fromkeys([session_id, *local_conversation_ids(conn, session_id)]))


def local_conversation_ids(conn, session_id):
    """Every row of the local conversation *session_id* belongs to: its creation id first, then
    each segment of the receipt lineage. A canonical reset never forks the logical session (one
    policy, FIFO and generation), so listing, delete and retirement treat these ids as one."""
    owner = local_lineage_owner(conn, session_id)
    saved = conn.execute('SELECT value FROM state_meta WHERE key=?', (POLICY_PREFIX + owner,)).fetchone()
    try:
        lineage = json.loads(saved[0]).get('lineage') if saved else None
    except (TypeError, ValueError, AttributeError):
        lineage = None
    if not isinstance(lineage, list):
        return [session_id]
    return list(dict.fromkeys([owner, *(sid for sid in lineage if isinstance(sid, str))]))


def local_lineage_index(conn):
    """``(superseded, heads)`` for listing a local conversation as one row, as
    ``acp_adapter.catalog`` does: a canonical reset keeps the creation id as the owner and moves the
    transcript to a child, so every segment is one conversation. ``superseded`` holds the listable
    roots of earlier reset segments (filtered in SQL, before paging); ``heads`` maps the latest
    reset segment to ``(owner, lineage)`` for the row that represents the conversation. A delete
    of that row removes the whole lineage (``hermes_state_mutation_guards.delete_targets``)."""
    superseded, heads = set(), {}
    receipts = []
    for _key, owner, raw_lineage in sorted(fetch_rows(conn, _MULTI_SEGMENT_RECEIPTS_SQL), key=lambda row: row[0]):
        lineage = json.loads(raw_lineage)
        if isinstance(owner, str) and all(isinstance(sid, str) for sid in lineage):
            receipts.append((owner, lineage))
    if not receipts:
        return superseded, heads
    segments = json.dumps([sid for _owner, lineage in receipts for sid in lineage])
    ended = dict(map(tuple, fetch_rows(
        conn, 'SELECT id,end_reason FROM sessions WHERE id IN (SELECT value FROM json_each(?))', (segments,))))
    for owner, lineage in receipts:
        starts = [sid for i, sid in enumerate(lineage) if i == 0 or ended.get(lineage[i - 1]) == 'session_reset']
        superseded.update(starts[:-1])
        heads[starts[-1]] = (owner, lineage)
    return superseded, heads


def _lineage_version(conn):
    # data_version sees OTHER connections' commits; total_changes sees this connection's writes.
    return conn.total_changes, conn.execute('PRAGMA main.data_version').fetchone()[0]


def _copy_lineage_index(value):
    superseded, heads = value
    return set(superseded), {key: (owner, list(lineage)) for key, (owner, lineage) in heads.items()}


def _receipts_indexed(conn):
    """Whether this store has ``idx_state_meta_local_lineage`` on exactly this expression (a writable open of a
    current build creates it). An index of that name on any other expression is not one the planner can seek with
    ``_MULTI_SEGMENT_RECEIPTS_SQL``: the store keeps the memoized receipt pass then."""
    row = conn.execute("SELECT sql FROM sqlite_master WHERE type = 'index' AND name = ?",
                       (LOCAL_LINEAGE_INDEX,)).fetchone()
    return (
        row is not None
        and isinstance(row[0], str)
        and row[0].strip() == LOCAL_LINEAGE_INDEX_SQL.replace('IF NOT EXISTS ', '', 1).strip()
    )


def _cached_local_lineage_index(db, conn):
    # Owned by this SessionDB, not a process-global path/id cache. Bound retained connections
    # across read-pool churn and close/reopen; a closed/replaced connection cannot match a new one.
    cache, lock = db.__dict__.setdefault('_local_lineage_cache', (OrderedDict(), threading.Lock()))
    if conn.in_transaction:
        # A snapshot or uncommitted answer must never outlive its transaction (including rollback).
        with lock:
            cache.pop(conn, None)
        return local_lineage_index(conn)
    if _receipts_indexed(conn):
        # Reuse within an unchanged connection snapshot (e.g. list_sessions + count_sessions on the
        # same pooled RO reader): avoids re-parsing ~100+ multi-segment JSON receipts (~10-15 ms GIL CPU)
        # twice per sidebar refresh while preserving exact snapshot semantics on any commit.
        cache, lock = db.__dict__['_local_lineage_cache']
        version = _lineage_version(conn)
        with lock:
            saved = cache.get(conn)
            if saved is not None and saved[0] == version:
                cache.move_to_end(conn)
                return _copy_lineage_index(saved[1])
        conn.execute('BEGIN')  # the receipts and the segments' end_reason: one snapshot
        try:
            value = local_lineage_index(conn)
        finally:
            if conn.in_transaction:
                conn.execute('ROLLBACK')
        if not conn.in_transaction and _lineage_version(conn) == version:
            with lock:
                cache[conn] = (version, value)
                cache.move_to_end(conn)
                if len(cache) > 8:
                    cache.popitem(last=False)
        return _copy_lineage_index(value)
    # Browse handles are opened per request, so their connection's cache below never hits twice: a
    # store that has not moved shares one projection across every read-only handle (``listing_memo``).
    from persistence.sqlite.conversation._store.listing_memo import memoized
    return _copy_lineage_index(memoized(db, 'local_lineage_index', (), lambda: _connection_lineage_index(db, conn),
                                        weigh=lambda value: len(value[0]) + len(value[1])))


def _connection_lineage_index(db, conn):
    cache, lock = db.__dict__['_local_lineage_cache']
    version = _lineage_version(conn)
    with lock:
        saved = cache.get(conn)
        if saved is not None and saved[0] == version:
            cache.move_to_end(conn)
            return _copy_lineage_index(saved[1])
    # A commit anywhere in the store moved this connection's version: re-parse only the receipts that
    # moved (a busy profile holds thousands of 36 KB receipts), never the whole table again.
    from persistence.sqlite.conversation._store.local_lineage_memo import memoized_local_lineage_index
    value = memoized_local_lineage_index(db, conn)
    # A concurrent writer may commit between the receipt scan and the end_reason reads. Never
    # publish that in-flight projection as a stable cache entry; the next call must rebuild it.
    if not conn.in_transaction and _lineage_version(conn) == version:
        with lock:
            cache[conn] = (version, value)
            cache.move_to_end(conn)
            if len(cache) > 8:
                cache.popitem(last=False)
    return _copy_lineage_index(value)


def exclude_superseded_segments(db, where_clauses, params):
    """Drop earlier reset segments from a listing or count query (one conversation, one row),
    in SQL before paging; returns ``heads`` for :func:`annotate_local_lineages`."""
    # Through the reader every other listing read uses: the index now reads ``sessions`` on every
    # miss, so it can be the first to meet a damaged store, and that must latch like any read.
    superseded, heads = db._read_retrying_ioerr(lambda conn: _cached_local_lineage_index(db, conn))
    if superseded:
        where_clauses.append("s.id NOT IN (SELECT value FROM json_each(?))")
        params.append(json.dumps(sorted(superseded)))
    return heads


def annotate_local_lineages(sessions, heads):
    """Name every segment on the conversation's representative row (``_lineage_ids``, which the
    Desktop matches deletes, tombstones and stored ids against). ``_lineage_root_id`` stays the
    compression root: pins and archive flags live on the listed segment's own chain."""
    for row in sessions:
        found = heads.get(row.get('_lineage_root_id') or row['id'])
        if found is not None:
            row['_lineage_ids'] = list(dict.fromkeys([*found[1], *(row.get('_lineage_ids') or ())]))
    return sessions
