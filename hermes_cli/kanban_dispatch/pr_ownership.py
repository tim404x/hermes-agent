"""Structured PR ownership resolution for the ``active_pr`` respawn guard.

A comment on ``task_id`` citing a GitHub PR URL normally triggers the
``active_pr`` respawn guard to prevent duplicate PR creation. Cross-card
status comments (e.g. a sibling card posting its PR link onto a coordinator
card) are excluded ONLY when explicit structured board publication evidence
uniquely attributes every cited PR in that comment to a single existing other
task and not to ``task_id``.

Everything ambiguous fails closed (keeps ``active_pr``):
- PRs with no explicit structured owner (e.g. worker crashed before reporting
  publication metadata, or another card only cited the URL in free-form keys)
- PRs mentioned only in arbitrary comments or run summaries on other cards
- PRs claimed by multiple distinct cards or by ``task_id`` itself
- Non-exact prose values, invalid UTF-8, bad receipt digests/schemas/board IDs,
  unrecognized URL segment continuations, or corrupt/unparseable JSON
- Historical schemas missing newer tables/columns without a clear foreign owner
"""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator, Optional

PRKey = tuple[str, str, str]

# Exact GitHub PR URL accepted in structured publication fields (optional trailing '/').
# Cap PR digits at 19 (64-bit) so oversized digit runs stay unparseable (fail closed)
# instead of tripping Python's int-string conversion limit.
_EXACT_PR_URL_RE = re.compile(
    r"https?://github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)/pull/([1-9][0-9]{0,18})/?$",
    re.IGNORECASE,
)

# Only explicit PR publication fields prove authorship on their own. Free-form
# metadata keys (such as ``pr_url`` or ``pr``) can be written by audit/review
# cards referencing another card's PR, so they cannot clear another card's guard
# without corroborating publication evidence.
_EXPLICIT_PR_PUBLICATION_KEYS = ("published_pr",)

# Diagnostic crash-recovery fields (captured worker stdout) are excluded from
# self-claim extraction so a coordinator that printed a sibling's PR before
# crashing does not self-claim that sibling's PR.
_DIAGNOSTIC_METADATA_KEYS = frozenset({"worker_output"})

# Only explicit publication/handoff outcomes can prove foreign ownership from task_runs.
_FOREIGN_OWNER_RUN_OUTCOMES = frozenset({"completed", "review_requested"})

# Valid characters immediately following a PR number match in comment text.
# Anything else (e.g. ``/pull/12%33`` or ``/pull/12abc``) fails closed.
_PR_URL_END_CHARS = frozenset("/?#)]}>\"'`,;.:! \t\r\n")


def _lossy_text(value: Any) -> Any:
    """Coerce raw SQLite BLOB/memoryview cells to str without raising on invalid UTF-8."""
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, memoryview):
        return value.tobytes().decode("utf-8", errors="replace")
    return value


def _strict_utf8_bytes(value: Any) -> tuple[Optional[str], Optional[bytes]]:
    """Decode raw SQLite BLOB/TEXT strictly as UTF-8 for positive ownership evidence."""
    if value is None:
        return None, None
    if isinstance(value, str):
        raw_bytes = value.encode("utf-8")
        return value, raw_bytes
    if isinstance(value, (bytes, bytearray)):
        raw_bytes = bytes(value)
    elif isinstance(value, memoryview):
        raw_bytes = value.tobytes()
    else:
        return None, None
    try:
        return raw_bytes.decode("utf-8", errors="strict"), raw_bytes
    except UnicodeDecodeError:
        return None, raw_bytes


def _strict_json_dict(raw_value: Any) -> tuple[Optional[dict[str, Any]], Optional[bytes]]:
    """Parse strictly-UTF-8 JSON into a dict without risking RecursionError."""
    text, raw_bytes = _strict_utf8_bytes(raw_value)
    if text is None:
        return None, raw_bytes
    try:
        parsed = json.loads(text)
    except (ValueError, TypeError, RecursionError):
        return None, raw_bytes
    return (parsed, raw_bytes) if isinstance(parsed, dict) else (None, raw_bytes)


def canonical_pr_key(value: Any) -> Optional[PRKey]:
    """Normalize an exact GitHub PR URL to ``(owner_lower, repo_lower, number_str)``."""
    if not isinstance(value, str):
        return None
    match = _EXACT_PR_URL_RE.fullmatch(value.strip())
    if not match:
        return None
    return (match.group(1).lower(), match.group(2).lower(), match.group(3))


def _extract_corrupt_pr_keys(raw_value: Any, pr_url_re: re.Pattern[str]) -> set[PRKey]:
    """Byte-safe PR URL extraction for corrupt/non-exact rows (fail-closed ambiguity).

    Handles NUL-delimited BLOBs and JSON-escaped ``\\/`` slashes so competing or
    corrupt claims cannot hide behind invalid encoding or slash escaping.
    """
    raw = _lossy_text(raw_value)
    if not isinstance(raw, str) or not raw:
        return set()
    normalized = raw.replace("\x00", " ").replace(r"\/", "/")
    found: set[PRKey] = set()
    for match in pr_url_re.finditer(normalized):
        key = canonical_pr_key(match.group(0))
        if key is not None:
            found.add(key)
    return found


def _extract_nested_pr_keys(
    obj: Any, pr_url_re: re.Pattern[str], *, skip_top_keys: frozenset[str] = frozenset()
) -> set[PRKey]:
    """Iteratively extract PR keys from string leaves of a decoded JSON value."""
    found: set[PRKey] = set()
    if isinstance(obj, dict) and skip_top_keys:
        stack: list[Any] = [v for k, v in obj.items() if k not in skip_top_keys]
    else:
        stack = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, str):
            for match in pr_url_re.finditer(cur):
                key = canonical_pr_key(match.group(0))
                if key is not None:
                    found.add(key)
        elif isinstance(cur, dict):
            stack.extend(cur.values())
        elif isinstance(cur, list):
            stack.extend(cur)
    return found


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ? LIMIT 1",
        (table,),
    ).fetchone()
    if exists is None:
        return set()
    return {str(row[1]) for row in conn.execute(f"PRAGMA table_info({table})")}


def _current_board_id(conn: sqlite3.Connection) -> Optional[str]:
    cols = _table_columns(conn, "kanban_receipt_meta")
    if not {"key", "value"} <= cols:
        return None
    row = conn.execute(
        "SELECT CAST(value AS BLOB) FROM kanban_receipt_meta WHERE key = 'board_id' LIMIT 1"
    ).fetchone()
    if row is None or row[0] is None:
        return None
    val, _ = _strict_utf8_bytes(row[0])
    return val if val else None


@dataclass
class _BoardPrOwnershipIndex:
    """Single-read snapshot of structured PR ownership claims across a board."""

    owners: dict[PRKey, set[str]] = field(default_factory=lambda: defaultdict(set))
    self_claims: dict[PRKey, set[str]] = field(default_factory=lambda: defaultdict(set))
    non_pub_claims: dict[PRKey, set[str]] = field(default_factory=lambda: defaultdict(set))
    ambiguous: set[PRKey] = field(default_factory=set)

    def is_demonstrably_foreign(self, task_id: str, key: PRKey) -> bool:
        if key in self.ambiguous:
            return False
        if task_id in self.self_claims.get(key, ()):
            return False
        key_owners = self.owners.get(key, ())
        if len(key_owners) != 1 or task_id in key_owners:
            return False
        if self.non_pub_claims.get(key, set()) - key_owners:
            return False
        return True

    def record_metadata_claims(
        self, meta: dict[str, Any], tid: str, pr_url_re: re.Pattern[str], *, positive: bool
    ) -> None:
        target = self.owners if positive else self.non_pub_claims
        for key_name in _EXPLICIT_PR_PUBLICATION_KEYS:
            if key_name not in meta:
                continue
            val = meta[key_name]
            if val is None:
                continue
            if isinstance(val, str):
                pr_key = canonical_pr_key(val)
                if pr_key is not None:
                    target[pr_key].add(tid)
                else:
                    self.ambiguous.update(_extract_corrupt_pr_keys(val, pr_url_re))
            else:
                self.ambiguous.update(_extract_nested_pr_keys(val, pr_url_re))

        # Any PR cited in a task's own structured metadata (excluding crash stdout)
        # prevents that PR from ever being treated as foreign to that task.
        for pr_key in _extract_nested_pr_keys(
            meta, pr_url_re, skip_top_keys=_DIAGNOSTIC_METADATA_KEYS
        ):
            self.self_claims[pr_key].add(tid)


def _scan_completion_contracts(
    conn: sqlite3.Connection, index: _BoardPrOwnershipIndex, pr_url_re: re.Pattern[str]
) -> None:
    if not {"id", "completion_contract"} <= _table_columns(conn, "tasks"):
        return
    cur = conn.execute(
        "SELECT id, CAST(completion_contract AS BLOB) FROM tasks "
        "WHERE completion_contract IS NOT NULL AND completion_contract != 'local-only'"
    )
    for tid, raw_contract in cur:
        text, _ = _strict_utf8_bytes(raw_contract)
        key = canonical_pr_key(text) if text is not None else None
        if key is not None:
            index.owners[key].add(tid)
        else:
            index.ambiguous.update(_extract_corrupt_pr_keys(raw_contract, pr_url_re))


def _scan_pr_events(
    conn: sqlite3.Connection, index: _BoardPrOwnershipIndex, pr_url_re: re.Pattern[str]
) -> None:
    if not {"task_id", "kind", "payload"} <= _table_columns(conn, "task_events"):
        return
    cur = conn.execute(
        "SELECT e.task_id, e.kind, CAST(e.payload AS BLOB) FROM task_events e "
        "INNER JOIN tasks t ON t.id = e.task_id "
        "WHERE e.kind IN ('pr_contract_bound', 'pr_acceptance') AND e.payload IS NOT NULL"
    )
    for tid, kind, raw_payload in cur:
        data, _ = _strict_json_dict(raw_payload)
        if data is None:
            index.ambiguous.update(_extract_corrupt_pr_keys(raw_payload, pr_url_re))
            continue
        if kind == "pr_contract_bound":
            val = data.get("pr")
            key = canonical_pr_key(val)
            if key is not None:
                index.owners[key].add(tid)
            elif val is not None:
                index.ambiguous.update(_extract_nested_pr_keys(val, pr_url_re))
        elif kind == "pr_acceptance":
            val = data.get("pr_url")
            key = canonical_pr_key(val)
            if data.get("ok") is True:
                if key is not None:
                    index.owners[key].add(tid)
                elif val is not None:
                    index.ambiguous.update(_extract_nested_pr_keys(val, pr_url_re))
            else:
                for hit in _extract_nested_pr_keys(data, pr_url_re):
                    index.self_claims[hit].add(tid)


def _verify_receipt_manifest(
    *,
    completion_id: Any,
    board_id: Any,
    task_id: str,
    input_rev: Any,
    attempt: Any,
    run_id: Any,
    status: Any,
    artifact_uri: Any,
    expected_sha256: Any,
    raw_manifest: Any,
    current_board_id: Optional[str],
) -> Optional[dict[str, Any]]:
    """Verify receipt schema, identity, URI, and SHA-256 digest matching
    ``verify_result_receipt(..., check_artifacts=False)`` without filesystem I/O."""
    cid_text, _ = _strict_utf8_bytes(completion_id)
    bid_text, _ = _strict_utf8_bytes(board_id)
    rev_text, _ = _strict_utf8_bytes(input_rev)
    status_text, _ = _strict_utf8_bytes(status)
    uri_text, _ = _strict_utf8_bytes(artifact_uri)
    sha_text, _ = _strict_utf8_bytes(expected_sha256)
    if not (cid_text and bid_text and rev_text is not None and status_text and uri_text and sha_text):
        return None
    if current_board_id is None or bid_text != current_board_id:
        return None
    manifest, raw_bytes = _strict_json_dict(raw_manifest)
    if manifest is None or raw_bytes is None:
        return None
    if hashlib.sha256(raw_bytes).hexdigest() != sha_text:
        return None
    for field_name, expected in (
        ("completion_id", cid_text),
        ("board_id", bid_text),
        ("task_id", task_id),
        ("input_rev", rev_text),
        ("attempt", attempt),
        ("run_id", run_id),
        ("status", status_text),
    ):
        if manifest.get(field_name) != expected:
            return None
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, list):
        return None
    manifest_uri = f"receipt://{bid_text}/{cid_text}/manifest"
    schema = manifest.get("schema")
    if schema == "kanban_result_manifest_v1":
        expected_uri = (
            artifacts[0].get("uri")
            if len(artifacts) == 1 and isinstance(artifacts[0], dict)
            else manifest_uri
        )
    elif schema == "kanban_result_manifest_v2" and manifest.get("artifact_uri") == manifest_uri:
        expected_uri = manifest_uri
    else:
        return None
    if uri_text != expected_uri:
        return None
    return manifest


def _scan_receipts(
    conn: sqlite3.Connection, index: _BoardPrOwnershipIndex, pr_url_re: re.Pattern[str]
) -> None:
    required = {
        "completion_id",
        "board_id",
        "task_id",
        "input_rev",
        "attempt",
        "run_id",
        "status",
        "artifact_uri",
        "sha256",
        "manifest_json",
    }
    if not required <= _table_columns(conn, "kanban_result_receipts"):
        return
    board_id = _current_board_id(conn)
    cur = conn.execute(
        "SELECT CAST(r.completion_id AS BLOB), CAST(r.board_id AS BLOB), r.task_id, "
        "CAST(r.input_rev AS BLOB), r.attempt, r.run_id, CAST(r.status AS BLOB), "
        "CAST(r.artifact_uri AS BLOB), CAST(r.sha256 AS BLOB), CAST(r.manifest_json AS BLOB) "
        "FROM kanban_result_receipts r "
        "INNER JOIN tasks t ON t.id = r.task_id "
        "WHERE r.manifest_json IS NOT NULL"
    )
    for (
        cid_raw,
        bid_raw,
        tid,
        rev_raw,
        attempt,
        run_id,
        status_raw,
        uri_raw,
        sha_raw,
        raw_manifest,
    ) in cur:
        manifest = _verify_receipt_manifest(
            completion_id=cid_raw,
            board_id=bid_raw,
            task_id=tid,
            input_rev=rev_raw,
            attempt=attempt,
            run_id=run_id,
            status=status_raw,
            artifact_uri=uri_raw,
            expected_sha256=sha_raw,
            raw_manifest=raw_manifest,
            current_board_id=board_id,
        )
        if manifest is None:
            index.ambiguous.update(_extract_corrupt_pr_keys(raw_manifest, pr_url_re))
            continue
        meta = manifest.get("metadata")
        if isinstance(meta, dict):
            # Inspect only structured publication metadata — never narrative summary/result.
            index.record_metadata_claims(meta, tid, pr_url_re, positive=True)


def _scan_runs(
    conn: sqlite3.Connection, index: _BoardPrOwnershipIndex, pr_url_re: re.Pattern[str]
) -> None:
    if not {"task_id", "outcome", "metadata"} <= _table_columns(conn, "task_runs"):
        return
    cur = conn.execute(
        "SELECT r.task_id, r.outcome, CAST(r.metadata AS BLOB) FROM task_runs r "
        "INNER JOIN tasks t ON t.id = r.task_id "
        "WHERE r.metadata IS NOT NULL"
    )
    for tid, outcome, raw_meta in cur:
        meta, _ = _strict_json_dict(raw_meta)
        if meta is None:
            index.ambiguous.update(_extract_corrupt_pr_keys(raw_meta, pr_url_re))
            continue
        index.record_metadata_claims(
            meta, tid, pr_url_re, positive=outcome in _FOREIGN_OWNER_RUN_OUTCOMES
        )


def _build_board_index(
    conn: sqlite3.Connection, pr_url_re: re.Pattern[str]
) -> _BoardPrOwnershipIndex:
    index = _BoardPrOwnershipIndex()
    started_txn = False
    if not conn.in_transaction:
        try:
            conn.execute("BEGIN DEFERRED")
            started_txn = True
        except sqlite3.Error:
            started_txn = False
    try:
        _scan_completion_contracts(conn, index, pr_url_re)
        _scan_pr_events(conn, index, pr_url_re)
        _scan_receipts(conn, index, pr_url_re)
        _scan_runs(conn, index, pr_url_re)
    finally:
        if started_txn:
            with contextlib.suppress(sqlite3.Error):
                conn.rollback()
    return index


def _conn_state_token(conn: sqlite3.Connection) -> tuple[int, int]:
    """Change-detection token invalidated by commits on any connection."""
    dv_row = conn.execute("PRAGMA data_version").fetchone()
    dv = int(dv_row[0]) if dv_row is not None else 0
    return (dv, int(conn.total_changes))


@dataclass
class _TickPrScope:
    conn: sqlite3.Connection
    index: Optional[_BoardPrOwnershipIndex] = None
    pr_url_re: Optional[re.Pattern[str]] = None
    state_token: Optional[tuple[int, int]] = None


_ACTIVE_TICK_SCOPE: contextvars.ContextVar[Optional[_TickPrScope]] = contextvars.ContextVar(
    "kanban_active_pr_ownership_scope", default=None
)


@contextlib.contextmanager
def pr_ownership_scope(conn: sqlite3.Connection) -> Iterator[None]:
    """Lazily reuse one board publication scan across a single dispatch tick,
    invalidating automatically if any connection commits a write."""
    token = _ACTIVE_TICK_SCOPE.set(_TickPrScope(conn=conn))
    try:
        yield
    finally:
        _ACTIVE_TICK_SCOPE.reset(token)


def _get_board_index(
    conn: sqlite3.Connection, pr_url_re: re.Pattern[str]
) -> _BoardPrOwnershipIndex:
    scope = _ACTIVE_TICK_SCOPE.get()
    if scope is not None and scope.conn is conn:
        state_token = _conn_state_token(conn)
        if (
            scope.index is None
            or scope.pr_url_re != pr_url_re
            or scope.state_token != state_token
        ):
            scope.index = _build_board_index(conn, pr_url_re)
            scope.pr_url_re = pr_url_re
            scope.state_token = _conn_state_token(conn)
        return scope.index
    return _build_board_index(conn, pr_url_re)


def _has_clean_pr_segment_boundary(body: str, end_pos: int) -> bool:
    return end_pos >= len(body) or body[end_pos] in _PR_URL_END_CHARS


def filter_active_pr_comment_rows(
    conn: sqlite3.Connection,
    task_id: str,
    comment_rows: Iterable[tuple[int, Optional[int], Any]],
    pr_url_re: re.Pattern[str],
) -> list[tuple[int, Optional[int]]]:
    """Return ``(timestamp, comment_id)`` pairs for comments that still guard
    ``task_id`` as ``active_pr``.

    A comment containing PR URLs is excluded only when every PR URL in that
    comment ends on a clean segment boundary, parses cleanly, and has a single
    unambiguous explicit structured owner task distinct from ``task_id``. All
    other comments fail closed and keep their entry in the returned list.
    """
    parsed: list[tuple[int, Optional[int], set[PRKey], bool]] = []
    has_any_key = False

    for ts, comment_id, raw_body in comment_rows:
        body = _lossy_text(raw_body) or ""
        keys: set[PRKey] = set()
        has_unparsed = False
        matched_any = False
        for match in pr_url_re.finditer(body):
            matched_any = True
            if not _has_clean_pr_segment_boundary(body, match.end()):
                has_unparsed = True
                continue
            key = canonical_pr_key(match.group(0))
            if key is None:
                has_unparsed = True
            else:
                keys.add(key)
        if matched_any:
            parsed.append((ts, comment_id, keys, has_unparsed))
            if keys:
                has_any_key = True

    if not parsed:
        return []

    index = _get_board_index(conn, pr_url_re) if has_any_key else _BoardPrOwnershipIndex()

    guard_rows: list[tuple[int, Optional[int]]] = []
    for ts, comment_id, keys, has_unparsed in parsed:
        if has_unparsed or not keys:
            guard_rows.append((ts, comment_id))
            continue
        if all(index.is_demonstrably_foreign(task_id, key) for key in keys):
            continue
        guard_rows.append((ts, comment_id))
    return guard_rows


def promotion_event_payload(
    conn: sqlite3.Connection,
    task_id: str,
    from_status: Optional[str],
    to_status: str,
    **extra: Any,
) -> Optional[dict[str, Any]]:
    """Build event payload for ``promoted`` / ``promoted_manual`` / ``status``
    transitions, stamping ``from_status`` and ``zero_prior_runs`` on
    ``todo -> ready`` so a later failed launch cannot revoke zero-run
    eligibility for pre-promotion PR citations."""
    payload: dict[str, Any] = dict(extra)
    if to_status != "ready" and "status" not in payload:
        payload["status"] = to_status
    if from_status == "todo" and to_status == "ready":
        has_runs = (
            conn.execute(
                "SELECT 1 FROM task_runs WHERE task_id = ? LIMIT 1",
                (task_id,),
            ).fetchone()
            is not None
        )
        payload["from_status"] = "todo"
        payload["zero_prior_runs"] = not has_runs
    elif from_status is not None and (payload or from_status != "todo"):
        payload["from_status"] = from_status
        payload["zero_prior_runs"] = False
    return payload or None


def filter_active_pr_comment_times(
    conn: sqlite3.Connection,
    task_id: str,
    comment_rows: Iterable[tuple[int, Any]],
    pr_url_re: re.Pattern[str],
) -> list[int]:
    """Return timestamps of comments that still guard ``task_id`` as ``active_pr``."""
    return [
        ts
        for ts, _cid in filter_active_pr_comment_rows(
            conn,
            task_id,
            ((ts, None, body) for ts, body in comment_rows),
            pr_url_re,
        )
    ]
