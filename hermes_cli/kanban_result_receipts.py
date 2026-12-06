"""Immutable result receipts, content-addressed manifests, and outbox/adoption helpers for Kanban.

Delivery semantics (canonical durable event path):
- Completion persists ``tasks.status = 'done'``, run closure, an immutable
  ``kanban_result_receipts`` row, the canonical ``task_events`` (``kind='completed'``)
  row, and a ``kanban_result_outbox`` pending delivery intent inside the SAME
  ``write_txn`` (result-before-notify).
- The existing gateway and TUI notifiers continue to read ``task_events`` via
  ``kanban_notify_subs`` (no duplicate notification channel). Delivery is
  **at-least-once with completion-ID deduplication** (per-subscription
  ``kanban_result_deliveries`` + ``last_ping_event_id``/``last_event_id``):
  retries after transient send or wake failures do not resend already-recorded
  pings or already-settled completions, while external messaging transports
  cannot guarantee exactly-once delivery across a crash between remote accept
  and local checkpoint persistence.

Split out of ``hermes_cli.kanban_db``; origin-resident helpers are reached
late-bound via ``_kb`` (import-cycle breaking) so monkeypatching
``kanban_db.<name>`` keeps working.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import secrets
import sqlite3
import stat
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

from hermes_cli.sqlite_util import add_column_if_missing

_HASH_CHUNK_BYTES = 1024 * 1024  # 1 MiB streaming chunks outside SQLite writer lock
_BOARD_ID_KEY = "board_id"
_REOPEN_EVENT_KINDS = (
    "reopened",
    "review_reopened",
    "changes_requested",
    "descendant_invalidated",
    "status",
)
_TERMINAL_STATUSES = frozenset({"done", "archived"})

RECEIPT_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS kanban_receipt_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS kanban_result_receipts (
    completion_id      TEXT PRIMARY KEY,
    board_id           TEXT NOT NULL,
    task_id            TEXT NOT NULL,
    input_rev          TEXT NOT NULL,
    attempt            INTEGER NOT NULL,
    run_id             INTEGER,
    status             TEXT NOT NULL,
    artifact_uri       TEXT NOT NULL,
    sha256             TEXT NOT NULL,
    manifest_json      TEXT NOT NULL,
    completed_event_id INTEGER,
    created_at         INTEGER NOT NULL
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_kanban_result_receipts_task_rev
    ON kanban_result_receipts(board_id, task_id, input_rev);
CREATE INDEX IF NOT EXISTS idx_kanban_result_receipts_task
    ON kanban_result_receipts(task_id, created_at);

CREATE TRIGGER IF NOT EXISTS trg_kanban_result_receipts_no_update
BEFORE UPDATE ON kanban_result_receipts
BEGIN
    SELECT RAISE(ABORT, 'kanban_result_receipts rows are immutable');
END;

CREATE TABLE IF NOT EXISTS kanban_result_outbox (
    completion_id      TEXT PRIMARY KEY,
    board_id           TEXT NOT NULL,
    task_id            TEXT NOT NULL,
    completed_event_id INTEGER NOT NULL,
    status             TEXT NOT NULL DEFAULT 'pending',
    delivery_attempts  INTEGER NOT NULL DEFAULT 0,
    last_error         TEXT,
    created_at         INTEGER NOT NULL,
    delivered_at       INTEGER
);

CREATE INDEX IF NOT EXISTS idx_kanban_result_outbox_status
    ON kanban_result_outbox(status, task_id, created_at);

CREATE TABLE IF NOT EXISTS kanban_result_deliveries (
    completion_id TEXT NOT NULL,
    task_id       TEXT NOT NULL,
    platform      TEXT NOT NULL,
    chat_id       TEXT NOT NULL,
    thread_id     TEXT NOT NULL DEFAULT '',
    ping_sent     INTEGER NOT NULL DEFAULT 0,
    lease_until   INTEGER NOT NULL DEFAULT 0,
    delivered     INTEGER NOT NULL DEFAULT 0,
    attempts      INTEGER NOT NULL DEFAULT 0,
    last_error    TEXT,
    updated_at    INTEGER NOT NULL,
    PRIMARY KEY (completion_id, platform, chat_id, thread_id)
);

CREATE INDEX IF NOT EXISTS idx_kanban_result_deliveries_task
    ON kanban_result_deliveries(task_id, completion_id);
"""


class CorruptResultReceiptError(RuntimeError):
    """Fail-closed integrity error when a persisted receipt or artifact is missing/corrupt."""


@dataclass(frozen=True)
class ArtifactDigest:
    """Verified byte-level identity of one produced artifact file."""

    uri: str
    path: str
    source_path: str
    filename: str
    size: int
    sha256: str
    stat_sig: tuple[int, int, int, int]  # (st_dev, st_ino, st_size, st_mtime_ns)


@dataclass
class PreparedArtifacts:
    """Artifacts staged and hashed outside SQLite's writer lock before commit."""

    metadata: Optional[dict]
    staged_copies: list[Path]
    attachment_dir: Optional[Path]
    artifact_entries: list[ArtifactDigest]


@dataclass(frozen=True)
class ResultReceipt:
    """Immutable durable result receipt persisted atomically with completion."""

    completion_id: str
    board_id: str
    task_id: str
    input_rev: str
    attempt: int
    run_id: Optional[int]
    status: str
    artifact_uri: str
    sha256: str
    manifest_json: str
    completed_event_id: Optional[int]
    created_at: int

    @property
    def task(self) -> str:
        """Alias matching ``{task, input_rev, attempt, status, artifact_uri, sha256}``."""
        return self.task_id

    @property
    def manifest(self) -> dict[str, Any]:
        parsed = json.loads(self.manifest_json)
        if not isinstance(parsed, dict):
            raise CorruptResultReceiptError("receipt manifest is not a JSON object")
        return parsed

    def to_record(self) -> dict[str, Any]:
        return {
            "completion_id": self.completion_id,
            "board_id": self.board_id,
            "task": self.task_id,
            "task_id": self.task_id,
            "input_rev": self.input_rev,
            "attempt": self.attempt,
            "run_id": self.run_id,
            "status": self.status,
            "artifact_uri": self.artifact_uri,
            "sha256": self.sha256,
            "completed_event_id": self.completed_event_id,
            "created_at": self.created_at,
        }

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> ResultReceipt:
        return cls(
            completion_id=str(row["completion_id"]),
            board_id=str(row["board_id"]),
            task_id=str(row["task_id"]),
            input_rev=str(row["input_rev"]),
            attempt=int(row["attempt"]),
            run_id=_kb._opt_int(row["run_id"]),
            status=str(row["status"]),
            artifact_uri=str(row["artifact_uri"]),
            sha256=str(row["sha256"]),
            manifest_json=str(row["manifest_json"]),
            completed_event_id=_kb._opt_int(row["completed_event_id"]),
            created_at=int(row["created_at"]),
        )


@dataclass(frozen=True)
class OutboxEntry:
    """Durable pending/delivered notification intent tied to a completion ID."""

    completion_id: str
    board_id: str
    task_id: str
    completed_event_id: int
    status: str
    delivery_attempts: int
    last_error: Optional[str]
    created_at: int
    delivered_at: Optional[int]

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> OutboxEntry:
        return cls(
            completion_id=str(row["completion_id"]),
            board_id=str(row["board_id"]),
            task_id=str(row["task_id"]),
            completed_event_id=int(row["completed_event_id"]),
            status=str(row["status"]),
            delivery_attempts=int(row["delivery_attempts"] or 0),
            last_error=row["last_error"],
            created_at=int(row["created_at"]),
            delivered_at=_kb._opt_int(row["delivered_at"]),
        )


# ---------------------------------------------------------------------------
# Board identity & logical input revision
# ---------------------------------------------------------------------------

def ensure_receipt_schema(conn: sqlite3.Connection) -> None:
    """Idempotently create receipt/outbox tables and immutability triggers."""
    conn.executescript(RECEIPT_SCHEMA_SQL)
    if 'lease_until' not in {row[1] for row in conn.execute('PRAGMA table_info(kanban_result_deliveries)')}:
        with _kb.write_txn(conn):
            add_column_if_missing(conn, 'kanban_result_deliveries', 'lease_until', 'lease_until INTEGER NOT NULL DEFAULT 0')
            conn.execute("INSERT OR IGNORE INTO kanban_result_deliveries(completion_id,task_id,platform,chat_id,thread_id,updated_at) "
                         "SELECT o.completion_id,s.task_id,s.platform,s.chat_id,s.thread_id,o.created_at FROM kanban_result_outbox o "
                         "JOIN kanban_notify_subs s ON s.task_id=o.task_id AND s.created_at<=o.created_at")
            conn.execute("UPDATE kanban_result_outbox SET status='pending',delivered_at=NULL WHERE EXISTS "
                         "(SELECT 1 FROM kanban_result_deliveries d WHERE d.completion_id=kanban_result_outbox.completion_id AND d.delivered=0)")
            conn.execute("UPDATE kanban_result_outbox SET status='no_targets' WHERE status='pending' AND NOT EXISTS "
                         "(SELECT 1 FROM kanban_result_deliveries d WHERE d.completion_id=kanban_result_outbox.completion_id)")


def get_board_id(conn: sqlite3.Connection) -> Optional[str]:
    """Read this board DB's persistent fence ID without writing; None if absent."""
    try:
        row = conn.execute(
            "SELECT value FROM kanban_receipt_meta WHERE key = ?",
            (_BOARD_ID_KEY,),
        ).fetchone()
    except sqlite3.OperationalError as exc:
        if 'no such table: kanban_receipt_meta' in str(exc):
            return None
        raise
    return str(row["value"]) if row and row["value"] else None


def ensure_board_id(conn: sqlite3.Connection) -> str:
    """Return this board DB's unique persistent ID, creating it once if absent."""
    existing = get_board_id(conn)
    if existing:
        return existing
    candidate = f"brd_{secrets.token_hex(16)}"
    if getattr(conn, "in_transaction", False):
        conn.execute(
            "INSERT OR IGNORE INTO kanban_receipt_meta (key, value) VALUES (?, ?)",
            (_BOARD_ID_KEY, candidate),
        )
    else:
        with _kb.write_txn(conn):
            conn.execute(
                "INSERT OR IGNORE INTO kanban_receipt_meta (key, value) VALUES (?, ?)",
                (_BOARD_ID_KEY, candidate),
            )
    resolved = get_board_id(conn)
    if not resolved:
        raise RuntimeError("failed to initialize kanban board_id fence")
    return resolved


def _reopen_event_fence_id(conn: sqlite3.Connection, task_id: str) -> int:
    """Highest event id representing an explicit reopen / requeue transition.

    Crash retries emit ``claimed``/``crashed``/``timed_out``/``reclaimed``/``stale``/
    ``rate_limited``/``spawn_failed``/``promoted`` — never any of these kinds — so
    this fence stays stable across crash retries while advancing on explicit
    reopens (including dashboard drag-back and direct SQL status reopens with
    an unchanged body).
    """
    placeholders = ",".join("?" for _ in _REOPEN_EVENT_KINDS)
    rows = conn.execute(
        f"SELECT id, kind, payload FROM task_events "
        f"WHERE task_id = ? AND kind IN ({placeholders}) ORDER BY id DESC",
        (task_id, *_REOPEN_EVENT_KINDS),
    ).fetchall()
    for row in rows:
        kind = row["kind"]
        if kind != "status":
            return int(row["id"])
        payload = _kb._json_dict(row["payload"])
        target = str(payload.get("status") or "").strip().lower()
        if target and target not in _TERMINAL_STATUSES:
            return int(row["id"])
    return 0


_NON_INSTRUCTIONAL_COMMENT_AUTHORS = frozenset({
    "dispatcher",
    "hermes-system",
    "decision-ledger",
    "mass-loss-watch",
    "neo-ops-watch",
    "ops-watch",
})

_NON_INSTRUCTIONAL_COMMENT_SUFFIXES = (
    "-gpu-pool",
    "-fleet-watch",
    "-fleet-guard",
    "-fleet-wake",
    "-eval-farm",
    "-telemetry",
    "-watchdog",
)


def is_non_instructional_comment_author(author: Optional[str]) -> bool:
    """True when ``author`` is a known automated system/telemetry commentator
    whose status notes must never mutate a task's logical ``input_rev``."""
    norm = (author or "").strip().lower()
    if not norm:
        return False
    if norm in _NON_INSTRUCTIONAL_COMMENT_AUTHORS:
        return True
    return norm.endswith(_NON_INSTRUCTIONAL_COMMENT_SUFFIXES)


def is_instructional_comment(
    author: Optional[str], assignee: Optional[str], kind: Optional[str] = "note"
) -> bool:
    """True when a ``task_comments`` row represents instructional input that
    participates in ``compute_input_rev()``.

    - Explicit ``kind`` takes precedence over author matching:
      ``kind='telemetry'`` is excluded unconditionally regardless of author, and
      ``kind='steer'`` is instructional even if posted by an automated author or
      an operator sharing the worker's profile name.
    - ``kind='note'`` (default) excludes own-assignee comments and non-instructional
      system/telemetry authors (``is_non_instructional_comment_author``).
    """
    norm_kind = (kind or "note").strip().lower()
    if norm_kind == "telemetry":
        return False
    if norm_kind == "steer":
        return True
    if (author or "").strip() == (assignee or "").strip():
        return False
    return not is_non_instructional_comment_author(author)


def _is_legacy_instructional_comment(
    author: Optional[str], raw_assignee: str
) -> bool:
    """Historical v2 comment filter (``author NOT IN (assignee, 'dispatcher')``).

    Used strictly with ``schema == 'kanban_input_rev_v2'`` to verify or adopt
    pre-upgrade immutable receipts and already-in-flight upgraded runs; any
    post-boundary instructional comment (including explicit ``kind='steer'``)
    is checked separately via :func:`_has_instructional_comments_after`.
    """
    return author is not None and author not in (raw_assignee, "dispatcher")


def _fetch_task_comments_ordered(
    conn: sqlite3.Connection,
    task_id: str,
    *,
    max_comment_id: Optional[int] = None,
) -> list[sqlite3.Row]:
    try:
        if max_comment_id is None:
            return conn.execute(
                "SELECT id, author, body, kind, created_at FROM task_comments "
                "WHERE task_id = ? ORDER BY id ASC",
                (task_id,),
            ).fetchall()
        return conn.execute(
            "SELECT id, author, body, kind, created_at FROM task_comments "
            "WHERE task_id = ? AND id <= ? ORDER BY id ASC",
            (task_id, int(max_comment_id)),
        ).fetchall()
    except sqlite3.OperationalError:
        if max_comment_id is None:
            return conn.execute(
                "SELECT id, author, body, 'note' AS kind, created_at FROM task_comments "
                "WHERE task_id = ? ORDER BY id ASC",
                (task_id,),
            ).fetchall()
        return conn.execute(
            "SELECT id, author, body, 'note' AS kind, created_at FROM task_comments "
            "WHERE task_id = ? AND id <= ? ORDER BY id ASC",
            (task_id, int(max_comment_id)),
        ).fetchall()


def _compute_input_rev_base(
    conn: sqlite3.Connection,
    task_id: str,
    *,
    board_id: Optional[str] = None,
) -> tuple[dict[str, Any], str, str]:
    """Build the comment-independent payload dict plus ``(raw_assignee, stripped_assignee)``."""
    resolved_board_id = board_id or ensure_board_id(conn)
    row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
    if row is None:
        raise ValueError(f"unknown task {task_id}")
    skills_val = _kb._json_or(_kb._row_get(row, "skills"))
    if isinstance(skills_val, list):
        skills_norm: Any = [str(s) for s in skills_val]
    else:
        skills_norm = None
    workspace_kind = _kb._row_get(row, "workspace_kind", "scratch")
    dir_workspace_path = (
        _kb._row_get(row, "workspace_path")
        if workspace_kind == "dir"
        else None
    )
    input_attachments = [
        [int(a["id"]), str(a["filename"]), int(a["size"] or 0), str(a["stored_path"])]
        for a in conn.execute(
            "SELECT id, filename, size, stored_path FROM task_attachments "
            "WHERE task_id = ? AND COALESCE(uploaded_by, '') != 'kanban_complete' ORDER BY id", (task_id,),
        ).fetchall()
    ]
    raw_assignee = row["assignee"] or ""
    assignee = raw_assignee.strip()
    base_payload: dict[str, Any] = {
        "board_id": resolved_board_id,
        "task_id": str(row["id"]),
        "assignee": row["assignee"],
        "branch_name": _kb._row_get(row, 'branch_name'),
        "workflow": [_kb._row_get(row, field) for field in ("workflow_template_id", "current_step_key")],
        "reopen_epoch": int(_kb._row_get(row, "reopen_epoch", 0) or 0),
        "reopen_event_id": _reopen_event_fence_id(conn, task_id),
        "title": _kb._lossy_text(row["title"]),
        "body": _kb._lossy_text(_kb._row_get(row, "body")),
        "skills": skills_norm,
        "model_override": _kb._row_get(row, "model_override") or None,
        "provider_override": _kb._row_get(row, "provider_override") or None,
        "reasoning_effort": _kb._row_get(row, "reasoning_effort") or None,
        "goal_mode": int(bool(_kb._row_get(row, "goal_mode", 0))),
        "goal_max_turns": _kb._opt_int(_kb._row_get(row, "goal_max_turns")),
        "tenant": _kb._row_get(row, "tenant"),
        "project_id": _kb._row_get(row, "project_id"),
        "resource_class": _kb._row_get(row, "resource_class"),
        "write_scopes": _kb._json_or(_kb._row_get(row, "write_scopes")),
        "workspace_kind": workspace_kind,
        "dir_workspace_path": dir_workspace_path,
        "completion_contract": _kb._row_get(row, "completion_contract"),
        "parents": [list(parent) for parent in conn.execute(
            "SELECT p.id, p.title, p.body, p.assignee, p.reopen_epoch, p.result, r.summary, r.metadata "
            "FROM task_links l JOIN tasks p ON p.id=l.parent_id LEFT JOIN task_runs r ON r.id=("
            "SELECT id FROM task_runs WHERE task_id=p.id AND outcome='completed' ORDER BY id DESC LIMIT 1) "
            "WHERE l.child_id=? ORDER BY p.id", (task_id,),
        )],
        "input_attachments": input_attachments,
    }
    binding = conn.execute("SELECT payload FROM task_events WHERE task_id=? AND kind='pr_contract_bound' "
                           "ORDER BY id DESC LIMIT 1", (task_id,)).fetchone()
    if binding:
        bound = _kb._json_dict(binding[0])
        if bound.get('pr') == base_payload['completion_contract']:
            base_payload['completion_contract'] = bound['repository']
    return base_payload, raw_assignee, assignee


def _hash_input_rev(
    base_payload: dict[str, Any],
    instructions: list[list[Any]],
    *,
    schema: str,
) -> str:
    payload = {**base_payload, "schema": schema, "instructions": instructions}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def compute_input_rev(
    conn: sqlite3.Connection,
    task_id: str,
    *,
    board_id: Optional[str] = None,
    max_comment_id: Optional[int] = None,
    include_non_instructional: bool = False,
) -> str:
    """Compute a deterministic SHA-256 revision of a task's logical inputs.

    Stable across crash retries (claims, heartbeats, PIDs, run rows, scratch
    workspace auto-assignment, completion-staged attachments, and automated
    telemetry/system comments). Invalidated by:
    - actual input edits (title, body, skills, model/provider/effort overrides,
      goal settings, tenant, project, workspace_kind, dir workspace_path,
      completion_contract, parent edges, non-completion input attachments, or
      unacknowledged instructional operator comments),
    - explicit reopen (``reopen_epoch`` or explicit reopen/status events, even
      with an unchanged body),
    - different board DB (``board_id`` fence).

    Current revisions use ``schema='kanban_input_rev_v3'`` with comment IDs in
    ``instructions`` so a pre-upgrade ``kanban_input_rev_v2`` hash can never
    collide with a post-upgrade hash containing a later identical steer.
    ``include_non_instructional=True`` reproduces the exact historical v2 hash
    solely for backward-compatible verification/adoption of pre-upgrade
    immutable receipts and already-in-flight upgraded runs.
    """
    base_payload, raw_assignee, assignee = _compute_input_rev_base(
        conn, task_id, board_id=board_id
    )
    comment_rows = _fetch_task_comments_ordered(conn, task_id, max_comment_id=max_comment_id)
    if include_non_instructional:
        instructions = [
            [comment["author"], comment["body"]]
            for comment in comment_rows
            if _is_legacy_instructional_comment(comment["author"], raw_assignee)
        ]
        return _hash_input_rev(base_payload, instructions, schema="kanban_input_rev_v2")
    instructions = [
        [int(comment["id"]), comment["author"], comment["body"]]
        for comment in comment_rows
        if is_instructional_comment(comment["author"], assignee, comment["kind"])
    ]
    return _hash_input_rev(base_payload, instructions, schema="kanban_input_rev_v3")


def run_acked_comment_id(conn: sqlite3.Connection, task_id: str, run_id: int) -> Optional[int]:
    """Return the highest ``task_comments.id`` witnessed by active ``run_id``, or None."""
    try:
        row = conn.execute(
            "SELECT acked_comment_id FROM task_runs WHERE id = ? AND task_id = ? AND ended_at IS NULL",
            (int(run_id), task_id),
        ).fetchone()
    except sqlite3.OperationalError:
        return None
    if row is None or row["acked_comment_id"] is None:
        return None
    return int(row["acked_comment_id"])


def _legacy_claim_boundary_from_snapshot(
    base_payload: dict[str, Any],
    raw_assignee: str,
    comment_rows: list[sqlite3.Row],
    *,
    stored_rev: str,
    started_at: int,
) -> Optional[tuple[int, bool]]:
    """Pure in-memory O(n) boundary recovery for a pre-upgrade ``v2`` run or receipt.

    Builds the historical v2 comment-prefix list in one pass over ``comment_rows``
    (stopping at the first post-upgrade non-``note`` kind so a pre-upgrade v2
    boundary can never step past an explicit post-upgrade ``steer``), and probes
    every distinct v2 prefix using ``started_at`` as a search-order hint rather
    than a hard cutoff (so comments committed during ``claim_task``'s lock wait
    with ``created_at > started_at`` still recover cleanly).
    """
    v2_all: list[list[Any]] = []
    # Each entry is (boundary_comment_id, created_at, prefix_len).
    # Record the earliest comment_id reaching each distinct v2 prefix length so
    # subsequent explicit steers or non-note rows are never swallowed.
    boundaries: list[tuple[int, int, int]] = [(0, 0, 0)]
    for comment in comment_rows:
        norm_kind = (comment["kind"] or "note").strip().lower()
        if norm_kind != "note":
            break
        if _is_legacy_instructional_comment(comment["author"], raw_assignee):
            v2_all.append([comment["author"], comment["body"]])
            boundaries.append((int(comment["id"]), int(comment["created_at"] or 0), len(v2_all)))

    same_sec = [b for b in reversed(boundaries) if b[0] > 0 and b[1] == started_at]
    before = [b for b in reversed(boundaries) if b[0] > 0 and b[1] < started_at]
    after = [b for b in boundaries if b[0] > 0 and b[1] > started_at]
    ordered: list[tuple[int, int, int]] = []
    ordered.extend(same_sec)
    if before:
        ordered.append(before[0])
    ordered.append(boundaries[0])  # cid == 0
    ordered.extend(after)
    ordered.extend(before[1:])

    seen_prefix_lens: set[int] = set()
    for cid, _created_at, prefix_len in ordered:
        if prefix_len in seen_prefix_lens:
            continue
        seen_prefix_lens.add(prefix_len)
        if _hash_input_rev(base_payload, v2_all[:prefix_len], schema="kanban_input_rev_v2") == stored_rev:
            return (cid, True)
    return None


def _legacy_claim_boundary(
    conn: sqlite3.Connection,
    task_id: str,
    *,
    stored_rev: str,
    started_at: int,
    board_id: Optional[str] = None,
) -> Optional[tuple[int, bool]]:
    """Read-only search (always called outside SQLite's writer lock) for the exact
    comment boundary at claim/receipt time of a pre-upgrade ``v2`` run or receipt.

    Returns ``(boundary_comment_id, True)`` when a historical v2 prefix
    reproduces ``stored_rev``, or ``None`` when no boundary matches.
    """
    base_payload, raw_assignee, _assignee = _compute_input_rev_base(
        conn, task_id, board_id=board_id
    )
    comment_rows = _fetch_task_comments_ordered(conn, task_id)
    return _legacy_claim_boundary_from_snapshot(
        base_payload,
        raw_assignee,
        comment_rows,
        stored_rev=stored_rev,
        started_at=int(started_at or 0),
    )


def infer_run_claim_comment_id(conn: sqlite3.Connection, task_id: str, run_id: int) -> Optional[int]:
    """Read-only claim comment boundary for an active run (uses ``acked_comment_id``
    when present, or proves the exact pre-claim boundary for an upgraded run)."""
    try:
        row = conn.execute(
            "SELECT input_rev, acked_comment_id, started_at FROM task_runs "
            "WHERE id = ? AND task_id = ? AND ended_at IS NULL",
            (int(run_id), task_id),
        ).fetchone()
    except sqlite3.OperationalError:
        return None
    if row is None:
        return None
    if row["acked_comment_id"] is not None:
        return int(row["acked_comment_id"])
    stored_rev = row["input_rev"]
    if not stored_rev:
        return None
    matched = _legacy_claim_boundary(
        conn, task_id, stored_rev=str(stored_rev), started_at=int(row["started_at"] or 0)
    )
    return matched[0] if matched is not None else None


def _has_instructional_comments_after(
    conn: sqlite3.Connection, task_id: str, after_id: int
) -> bool:
    row = conn.execute("SELECT assignee FROM tasks WHERE id = ?", (task_id,)).fetchone()
    assignee = (row["assignee"] or "").strip() if row else ""
    try:
        rows = conn.execute(
            "SELECT author, kind FROM task_comments WHERE task_id = ? AND id > ?",
            (task_id, int(after_id)),
        ).fetchall()
    except sqlite3.OperationalError:
        rows = conn.execute(
            "SELECT author, 'note' AS kind FROM task_comments WHERE task_id = ? AND id > ?",
            (task_id, int(after_id)),
        ).fetchall()
    for c in rows:
        if is_instructional_comment(c["author"], assignee, c["kind"]):
            return True
    return False


def acknowledge_run_comments(
    conn: sqlite3.Connection,
    task_id: str,
    *,
    run_id: int,
    up_to_comment_id: Optional[int] = None,
    witnessed_comment_ids: Optional[Iterable[int]] = None,
) -> bool:
    """Advance an active run's witnessed ``input_rev`` across delivered mid-run comments.

    Two modes:
    - ``up_to_comment_id``: caller witnessed a complete snapshot of all comments
      ``<= up_to_comment_id`` (e.g. an intact ``kanban_show`` result).
    - ``witnessed_comment_ids``: caller witnessed a specific set of delivered
      mid-run steer comment IDs. Advances ``acked_comment_id`` ONLY across the
      maximal contiguous prefix of instructional comments after ``prev_acked``
      that are all present in ``witnessed_comment_ids`` (non-instructional rows
      like telemetry may be stepped over, but an undelivered earlier instructional
      comment stops advancement so a later steer can never silently acknowledge it).

    Fail-closed invariant: the non-comment brief (title, body, completion_contract,
    skills, parents, attachments, reopen fence, etc.) MUST match what the run
    started with (verified by recomputing ``compute_input_rev`` at the run's prior
    ``acked_comment_id``). Any unacknowledged brief edit causes this helper to
    return ``False`` without touching ``task_runs.input_rev``.
    """
    target_id = int(up_to_comment_id) if up_to_comment_id is not None else None
    if target_id is not None and target_id < 0:
        return False
    witnessed_set: set[int] = set()
    if witnessed_comment_ids is not None:
        witnessed_set = {int(cid) for cid in witnessed_comment_ids if int(cid) >= 0}
    if target_id is None and not witnessed_set:
        return False

    # Resolve legacy claim boundary read-only OUTSIDE SQLite's writer lock.
    try:
        pre = conn.execute(
            "SELECT t.current_run_id, r.input_rev, r.acked_comment_id, r.started_at "
            "FROM tasks t JOIN task_runs r "
            "  ON r.id = t.current_run_id AND r.task_id = t.id AND r.ended_at IS NULL "
            "WHERE t.id = ?",
            (task_id,),
        ).fetchone()
    except sqlite3.OperationalError:
        return False
    if pre is None or pre["current_run_id"] != int(run_id) or not pre["input_rev"]:
        return False
    if pre["acked_comment_id"] is not None:
        probed_boundary: Optional[tuple[int, bool]] = (int(pre["acked_comment_id"]), False)
    else:
        probed_boundary = _legacy_claim_boundary(
            conn, task_id, stored_rev=str(pre["input_rev"]), started_at=int(pre["started_at"] or 0)
        )
        if probed_boundary is None:
            return False

    with _kb.write_txn(conn, allow_nested=True):
        row = conn.execute(
            "SELECT t.current_run_id, t.assignee, r.input_rev, r.acked_comment_id "
            "FROM tasks t JOIN task_runs r "
            "  ON r.id = t.current_run_id AND r.task_id = t.id AND r.ended_at IS NULL "
            "WHERE t.id = ?",
            (task_id,),
        ).fetchone()
        if row is None or row["current_run_id"] != int(run_id):
            return False
        stored_rev = row["input_rev"]
        if not stored_rev:
            return False
        prev_acked_raw = row["acked_comment_id"]
        if prev_acked_raw is not None:
            prev_acked, use_legacy = int(prev_acked_raw), False
        else:
            prev_acked, use_legacy = probed_boundary
        # Single O(1) verification under writer lock before advancing.
        if compute_input_rev(
            conn, task_id, max_comment_id=prev_acked, include_non_instructional=use_legacy
        ) != stored_rev:
            return False
        new_acked = prev_acked
        if target_id is not None:
            new_acked = max(new_acked, target_id)
        if witnessed_set:
            upper = max(witnessed_set)
            if upper > new_acked:
                assignee = (row["assignee"] or "").strip()
                try:
                    between_rows = conn.execute(
                        "SELECT id, author, kind FROM task_comments "
                        "WHERE task_id = ? AND id > ? AND id <= ? ORDER BY id ASC",
                        (task_id, new_acked, upper),
                    ).fetchall()
                except sqlite3.OperationalError:
                    between_rows = conn.execute(
                        "SELECT id, author, 'note' AS kind FROM task_comments "
                        "WHERE task_id = ? AND id > ? AND id <= ? ORDER BY id ASC",
                        (task_id, new_acked, upper),
                    ).fetchall()
                for c in between_rows:
                    cid = int(c["id"])
                    if not is_instructional_comment(c["author"], assignee, c["kind"]) or cid in witnessed_set:
                        new_acked = cid
                    else:
                        # An earlier instructional comment was NOT witnessed; do not
                        # jump the contiguous watermark across the unread gap.
                        break
        new_rev = compute_input_rev(conn, task_id, max_comment_id=new_acked)
        if prev_acked_raw is not None and new_acked == prev_acked and new_rev == stored_rev:
            # Already acked up to the requested boundary (e.g. idempotent retry),
            # UNLESS witnessed_set contained a higher ID blocked by an earlier gap.
            if witnessed_set and max(witnessed_set) > prev_acked:
                return False
            return True
        cur = conn.execute(
            "UPDATE task_runs SET input_rev = ?, acked_comment_id = ? "
            "WHERE id = ? AND task_id = ? AND ended_at IS NULL AND input_rev = ?",
            (new_rev, new_acked, int(run_id), task_id, stored_rev),
        )
        return cur.rowcount == 1


# ---------------------------------------------------------------------------
# Streaming artifact hashing & staging (outside SQLite writer lock)
# ---------------------------------------------------------------------------

def _stat_signature(st: os.stat_result) -> tuple[int, int, int, int]:
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


@dataclass(frozen=True)
class CompletionAttempt:
    status: str
    run_id: Optional[int]
    input_rev: str

    def matches(self, conn: sqlite3.Connection, task_id: str) -> bool:
        current = conn.execute('SELECT status, current_run_id FROM tasks WHERE id=?', (task_id,)).fetchone()
        return (current is not None and tuple(current) == (self.status, self.run_id)
                and _kb._parents_satisfied(conn, task_id) and compute_input_rev(conn, task_id) == self.input_rev)

    def mismatch_reason(self, conn: sqlite3.Connection, task_id: str) -> Optional[str]:
        """Distinguish a concurrent brief change from status/run/parent drift."""
        current = conn.execute('SELECT status, current_run_id FROM tasks WHERE id=?', (task_id,)).fetchone()
        if current is None:
            return "unknown_id"
        if tuple(current) != (self.status, self.run_id):
            return "stale_run"
        if not _kb._parents_satisfied(conn, task_id):
            return "unsatisfied_parents"
        if compute_input_rev(conn, task_id) != self.input_rev:
            return "brief_changed"
        return None


def completion_attempt(
    conn: sqlite3.Connection,
    task_id: str,
    *,
    expected_run_id: Optional[int],
    force: bool,
    with_reason: bool = False,
) -> Any:
    def _ret(attempt: Optional[CompletionAttempt], reason: Optional[str] = None):
        return (attempt, reason) if with_reason else attempt

    try:
        row = conn.execute(
            'SELECT t.status,t.current_run_id,t.claim_lock,t.worker_pid,t.worker_started_at,'
            'r.input_rev,r.acked_comment_id,r.started_at '
            'FROM tasks t LEFT JOIN task_runs r ON r.id=t.current_run_id AND r.task_id=t.id AND r.ended_at IS NULL '
            'WHERE t.id=?', (task_id,),
        ).fetchone()
    except sqlite3.OperationalError:
        row = conn.execute(
            'SELECT t.status,t.current_run_id,t.claim_lock,t.worker_pid,t.worker_started_at,'
            'r.input_rev,NULL AS acked_comment_id,r.started_at '
            'FROM tasks t LEFT JOIN task_runs r ON r.id=t.current_run_id AND r.task_id=t.id AND r.ended_at IS NULL '
            'WHERE t.id=?', (task_id,),
        ).fetchone()
    if row is None:
        return _ret(None, "unknown_id")
    if row['status'] not in ('ready', 'running', 'blocked', 'review'):
        return _ret(None, "invalid_status")
    run_id = row['current_run_id']
    if expected_run_id is not None and run_id != int(expected_run_id):
        return _ret(None, "stale_run")
    if expected_run_id is None and not force and _kb._claim_is_live(row):
        raise _kb.LiveClaimError(task_id)
    current_rev = compute_input_rev(conn, task_id)
    if run_id is not None and row['input_rev'] != current_rev:
        if row['input_rev'] is None:
            return _ret(None, "unwitnessed_run")
        # Upgraded in-flight run (acked_comment_id IS NULL) that only differs due
        # to pre-claim/mid-run non-instructional telemetry comments: prove exact
        # claim boundary and verify zero unacknowledged instructional comments.
        if row['acked_comment_id'] is None:
            matched = _legacy_claim_boundary(
                conn, task_id, stored_rev=str(row['input_rev']), started_at=int(row['started_at'] or 0),
            )
            if matched is not None and not _has_instructional_comments_after(conn, task_id, matched[0]):
                return _ret(CompletionAttempt(row['status'], run_id, current_rev), None)
        return _ret(None, "brief_changed")
    return _ret(CompletionAttempt(row['status'], run_id, current_rev), None)


def validate_declared_outputs(metadata: Optional[dict]) -> None:
    if isinstance(metadata, dict) and 'artifacts' in metadata:
        declared = metadata['artifacts']
        if not isinstance(declared, (tuple, list)) or any(not isinstance(path, str) or not path.strip() for path in declared):
            raise _kb.ArtifactPreservationError('artifacts must be a list of nonempty file paths')


def _open_verified_regular_fd(path: Path, label: str, *, error_cls: type[Exception]) -> tuple[int, os.stat_result]:
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, 'O_NONBLOCK', 0) | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_BINARY', 0))
    except OSError as exc:
        raise error_cls(f"declared artifact is unavailable or unreadable: {label} ({exc})") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise error_cls(f"declared artifact is not a regular file: {label}")
        return fd, st
    except Exception:
        os.close(fd)
        raise


def _assert_file_unchanged(
    resolved: Path,
    st_before: os.stat_result,
    fd: int,
    bytes_read: int,
    label: str,
    *,
    error_cls: type[Exception],
) -> tuple[int, int, int, int]:
    st_after = os.fstat(fd)
    try:
        st_path = os.stat(resolved)
    except OSError as exc:
        raise error_cls(f"declared artifact vanished while hashing: {label} ({exc})") from exc
    sig_before = _stat_signature(st_before)
    sig_after = _stat_signature(st_after)
    sig_path = _stat_signature(st_path)
    if sig_before != sig_after or sig_before != sig_path or bytes_read != st_before.st_size:
        raise error_cls(f"declared artifact changed while hashing: {label}")
    return sig_after


def _stream_hash_file(
    resolved: Path,
    label: str,
    *,
    error_cls: type[Exception],
) -> tuple[str, int, tuple[int, int, int, int]]:
    """Stream-hash a regular file in 1 MiB chunks, failing closed if it changes mid-read."""
    fd, st_before = _open_verified_regular_fd(resolved, label, error_cls=error_cls)
    digest = hashlib.sha256()
    total = 0
    try:
        while True:
            chunk = os.read(fd, _HASH_CHUNK_BYTES)
            if not chunk:
                break
            total += len(chunk)
            digest.update(chunk)
        sig = _assert_file_unchanged(resolved, st_before, fd, total, label, error_cls=error_cls)
        return digest.hexdigest(), total, sig
    finally:
        os.close(fd)


def _stream_copy_and_hash(
    resolved_src: Path,
    dest: Path,
    label: str,
    *,
    max_bytes: int,
) -> tuple[str, int, tuple[int, int, int, int]]:
    """Copy+hash a scratch artifact in one streaming pass, fsyncing the pinned copy."""
    err_cls = _kb.ArtifactPreservationError
    fd, st_before = _open_verified_regular_fd(resolved_src, label, error_cls=err_cls)
    if st_before.st_size > max_bytes:
        os.close(fd)
        raise err_cls(f"declared artifact exceeds the {max_bytes}-byte limit: {label}")
    digest = hashlib.sha256()
    total = 0
    owned = False
    try:
        with dest.open("xb") as dst:
            owned = True
            while True:
                chunk = os.read(fd, _HASH_CHUNK_BYTES)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise err_cls(f"declared artifact grew beyond the size limit: {label}")
                dst.write(chunk)
                digest.update(chunk)
            dst.flush()
            os.fsync(dst.fileno())
            dest_sig = _stat_signature(os.fstat(dst.fileno()))
        _assert_file_unchanged(resolved_src, st_before, fd, total, label, error_cls=err_cls)
        return digest.hexdigest(), total, dest_sig
    except BaseException:
        if owned:
            dest.unlink(missing_ok=True)
        raise
    finally:
        os.close(fd)


def prepare_completion_artifacts(
    conn: sqlite3.Connection,
    task_id: str,
    metadata: Optional[dict],
) -> PreparedArtifacts:
    """Pin every declared output before taking the board writer lock."""
    if conn.in_transaction:
        raise RuntimeError("artifact preparation requires an unlocked connection")
    paths = _kb._cleaned_artifact_paths(metadata)
    if not paths:
        return PreparedArtifacts(metadata, [], None, [])

    from agent.file_safety import get_read_block_error
    from gateway.platforms.base import validate_media_delivery_path
    from hermes_cli.kanban_db_connect import _main_db_file

    db_file = _main_db_file(conn)
    board = None
    if db_file:
        parent = Path(db_file).parent
        if parent.parent == _kb.boards_root():
            board = parent.name
        elif Path(db_file) == _kb.kanban_home() / "kanban.db":
            board = _kb.DEFAULT_BOARD
    directory = _kb.task_attachments_dir(task_id, board=board).resolve()
    task = _kb.get_task(conn, task_id)
    workspace = Path(task.workspace_path) if task and task.workspace_path else Path.cwd()
    directory.mkdir(parents=True, exist_ok=True)
    staged: list[Path] = []
    entries: list[ArtifactDigest] = []
    try:
        for artifact in dict.fromkeys(paths):
            source = workspace / Path(artifact).expanduser()
            if get_read_block_error(str(source)):
                raise _kb.ArtifactPreservationError(f"declared artifact is not readable: {artifact}")
            source = source.resolve(strict=True)
            if not validate_media_delivery_path(str(source)):
                raise _kb.ArtifactPreservationError(f"declared artifact is unavailable or not deliverable: {artifact}")
            dest = _kb._unique_attachment_path(directory, source.name, set(staged)).absolute()
            digest, size, signature = _stream_copy_and_hash(source, dest, artifact, max_bytes=_kb.KANBAN_ATTACHMENT_MAX_BYTES)
            staged.append(dest)
            entries.append(ArtifactDigest(dest.as_uri(), str(dest), str(source), dest.name, size, digest, signature))
        if hasattr(os, 'O_DIRECTORY'):
            fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    except BaseException as exc:
        _kb._discard_staged_copies(staged, directory)
        if isinstance(exc, (OSError, ValueError)):
            raise _kb.ArtifactPreservationError(f"could not preserve declared artifact: {exc}") from exc
        raise
    return PreparedArtifacts({**metadata, "artifacts": [str(path) for path in staged]}, staged, directory, entries)


def discard_prepared_artifacts(conn: sqlite3.Connection, task_id: str, prepared: PreparedArtifacts) -> None:
    """A post-COMMIT check can raise too: only discard files without a durable owner."""
    if prepared.staged_copies and prepared.attachment_dir is not None:
        registered = {row[0] for row in conn.execute('SELECT stored_path FROM task_attachments WHERE task_id=?', (task_id,))}
        _kb._discard_staged_copies([p for p in prepared.staged_copies if str(p.resolve()) not in registered], prepared.attachment_dir)


def verify_prepared_artifacts_unchanged(prepared: PreparedArtifacts) -> None:
    """O(1) pre-commit stat guard inside ``write_txn`` (zero hashing under lock)."""
    for entry in prepared.artifact_entries:
        try:
            st = os.stat(entry.path)
        except OSError as exc:
            raise _kb.ArtifactPreservationError(
                f"declared artifact disappeared before commit: {entry.path}"
            ) from exc
        if not stat.S_ISREG(st.st_mode) or _stat_signature(st) != entry.stat_sig:
            raise _kb.ArtifactPreservationError(
                f"declared artifact changed between hashing and commit: {entry.path}"
            )


# ---------------------------------------------------------------------------
# Atomic receipt + completed event + pending outbox persistence (inside write_txn)
# ---------------------------------------------------------------------------

def _attempt_number(conn: sqlite3.Connection, task_id: str, run_id: Optional[int]) -> int:
    if run_id is not None:
        row = conn.execute(
            "SELECT COUNT(*) FROM task_runs WHERE task_id = ? AND id <= ?",
            (task_id, int(run_id)),
        ).fetchone()
    else:
        row = conn.execute(
            "SELECT COUNT(*) FROM task_runs WHERE task_id = ?",
            (task_id,),
        ).fetchone()
    return max(1, int(row[0]) if row else 1)


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def build_and_persist_receipt_in_txn(
    conn: sqlite3.Connection,
    *,
    task_id: str,
    input_rev: str,
    run_id: Optional[int],
    result: Optional[str],
    event_summary: Optional[str],
    handoff_summary: Optional[str],
    metadata: Optional[dict],
    verified_cards: list[str],
    prepared: PreparedArtifacts,
    now: int,
    deliver_files: bool = True,
    reports: Optional[list[str]] = None,
) -> tuple[ResultReceipt, int]:
    """Persist completed event + immutable receipt + pending outbox inside caller's write_txn."""
    verify_prepared_artifacts_unchanged(prepared)
    for staged_path in prepared.staged_copies:
        _kb._insert_completion_attachment(
            conn, task_id, filename=staged_path.name,
            stored_path=str(staged_path.resolve()),
            size=staged_path.stat().st_size, created_at=now,
            uploaded_by="kanban_complete",
        )
    board_id = ensure_board_id(conn)
    attempt = _attempt_number(conn, task_id, run_id)
    completion_id = f"rcpt_{secrets.token_hex(16)}"

    manifest_artifacts = [
        {
            "uri": entry.uri,
            "path": entry.path,
            "source_path": entry.source_path,
            "filename": entry.filename,
            "size": entry.size,
            "sha256": entry.sha256,
        }
        for entry in prepared.artifact_entries
    ]
    artifact_uri = f"receipt://{board_id}/{completion_id}/manifest"

    manifest = {
        "schema": "kanban_result_manifest_v2",
        "artifact_uri": artifact_uri,
        "completion_id": completion_id,
        "board_id": board_id,
        "task_id": task_id,
        "input_rev": input_rev,
        "attempt": attempt,
        "run_id": run_id,
        "status": "done",
        "result": result,
        "summary": handoff_summary,
        "metadata": metadata if isinstance(metadata, dict) else None,
        "verified_cards": list(verified_cards),
        "artifacts": manifest_artifacts,
    }
    manifest_json = _canonical_json(manifest)
    receipt_sha256 = hashlib.sha256(manifest_json.encode("utf-8")).hexdigest()

    event_payload = _kb._completed_event_payload(result, event_summary, verified_cards, metadata, deliver_files)
    if deliver_files and reports:
        # Legacy event readers expect all names; never add diagnostics to
        # run metadata, pinned entries, attachments or the receipt manifest.
        event_payload.setdefault("artifacts", []).extend(reports)
        event_payload["missing_artifacts"] = reports
    event_payload.update(
        {
            "completion_id": completion_id,
            "board_id": board_id,
            "input_rev": input_rev,
            "attempt": attempt,
            "artifact_uri": artifact_uri,
            "receipt_sha256": receipt_sha256,
            "delivery_intent": "pending",
        }
    )
    ev_cur = conn.execute(
        "INSERT INTO task_events (task_id, run_id, kind, payload, created_at) "
        "VALUES (?, ?, 'completed', ?, ?)",
        (task_id, run_id, _kb._json_or_null(event_payload), now),
    )
    completed_event_id = int(ev_cur.lastrowid or 0)

    conn.execute(
        """
        INSERT INTO kanban_result_receipts (
            completion_id, board_id, task_id, input_rev, attempt, run_id,
            status, artifact_uri, sha256, manifest_json, completed_event_id, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, 'done', ?, ?, ?, ?, ?)
        """,
        (
            completion_id, board_id, task_id, input_rev, attempt, run_id,
            artifact_uri, receipt_sha256, manifest_json, completed_event_id, now,
        ),
    )
    conn.execute(
        """
        INSERT INTO kanban_result_outbox (
            completion_id, board_id, task_id, completed_event_id,
            status, delivery_attempts, last_error, created_at, delivered_at
        ) VALUES (?, ?, ?, ?, 'pending', 0, NULL, ?, NULL)
        """,
        (completion_id, board_id, task_id, completed_event_id, now),
    )
    targets = conn.execute(
        "INSERT INTO kanban_result_deliveries(completion_id, task_id, platform, chat_id, thread_id, updated_at) "
        "SELECT ?, task_id, platform, chat_id, thread_id, ? FROM kanban_notify_subs WHERE task_id=?",
        (completion_id, now, task_id),
    )
    if not targets.rowcount:
        conn.execute("UPDATE kanban_result_outbox SET status='no_targets' WHERE completion_id=?", (completion_id,))
    receipt = ResultReceipt(
        completion_id=completion_id,
        board_id=board_id,
        task_id=task_id,
        input_rev=input_rev,
        attempt=attempt,
        run_id=run_id,
        status="done",
        artifact_uri=artifact_uri,
        sha256=receipt_sha256,
        manifest_json=manifest_json,
        completed_event_id=completed_event_id,
        created_at=now,
    )
    return receipt, completed_event_id


# ---------------------------------------------------------------------------
# Queries & fail-closed verification
# ---------------------------------------------------------------------------

def get_result_receipt(conn: sqlite3.Connection, completion_id: str) -> Optional[ResultReceipt]:
    row = conn.execute(
        "SELECT * FROM kanban_result_receipts WHERE completion_id = ?",
        (completion_id,),
    ).fetchone()
    return ResultReceipt.from_row(row) if row else None


def list_result_receipts(conn: sqlite3.Connection, task_id: str) -> list[ResultReceipt]:
    rows = conn.execute(
        "SELECT * FROM kanban_result_receipts WHERE task_id = ? ORDER BY created_at ASC, rowid ASC",
        (task_id,),
    ).fetchall()
    return [ResultReceipt.from_row(r) for r in rows]


def get_receipt_for_input_rev(
    conn: sqlite3.Connection,
    task_id: str,
    *,
    input_rev: Optional[str] = None,
    board_id: Optional[str] = None,
) -> Optional[ResultReceipt]:
    resolved_board_id = board_id or get_board_id(conn)
    if not resolved_board_id:
        return None
    resolved_rev = input_rev or compute_input_rev(conn, task_id, board_id=resolved_board_id)
    row = conn.execute(
        "SELECT * FROM kanban_result_receipts "
        "WHERE board_id = ? AND task_id = ? AND input_rev = ? LIMIT 1",
        (resolved_board_id, task_id, resolved_rev),
    ).fetchone()
    return ResultReceipt.from_row(row) if row else None


def get_outbox_entry(conn: sqlite3.Connection, completion_id: str) -> Optional[OutboxEntry]:
    row = conn.execute(
        "SELECT * FROM kanban_result_outbox WHERE completion_id = ?",
        (completion_id,),
    ).fetchone()
    return OutboxEntry.from_row(row) if row else None


def list_pending_outbox(conn: sqlite3.Connection, task_id: Optional[str] = None) -> list[OutboxEntry]:
    if task_id is None:
        rows = conn.execute(
            "SELECT * FROM kanban_result_outbox WHERE status = 'pending' ORDER BY created_at ASC, rowid ASC"
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM kanban_result_outbox WHERE status = 'pending' AND task_id = ? "
            "ORDER BY created_at ASC, rowid ASC",
            (task_id,),
        ).fetchall()
    return [OutboxEntry.from_row(r) for r in rows]


def verify_result_receipt(
    conn: sqlite3.Connection,
    receipt: ResultReceipt,
    *,
    expected_task_id: Optional[str] = None,
    expected_input_rev: Optional[str] = None,
    check_artifacts: bool = True,
    verified_stats: Optional[dict] = None,
) -> dict[str, Any]:
    """Verify a receipt's board fence, manifest digest, and produced artifacts fail-closed.

    Artifact hashing runs outside SQLite's writer lock. Raises
    :class:`CorruptResultReceiptError` on any mismatch, corruption, or missing file.
    """
    if check_artifacts and getattr(conn, "in_transaction", False):
        raise RuntimeError("verify_result_receipt(check_artifacts=True) must run outside SQLite write_txn")
    board_id = get_board_id(conn)
    if not board_id or receipt.board_id != board_id:
        raise CorruptResultReceiptError(
            f"receipt {receipt.completion_id} board_id mismatch "
            f"(receipt={receipt.board_id!r}, board={board_id!r})"
        )
    if expected_task_id is not None and receipt.task_id != expected_task_id:
        raise CorruptResultReceiptError(
            f"receipt {receipt.completion_id} task_id mismatch "
            f"(receipt={receipt.task_id!r}, expected={expected_task_id!r})"
        )
    if expected_input_rev is not None and receipt.input_rev != expected_input_rev:
        raise CorruptResultReceiptError(
            f"receipt {receipt.completion_id} input_rev mismatch"
        )
    actual_sha = hashlib.sha256(receipt.manifest_json.encode("utf-8")).hexdigest()
    if actual_sha != receipt.sha256:
        raise CorruptResultReceiptError(
            f"receipt {receipt.completion_id} manifest sha256 mismatch "
            f"(expected={receipt.sha256}, actual={actual_sha})"
        )
    try:
        manifest = json.loads(receipt.manifest_json)
    except Exception as exc:
        raise CorruptResultReceiptError(
            f"receipt {receipt.completion_id} manifest JSON malformed: {exc}"
        ) from exc
    if not isinstance(manifest, dict):
        raise CorruptResultReceiptError(f"receipt {receipt.completion_id} manifest is not an object")

    for field_name, expected in (
        ("completion_id", receipt.completion_id),
        ("board_id", receipt.board_id),
        ("task_id", receipt.task_id),
        ("input_rev", receipt.input_rev),
        ("attempt", receipt.attempt),
        ("run_id", receipt.run_id),
        ("status", receipt.status),
    ):
        if manifest.get(field_name) != expected:
            raise CorruptResultReceiptError(
                f"receipt {receipt.completion_id} manifest field {field_name!r} mismatch"
            )

    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, list):
        raise CorruptResultReceiptError(f"receipt {receipt.completion_id} manifest artifacts must be a list")
    manifest_uri = f"receipt://{board_id}/{receipt.completion_id}/manifest"
    if manifest.get('schema') == 'kanban_result_manifest_v1':
        expected_uri = artifacts[0].get('uri') if len(artifacts) == 1 and isinstance(artifacts[0], dict) else manifest_uri
    elif manifest.get('schema') == 'kanban_result_manifest_v2' and manifest.get('artifact_uri') == manifest_uri:
        expected_uri = manifest_uri
    else:
        raise CorruptResultReceiptError(f"receipt {receipt.completion_id} unsupported manifest or URI")
    if receipt.artifact_uri != expected_uri:
        raise CorruptResultReceiptError(f"receipt {receipt.completion_id} manifest URI mismatch")

    if check_artifacts:
        for item in artifacts:
            path, signature = _verify_artifact(receipt, item)
            if verified_stats is not None:
                verified_stats[path] = signature
    return manifest


def _verify_artifact(receipt: ResultReceipt, item: dict) -> tuple[str, tuple]:
    if not isinstance(item, dict) or not isinstance(item.get('path'), str) or not isinstance(item.get('size'), int):
        raise CorruptResultReceiptError(f"receipt {receipt.completion_id} malformed artifact entry")
    path = Path(item['path'])
    if not path.is_absolute() or path.as_uri() != item.get('uri'):
        raise CorruptResultReceiptError(f"receipt {receipt.completion_id} artifact URI mismatch")
    try:
        resolved = path.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise CorruptResultReceiptError(f"receipt {receipt.completion_id} artifact missing: {path}") from exc
    digest, size, signature = _stream_hash_file(resolved, str(path), error_cls=CorruptResultReceiptError)
    if size != item['size']:
        raise CorruptResultReceiptError(f"receipt {receipt.completion_id} artifact size mismatch for {path}")
    if digest != item.get('sha256'):
        raise CorruptResultReceiptError(f"receipt {receipt.completion_id} artifact sha256 mismatch for {path}")
    return str(path), signature


def check_verified_pins(signatures: dict) -> None:
    for path, signature in signatures.items():
        try:
            unchanged = _stat_signature(os.stat(path, follow_symlinks=False)) == signature
        except OSError:
            unchanged = False
        if not unchanged:
            raise CorruptResultReceiptError(f"verified artifact changed: {path}")


# ---------------------------------------------------------------------------
# Adoption at retry/replay boundaries
# ---------------------------------------------------------------------------

def adopt_result_receipt(
    conn: sqlite3.Connection,
    task_id: str,
    *,
    expected_board_id: Optional[str] = None,
    expected_input_rev: Optional[str] = None,
    expected_run_id: Optional[int] = None,
    dry_run: bool = False,
) -> Optional[ResultReceipt]:
    """Adopt an existing verified receipt for ``(board_id, task_id, current_input_rev)``.

    Returns the original immutable :class:`ResultReceipt` when a verified receipt
    matches this board and logical input revision, reconciling ``tasks.status``
    to ``done`` and running idempotent post-commit child promotion WITHOUT
    opening a new run, spawning an executor, or duplicating ``completed`` events
    or outbox rows.

    Returns ``None`` when no receipt matches (never completed, input edited,
    explicitly reopened, different board, stale ``expected_run_id``, or
    unsatisfied parents). Raises :class:`CorruptResultReceiptError` fail-closed
    when a matching receipt exists but fails manifest or artifact verification.
    """
    board_id = get_board_id(conn)
    if not board_id:
        return None
    if expected_board_id is not None and expected_board_id != board_id:
        return None
    task = _kb.get_task(conn, task_id)
    if (task is None or task.status not in ('done', 'ready') or task.current_run_id is not None
            or task.claim_lock or not conn.execute(
                "SELECT 1 FROM kanban_result_receipts WHERE task_id=? LIMIT 1", (task_id,),
            ).fetchone()):
        return None
    current_rev = compute_input_rev(conn, task_id, board_id=board_id)
    matched_rev = current_rev
    matched_legacy = False
    matched_boundary_id: Optional[int] = None
    if expected_input_rev is not None and expected_input_rev != current_rev:
        return None
    receipt = get_receipt_for_input_rev(conn, task_id, input_rev=current_rev, board_id=board_id)
    if receipt is None:
        # Compatible legacy v2 receipt recovery (even when expected_input_rev was
        # pinned to current_rev and passed the guard above). Restrict to legacy
        # receipts whose producing run has acked_comment_id IS NULL (or no run_id)
        # and reuse ONE snapshot read across all candidates.
        candidates = [
            cand for cand in list_result_receipts(conn, task_id)
            if cand.board_id == board_id
            and (expected_run_id is None or cand.run_id == int(expected_run_id))
        ]
        if candidates:
            post_upgrade_runs: set[int] = set()
            try:
                post_upgrade_runs = {
                    int(r[0])
                    for r in conn.execute(
                        "SELECT id FROM task_runs WHERE task_id = ? AND acked_comment_id IS NOT NULL",
                        (task_id,),
                    ).fetchall()
                }
            except sqlite3.OperationalError:
                pass
            legacy_candidates = [
                cand for cand in candidates
                if cand.run_id is None or int(cand.run_id) not in post_upgrade_runs
            ]
            if legacy_candidates:
                base_payload, raw_assignee, _assignee = _compute_input_rev_base(
                    conn, task_id, board_id=board_id
                )
                comment_rows = _fetch_task_comments_ordered(conn, task_id)
                for cand in legacy_candidates:
                    boundary = _legacy_claim_boundary_from_snapshot(
                        base_payload,
                        raw_assignee,
                        comment_rows,
                        stored_rev=cand.input_rev,
                        started_at=int(cand.created_at or 0),
                    )
                    if boundary is not None and not _has_instructional_comments_after(
                        conn, task_id, boundary[0]
                    ):
                        receipt = cand
                        matched_rev = cand.input_rev
                        matched_boundary_id, matched_legacy = boundary
                        break
    if receipt is None:
        return None
    if expected_run_id is not None and receipt.run_id != int(expected_run_id):
        return None
    if not _kb._parents_satisfied(conn, task_id):
        return None

    # Fail closed outside SQLite's writer lock before mutating any state.
    verified_stats = {}
    manifest = verify_result_receipt(
        conn, receipt, expected_task_id=task_id, expected_input_rev=matched_rev, check_artifacts=True,
        verified_stats=verified_stats,
    )
    with _kb.write_txn(conn):
        if not _kb._parents_satisfied(conn, task_id):
            return None
        # Re-check revision under lock in case an edit/reopen raced verification.
        current = _kb.get_task(conn, task_id)
        if (current is None or current.status != task.status or current.claim_lock or current.current_run_id is not None
                or get_result_receipt(conn, receipt.completion_id) != receipt or get_board_id(conn) != board_id):
            return None
        if compute_input_rev(
            conn, task_id, board_id=board_id,
            max_comment_id=matched_boundary_id, include_non_instructional=matched_legacy,
        ) != matched_rev:
            return None
        if matched_boundary_id is not None and _has_instructional_comments_after(
            conn, task_id, matched_boundary_id
        ):
            return None
        check_verified_pins(verified_stats)
        if dry_run:
            return receipt
        if current.status != "done":
            # Reconcile back to done without opening a new run or emitting a second
            # completed event/outbox row (original receipt + outbox remain canonical).
            conn.execute(
                """
                UPDATE tasks
                   SET status            = 'done',
                       result            = ?,
                       completed_at      = COALESCE(completed_at, ?),
                       claim_lock        = NULL,
                       claim_expires     = NULL,
                       worker_pid        = NULL,
                       worker_started_at = NULL,
                       current_run_id    = NULL,
                       block_kind        = NULL,
                       block_recurrences = 0, consecutive_failures = 0, last_failure_error = NULL
                 WHERE id = ?
                   AND status = 'ready' AND current_run_id IS NULL AND claim_lock IS NULL
                """,
                (manifest.get("result"), receipt.created_at, task_id),
            )
    # Idempotent post-commit housekeeping in case the original attempt crashed
    # right after commit before clearing failures or promoting children.
    _kb.recompute_ready(conn)
    return receipt


def try_adopt_before_claim(
    conn: sqlite3.Connection,
    task_id: str,
    *,
    dry_run: bool = False,
) -> Optional[ResultReceipt]:
    """Check for a verified result before mutating a claim."""
    return adopt_result_receipt(conn, task_id, dry_run=dry_run)


# ---------------------------------------------------------------------------
# Explicit reopen (new logical revision even with unchanged body)
# ---------------------------------------------------------------------------

def reopen_task(
    conn: sqlite3.Connection,
    task_id: str,
    *,
    target_status: str = "ready",
    reason: Optional[str] = None,
    author: str = "operator",
) -> bool:
    """Explicitly reopen a ``done`` / ``archived`` / ``review`` task as a new logical revision.

    Increments ``reopen_epoch`` (invalidating ``input_rev`` even when ``body`` is
    unchanged), appends a ``reopened`` event, and atomically invalidates
    descendants when reopening a ``done`` or ``archived`` parent.
    """
    if target_status not in ("ready", "todo", "triage"):
        raise ValueError(f"target_status must be 'ready', 'todo', or 'triage', got {target_status!r}")
    terminations = []
    with _kb.write_txn(conn):
        row = conn.execute(
            "SELECT status, reopen_epoch FROM tasks WHERE id = ?",
            (task_id,),
        ).fetchone()
        if row is None:
            return False
        prior_status = str(row["status"])
        if prior_status not in ("done", "archived", "review"):
            return False
        if target_status == "ready":
            effective_status = _kb._landing_status_after_parents(conn, task_id)
        else:
            effective_status = target_status
        new_epoch = int(_kb._row_get(row, "reopen_epoch", 0) or 0) + 1
        cur = conn.execute(
            """
            UPDATE tasks
               SET status               = ?,
                   completed_at         = NULL,
                   claim_lock           = NULL,
                   claim_expires        = NULL,
                   worker_pid           = NULL,
                   worker_started_at    = NULL,
                   current_run_id       = NULL,
                   consecutive_failures = 0,
                   last_failure_error   = NULL,
                   reopen_epoch         = ?
             WHERE id = ? AND status = ?
            """,
            (effective_status, new_epoch, task_id, prior_status),
        )
        if cur.rowcount != 1:
            return False
        _kb._append_event(
            conn,
            task_id,
            "reopened",
            {
                "prior_status": prior_status,
                "status": effective_status,
                "reopen_epoch": new_epoch,
                "reason": reason,
                "actor": author,
            },
        )
        if prior_status in ("done", "archived"):
            inv = _kb.invalidate_descendants_for_parent_reopen(conn, task_id, author=author)
            terminations.extend(inv["terminations"])
    for pid, claim_lock, started_at, child_id, run_id in terminations:
        _kb._terminate_reclaimed_worker(pid, claim_lock, started_at=started_at, conn=conn, task_id=child_id, run_id=run_id)
    return True


# ---------------------------------------------------------------------------
# Outbox delivery tracking & dedup helpers (for canonical notifier path)
# ---------------------------------------------------------------------------

def _delivery_key(
    completion_id: str, platform: str, chat_id: str, thread_id: Optional[str],
) -> tuple[str, str, str, str]:
    return (completion_id, platform, chat_id, thread_id or "")


def is_outbox_ping_sent(
    conn: sqlite3.Connection,
    completion_id: str,
    *,
    platform: str,
    chat_id: str,
    thread_id: Optional[str] = None,
) -> bool:
    row = conn.execute(
        "SELECT ping_sent, delivered FROM kanban_result_deliveries "
        "WHERE completion_id = ? AND platform = ? AND chat_id = ? AND thread_id = ?",
        _delivery_key(completion_id, platform, chat_id, thread_id),
    ).fetchone()
    return bool(row and (row["ping_sent"] or row["delivered"]))


def is_outbox_delivered(
    conn: sqlite3.Connection,
    completion_id: str,
    *,
    platform: str,
    chat_id: str,
    thread_id: Optional[str] = None,
) -> bool:
    row = conn.execute(
        "SELECT delivered FROM kanban_result_deliveries "
        "WHERE completion_id = ? AND platform = ? AND chat_id = ? AND thread_id = ?",
        _delivery_key(completion_id, platform, chat_id, thread_id),
    ).fetchone()
    return bool(row and row["delivered"])


def record_outbox_ping_sent(
    conn: sqlite3.Connection,
    completion_id: str,
    task_id: str,
    *,
    platform: str,
    chat_id: str,
    thread_id: Optional[str] = None,
) -> None:
    key = _delivery_key(completion_id, platform, chat_id, thread_id)
    with _kb.write_txn(conn):
        conn.execute("UPDATE kanban_result_deliveries SET ping_sent=1, updated_at=? WHERE completion_id=? "
                     "AND platform=? AND chat_id=? AND thread_id=? AND task_id=? AND delivered=0",
                     (int(time.time()), *key, task_id))


def record_outbox_delivery_failure(
    conn: sqlite3.Connection,
    completion_ids: Iterable[str],
    task_id: str,
    *,
    platform: str,
    chat_id: str,
    thread_id: Optional[str] = None,
    error: str = "",
) -> None:
    ids = [str(cid) for cid in dict.fromkeys(completion_ids) if cid]
    if not ids:
        return
    now = int(time.time())
    err_excerpt = str(error)[:400] if error else None
    with _kb.write_txn(conn):
        for cid in ids:
            key = _delivery_key(cid, platform, chat_id, thread_id)
            changed = conn.execute(
                "UPDATE kanban_result_deliveries SET attempts=attempts+1, lease_until=0, last_error=?, updated_at=? "
                "WHERE completion_id=? AND platform=? AND chat_id=? AND thread_id=? AND task_id=? AND delivered=0",
                (err_excerpt, now, *key, task_id),
            )
            if not changed.rowcount:
                continue
            conn.execute(
                """
                UPDATE kanban_result_outbox
                   SET delivery_attempts = delivery_attempts + 1,
                       last_error = ?
                 WHERE completion_id = ? AND status = 'pending'
                """,
                (err_excerpt, cid),
            )


def mark_outbox_delivered(
    conn: sqlite3.Connection,
    completion_ids: Iterable[str],
    task_id: str,
    *,
    platform: str,
    chat_id: str,
    thread_id: Optional[str] = None,
    verified_stats: Optional[dict] = None,
) -> None:
    """ACK only this destination. A subscription cursor is never evidence of delivery."""
    ids = set(completion_ids)
    if verified_stats is None:
        verified_stats = {}
        for cid in ids:
            receipt = get_result_receipt(conn, cid)
            if receipt is None:
                raise CorruptResultReceiptError(f'missing result receipt: {cid}')
            verify_result_receipt(conn, receipt, expected_task_id=task_id, verified_stats=verified_stats)
    with _kb.write_txn(conn):
        check_verified_pins(verified_stats)
        for cid in ids:
            key = _delivery_key(cid, platform, chat_id, thread_id)
            now = int(time.time())
            changed = conn.execute(
                "UPDATE kanban_result_deliveries SET delivered=1, lease_until=0, last_error=NULL, updated_at=? "
                "WHERE completion_id=? AND platform=? AND chat_id=? AND thread_id=? AND task_id=? AND delivered=0",
                (now, *key, task_id),
            )
            if changed.rowcount:
                conn.execute(
                    "UPDATE kanban_result_outbox SET status='delivered', delivered_at=?, last_error=NULL "
                    "WHERE completion_id=? AND NOT EXISTS (SELECT 1 FROM kanban_result_deliveries "
                    "WHERE completion_id=? AND delivered=0)", (now, cid, cid),
                )


def verified_delivery_paths(conn: sqlite3.Connection, task_id: str, event) -> dict:
    payload = event.payload
    receipt = get_result_receipt(conn, payload['completion_id'])
    if (receipt is None or receipt.completed_event_id != event.id or receipt.artifact_uri != payload.get('artifact_uri')
            or receipt.sha256 != payload.get('receipt_sha256')):
        raise CorruptResultReceiptError("completion event does not match its receipt")
    signatures = {}
    manifest = verify_result_receipt(conn, receipt, expected_task_id=task_id, verified_stats=signatures)
    paths = [entry['path'] for entry in manifest['artifacts']]
    if paths != payload.get('artifacts', []):
        raise CorruptResultReceiptError("completion event does not match its pinned outputs")
    return signatures


def verify_completion_artifacts_for_delivery(
    conn: sqlite3.Connection,
    completion_id: str,
) -> tuple[bool, Optional[str]]:
    """Verify a completion receipt's artifacts before uploading them in the notifier."""
    receipt = get_result_receipt(conn, completion_id)
    if receipt is None:
        return False, f"missing result receipt for completion_id={completion_id}"
    try:
        verify_result_receipt(conn, receipt, check_artifacts=True)
    except CorruptResultReceiptError as exc:
        return False, str(exc)
    return True, None


def dispatch_pre_admit_receipt(
    conn: sqlite3.Connection,
    task_id: str,
    result: Any,
    *,
    dry_run: bool = False,
) -> bool:
    """Pre-admission receipt check at dispatch replay boundary.

    Returns True if the task was handled (either adopted from a verified receipt
    or refused fail-closed on corruption) and must NOT be claimed/spawned.
    """
    try:
        adopted = try_adopt_before_claim(conn, task_id, dry_run=dry_run)
    except CorruptResultReceiptError as exc:
        result.corrupt_receipts.append(task_id)
        if not dry_run:
            with _kb.write_txn(conn):
                last = conn.execute(
                    "SELECT kind, payload FROM task_events WHERE task_id = ? "
                    "ORDER BY created_at DESC, id DESC LIMIT 1",
                    (task_id,),
                ).fetchone()
                err_payload = {"error": str(exc)[:400]}
                if (
                    last is None
                    or last["kind"] != "receipt_verification_failed"
                    or last["payload"] != _kb._json_or_null(err_payload)
                ):
                    _kb._append_event(conn, task_id, "receipt_verification_failed", err_payload)
        return True
    if adopted is not None:
        result.adopted.append(task_id)
        return True
    return False


def _copy_review_artifact(source: Path, destination: Path, label: str) -> None:
    fd, _ = _open_verified_regular_fd(source, label, error_cls=_kb.ArtifactPreservationError)
    with os.fdopen(fd, 'rb') as reader, destination.open('xb') as writer:
        try:
            copied = 0
            while chunk := reader.read(_HASH_CHUNK_BYTES):
                copied += len(chunk)
                if copied > _kb.KANBAN_ATTACHMENT_MAX_BYTES:
                    raise _kb.ArtifactPreservationError(f"declared review artifact exceeds the size limit: {label}")
                writer.write(chunk)
        except BaseException:
            writer.close()
            destination.unlink(missing_ok=True)
            raise


def persist_scratch_completion_artifacts(
    conn: sqlite3.Connection, task_id: str, metadata: dict,
) -> None:
    """Copy scratch-workspace completion artifacts before cleanup removes them."""
    raw_artifacts = metadata.get("artifacts")
    if not isinstance(raw_artifacts, (list, tuple)):
        return
    workspace = _kb._scratch_workspace(conn, task_id)
    if workspace is None:
        return
    is_managed, board = _kb._managed_scratch_path_info(workspace)
    if not is_managed:
        return
    try:
        workspace_root = workspace.resolve()
    except OSError:
        return
    attachment_dir = _kb.task_attachments_dir(task_id, board=board)
    persisted: list[str] = []
    staged_sources: dict[str, str] = {}
    used_destinations: set[Path] = set()
    changed = False

    def _discard_copies() -> None:
        _kb._discard_staged_copies(used_destinations, attachment_dir)

    for item in raw_artifacts:
        artifact = str(item).strip() if isinstance(item, str) else ""
        if not artifact:
            continue
        src = Path(artifact).expanduser()
        try:
            resolved_src = src.resolve()
        except OSError:
            persisted.append(artifact)
            continue
        if not resolved_src.is_relative_to(workspace_root):
            persisted.append(artifact)
            continue
        problem = None
        if not src.is_file():
            problem = f"declared scratch artifact is unavailable or not a regular file: {artifact}"
        elif resolved_src.stat().st_size > _kb.KANBAN_ATTACHMENT_MAX_BYTES:
            problem = (
                f"declared scratch artifact exceeds the "
                f"{_kb.KANBAN_ATTACHMENT_MAX_BYTES}-byte limit: {artifact}"
            )
        if problem:
            _discard_copies()
            raise _kb.ArtifactPreservationError(problem)
        dest: Optional[Path] = None
        try:
            attachment_dir.mkdir(parents=True, exist_ok=True)
            dest = _kb._unique_attachment_path(attachment_dir, resolved_src.name, used_destinations)
            _copy_review_artifact(resolved_src, dest, artifact)
        except Exception as exc:
            _discard_copies()
            if isinstance(exc, _kb.ArtifactPreservationError):
                raise
            raise _kb.ArtifactPreservationError(
                f"could not preserve declared scratch artifact {artifact}: {exc}"
            ) from exc
        used_destinations.add(dest)
        resolved_dest = str(dest.resolve())
        persisted.append(resolved_dest)
        staged_sources[resolved_dest] = str(resolved_src)
        changed = True
    if changed:
        metadata["artifacts"] = persisted
        metadata["_staged_artifacts"] = [
            path for path in persisted if path.startswith(str(attachment_dir.resolve()))
        ]
        if staged_sources:
            metadata["_staged_artifact_sources"] = staged_sources


# Late-bound origin namespace (see module docstring); imported LAST so this
# module is fully populated before ``kanban_db`` imports from it.
from hermes_cli import kanban_db as _kb
