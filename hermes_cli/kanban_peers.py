"""Opt-in peer-board swarm core on top of the Hermes Kanban SQLite kernel.

Peer swarms are strictly opt-in: separate SQLite tables (``kanban_peer_groups``,
``kanban_peer_members``, ``kanban_peer_events``) are created lazily only when
:func:`create` is called, so boards that do not use peer swarms pay zero schema
or write overhead.

Every state transition runs inside :func:`hermes_cli.kanban_db.write_txn` with
nested savepoint composition into ``create_task``, ``schedule_task``, and
``unblock_task``. Peer-owned parks are distinguished from unrelated blocks or
manual schedules by a fixed reason (``PEER_PARK_REASON``) and ``scheduled_until
IS NULL``.
"""

from __future__ import annotations

import json
import posixpath
import re
import sqlite3
import subprocess
import time
from pathlib import Path
from typing import Any, Mapping, Optional

from agent.redact import redact_sensitive_text
from hermes_cli import kanban_db as kb
from hermes_cli import projects_db

# Fixed reason distinguishing peer-owned parks from operator/worker blocks or schedules.
PEER_PARK_REASON = "peer_swarm:waiting"

MIN_HOPS = 1
MAX_HOPS = 12
DEFAULT_MAX_HOPS = 10
DEFAULT_IDLE_SECONDS = 900
DEFAULT_READ_LIMIT = 50
MAX_MESSAGE_CHARS = 8000

MANDATORY_ROLES = frozenset({"@builder", "@verifier", "@coordinator"})
READONLY_ROLES = frozenset({"@verifier", "@coordinator"})
_CODER_ROLE_RE = re.compile(r"^@coder-[1-9][0-9]*$")
_FULL_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_MEMBER_KEYS = frozenset({"profile", "provider", "model", "files"})
_VALID_ACTIONS = frozenset({"read", "note", "handoff", "verified", "escalate", "swap"})

# Explicit families rather than inferring independence from different transport names.
_ROUTES = {
    "openai-codex": ("openai", {"gpt-6.3-astra", "gpt-6.2-astra"}),
    "openai-api": ("openai", {"gpt-6.3-astra", "gpt-5.4"}),
    "vertex": ("google", {"google/gemini-4-neon"}),
    "gemini": ("google", {"gemini-4-neon"}),
}

_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS kanban_peer_groups (
        coordinator_id         TEXT PRIMARY KEY,
        goal                   TEXT NOT NULL,
        project_id             TEXT NOT NULL,
        board                  TEXT,
        tenant                 TEXT,
        max_hops               INTEGER NOT NULL,
        hop_count              INTEGER NOT NULL DEFAULT 0,
        idle_seconds           INTEGER NOT NULL,
        state                  TEXT NOT NULL DEFAULT 'active',
        active_role            TEXT,
        latest_review_revision TEXT,
        latest_review_event_id INTEGER,
        idle_escalated         INTEGER NOT NULL DEFAULT 0,
        overflow_escalated     INTEGER NOT NULL DEFAULT 0,
        last_activity_at       INTEGER NOT NULL,
        created_at             INTEGER NOT NULL,
        finalized_at           INTEGER
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS kanban_peer_members (
        coordinator_id TEXT NOT NULL,
        role           TEXT NOT NULL,
        task_id        TEXT NOT NULL UNIQUE,
        profile        TEXT NOT NULL,
        provider       TEXT NOT NULL,
        model          TEXT NOT NULL,
        family         TEXT NOT NULL,
        files_json     TEXT NOT NULL,
        workspace      TEXT NOT NULL,
        branch         TEXT NOT NULL,
        retired        INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY (coordinator_id, role),
        FOREIGN KEY (coordinator_id) REFERENCES kanban_peer_groups(coordinator_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_kanban_peer_members_task
        ON kanban_peer_members(task_id)
    """,
    """
    CREATE TABLE IF NOT EXISTS kanban_peer_events (
        id             INTEGER PRIMARY KEY AUTOINCREMENT,
        coordinator_id TEXT NOT NULL,
        seq            INTEGER NOT NULL,
        sender         TEXT NOT NULL,
        target         TEXT,
        kind           TEXT NOT NULL,
        revision       TEXT,
        body           TEXT NOT NULL,
        run_id         INTEGER,
        created_at     INTEGER NOT NULL,
        UNIQUE (coordinator_id, seq),
        FOREIGN KEY (coordinator_id) REFERENCES kanban_peer_groups(coordinator_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_kanban_peer_events_group
        ON kanban_peer_events(coordinator_id, seq)
    """,
    """
    CREATE TRIGGER IF NOT EXISTS kanban_peer_events_no_update
    BEFORE UPDATE ON kanban_peer_events
    BEGIN
        SELECT RAISE(ABORT, 'kanban_peer_events is immutable');
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS kanban_peer_events_no_delete
    BEFORE DELETE ON kanban_peer_events
    BEGIN
        SELECT RAISE(ABORT, 'kanban_peer_events is immutable');
    END
    """,
)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _tables_exist(conn: sqlite3.Connection) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'kanban_peer_groups'"
    ).fetchone()
    return row is not None


def _ensure_schema(conn: sqlite3.Connection) -> None:
    if _tables_exist(conn):
        return
    for stmt in _SCHEMA_STATEMENTS:
        conn.execute(stmt)


def _redact_text(text: str) -> str:
    return str(redact_sensitive_text(text, force=True))


def _require_nonblank(value: Any, field: str, *, max_chars: int = MAX_MESSAGE_CHARS) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a non-empty string")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field} must be non-blank")
    redacted = _redact_text(cleaned).strip()
    if not redacted:
        raise ValueError(f"{field} must be non-blank")
    if len(redacted) > max_chars:
        raise ValueError(f"{field} exceeds maximum length of {max_chars} characters")
    return redacted


def _require_int_in_range(value: Any, field: str, *, minimum: int, maximum: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer")
    if value < minimum or (maximum is not None and value > maximum):
        bound = f"{minimum}..{maximum}" if maximum is not None else f">= {minimum}"
        raise ValueError(f"{field} must be in {bound}, got {value}")
    return value


def _is_valid_role(role: Any) -> bool:
    if not isinstance(role, str):
        return False
    return role in MANDATORY_ROLES or bool(_CODER_ROLE_RE.fullmatch(role))


def _is_writer_role(role: str) -> bool:
    return role == "@builder" or bool(_CODER_ROLE_RE.fullmatch(role))


def _role_sort_key(role: str) -> tuple[int, int, str]:
    if role == "@builder":
        return (0, 0, role)
    if _CODER_ROLE_RE.fullmatch(role):
        return (1, int(role.split("-", 1)[1]), role)
    if role == "@verifier":
        return (2, 0, role)
    if role == "@coordinator":
        return (3, 0, role)
    return (4, 0, role)


def _validate_sha(revision: Any, *, required: bool) -> Optional[str]:
    if revision is None:
        if required:
            raise ValueError("revision (full 40-character git commit SHA) is required")
        return None
    if not isinstance(revision, str) or not _FULL_SHA_RE.fullmatch(revision):
        raise ValueError("revision must be a full 40-character lowercase git commit SHA")
    return revision


def resolve_model_family(provider: Any, model: Any) -> tuple[str, str, str]:
    """Only explicit, versioned routes; no router/default or cross-vendor alias."""
    if not isinstance(provider, str) or provider not in _ROUTES:
        raise ValueError("unknown or alias provider; explicit peer pin required")
    family, models = _ROUTES[provider]
    if not isinstance(model, str) or model not in models:
        raise ValueError(f"unsupported or alias model for provider {provider!r}")
    return provider, model, family


def _enforce_disjoint_families(role_families: Mapping[str, str]) -> None:
    verifier_family = role_families.get("@verifier")
    if not verifier_family:
        raise ValueError("@verifier model family is missing")
    for role, family in role_families.items():
        if _is_writer_role(role) and family == verifier_family:
            raise ValueError(
                f"verifier family ({verifier_family!r}) must be disjoint from writer {role} ({family!r})"
            )


def _validate_git_project(project_id: Any) -> tuple[Any, Path]:
    if not isinstance(project_id, str) or not project_id.strip():
        raise ValueError("project_id is required")
    pid = project_id.strip()
    with projects_db.connect_closing() as pconn:
        project = projects_db.get_project(pconn, pid)
    if project is None or not project.primary_path:
        raise ValueError(f"unknown or pathless registered project: {pid!r}")
    repo = Path(project.primary_path)
    if not repo.is_dir():
        raise ValueError(f"project primary_path is not an existing directory: {repo}")
    proc = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--is-inside-work-tree"],
        capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=10, check=False,
    )
    if proc.returncode != 0 or proc.stdout.strip() != "true" or (repo / ".worktrees").is_symlink():
        raise ValueError(f"project primary_path is not a Git repository: {repo}")
    return project, repo.resolve()


def _canonicalize_relative_path(raw: Any, repo_root: Path) -> str:
    if not isinstance(raw, str):
        raise ValueError("file manifest entries must be strings")
    if not raw or raw != raw.strip():
        raise ValueError(f"invalid file manifest path (empty or padded): {raw!r}")
    if any(ch in raw for ch in "*?[]{}\x00\n\r\\"):
        raise ValueError(f"file manifest path must be a literal POSIX relative path: {raw!r}")
    if raw.startswith(("/", "~")) or _WIN_DRIVE_RE.match(raw):
        raise ValueError(f"file manifest path must be relative to the repository root: {raw!r}")
    parts = raw.split("/")
    if any(p.casefold() in ("", ".", "..", ".git", ".worktrees") for p in parts):
        raise ValueError(f"file manifest path must be canonical without '.', '..' or empty segments: {raw!r}")
    canon = posixpath.normpath(raw)
    if canon in ("", ".") or canon.startswith(("/", "..")):
        raise ValueError(f"invalid canonical file manifest path: {raw!r}")
    # Fail closed if an existing prefix is a symlink escaping the repository root.
    resolved = (repo_root / canon).resolve()
    if resolved != repo_root / canon:
        raise ValueError(f"file manifest path escapes repository root via symlink: {raw!r}")
    return canon


def _paths_overlap(a: str, b: str) -> bool:
    a, b = a.casefold(), b.casefold()
    return a == b or a.startswith(b + "/") or b.startswith(a + "/")


def _validate_members(
    members: Any, repo_root: Path,
) -> dict[str, dict[str, Any]]:
    if not isinstance(members, Mapping):
        raise ValueError("members must be a mapping of @role -> spec dict")
    roles = set(members.keys())
    missing = MANDATORY_ROLES - roles
    if missing:
        raise ValueError(f"members missing mandatory roles: {', '.join(sorted(missing))}")
    invalid_roles = [r for r in roles if not _is_valid_role(r)]
    if invalid_roles:
        raise ValueError(f"invalid peer role(s): {', '.join(repr(r) for r in sorted(invalid_roles, key=str))}")

    validated: dict[str, dict[str, Any]] = {}
    all_claimed: list[tuple[str, str]] = []
    role_families: dict[str, str] = {}

    for role in sorted(roles, key=_role_sort_key):
        spec = members[role]
        if not isinstance(spec, Mapping):
            raise ValueError(f"member spec for {role} must be a dict")
        unknown_keys = set(spec.keys()) - _MEMBER_KEYS
        missing_keys = _MEMBER_KEYS - set(spec.keys())
        if unknown_keys:
            raise ValueError(f"unexpected keys for {role}: {', '.join(sorted(unknown_keys))}")
        if missing_keys:
            raise ValueError(f"missing keys for {role}: {', '.join(sorted(missing_keys))}")

        raw_profile = spec["profile"]
        if not isinstance(raw_profile, str) or not raw_profile.strip():
            raise ValueError(f"profile for {role} must be a non-empty string")
        profile = kb._canonical_assignee(raw_profile.strip())
        if not profile:
            raise ValueError(f"invalid profile for {role}: {raw_profile!r}")

        provider, model, family = resolve_model_family(spec["provider"], spec["model"])
        role_families[role] = family

        raw_files = spec["files"]
        if not isinstance(raw_files, list) or len(raw_files) > 64:
            raise ValueError(f"files for {role} must be a list of at most 64 relative paths")
        if role in READONLY_ROLES:
            if raw_files:
                raise ValueError(f"{role} must have an empty files manifest")
            canon_files: list[str] = []
        else:
            if not raw_files:
                raise ValueError(f"writer {role} must declare at least one canonical relative file path")
            canon_files = []
            for raw_path in raw_files:
                canon = _canonicalize_relative_path(raw_path, repo_root)
                for prev in canon_files:
                    if _paths_overlap(canon, prev):
                        raise ValueError(f"overlapping paths within {role} manifest: {prev!r} and {canon!r}")
                for other_role, other_path in all_claimed:
                    if _paths_overlap(canon, other_path):
                        raise ValueError(
                            f"file manifests must be disjoint: {role} ({canon!r}) overlaps {other_role} ({other_path!r})"
                        )
                canon_files.append(canon)
                all_claimed.append((role, canon))

        validated[role] = {
            "profile": profile,
            "provider": provider,
            "model": model,
            "family": family,
            "files": canon_files,
        }

    _enforce_disjoint_families(role_families)
    return validated


def _is_peer_parked(conn: sqlite3.Connection, task_id: str) -> bool:
    """True iff ``task_id`` is currently in a peer-owned park (never an
    unrelated block, manual schedule, deadline schedule, or active claim)."""
    row = conn.execute(
        "SELECT status, scheduled_until, claim_lock, current_run_id FROM tasks WHERE id = ?",
        (task_id,),
    ).fetchone()
    if not row or row["status"] != "scheduled":
        return False
    if row["scheduled_until"] is not None:
        return False
    if row["claim_lock"] is not None or row["current_run_id"] is not None:
        return False
    ev = conn.execute(
        "SELECT kind, payload FROM task_events "
        "WHERE task_id = ? AND kind IN ('scheduled', 'blocked', 'unblocked', 'claimed', 'completed', 'archived') "
        "ORDER BY id DESC LIMIT 1",
        (task_id,),
    ).fetchone()
    if not ev or ev["kind"] != "scheduled":
        return False
    try:
        payload = json.loads(ev["payload"]) if ev["payload"] else {}
    except (TypeError, ValueError):
        return False
    return isinstance(payload, dict) and payload.get("reason") == PEER_PARK_REASON and payload.get("until") is None


def _append_peer_event(
    conn: sqlite3.Connection,
    coordinator_id: str,
    *,
    sender: str,
    target: Optional[str],
    kind: str,
    body: str,
    revision: Optional[str] = None,
    run_id: Optional[int] = None,
    created_at: Optional[int] = None,
) -> int:
    row = conn.execute(
        "SELECT COALESCE(MAX(seq), 0) AS max_seq FROM kanban_peer_events WHERE coordinator_id = ?",
        (coordinator_id,),
    ).fetchone()
    next_seq = int(row["max_seq"]) + 1 if row else 1
    ts = int(time.time()) if created_at is None else int(created_at)
    conn.execute(
        """
        INSERT INTO kanban_peer_events (
            coordinator_id, seq, sender, target, kind, revision, body, run_id, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (coordinator_id, next_seq, sender, target, kind, revision, _redact_text(body), run_id, ts),
    )
    return next_seq


def _latest_seq(conn: sqlite3.Connection, coordinator_id: str) -> int:
    row = conn.execute(
        "SELECT COALESCE(MAX(seq), 0) AS max_seq FROM kanban_peer_events WHERE coordinator_id = ?",
        (coordinator_id,),
    ).fetchone()
    return int(row["max_seq"]) if row else 0


def _render_manifest_block(validated_members: Mapping[str, Mapping[str, Any]], role_ids: Mapping[str, str]) -> str:
    lines = ["## Peer Roster & Disjoint File Manifest"]
    for role in sorted(validated_members.keys(), key=_role_sort_key):
        spec = validated_members[role]
        files_str = ", ".join(f"`{p}`" for p in spec["files"]) if spec["files"] else "(read-only: [])"
        card_note = f" card=`{role_ids[role]}`" if role in role_ids else ""
        lines.append(
            f"- **{role}**{card_note}: profile=`{spec['profile']}`, "
            f"model=`{spec['provider']}:{spec['model']}` (family=`{spec['family']}`), files={files_str}"
        )
    return "\n".join(lines)


def _render_peer_protocol(
    role: str,
    goal: str,
    validated_members: Mapping[str, Mapping[str, Any]],
    *,
    max_hops: int,
    idle_seconds: int,
    role_ids: Mapping[str, str],
) -> str:
    manifest = _render_manifest_block(validated_members, role_ids)
    role_files = validated_members[role]["files"]
    if role == "@coordinator":
        role_note = (
            "You are `@coordinator`. You receive the final wake after `@verifier` approves or when a peer/"
            "`@monitor` escalates. You may swap a sleeping peer's model with "
            "`swarm_board(action='swap', to='@role', provider='...', model='...')`. "
            "When the outcome is verified or resolved, finalize the swarm normally with `kanban_complete` on "
            "this coordinator card (idle peers are retired safely by the dispatcher after you complete)."
        )
    elif role == "@verifier":
        role_note = (
            "You are `@verifier` (read-only manifest `[]`, disjoint model family). "
            "Always perform a separate checkout of the submitted commit SHA in your own worktree "
            "(e.g. `git checkout --detach <revision>`) before reviewing and running checks — never edit "
            "writer files. Request rework via `swarm_board(action='handoff', to='@builder', message='...', seen=...)` "
            "or approve the latest review revision via "
            "`swarm_board(action='verified', to='@coordinator', message='...', seen=..., revision='<full-sha>')`."
        )
    else:
        owned = ", ".join(f"`{p}`" for p in role_files)
        role_note = (
            f"You are `{role}` (writer). Edit only your assigned manifest paths: {owned}. "
            "Commit your changes in your isolated worktree and submit the full 40-character git commit SHA "
            "for independent review via "
            "`swarm_board(action='handoff', to='@verifier', message='diff ready', seen=..., revision='<full-sha>')`."
        )

    return (
        f"# Peer Swarm Task ({role})\n\n"
        f"## Role Guidance\n{role_note}\n\n"
        "## Peer Board Protocol (Public-Only)\n"
        "- Start every turn by calling `swarm_board(action='read')` to read the public log, roster, and latest `seen` cursor.\n"
        "- Public-only board: post only public, redacted-safe summaries; never include secrets or private data.\n"
        "- Post non-waking progress with `swarm_board(action='note', message='...')`.\n"
        "- Use named handoffs with the exact `seen` cursor from `read` (reread and retry on stale cursor), e.g. "
        "`swarm_board(action='handoff', to='@verifier', message='diff ready', seen=..., revision='<full-40-char-sha>')`.\n"
        "- Review handoffs to `@verifier` require a full 40-character git commit SHA as `revision`; `@verifier` inspects a "
        "separate checkout of that submitted commit and `verified` binds strictly to the latest review revision.\n"
        "- Escalate blockers to `@coordinator` with `swarm_board(action='escalate', to='@coordinator', message='...', seen=...)`.\n"
        "- End your turn immediately after any action that parks you (`handoff`, `verified`, `escalate`).\n"
        f"- Bounded peer hops: max {max_hops} handoffs (overflow escalates once to `@coordinator`); quiet watchdog threshold: {idle_seconds}s.\n"
        "- `@coordinator` completes normally with `kanban_complete`.\n"
        f"## Goal\n{goal}\n\n{manifest}\n"
    )


def _bind_live_actor(
    conn: sqlite3.Connection, task_id: Any, run_id: Any,
) -> tuple[sqlite3.Row, sqlite3.Row]:
    """Verify ``(task_id, run_id)`` is a live, currently claimed peer member."""
    if not isinstance(task_id, str) or not task_id.strip():
        raise ValueError("task_id is required")
    if isinstance(run_id, bool) or not isinstance(run_id, int) or run_id <= 0:
        raise ValueError("active run_id is required")
    if not _tables_exist(conn):
        raise ValueError(f"task {task_id!r} is not a peer-board member")

    member = conn.execute(
        "SELECT * FROM kanban_peer_members WHERE task_id = ?", (task_id,),
    ).fetchone()
    if member is None:
        raise ValueError(f"task {task_id!r} is not a peer-board member")

    trow = conn.execute(
        "SELECT status, current_run_id FROM tasks WHERE id = ?", (task_id,),
    ).fetchone()
    if not trow or trow["status"] != "running" or trow["current_run_id"] != run_id:
        raise ValueError(f"stale or inactive peer run for {task_id}")

    rrow = conn.execute(
        "SELECT id FROM task_runs WHERE id = ? AND task_id = ? AND ended_at IS NULL",
        (run_id, task_id),
    ).fetchone()
    if rrow is None:
        raise ValueError(f"run {run_id} is closed or does not belong to {task_id}")

    group = conn.execute(
        "SELECT * FROM kanban_peer_groups WHERE coordinator_id = ?",
        (member["coordinator_id"],),
    ).fetchone()
    if group is None:
        raise ValueError(f"peer group missing for {task_id}")
    return member, group


def _coordinator_is_terminal(conn: sqlite3.Connection, coordinator_id: str) -> bool:
    row = conn.execute("SELECT status FROM tasks WHERE id = ?", (coordinator_id,)).fetchone()
    return row is None or row["status"] in ("done", "archived")


def _load_roster_view(conn: sqlite3.Connection, coordinator_id: str) -> dict[str, dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT m.role, m.task_id, m.profile, m.provider, m.model, m.family, m.files_json, m.retired,
               t.status, t.provider_override, t.model_override
          FROM kanban_peer_members m
          LEFT JOIN tasks t ON t.id = m.task_id
         WHERE m.coordinator_id = ?
        """,
        (coordinator_id,),
    ).fetchall()
    roster: dict[str, dict[str, Any]] = {}
    for row in sorted(rows, key=lambda r: _role_sort_key(r["role"])):
        roster[row["role"]] = {
            "task_id": row["task_id"],
            "profile": row["profile"],
            "provider": row["provider_override"] or row["provider"],
            "model": row["model_override"] or row["model"],
            "family": row["family"],
            "files": json.loads(row["files_json"]),
            "status": row["status"],
            "parked": _is_peer_parked(conn, row["task_id"]),
            "retired": bool(row["retired"]),
        }
    return roster


def _group_members_by_role(conn: sqlite3.Connection, coordinator_id: str) -> dict[str, sqlite3.Row]:
    rows = conn.execute(
        "SELECT * FROM kanban_peer_members WHERE coordinator_id = ?", (coordinator_id,),
    ).fetchall()
    return {row["role"]: row for row in rows}


def _reject_extra_args(action: str, **kwargs: Any) -> None:
    bad = [k for k, v in kwargs.items() if v is not None]
    if bad:
        raise ValueError(f"unexpected argument(s) for action={action!r}: {', '.join(sorted(bad))}")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def create(
    conn: sqlite3.Connection,
    *,
    goal: str,
    project_id: str,
    members: Mapping[str, Mapping[str, Any]],
    max_hops: int = DEFAULT_MAX_HOPS,
    idle_seconds: int = DEFAULT_IDLE_SECONDS,
    board: Optional[str] = None,
    tenant: Optional[str] = None,
) -> dict[str, str]:
    """Create a peer-board swarm of project-linked worktree cards.

    Returns a dict mapping ``'@role' -> task_id`` where ``'@coordinator'`` is
    also the durable group id. Only ``'@builder'`` starts ``ready``; every
    other peer starts in a peer-owned ``scheduled`` park (``scheduled_until IS
    NULL``, fixed reason).
    """
    clean_goal = _require_nonblank(goal, "goal")
    hops_limit = _require_int_in_range(max_hops, "max_hops", minimum=MIN_HOPS, maximum=MAX_HOPS)
    idle_cap = _require_int_in_range(idle_seconds, "idle_seconds", minimum=1)
    project_obj, repo_root = _validate_git_project(project_id)
    validated = _validate_members(members, repo_root)

    now = int(time.time())
    ordered_roles = sorted(validated.keys(), key=_role_sort_key)

    with kb.write_txn(conn):
        _ensure_schema(conn)
        role_ids: dict[str, str] = {}
        # Create coordinator first so its card id serves as the durable group id.
        creation_order = ["@coordinator"] + [r for r in ordered_roles if r != "@coordinator"]
        for role in creation_order:
            spec = validated[role]
            tid = kb.create_task(
                conn,
                title=f"[peer:{role}] {clean_goal[:100]}",
                body="Initializing peer-board protocol...",
                assignee=spec["profile"],
                created_by="peer-swarm",
                workspace_kind="worktree",
                project_id=project_obj.id,
                board=board,
                tenant=tenant,
                model_override=spec["model"],
                provider_override=spec["provider"],
                write_scopes=spec["files"],
            )
            role_ids[role] = tid

        # Verify every card is a server-assigned, distinct project-linked worktree card.
        seen_ids: set[str] = set()
        seen_paths: set[str] = set()
        seen_branches: set[str] = set()
        for role in ordered_roles:
            tid = role_ids[role]
            task = kb.get_task(conn, tid)
            if task is None:
                raise RuntimeError(f"peer task missing after create: {role}")
            if task.workspace_kind != "worktree" or task.project_id != project_obj.id:
                raise ValueError(f"peer {role} failed project-linked worktree invariant")
            if not task.workspace_path or not task.branch_name:
                raise ValueError(f"peer {role} missing server-assigned worktree path or branch")
            if tid in seen_ids or task.workspace_path in seen_paths or task.branch_name in seen_branches:
                raise ValueError(f"peer {role} collided on worktree identity")
            seen_ids.add(tid)
            seen_paths.add(task.workspace_path)
            seen_branches.add(task.branch_name)

        # Populate public task bodies with complete roster, manifest, card IDs, and peer protocol.
        for role in ordered_roles:
            body = _render_peer_protocol(
                role, clean_goal, validated,
                max_hops=hops_limit, idle_seconds=idle_cap, role_ids=role_ids,
            )
            conn.execute("UPDATE tasks SET body = ? WHERE id = ?", (body, role_ids[role]))

        coordinator_id = role_ids["@coordinator"]
        conn.execute(
            """
            INSERT INTO kanban_peer_groups (
                coordinator_id, goal, project_id, board, tenant,
                max_hops, hop_count, idle_seconds, state, active_role,
                idle_escalated, overflow_escalated, last_activity_at, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, 0, ?, 'active', '@builder', 0, 0, ?, ?)
            """,
            (coordinator_id, clean_goal, project_obj.id, board, tenant, hops_limit, idle_cap, now, now),
        )

        for role in ordered_roles:
            spec = validated[role]
            conn.execute(
                """
                INSERT INTO kanban_peer_members (
                    coordinator_id, role, task_id, profile, provider, model, family, files_json, workspace, branch, retired
                ) SELECT ?, ?, id, ?, ?, ?, ?, ?, workspace_path, branch_name, 0 FROM tasks WHERE id=?
                """,
                (
                    coordinator_id, role, spec["profile"], spec["provider"], spec["model"], spec["family"],
                    json.dumps(spec["files"], ensure_ascii=False), role_ids[role],
                ),
            )

        # Park every peer except @builder in a peer-owned scheduled park (scheduled_until IS NULL).
        for role in ordered_roles:
            if role == "@builder":
                continue
            parked = kb.schedule_task(
                conn, role_ids[role], reason=PEER_PARK_REASON, until=None, allow_nested=True,
            )
            if not parked:
                raise RuntimeError(f"failed to park initial peer {role}")

        init_body = (
            f"Peer swarm initialized (coordinator={coordinator_id}, project={project_obj.id}, "
            f"max_hops={hops_limit}, idle_seconds={idle_cap}).\n"
            f"Goal: {clean_goal}\n"
            f"{_render_manifest_block(validated, role_ids)}"
        )
        _append_peer_event(
            conn, coordinator_id,
            sender="@system", target="@builder", kind="init", body=init_body, created_at=now,
        )

    return {role: role_ids[role] for role in ordered_roles}


def _swap_member(
    conn: sqlite3.Connection,
    coordinator_id: str,
    *,
    to: Any,
    provider: Any,
    model: Any,
    actor: str,
    run_id: Optional[int],
    verify_actor_task_id: Optional[str] = None,
) -> dict[str, Any]:
    if not isinstance(coordinator_id, str) or not coordinator_id.strip():
        raise ValueError("coordinator_id is required")
    if not isinstance(to, str) or not _is_valid_role(to):
        raise ValueError(f"invalid target role: {to!r}")
    canon_provider, canon_model, new_family = resolve_model_family(provider, model)
    now = int(time.time())

    with kb.write_txn(conn):
        if not _tables_exist(conn):
            raise ValueError(f"unknown peer swarm coordinator {coordinator_id!r}")
        if verify_actor_task_id is not None:
            actor_member, group = _bind_live_actor(conn, verify_actor_task_id, run_id)
            if actor_member["role"] != "@coordinator":
                raise ValueError("only @coordinator can invoke swap via swarm_board")
            if group["coordinator_id"] != coordinator_id:
                raise ValueError("coordinator mismatch")
        else:
            group = conn.execute(
                "SELECT * FROM kanban_peer_groups WHERE coordinator_id = ?", (coordinator_id,),
            ).fetchone()
            if group is None:
                raise ValueError(f"unknown peer swarm coordinator {coordinator_id!r}")

        if group["state"] == "finalized" or _coordinator_is_terminal(conn, coordinator_id):
            raise ValueError("cannot swap a peer in a finalized swarm")

        members = _group_members_by_role(conn, coordinator_id)
        target_member = members.get(to)
        if target_member is None:
            raise ValueError(f"unknown peer role {to!r} in swarm {coordinator_id}")
        target_task_id = target_member["task_id"]

        if not _is_peer_parked(conn, target_task_id):
            status = kb._task_status(conn, target_task_id)
            raise ValueError(
                f"swap is allowed only for sleeping peer-parked members; {to} is currently {status!r}"
            )

        # Enforce disjoint families across live task overrides with the proposed swap applied.
        role_families: dict[str, str] = {}
        for role, mrow in members.items():
            if role == to:
                role_families[role] = new_family
            else:
                trow = conn.execute(
                    "SELECT provider_override, model_override FROM tasks WHERE id = ?",
                    (mrow["task_id"],),
                ).fetchone()
                prov = trow["provider_override"] if trow else None
                mod = trow["model_override"] if trow else None
                _, _, fam = resolve_model_family(prov, mod)
                role_families[role] = fam
        _enforce_disjoint_families(role_families)

        cur = conn.execute(
            "UPDATE tasks SET model_override = ?, provider_override = ? "
            "WHERE id = ? AND status = 'scheduled' AND scheduled_until IS NULL",
            (canon_model, canon_provider, target_task_id),
        )
        if cur.rowcount != 1:
            raise ValueError(f"failed to update model override for sleeping peer {to}")
        kb._append_event(
            conn, target_task_id, "model_override_set",
            {"model": canon_model, "provider": canon_provider, "peer_swap": True, "actor": actor},
        )
        conn.execute(
            "UPDATE kanban_peer_members SET provider = ?, model = ?, family = ? "
            "WHERE coordinator_id = ? AND role = ?",
            (canon_provider, canon_model, new_family, coordinator_id, to),
        )
        seq = _append_peer_event(
            conn, coordinator_id,
            sender=actor, target=to, kind="swap",
            body=f"swapped {to} to {canon_provider}:{canon_model} (family={new_family})",
            run_id=run_id, created_at=now,
        )
        conn.execute(
            "UPDATE kanban_peer_groups SET last_activity_at = ?, idle_escalated = 0 WHERE coordinator_id = ?",
            (now, coordinator_id),
        )

    return {
        "action": "swap",
        "coordinator_id": coordinator_id,
        "to": to,
        "task_id": target_task_id,
        "provider": canon_provider,
        "model": canon_model,
        "family": new_family,
        "seq": seq,
        "seen": seq,
    }


def swap(
    conn: sqlite3.Connection,
    coordinator_id: str,
    *,
    to: str,
    provider: str,
    model: str,
) -> dict[str, Any]:
    """Operator hot-swap of a sleeping peer's pinned provider/model."""
    return _swap_member(
        conn, coordinator_id, to=to, provider=provider, model=model, actor="@operator", run_id=None,
    )


def act(
    conn: sqlite3.Connection,
    task_id: str,
    run_id: int,
    *,
    action: str,
    to: Optional[str] = None,
    message: Optional[str] = None,
    seen: Optional[int] = None,
    revision: Optional[str] = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
) -> dict[str, Any]:
    """Execute one peer-board action bound strictly to the current ``(task_id, run_id)``."""
    if not isinstance(action, str) or action not in _VALID_ACTIONS:
        raise ValueError(f"unsupported peer action {action!r}")

    if action == "read":
        _reject_extra_args("read", to=to, message=message, seen=seen, revision=revision, provider=provider, model=model)
        member, group = _bind_live_actor(conn, task_id, run_id)
        coordinator_id = group["coordinator_id"]
        rows = conn.execute(
            """
            SELECT seq, sender, target, kind, revision, body, created_at
              FROM (
                    SELECT seq, sender, target, kind, revision, body, created_at
                      FROM kanban_peer_events
                     WHERE coordinator_id = ?
                     ORDER BY seq DESC
                     LIMIT ?
                   )
             ORDER BY seq ASC
            """,
            (coordinator_id, DEFAULT_READ_LIMIT),
        ).fetchall()
        events = [dict(row) for row in rows]
        state = "finalized" if (group["state"] == "finalized" or _coordinator_is_terminal(conn, coordinator_id)) else group["state"]
        return {
            "role": member["role"],
            "coordinator_id": coordinator_id,
            "state": state,
            "seen": events[-1]["seq"] if events else 0,
            "hop_count": int(group["hop_count"]),
            "max_hops": int(group["max_hops"]),
            "active_role": group["active_role"],
            "goal": group["goal"],
            "latest_review_revision": group["latest_review_revision"],
            "events": events,
            "members": _load_roster_view(conn, coordinator_id),
        }

    if action == "swap":
        _reject_extra_args("swap", message=message, seen=seen, revision=revision)
        member, group = _bind_live_actor(conn, task_id, run_id)
        if member["role"] != "@coordinator":
            raise ValueError("only @coordinator can swap a sleeping peer's model")
        return _swap_member(
            conn, group["coordinator_id"],
            to=to, provider=provider, model=model,
            actor="@coordinator", run_id=run_id, verify_actor_task_id=task_id,
        )

    if action == "note":
        _reject_extra_args("note", to=to, revision=revision, provider=provider, model=model)
        clean_msg = _require_nonblank(message, "message")
        now = int(time.time())
        with kb.write_txn(conn):
            member, group = _bind_live_actor(conn, task_id, run_id)
            coordinator_id = group["coordinator_id"]
            if group["state"] == "finalized" or _coordinator_is_terminal(conn, coordinator_id):
                raise ValueError("cannot post note to a finalized peer swarm")
            seq = _append_peer_event(
                conn, coordinator_id,
                sender=member["role"], target=None, kind="note",
                body=clean_msg, run_id=run_id, created_at=now,
            )
            conn.execute(
                "UPDATE kanban_peer_groups SET last_activity_at = ?, idle_escalated = 0 WHERE coordinator_id = ?",
                (now, coordinator_id),
            )
            state = group["state"]
        return {
            "action": "note",
            "role": member["role"],
            "seq": seq,
            "seen": seq,
            "state": state,
        }

    # Waking actions: handoff, verified, escalate.
    _reject_extra_args(action, provider=provider, model=model)
    if isinstance(seen, bool) or not isinstance(seen, int) or seen < 0:
        raise ValueError(f"{action} requires an integer seen cursor from swarm_board(action='read')")
    clean_msg = _require_nonblank(message, "message")
    now = int(time.time())

    with kb.write_txn(conn):
        member, group = _bind_live_actor(conn, task_id, run_id)
        actor_role = member["role"]
        coordinator_id = group["coordinator_id"]
        # A stall escalation may have overtaken a still-running worker. Close only
        # its own lease and preserve its last report; never wake a second writer.
        if actor_role != "@coordinator" and group["state"] in ("escalated", "finalized"):
            if not kb.schedule_task(conn, task_id, reason=PEER_PARK_REASON,
                                    expected_run_id=run_id, allow_nested=True):
                raise ValueError("cannot park displaced worker")
            seq = _append_peer_event(conn, coordinator_id, sender=actor_role, target=None,
                                     kind="yield", body=clean_msg, run_id=run_id, created_at=now)
            return dict(action="yield", role=actor_role, seq=seq, state=group["state"])
        if group["state"] == "finalized" or _coordinator_is_terminal(conn, coordinator_id):
            raise ValueError(f"cannot {action} in a finalized peer swarm")

        latest = _latest_seq(conn, coordinator_id)
        if seen != latest:
            raise ValueError(
                f"stale seen cursor: expected {latest}, got {seen}; reread with swarm_board(action='read') and retry"
            )

        members = _group_members_by_role(conn, coordinator_id)

        if actor_role != group["active_role"]:
            raise ValueError("peer no longer owns the handoff; coordinator or another peer has control")
        return _transfer(conn, group, members, actor_role, run_id, action, to, clean_msg, revision, now)


def _transfer(conn, group, members, actor, run_id, action, to, message, revision, now):
    """One transaction, one baton. Validate before either card changes state."""
    coordinator = group["coordinator_id"]
    requested = to
    hops, limit = group["hop_count"], group["max_hops"]
    overflow = action == "handoff" and hops >= limit
    if action == "handoff":
        if not isinstance(to, str) or to not in members or to == actor:
            raise ValueError("unknown handoff target or self-mention")
        if to == "@coordinator":
            raise ValueError("use verified or escalate for @coordinator")
        if overflow:
            if actor == "@coordinator" or group["overflow_escalated"]:
                raise ValueError("hop limit reached; @coordinator must resolve")
            to = "@coordinator"
            message = f"[hop-limit:{limit}] {message}"
        else:
            hops += 1
    else:
        if action == "verified" and actor != "@verifier":
            raise ValueError("only @verifier can call verified")
        if actor == "@coordinator" or to not in (None, "@coordinator"):
            raise ValueError("verdict or escalation must go from a peer to @coordinator")
        to = "@coordinator"
    kind = "escalate" if overflow else action
    rev = _validate_sha(revision, required=to == "@verifier" or kind == "verified")
    if kind == "verified" and rev != group["latest_review_revision"]:
        raise ValueError("verified must bind to the latest review revision")
    dest = members[to]["task_id"]
    if not _is_peer_parked(conn, dest):
        raise ValueError(f"{to} is not in a peer-owned park (status={kb._task_status(conn, dest)})")
    if to == "@verifier":
        # A hex-shaped string alone is not a reviewable commit. Use the registered
        # project's shared object store even before the reviewer worktree exists.
        task = kb.get_task(conn, dest)
        repo = Path(task.workspace_path).parent.parent
        if kb._git_out(repo, "--no-replace-objects", "cat-file", "-t", rev, timeout=5) != "commit":
            raise ValueError("revision must be a commit in this project")
    if not kb.schedule_task(conn, members[actor]["task_id"], reason=PEER_PARK_REASON,
                            expected_run_id=run_id, allow_nested=True):
        raise ValueError("cannot park stale peer")
    if not kb.unblock_task(conn, dest, allow_nested=True) or kb._task_status(conn, dest) != "ready":
        raise ValueError("target is gated; handoff rolled back")
    seq = _append_peer_event(conn, coordinator, sender=actor, target=to, kind=kind,
                             revision=rev, body=message, run_id=run_id, created_at=now)
    state = {"verified": "verified", "escalate": "escalated", "handoff": "active"}[kind]
    conn.execute(
        "UPDATE kanban_peer_groups SET state=?, hop_count=?, active_role=?, "
        "latest_review_revision=?, latest_review_event_id=?, overflow_escalated=?, "
        "last_activity_at=?, idle_escalated=0 WHERE coordinator_id=?",
        (state, hops, to, rev if to == "@verifier" else group["latest_review_revision"],
         seq if to == "@verifier" else group["latest_review_event_id"],
         int(overflow or group["overflow_escalated"]), now, coordinator),
    )
    receipt = dict(action=action, role=actor, to=to, revision=rev, seq=seq, seen=seq,
                   state=state, hop_count=hops, max_hops=limit, escalated=kind == "escalate")
    if overflow:
        receipt.update(requested_to=requested, reason="max_hops_exceeded", woke_coordinator=True)
    return receipt


def verify_dispatch_pin(conn: sqlite3.Connection, task: Any) -> bool:
    """Enforce peer model-pin and disjoint-family invariants before worker spawn.

    Fast no-op when peer tables do not exist or ``task`` is not a peer member.
    Raises :class:`ValueError` if this card or its swarm violated explicit pin
    requirements (missing override, unknown/alias provider or model, or
    verifier sharing a model family with any writer).
    """
    if not _tables_exist(conn):
        return False
    task_id = getattr(task, "id", None) if not isinstance(task, str) else task
    if not task_id:
        return False
    member = conn.execute(
        "SELECT m.*, g.active_role, g.project_id FROM kanban_peer_members m "
        "JOIN kanban_peer_groups g USING(coordinator_id) WHERE m.task_id = ?", (task_id,),
    ).fetchone()
    if member is None:
        return False

    coordinator_id = member["coordinator_id"]
    if _coordinator_is_terminal(conn, coordinator_id):
        raise ValueError("peer board has closed")
    if member["role"] != member["active_role"] or member["retired"]:
        raise ValueError("peer does not own the active handoff")
    if not isinstance(task, str):
        if (task.workspace_path, task.branch_name, task.project_id) != (
                member["workspace"], member["branch"], member["project_id"]):
            raise ValueError("peer project/worktree drift")
        if task.write_scopes != json.loads(member["files_json"]):
            raise ValueError("peer file ownership drift")
        path = Path(task.workspace_path or "")
        if (task.workspace_kind != "worktree" or path.name != task_id or path.parent.name != ".worktrees"
                or path.is_symlink() or path.parent.is_symlink()):
            raise ValueError("peer worktree identity changed")
    rows = conn.execute(
        """
        SELECT m.role, m.task_id, m.provider, m.model, m.profile, t.assignee, t.provider_override, t.model_override
          FROM kanban_peer_members m
          JOIN tasks t ON t.id = m.task_id
         WHERE m.coordinator_id = ?
        """,
        (coordinator_id,),
    ).fetchall()
    role_families: dict[str, str] = {}
    for row in rows:
        prov = row["provider_override"]
        mod = row["model_override"]
        if row["task_id"] == task_id and not isinstance(task, str):
            prov = getattr(task, "provider_override", prov)
            mod = getattr(task, "model_override", mod)
        if (prov, mod, row["assignee"]) != (row["provider"], row["model"], row["profile"]):
            raise ValueError("peer pin drift; use peer-swap on the parked card")
        _, _, family = resolve_model_family(prov, mod)
        role_families[row["role"]] = family
    _enforce_disjoint_families(role_families)
    return True


def verify_checkout(conn, task, workspace):
    """The normal workspace resolver may reuse a directory. Peers may not."""
    from hermes_cli import kanban_db_workspace as ws
    member = conn.execute("SELECT * FROM kanban_peer_members WHERE task_id=?", (task.id,)).fetchone()
    path = Path(workspace).resolve()
    repo = path.parent.parent
    checkout = ws._git_checkout_dirs(path)
    if (not member or path != Path(member["workspace"]).absolute() or not (path / ".git").is_file()
            or ws._git_toplevel(path) != path or not checkout or checkout[0] == checkout[1]
            or checkout[1] != ws._git_common_dir(repo)):
        raise ValueError("peer workspace is not the assigned linked checkout")
    branch = ws._git_current_branch(path)
    if branch != member["branch"] and not (member["role"] == "@verifier" and not branch):
        raise ValueError("peer checkout is on the wrong branch")


def _retire_idle_peers(
    conn: sqlite3.Connection, coordinator_id: str, now_ts: int,
) -> tuple[list[str], bool]:
    """Safely retire idle peer-owned cards after coordinator finalization.

    Never kills or archives running workers, and never disturbs unrelated human
    blocks or manual schedules.
    """
    retired_ids: list[str] = []
    cleanup_ids: list[str] = []
    still_running = False

    with kb.write_txn(conn):
        group = conn.execute(
            "SELECT state, finalized_at FROM kanban_peer_groups WHERE coordinator_id = ?",
            (coordinator_id,),
        ).fetchone()
        if group is None or not _coordinator_is_terminal(conn, coordinator_id):
            return [], False

        members = conn.execute(
            "SELECT role, task_id, retired FROM kanban_peer_members "
            "WHERE coordinator_id = ? AND role != '@coordinator'",
            (coordinator_id,),
        ).fetchall()

        for mrow in members:
            if mrow["retired"]:
                continue
            tid = mrow["task_id"]
            role = mrow["role"]
            trow = conn.execute(
                "SELECT status, claim_lock, current_run_id FROM tasks WHERE id = ?", (tid,),
            ).fetchone()
            if trow is None or trow["status"] in ("done", "archived"):
                conn.execute(
                    "UPDATE kanban_peer_members SET retired = 1 WHERE coordinator_id = ? AND task_id = ?",
                    (coordinator_id, tid),
                )
                continue
            if trow["status"] == "running":
                still_running = True
                continue
            can_retire = _is_peer_parked(conn, tid) or (
                trow["status"] == "ready" and trow["claim_lock"] is None and trow["current_run_id"] is None
            )
            if not can_retire:
                # Unrelated block or manual schedule: leave untouched, mark retired so monitor stops polling it.
                conn.execute(
                    "UPDATE kanban_peer_members SET retired = 1 WHERE coordinator_id = ? AND task_id = ?",
                    (coordinator_id, tid),
                )
                continue
            cur = conn.execute(
                "UPDATE tasks SET status = 'archived', scheduled_until = NULL, "
                "claim_lock = NULL, claim_expires = NULL, worker_pid = NULL, worker_started_at = NULL "
                "WHERE id = ? AND status IN ('scheduled', 'ready') "
                "AND claim_lock IS NULL AND current_run_id IS NULL",
                (tid,),
            )
            if cur.rowcount == 1:
                kb._append_event(
                    conn, tid, "archived",
                    {"reason": "peer_swarm_finalized", "coordinator_id": coordinator_id, "role": role},
                )
                conn.execute(
                    "UPDATE kanban_peer_members SET retired = 1 WHERE coordinator_id = ? AND task_id = ?",
                    (coordinator_id, tid),
                )
                _append_peer_event(
                    conn, coordinator_id,
                    sender="@monitor", target=role, kind="retire",
                    body=f"retired idle peer {role} ({tid}) after coordinator finalization",
                    created_at=now_ts,
                )
                retired_ids.append(tid)
                cleanup_ids.append(tid)

        finalized_now = group["state"] != "finalized"
        if finalized_now or group["finalized_at"] is None:
            conn.execute(
                "UPDATE kanban_peer_groups "
                "SET state = 'finalized', active_role = NULL, finalized_at = COALESCE(finalized_at, ?) "
                "WHERE coordinator_id = ?",
                (now_ts, coordinator_id),
            )

    for tid in cleanup_ids:
        kb._cleanup_workspace(conn, tid)

    return retired_ids, finalized_now and not still_running


def _effective_last_activity(conn: sqlite3.Connection, coordinator_id: str, stored_ts: int) -> int:
    row = conn.execute(
        """
        SELECT MAX(COALESCE(r.last_heartbeat_at, r.started_at)) AS max_ts
          FROM task_runs r
          JOIN kanban_peer_members m ON m.task_id = r.task_id
         WHERE m.coordinator_id = ?
           AND (r.ended_at IS NULL OR r.last_heartbeat_at IS NOT NULL)
        """,
        (coordinator_id,),
    ).fetchone()
    run_ts = int(row["max_ts"]) if row and row["max_ts"] is not None else 0
    return max(int(stored_ts), run_ts)


def monitor(conn: sqlite3.Connection, *, now: Optional[int] = None) -> dict[str, list[str]]:
    """Dispatcher maintenance pass for peer swarms:

    1. After ``@coordinator`` completes/archives, safely retires idle peers
       (never killing running workers).
    2. For active swarms exceeding ``idle_seconds`` without peer or heartbeat
       activity, appends a single durable ``@monitor`` escalation and wakes
       ``@coordinator`` (only if peer-parked). No model polling; no action on
       inactive swarms.
    """
    result: dict[str, list[str]] = {"escalated": [], "retired": [], "finalized": []}
    if not _tables_exist(conn):
        return result

    now_ts = int(time.time()) if now is None else int(now)
    groups = conn.execute(
        """
        SELECT * FROM kanban_peer_groups g
         WHERE g.state != 'finalized'
            OR EXISTS (
                SELECT 1 FROM kanban_peer_members m
                 WHERE m.coordinator_id = g.coordinator_id
                   AND m.role != '@coordinator'
                   AND m.retired = 0
            )
        """
    ).fetchall()

    for group in groups:
        coordinator_id = group["coordinator_id"]

        # Finalization path: coordinator done/archived -> retire idle peers safely.
        if _coordinator_is_terminal(conn, coordinator_id):
            retired_ids, newly_finalized = _retire_idle_peers(conn, coordinator_id, now_ts)
            result["retired"].extend(retired_ids)
            if newly_finalized:
                result["finalized"].append(coordinator_id)
            continue

        # Watchdog path: active swarms only; no action if already escalated or coordinator already awake.
        if group["state"] != "active" or int(group["idle_escalated"]):
            continue
        if not _is_peer_parked(conn, coordinator_id):
            continue

        idle_seconds = int(group["idle_seconds"])
        last_activity = _effective_last_activity(conn, coordinator_id, int(group["last_activity_at"]))
        idle_for = now_ts - last_activity
        if idle_for < idle_seconds:
            continue

        with kb.write_txn(conn):
            fresh = conn.execute(
                "SELECT state, active_role, idle_escalated, idle_seconds, last_activity_at "
                "FROM kanban_peer_groups WHERE coordinator_id = ?",
                (coordinator_id,),
            ).fetchone()
            if (
                fresh is None
                or fresh["state"] != "active"
                or int(fresh["idle_escalated"])
                or _coordinator_is_terminal(conn, coordinator_id)
                or not _is_peer_parked(conn, coordinator_id)
            ):
                continue
            fresh_activity = _effective_last_activity(conn, coordinator_id, int(fresh["last_activity_at"]))
            fresh_idle = now_ts - fresh_activity
            if fresh_idle < int(fresh["idle_seconds"]):
                continue
            owner = _group_members_by_role(conn, coordinator_id)[fresh["active_role"]]["task_id"]
            if kb._task_status(conn, owner) == "ready":
                if not kb.schedule_task(conn, owner, reason=PEER_PARK_REASON, allow_nested=True):
                    raise ValueError("could not park overdue peer")
            if not kb.unblock_task(conn, coordinator_id, allow_nested=True) or kb._task_status(conn, coordinator_id) != "ready":
                raise ValueError("could not wake peer coordinator")
            _append_peer_event(
                conn, coordinator_id,
                sender="@monitor", target="@coordinator", kind="monitor",
                body=(
                    f"swarm quiet for {fresh_idle}s (threshold {int(fresh['idle_seconds'])}s); "
                    "waking @coordinator"
                ),
                created_at=now_ts,
            )
            conn.execute(
                "UPDATE kanban_peer_groups "
                "SET state = 'escalated', active_role = '@coordinator', "
                "idle_escalated = 1, last_activity_at = ? "
                "WHERE coordinator_id = ? AND idle_escalated = 0",
                (now_ts, coordinator_id),
            )
            result["escalated"].append(coordinator_id)

    return result
