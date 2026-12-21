"""Focused tests for opt-in Hermes Kanban peer-board swarms (hermes_cli.kanban_peers)."""

from __future__ import annotations

import sqlite3
import subprocess
import threading
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_peers as peers
from hermes_cli import projects_db


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True, text=True, check=True,
    )
    return proc.stdout.strip()


def _commit_file(repo: Path, rel: str, content: str, msg: str) -> str:
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    _git(repo, "add", rel)
    _git(repo, "-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", msg)
    return _git(repo, "rev-parse", "HEAD")


def _default_members(*, extra_coders: dict | None = None) -> dict:
    base = {
        "@builder": {
            "profile": "default",
            "provider": "openai-codex",
            "model": "gpt-6.3-astra",
            "files": ["lib/engine.py"],
        },
        "@verifier": {
            "profile": "default",
            "provider": "vertex",
            "model": "google/gemini-4-neon",
            "files": [],
        },
        "@coordinator": {
            "profile": "default",
            "provider": "openai-codex",
            "model": "gpt-6.3-astra",
            "files": [],
        },
    }
    if extra_coders:
        base.update(extra_coders)
    return base


@pytest.fixture
def env_board(tmp_path, monkeypatch):
    for key in ("TASK", "RUN_ID", "BOARD", "DB", "WORKSPACES_ROOT"):
        monkeypatch.delenv("HERMES_KANBAN_" + key, raising=False)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_PROFILE", "default")

    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    base_sha = _commit_file(repo, "README.md", "init\n", "base commit")

    with projects_db.connect_closing() as pdb:
        project_id = projects_db.create_project(pdb, name="PeerProj", primary_path=str(repo))

    with kbc.connect_closing() as conn:
        yield conn, project_id, repo, base_sha


def _claim(conn: sqlite3.Connection, task_id: str) -> kb.Task:
    claimed = kb.claim_task(conn, task_id)
    assert claimed is not None and claimed.current_run_id is not None
    return claimed


def test_lazy_tables_zero_overhead_when_unused(env_board):
    conn, _, _, _ = env_board
    assert not peers._tables_exist(conn)
    assert peers.monitor(conn) == {"escalated": [], "retired": [], "finalized": []}
    tid = kb.create_task(conn, title="normal task", assignee="default")
    spawned = []
    res = kbd.dispatch_once(conn, spawn_fn=lambda task, ws, *, board: (spawned.append(task.id) or 999999))
    assert tid in spawned and len(res.spawned) == 1
    assert not peers._tables_exist(conn)


def test_create_invariants_protocol_and_coder_manifest(env_board):
    conn, project_id, _, _ = env_board
    members = _default_members(
        extra_coders={
            "@coder-1": {
                "profile": "default",
                "provider": "openai-api",
                "model": "gpt-6.3-astra",
                "files": ["lib/helper.py", "tests/test_helper.py"],
            }
        }
    )
    ids = peers.create(conn, goal="Fix engine safely", project_id=project_id, members=members, max_hops=6, idle_seconds=300)
    assert set(ids.keys()) == {"@builder", "@coder-1", "@verifier", "@coordinator"}
    assert len(set(ids.values())) == 4

    # No cyclic or spurious task_links.
    assert conn.execute("SELECT COUNT(*) FROM task_links").fetchone()[0] == 0

    tasks = {role: kb.get_task(conn, tid) for role, tid in ids.items()}
    assert tasks["@builder"].status == "ready"
    for role in ("@coder-1", "@verifier", "@coordinator"):
        assert tasks[role].status == "scheduled"
        assert tasks[role].scheduled_until is None
        assert peers._is_peer_parked(conn, ids[role])

    # release_due_scheduled must never prematurely wake peer-parked cards.
    assert kb.release_due_scheduled(conn, now=int(time.time()) + 10_000) == []

    # Distinct server-assigned project-linked worktree cards & model overrides.
    assert len({t.workspace_path for t in tasks.values()}) == 4
    assert len({t.branch_name for t in tasks.values()}) == 4
    for role, t in tasks.items():
        assert t.workspace_kind == "worktree"
        assert t.project_id == project_id
        assert t.provider_override == members[role]["provider"]
        assert t.model_override == members[role]["model"]
        body = t.body or ""
        assert "swarm_board(action='read')" in body
        assert "separate checkout" in body.lower()
        assert "swarm_board(action='handoff'" in body
        assert "public-only" in body.lower()
        assert "kanban_complete" in body
        assert "lib/engine.py" in body
        assert "lib/helper.py" in body


def test_full_lifecycle_review_rework_verified_and_retirement(env_board):
    conn, project_id, repo, _ = env_board
    sha1 = _commit_file(repo, "lib/engine.py", "def run(): return 1\n", "v1")
    sha2 = _commit_file(repo, "lib/engine.py", "def run(): return 2\n", "v2")

    ids = peers.create(conn, goal="Ship v2", project_id=project_id, members=_default_members(), max_hops=6)

    # 1. Builder claims, reads, notes, and hands off sha1 to verifier.
    b1 = _claim(conn, ids["@builder"])
    r1 = peers.act(conn, b1.id, b1.current_run_id, action="read")
    assert r1["role"] == "@builder" and r1["state"] == "active" and r1["seen"] == 1
    assert set(r1["members"].keys()) == {"@builder", "@verifier", "@coordinator"}

    note = peers.act(conn, b1.id, b1.current_run_id, action="note", message="running tests")
    assert note["seen"] == 2
    assert kb.get_task(conn, ids["@verifier"]).status == "scheduled"

    # Stale cursor rejected without parking builder or waking verifier.
    with pytest.raises(ValueError, match="stale seen cursor"):
        peers.act(conn, b1.id, b1.current_run_id, action="handoff", to="@verifier", message="diff ready", seen=1, revision=sha1)
    assert kb.get_task(conn, ids["@builder"]).status == "running"
    assert kb.get_task(conn, ids["@verifier"]).status == "scheduled"

    # Review to verifier requires full 40-char SHA.
    with pytest.raises(ValueError, match="40-character"):
        peers.act(conn, b1.id, b1.current_run_id, action="handoff", to="@verifier", message="diff ready", seen=2, revision=sha1[:12])
    with pytest.raises(ValueError, match="revision"):
        peers.act(conn, b1.id, b1.current_run_id, action="handoff", to="@verifier", message="diff ready", seen=2)

    h1 = peers.act(conn, b1.id, b1.current_run_id, action="handoff", to="@verifier", message="diff ready", seen=2, revision=sha1)
    assert h1["hop_count"] == 1 and h1["to"] == "@verifier" and not h1["escalated"]
    assert kb.get_task(conn, ids["@builder"]).status == "scheduled"
    assert kb.get_task(conn, ids["@verifier"]).status == "ready"

    # Stale builder run cannot act anymore.
    with pytest.raises(ValueError, match="stale"):
        peers.act(conn, b1.id, b1.current_run_id, action="note", message="after park")

    # 2. Verifier claims, requests rework back to builder.
    v1 = _claim(conn, ids["@verifier"])
    vr1 = peers.act(conn, v1.id, v1.current_run_id, action="read")
    assert vr1["latest_review_revision"] == sha1
    h2 = peers.act(conn, v1.id, v1.current_run_id, action="handoff", to="@builder", message="return 2 instead", seen=vr1["seen"])
    assert h2["hop_count"] == 2 and kb.get_task(conn, ids["@builder"]).status == "ready"
    assert kb.get_task(conn, ids["@verifier"]).status == "scheduled"

    # 3. Builder reworks and submits sha2.
    b2 = _claim(conn, ids["@builder"])
    br2 = peers.act(conn, b2.id, b2.current_run_id, action="read")
    # Non-verifier cannot call verified.
    with pytest.raises(ValueError, match="only @verifier"):
        peers.act(conn, b2.id, b2.current_run_id, action="verified", to="@coordinator", message="lgtm", seen=br2["seen"], revision=sha2)
    peers.act(conn, b2.id, b2.current_run_id, action="handoff", to="@verifier", message="fixed to 2", seen=br2["seen"], revision=sha2)

    # 4. Verifier claims; stale sha1 is rejected; latest sha2 verifies and wakes coordinator.
    v2 = _claim(conn, ids["@verifier"])
    vr2 = peers.act(conn, v2.id, v2.current_run_id, action="read")
    assert vr2["latest_review_revision"] == sha2
    with pytest.raises(ValueError, match="latest review revision"):
        peers.act(conn, v2.id, v2.current_run_id, action="verified", to="@coordinator", message="ok", seen=vr2["seen"], revision=sha1)
    ver = peers.act(conn, v2.id, v2.current_run_id, action="verified", to="@coordinator", message="checked sha2", seen=vr2["seen"], revision=sha2)
    assert ver["state"] == "verified" and ver["revision"] == sha2
    assert kb.get_task(conn, ids["@verifier"]).status == "scheduled"
    assert kb.get_task(conn, ids["@coordinator"]).status == "ready"

    # 5. Coordinator claims and completes normally; dispatcher tick retires idle peers safely.
    c1 = _claim(conn, ids["@coordinator"])
    assert kb.complete_task(conn, c1.id, result=f"Verified {sha2}", expected_run_id=c1.current_run_id)
    assert kb.get_task(conn, ids["@coordinator"]).status == "done"

    kbd.dispatch_once(conn, spawn_fn=lambda t, ws, *, board: 999999)
    assert kb.get_task(conn, ids["@builder"]).status == "archived"
    assert kb.get_task(conn, ids["@verifier"]).status == "archived"
    # Second monitor tick is a clean no-op.
    assert peers.monitor(conn) == {"escalated": [], "retired": [], "finalized": []}


def test_retirement_never_kills_running_peer_and_cleans_up_later(env_board):
    conn, project_id, _, _ = env_board
    ids = peers.create(conn, goal="Safe retire", project_id=project_id, members=_default_members())
    b1 = _claim(conn, ids["@builder"])
    # Operator/coordinator completes coordinator while builder is still running.
    assert kb.unblock_task(conn, ids["@coordinator"])
    c1 = _claim(conn, ids["@coordinator"])
    assert kb.complete_task(conn, c1.id, result="done early", expected_run_id=c1.current_run_id)

    m1 = peers.monitor(conn)
    assert ids["@verifier"] in m1["retired"]
    assert ids["@builder"] not in m1["retired"]
    assert kb.get_task(conn, ids["@builder"]).status == "running"

    # Once builder parks itself, next monitor tick retires it cleanly.
    assert kb.schedule_task(conn, b1.id, reason=peers.PEER_PARK_REASON, expected_run_id=b1.current_run_id)
    m2 = peers.monitor(conn)
    assert ids["@builder"] in m2["retired"]
    assert kb.get_task(conn, ids["@builder"]).status == "archived"


def test_hop_cap_overflow_escalates_once_and_prevents_coordinator_loops(env_board):
    conn, project_id, _, base_sha = env_board
    ids = peers.create(conn, goal="Bounded hops", project_id=project_id, members=_default_members(), max_hops=2)

    # Hop 1: builder -> verifier
    b1 = _claim(conn, ids["@builder"])
    s = peers.act(conn, b1.id, b1.current_run_id, action="read")["seen"]
    # Direct handoff to @coordinator is always forbidden.
    with pytest.raises(ValueError, match="verified or escalate"):
        peers.act(conn, b1.id, b1.current_run_id, action="handoff", to="@coordinator", message="skip", seen=s)
    peers.act(conn, b1.id, b1.current_run_id, action="handoff", to="@verifier", message="try 1", seen=s, revision=base_sha)

    # Hop 2: verifier -> builder
    v1 = _claim(conn, ids["@verifier"])
    s = peers.act(conn, v1.id, v1.current_run_id, action="read")["seen"]
    peers.act(conn, v1.id, v1.current_run_id, action="handoff", to="@builder", message="rework 1", seen=s)

    # Hop 3 (overflow): builder tries handoff -> escalates ONCE to coordinator, parks builder, does NOT wake verifier.
    b2 = _claim(conn, ids["@builder"])
    s = peers.act(conn, b2.id, b2.current_run_id, action="read")["seen"]
    ov = peers.act(conn, b2.id, b2.current_run_id, action="handoff", to="@verifier", message="try 2", seen=s, revision=base_sha)
    assert ov["escalated"] is True and ov["to"] == "@coordinator" and ov["reason"] == "max_hops_exceeded"
    assert kb.get_task(conn, ids["@builder"]).status == "scheduled"
    assert kb.get_task(conn, ids["@verifier"]).status == "scheduled"
    assert kb.get_task(conn, ids["@coordinator"]).status == "ready"

    # Coordinator cannot loop peers after hop limit overflow.
    c1 = _claim(conn, ids["@coordinator"])
    s = peers.act(conn, c1.id, c1.current_run_id, action="read")["seen"]
    with pytest.raises(ValueError, match="hop limit"):
        peers.act(conn, c1.id, c1.current_run_id, action="handoff", to="@builder", message="loop again", seen=s)


def test_watchdog_monitor_activity_single_escalation_and_park_isolation(env_board):
    conn, project_id, _, _ = env_board
    t0 = int(time.time())
    ids = peers.create(conn, goal="Watchdog test", project_id=project_id, members=_default_members(), idle_seconds=60)
    b1 = _claim(conn, ids["@builder"])

    # Before threshold -> no escalation.
    assert peers.monitor(conn, now=t0 + 30)["escalated"] == []
    assert kb.get_task(conn, ids["@coordinator"]).status == "scheduled"

    # Activity (heartbeat at t0 + 45) delays idle escalation -> no premature idle at t0 + 90.
    conn.execute("UPDATE task_runs SET last_heartbeat_at = ? WHERE id = ?", (t0 + 45, b1.current_run_id))
    assert peers.monitor(conn, now=t0 + 90)["escalated"] == []

    # Quiet past threshold (t0 + 45 + 65 = t0 + 110) -> single durable @monitor escalation.
    res = peers.monitor(conn, now=t0 + 110)
    assert res["escalated"] == [ids["@coordinator"]]
    assert kb.get_task(conn, ids["@coordinator"]).status == "ready"

    # Repeated ticks do NOT emit a second escalation.
    assert peers.monitor(conn, now=t0 + 250)["escalated"] == []
    events = conn.execute(
        "SELECT sender, kind FROM kanban_peer_events WHERE coordinator_id = ? AND kind = 'monitor'",
        (ids["@coordinator"],),
    ).fetchall()
    assert len(events) == 1 and events[0]["sender"] == "@monitor"

    # Never wake an unrelated human block or manual schedule.
    ids2 = peers.create(conn, goal="Human hold", project_id=project_id, members=_default_members(), idle_seconds=10)
    assert kb.unblock_task(conn, ids2["@coordinator"])
    assert kb.block_task(conn, ids2["@coordinator"], reason="human review hold")
    assert peers.monitor(conn, now=t0 + 500)["escalated"] == []
    assert kb.get_task(conn, ids2["@coordinator"]).status == "blocked"

    ids3 = peers.create(conn, goal="Manual schedule", project_id=project_id, members=_default_members(), idle_seconds=10)
    assert kb.unblock_task(conn, ids3["@coordinator"])
    assert kb.schedule_task(conn, ids3["@coordinator"], reason="wait for deploy", until=t0 + 9999)
    assert peers.monitor(conn, now=t0 + 500)["escalated"] == []
    assert kb.get_task(conn, ids3["@coordinator"]).status == "scheduled"


def test_hot_swap_and_dispatch_pin_enforcement(env_board):
    conn, project_id, _, _ = env_board
    ids = peers.create(conn, goal="Swap & pin", project_id=project_id, members=_default_members())

    # Operator can swap sleeping @verifier within disjoint google family.
    sw = peers.swap(conn, ids["@coordinator"], to="@verifier", provider="gemini", model="gemini-4-neon")
    assert sw["provider"] == "gemini" and sw["model"] == "gemini-4-neon" and sw["family"] == "google"
    assert kb.get_task(conn, ids["@verifier"]).provider_override == "gemini"
    assert kb.get_task(conn, ids["@verifier"]).model_override == "gemini-4-neon"

    # Operator cannot swap ready (non-sleeping) @builder.
    with pytest.raises(ValueError, match="sleeping"):
        peers.swap(conn, ids["@coordinator"], to="@builder", provider="openai-api", model="gpt-6.3-astra")

    # Reject same-family swap (verifier -> openai collides with builder).
    with pytest.raises(ValueError, match="disjoint"):
        peers.swap(conn, ids["@coordinator"], to="@verifier", provider="openai-api", model="gpt-5.4")

    # Reject alias / unknown swaps.
    for bad_prov, bad_mod in (
        ("codex", "gpt-6.3-astra"),
        ("google-vertex", "google/gemini-4-neon"),
        ("gemini", "gemini-latest"),
        ("openrouter", "openrouter/auto"),
        ("openai-api", "unversioned"),
        ("vertex", "gemini-4-neon"),
        ("", "gemini-4-neon"),
    ):
        with pytest.raises(ValueError):
            peers.swap(conn, ids["@coordinator"], to="@verifier", provider=bad_prov, model=bad_mod)

    # Coordinator can swap sleeping @builder after escalation.
    b1 = _claim(conn, ids["@builder"])
    s = peers.act(conn, b1.id, b1.current_run_id, action="read")["seen"]
    # Builder cannot call swap.
    with pytest.raises(ValueError, match="only @coordinator"):
        peers.act(conn, b1.id, b1.current_run_id, action="swap", to="@verifier", provider="vertex", model="google/gemini-4-neon")
    peers.act(conn, b1.id, b1.current_run_id, action="escalate", to="@coordinator", message="change route", seen=s)

    c1 = _claim(conn, ids["@coordinator"])
    csw = peers.act(conn, c1.id, c1.current_run_id, action="swap", to="@builder", provider="openai-api", model="gpt-6.3-astra")
    assert csw["family"] == "openai"
    assert kb.get_task(conn, ids["@builder"]).provider_override == "openai-api"

    # Dispatch pin enforcement: tampering DB to violate disjoint family blocks spawn before spawn_fn runs!
    s = peers.act(conn, c1.id, c1.current_run_id, action="read")["seen"]
    peers.act(conn, c1.id, c1.current_run_id, action="handoff", to="@builder", message="retry", seen=s)
    # Tamper verifier directly in DB to same family (openai-api) as builder.
    kb.set_model_override(conn, ids["@verifier"], "gpt-6.3-astra", "openai-api")
    spawned = []
    res = kbd.dispatch_once(conn, spawn_fn=lambda t, ws, *, board: (spawned.append(t.id) or 999999))
    assert ids["@builder"] not in spawned
    assert ids["@builder"] in res.auto_blocked
    assert kb.get_task(conn, ids["@builder"]).status == "blocked"

    # Tampering model_override to NULL (no fallback) also refuses dispatch!
    ids2 = peers.create(conn, goal="No fallback", project_id=project_id, members=_default_members())
    kb.set_model_override(conn, ids2["@builder"], None, None)
    spawned2 = []
    res2 = kbd.dispatch_once(conn, spawn_fn=lambda t, ws, *, board: (spawned2.append(t.id) or 999999))
    assert ids2["@builder"] not in spawned2
    assert ids2["@builder"] in res2.auto_blocked


def test_immutability_redaction_bounded_read_and_unrelated_park_protection(env_board):
    conn, project_id, _, _ = env_board
    ids = peers.create(conn, goal="Redaction & log", project_id=project_id, members=_default_members())
    b1 = _claim(conn, ids["@builder"])

    secret = "sk-proj-abc1234567890ABCDEFGHIJKLMNOPQRSTUVWX"
    peers.act(conn, b1.id, b1.current_run_id, action="note", message=f"leaked token {secret}")
    read = peers.act(conn, b1.id, b1.current_run_id, action="read")
    assert secret not in str(read["events"])

    # Immutable log: UPDATE and DELETE must abort via trigger.
    with pytest.raises(sqlite3.IntegrityError, match="immutable"):
        conn.execute("UPDATE kanban_peer_events SET body = 'tampered' WHERE seq = 1")
    with pytest.raises(sqlite3.IntegrityError, match="immutable"):
        conn.execute("DELETE FROM kanban_peer_events WHERE seq = 1")

    # Bounded read: > DEFAULT_READ_LIMIT events still returns capped tail with exact seen.
    for i in range(peers.DEFAULT_READ_LIMIT + 10):
        peers.act(conn, b1.id, b1.current_run_id, action="note", message=f"note {i}")
    capped = peers.act(conn, b1.id, b1.current_run_id, action="read")
    assert len(capped["events"]) == peers.DEFAULT_READ_LIMIT
    assert capped["events"][-1]["seq"] == capped["seen"]
    assert capped["seen"] == 1 + 1 + peers.DEFAULT_READ_LIMIT + 10

    # Handoff refuses to wake an unrelated human-blocked or manually-scheduled peer.
    assert kb.unblock_task(conn, ids["@verifier"])
    assert kb.block_task(conn, ids["@verifier"], reason="manual block")
    with pytest.raises(ValueError, match="peer-owned park"):
        peers.act(conn, b1.id, b1.current_run_id, action="handoff", to="@verifier", message="try", seen=capped["seen"], revision="a" * 40)
    assert kb.get_task(conn, ids["@builder"]).status == "running"
    assert kb.get_task(conn, ids["@verifier"]).status == "blocked"

    # Also refuses to wake a manually scheduled peer (non-peer reason / non-NULL until).
    assert kb.unblock_task(conn, ids["@verifier"])
    assert kb.schedule_task(conn, ids["@verifier"], reason="wait for maintenance", until=int(time.time()) + 3600)
    with pytest.raises(ValueError, match="peer-owned park"):
        peers.act(conn, b1.id, b1.current_run_id, action="handoff", to="@verifier", message="try2", seen=capped["seen"], revision="a" * 40)
    assert kb.get_task(conn, ids["@verifier"]).status == "scheduled"


def test_concurrency_parallel_notes_and_single_baton_handoff(env_board):
    conn, project_id, _, base_sha = env_board
    members = _default_members(
        extra_coders={
            "@coder-1": {
                "profile": "default",
                "provider": "openai-api",
                "model": "gpt-6.3-astra",
                "files": ["lib/extra.py"],
            }
        }
    )
    ids = peers.create(conn, goal="Concurrency", project_id=project_id, members=members)
    b1 = _claim(conn, ids["@builder"])
    # Manually unblock & claim coder-1 to simulate two concurrently running workers.
    assert kb.unblock_task(conn, ids["@coder-1"])
    c1 = _claim(conn, ids["@coder-1"])

    # Cannot hand off to a running peer (single baton).
    seen = peers.act(conn, b1.id, b1.current_run_id, action="read")["seen"]
    with pytest.raises(ValueError, match="running"):
        peers.act(conn, b1.id, b1.current_run_id, action="handoff", to="@coder-1", message="take over", seen=seen)

    # Concurrent note appends across separate SQLite connections serialize cleanly with monotonic seq.
    barrier = threading.Barrier(2)
    note_seqs: list[int] = []
    errors: list[Exception] = []

    def _note_worker(tid: str, run_id: int, label: str) -> None:
        try:
            with kbc.connect_closing() as tconn:
                barrier.wait(timeout=5)
                for i in range(5):
                    res = peers.act(tconn, tid, run_id, action="note", message=f"{label}-{i}")
                    note_seqs.append(res["seq"])
        except Exception as exc:
            errors.append(exc)

    t1 = threading.Thread(target=_note_worker, args=(b1.id, b1.current_run_id, "b"))
    t2 = threading.Thread(target=_note_worker, args=(c1.id, c1.current_run_id, "c"))
    t1.start(); t2.start(); t1.join(); t2.join()
    assert not errors
    assert len(note_seqs) == 10 and len(set(note_seqs)) == 10

    # Concurrent handoff race to @verifier with the same seen cursor: strictly ONE wins!
    shared_seen = peers.act(conn, b1.id, b1.current_run_id, action="read")["seen"]
    race_barrier = threading.Barrier(2)
    wins: list[str] = []
    losses: list[str] = []

    def _handoff_racer(role: str, tid: str, run_id: int) -> None:
        with kbc.connect_closing() as tconn:
            race_barrier.wait(timeout=5)
            try:
                peers.act(tconn, tid, run_id, action="handoff", to="@verifier", message=f"from {role}", seen=shared_seen, revision=base_sha)
                wins.append(role)
            except ValueError as exc:
                losses.append(str(exc))

    r1 = threading.Thread(target=_handoff_racer, args=("@builder", b1.id, b1.current_run_id))
    r2 = threading.Thread(target=_handoff_racer, args=("@coder-1", c1.id, c1.current_run_id))
    r1.start(); r2.start(); r1.join(); r2.join()
    assert len(wins) == 1 and len(losses) == 1
    assert kb.get_task(conn, ids["@verifier"]).status == "ready"


def test_negative_create_validations_and_atomic_rollback(env_board, tmp_path):
    conn, project_id, repo, _ = env_board
    before_count = conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0]

    # Non-git project rejected.
    non_git = tmp_path / "plain_dir"
    non_git.mkdir()
    with projects_db.connect_closing() as pdb:
        bad_proj = projects_db.create_project(pdb, name="NoGit", primary_path=str(non_git))
    with pytest.raises(ValueError, match="Git repository"):
        peers.create(conn, goal="x", project_id=bad_proj, members=_default_members())
    with pytest.raises(ValueError, match="unknown"):
        peers.create(conn, goal="x", project_id="proj_nonexistent", members=_default_members())

    # Invalid hop caps & idle_seconds.
    for bad_hops in (0, 13, -1, True):
        with pytest.raises(ValueError):
            peers.create(conn, goal="x", project_id=project_id, members=_default_members(), max_hops=bad_hops)
    for bad_idle in (0, -5, False):
        with pytest.raises(ValueError):
            peers.create(conn, goal="x", project_id=project_id, members=_default_members(), idle_seconds=bad_idle)

    # Missing role / unknown role / extra key.
    m = _default_members()
    del m["@verifier"]
    with pytest.raises(ValueError, match="mandatory"):
        peers.create(conn, goal="x", project_id=project_id, members=m)

    for bad_role in ("@reviewer", "@coder-0", "@coder-01", "builder"):
        m = _default_members(extra_coders={bad_role: {"profile": "default", "provider": "openai-api", "model": "gpt-6.3-astra", "files": ["a.py"]}})
        with pytest.raises(ValueError, match="invalid peer role"):
            peers.create(conn, goal="x", project_id=project_id, members=m)

    m = _default_members()
    m["@builder"]["task_id"] = "t_forged"
    with pytest.raises(ValueError, match="unexpected keys"):
        peers.create(conn, goal="x", project_id=project_id, members=m)

    # Manifest rules: readonly non-empty, writer empty, overlaps, traversal, glob, absolute, symlink escape.
    m = _default_members()
    m["@verifier"]["files"] = ["lib/other.py"]
    with pytest.raises(ValueError, match="empty files"):
        peers.create(conn, goal="x", project_id=project_id, members=m)

    m = _default_members()
    m["@builder"]["files"] = []
    with pytest.raises(ValueError, match="at least one"):
        peers.create(conn, goal="x", project_id=project_id, members=m)

    m = _default_members(extra_coders={"@coder-1": {"profile": "default", "provider": "openai-api", "model": "gpt-6.3-astra", "files": ["lib"]}})
    with pytest.raises(ValueError, match="disjoint"):
        peers.create(conn, goal="x", project_id=project_id, members=m)

    for bad_path in ("/etc/passwd", "../escape.py", "a/../b.py", "./lib/a.py", "lib/*.py", "lib\\a.py", ".", ""):
        m = _default_members()
        m["@builder"]["files"] = [bad_path]
        with pytest.raises(ValueError):
            peers.create(conn, goal="x", project_id=project_id, members=m)

    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    link = repo / "escape_link.txt"
    link.symlink_to(outside)
    m = _default_members()
    m["@builder"]["files"] = ["escape_link.txt"]
    with pytest.raises(ValueError, match="symlink"):
        peers.create(conn, goal="x", project_id=project_id, members=m)

    # Same family verifier vs writer rejected on create.
    m = _default_members()
    m["@verifier"]["provider"] = "openai-api"
    m["@verifier"]["model"] = "gpt-5.4"
    with pytest.raises(ValueError, match="disjoint"):
        peers.create(conn, goal="x", project_id=project_id, members=m)

    # Zero orphan tasks left behind by failed creates.
    assert conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == before_count


def test_watchdog_parks_unclaimed_owner_and_displaced_owner_yields(env_board):
    conn, project, _, _ = env_board
    for running in (False, True):
        ids = peers.create(conn, goal="Idle", project_id=project, members=_default_members(), idle_seconds=2)
        owner = _claim(conn, ids["@builder"]) if running else None
        result = peers.monitor(conn, now=int(time.time()) + 100)
        assert result["escalated"] == [ids["@coordinator"]]
        if owner:
            assert kb.get_task(conn, owner.id).status == "running"
            receipt = peers.act(conn, owner.id, owner.current_run_id, action="escalate",
                                message="late progress", seen=1)
            assert receipt["action"] == "yield"
        assert kb.get_task(conn, ids["@builder"]).status == "scheduled"
        assert kb.get_task(conn, ids["@coordinator"]).status == "ready"
        assert kb.get_task(conn, ids["@verifier"]).status == "scheduled"
        assert peers.monitor(conn, now=int(time.time()) + 200)["escalated"] == []


def test_concrete_pins_and_resolved_checkout_required(env_board):
    from hermes_cli import kanban_db_workspace as ws
    conn, project, repo, _ = env_board
    for provider, model in (("openai-codex", "gpt-9-not-a-real-model"), ("vertex", "google/gemini-0-unknown")):
        with pytest.raises(ValueError):
            peers.resolve_model_family(provider, model)
    ids = peers.create(conn, goal="isolation", project_id=project, members=_default_members())
    builder = _claim(conn, ids["@builder"])
    original = builder.write_scopes
    builder.write_scopes = ["another-owner.py"]
    with pytest.raises(ValueError, match="ownership drift"):
        peers.verify_dispatch_pin(conn, builder)
    builder.write_scopes = original
    path = Path(builder.workspace_path)
    path.mkdir(parents=True)
    with pytest.raises(ValueError, match="linked checkout"):
        peers.verify_checkout(conn, builder, path)
    path.rmdir()
    path = ws.resolve_workspace(builder)
    peers.verify_checkout(conn, builder, path)
    _git(path, "checkout", "-qb", "another-owner")
    with pytest.raises(ValueError, match="wrong branch"):
        peers.verify_checkout(conn, builder, path)


def test_real_dispatch_reuses_worktrees_and_wakes_only_addressed_peer(env_board):
    conn, project, repo, base = env_board
    ids = peers.create(conn, goal="two actual revisions", project_id=project, members=_default_members())
    paths = {}

    def step(role):
        launched = []
        def spawn(task, workspace, *, board):
            assert board is None
            launched.append((task, Path(workspace)))
            return 999999  # no model or worker process
        result = kbd.dispatch_once(conn, spawn_fn=spawn)
        assert [t.id for t, _ in launched] == [ids[role]], result
        task, path = launched[0]
        assert paths.setdefault(role, path) == path
        assert len(set(paths.values())) == len(paths)
        assert all(kb.get_task(conn, tid).status == "scheduled" for r, tid in ids.items() if r != role)
        def call(action, **kwargs):
            return peers.act(conn, task.id, task.current_run_id, action=action, **kwargs)
        return path, call

    for n in (1, 2):
        builder, post = step("@builder")
        revision = _commit_file(builder, "lib/engine.py", f"value = {n}\n", f"v{n}")
        post("handoff", seen=post("read")["seen"], to="@verifier", message="review", revision=revision)
        verifier, post = step("@verifier")
        brief = post("read")
        _git(verifier, "checkout", "--detach", brief["latest_review_revision"])
        assert (verifier / "lib/engine.py").read_text() == f"value = {n}\n"
        if n == 1:
            post("handoff", seen=brief["seen"], to="@builder", message="lib/engine.py:1 expected 2")
        else:
            post("verified", seen=brief["seen"], message="tested 2", revision=revision)
    _, post = step("@coordinator")
    assert post("read")["state"] == "verified"
    assert _git(repo, "rev-parse", "HEAD") == base


def test_gated_target_rolls_back_log_and_sender_park(env_board):
    conn, project, _, sha = env_board
    ids = peers.create(conn, goal="atomic", project_id=project, members=_default_members())
    owner = _claim(conn, ids["@builder"])
    gate = kb.create_task(conn, title="external gate", assignee="default")
    kb.link_tasks(conn, gate, ids["@verifier"])
    before = peers.act(conn, owner.id, owner.current_run_id, action="read")
    with pytest.raises(ValueError, match="gated|peer-owned park"):
        peers.act(conn, owner.id, owner.current_run_id, action="handoff", to="@verifier",
                  message="test gate", seen=before["seen"], revision=sha)
    assert peers.act(conn, owner.id, owner.current_run_id, action="read") == before
