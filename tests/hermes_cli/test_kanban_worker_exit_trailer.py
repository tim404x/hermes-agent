"""A dead Kanban worker is booked the same way whichever process notices it.

``_recent_worker_exits`` is filled by ``os.waitpid`` and so only knows children of
the process running the sweep; a per-tick ``hermes kanban dispatch`` process finds it
empty. The worker's own exit trailer in its log is the durable witness the sweep reads
instead, and a tripped protocol-violation budget must hold the card until an operator
unblocks it.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli.quiet_single_query import KANBAN_WORKER_EXIT_TRAILER, exit_single_query


@pytest.fixture
def kanban_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: False)
    kbd._recent_worker_exits.clear()
    kb.init_db()
    return home


def _dead_worker_with_log(conn, tid: str, pid: int, rc: int) -> None:
    """Claim ``tid`` for a worker that already exited ``rc`` and wrote its log — never reaped here."""
    host = kb._claimer_id().split(":", 1)[0]
    kb.claim_task(conn, tid, claimer=f"{host}:w{pid}")
    conn.execute(
        "UPDATE tasks SET worker_pid=?, worker_started_at=NULL, started_at=? WHERE id=?",
        (pid, int(time.time()) - 120, tid),
    )
    conn.commit()
    log = kb.worker_log_path(tid)
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"the model said something\n\nResume this session with:\n  hermes --resume x\n\n{KANBAN_WORKER_EXIT_TRAILER}{rc}\n")


@pytest.mark.parametrize(
    "rc, event, failure_counted",
    [(0, "protocol_violation", False), (kb.KANBAN_RATE_LIMIT_EXIT_CODE, "rate_limited", False)],
)
def test_fresh_process_sweep_books_the_logged_exit_code(kanban_home, rc, event, failure_counted):
    """Empty reap registry + exit trailer in the log: a clean exit is the protocol violation
    (marker, streak, no unified-budget hit) and a 75 is a rate-limit requeue — not a bare
    ``pid N not alive`` crash that counts a failure."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="t", assignee="a")
        _dead_worker_with_log(conn, tid, 70001, rc)

        kbd.detect_crashed_workers(conn)

        ev = conn.execute(
            "SELECT kind FROM task_events WHERE task_id=? ORDER BY id DESC LIMIT 1", (tid,)).fetchone()
        run = conn.execute(
            "SELECT outcome, error, metadata FROM task_runs WHERE task_id=? ORDER BY id DESC LIMIT 1",
            (tid,)).fetchone()
        task = kb.get_task(conn, tid)
        assert ev["kind"] == event
        assert "not alive" not in (run["error"] or "")
        assert task.status == "ready"
        assert task.consecutive_failures == (1 if failure_counted else 0)
        # The decoded rc lands in the run row so quota (75) vs crash stays tellable after
        # the fact even though the worker_output tail is trimmed (#113611).
        assert kb._json_dict(run["metadata"]).get("exit_code") == rc
        if rc == 0:
            assert kb._json_dict(run["metadata"]).get("protocol_violation") is True
            assert kbd._protocol_violation_streak(conn, tid) == 1
            assert KANBAN_WORKER_EXIT_TRAILER not in (run["error"] or "")
        else:
            assert run["outcome"] == "rate_limited"


def test_violation_budget_trip_holds_until_operator_unblock(kanban_home):
    """The third consecutive clean exit trips the violation budget and ``recompute_ready``
    must not promote the card back the same tick (``consecutive_failures`` is still below
    ``failure_limit``); ``unblock_task`` lifts the hold."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="loop", assignee="a")
        for i in range(kbd._PROTOCOL_VIOLATION_FAILURE_LIMIT):
            _dead_worker_with_log(conn, tid, 71000 + i, 0)
            kbd.detect_crashed_workers(conn)
            kb.recompute_ready(conn, failure_limit=10)
        task = kb.get_task(conn, tid)
        assert task.status == "blocked"
        assert task.consecutive_failures < 10

        kb.unblock_task(conn, tid)
        assert kb.get_task(conn, tid).status == "ready"
        kb.recompute_ready(conn, failure_limit=10)
        assert kb.get_task(conn, tid).status == "ready"


def test_plain_budget_trip_still_auto_recovers(kanban_home):
    """A unified-budget trip carries no ``sticky`` marker, so the two recovery paths on main
    survive: raising the dispatcher ``failure_limit`` past the counter promotes the card, and
    ``assign_task`` to a fresh profile (counter reset by design) promotes it too."""
    with kbc.connect() as conn:
        tids = [kb.create_task(conn, title=t, assignee="a") for t in ("raise-limit", "reassign")]
        for tid in tids:
            for i in range(2):
                kbd._record_task_failure(
                    conn, tid, error=f"boom{i}", outcome="crashed", failure_limit=2,
                    release_claim=False, end_run=False,
                )
            assert kb.get_task(conn, tid).status == "blocked"
        assert kb.recompute_ready(conn, failure_limit=2) == 0

        assert kb.recompute_ready(conn, failure_limit=5) == 2
        assert kb.get_task(conn, tids[0]).status == "ready"

        for i in range(2):
            kbd._record_task_failure(
                conn, tids[1], error=f"again{i}", outcome="crashed", failure_limit=2,
                release_claim=False, end_run=False,
            )
        assert kb.get_task(conn, tids[1]).status == "blocked"
        kb.assign_task(conn, tids[1], "other-profile")
        assert kb.recompute_ready(conn, failure_limit=2) == 1
        assert kb.get_task(conn, tids[1]).status == "ready"


def test_exit_single_query_writes_trailer_only_for_kanban_workers(monkeypatch, capsys):
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    with pytest.raises(SystemExit) as exc:
        exit_single_query(1)
    assert exc.value.code == 1
    assert KANBAN_WORKER_EXIT_TRAILER not in capsys.readouterr().err

    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_1")
    with pytest.raises(SystemExit) as exc:
        exit_single_query(kb.KANBAN_RATE_LIMIT_EXIT_CODE)
    assert exc.value.code == kb.KANBAN_RATE_LIMIT_EXIT_CODE
    assert f"{KANBAN_WORKER_EXIT_TRAILER}{kb.KANBAN_RATE_LIMIT_EXIT_CODE}" in capsys.readouterr().err


def test_worker_final_output_slices_to_current_attempt_no_prior_traceback_bleed(kanban_home):
    """14 Dec 2026 (t_c0ebcebc): attempt 1 died with an ImportError traceback and trailer; attempt 2
    wrote only its Session line and exit trailer. _worker_final_output must report ONLY attempt 2's
    output, never bleeding attempt 1's stale traceback into attempt 2's crash diagnostic."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="retry-bleed", assignee="a")
        log = kb.worker_log_path(tid)
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(
            "Session: local-attempt1\n"
            "Traceback (most recent call last):\n"
            "  File \"/home/hermes/.hermes/hermes-agent/gateway/status.py\", line 29, in <module>\n"
            "ImportError: cannot import name 'profile_layout_name' from 'hermes_constants'\n"
            f"\n{KANBAN_WORKER_EXIT_TRAILER}1\n"
            "Session: local-attempt2\n"
            f"\n{KANBAN_WORKER_EXIT_TRAILER}1\n",
            encoding="utf-8",
        )
        out = kbd._worker_final_output(tid)
        assert out == "Session: local-attempt2"
        assert "profile_layout_name" not in out
        assert "local-attempt1" not in out

        # Attempt 3 wrote partial output and was SIGKILLed before writing its trailer.
        with open(log, "a", encoding="utf-8") as fh:
            fh.write("Session: local-attempt3\nrunning step 2\n")
        out_killed_with_output = kbd._worker_final_output(tid, signaled=True)
        assert out_killed_with_output == "Session: local-attempt3 running step 2"
        assert "local-attempt2" not in out_killed_with_output

        # Attempt 4 died via SIGKILL before writing a single byte after attempt 2's trailer.
        log.write_text(
            "ImportError: stale attempt 1 error\n"
            f"\n{KANBAN_WORKER_EXIT_TRAILER}1\n",
            encoding="utf-8",
        )
        assert kbd._worker_final_output(tid, signaled=True) == ""
        assert kbd._current_attempt_output(tid, signaled=True) == ""
        # Non-signaled attempt 1 that DID write the trailer still reports its own output.
        assert kbd._worker_final_output(tid, signaled=False) == "ImportError: stale attempt 1 error"


def test_spawn_log_boundary_excludes_post_finally_traceback_and_silent_killed_retry(kanban_home):
    """Exact 14 Dec 2026 (t_c0ebcebc) reproduction: kanban_worker_client prints
    [kanban-worker-exit] rc=1 in finally BEFORE Python prints an uncaught ImportError traceback.
    With the spawn (log_ino, log_offset) boundary recorded on the spawned event:
      1. Attempt 2's worker_output excludes Attempt 1's post-finally ImportError completely.
      2. A silent killed retry (0 bytes written, empty reap registry) inherits NEITHER the prior
         attempt's exit code NOR its output."""
    import os
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="post-finally-bleed", assignee="a")
        log = kb.worker_log_path(tid)
        log.parent.mkdir(parents=True, exist_ok=True)
        # Attempt 1 emitted trailer in finally, THEN Python printed uncaught ImportError.
        log.write_text(
            "Session: local-attempt1\n"
            f"\n{KANBAN_WORKER_EXIT_TRAILER}1\n"
            "Traceback (most recent call last):\n"
            "  File \"/home/hermes/.hermes/hermes-agent/gateway/status.py\", line 29, in <module>\n"
            "ImportError: cannot import name 'profile_layout_name' from 'hermes_constants'\n",
            encoding="utf-8",
        )
        # Record Attempt 2's exact spawn boundary before Attempt 2 writes anything.
        with open(log, "ab") as fh:
            boundary_meta = kbd._capture_log_start_boundary(fh)
        host = kb._claimer_id().split(":", 1)[0]
        kb.claim_task(conn, tid, claimer=f"{host}:w72002")
        run_id = kb._current_run_id(conn, tid)
        kbd._set_worker_pid(conn, tid, 72002, run_id=run_id, claim_lock=f"{host}:w72002",
                            spawn_metadata=boundary_meta)
        conn.execute("UPDATE tasks SET started_at=? WHERE id=?", (int(time.time()) - 120, tid))
        conn.commit()
        # Attempt 2 writes only its Session line and exit trailer.
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(f"Session: local-attempt2\n\n{KANBAN_WORKER_EXIT_TRAILER}1\n")

        kbd.detect_crashed_workers(conn)
        run2 = conn.execute("SELECT outcome, error, metadata FROM task_runs WHERE id=?", (run_id,)).fetchone()
        meta2 = kb._json_dict(run2["metadata"])
        assert meta2.get("worker_output") == "Session: local-attempt2"
        assert "profile_layout_name" not in (run2["error"] or "")
        assert "local-attempt1" not in (run2["error"] or "")

        # Attempt 3: silent kill (0 bytes written after Attempt 2's rc=0 trailer, empty reap registry).
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(f"prior clean exit\n{KANBAN_WORKER_EXIT_TRAILER}0\n")
        with open(log, "ab") as fh:
            boundary3 = kbd._capture_log_start_boundary(fh)
        kb.unblock_task(conn, tid)
        kb.claim_task(conn, tid, claimer=f"{host}:w72003")
        run3_id = kb._current_run_id(conn, tid)
        kbd._set_worker_pid(conn, tid, 72003, run_id=run3_id, claim_lock=f"{host}:w72003",
                            spawn_metadata=boundary3)
        conn.execute("UPDATE tasks SET started_at=? WHERE id=?", (int(time.time()) - 120, tid))
        conn.commit()
        # Attempt 3 writes 0 bytes and dies!
        kbd.detect_crashed_workers(conn)
        run3 = conn.execute("SELECT outcome, error, metadata FROM task_runs WHERE id=?", (run3_id,)).fetchone()
        meta3 = kb._json_dict(run3["metadata"])
        assert "protocol_violation" not in meta3
        assert meta3.get("exit_code") is None
        assert "not alive" in (run3["error"] or "")
        assert "worker_output" not in meta3
        assert "prior clean exit" not in (run3["error"] or "")

        # Rotation handling: if inode changes after spawn, read from offset 0 of new file.
        old_ino = os.stat(log).st_ino
        log.unlink()
        log.write_text(f"fresh rotated log\n{KANBAN_WORKER_EXIT_TRAILER}1\n", encoding="utf-8")
        new_ino = os.stat(log).st_ino
        if new_ino != old_ino:
            assert kbd._worker_final_output(tid, log_boundary=(old_ino, 999999)) == "fresh rotated log"
