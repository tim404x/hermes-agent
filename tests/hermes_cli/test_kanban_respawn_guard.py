"""The respawn guard's ``blocker_auth`` evidence (``hermes_cli.kanban_db_respawn_guard``).

A quota/auth ``tasks.last_failure_error`` stamp left by an older run must not park a card a newer
run superseded (#119070; live write-up shimpeiws/hermes-setup#545), and clearing the stamp stays
the operator's retry. Cooldown order, the ``crashed`` exclusion and the curated pattern live in
``test_kanban_db.py``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _seed_ended_run(conn, tid, *, outcome, error=None, ended_at=5_000_000):
    """Claim ``tid`` and close its run with ``outcome``/``error``; the caller
    then resets the task row."""
    kb.claim_task(conn, tid)
    run_id = kb.get_task(conn, tid).current_run_id
    conn.execute(
        "UPDATE task_runs SET outcome=?, status='failed', ended_at=?, error=? WHERE id=?",
        (outcome, ended_at, error, run_id),
    )


def test_respawn_guard_ignores_stale_stamp_after_later_run(kanban_home):
    """A quota/auth ``last_failure_error`` left by an OLDER failure must not
    park the card once a later run ended without that diagnosis.

    The stamp is written only on failures and cleared only on success, an
    unblock, a manual reclaim, ``assign_task`` to another profile or a board transfer, so a run that ends
    ``blocked`` (observation timeout) or ``review_requested`` leaves the stale
    quota string behind.
    Judging the stamp instead of the latest run's own ``error`` parked ready
    cards forever — observed live in shimpeiws/hermes-setup#545 and the same
    wedge as upstream #119070 in the review lane.
    """
    with kbc.connect() as conn:
        stale_stamp = "pid 1 exited rate-limited (quota wall) — requeued"

        # Latest run ended ``blocked`` with no error text: the quota stamp is
        # stale and the card must be allowed to respawn.
        timed_out = kb.create_task(conn, title="timed out", assignee="a")
        _seed_ended_run(conn, timed_out, outcome="blocked")
        conn.execute(
            "UPDATE tasks SET status='ready', current_run_id=NULL, "
            "claim_lock=NULL, claim_expires=NULL, worker_pid=NULL, "
            "last_failure_error=? WHERE id=?",
            (stale_stamp, timed_out),
        )

        # Same stale stamp on the review lane after a ``review_requested``
        # run — the #119070 wedge.
        handed_off = kb.create_task(conn, title="handed off", assignee="a")
        _seed_ended_run(conn, handed_off, outcome="review_requested")
        conn.execute(
            "UPDATE tasks SET status='review', current_run_id=NULL, "
            "claim_lock=NULL, claim_expires=NULL, worker_pid=NULL, "
            "last_failure_error=? WHERE id=?",
            (stale_stamp, handed_off),
        )

        conn.commit()

        assert kbd.check_respawn_guard(conn, timed_out) is None
        assert kbd.check_respawn_guard(conn, handed_off, lane="review") is None


def test_respawn_guard_cleared_stamp_lets_operator_retry(kanban_home):
    """``unblock_task`` NULLs ``last_failure_error`` — the operator's "retry".

    A card blocked by a quota/auth ``gave_up`` run must respawn after a real
    unblock even though the run's recorded ``error`` still matches the blocker
    pattern: otherwise the cleared stamp buys nothing and the card re-parks on
    the next tick with no CLI escape left.
    """
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="auth gave up", assignee="a")
        _seed_ended_run(
            conn, tid, outcome="gave_up", error="provider authentication failed",
        )
        conn.execute(
            "UPDATE tasks SET status='blocked', current_run_id=NULL, "
            "claim_lock=NULL, claim_expires=NULL, worker_pid=NULL, "
            "consecutive_failures=2, last_failure_error=? WHERE id=?",
            ("provider authentication failed", tid),
        )
        conn.commit()

        # Guarded while still blocked-fresh: fresh auth evidence, stamp set.
        assert kbd.check_respawn_guard(conn, tid) == "blocker_auth"

        assert kb.unblock_task(conn, tid)
        assert kb.get_task(conn, tid).status == "ready"
        assert kbd.check_respawn_guard(conn, tid) is None


def test_operator_revives_lift_active_pr_guard_including_same_second_reason(kanban_home):
    """Explicit operator revives (untriage, specify_triage, unblock, reopen) must
    lift ``active_pr`` — even when the revive's own comment or a prior PR comment
    shares the same integer second — while a NEW PR comment posted strictly after
    the revive re-arms ``active_pr``."""
    pr_url = "https://github.com/Hub-xyz/hubworld/pull/501"
    with kbc.connect() as conn:
        # 1. untriage_task (exact t_3bcf285a failure mode!) including same-second PR URL in reason
        t_untriage = kb.create_task(conn, title="triaged with pr", assignee="kepler")
        kb.add_comment(conn, t_untriage, author="kepler", body=f"Opened {pr_url}")
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status='triage' WHERE id=?", (t_untriage,))
        assert kbd.check_respawn_guard(conn, t_untriage) == "active_pr"
        assert kb.untriage_task(conn, t_untriage, reason=f"resume soak on {pr_url}")
        assert kb.get_task(conn, t_untriage).status == "ready"
        assert kbd.check_respawn_guard(conn, t_untriage) is None

        # A newer worker PR comment strictly after untriage re-arms active_pr.
        with kb.write_txn(conn):
            conn.execute(
                "INSERT INTO task_comments (task_id, author, body, created_at, kind) "
                "VALUES (?, 'kepler', ?, ?, 'note')",
                (t_untriage, f"Opened follow-up {pr_url}", int(__import__("time").time()) + 5),
            )
        assert kbd.check_respawn_guard(conn, t_untriage) == "active_pr"

        # 2. specify_triage_task
        t_spec = kb.create_task(conn, title="specify with pr", assignee="kepler", triage=True)
        kb.add_comment(conn, t_spec, author="kepler", body=f"Opened {pr_url}")
        assert kbd.check_respawn_guard(conn, t_spec) == "active_pr"
        assert kb.specify_triage_task(conn, t_spec, body="Updated spec")
        assert kb.get_task(conn, t_spec).status == "ready"
        assert kbd.check_respawn_guard(conn, t_spec) is None

        # 3. unblock_task
        t_unblock = kb.create_task(conn, title="blocked with pr", assignee="kepler")
        kb.add_comment(conn, t_unblock, author="kepler", body=f"Opened {pr_url}")
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status='blocked' WHERE id=?", (t_unblock,))
        assert kbd.check_respawn_guard(conn, t_unblock) == "active_pr"
        assert kb.unblock_task(conn, t_unblock)
        assert kb.get_task(conn, t_unblock).status == "ready"
        assert kbd.check_respawn_guard(conn, t_unblock) is None

        # 4. reopen_task
        t_reopen = kb.create_task(conn, title="done with pr", assignee="kepler")
        kb.claim_task(conn, t_reopen)
        kb.add_comment(conn, t_reopen, author="kepler", body=f"Opened {pr_url}")
        assert kb.complete_task(conn, t_reopen, summary="merged", force=True)
        assert kb.reopen_task(conn, t_reopen)
        assert kb.get_task(conn, t_reopen).status == "ready"
        assert kbd.check_respawn_guard(conn, t_reopen) is None


def test_steer_comment_referencing_pr_url_does_not_arm_active_pr_guard(kanban_home):
    """Operator steer comments referencing an existing PR URL to merge/build on
    are instructions, not a prior worker opening a duplicate PR."""
    pr_url = "https://github.com/Hub-xyz/hubworld/pull/501"
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="steered with pr", assignee="kepler")
        kb.add_comment(
            conn, tid, author="neo", body=f"Merge {pr_url} and run soak.", kind="steer",
        )
        assert kbd.check_respawn_guard(conn, tid) is None


def test_untriage_and_specify_clear_blocker_auth_failure_state_and_recent_success(kanban_home):
    """``untriage_task`` and ``specify_triage_task`` must reset failure counters,
    clear ``last_failure_error`` (lifting ``blocker_auth``), and lift ``recent_success``."""
    with kbc.connect() as conn:
        # 1. untriage clears blocker_auth + consecutive_failures
        t_auth = kb.create_task(conn, title="triaged auth fail", assignee="kepler")
        _seed_ended_run(conn, t_auth, outcome="gave_up", error="provider authentication failed")
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET status='triage', current_run_id=NULL, claim_lock=NULL, "
                "claim_expires=NULL, worker_pid=NULL, consecutive_failures=3, "
                "last_failure_error='provider authentication failed' WHERE id=?",
                (t_auth,),
            )
        assert kbd.check_respawn_guard(conn, t_auth) == "blocker_auth"
        assert kb.untriage_task(conn, t_auth, reason="creds fixed")
        refreshed = kb.get_task(conn, t_auth)
        assert refreshed.status == "ready"
        assert refreshed.consecutive_failures == 0
        assert refreshed.last_failure_error is None
        assert kbd.check_respawn_guard(conn, t_auth) is None

        # 2. specify_triage clears blocker_auth + consecutive_failures
        t_spec = kb.create_task(conn, title="specify auth fail", assignee="kepler")
        _seed_ended_run(conn, t_spec, outcome="gave_up", error="provider authentication failed")
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET status='triage', current_run_id=NULL, claim_lock=NULL, "
                "claim_expires=NULL, worker_pid=NULL, consecutive_failures=2, "
                "last_failure_error='provider authentication failed' WHERE id=?",
                (t_spec,),
            )
        assert kb.specify_triage_task(conn, t_spec, body="clarified")
        refreshed_spec = kb.get_task(conn, t_spec)
        assert refreshed_spec.consecutive_failures == 0
        assert refreshed_spec.last_failure_error is None
        assert kbd.check_respawn_guard(conn, t_spec) is None

        # 3. untriage lifts recent_success
        t_succ = kb.create_task(conn, title="triaged after success", assignee="kepler")
        kb.claim_task(conn, t_succ)
        assert kb.complete_task(conn, t_succ, summary="done", force=True)
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status='triage' WHERE id=?", (t_succ,))
        assert kbd.check_respawn_guard(conn, t_succ) == "recent_success"
        assert kb.untriage_task(conn, t_succ, reason="re-run")
        assert kbd.check_respawn_guard(conn, t_succ) is None


def test_respawn_guarded_events_are_deduplicated_across_ticks(kanban_home, monkeypatch):
    """Repeated dispatcher ticks against the same guarded card must not flood
    ``task_events`` with duplicate consecutive ``respawn_guarded`` rows."""
    import hermes_cli.config as cfgmod
    import hermes_cli.profiles as profmod

    monkeypatch.setattr(profmod, "profile_exists", lambda name: True)
    monkeypatch.setattr(cfgmod, "load_config", lambda *a, **k: {})

    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="pr guarded", assignee="kepler")
        kb.add_comment(
            conn, tid, author="kepler",
            body="Opened https://github.com/Hub-xyz/hubworld/pull/999",
        )
        res1 = kbd.dispatch_once(conn, dry_run=False)
        res2 = kbd.dispatch_once(conn, dry_run=False)
        assert dict(res1.respawn_guarded).get(tid) == "active_pr"
        assert dict(res2.respawn_guarded).get(tid) == "active_pr"
        guarded_evs = [e for e in kb.list_events(conn, tid) if e.kind == "respawn_guarded"]
        assert len(guarded_evs) == 1


def test_critic_systemic_guards_watermark_auto_schedule_promote_override_cooldown_and_legacy_schema(
    kanban_home,
):
    """Regression coverage for every systemic failure mode surfaced by pre-commit audit."""
    pr_url = "https://github.com/Hub-xyz/hubworld/pull/777"
    with kbc.connect() as conn:
        # 1. Same-second NEW worker PR comment after untriage STILL re-arms active_pr (watermark!).
        t_same = kb.create_task(conn, title="same sec new pr", assignee="kepler")
        kb.add_comment(conn, t_same, author="kepler", body=f"Old {pr_url}")
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status='triage' WHERE id=?", (t_same,))
        assert kb.untriage_task(conn, t_same, reason=f"retry {pr_url}")
        assert kbd.check_respawn_guard(conn, t_same) is None
        kb.add_comment(conn, t_same, author="kepler", body=f"New PR {pr_url}")
        assert kbd.check_respawn_guard(conn, t_same) == "active_pr"

        # 2. Automatic scheduled_until release does NOT bypass active_pr (worker cannot self-override).
        t_sched = kb.create_task(conn, title="auto sched with pr", assignee="kepler")
        kb.add_comment(conn, t_sched, author="kepler", body=f"Opened {pr_url}")
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status='scheduled', scheduled_until=1 WHERE id=?", (t_sched,))
        released = kb.release_due_scheduled(conn, now=int(__import__("time").time()))
        assert t_sched in released
        assert kbd.check_respawn_guard(conn, t_sched) == "active_pr"

        # 3. Manual promote_task lifts active_pr, recent_success, and blocker_auth.
        t_prom = kb.create_task(conn, title="manual promote", assignee="kepler")
        _seed_ended_run(conn, t_prom, outcome="gave_up", error="provider authentication failed")
        kb.add_comment(conn, t_prom, author="kepler", body=f"Opened {pr_url}")
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET status='blocked', current_run_id=NULL, claim_lock='stale', "
                "consecutive_failures=3, last_failure_error='provider authentication failed' WHERE id=?",
                (t_prom,),
            )
        ok, err = kb.promote_task(conn, t_prom, actor="neo", reason="force run")
        assert (ok, err) == (True, None)
        ref_prom = kb.get_task(conn, t_prom)
        assert ref_prom.consecutive_failures == 0
        assert ref_prom.last_failure_error is None
        assert ref_prom.claim_lock is None
        assert kbd.check_respawn_guard(conn, t_prom) is None

        # 4. set_model_override clears last_failure_error (lifts blocker_auth when switching provider).
        t_mod = kb.create_task(conn, title="switch provider", assignee="kepler")
        _seed_ended_run(conn, t_mod, outcome="spawn_failed", error="provider authentication failed")
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET status='ready', current_run_id=NULL, claim_lock=NULL, "
                "last_failure_error='provider authentication failed' WHERE id=?",
                (t_mod,),
            )
        assert kbd.check_respawn_guard(conn, t_mod) == "blocker_auth"
        assert kb.set_model_override(conn, t_mod, "gpt-6.3-astra", "openai")
        assert kbd.check_respawn_guard(conn, t_mod) is None

        # 5. Elapsed rate_limit_cooldown skips blocker_auth ONLY, NOT active_pr.
        t_rl = kb.create_task(conn, title="rl then pr", assignee="kepler")
        _seed_ended_run(conn, t_rl, outcome="rate_limited", error="429 rate limit", ended_at=1000)
        kb.add_comment(conn, t_rl, author="kepler", body=f"Opened {pr_url}")
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET status='ready', current_run_id=NULL, claim_lock=NULL, "
                "last_failure_error='429 rate limit' WHERE id=?",
                (t_rl,),
            )
        assert kbd.check_respawn_guard(conn, t_rl) == "active_pr"

        # 6. specify_triage_task resets block_recurrences/block_kind and clears stale claim_lock.
        t_blk = kb.create_task(conn, title="triaged block loop", assignee="kepler")
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET status='triage', block_kind='needs_input', "
                "block_recurrences=2, claim_lock='orphan-lock' WHERE id=?",
                (t_blk,),
            )
        assert kb.specify_triage_task(conn, t_blk, body="resolved loop")
        ref_blk = kb.get_task(conn, t_blk)
        assert ref_blk.block_recurrences == 0
        assert ref_blk.block_kind is None
        assert ref_blk.claim_lock is None

        # 7. reopen_review_task clears stale reviewer auth error without resetting consecutive_failures.
        t_rev = kb.create_task(conn, title="review auth err", assignee="kepler")
        c = kb.claim_task(conn, t_rev)
        assert kb.request_review(conn, t_rev, summary="ready", reviewer="rev", expected_run_id=c.current_run_id)
        _seed_ended_run(conn, t_rev, outcome="spawn_failed", error="provider authentication failed")
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET status='review', current_run_id=NULL, claim_lock=NULL, "
                "consecutive_failures=1, last_failure_error='provider authentication failed' WHERE id=?",
                (t_rev,),
            )
        assert kb.reopen_review_task(conn, t_rev)
        ref_rev = kb.get_task(conn, t_rev)
        assert ref_rev.consecutive_failures == 1
        assert ref_rev.last_failure_error is None
        assert kbd.check_respawn_guard(conn, t_rev) is None


def test_respawn_guard_handles_legacy_task_comments_without_kind_column(kanban_home):
    """Read-only or unmigrated DBs lacking ``task_comments.kind`` must not crash."""
    pr_url = "https://github.com/Hub-xyz/hubworld/pull/888"
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="legacy schema", assignee="kepler")
        with kb.write_txn(conn):
            conn.execute("DROP TABLE task_comments")
            conn.execute(
                "CREATE TABLE task_comments ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, task_id TEXT NOT NULL, "
                "author TEXT NOT NULL, body TEXT NOT NULL, created_at INTEGER NOT NULL)"
            )
            conn.execute(
                "INSERT INTO task_comments (task_id, author, body, created_at) VALUES (?, 'kepler', ?, ?)",
                (tid, f"Opened {pr_url}", int(__import__("time").time())),
            )
        assert kbd.check_respawn_guard(conn, tid) == "active_pr"
