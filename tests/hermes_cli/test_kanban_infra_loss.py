"""A worker the HOST lost (owner stall / restart) must not spend the card's failure budget.

25 Nov 2026: one gateway owner-loop stall killed 8 managed workers in two sweeps
("Kanban owner refused: Kanban execution unknown", ``worker_lost`` reason
``managed_worker_failed``); the systemic same-error breaker parked 6 of them at
failure_limit=1 after that single host event.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: False)
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    return home


def _start_and_lose(conn, tid, host, n, *, reason="managed_worker_failed", code=1, review=False):
    """Claim a fresh run on this host, bind a dead pid, record the owner's ``worker_lost``."""
    claim = kb.claim_review_task if review else kb.claim_task
    claimed = claim(conn, tid, claimer=f"{host}:w{n}")
    pid = 72000 + n * 10 + abs(hash(tid)) % 7
    conn.execute("UPDATE tasks SET worker_pid=? WHERE id=?", (pid, tid))
    if reason:
        kb._append_event(conn, tid, "worker_lost", {"reason": reason}, run_id=claimed.current_run_id)
    conn.commit()
    kbd._record_worker_exit(pid, code << 8)
    return pid


def _gave_up(conn, tid):
    return conn.execute(
        "SELECT COUNT(*) FROM task_events WHERE task_id=? AND kind='gave_up'", (tid,)
    ).fetchone()[0]


def test_mass_managed_worker_loss_requeues_every_card_without_spending_failures(kanban_home):
    """6 simultaneous host losses in ONE sweep: all back to ready, 0 failures, no gave_up,
    no ``crashed`` wake event (one ``infra_requeued`` each instead)."""
    with kbc.connect() as conn:
        host = kb._claimer_id().split(":", 1)[0]
        tids = [kb.create_task(conn, title=f"lane {i}", assignee="kepler") for i in range(6)]
        for i, tid in enumerate(tids):
            _start_and_lose(conn, tid, host, i)

        kbd.detect_crashed_workers(conn)
        assert getattr(kbd.detect_crashed_workers, "_last_auto_blocked", []) == []
        for tid in tids:
            task = kb.get_task(conn, tid)
            assert task.status == "ready", (tid, task.status)
            assert task.consecutive_failures == 0
            assert _gave_up(conn, tid) == 0
            kinds = [r[0] for r in conn.execute(
                "SELECT kind FROM task_events WHERE task_id=?", (tid,)).fetchall()]
            assert kbd.INFRA_REQUEUED_EVENT in kinds and "crashed" not in kinds
            meta = json.loads(conn.execute(
                "SELECT metadata FROM task_runs WHERE task_id=? ORDER BY id DESC LIMIT 1", (tid,)
            ).fetchone()[0])
            assert meta["infra_loss"] is True and meta["infra_losses"] == 1
            assert "managed worker lost" in (task.last_failure_error or "")


REFUSAL = "Kanban owner refused: Kanban execution unknown; retained by owner"


def _log(tid, text):
    from hermes_cli.quiet_single_query import KANBAN_WORKER_EXIT_TRAILER as TR
    path = kb.worker_log_path(tid)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(text.replace("<EXIT>", TR))


@pytest.mark.parametrize('lane,limit,override', [('review', 1, None), ('ready', 3, None), ('review', 1, 2)])
@pytest.mark.parametrize('expired', [False, True], ids=['crash', 'ttl'])
def test_unknown_skill_blocks_at_configured_limit(kanban_home, lane, limit, override, expired):
    from hermes_cli.kanban_ops import _cmd_dispatch
    from hermes_cli.kanban_parser import build_parser

    (kanban_home / 'config.yaml').write_text(f'kanban:\n  failure_limit: {limit}\n')
    parser = argparse.ArgumentParser()
    build_parser(parser.add_subparsers())
    args = parser.parse_args(['kanban', 'dispatch', '--max', '0'])
    with kbc.connect() as conn:
        host = kb._claimer_id().split(":", 1)[0]
        tid = kb.create_task(conn, title=lane, assignee="a", max_retries=override)
        if lane == 'review':
            assert kb.request_review(conn, tid, reviewer="b")
        threshold = override or limit
        for attempt in range(threshold + 1):
            reason = 'unknown_skill' if attempt else 'managed_worker_failed'
            _start_and_lose(conn, tid, host, attempt, reason=reason, review=lane == 'review')
            _log(tid, f"{REFUSAL}\n<EXIT>1\n")
            if expired:
                conn.execute('UPDATE tasks SET claim_expires=1 WHERE id=?', (tid,))
                conn.commit()
            assert _cmd_dispatch(args) == 0
            task = kb.get_task(conn, tid)
            assert (task.status, task.consecutive_failures) == ('blocked' if attempt == threshold else lane, attempt)
            assert f'managed worker lost: {reason}' in task.last_failure_error
        kinds = [row[0] for row in conn.execute("SELECT kind FROM task_events WHERE task_id=?", (tid,))]
        assert kinds.count('reclaimed' if expired else 'crashed') == threshold + int(expired)
        assert _gave_up(conn, tid) == 1


@pytest.mark.parametrize('expired', [False, True], ids=['crash', 'ttl'])
def test_only_current_worker_result_overrides_generic_owner_loss(kanban_home, expired):
    with kbc.connect() as conn:
        host = kb._claimer_id().split(":", 1)[0]
        tid = kb.create_task(conn, title="missing preload", assignee="a")
        for attempt, evidence in enumerate(('bound', 'wrong_pid', 'wrong_claim', 'no_result')):
            pid = _start_and_lose(conn, tid, host, attempt)
            claim = kb.get_task(conn, tid)
            bound = {'pid': pid + 1, 'claim_lock': claim.claim_lock}
            kb._append_event(conn, tid, 'worker_bound', bound, run_id=claim.current_run_id)
            if evidence != 'no_result':
                record = dict(bound, error='unknown_skill', exit_code=1)
                if evidence == 'wrong_pid':
                    record['pid'] += 1
                if evidence == 'wrong_claim':
                    record['claim_lock'] = 'old-lock'
                kb._append_event(conn, tid, 'worker_result', record, run_id=claim.current_run_id)
            if expired:
                conn.execute('UPDATE tasks SET claim_expires=1 WHERE id=?', (tid,))
            _log(tid, f'{REFUSAL}\n<EXIT>1\n')
            kbd.dispatch_once(conn, max_spawn=0, failure_limit=3)
            task = kb.get_task(conn, tid)
            assert (task.status, task.consecutive_failures) == ('ready', 1)
            reason = 'unknown_skill' if evidence == 'bound' else 'managed_worker_failed'
            assert f'managed worker lost: {reason}' in task.last_failure_error
            assert kbd._prior_infra_losses(conn, tid) == attempt


def test_owner_refused_output_alone_is_an_infra_loss(kanban_home):
    """No ``worker_lost`` row, but the submitter's own last words name the owner refusal."""
    with kbc.connect() as conn:
        host = kb._claimer_id().split(":", 1)[0]
        tids = [kb.create_task(conn, title=f"t{i}", assignee="a") for i in range(3)]
        for i, tid in enumerate(tids):
            _log(tid, f"Session: local-x\n{REFUSAL}\n<EXIT>1\n")
            _start_and_lose(conn, tid, host, i, reason=None)
        kbd.detect_crashed_workers(conn)
        for tid in tids:
            task = kb.get_task(conn, tid)
            assert (task.status, task.consecutive_failures, _gave_up(conn, tid)) == ("ready", 0, 0)


def test_an_earlier_attempts_refusal_in_the_shared_log_does_not_classify_this_death(kanban_home):
    """Two attempts share one append-only log: attempt 1 was refused, attempt 2 died on a
    broken environment. Attempt 2 is a plain crash."""
    with kbc.connect() as conn:
        host = kb._claimer_id().split(":", 1)[0]
        tid = kb.create_task(conn, title="env", assignee="a")
        _log(tid, f"{REFUSAL}\n<EXIT>1\nModuleNotFoundError: No module named 'agent'\n<EXIT>1\n")
        _start_and_lose(conn, tid, host, 0, reason=None)
        kbd.detect_crashed_workers(conn)
        task = kb.get_task(conn, tid)
        assert task.consecutive_failures == 1
        meta = json.loads(conn.execute(
            "SELECT metadata FROM task_runs WHERE task_id=? ORDER BY id DESC LIMIT 1", (tid,)).fetchone()[0])
        assert "infra_loss" not in meta


def test_a_mixed_sweep_never_leaks_infra_losses_into_the_systemic_tally(kanban_home, monkeypatch):
    """Two host losses + one plain crash with the SAME error head in one sweep: the plain
    card takes one failure and is not tripped (1 plain < 3 identical)."""
    with kbc.connect() as conn:
        host = kb._claimer_id().split(":", 1)[0]
        infra = [kb.create_task(conn, title=f"i{i}", assignee="a") for i in range(2)]
        plain = kb.create_task(conn, title="p", assignee="a")
        for i, tid in enumerate(infra):
            _start_and_lose(conn, tid, host, i)
        _start_and_lose(conn, plain, host, 5, reason="managed_worker_hello_timeout")
        kbd.detect_crashed_workers(conn)
        assert getattr(kbd.detect_crashed_workers, "_last_auto_blocked", []) == []
        assert kb.get_task(conn, plain).consecutive_failures == 1
        assert kb.get_task(conn, plain).status == "ready"
        assert all(kb.get_task(conn, t).consecutive_failures == 0 for t in infra)


def test_a_long_quota_window_neither_resets_nor_hides_the_infra_streak(kanban_home):
    """60 rate-limited runs between infra losses: the streak carries across them, and a
    non-infra run resets it."""
    limit = kbd._INFRA_LOSS_REQUEUE_LIMIT
    with kbc.connect() as conn:
        host = kb._claimer_id().split(":", 1)[0]
        tid = kb.create_task(conn, title="quota", assignee="a")
        for n in range(limit):
            _start_and_lose(conn, tid, host, n)
            kbd.detect_crashed_workers(conn)
        for k in range(60):
            claimed = kb.claim_task(conn, tid, claimer=f"{host}:q{k}")
            kb._end_run(conn, tid, outcome="rate_limited", status="rate_limited", error="quota")
            conn.execute("UPDATE tasks SET status='ready', claim_lock=NULL, claim_expires=NULL, "
                         "worker_pid=NULL, current_run_id=NULL WHERE id=?", (tid,))
            conn.commit()
            assert claimed is not None
        assert kbd._prior_infra_losses(conn, tid) == limit
        _start_and_lose(conn, tid, host, 90)
        kbd.detect_crashed_workers(conn)
        assert kb.get_task(conn, tid).consecutive_failures == 1   # over the limit: counted
        # A plain (non-infra) run resets the streak.
        _start_and_lose(conn, tid, host, 91, reason="managed_worker_hello_timeout")
        kbd.detect_crashed_workers(conn)
        assert kbd._prior_infra_losses(conn, tid) == 0


def test_infra_losses_are_bounded_so_a_real_loop_still_surfaces(kanban_home):
    """After ``_INFRA_LOSS_REQUEUE_LIMIT`` consecutive host losses the next one is a plain
    crash: it counts and, at DEFAULT_FAILURE_LIMIT, gives up."""
    limit = kbd._INFRA_LOSS_REQUEUE_LIMIT
    with kbc.connect() as conn:
        host = kb._claimer_id().split(":", 1)[0]
        tid = kb.create_task(conn, title="loops", assignee="a")
        for n in range(limit):
            _start_and_lose(conn, tid, host, n)
            kbd.detect_crashed_workers(conn)
            assert kb.get_task(conn, tid).consecutive_failures == 0
        _start_and_lose(conn, tid, host, limit)
        kbd.detect_crashed_workers(conn)
        task = kb.get_task(conn, tid)
        assert task.consecutive_failures == 1
        ev = conn.execute(
            "SELECT payload FROM task_events WHERE task_id=? AND kind='crashed' ORDER BY id DESC LIMIT 1",
            (tid,)).fetchone()
        assert json.loads(ev[0])["infra_loss_limit_reached"] == limit + 1
        _start_and_lose(conn, tid, host, limit + 1)
        kbd.detect_crashed_workers(conn)
        assert kb.get_task(conn, tid).status == "blocked"


def test_plain_same_error_crashes_still_trip_the_systemic_breaker(kanban_home):
    """Unchanged: 3 identical non-infra crashes in one sweep (broken venv) trip at 1."""
    with kbc.connect() as conn:
        host = kb._claimer_id().split(":", 1)[0]
        tids = [kb.create_task(conn, title=f"s{i}", assignee="a") for i in range(3)]
        for i, tid in enumerate(tids):
            _start_and_lose(conn, tid, host, i, reason=None, code=2)
        kbd.detect_crashed_workers(conn)
        assert sorted(getattr(kbd.detect_crashed_workers, "_last_auto_blocked", [])) == sorted(tids)


@pytest.mark.parametrize("refusal_line", [
    "Kanban owner refused: Gateway inaccessible: service_identity_unverified "
    "(the unit can change its identity at start (DynamicUser, EnvironmentFiles, PAMName, "
    "RootDirectory, RootImage, ExecStartPre or ExecCondition))",
    "Kanban owner refused: Gateway draining: update_paused",
    "Kanban owner refused: Gateway starting: deadline",
    "Kanban owner refused: Gateway incompatible: runtime_protocol",
    "Kanban owner refused: Gateway conflict: service_scope_conflict",
    "Kanban owner refused: Gateway could not start: the gateway exited with status 1 before it could serve:\n"
    "  RuntimeError: state.db did not open\n"
    "Full log: tail -n 200 '/home/hermes/.hermes/logs/gateway.log'",
    "Kanban owner refused: Gateway connection failed; no local fallback",
], ids=[
    "inaccessible", "draining", "starting", "incompatible", "conflict",
    "could-not-start-multiline", "connection-failed",
])
@pytest.mark.parametrize("expired", [False, True], ids=["crash", "ttl"])
def test_gateway_owner_unavailable_refusals_requeue_as_infra_loss(kanban_home, refusal_line, expired):
    """Gateway downtime/restart refusals re-queue without spending failure budget or tripping gave_up,
    both in the crash sweep and when the outage outlasted the claim TTL."""
    with kbc.connect() as conn:
        host = kb._claimer_id().split(":", 1)[0]
        tids = [kb.create_task(conn, title=f"gw{i}", assignee="kepler") for i in range(4)]
        for i, tid in enumerate(tids):
            _log(tid, f"Session: local-abc\n{refusal_line}\n<EXIT>1\n")
            _start_and_lose(conn, tid, host, i, reason=None)
            if expired:
                conn.execute("UPDATE tasks SET claim_expires = 1 WHERE id = ?", (tid,))
        conn.commit()
        if expired:
            kbd.dispatch_once(conn, max_spawn=0, failure_limit=1)
        else:
            kbd.detect_crashed_workers(conn)
            assert getattr(kbd.detect_crashed_workers, "_last_auto_blocked", []) == []
        for tid in tids:
            task = kb.get_task(conn, tid)
            assert (task.status, task.consecutive_failures, _gave_up(conn, tid)) == ("ready", 0, 0)
            kinds = [r[0] for r in conn.execute(
                "SELECT kind FROM task_events WHERE task_id=?", (tid,)
            ).fetchall()]
            if not expired:
                assert kbd.INFRA_REQUEUED_EVENT in kinds and "crashed" not in kinds
            else:
                meta = json.loads(conn.execute(
                    "SELECT metadata FROM task_runs WHERE task_id=? ORDER BY id DESC LIMIT 1", (tid,)
                ).fetchone()[0])
                assert meta["infra_loss"] is True and meta["infra_losses"] == 1


@pytest.mark.parametrize("exc_factory", [
    lambda gce, gue: gue("Gateway incompatible: runtime_protocol", state="incompatible", reason_code="runtime_protocol"),
    lambda gce, gue: gue("Gateway conflict: service_scope_conflict", state="conflict", reason_code="service_scope_conflict"),
    lambda gce, gue: gue(
        "Gateway could not start: " + ("diag line\n" * 400),
        state="inaccessible",
        reason_code="gateway_start_failed",
    ),
], ids=["incompatible", "conflict", "huge-could-not-start"])
@pytest.mark.parametrize("expired", [False, True], ids=["crash", "ttl"])
def test_worker_client_records_structured_gateway_unavailable_even_for_huge_diagnostics(
    kanban_home, monkeypatch, exc_factory, expired,
):
    """kanban_worker_client writes a run-scoped worker_lost(reason='gateway_unavailable') event
    so even 4KB+ startup diagnostics and incompatible/conflict states requeue cleanly."""
    from hermes_cli import gateway_client as gc
    from hermes_cli import kanban_worker_client as kwc

    with kbc.connect() as conn:
        host = kb._claimer_id().split(":", 1)[0]
        tid = kb.create_task(conn, title="client-structured-loss", assignee="kepler")
        claimed = kb.claim_task(conn, tid, claimer=f"{host}:w0")
        db_path = str(kbc.init_db())
        exc = exc_factory(gc.GatewayClientError, gc.GatewayUnavailableError)

        async def _boom(_params, _db):
            raise exc

        monkeypatch.setattr(kwc, "run", _boom)
        monkeypatch.setenv("HERMES_KANBAN_BOARD", "default")
        monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
        monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(claimed.current_run_id))
        monkeypatch.setenv("HERMES_KANBAN_CLAIM_LOCK", claimed.claim_lock)
        monkeypatch.setenv("HERMES_KANBAN_DB", db_path)

        rc = kwc._submit()
        assert rc == 1
        # _submit() strips HERMES_KANBAN_* from os.environ before connecting; restore the test's 0s grace.
        monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")

        # Verify run-scoped worker_lost event was written; simulate worker process exiting.
        pid = 79123
        conn.execute("UPDATE tasks SET worker_pid = ?, worker_started_at = NULL WHERE id = ?", (pid, tid))
        if expired:
            conn.execute("UPDATE tasks SET claim_expires = 1 WHERE id = ?", (tid,))
        conn.commit()
        kbd._record_worker_exit(pid, 1 << 8)

        if expired:
            kbd.dispatch_once(conn, max_spawn=0, failure_limit=1)
        else:
            kbd.detect_crashed_workers(conn)

        task = kb.get_task(conn, tid)
        assert (task.status, task.consecutive_failures, _gave_up(conn, tid)) == ("ready", 0, 0)
        meta = json.loads(conn.execute(
            "SELECT metadata FROM task_runs WHERE task_id=? ORDER BY id DESC LIMIT 1", (tid,)
        ).fetchone()[0])
        assert meta["infra_loss"] is True and meta["infra_losses"] == 1


@pytest.mark.parametrize("expired", [False, True], ids=["crash", "ttl"])
def test_silent_second_spawn_does_not_reuse_prior_gateway_refusal_log(kanban_home, expired):
    """After a gateway-refused attempt, a second spawned worker (non-null PID) that dies
    silently without writing to the log must NOT inherit the earlier refusal."""
    with kbc.connect() as conn:
        host = kb._claimer_id().split(":", 1)[0]
        tid = kb.create_task(conn, title="silent-second-spawn", assignee="kepler")
        _log(tid, "Session: local-abc\nKanban owner refused: Gateway inaccessible: service_identity_unverified\n<EXIT>1\n")
        _start_and_lose(conn, tid, host, 0, reason=None)
        kbd.detect_crashed_workers(conn)
        assert kb.get_task(conn, tid).consecutive_failures == 0

        # Attempt 2 spawns (non-null PID) and dies silently (0 bytes written to log).
        _start_and_lose(conn, tid, host, 1, reason=None, code=2)
        if expired:
            conn.execute("UPDATE tasks SET claim_expires = 1 WHERE id = ?", (tid,))
            conn.commit()
            kb.release_stale_claims(conn, failure_limit=2)
        else:
            kbd.detect_crashed_workers(conn)

        task = kb.get_task(conn, tid)
        assert (task.status, task.consecutive_failures) == ("ready", 1)
        meta = json.loads(conn.execute(
            "SELECT metadata FROM task_runs WHERE task_id=? ORDER BY id DESC LIMIT 1", (tid,)
        ).fetchone()[0])
        assert not meta.get("infra_loss")


@pytest.mark.parametrize("exit_code", [2, kb.KANBAN_TERMINAL_PROVIDER_EXIT_CODE], ids=["crash-2", "terminal-provider-78"])
@pytest.mark.parametrize("expired", [False, True], ids=["crash", "ttl"])
def test_authoritative_worker_result_cannot_be_spoofed_by_quoted_refusal_prose(kanban_home, exit_code, expired):
    """When a bound interpreter recorded an authoritative worker_result (including exit 78
    terminal-provider), quoting a gateway refusal in the worker's output must not spoof infra_loss."""
    with kbc.connect() as conn:
        host = kb._claimer_id().split(":", 1)[0]
        tid = kb.create_task(conn, title="spoofed-prose", assignee="kepler")
        claimed = kb.claim_task(conn, tid, claimer=f"{host}:w0")
        pid = 78456
        conn.execute("UPDATE tasks SET worker_pid = ? WHERE id = ?", (pid, tid))
        kb._append_event(
            conn, tid, "worker_result",
            {
                "pid": pid,
                "claim_lock": claimed.claim_lock,
                "exit_code": exit_code,
                "last_output": "Kanban owner refused: Gateway inaccessible: service_identity_unverified",
            },
            run_id=claimed.current_run_id,
        )
        if expired:
            conn.execute("UPDATE tasks SET claim_expires = 1 WHERE id = ?", (tid,))
        conn.commit()
        _log(tid, "Session: local-abc\nKanban owner refused: Gateway inaccessible: service_identity_unverified\n<EXIT>1\n")
        kbd._record_worker_exit(pid, exit_code << 8)

        if expired:
            kb.release_stale_claims(conn, failure_limit=2)
            task = kb.get_task(conn, tid)
            assert task.consecutive_failures == 1
        else:
            kbd.detect_crashed_workers(conn, failure_limit=2)
            task = kb.get_task(conn, tid)
            expected_status = "blocked" if exit_code == kb.KANBAN_TERMINAL_PROVIDER_EXIT_CODE else "ready"
            assert (task.status, task.consecutive_failures) == (expected_status, 1)
        meta = json.loads(conn.execute(
            "SELECT metadata FROM task_runs WHERE task_id=? ORDER BY id DESC LIMIT 1", (tid,)
        ).fetchone()[0])
        assert not meta.get("infra_loss")


def test_midline_prose_quoting_gateway_refusal_is_not_infra_loss(kanban_home):
    """Mid-line prose quoting a gateway refusal string must not match the start-of-line regex."""
    with kbc.connect() as conn:
        host = kb._claimer_id().split(":", 1)[0]
        tid = kb.create_task(conn, title="midline-quote", assignee="kepler")
        _log(tid, "Incident note: Kanban owner refused: Gateway starting: deadline\n<EXIT>1\n")
        _start_and_lose(conn, tid, host, 0, reason=None, code=1)
        kbd.detect_crashed_workers(conn)
        assert kb.get_task(conn, tid).consecutive_failures == 1


def test_ttl_reclaim_without_spawned_worker_does_not_inherit_prior_gateway_refusal(kanban_home):
    """An unspawned claim (worker_pid IS NULL) that lapses after an earlier gateway-refusal attempt
    must still charge failure budget rather than inheriting the earlier attempt's log segment."""
    with kbc.connect() as conn:
        host = kb._claimer_id().split(":", 1)[0]
        tid = kb.create_task(conn, title="unspawned-after-refusal", assignee="kepler")
        _log(tid, "Session: local-abc\nKanban owner refused: Gateway inaccessible: service_identity_unverified\n<EXIT>1\n")
        _start_and_lose(conn, tid, host, 0, reason=None)
        conn.execute("UPDATE tasks SET worker_pid = NULL, claim_expires = 1 WHERE id = ?", (tid,))
        conn.commit()
        kb.release_stale_claims(conn, failure_limit=2)
        task = kb.get_task(conn, tid)
        assert (task.status, task.consecutive_failures) == ("ready", 1)
        meta = json.loads(conn.execute(
            "SELECT metadata FROM task_runs WHERE task_id=? ORDER BY id DESC LIMIT 1", (tid,)
        ).fetchone()[0])
        assert not meta.get("infra_loss")


def test_deterministic_unknown_skill_beats_gateway_refusal_on_ttl_reclaim(kanban_home):
    """unknown_skill remains a deterministic card failure even if the log ends with a gateway refusal."""
    with kbc.connect() as conn:
        host = kb._claimer_id().split(":", 1)[0]
        tid = kb.create_task(conn, title="bad-skill-ttl", assignee="kepler")
        _log(tid, "Session: local-abc\nKanban owner refused: Gateway draining: update_paused\n<EXIT>1\n")
        _start_and_lose(conn, tid, host, 0, reason="unknown_skill")
        conn.execute("UPDATE tasks SET claim_expires = 1 WHERE id = ?", (tid,))
        conn.commit()
        kb.release_stale_claims(conn, failure_limit=2)
        task = kb.get_task(conn, tid)
        assert (task.status, task.consecutive_failures) == ("ready", 1)
        meta = json.loads(conn.execute(
            "SELECT metadata FROM task_runs WHERE task_id=? ORDER BY id DESC LIMIT 1", (tid,)
        ).fetchone()[0])
        assert not meta.get("infra_loss")


def test_gateway_refusal_streak_still_honors_infra_loss_limit(kanban_home):
    """Repeated gateway refusals past _INFRA_LOSS_REQUEUE_LIMIT still surface as a real failure."""
    with kbc.connect() as conn:
        host = kb._claimer_id().split(":", 1)[0]
        tid = kb.create_task(conn, title="gw-loop", assignee="kepler")
        limit = kbd._INFRA_LOSS_REQUEUE_LIMIT
        for n in range(limit):
            _log(tid, f"attempt {n}\nKanban owner refused: Gateway starting: deadline\n<EXIT>1\n")
            _start_and_lose(conn, tid, host, n, reason=None)
            kbd.detect_crashed_workers(conn)
            assert kb.get_task(conn, tid).consecutive_failures == 0
        _log(tid, f"attempt {limit}\nKanban owner refused: Gateway starting: deadline\n<EXIT>1\n")
        _start_and_lose(conn, tid, host, limit, reason=None)
        kbd.detect_crashed_workers(conn)
        assert kb.get_task(conn, tid).consecutive_failures == 1
