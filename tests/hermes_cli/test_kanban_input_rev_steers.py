"""Regression tests for kanban input_rev stability across telemetry comments,
delivered mid-run steers, and clear ``brief_changed`` diagnostics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_WORKTREE = Path(__file__).resolve().parents[2]
if str(_WORKTREE) not in sys.path:
    sys.path.insert(0, str(_WORKTREE))

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_result_receipts as kbrr
import tools.kanban_tools as kt


class _FakeAgent:
    def __init__(self, *, accept: bool = True):
        self.accept = accept
        self.steers: list[str] = []

    def steer(self, text: str) -> bool:
        if not self.accept:
            return False
        self.steers.append(text)
        return True


@pytest.fixture
def board_env(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.delenv("HERMES_KANBAN_DB", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_BOARD", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_RUN_ID", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_CLAIM_LOCK", raising=False)
    monkeypatch.delenv("HERMES_DELEGATED_CHILD_CONTEXT", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    try:
        import hermes_constants
        hermes_constants._cached_default_hermes_root = None  # type: ignore[attr-defined]
    except Exception:
        pass
    db_path = kb.kanban_db_path(board="default")
    kb._INITIALIZED_PATHS.discard(str(db_path.resolve()))
    kb.init_db(db_path)
    kt._comment_watermark.clear()
    kt._pending_steer_ack.clear()
    kt._delivered_unacked.clear()
    kt._comment_poll_last_attempt = 0.0
    return home, db_path


def _pin_worker_env(monkeypatch, tid: str, run_id: int, profile: str) -> None:
    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(run_id))
    monkeypatch.setenv("HERMES_PROFILE", profile)
    monkeypatch.setattr(kt, "_is_dispatcher_owned_worker", lambda: True)
    monkeypatch.setattr(kt, "owned_kanban_task", lambda: tid)


@pytest.mark.parametrize(
    "telemetry_author",
    [
        "kepler-gpu-pool",
        "atlas-gpu-pool",
        "kepler-fleet-watch",
        "ops-fleet-watch",
        "kepler-fleet-guard",
        "kepler-fleet-wake",
        "kepler-eval-farm",
        "mass-loss-watch",
        "decision-ledger",
        "dispatcher",
        "hermes-system",
    ],
)
def test_telemetry_comments_do_not_mutate_input_rev_or_block_complete(
    board_env, monkeypatch, telemetry_author
):
    _, db_path = board_env
    with kbc.connect_closing(db_path) as conn:
        tid = kb.create_task(conn, title="gpu sweep", body="run evals", assignee="kepler")
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None and claimed.current_run_id is not None
        run_id = claimed.current_run_id
        rev_at_claim = kbrr.compute_input_rev(conn, tid)

        kb.add_comment(
            conn,
            tid,
            author=telemetry_author,
            body="NODE DOWN worker-node-01: provider disappearance confirmed",
        )
        assert kbrr.compute_input_rev(conn, tid) == rev_at_claim

    _pin_worker_env(monkeypatch, tid, run_id, "kepler")
    out = json.loads(kt._handle_complete({"summary": "eval complete"}))
    assert out["ok"] is True

    with kbc.connect_closing(db_path) as conn:
        assert kb.get_task(conn, tid).status == "done"
        receipts = kbrr.list_result_receipts(conn, tid)
        assert len(receipts) == 1 and receipts[0].input_rev == rev_at_claim


@pytest.mark.parametrize(
    ("assignee", "steer_author"),
    [
        ("default", "neo"),
        ("kepler", "default"),
        ("kepler", "neo"),
    ],
)
def test_delivered_mid_run_steer_allows_kanban_complete(
    board_env, monkeypatch, assignee, steer_author
):
    """Delivered mid-run operator steers combined with telemetry comments must
    allow the active run to complete cleanly."""
    _, db_path = board_env
    with kbc.connect_closing(db_path) as conn:
        tid = kb.create_task(conn, title="install fix", body="verify and ship", assignee=assignee)
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None and claimed.current_run_id is not None
        run_id = claimed.current_run_id

    _pin_worker_env(monkeypatch, tid, run_id, assignee)
    agent = _FakeAgent(accept=True)

    # Initial poll seeds at claim watermark (no new comments yet).
    kt._comment_poll_last_attempt = 0.0
    assert kt.inject_new_comments_from_env(agent) is False

    # Mid-run telemetry + operator steer land while worker is running.
    with kbc.connect_closing(db_path) as conn:
        kb.add_comment(conn, tid, author="kepler-gpu-pool", body="JOB EXITED rc=0")
        kb.add_comment(conn, tid, author=steer_author, body="STOP loop and finish now")

    # Worker receives the steer out-of-band.
    kt._comment_poll_last_attempt = 0.0
    assert kt.inject_new_comments_from_env(agent) is True
    assert len(agent.steers) == 1
    assert "STOP loop and finish now" in agent.steers[0]

    # Additional telemetry after steer still does not drift input_rev.
    with kbc.connect_closing(db_path) as conn:
        kb.add_comment(conn, tid, author="kepler-fleet-watch", body="pod healthy")

    # kanban_complete succeeds and persists receipt for the steered revision.
    out = json.loads(kt._handle_complete({"summary": "installed and verified"}))
    assert out["ok"] is True

    with kbc.connect_closing(db_path) as conn:
        assert kb.get_task(conn, tid).status == "done"
        receipts = kbrr.list_result_receipts(conn, tid)
        assert len(receipts) == 1
        assert receipts[0].input_rev == kbrr.compute_input_rev(conn, tid)


def test_post_claim_steer_before_first_poll_is_delivered_and_acknowledged(board_env, monkeypatch):
    """A steer posted right after claim_task (before first activity poll) must not
    be skipped by watermark seeding and must allow completion once steered."""
    _, db_path = board_env
    with kbc.connect_closing(db_path) as conn:
        tid = kb.create_task(conn, title="fast steer", body="initial", assignee="default")
        kb.add_comment(conn, tid, author="neo", body="pre-claim note")
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None and claimed.current_run_id is not None
        run_id = claimed.current_run_id
        # Operator posts steer immediately after claim, before worker's first poll.
        kb.add_comment(conn, tid, author="neo", body="urgent post-claim steer")

    _pin_worker_env(monkeypatch, tid, run_id, "default")
    agent = _FakeAgent(accept=True)

    kt._comment_poll_last_attempt = 0.0
    assert kt.inject_new_comments_from_env(agent) is True
    assert len(agent.steers) == 1
    assert "urgent post-claim steer" in agent.steers[0]
    assert "pre-claim note" not in agent.steers[0]

    out = json.loads(kt._handle_complete({"summary": "handled urgent steer"}))
    assert out["ok"] is True


def test_rejected_steer_does_not_acknowledge_and_kanban_show_acknowledges(board_env, monkeypatch):
    _, db_path = board_env
    with kbc.connect_closing(db_path) as conn:
        tid = kb.create_task(conn, title="show ack", body="initial", assignee="default")
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None and claimed.current_run_id is not None
        run_id = claimed.current_run_id
        kb.add_comment(conn, tid, author="neo", body="check new constraint")

    _pin_worker_env(monkeypatch, tid, run_id, "default")

    # Failed steer injection leaves the comment unacknowledged -> brief_changed.
    rejecting_agent = _FakeAgent(accept=False)
    kt._comment_poll_last_attempt = 0.0
    assert kt.inject_new_comments_from_env(rejecting_agent) is False

    err = json.loads(kt._handle_complete({"summary": "premature"}))
    assert "error" in err
    assert "brief_changed" in err["error"]
    assert "unknown id, stale run, or already terminal" not in err["error"]

    # Reading comments via kanban_show as the owning worker acknowledges them.
    shown = json.loads(kt._handle_show({}))
    assert any(c["body"] == "check new constraint" for c in shown["comments"])

    out = json.loads(kt._handle_complete({"summary": "applied new constraint"}))
    assert out["ok"] is True


@pytest.mark.parametrize("mutation", ["body", "title", "completion_contract"])
def test_unacknowledged_brief_edit_rejected_with_brief_changed_even_after_steer_or_show(
    board_env, monkeypatch, mutation
):
    _, db_path = board_env
    with kbc.connect_closing(db_path) as conn:
        tid = kb.create_task(
            conn,
            title="original title",
            body="original body",
            assignee="default",
            completion_contract="local-only",
        )
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None and claimed.current_run_id is not None
        run_id = claimed.current_run_id

        if mutation == "body":
            assert kb.edit_task(conn, tid, body="mutated body v2") is True
        elif mutation == "title":
            assert kb.edit_task(conn, tid, title="mutated title v2") is True
        elif mutation == "completion_contract":
            with kb.write_txn(conn):
                conn.execute(
                    "UPDATE tasks SET completion_contract = ? WHERE id = ?",
                    ("tim404x/hermes-agent", tid),
                )

        # Direct completion_attempt returns distinct brief_changed reason.
        attempt, reason = kbrr.completion_attempt(
            conn, tid, expected_run_id=run_id, force=False, with_reason=True
        )
        assert attempt is None
        assert reason == "brief_changed"

        # complete_task(..., with_reason=True) surfaces brief_changed.
        ok, complete_reason = kb.complete_task(
            conn, tid, summary="stale work", expected_run_id=run_id, with_reason=True
        )
        assert ok is False
        assert complete_reason == "brief_changed"

        # Even if a mid-run steer comment arrives after the brief edit,
        # acknowledging comments MUST NOT swallow the genuine brief change.
        kb.add_comment(conn, tid, author="neo", body="side note")

    _pin_worker_env(monkeypatch, tid, run_id, "default")
    agent = _FakeAgent(accept=True)
    kt._comment_poll_last_attempt = 0.0
    assert kt.inject_new_comments_from_env(agent) is True

    # Calling kanban_show also MUST NOT swallow the brief edit.
    kt._handle_show({})

    # kanban_complete tool rejects with explicit brief_changed diagnostic.
    tool_res = json.loads(kt._handle_complete({"summary": "stale work"}))
    assert "error" in tool_res
    assert "brief_changed" in tool_res["error"]
    assert "unknown id, stale run, or already terminal" not in tool_res["error"]

    with kbc.connect_closing(db_path) as conn:
        assert kb.get_task(conn, tid).status == "running"
        assert kbrr.list_result_receipts(conn, tid) == []


def test_cli_complete_reports_brief_changed(board_env, monkeypatch, capsys):
    import argparse
    from hermes_cli import kanban as cli_kanban

    _, db_path = board_env
    with kbc.connect_closing(db_path) as conn:
        tid = kb.create_task(conn, title="cli brief", body="v1", assignee="coder")
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None and claimed.current_run_id is not None
        run_id = claimed.current_run_id
        assert kb.edit_task(conn, tid, body="v2") is True

    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(run_id))
    ns = argparse.Namespace(
        task_ids=[tid],
        result=None,
        summary="done v1",
        metadata=None,
        force=False,
    )
    rc = cli_kanban._cmd_complete(ns)
    captured = capsys.readouterr()
    assert rc != 0
    assert "brief_changed" in (captured.err + captured.out)
    assert "unknown id or terminal state" not in (captured.err + captured.out)


def test_upgraded_inflight_run_without_acked_comment_id_handles_same_second_steer(
    board_env, monkeypatch
):
    """An already-running task upgraded onto the new schema (acked_comment_id=NULL)
    still acknowledges a mid-run steer via kanban_show/steer while remaining fail-closed
    on brief edits."""
    _, db_path = board_env
    with kbc.connect_closing(db_path) as conn:
        tid = kb.create_task(conn, title="upgraded inflight", body="v1", assignee="kepler")
        kb.add_comment(conn, tid, author="neo", body="pre-claim note")
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None and claimed.current_run_id is not None
        run_id = claimed.current_run_id
        # Simulate an upgraded pre-migration run row (acked_comment_id IS NULL).
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE task_runs SET acked_comment_id = NULL WHERE id = ?",
                (run_id,),
            )
        # Same-second mid-run steer + telemetry arrive.
        kb.add_comment(conn, tid, author="kepler-gpu-pool", body="NODE DOWN")
        kb.add_comment(conn, tid, author="default", body="finish and report")

    _pin_worker_env(monkeypatch, tid, run_id, "kepler")
    # Reading comments via kanban_show acknowledges the steer on the upgraded run.
    kt._handle_show({})
    out = json.loads(kt._handle_complete({"summary": "finished after upgrade"}))
    assert out["ok"] is True


def test_dashboard_done_conflict_reports_brief_changed(board_env):
    from plugins.kanban.dashboard import plugin_api as api

    _, db_path = board_env
    with kbc.connect_closing(db_path) as conn:
        tid = kb.create_task(conn, title="dash brief", body="v1", assignee="coder")
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None and claimed.current_run_id is not None
        assert kb.edit_task(conn, tid, body="v2") is True
        with pytest.raises(api.HTTPException) as excinfo:
            api._patch_status(
                conn, tid, api.UpdateTaskBody(status="done", summary="done v1"), False
            )
        assert excinfo.value.status_code == 409
        assert "brief_changed" in str(excinfo.value.detail)

        # Bulk status update surfaces the same brief_changed reason.
        entry = {"id": tid, "ok": True}
        api._bulk_apply_one(
            conn,
            tid,
            api.BulkTaskBody(ids=[tid], status="done", summary="done v1"),
            None,
            entry,
        )
        assert entry["ok"] is False
        assert "brief_changed" in str(entry.get("error", ""))


def test_queued_steer_does_not_authorize_complete_until_model_visible_delivery(
    board_env, monkeypatch
):
    """A steer queued in ``_pending_steer`` has not been seen by the model yet;
    an already-selected ``kanban_complete`` must still be rejected with brief_changed
    until the steer drains into model-visible messages."""
    from agent.turn_iteration_prep import _inject_steer_after_newest_tool_result

    class _QueuedAgent:
        def __init__(self):
            self._pending_steer = None
            self._turn_steer_delivered = False
            self._notice_work = None

        def steer(self, text: str) -> bool:
            self._pending_steer = text
            return True

        def _drain_pending_steer(self):
            text = self._pending_steer
            self._pending_steer = None
            return text

    _, db_path = board_env
    with kbc.connect_closing(db_path) as conn:
        tid = kb.create_task(conn, title="queued steer", body="v1", assignee="default")
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None and claimed.current_run_id is not None
        run_id = claimed.current_run_id
        kb.add_comment(conn, tid, author="neo", body="do not ship yet")

    _pin_worker_env(monkeypatch, tid, run_id, "default")
    agent = _QueuedAgent()

    # Poll queues the steer in agent._pending_steer (NOT yet delivered to model).
    kt._comment_poll_last_attempt = 0.0
    assert kt.inject_new_comments_from_env(agent) is True
    assert agent._pending_steer is not None

    # Premature kanban_complete before steer enters messages MUST fail with brief_changed.
    premature = json.loads(kt._handle_complete({"summary": "shipped anyway"}))
    assert "error" in premature and "brief_changed" in premature["error"]

    # Pre-API steer drain inserts the steer into model-visible messages and confirms ack.
    messages = [
        {"role": "user", "content": "work task"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "tc1"}]},
        {"role": "tool", "tool_call_id": "tc1", "content": "ok"},
    ]
    drained = agent._drain_pending_steer()
    assert drained is not None
    _inject_steer_after_newest_tool_result(agent, messages, drained, 0)
    assert agent._turn_steer_delivered is True

    # Now that the model actually received the steer, kanban_complete succeeds.
    done = json.loads(kt._handle_complete({"summary": "handled steer and finished"}))
    assert done["ok"] is True


@pytest.mark.parametrize(
    "instructional_author",
    ["release-guard", "security-watch", "review-pool", "qa-monitor", "neo", "default", "tim"],
)
def test_non_telemetry_authors_remain_instructional(board_env, instructional_author):
    _, db_path = board_env
    with kbc.connect_closing(db_path) as conn:
        tid = kb.create_task(conn, title="author fence", body="v1", assignee="kepler")
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None and claimed.current_run_id is not None
        run_id = claimed.current_run_id
        rev0 = kbrr.compute_input_rev(conn, tid)

        kb.add_comment(conn, tid, author=instructional_author, body="hold release")
        assert kbrr.is_non_instructional_comment_author(instructional_author) is False
        assert kbrr.compute_input_rev(conn, tid) != rev0

        ok, reason = kb.complete_task(
            conn, tid, summary="ignored note", expected_run_id=run_id, with_reason=True
        )
        assert ok is False
        assert reason == "brief_changed"


def test_pre_upgrade_receipt_with_pre_claim_telemetry_still_adopts(board_env):
    """Historical immutable receipts computed before telemetry exclusion must remain
    verifiable and adoptable without rewriting receipt rows."""
    _, db_path = board_env
    with kbc.connect_closing(db_path) as conn:
        tid = kb.create_task(conn, title="legacy receipt", body="v1", assignee="kepler")
        kb.add_comment(conn, tid, author="kepler-gpu-pool", body="NODE READY")
        legacy_rev = kbrr.compute_input_rev(conn, tid, include_non_instructional=True)
        new_rev = kbrr.compute_input_rev(conn, tid)
        assert legacy_rev != new_rev

        claimed = kb.claim_task(conn, tid)
        assert claimed is not None and claimed.current_run_id is not None
        run_id = claimed.current_run_id
        # Persist a genuine immutable receipt under the historical legacy_rev.
        prepared = kbrr.prepare_completion_artifacts(conn, tid, None)
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE task_runs SET input_rev = ?, acked_comment_id = NULL, ended_at = 1, "
                "status = 'done', outcome = 'completed' WHERE id = ?",
                (legacy_rev, run_id),
            )
            conn.execute(
                "UPDATE tasks SET status = 'ready', current_run_id = NULL, claim_lock = NULL WHERE id = ?",
                (tid,),
            )
            kbrr.build_and_persist_receipt_in_txn(
                conn,
                task_id=tid,
                input_rev=legacy_rev,
                run_id=run_id,
                result="done",
                event_summary="done",
                handoff_summary="done",
                metadata=None,
                verified_cards=[],
                prepared=prepared,
                now=1,
            )

        adopted = kbrr.adopt_result_receipt(conn, tid, expected_run_id=run_id)
        assert adopted is not None
        assert adopted.input_rev == legacy_rev
        assert kb.get_task(conn, tid).status == "done"


def test_pre_upgrade_inflight_run_with_pre_claim_telemetry_completes_and_recovers_first_poll(
    board_env, monkeypatch
):
    """An upgraded in-flight run whose stored input_rev used the pre-upgrade formula
    (including a pre-claim kepler-gpu-pool comment) can both deliver a post-claim steer
    on first poll (never skipping it) and complete cleanly."""
    _, db_path = board_env
    with kbc.connect_closing(db_path) as conn:
        tid = kb.create_task(conn, title="legacy inflight", body="v1", assignee="kepler")
        kb.add_comment(conn, tid, author="kepler-gpu-pool", body="pre-claim pod up")
        legacy_rev_at_claim = kbrr.compute_input_rev(conn, tid, include_non_instructional=True)
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None and claimed.current_run_id is not None
        run_id = claimed.current_run_id
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE task_runs SET input_rev = ?, acked_comment_id = NULL WHERE id = ?",
                (legacy_rev_at_claim, run_id),
            )
        # Mid-run telemetry + operator steer land before first poll.
        kb.add_comment(conn, tid, author="kepler-gpu-pool", body="NODE DOWN")
        kb.add_comment(conn, tid, author="default", body="switch pod and finish")

    _pin_worker_env(monkeypatch, tid, run_id, "kepler")
    agent = _FakeAgent(accept=True)
    kt._comment_poll_last_attempt = 0.0
    assert kt.inject_new_comments_from_env(agent) is True
    assert any("switch pod and finish" in s for s in agent.steers)

    out = json.loads(kt._handle_complete({"summary": "switched pod and finished"}))
    assert out["ok"] is True


def test_oversized_kanban_show_does_not_acknowledge_unread_comments(board_env, monkeypatch):
    """If kanban_show output exceeds the inline tool result threshold (would be spilled
    to a truncated preview), it must NOT acknowledge unread comments or advance the
    watermark."""
    from tools import results as budget_config

    _, db_path = board_env
    with kbc.connect_closing(db_path) as conn:
        tid = kb.create_task(conn, title="huge show", body="x" * 2000, assignee="default")
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None and claimed.current_run_id is not None
        run_id = claimed.current_run_id
        kb.add_comment(conn, tid, author="neo", body="critical late instruction")

    _pin_worker_env(monkeypatch, tid, run_id, "default")
    monkeypatch.setattr(
        budget_config,
        "DEFAULT_BUDGET",
        budget_config.BudgetConfig(default_result_size=100),
    )
    kt._handle_show({})
    assert tid not in kt._comment_watermark

    err = json.loads(kt._handle_complete({"summary": "skipped unread steer"}))
    assert "error" in err and "brief_changed" in err["error"]


def test_task_runs_positional_schema_parity_fresh_vs_upgraded(tmp_path):
    fresh_db = tmp_path / "fresh.db"
    upgraded_db = tmp_path / "upgraded.db"
    kb.init_db(fresh_db)
    kb.init_db(upgraded_db)
    with kbc.connect_closing(upgraded_db) as conn:
        # Simulate pre-upgrade task_runs table (missing acked_comment_id) and re-run migration.
        with kb.write_txn(conn):
            cols = [r["name"] for r in conn.execute("PRAGMA table_info(task_runs)").fetchall()]
            assert cols[-1] == "acked_comment_id"
            conn.execute("ALTER TABLE task_runs DROP COLUMN acked_comment_id")
        kbc._migrate_add_optional_columns(conn)
        upgraded_cols = [r["name"] for r in conn.execute("PRAGMA table_info(task_runs)").fetchall()]
    with kbc.connect_closing(fresh_db) as conn:
        fresh_cols = [r["name"] for r in conn.execute("PRAGMA table_info(task_runs)").fetchall()]
    assert fresh_cols == upgraded_cols


@pytest.mark.parametrize("telemetry_author", ["default", "neo", "kepler-gpu-pool"])
def test_telemetry_kind_comments_never_cause_stale_input_rev_on_complete(
    board_env, monkeypatch, telemetry_author
):
    """Explicit kind='telemetry' comments from default, neo, or kepler-gpu-pool
    posted mid-run must NEVER drift input_rev or block kanban_complete."""
    _, db_path = board_env
    with kbc.connect_closing(db_path) as conn:
        tid = kb.create_task(conn, title="gpu train wave", body="run stage 1", assignee="kepler")
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None and claimed.current_run_id is not None
        run_id = claimed.current_run_id
        rev_at_claim = kbrr.compute_input_rev(conn, tid)

        cid = kb.add_comment(
            conn,
            tid,
            author=telemetry_author,
            body="heartbeat telemetry: shard 4/10 uploaded, GPU util 98%",
            kind="telemetry",
        )
        assert cid > 0
        stored = kb.list_comments(conn, tid)
        assert len(stored) == 1 and stored[0].kind == "telemetry"
        assert kbrr.compute_input_rev(conn, tid) == rev_at_claim

    # Even without any steer delivery or kanban_show call, kanban_complete succeeds.
    _pin_worker_env(monkeypatch, tid, run_id, "kepler")
    out = json.loads(kt._handle_complete({"summary": "stage 1 complete"}))
    assert out["ok"] is True

    with kbc.connect_closing(db_path) as conn:
        assert kb.get_task(conn, tid).status == "done"
        receipts = kbrr.list_result_receipts(conn, tid)
        assert len(receipts) == 1 and receipts[0].input_rev == rev_at_claim


def test_combined_mid_run_telemetry_kind_burst_via_cli_and_tool_allows_complete(
    board_env, monkeypatch, capsys
):
    """Mid-run telemetry comments from default, neo, and kepler-gpu-pool posted via
    CLI --kind telemetry and kanban_comment(kind='telemetry') never block completion."""
    import argparse
    from hermes_cli import kanban as cli_kanban
    from hermes_cli import kanban_parser

    _, db_path = board_env
    with kbc.connect_closing(db_path) as conn:
        tid = kb.create_task(conn, title="combined burst", body="train", assignee="kepler")
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None and claimed.current_run_id is not None
        run_id = claimed.current_run_id
        rev_at_claim = kbrr.compute_input_rev(conn, tid)

    root_parser = argparse.ArgumentParser()
    parser = kanban_parser.build_parser(root_parser.add_subparsers())
    for author, msg in [
        ("default", "ops watch: pod healthy"),
        ("neo", "morning brief telemetry snapshot"),
        ("kepler-gpu-pool", "JOB EXITED j_123 rc=0"),
    ]:
        ns = parser.parse_args(["comment", tid, "--author", author, "--kind", "telemetry", msg])
        assert ns.kind == "telemetry"
        assert cli_kanban._cmd_comment(ns) == 0

    # Also post a kind='telemetry' comment via the kanban_comment tool as 'neo'.
    monkeypatch.setenv("HERMES_PROFILE", "neo")
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_RUN_ID", raising=False)
    monkeypatch.setattr(kt, "_is_dispatcher_owned_worker", lambda: False)
    monkeypatch.setattr(kt, "owned_kanban_task", lambda: None)
    tool_comment = json.loads(
        kt._handle_comment({"task_id": tid, "body": "tool telemetry note", "kind": "telemetry"})
    )
    assert tool_comment["ok"] is True

    with kbc.connect_closing(db_path) as conn:
        comments = kb.list_comments(conn, tid)
        assert len(comments) == 4
        assert all(c.kind == "telemetry" for c in comments)
        assert kbrr.compute_input_rev(conn, tid) == rev_at_claim

    # CLI show --json includes kind field.
    capsys.readouterr()
    show_ns = parser.parse_args(["show", tid, "--json"])
    assert cli_kanban._cmd_show(show_ns) == 0
    show_payload = json.loads(capsys.readouterr().out)
    assert [c["kind"] for c in show_payload["comments"]] == ["telemetry"] * 4

    # Worker completes cleanly without ever needing to re-read telemetry comments.
    _pin_worker_env(monkeypatch, tid, run_id, "kepler")
    out = json.loads(kt._handle_complete({"summary": "completed cleanly"}))
    assert out["ok"] is True


def test_explicit_steer_kind_remains_instructional_even_for_automated_author(
    board_env, monkeypatch
):
    """An explicit kind='steer' comment mutates input_rev even if posted by an
    automated author that would otherwise be excluded under kind='note'."""
    _, db_path = board_env
    with kbc.connect_closing(db_path) as conn:
        tid = kb.create_task(conn, title="explicit steer", body="v1", assignee="kepler")
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None and claimed.current_run_id is not None
        run_id = claimed.current_run_id
        rev0 = kbrr.compute_input_rev(conn, tid)

        kb.add_comment(
            conn, tid, author="kepler-gpu-pool", body="HALT immediately", kind="steer"
        )
        assert kbrr.compute_input_rev(conn, tid) != rev0

        ok, reason = kb.complete_task(
            conn, tid, summary="ignored halt", expected_run_id=run_id, with_reason=True
        )
        assert ok is False and reason == "brief_changed"

    _pin_worker_env(monkeypatch, tid, run_id, "kepler")
    kt._handle_show({})
    done = json.loads(kt._handle_complete({"summary": "honored halt"}))
    assert done["ok"] is True


def test_task_comments_kind_migration_and_backward_compat_schema_parity(tmp_path):
    """Legacy boards lacking task_comments.kind migrate cleanly via ALTER TABLE,
    preserve existing rows as kind='note', match fresh positional schema, and
    do not crash compute_input_rev/list_comments_after even pre-migration."""
    fresh_db = tmp_path / "fresh_comments.db"
    upgraded_db = tmp_path / "upgraded_comments.db"
    kb.init_db(fresh_db)
    kb.init_db(upgraded_db)

    with kbc.connect_closing(upgraded_db) as conn:
        tid = kb.create_task(conn, title="legacy comments", body="v1", assignee="kepler")
        kb.add_comment(conn, tid, author="neo", body="legacy operator note")
        with kb.write_txn(conn):
            cols = [r["name"] for r in conn.execute("PRAGMA table_info(task_comments)").fetchall()]
            assert cols[-1] == "kind"
            conn.execute("ALTER TABLE task_comments DROP COLUMN kind")

        # Even before migration runs, read paths stay fail-safe.
        rev_pre = kbrr.compute_input_rev(conn, tid)
        assert isinstance(rev_pre, str) and len(rev_pre) == 64
        pre_rows = kb.list_comments_after(conn, tid, after_id=0)
        assert len(pre_rows) == 1 and pre_rows[0].kind == "note"

        # Migration adds kind TEXT NOT NULL DEFAULT 'note' and backfills existing rows.
        kbc._migrate_add_optional_columns(conn)
        upgraded_cols = [r["name"] for r in conn.execute("PRAGMA table_info(task_comments)").fetchall()]
        migrated = kb.list_comments(conn, tid)
        assert len(migrated) == 1 and migrated[0].kind == "note"
        assert kbrr.compute_input_rev(conn, tid) == rev_pre

        # New telemetry comment after migration does not mutate input_rev.
        kb.add_comment(conn, tid, author="default", body="post-migration status", kind="telemetry")
        assert kbrr.compute_input_rev(conn, tid) == rev_pre

    with kbc.connect_closing(fresh_db) as conn:
        fresh_cols = [r["name"] for r in conn.execute("PRAGMA table_info(task_comments)").fetchall()]
    assert fresh_cols == upgraded_cols


def test_upgraded_inflight_run_ignores_mid_run_operator_telemetry_kind(board_env, monkeypatch):
    """An upgraded in-flight run (acked_comment_id=NULL) with a pre-upgrade legacy
    input_rev still completes cleanly when default/neo post kind='telemetry' mid-run."""
    _, db_path = board_env
    with kbc.connect_closing(db_path) as conn:
        tid = kb.create_task(conn, title="upgraded telemetry", body="v1", assignee="kepler")
        kb.add_comment(conn, tid, author="kepler-gpu-pool", body="pre-claim pod up")
        legacy_rev = kbrr.compute_input_rev(conn, tid, include_non_instructional=True)
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None and claimed.current_run_id is not None
        run_id = claimed.current_run_id
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE task_runs SET input_rev = ?, acked_comment_id = NULL WHERE id = ?",
                (legacy_rev, run_id),
            )
        kb.add_comment(conn, tid, author="default", body="checkpoint ok", kind="telemetry")
        kb.add_comment(conn, tid, author="neo", body="status poll ok", kind="telemetry")

    _pin_worker_env(monkeypatch, tid, run_id, "kepler")
    out = json.loads(kt._handle_complete({"summary": "finished after upgrade"}))
    assert out["ok"] is True


def test_invalid_comment_kind_rejected_across_db_cli_and_tool(board_env, monkeypatch):
    import argparse
    from hermes_cli import kanban as cli_kanban

    _, db_path = board_env
    with kbc.connect_closing(db_path) as conn:
        tid = kb.create_task(conn, title="bad kind", body="v1", assignee="kepler")
        with pytest.raises(ValueError, match="invalid comment kind"):
            kb.add_comment(conn, tid, author="default", body="hi", kind="bogus")

    ns = argparse.Namespace(task_id=tid, text=["hi"], author="default", max_len=None, kind="bogus")
    assert cli_kanban._cmd_comment(ns) == 2

    monkeypatch.setenv("HERMES_PROFILE", "neo")
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    monkeypatch.setattr(kt, "_is_dispatcher_owned_worker", lambda: False)
    monkeypatch.setattr(kt, "owned_kanban_task", lambda: None)
    err = json.loads(kt._handle_comment({"task_id": tid, "body": "hi", "kind": "bogus"}))
    assert "error" in err and "invalid comment kind" in err["error"]


def test_dashboard_comment_endpoint_persists_kind_and_rejects_invalid(board_env):
    from plugins.kanban.dashboard import plugin_api as api

    _, db_path = board_env
    with kbc.connect_closing(db_path) as conn:
        tid = kb.create_task(conn, title="dash kind", body="v1", assignee="kepler")
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None and claimed.current_run_id is not None
        rev0 = kbrr.compute_input_rev(conn, tid)

    res = api.add_comment(
        tid, api.CommentBody(body="pod metric snapshot", author="default", kind="telemetry"), None
    )
    assert res == {"ok": True}

    with kbc.connect_closing(db_path) as conn:
        comments = kb.list_comments(conn, tid)
        assert len(comments) == 1 and comments[0].kind == "telemetry"
        assert kbrr.compute_input_rev(conn, tid) == rev0

    with pytest.raises(api.HTTPException) as excinfo:
        api.add_comment(tid, api.CommentBody(body="bad", author="default", kind="bogus"), None)
    assert excinfo.value.status_code == 400
