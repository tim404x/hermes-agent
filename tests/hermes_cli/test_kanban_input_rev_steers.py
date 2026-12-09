"""Regression tests for kanban input_rev stability across telemetry comments,
delivered mid-run steers, and clear ``brief_changed`` diagnostics."""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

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
    kt._delivered_comment_ids.clear()
    kt._delivered_show_unacked.clear()
    kt._show_read_receipts.clear()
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

    # Reading comments via direct/MCP kanban_show (outside a Hermes tool batch)
    # does NOT acknowledge mid-call — preventing same-turn completion before the
    # model receives the show payload — and returns a per-read comment_ack_token.
    shown = json.loads(kt._handle_show({}))
    assert any(c["body"] == "check new constraint" for c in shown["comments"])
    ack_token = shown.get("comment_ack_token")
    assert isinstance(ack_token, str) and ack_token

    same_turn_err = json.loads(kt._handle_complete({"summary": "same turn without token"}))
    assert "error" in same_turn_err and "brief_changed" in same_turn_err["error"]

    out = json.loads(
        kt._handle_complete({"summary": "applied new constraint", "comment_ack_token": ack_token})
    )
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

    # Calling kanban_show (even echoing comment_ack_token) MUST NOT swallow the brief edit.
    shown_edit = json.loads(kt._handle_show({}))
    tok = shown_edit.get("comment_ack_token")

    # kanban_complete tool rejects with explicit brief_changed diagnostic.
    tool_res = json.loads(
        kt._handle_complete({"summary": "stale work", **({"comment_ack_token": tok} if tok else {})})
    )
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
        legacy_rev = kbrr.compute_input_rev(conn, tid, include_non_instructional=True)
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None and claimed.current_run_id is not None
        run_id = claimed.current_run_id
        # Simulate an upgraded pre-migration run row (v2 input_rev + acked_comment_id IS NULL).
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE task_runs SET input_rev = ?, acked_comment_id = NULL WHERE id = ?",
                (legacy_rev, run_id),
            )
        # Same-second mid-run steer + telemetry arrive.
        kb.add_comment(conn, tid, author="kepler-gpu-pool", body="NODE DOWN")
        kb.add_comment(conn, tid, author="default", body="finish and report")

    _pin_worker_env(monkeypatch, tid, run_id, "kepler")
    # Reading comments via kanban_show and echoing comment_ack_token acknowledges the steer.
    shown = json.loads(kt._handle_show({}))
    out = json.loads(
        kt._handle_complete({"summary": "finished after upgrade", "comment_ack_token": shown["comment_ack_token"]})
    )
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
    until the steer drains into model-visible messages at a live tool-result tail."""
    from agent.turn_iteration_prep import _deliver_pending_steer_at_tool_tail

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

    # Non-delivery (tail is not a tool result, even with a prior-turn tool row) must NOT
    # insert mid-history, drain, latch, or acknowledge.
    non_tool_tail = [
        {"role": "user", "content": "prior turn"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "old_tc"}]},
        {"role": "tool", "tool_call_id": "old_tc", "content": "prior ok"},
        {"role": "assistant", "content": "prior done"},
        {"role": "user", "content": "work task"},
    ]
    prior_snapshot = list(non_tool_tail)
    assert _deliver_pending_steer_at_tool_tail(agent, non_tool_tail) is False
    assert non_tool_tail == prior_snapshot
    assert agent._pending_steer is not None
    assert agent._turn_steer_delivered is False
    still_blocked = json.loads(kt._handle_complete({"summary": "shipped before tail delivery"}))
    assert "error" in still_blocked and "brief_changed" in still_blocked["error"]

    # Pre-API steer drain appends the steer at the live tool-result tail and confirms ack.
    messages = [
        {"role": "user", "content": "work task"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "tc1"}]},
        {"role": "tool", "tool_call_id": "tc1", "content": "ok"},
    ]
    assert _deliver_pending_steer_at_tool_tail(agent, messages) is True
    assert agent._pending_steer is None
    assert agent._turn_steer_delivered is True
    assert "do not ship yet" in str(messages[-1].get("content", ""))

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
    """Historical immutable receipts computed on origin/main (v2 schema) before
    telemetry exclusion must remain verifiable and adoptable — both unpinned and
    when pinned with expected_input_rev == current_rev."""
    _, db_path = board_env
    # Fixed historical origin/main v2 SHA-256 for board_fixed_v2 / t_fixed_v2 /
    # title='legacy receipt' / body='v1' / assignee='kepler' / comment=('kepler-gpu-pool', 'NODE READY').
    expected_origin_main_v2_rev = "79b2e07349d0f326e27ce2fbc87fdd227a8714a7b92b0c88696d7f7535dbfb10"
    with kbc.connect_closing(db_path) as conn:
        with kb.write_txn(conn):
            conn.execute(
                "INSERT OR REPLACE INTO kanban_receipt_meta (key, value) VALUES ('board_id', 'board_fixed_v2')"
            )
        tid = kb.create_task(conn, title="legacy receipt", body="v1", assignee="kepler")
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET id = 't_fixed_v2' WHERE id = ?", (tid,))
            conn.execute("UPDATE task_events SET task_id = 't_fixed_v2' WHERE task_id = ?", (tid,))
        tid = "t_fixed_v2"
        kb.add_comment(conn, tid, author="kepler-gpu-pool", body="NODE READY")
        legacy_rev = kbrr.compute_input_rev(conn, tid, include_non_instructional=True)
        assert legacy_rev == expected_origin_main_v2_rev
        new_rev = kbrr.compute_input_rev(conn, tid)
        assert legacy_rev != new_rev

        claimed = kb.claim_task(conn, tid)
        assert claimed is not None and claimed.current_run_id is not None
        run_id = claimed.current_run_id
        # Persist a genuine immutable receipt under the historical origin/main v2 rev.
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

        # Pinned expected_input_rev == current_rev also adopts the compatible legacy receipt.
        dry = kbrr.adopt_result_receipt(
            conn, tid, expected_input_rev=new_rev, expected_run_id=run_id, dry_run=True
        )
        assert dry is not None and dry.input_rev == expected_origin_main_v2_rev

        adopted = kbrr.adopt_result_receipt(conn, tid, expected_run_id=run_id)
        assert adopted is not None
        assert adopted.input_rev == expected_origin_main_v2_rev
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
            assert "acked_comment_id" in cols
            conn.execute("ALTER TABLE task_runs DROP COLUMN acked_comment_id")
        kbc._migrate_add_optional_columns(conn)
        upgraded_cols = [r["name"] for r in conn.execute("PRAGMA table_info(task_runs)").fetchall()]
    with kbc.connect_closing(fresh_db) as conn:
        fresh_cols = [r["name"] for r in conn.execute("PRAGMA table_info(task_runs)").fetchall()]
    assert set(fresh_cols) == set(upgraded_cols)
    assert "acked_comment_id" in upgraded_cols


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
    shown = json.loads(kt._handle_show({}))
    done = json.loads(
        kt._handle_complete({"summary": "honored halt", "comment_ack_token": shown["comment_ack_token"]})
    )
    assert done["ok"] is True


def test_task_comments_kind_migration_and_backward_compat_schema_parity(tmp_path):
    """Legacy boards lacking task_comments.kind migrate cleanly via ALTER TABLE,
    preserve existing rows as kind='note', match fresh schema columns, and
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
            assert "kind" in cols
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
    assert set(fresh_cols) == set(upgraded_cols)
    assert "kind" in upgraded_cols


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
    from types import SimpleNamespace
    from plugins.kanban.dashboard import plugin_api as api

    _, db_path = board_env
    with kbc.connect_closing(db_path) as conn:
        tid = kb.create_task(conn, title="dash kind", body="v1", assignee="kepler")
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None and claimed.current_run_id is not None
        rev0 = kbrr.compute_input_rev(conn, tid)

    req = SimpleNamespace(state=SimpleNamespace())
    res = api.add_comment(
        tid, api.CommentBody(body="pod metric snapshot", author="default", kind="telemetry"), req, None
    )
    assert res == {"ok": True}

    with kbc.connect_closing(db_path) as conn:
        comments = kb.list_comments(conn, tid)
        assert len(comments) == 1 and comments[0].kind == "telemetry"
        assert kbrr.compute_input_rev(conn, tid) == rev0

    with pytest.raises(api.HTTPException) as excinfo:
        api.add_comment(tid, api.CommentBody(body="bad", author="default", kind="bogus"), req, None)
    assert excinfo.value.status_code == 400


def test_post_tool_batch_steer_drain_acknowledges_kanban_comment(board_env, monkeypatch):
    """When a comment arrives during tool execution, the post-tool batch finalizer
    (apply_pending_steer_to_tool_results) appends the steer to model-visible
    messages AND confirms the kanban comment acknowledgment so kanban_complete
    succeeds without needing an intervening kanban_show or pre-API drain."""
    from agent.agent_runtime_helpers import apply_pending_steer_to_tool_results

    class _PostToolAgent:
        def __init__(self):
            self._pending_steer: list[str] = []
            self._turn_steer_delivered = False
            self._notice_work = None

        def steer(self, text: str) -> bool:
            self._pending_steer.append(text)
            return True

        def _drain_pending_steer(self) -> str:
            out = "\n".join(self._pending_steer)
            self._pending_steer.clear()
            return out

    _, db_path = board_env
    with kbc.connect_closing(db_path) as conn:
        tid = kb.create_task(conn, title="post tool drain", body="v1", assignee="kepler")
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None and claimed.current_run_id is not None
        run_id = claimed.current_run_id

    _pin_worker_env(monkeypatch, tid, run_id, "kepler")
    agent = _PostToolAgent()
    assert kt.inject_new_comments_from_env(agent) is False

    with kbc.connect_closing(db_path) as conn:
        kb.add_comment(conn, tid, author="neo", body="switch to fp16")

    kt._comment_poll_last_attempt = 0.0
    assert kt.inject_new_comments_from_env(agent) is True

    # Before drain: completion is still blocked.
    err = json.loads(kt._handle_complete({"summary": "too early"}))
    assert "error" in err and "brief_changed" in err["error"]

    # Normal post-tool batch drain appends steer to messages and confirms ack.
    messages = [
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "name": "terminal", "content": "ok"},
    ]
    apply_pending_steer_to_tool_results(agent, messages, num_tool_msgs=1)
    assert agent._turn_steer_delivered is True
    assert any("switch to fp16" in str(m.get("content", "")) for m in messages)

    out = json.loads(kt._handle_complete({"summary": "switched to fp16"}))
    assert out["ok"] is True


def test_unrelated_redirect_does_not_acknowledge_unread_kanban_steer(board_env, monkeypatch):
    """An unrelated redirect that does not contain the queued Kanban steer text
    must NOT acknowledge the unread Kanban comment."""
    class _RedirectAgent:
        def __init__(self):
            self._pending_steer: list[str] = []

        def steer(self, text: str) -> bool:
            self._pending_steer.append(text)
            return True

        def _drain_pending_steer(self) -> str:
            out = "\n".join(self._pending_steer)
            self._pending_steer.clear()
            return out

    _, db_path = board_env
    with kbc.connect_closing(db_path) as conn:
        tid = kb.create_task(conn, title="redirect isolation", body="v1", assignee="kepler")
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None and claimed.current_run_id is not None
        run_id = claimed.current_run_id

    _pin_worker_env(monkeypatch, tid, run_id, "kepler")
    agent = _RedirectAgent()
    assert kt.inject_new_comments_from_env(agent) is False

    with kbc.connect_closing(db_path) as conn:
        kb.add_comment(conn, tid, author="neo", body="DO NOT SHIP yet")

    kt._comment_poll_last_attempt = 0.0
    assert kt.inject_new_comments_from_env(agent) is True

    # Unrelated user redirect lands while the Kanban steer is still queued.
    assert kt.confirm_delivered_comment_steers(agent, delivered_text="unrelated redirect text") is False
    err = json.loads(kt._handle_complete({"summary": "shipped anyway"}))
    assert "error" in err and "brief_changed" in err["error"]

    # Once the actual Kanban steer text is delivered, completion succeeds.
    delivered = agent._drain_pending_steer()
    assert kt.confirm_delivered_comment_steers(agent, delivered_text=delivered) is True
    done = json.loads(kt._handle_complete({"summary": "honored hold"}))
    assert done["ok"] is True


def test_same_batch_kanban_show_and_complete_refused_and_spilled_show_not_acked(
    board_env, monkeypatch
):
    """Inside a tool_executor batch:
    1) kanban_show + kanban_complete in the same batch must reject completion
       because the model has not seen the show result yet;
    2) if per-result or aggregate turn budgeting spills kanban_show to a preview,
       confirm_delivered_kanban_shows must NOT acknowledge the unread comments;
    3) once an untruncated kanban_show survives budgeting, completion succeeds."""
    from tools.results import BudgetConfig, enforce_turn_budget

    _, db_path = board_env
    with kbc.connect_closing(db_path) as conn:
        tid = kb.create_task(conn, title="batch show", body="x" * 600, assignee="kepler")
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None and claimed.current_run_id is not None
        run_id = claimed.current_run_id
        kb.add_comment(conn, tid, author="neo", body="do not ship until checked")

    _pin_worker_env(monkeypatch, tid, run_id, "kepler")

    # 1) Same batch: kanban_show then kanban_complete -> refused.
    with kt.defer_kanban_show_ack():
        show_json = kt._handle_show({})
        same_batch_err = json.loads(kt._handle_complete({"summary": "premature"}))
        assert "error" in same_batch_err and "brief_changed" in same_batch_err["error"]

        # 2) Aggregate turn budget spills kanban_show -> still NOT acknowledged.
        spilled_batch = [
            {"role": "tool", "tool_call_id": "s1", "name": "kanban_show", "content": show_json},
            {"role": "tool", "tool_call_id": "s2", "name": "terminal", "content": "y" * 2000},
        ]
        tight_budget = BudgetConfig(default_result_size=100_000, turn_budget=500)
        enforce_turn_budget(spilled_batch, env=None, config=tight_budget)
        assert show_json not in spilled_batch[0]["content"]
        assert kt.confirm_delivered_kanban_shows(spilled_batch) is False

    still_err = json.loads(kt._handle_complete({"summary": "still unread"}))
    assert "error" in still_err and "brief_changed" in still_err["error"]

    # 3) Next turn: kanban_show survives budgeting intact -> acknowledged after batch.
    with kt.defer_kanban_show_ack():
        show_json2 = kt._handle_show({})
        intact_batch = [
            {"role": "tool", "tool_call_id": "s3", "name": "kanban_show", "content": show_json2},
        ]
        assert kt.confirm_delivered_kanban_shows(intact_batch) is True

    done = json.loads(kt._handle_complete({"summary": "checked and done"}))
    assert done["ok"] is True


def test_same_profile_explicit_steer_delivers_and_blocks_while_telemetry_skips_steer(
    board_env, monkeypatch
):
    """Explicit kind='steer' takes precedence over author==assignee (both for
    input_rev and live steering); explicit kind='telemetry' never interrupts
    the worker as an operator steer."""
    _, db_path = board_env
    with kbc.connect_closing(db_path) as conn:
        tid = kb.create_task(conn, title="same profile steer", body="v1", assignee="kepler")
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None and claimed.current_run_id is not None
        run_id = claimed.current_run_id
        rev0 = kbrr.compute_input_rev(conn, tid)

    _pin_worker_env(monkeypatch, tid, run_id, "kepler")
    agent = _FakeAgent()
    assert kt.inject_new_comments_from_env(agent) is False

    # Explicit telemetry from another author does NOT trigger live steer or drift input_rev.
    with kbc.connect_closing(db_path) as conn:
        kb.add_comment(conn, tid, author="neo", body="gpu temp 65C", kind="telemetry")
        assert kbrr.compute_input_rev(conn, tid) == rev0

    kt._comment_poll_last_attempt = 0.0
    assert kt.inject_new_comments_from_env(agent) is False
    assert agent.steers == []

    # Same-profile explicit kind='steer' DOES drift input_rev and DOES deliver!
    with kbc.connect_closing(db_path) as conn:
        kb.add_comment(conn, tid, author="kepler", body="URGENT: use seed=42", kind="steer")
        assert kbrr.compute_input_rev(conn, tid) != rev0

    err = json.loads(kt._handle_complete({"summary": "ignored same-profile steer"}))
    assert "error" in err and "brief_changed" in err["error"]

    kt._comment_poll_last_attempt = 0.0
    assert kt.inject_new_comments_from_env(agent) is True
    assert any("URGENT: use seed=42" in s for s in agent.steers)

    done = json.loads(kt._handle_complete({"summary": "used seed=42"}))
    assert done["ok"] is True


def test_legacy_receipt_adoption_honors_explicit_kinds_and_post_completion_telemetry(
    board_env
):
    """Legacy receipt adoption must:
    - reject adoption when a post-receipt dispatcher comment has kind='steer';
    - still adopt when a post-receipt neo comment has kind='telemetry';
    - still adopt a pre-upgrade receipt that hashed one ops-watch note even after
      a second ops-watch note arrives post-completion."""
    _, db_path = board_env
    with kbc.connect_closing(db_path) as conn:
        # Case 1: post-receipt dispatcher kind='steer' invalidates adoption.
        tid1 = kb.create_task(conn, title="receipt steer", body="v1", assignee="kepler")
        c1 = kb.claim_task(conn, tid1)
        assert c1 is not None and c1.current_run_id is not None
        assert kb.complete_task(conn, tid1, summary="done", expected_run_id=c1.current_run_id) is True
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status = 'ready', completed_at = NULL WHERE id = ?", (tid1,))
        kb.add_comment(conn, tid1, author="dispatcher", body="redo with new flag", kind="steer")
        assert kbrr.adopt_result_receipt(conn, tid1) is None

        # Case 2: pre-upgrade receipt with 1 ops-watch note + post-completion ops-watch + neo telemetry.
        import time as _time
        tid2 = kb.create_task(conn, title="receipt telemetry", body="v1", assignee="kepler")
        kb.add_comment(conn, tid2, author="ops-watch", body="pre-completion heartbeat")
        legacy_rev = kbrr.compute_input_rev(conn, tid2, include_non_instructional=True)
        c2 = kb.claim_task(conn, tid2)
        assert c2 is not None and c2.current_run_id is not None
        run_id2 = c2.current_run_id
        prepared2 = kbrr.prepare_completion_artifacts(conn, tid2, None)
        now_ts = int(_time.time())
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE task_runs SET input_rev = ?, acked_comment_id = NULL, ended_at = ?, "
                "status = 'done', outcome = 'completed' WHERE id = ?",
                (legacy_rev, now_ts, run_id2),
            )
            conn.execute(
                "UPDATE tasks SET status = 'ready', current_run_id = NULL, claim_lock = NULL WHERE id = ?",
                (tid2,),
            )
            receipt, _ = kbrr.build_and_persist_receipt_in_txn(
                conn,
                task_id=tid2,
                input_rev=legacy_rev,
                run_id=run_id2,
                result="done",
                event_summary="done",
                handoff_summary="done",
                metadata=None,
                verified_cards=[],
                prepared=prepared2,
                now=now_ts,
            )
        kb.add_comment(conn, tid2, author="ops-watch", body="post-completion heartbeat")
        kb.add_comment(conn, tid2, author="neo", body="telemetry check", kind="telemetry")
        adopted = kbrr.adopt_result_receipt(conn, tid2)
        assert adopted is not None and adopted.completion_id == receipt.completion_id


def test_upgraded_run_same_second_burst_over_16_comments_finds_claim_boundary(
    board_env, monkeypatch
):
    """With 1 pre-claim ops-watch note, then a post-claim neo steer + 18 ops-watch
    notes ALL pinned to the exact same second as started_at, _legacy_claim_boundary
    must not truncate at 16 rows: steer delivers and completion succeeds."""
    _, db_path = board_env
    pinned_ts = 1_796_500_000
    with kbc.connect_closing(db_path) as conn:
        tid = kb.create_task(conn, title="same-second burst", body="v1", assignee="kepler")
        with kb.write_txn(conn):
            conn.execute(
                "INSERT INTO task_comments (task_id, author, body, created_at, kind) VALUES (?, ?, ?, ?, 'note')",
                (tid, "ops-watch", "pre-claim note", pinned_ts),
            )
        legacy_rev = kbrr.compute_input_rev(conn, tid, include_non_instructional=True)
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None and claimed.current_run_id is not None
        run_id = claimed.current_run_id
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE task_runs SET input_rev = ?, acked_comment_id = NULL, started_at = ? WHERE id = ?",
                (legacy_rev, pinned_ts, run_id),
            )
            conn.execute(
                "INSERT INTO task_comments (task_id, author, body, created_at, kind) VALUES (?, ?, ?, ?, 'note')",
                (tid, "neo", "critical mid-burst steer", pinned_ts),
            )
            for i in range(18):
                conn.execute(
                    "INSERT INTO task_comments (task_id, author, body, created_at, kind) VALUES (?, ?, ?, ?, 'note')",
                    (tid, "ops-watch", f"burst telemetry {i}", pinned_ts),
                )

    _pin_worker_env(monkeypatch, tid, run_id, "kepler")
    agent = _FakeAgent()
    assert kt.inject_new_comments_from_env(agent) is True
    assert any("critical mid-burst steer" in s for s in agent.steers)

    done = json.loads(kt._handle_complete({"summary": "handled burst steer"}))
    assert done["ok"] is True


def test_bulk_done_plus_assignee_preserves_brief_changed_and_unwitnessed_run_diagnostics(
    board_env, monkeypatch, capsys
):
    """1) Bulk PATCH with status='done' + assignee (RuntimeError or ValueError)
       accumulates errors so brief_changed is not overwritten and later ops
       like priority still apply.
       2) Active run with input_rev=NULL surfaces unwitnessed_run across tool, CLI,
       and dashboard."""
    import argparse
    from hermes_cli import kanban as cli_kanban
    from plugins.kanban.dashboard import plugin_api as api

    _, db_path = board_env
    with kbc.connect_closing(db_path) as conn:
        tid = kb.create_task(conn, title="bulk err", body="v1", assignee="kepler")
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None and claimed.current_run_id is not None
        kb.add_comment(conn, tid, author="neo", body="wait")

    bulk_res = api.bulk_update(
        api.BulkTaskBody(ids=[tid], status="done", assignee="atlas"), None
    )
    entry = bulk_res["results"][0]
    assert entry["ok"] is False
    assert "brief_changed" in entry["error"]

    # Whitespace assignee raises ValueError in profiles.py; bulk PATCH must catch
    # ValueError alongside RuntimeError so BOTH messages survive AND priority applies.
    bulk_val_res = api.bulk_update(
        api.BulkTaskBody(ids=[tid], status="done", assignee=" ", priority=7), None
    )
    val_entry = bulk_val_res["results"][0]
    assert val_entry["ok"] is False
    assert "brief_changed" in val_entry["error"]
    assert "empty" in val_entry["error"].lower()
    with kbc.connect_closing(db_path) as conn:
        assert kb.get_task(conn, tid).priority == 7

    # unwitnessed_run across tool, CLI, and dashboard.
    with kbc.connect_closing(db_path) as conn:
        tid2 = kb.create_task(conn, title="unwitnessed", body="v1", assignee="kepler")
        c2 = kb.claim_task(conn, tid2)
        assert c2 is not None and c2.current_run_id is not None
        run_id2 = c2.current_run_id
        with kb.write_txn(conn):
            conn.execute("UPDATE task_runs SET input_rev = NULL WHERE id = ?", (run_id2,))

    _pin_worker_env(monkeypatch, tid2, run_id2, "kepler")
    tool_err = json.loads(kt._handle_complete({"summary": "done"}))
    assert "error" in tool_err and "unwitnessed_run" in tool_err["error"]

    capsys.readouterr()
    cli_rc = cli_kanban._cmd_complete(
        argparse.Namespace(
            task_ids=[tid2], summary="done", result=None, metadata=None,
            force=True, artifact=None, created_card=None,
        )
    )
    assert cli_rc != 0
    assert "unwitnessed_run" in capsys.readouterr().err

    with pytest.raises(api.HTTPException) as excinfo:
        api.update_task(tid2, api.UpdateTaskBody(status="done"), None)
    assert excinfo.value.status_code == 409
    assert "unwitnessed_run" in str(excinfo.value.detail)


def test_substring_steer_collision_via_begin_iteration_does_not_ack_unread_second_steer(
    board_env, monkeypatch
):
    """Queueing 'ship nothing' then 'ship' from the same author must NOT let
    delivering only the first redirect acknowledge the second via substring match."""
    from types import SimpleNamespace
    from agent.turn_iteration_prep import begin_iteration

    class _RedirectSteerAgent:
        def __init__(self):
            self._pending_steer: list[str] = []
            self._pending_redirect: str | None = None
            self._turn_steer_delivered = False
            self._notice_work = None
            self._interrupt_requested = False
            self._checkpoint_mgr = SimpleNamespace(new_turn=lambda: None)
            self.max_iterations = 10
            self.quiet_mode = True
            self.session_id = "s-sub"
            self.platform = "kanban"
            self._budget_grace_call = False
            self.iteration_budget = SimpleNamespace(consume=lambda: True, used=0, max_total=10)

        def _touch_activity(self, *_a, **_kw):
            pass

        def steer(self, text: str) -> bool:
            self._pending_steer.append(text)
            return True

        def _drain_pending_steer(self) -> str:
            out = "\n".join(self._pending_steer)
            self._pending_steer.clear()
            return out

        def _drain_pending_redirect(self):
            text = self._pending_redirect
            self._pending_redirect = None
            return text

        def _strip_think_blocks(self, text: str) -> str:
            return text

        def _persist_session(self, *_a, **_kw):
            pass

    _, db_path = board_env
    with kbc.connect_closing(db_path) as conn:
        tid = kb.create_task(conn, title="substr steer", body="v1", assignee="kepler")
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None and claimed.current_run_id is not None
        run_id = claimed.current_run_id

    _pin_worker_env(monkeypatch, tid, run_id, "kepler")
    agent = _RedirectSteerAgent()
    assert kt.inject_new_comments_from_env(agent) is False

    # Poll #1: "ship nothing" -> moved into pending redirect.
    with kbc.connect_closing(db_path) as conn:
        kb.add_comment(conn, tid, author="neo", body="ship nothing")
    kt._comment_poll_last_attempt = 0.0
    assert kt.inject_new_comments_from_env(agent) is True
    agent._pending_redirect = agent._drain_pending_steer()

    # Poll #2: "ship" (substring of "ship nothing") stays queued, NOT delivered yet.
    with kbc.connect_closing(db_path) as conn:
        kb.add_comment(conn, tid, author="neo", body="ship")
    kt._comment_poll_last_attempt = 0.0
    assert kt.inject_new_comments_from_env(agent) is True

    # Deliver ONLY the first redirect through real begin_iteration.
    messages = [{"role": "user", "content": "start"}]
    begin_iteration(
        agent,
        messages=messages,
        conversation_history=[],
        original_user_message="start",
        api_call_count=0,
        interrupted=False,
        _turn_exit_reason=None,
    )

    # Second steer ("ship") was NOT delivered -> completion MUST still fail with brief_changed!
    err = json.loads(kt._handle_complete({"summary": "premature"}))
    assert "error" in err and "brief_changed" in err["error"]

    # Once the second steer actually delivers, completion succeeds.
    delivered2 = agent._drain_pending_steer()
    assert kt.confirm_delivered_comment_steers(agent, delivered_text=delivered2) is True
    done = json.loads(kt._handle_complete({"summary": "after both steers"}))
    assert done["ok"] is True


def test_dropped_earlier_steer_prevents_later_steer_from_acknowledging_unread_gap(
    board_env, monkeypatch
):
    """If steer A is queued then dropped unread (e.g. hard cancel or turn boundary)
    and later steer B is delivered, acknowledging B must NOT jump acked_comment_id
    across A — kanban_complete must still fail with brief_changed."""
    class _QueuedAgent:
        def __init__(self):
            self._pending: list[str] = []

        def steer(self, text: str) -> bool:
            self._pending.append(text)
            return True

        def _drain_pending_steer(self) -> str:
            out = "\n".join(self._pending)
            self._pending.clear()
            return out

    _, db_path = board_env
    with kbc.connect_closing(db_path) as conn:
        tid = kb.create_task(conn, title="gap steer", body="v1", assignee="kepler")
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None and claimed.current_run_id is not None
        run_id = claimed.current_run_id

    _pin_worker_env(monkeypatch, tid, run_id, "kepler")
    agent = _QueuedAgent()
    assert kt.inject_new_comments_from_env(agent) is False

    # Steer A queued then dropped unread (never confirmed).
    with kbc.connect_closing(db_path) as conn:
        cid_a = kb.add_comment(conn, tid, author="neo", body="critical rule A")
    kt._comment_poll_last_attempt = 0.0
    assert kt.inject_new_comments_from_env(agent) is True
    dropped_a = agent._drain_pending_steer()
    assert "critical rule A" in dropped_a

    # Steer B queued AND delivered.
    with kbc.connect_closing(db_path) as conn:
        cid_b = kb.add_comment(conn, tid, author="neo", body="note B")
    kt._comment_poll_last_attempt = 0.0
    assert kt.inject_new_comments_from_env(agent) is True
    delivered_b = agent._drain_pending_steer()
    assert "note B" in delivered_b

    # Confirming B alone cannot advance past unread A.
    assert kt.confirm_delivered_comment_steers(agent, delivered_text=delivered_b) is False
    with kbc.connect_closing(db_path) as conn:
        acked = kbrr.run_acked_comment_id(conn, tid, run_id)
        assert acked is not None and acked < cid_a

    err = json.loads(kt._handle_complete({"summary": "skipped A"}))
    assert "error" in err and "brief_changed" in err["error"]

    # Once A is also delivered (contiguous {A, B}), watermark advances cleanly past B.
    assert kt.confirm_delivered_comment_steers(agent, delivered_text=dropped_a) is True
    with kbc.connect_closing(db_path) as conn:
        assert kbrr.run_acked_comment_id(conn, tid, run_id) == cid_b
    done = json.loads(kt._handle_complete({"summary": "handled A and B"}))
    assert done["ok"] is True


def test_steer_drain_race_inside_agent_steer_still_acknowledges(board_env, monkeypatch):
    """If another thread drains and confirms the steer text between agent.steer()
    publication and return, the pre-registered delivery ticket still matches."""
    class _RacyDrainAgent:
        def __init__(self):
            self.drained_confirmed = False

        def steer(self, text: str) -> bool:
            # Simulate concurrent drain firing immediately upon publication before steer() returns.
            self.drained_confirmed = kt.confirm_delivered_comment_steers(self, delivered_text=text)
            return True

        def _drain_pending_steer(self) -> str:
            return ""

    _, db_path = board_env
    with kbc.connect_closing(db_path) as conn:
        tid = kb.create_task(conn, title="racy steer", body="v1", assignee="kepler")
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None and claimed.current_run_id is not None
        run_id = claimed.current_run_id
        kb.add_comment(conn, tid, author="neo", body="immediate drain steer")

    _pin_worker_env(monkeypatch, tid, run_id, "kepler")
    agent = _RacyDrainAgent()
    kt._comment_poll_last_attempt = 0.0
    assert kt.inject_new_comments_from_env(agent) is True
    assert agent.drained_confirmed is True

    done = json.loads(kt._handle_complete({"summary": "race-safe"}))
    assert done["ok"] is True


def test_unrelated_batch_finalizer_does_not_clear_parent_pending_kanban_show(
    board_env, monkeypatch
):
    """An unrelated inner/sibling tool batch finalizing between a parent's
    kanban_show and the parent's finalization must NOT discard the parent's pending ack."""
    _, db_path = board_env
    with kbc.connect_closing(db_path) as conn:
        tid = kb.create_task(conn, title="batch isolation", body="v1", assignee="kepler")
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None and claimed.current_run_id is not None
        run_id = claimed.current_run_id
        kb.add_comment(conn, tid, author="neo", body="check before ship")

    _pin_worker_env(monkeypatch, tid, run_id, "kepler")

    with kt.defer_kanban_show_ack(inherit=False) as parent_batch:
        show_json = kt._handle_show({})
        # Unrelated batch (e.g. delegated child's terminal-only batch) runs and finalizes.
        with kt.defer_kanban_show_ack(inherit=False) as child_batch:
            child_msgs = [{"role": "tool", "tool_call_id": "c1", "name": "terminal", "content": "ok"}]
            assert kt.confirm_delivered_kanban_shows(child_msgs, show_ack_batch=child_batch) is False

        # Parent batch still owns its intact show entry and acknowledges it cleanly.
        parent_msgs = [{"role": "tool", "tool_call_id": "p1", "name": "kanban_show", "content": show_json}]
        assert kt.confirm_delivered_kanban_shows(parent_msgs, show_ack_batch=parent_batch) is True

    done = json.loads(kt._handle_complete({"summary": "parent batch ack survived"}))
    assert done["ok"] is True


def test_timed_out_kanban_show_finishing_after_batch_exit_never_acknowledges(
    board_env, monkeypatch
):
    """A worker thread that inherited a batch's ContextVar and finishes AFTER the
    batch timed out and exited must NOT acknowledge unread comments or issue a token."""
    import contextvars

    _, db_path = board_env
    with kbc.connect_closing(db_path) as conn:
        tid = kb.create_task(conn, title="late show", body="v1", assignee="kepler")
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None and claimed.current_run_id is not None
        run_id = claimed.current_run_id
        kb.add_comment(conn, tid, author="neo", body="late timeout steer")

    _pin_worker_env(monkeypatch, tid, run_id, "kepler")

    with kt.defer_kanban_show_ack(inherit=False):
        worker_ctx = contextvars.copy_context()

    # Batch is now closed (simulating timeout abandonment). Worker finally finishes late.
    late_payload = json.loads(worker_ctx.run(kt._handle_show, {}))
    assert "comment_ack_token" not in late_payload

    err = json.loads(kt._handle_complete({"summary": "must stay blocked"}))
    assert "error" in err and "brief_changed" in err["error"]


def test_real_tool_executor_batch_enforces_show_deferral_budget_spill_and_next_turn_ack(
    board_env, tmp_path, monkeypatch
):
    """Drive actual execute_tool_calls_sequential with real kanban_show and
    kanban_complete dispatches:
    1) same-batch kanban_show + kanban_complete refuses completion;
    2) spilled kanban_show (aggregate turn budget) leaves completion blocked;
    3) intact kanban_show in its own batch permits completion in the next batch."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch
    from agent.tool_executor import execute_tool_calls_sequential
    from run_agent import AIAgent
    from tools.results import BudgetConfig

    _, db_path = board_env
    with kbc.connect_closing(db_path) as conn:
        tid = kb.create_task(conn, title="real executor batch", body="z" * 600, assignee="kepler")
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None and claimed.current_run_id is not None
        run_id = claimed.current_run_id
        kb.add_comment(conn, tid, author="neo", body="verify via real executor")

    _pin_worker_env(monkeypatch, tid, run_id, "kepler")
    # Isolate the kanban_show deferral + budget-spillover path from live comment
    # steering (which would otherwise deliver the comment via heartbeat/steer).
    monkeypatch.setattr(kt, "inject_new_comments_from_env", lambda _agent: False)

    with (
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
        patch("run_agent._hermes_home", tmp_path),
        patch("agent.model_metadata.fetch_model_metadata", return_value={}),
    ):
        agent = AIAgent(
            api_key="test-key",
            base_url="https://openrouter.ai/api/v1",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )
    agent._flush_messages_to_session_db = MagicMock(return_value=True)
    agent._append_guardrail_observation = MagicMock(side_effect=lambda _n, _a, r, **_kw: r)
    agent._record_file_mutation_result = MagicMock()
    agent._subdirectory_hints.check_tool_call = MagicMock(return_value="")
    agent._tool_result_content_for_active_model = MagicMock(side_effect=lambda _n, r: r)

    def _tc(call_id: str, name: str, args: dict):
        return SimpleNamespace(
            id=call_id,
            type="function",
            function=SimpleNamespace(name=name, arguments=json.dumps(args)),
        )

    def _real_dispatch(name: str, args: dict, _task_id=None, **_kw):
        if name == "kanban_show":
            return kt._handle_show(args)
        if name == "kanban_complete":
            return kt._handle_complete(args)
        return "w" * 2000

    # Batch 1: same-batch kanban_show + kanban_complete under tight AGGREGATE turn budget (spills show, keeps error).
    with (
        patch("tools.calls.handle_function_call", side_effect=_real_dispatch),
        patch(
            "agent.tool_executor._budget_for_agent",
            return_value=BudgetConfig(default_result_size=100_000, turn_budget=3000),
        ),
    ):
        messages1: list[dict] = []
        execute_tool_calls_sequential(
            agent,
            SimpleNamespace(tool_calls=[
                _tc("c1", "kanban_show", {}),
                _tc("c2", "kanban_complete", {"summary": "same batch"}),
            ]),
            messages1,
            "exec-batch-1",
        )
    assert "<persisted-output>" in messages1[0]["content"]
    complete_msg1 = json.loads(messages1[1]["content"])
    assert "error" in complete_msg1 and "brief_changed" in complete_msg1["error"]

    # Because kanban_show was spilled by turn_budget, next-turn complete is STILL blocked.
    still_blocked = json.loads(kt._handle_complete({"summary": "after turn-spilled show"}))
    assert "error" in still_blocked and "brief_changed" in still_blocked["error"]

    # Batch 1b: per-result budget spills kanban_show -> STILL blocked.
    with (
        patch("tools.calls.handle_function_call", side_effect=_real_dispatch),
        patch(
            "agent.tool_executor._budget_for_agent",
            return_value=BudgetConfig(default_result_size=100, turn_budget=200_000),
        ),
    ):
        messages1b: list[dict] = []
        execute_tool_calls_sequential(
            agent,
            SimpleNamespace(tool_calls=[_tc("c1b", "kanban_show", {})]),
            messages1b,
            "exec-batch-1b",
        )
    still_blocked_per_result = json.loads(kt._handle_complete({"summary": "after per-result-spilled show"}))
    assert "error" in still_blocked_per_result and "brief_changed" in still_blocked_per_result["error"]

    # Batch 2: intact kanban_show survives generous budget -> auto-acknowledged at batch end.
    with (
        patch("tools.calls.handle_function_call", side_effect=_real_dispatch),
        patch(
            "agent.tool_executor._budget_for_agent",
            return_value=BudgetConfig(default_result_size=100_000, turn_budget=200_000),
        ),
    ):
        messages2: list[dict] = []
        execute_tool_calls_sequential(
            agent,
            SimpleNamespace(tool_calls=[_tc("c3", "kanban_show", {})]),
            messages2,
            "exec-batch-2",
        )

    # Batch 3: subsequent kanban_complete succeeds without needing comment_ack_token.
    with patch("tools.calls.handle_function_call", side_effect=_real_dispatch):
        messages3: list[dict] = []
        execute_tool_calls_sequential(
            agent,
            SimpleNamespace(tool_calls=[_tc("c4", "kanban_complete", {"summary": "intact show done"})]),
            messages3,
            "exec-batch-3",
        )
    complete_msg3 = json.loads(messages3[0]["content"])
    assert complete_msg3["ok"] is True


def test_delegated_child_heartbeat_does_not_poll_or_ack_parent_steer(board_env, monkeypatch):
    """_run_with_activity_heartbeat must propagate delegation ContextVars into the
    heartbeat thread so a delegated child's heartbeat never polls or acknowledges
    its parent worker's kanban steers."""
    import threading
    from agent import tool_executor as te
    from agent.delegation_context import delegated_child_context

    _, db_path = board_env
    with kbc.connect_closing(db_path) as conn:
        tid = kb.create_task(conn, title="child hb", body="v1", assignee="kepler")
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None and claimed.current_run_id is not None
        run_id = claimed.current_run_id
        kb.add_comment(conn, tid, author="neo", body="parent-only steer")

    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(run_id))
    monkeypatch.setenv("HERMES_PROFILE", "kepler")
    monkeypatch.setattr(te, "_TOOL_ACTIVITY_HEARTBEAT_INTERVAL_S", 0.01)

    hb_fired = threading.Event()
    child_saw_delegated: list[bool] = []

    class _ChildAgent:
        def __init__(self):
            self.steers: list[str] = []

        def steer(self, text: str) -> bool:
            self.steers.append(text)
            return True

        def _touch_activity(self, _label: str) -> None:
            child_saw_delegated.append(kt._is_delegated_child_context())
            kt._comment_poll_last_attempt = 0.0
            kt.inject_new_comments_from_env(self)
            hb_fired.set()

    child_agent = _ChildAgent()
    with delegated_child_context():
        te._run_with_activity_heartbeat(
            child_agent,
            "read_file",
            lambda: hb_fired.wait(timeout=2.0),
        )

    assert hb_fired.is_set()
    assert child_saw_delegated and all(child_saw_delegated)
    assert child_agent.steers == []
    # Even if confirm_delivered_comment_steers is invoked inside child context, it refuses.
    with delegated_child_context():
        assert kt.confirm_delivered_comment_steers(child_agent, delivered_text="parent-only steer") is False


def test_legacy_v2_ops_watch_note_cannot_collide_with_post_upgrade_identical_steer(board_env):
    """A pre-upgrade v2 run/receipt hashing an ops-watch note 'hold rollout' must
    NOT collide with a post-upgrade v3 hash containing an explicit steer 'hold rollout'
    from ops-watch — both completion_attempt and adopt_result_receipt must refuse."""
    _, db_path = board_env
    with kbc.connect_closing(db_path) as conn:
        tid = kb.create_task(conn, title="v2 v3 collision", body="v1", assignee="kepler")
        kb.add_comment(conn, tid, author="ops-watch", body="hold rollout", kind="note")
        legacy_v2_rev = kbrr.compute_input_rev(conn, tid, include_non_instructional=True)

        claimed = kb.claim_task(conn, tid)
        assert claimed is not None and claimed.current_run_id is not None
        run_id = claimed.current_run_id
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE task_runs SET input_rev = ?, acked_comment_id = NULL WHERE id = ?",
                (legacy_v2_rev, run_id),
            )

        # Post-upgrade explicit steer repeating exact same author + body.
        kb.add_comment(conn, tid, author="ops-watch", body="hold rollout", kind="steer")
        current_v3_rev = kbrr.compute_input_rev(conn, tid)
        assert current_v3_rev != legacy_v2_rev

        attempt, reason = kbrr.completion_attempt(
            conn, tid, expected_run_id=run_id, force=False, with_reason=True
        )
        assert attempt is None and reason == "brief_changed"

        # Legacy receipt adoption must also reject the unread post-receipt steer.
        prepared = kbrr.prepare_completion_artifacts(conn, tid, None)
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE task_runs SET ended_at = 1, status = 'done', outcome = 'completed' WHERE id = ?",
                (run_id,),
            )
            conn.execute(
                "UPDATE tasks SET status = 'ready', current_run_id = NULL, claim_lock = NULL WHERE id = ?",
                (tid,),
            )
            kbrr.build_and_persist_receipt_in_txn(
                conn,
                task_id=tid,
                input_rev=legacy_v2_rev,
                run_id=run_id,
                result="done",
                event_summary="done",
                handoff_summary="done",
                metadata=None,
                verified_cards=[],
                prepared=prepared,
                now=1,
            )
        assert kbrr.adopt_result_receipt(conn, tid) is None


def test_legacy_claim_boundary_recovers_comment_committed_during_lock_wait_after_started_at(
    board_env
):
    """claim_task samples started_at before acquiring the writer lock; a pre-claim
    ops-watch note with created_at > started_at must still recover its exact v2
    boundary and allow completion when no instructional comments follow."""
    _, db_path = board_env
    started_ts = 1_796_500_000
    with kbc.connect_closing(db_path) as conn:
        tid = kb.create_task(conn, title="clock skew", body="v1", assignee="kepler")
        with kb.write_txn(conn):
            conn.execute(
                "INSERT INTO task_comments (task_id, author, body, created_at, kind) VALUES (?, ?, ?, ?, 'note')",
                (tid, "ops-watch", "committed during lock wait", started_ts + 2),
            )
        legacy_v2_rev = kbrr.compute_input_rev(conn, tid, include_non_instructional=True)
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None and claimed.current_run_id is not None
        run_id = claimed.current_run_id
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE task_runs SET input_rev = ?, acked_comment_id = NULL, started_at = ? WHERE id = ?",
                (legacy_v2_rev, started_ts, run_id),
            )

        attempt, reason = kbrr.completion_attempt(
            conn, tid, expected_run_id=run_id, force=False, with_reason=True
        )
        assert attempt is not None and reason is None


def test_live_poll_skips_automated_telemetry_author_notes_while_delivering_explicit_steers(
    board_env, monkeypatch
):
    """Live comment polling uses the shared instructional predicate: ordinary notes
    from automated authors like kepler-gpu-pool never interrupt the worker, while
    explicit kind='steer' from the same author DOES deliver."""
    _, db_path = board_env
    with kbc.connect_closing(db_path) as conn:
        tid = kb.create_task(conn, title="poll filter parity", body="v1", assignee="kepler")
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None and claimed.current_run_id is not None
        run_id = claimed.current_run_id

    _pin_worker_env(monkeypatch, tid, run_id, "kepler")
    agent = _FakeAgent()
    assert kt.inject_new_comments_from_env(agent) is False

    with kbc.connect_closing(db_path) as conn:
        kb.add_comment(conn, tid, author="kepler-gpu-pool", body="pod health ok", kind="note")
    kt._comment_poll_last_attempt = 0.0
    assert kt.inject_new_comments_from_env(agent) is False
    assert agent.steers == []

    with kbc.connect_closing(db_path) as conn:
        kb.add_comment(conn, tid, author="kepler-gpu-pool", body="ABORT POD NOW", kind="steer")
    kt._comment_poll_last_attempt = 0.0
    assert kt.inject_new_comments_from_env(agent) is True
    assert any("ABORT POD NOW" in s for s in agent.steers)


def test_begin_iteration_redirect_acks_only_delivered_steer_not_buffered_non_tail_steer(
    board_env, monkeypatch
):
    """When begin_iteration applies a redirect carrying comment #1 while comment #2 sits
    buffered in _pending_steer: on a non-tool tail, ONLY comment #1 is delivered and acked
    (comment #2 stays buffered and keeps kanban_complete blocked); once a tool tail exists,
    delivering comment #2 unblocks kanban_complete."""
    from agent.interrupt_control import InterruptControlMixin
    from agent.turn_iteration_prep import begin_iteration, _deliver_pending_steer_at_tool_tail

    class _IterAgent(InterruptControlMixin):
        def __init__(self):
            self._pending_steer = None
            self._pending_redirect = None
            self._interrupt_requested = False
            self._interrupt_message = None
            self._tool_interrupt_reason = None
            self._hard_interrupt_requested = threading.Event()
            self._pending_redirect_lock = threading.Lock()
            self._pending_steer_lock = threading.Lock()
            self._steer_cancel_lock = threading.Lock()
            self._model_request_active = threading.Event()
            self._model_request_active.set()
            self._turn_steer_delivered = False
            self._notice_work = None
            self._turn_user_intervened = False
            self._steer_cancels_model_call = True
            self._steer_cancel_debounce_s = 60.0
            self._active_request_abort = None
            self._execution_thread_id = None
            self._current_streamed_assistant_text = ""
            self.max_iterations = 10
            self.quiet_mode = True
            self._budget_grace_call = False
            self._checkpoint_injected_this_iter = False
            self._checkpoint_mgr = SimpleNamespace(new_turn=lambda: None)
            self.iteration_budget = SimpleNamespace(consume=lambda: True, used=0, max_total=10)

        def _strip_think_blocks(self, text: str) -> str:
            return text or ""

        def _touch_activity(self, _label: str) -> None:
            pass

        def _persist_session(self, messages, conversation_history):
            pass

    _, db_path = board_env
    with kbc.connect_closing(db_path) as conn:
        tid = kb.create_task(conn, title="redirect vs tail ack", body="v1", assignee="default")
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None and claimed.current_run_id is not None
        run_id = claimed.current_run_id
        kb.add_comment(conn, tid, author="neo", body="first redirect steer")

    _pin_worker_env(monkeypatch, tid, run_id, "default")
    agent = _IterAgent()

    # Poll comment #1 into _pending_steer and upgrade it to a pending redirect.
    kt._comment_poll_last_attempt = 0.0
    assert kt.inject_new_comments_from_env(agent) is True
    gen = agent._steer_cancel_gen
    if agent._steer_cancel_timer is not None:
        agent._steer_cancel_timer.cancel()
    assert agent._fire_steer_cancel(gen) is True

    # Comment #2 arrives and sits buffered in _pending_steer (NOT in the redirect).
    with kbc.connect_closing(db_path) as conn:
        kb.add_comment(conn, tid, author="neo", body="second buffered steer")
    kt._comment_poll_last_attempt = 0.0
    assert kt.inject_new_comments_from_env(agent) is True
    if agent._steer_cancel_timer is not None:
        agent._steer_cancel_timer.cancel()
    assert agent._pending_redirect is not None and "first redirect steer" in agent._pending_redirect
    assert agent._pending_steer is not None and "second buffered steer" in agent._pending_steer

    # Follow the real redirect retry handshake: preserve the staged redirect while clearing interrupt.
    assert agent.clear_interrupt(preserve_redirect=True) is True

    # Non-tool tail (with prior-turn tool row): begin_iteration delivers & acks comment #1 (redirect),
    # leaves comment #2 buffered & unacked without inserting into the prior turn.
    messages = [
        {"role": "user", "content": "prior turn"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "old_tc"}]},
        {"role": "tool", "tool_call_id": "old_tc", "content": "prior ok"},
        {"role": "assistant", "content": "prior done"},
        {"role": "user", "content": "work task"},
    ]
    verdict = begin_iteration(
        agent,
        messages=messages,
        conversation_history=[],
        original_user_message="work task",
        api_call_count=0,
        interrupted=False,
        _turn_exit_reason=None,
    )
    assert verdict.action == "fallthrough"
    assert agent._pending_redirect is None
    assert agent._pending_steer is not None and "second buffered steer" in agent._pending_steer
    still_blocked = json.loads(kt._handle_complete({"summary": "premature before steer 2"}))
    assert "error" in still_blocked and "brief_changed" in still_blocked["error"]

    # Once a tool result is the live tail, delivering comment #2 acks it and unblocks complete.
    messages.append({"role": "assistant", "content": None, "tool_calls": [{"id": "tc1"}]})
    messages.append({"role": "tool", "tool_call_id": "tc1", "content": "ok"})
    assert _deliver_pending_steer_at_tool_tail(agent, messages) is True
    assert agent._pending_steer is None
    done = json.loads(kt._handle_complete({"summary": "both steers delivered and handled"}))
    assert done["ok"] is True


def _make_turn_loop_agent(tmp_path):
    """Build a minimal offline AIAgent wired for real run_conversation() turn-loop tests."""
    from unittest.mock import MagicMock, patch
    from run_agent import AIAgent

    with (
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
        patch("run_agent._hermes_home", tmp_path),
        patch("agent.model_metadata.fetch_model_metadata", return_value={}),
    ):
        agent = AIAgent(
            api_key="test-key-1234567890",
            base_url="https://openrouter.ai/api/v1",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )
    agent.client = MagicMock()
    agent._cached_system_prompt = "You are helpful."
    agent._use_prompt_caching = False
    agent.tool_delay = 0
    agent.compression_enabled = False
    agent.save_trajectories = False
    agent._steer_cancels_model_call = False
    agent._api_max_retries = 1
    agent._flush_messages_to_session_db = MagicMock(return_value=True)
    agent._persist_session = MagicMock()
    agent._save_trajectory = MagicMock()
    agent._cleanup_task_resources = MagicMock()
    agent.valid_tool_names = {"check_step", "kanban_complete"}
    return agent


def test_turn_end_handed_back_steer_consumed_as_next_turn_prompt_acks_once_on_delivery(
    board_env, tmp_path, monkeypatch
):
    """HANDOFF §3.7 path: an operator comment buffered until turn end is handed back in
    ``pending_steer``, then consumed by ``session_kanban._run_card_turn`` as the next
    turn's initial prompt. Its receipt must NOT be recorded before the model actually
    receives that prompt, must be recorded exactly ONCE upon actual delivery, and must
    unblock ``kanban_complete`` on that follow-up turn."""
    from unittest.mock import patch
    from gateway import session_kanban
    from tests.agent.test_run_agent import _mock_response, _mock_tool_call

    _, db_path = board_env
    with kbc.connect_closing(db_path) as conn:
        tid = kb.create_task(conn, title="handback ack", body="v1", assignee="default")
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None and claimed.current_run_id is not None
        run_id = claimed.current_run_id
        claim_lock = claimed.claim_lock

    _pin_worker_env(monkeypatch, tid, run_id, "default")
    agent = _make_turn_loop_agent(tmp_path)
    # Seed watermark at claim boundary.
    kt._comment_poll_last_attempt = 0.0
    assert kt.inject_new_comments_from_env(agent) is False

    ack_calls: list[tuple[str, int, object, object]] = []
    real_ack = kb.acknowledge_run_comments

    def _spy_ack(conn, task_id, *, run_id, up_to_comment_id=None, witnessed_comment_ids=None):
        ack_calls.append((task_id, run_id, up_to_comment_id, tuple(sorted(witnessed_comment_ids or ()))))
        return real_ack(
            conn,
            task_id,
            run_id=run_id,
            up_to_comment_id=up_to_comment_id,
            witnessed_comment_ids=witnessed_comment_ids,
        )

    monkeypatch.setattr(kb, "acknowledge_run_comments", _spy_ack)
    monkeypatch.setattr(session_kanban, "_bound_claim_is_live", lambda _ctx: True)
    monkeypatch.setattr("agent.turn_stop_gates._kanban_stop_nudge", lambda *_a, **_kw: None)

    seen_wire_prompts: list[list[dict]] = []
    cid_holder: dict[str, int] = {}
    call_idx = 0

    real_inject = kt.inject_new_comments_from_env

    def _fake_api_create(api_kwargs):
        nonlocal call_idx
        call_idx += 1
        seen_wire_prompts.append(list(api_kwargs.get("messages") or []))
        if call_idx == 1:
            # Turn 1 (text-only): operator comment lands mid-API-call and stays buffered until turn end.
            with kbc.connect_closing(db_path) as conn:
                cid_holder["cid"] = kb.add_comment(conn, tid, author="neo", body="verify checksum before finishing")
            kt._comment_poll_last_attempt = 0.0
            assert real_inject(agent) is True
            return _mock_response(content="first turn done", finish_reason="stop")
        if call_idx == 2:
            # Turn 2 iteration 1: BEFORE model response returns, receipt must STILL be unrecorded.
            with kbc.connect_closing(db_path) as conn:
                acked = kbrr.run_acked_comment_id(conn, tid, run_id)
                assert acked is not None and acked < cid_holder["cid"]
            assert ack_calls == []
            # Model sees the handed-back steer as this turn's user prompt and calls a non-terminal tool first.
            assert any(
                m.get("role") == "user" and "verify checksum before finishing" in str(m.get("content", ""))
                for m in seen_wire_prompts[-1]
            )
            return _mock_response(
                content=None,
                tool_calls=[_mock_tool_call("check_step", "{}", "tc_check")],
                finish_reason="tool_calls",
            )
        if call_idx == 3:
            # Turn 2 iteration 2: model now calls kanban_complete.
            return _mock_response(
                content=None,
                tool_calls=[_mock_tool_call("kanban_complete", json.dumps({"summary": "checksum verified"}), "tc_done")],
                finish_reason="tool_calls",
            )
        return _mock_response(content="all done", finish_reason="stop")

    agent._interruptible_api_call = _fake_api_create

    def _fake_tool_dispatch(name, args, _task_id=None, **_kw):
        if name == "check_step":
            # After Turn 2 API call #1 delivered the prompt, acked_comment_id is already live!
            with kbc.connect_closing(db_path) as conn:
                assert kbrr.run_acked_comment_id(conn, tid, run_id) == cid_holder["cid"]
            return "checksum ok"
        if name == "kanban_complete":
            return kt._handle_complete(args)
        return "checksum ok"

    context = {"db": str(db_path), "task_id": tid, "run_id": run_id, "claim_lock": claim_lock}
    with patch("tools.calls.handle_function_call", side_effect=_fake_tool_dispatch):
        # Prevent extra comment polls during tool heartbeat from interfering with our controlled poll.
        monkeypatch.setattr(kt, "inject_new_comments_from_env", lambda _a: False)
        result = session_kanban._run_card_turn(agent, context, "work kanban task", [])

    assert "pending_steer" not in result
    assert result["final_response"] == "all done"
    # Receipt recorded EXACTLY ONCE for cid across Turn 2's 2 iterations.
    assert len(ack_calls) == 1
    assert ack_calls[0] == (tid, run_id, None, (cid_holder["cid"],))
    with kbc.connect_closing(db_path) as conn:
        row = conn.execute("SELECT acked_comment_id FROM task_runs WHERE id = ?", (run_id,)).fetchone()
        assert row is not None and row["acked_comment_id"] == cid_holder["cid"]
        assert kb.get_task(conn, tid).status == "done"
        receipts = kbrr.list_result_receipts(conn, tid)
        assert len(receipts) == 1
        assert receipts[0].input_rev == kbrr.compute_input_rev(conn, tid)


def test_turn_end_handed_back_steer_not_acked_when_claim_closed_or_next_turn_fails(
    board_env, tmp_path, monkeypatch
):
    """Non-delivery proof for HANDOFF §3.7:
    1) If the bound claim is no longer live when Turn 1 hands back ``pending_steer``,
       Turn 2 never runs and the comment remains unacknowledged (``brief_changed``).
    2) If Turn 2 starts but fails before any model response arrives (retries exhausted),
       the comment remains unacknowledged (``brief_changed``)."""
    from gateway import session_kanban
    from tests.agent.test_run_agent import _mock_response

    _, db_path = board_env

    # Sub-case 1: bound claim closed before Turn 2 starts.
    with kbc.connect_closing(db_path) as conn:
        tid1 = kb.create_task(conn, title="closed claim handback", body="v1", assignee="default")
        c1 = kb.claim_task(conn, tid1)
        assert c1 is not None and c1.current_run_id is not None
        rid1, lock1 = c1.current_run_id, c1.claim_lock

    _pin_worker_env(monkeypatch, tid1, rid1, "default")
    agent1 = _make_turn_loop_agent(tmp_path)
    kt._comment_poll_last_attempt = 0.0
    assert kt.inject_new_comments_from_env(agent1) is False
    monkeypatch.setattr(session_kanban, "_bound_claim_is_live", lambda _ctx: False)
    monkeypatch.setattr("agent.turn_stop_gates._kanban_stop_nudge", lambda *_a, **_kw: None)

    def _turn1_closed(_api_kwargs):
        with kbc.connect_closing(db_path) as conn:
            kb.add_comment(conn, tid1, author="neo", body="do not ack under closed claim")
        kt._comment_poll_last_attempt = 0.0
        assert kt.inject_new_comments_from_env(agent1) is True
        return _mock_response(content="turn 1 finished", finish_reason="stop")

    agent1._interruptible_api_call = _turn1_closed
    ctx1 = {"db": str(db_path), "task_id": tid1, "run_id": rid1, "claim_lock": lock1}
    res1 = session_kanban._run_card_turn(agent1, ctx1, "work task 1", [])
    assert "do not ack under closed claim" in str(res1.get("pending_steer") or "")
    err1 = json.loads(kt._handle_complete({"summary": "premature 1"}))
    assert "error" in err1 and "brief_changed" in err1["error"]

    # Sub-case 2: Turn 2 starts under live claim, but fails before any model response.
    with kbc.connect_closing(db_path) as conn:
        tid2 = kb.create_task(conn, title="failed turn2 handback", body="v1", assignee="default")
        c2 = kb.claim_task(conn, tid2)
        assert c2 is not None and c2.current_run_id is not None
        rid2, lock2 = c2.current_run_id, c2.claim_lock

    _pin_worker_env(monkeypatch, tid2, rid2, "default")
    agent2 = _make_turn_loop_agent(tmp_path)
    kt._comment_poll_last_attempt = 0.0
    assert kt.inject_new_comments_from_env(agent2) is False
    monkeypatch.setattr(session_kanban, "_bound_claim_is_live", lambda _ctx: True)

    calls2 = 0

    def _turn2_fails(_api_kwargs):
        nonlocal calls2
        calls2 += 1
        if calls2 == 1:
            with kbc.connect_closing(db_path) as conn:
                kb.add_comment(conn, tid2, author="neo", body="do not ack when turn 2 errors")
            kt._comment_poll_last_attempt = 0.0
            assert kt.inject_new_comments_from_env(agent2) is True
            return _mock_response(content="turn 1 finished", finish_reason="stop")
        raise RuntimeError("simulated provider outage on turn 2")

    agent2._interruptible_api_call = _turn2_fails
    ctx2 = {"db": str(db_path), "task_id": tid2, "run_id": rid2, "claim_lock": lock2}
    res2 = session_kanban._run_card_turn(agent2, ctx2, "work task 2", [])
    assert calls2 == 2
    assert res2.get("failed") is True
    err2 = json.loads(kt._handle_complete({"summary": "premature 2"}))
    assert "error" in err2 and "brief_changed" in err2["error"]


def test_turn_end_handed_back_steer_ack_isolates_newer_comment_queued_during_turn2(
    board_env, tmp_path, monkeypatch
):
    """When Turn 2 delivers handed-back comment #1 as its initial prompt and comment #2
    arrives concurrently during Turn 2's API call, initial-prompt confirmation must ack
    ONLY comment #1 and leave comment #2 blocking ``kanban_complete``."""
    from unittest.mock import patch
    from gateway import session_kanban
    from tests.agent.test_run_agent import _mock_response, _mock_tool_call

    _, db_path = board_env
    with kbc.connect_closing(db_path) as conn:
        tid = kb.create_task(conn, title="turn2 isolation", body="v1", assignee="default")
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None and claimed.current_run_id is not None
        run_id = claimed.current_run_id
        claim_lock = claimed.claim_lock

    _pin_worker_env(monkeypatch, tid, run_id, "default")
    agent = _make_turn_loop_agent(tmp_path)
    kt._comment_poll_last_attempt = 0.0
    assert kt.inject_new_comments_from_env(agent) is False
    monkeypatch.setattr(session_kanban, "_bound_claim_is_live", lambda _ctx: True)
    monkeypatch.setattr("agent.turn_stop_gates._kanban_stop_nudge", lambda *_a, **_kw: None)

    cids: dict[str, int] = {}
    calls = 0

    def _api(_api_kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            with kbc.connect_closing(db_path) as conn:
                cids["c1"] = kb.add_comment(conn, tid, author="neo", body="first handback instruction")
            kt._comment_poll_last_attempt = 0.0
            assert kt.inject_new_comments_from_env(agent) is True
            return _mock_response(content="turn 1 done", finish_reason="stop")
        if calls == 2:
            # Comment #2 arrives mid-API-call while model is only seeing comment #1.
            with kbc.connect_closing(db_path) as conn:
                cids["c2"] = kb.add_comment(conn, tid, author="neo", body="second newer hold instruction")
            kt._comment_poll_last_attempt = 0.0
            assert kt.inject_new_comments_from_env(agent) is True
            # Model tries to complete immediately without having seen comment #2.
            return _mock_response(
                content=None,
                tool_calls=[_mock_tool_call("kanban_complete", json.dumps({"summary": "too early"}), "tc_premature")],
                finish_reason="tool_calls",
            )
        if calls == 3:
            # After post-tool steer drain delivers comment #2, model completes for real.
            return _mock_response(
                content=None,
                tool_calls=[_mock_tool_call("kanban_complete", json.dumps({"summary": "both handled"}), "tc_final")],
                finish_reason="tool_calls",
            )
        return _mock_response(content="finished after c2", finish_reason="stop")

    agent._interruptible_api_call = _api
    complete_outputs: list[dict] = []

    def _dispatch(name, args, _task_id=None, **_kw):
        if name == "kanban_complete":
            raw = kt._handle_complete(args)
            complete_outputs.append(json.loads(raw))
            return raw
        return "ok"

    context = {"db": str(db_path), "task_id": tid, "run_id": run_id, "claim_lock": claim_lock}
    with patch("tools.calls.handle_function_call", side_effect=_dispatch):
        result = session_kanban._run_card_turn(agent, context, "work task", [])

    # First kanban_complete MUST have been rejected (c1 acked, c2 still unread); second MUST succeed.
    assert len(complete_outputs) == 2
    assert "error" in complete_outputs[0] and "brief_changed" in complete_outputs[0]["error"]
    assert complete_outputs[1]["ok"] is True
    assert result["final_response"] == "finished after c2"
    with kbc.connect_closing(db_path) as conn:
        row = conn.execute("SELECT acked_comment_id FROM task_runs WHERE id = ?", (run_id,)).fetchone()
        assert row is not None and row["acked_comment_id"] == cids["c2"]
        assert kb.get_task(conn, tid).status == "done"


def test_turn_end_handed_back_steer_ascii_stripped_outbound_does_not_false_ack(
    board_env, tmp_path, monkeypatch
):
    """If ASCII sanitization strips non-ASCII instructions from the outbound wire request
    (leaving raw ``s.user_message`` intact), the model never saw the full operator comment
    and receipt confirmation MUST NOT fire."""
    from gateway import session_kanban
    from tests.agent.test_run_agent import _mock_response

    _, db_path = board_env
    with kbc.connect_closing(db_path) as conn:
        tid = kb.create_task(conn, title="ascii strip no false ack", body="v1", assignee="default")
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None and claimed.current_run_id is not None
        run_id, claim_lock = claimed.current_run_id, claimed.claim_lock

    _pin_worker_env(monkeypatch, tid, run_id, "default")
    agent = _make_turn_loop_agent(tmp_path)
    kt._comment_poll_last_attempt = 0.0
    assert kt.inject_new_comments_from_env(agent) is False
    monkeypatch.setattr(session_kanban, "_bound_claim_is_live", lambda _ctx: True)
    monkeypatch.setattr("agent.turn_stop_gates._kanban_stop_nudge", lambda *_a, **_kw: None)

    calls = 0

    def _api(api_kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            with kbc.connect_closing(db_path) as conn:
                kb.add_comment(conn, tid, author="neo", body="停止发布")
            kt._comment_poll_last_attempt = 0.0
            assert kt.inject_new_comments_from_env(agent) is True
            return _mock_response(content="turn 1 done", finish_reason="stop")
        # Simulate ASCII payload sanitization stripping the non-ASCII instruction from outbound api_kwargs.
        for msg in api_kwargs.get("messages") or []:
            if isinstance(msg, dict) and msg.get("role") == "user" and isinstance(msg.get("content"), str):
                msg["content"] = msg["content"].encode("ascii", "ignore").decode("ascii")
        return _mock_response(content="turn 2 responded to stripped payload", finish_reason="stop")

    agent._interruptible_api_call = _api
    ctx = {"db": str(db_path), "task_id": tid, "run_id": run_id, "claim_lock": claim_lock}
    res = session_kanban._run_card_turn(agent, ctx, "work task", [])
    assert calls == 2
    assert res["final_response"] == "turn 2 responded to stripped payload"
    # Because the outbound wire message lost "停止发布", completion MUST still fail with brief_changed.
    err = json.loads(kt._handle_complete({"summary": "premature after stripped ascii"}))
    assert "error" in err and "brief_changed" in err["error"]


def test_turn_end_handed_back_steer_recovery_nudge_acks_carried_history_once(
    board_env, tmp_path, monkeypatch
):
    """When Turn 2 fails retryably on the handed-back prompt and a recovery nudge turn
    replays the failed turn's messages as conversation_history, the successful recovery
    response delivers the carried operator note and records its receipt exactly once."""
    from unittest.mock import patch
    from gateway import session_kanban
    from tests.agent.test_run_agent import _mock_response, _mock_tool_call

    _, db_path = board_env
    with kbc.connect_closing(db_path) as conn:
        tid = kb.create_task(conn, title="recovery nudge handback ack", body="v1", assignee="default")
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None and claimed.current_run_id is not None
        run_id, claim_lock = claimed.current_run_id, claimed.claim_lock

    _pin_worker_env(monkeypatch, tid, run_id, "default")
    agent = _make_turn_loop_agent(tmp_path)
    kt._comment_poll_last_attempt = 0.0
    assert kt.inject_new_comments_from_env(agent) is False
    monkeypatch.setattr(session_kanban, "_bound_claim_is_live", lambda _ctx: True)
    monkeypatch.setattr("agent.turn_stop_gates._kanban_stop_nudge", lambda *_a, **_kw: None)

    ack_calls: list[tuple[str, int, object]] = []
    real_ack = kb.acknowledge_run_comments

    def _spy_ack(conn, task_id, *, run_id, up_to_comment_id=None, witnessed_comment_ids=None):
        ack_calls.append((task_id, run_id, tuple(sorted(witnessed_comment_ids or ()))))
        return real_ack(
            conn, task_id, run_id=run_id,
            up_to_comment_id=up_to_comment_id,
            witnessed_comment_ids=witnessed_comment_ids,
        )

    monkeypatch.setattr(kb, "acknowledge_run_comments", _spy_ack)
    cid_holder: dict[str, int] = {}
    calls = 0

    def _api(_api_kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            with kbc.connect_closing(db_path) as conn:
                cid_holder["cid"] = kb.add_comment(conn, tid, author="neo", body="check hash on retry")
            kt._comment_poll_last_attempt = 0.0
            assert kt.inject_new_comments_from_env(agent) is True
            return _mock_response(content="turn 1 done", finish_reason="stop")
        if calls == 2:
            # Turn 2 fails retryably before model responds.
            raise RuntimeError("transient provider disconnect")
        if calls == 3:
            # Recovery turn carries Turn 2's messages in history + new recovery nudge.
            return _mock_response(
                content=None,
                tool_calls=[_mock_tool_call("kanban_complete", json.dumps({"summary": "recovered and verified"}), "tc_rec")],
                finish_reason="tool_calls",
            )
        return _mock_response(content="recovered done", finish_reason="stop")

    agent._interruptible_api_call = _api
    ctx = {"db": str(db_path), "task_id": tid, "run_id": run_id, "claim_lock": claim_lock}
    failed_res = session_kanban._run_card_turn(agent, ctx, "work task", [])
    assert failed_res.get("failed") is True
    assert ack_calls == []

    # Recovery nudge carries failed_res['messages'] as history (same pattern as session_kanban recovery).
    with patch("tools.calls.handle_function_call", side_effect=lambda name, args, *_a, **_kw: kt._handle_complete(args)):
        rec_res = agent.run_conversation(
            "Continue your work after the transient disconnect.",
            conversation_history=failed_res.get("messages") or [],
        )
    assert rec_res["final_response"] == "recovered done"
    assert ack_calls == [(tid, run_id, (cid_holder["cid"],))]
    with kbc.connect_closing(db_path) as conn:
        row = conn.execute("SELECT acked_comment_id FROM task_runs WHERE id = ?", (run_id,)).fetchone()
        assert row is not None and row["acked_comment_id"] == cid_holder["cid"]
        assert kb.get_task(conn, tid).status == "done"
