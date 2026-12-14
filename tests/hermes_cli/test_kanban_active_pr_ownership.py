"""Behaviour contract for ``active_pr`` respawn guard (foreign PR refs,
scheduled wakes, same-second review transitions, pre-promotion child cards)
and ``respawn_guarded`` event deduplication.

Contract:
- Exclude a PR URL in a recent comment ONLY when explicit structured board
  publication evidence (``tasks.completion_contract``, ``task_events``
  ``pr_contract_bound`` / ``pr_acceptance(ok=True)``, canonical verified
  ``kanban_result_receipts``, or ``published_pr`` on ``completed`` /
  ``review_requested`` ``task_runs``) uniquely attributes that canonical PR to
  a single existing other task and not to the inspected task.
- Never infer ownership from arbitrary comments, run summaries, or free-form
  metadata keys (such as ``pr_url`` / ``pr``) alone.
- Keep true own PRs (including on ``local-only`` cards), mixed own+foreign
  references, unknown ownership, contested/multi-card ownership, non-exact or
  corrupt/bad-digest/wrong-board/unsupported-schema/invalid-UTF-8 structured
  rows, unrecognized URL segment continuations, oversized PR numbers, and
  existing handoff/timing/other guards fail-closed.
- Lift ``active_pr`` on an explicit scheduled wake (``unblocked`` with
  ``auto == 'scheduled_until'``), on reviewer transitions
  (``changes_requested`` / ``review_reopened``, including same-second ties
  ordered strictly after the linked ``commented`` event of every guarding PR
  comment), and on initial zero-run ``todo -> ready`` promotions across
  ``promoted``, ``promoted_manual``, and dashboard ``status`` transitions.
- Invalidate tick-scoped ownership caches when any connection commits to SQLite.
- Dedupe consecutive identical ``respawn_guarded`` DB events by append order
  (immune to legacy ISO-text timestamps) while reporting every guarded card in
  ``DispatchResult.respawn_guarded``.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_result_receipts as kbrr


@pytest.fixture
def kanban_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    db_path = kb.kanban_db_path(board="default")
    kb._INITIALIZED_PATHS.discard(str(db_path.resolve()))
    kb.init_db()
    return home


def _insert_run(
    conn: sqlite3.Connection,
    task_id: str,
    *,
    profile: str = "worker",
    status: str = "done",
    outcome: str = "completed",
    metadata: object = None,
    summary: str | None = None,
    error: str | None = None,
    started_at: int | None = None,
    ended_at: int | None = None,
) -> int:
    now = int(time.time())
    st = now - 600 if started_at is None else started_at
    en = now - 300 if ended_at is None else ended_at
    raw_meta = (
        metadata
        if isinstance(metadata, (str, bytes)) or metadata is None
        else json.dumps(metadata)
    )
    with kb.write_txn(conn):
        cur = conn.execute(
            "INSERT INTO task_runs "
            "(task_id, profile, status, outcome, started_at, ended_at, summary, error, metadata) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (task_id, profile, status, outcome, st, en, summary, error, raw_meta),
        )
        assert cur.lastrowid is not None
        return int(cur.lastrowid)


def _complete_with_verified_receipt(
    conn: sqlite3.Connection,
    task_id: str,
    *,
    metadata: dict | None = None,
    summary: str = "completed",
    result: str | None = None,
    clear_run_metadata: bool = False,
) -> kbrr.ResultReceipt:
    """Create a canonical receipt through the production completion writer and
    assert the board's own receipt verifier accepts it."""
    claimed = kb.claim_task(conn, task_id)
    assert claimed is not None
    assert kb.complete_task(
        conn,
        task_id,
        summary=summary,
        result=result,
        metadata=metadata,
        expected_run_id=claimed.current_run_id,
    )
    receipts = kbrr.list_result_receipts(conn, task_id)
    assert receipts, "expected production complete_task to persist a receipt"
    receipt = receipts[-1]
    kbrr.verify_result_receipt(conn, receipt, check_artifacts=False)
    if clear_run_metadata:
        with kb.write_txn(conn):
            conn.execute("UPDATE task_runs SET metadata = NULL WHERE task_id = ?", (task_id,))
    return receipt


def _insert_raw_receipt(
    conn: sqlite3.Connection,
    task_id: str,
    *,
    completion_id: str,
    run_id: int | None = None,
    metadata: dict | None = None,
    board_id: str | None = None,
    sha256: str | None = None,
    artifact_uri: str | None = None,
    raw_manifest: str | bytes | None = None,
    manifest_override: dict | None = None,
) -> None:
    """Insert a deliberately malformed/tampered receipt for negative fail-closed tests."""
    now = int(time.time())
    with kb.write_txn(conn):
        resolved_board_id = board_id if board_id is not None else kbrr.ensure_board_id(conn)
        uri = artifact_uri or f"receipt://{resolved_board_id}/{completion_id}/manifest"
        if raw_manifest is not None:
            manifest_raw = raw_manifest
        else:
            payload = (
                manifest_override
                if manifest_override is not None
                else {
                    "schema": "kanban_result_manifest_v2",
                    "artifact_uri": uri,
                    "completion_id": completion_id,
                    "board_id": resolved_board_id,
                    "task_id": task_id,
                    "input_rev": f"rev_{completion_id}",
                    "attempt": 1,
                    "run_id": run_id,
                    "status": "done",
                    "artifacts": [],
                    "metadata": metadata or {},
                }
            )
            manifest_raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        raw_bytes = (
            manifest_raw.encode("utf-8") if isinstance(manifest_raw, str) else bytes(manifest_raw)
        )
        digest = sha256 if sha256 is not None else hashlib.sha256(raw_bytes).hexdigest()
        conn.execute(
            "INSERT INTO kanban_result_receipts "
            "(completion_id, board_id, task_id, input_rev, attempt, run_id, status, "
            "artifact_uri, sha256, manifest_json, completed_event_id, created_at) "
            "VALUES (?, ?, ?, ?, 1, ?, 'done', ?, ?, ?, NULL, ?)",
            (
                completion_id,
                resolved_board_id,
                task_id,
                f"rev_{completion_id}",
                run_id,
                uri,
                digest,
                manifest_raw,
                now - 200,
            ),
        )


def _seed_foreign_pr_board(conn: sqlite3.Connection) -> tuple[str, str, str, str]:
    """Minimal synthetic fixture: a ready local-only coordinator card whose three
    recent comments cite three separate local-only source cards' published PRs."""
    coord = kb.create_task(
        conn, title="Release Coordinator", assignee="worker", completion_contract="local-only"
    )
    src_336 = kb.create_task(
        conn, title="Source task A", assignee="worker", completion_contract="local-only"
    )
    src_338 = kb.create_task(
        conn, title="Source task B", assignee="worker", completion_contract="local-only"
    )
    src_339 = kb.create_task(
        conn, title="Source task C", assignee="worker", completion_contract="local-only"
    )

    pr_336 = "https://github.com/example/project/pull/336"
    pr_338 = "https://github.com/example/project/pull/338"
    pr_339 = "https://github.com/example/project/pull/339"

    _complete_with_verified_receipt(conn, src_336, metadata={"published_pr": pr_336})
    _insert_run(
        conn, src_338, status="review", outcome="review_requested", metadata={"published_pr": pr_338}
    )
    _complete_with_verified_receipt(conn, src_338, metadata={"published_pr": pr_338})
    _insert_run(
        conn, src_339, status="review", outcome="review_requested", metadata={"published_pr": pr_339}
    )
    _complete_with_verified_receipt(conn, src_339, metadata={"published_pr": pr_339})

    kb.add_comment(conn, coord, author="worker", body=f"Cross-card handoff citing [PR #336]({pr_336})")
    kb.add_comment(conn, coord, author="worker", body=f"Summary posted for {pr_338}/files")
    kb.add_comment(
        conn,
        coord,
        author="worker",
        body="Fix landed in http://GITHUB.COM/example/project/pull/339#issuecomment-1",
    )
    return coord, src_336, src_338, src_339


def test_three_foreign_pr_refs_do_not_guard_coordinator_and_allow_dispatch(
    kanban_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Three demonstrably foreign PR references (including local-only source cards)
    must not trigger ``active_pr`` on the coordinator card."""
    import hermes_cli.profiles as profmod

    monkeypatch.setattr(profmod, "profile_exists", lambda _name: True)

    with kbc.connect() as conn:
        coord, _s336, _s338, _s339 = _seed_foreign_pr_board(conn)

        assert kbd.check_respawn_guard(conn, coord) is None
        res = kbd.dispatch_once(conn, dry_run=True)
        assert coord in [s[0] for s in res.spawned]
        assert coord not in dict(res.respawn_guarded)


def test_foreign_ownership_sources_contract_events_review_run_and_verified_receipt(
    kanban_home: Path,
) -> None:
    """Explicit structured foreign ownership works across ``completion_contract``,
    ``pr_contract_bound``, successful ``pr_acceptance``, ``review_requested``
    ``published_pr``, and canonical verified receipt-only ``published_pr``."""
    with kbc.connect() as conn:
        coord = kb.create_task(conn, title="coord", assignee="worker")
        owner_contract = kb.create_task(
            conn,
            title="contract owner",
            assignee="worker",
            completion_contract="https://github.com/acme/repo/pull/10",
        )
        owner_bound = kb.create_task(conn, title="bound event owner", assignee="worker")
        owner_accept = kb.create_task(conn, title="accept event owner", assignee="worker")
        owner_review = kb.create_task(conn, title="review run owner", assignee="worker")
        owner_receipt_only = kb.create_task(conn, title="receipt only owner", assignee="worker")

        with kb.write_txn(conn):
            kb._append_event(
                conn,
                owner_bound,
                "pr_contract_bound",
                {"repository": "acme/repo", "pr": "https://github.com/acme/repo/pull/11"},
            )
            kb._append_event(
                conn,
                owner_accept,
                "pr_acceptance",
                {"ok": True, "pr_url": "https://github.com/acme/repo/pull/12"},
            )
        _insert_run(
            conn,
            owner_review,
            status="review",
            outcome="review_requested",
            metadata={"published_pr": "https://github.com/acme/repo/pull/13/"},
        )
        _complete_with_verified_receipt(
            conn,
            owner_receipt_only,
            metadata={"published_pr": "https://github.com/acme/repo/pull/15"},
            clear_run_metadata=True,
        )
        assert owner_contract

        kb.add_comment(
            conn,
            coord,
            author="worker",
            body=(
                "Refs: https://github.com/acme/repo/pull/10 "
                "https://github.com/acme/repo/pull/11 "
                "https://github.com/acme/repo/pull/12 "
                "https://github.com/acme/repo/pull/13 "
                "https://github.com/acme/repo/pull/15"
            ),
        )
        assert kbd.check_respawn_guard(conn, coord) is None


def test_true_own_pr_refs_still_guard_including_local_only_source_card(
    kanban_home: Path,
) -> None:
    """A card that owns a PR—even when ``completion_contract='local-only'``—must
    remain guarded by ``active_pr``."""
    with kbc.connect() as conn:
        _coord, _s336, _s338, src_339 = _seed_foreign_pr_board(conn)
        pr_339 = "https://github.com/example/project/pull/339"

        old_ts = int(time.time()) - 7200
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status = 'ready' WHERE id = ?", (src_339,))
            conn.execute("UPDATE task_runs SET ended_at = ? WHERE task_id = ?", (old_ts, src_339))
        kb.add_comment(conn, src_339, author="worker", body=f"Updated {pr_339}")
        assert kbd.check_respawn_guard(conn, src_339) == "active_pr"

        contract_owner = kb.create_task(
            conn,
            title="explicit pr card",
            assignee="worker",
            completion_contract="https://github.com/acme/repo/pull/77",
        )
        kb.add_comment(
            conn, contract_owner, author="worker", body="Opened https://github.com/acme/repo/pull/77"
        )
        assert kbd.check_respawn_guard(conn, contract_owner) == "active_pr"

        # Own non-completed run citing PR in nested metadata (even slash-escaped) stays guarded.
        self_meta = kb.create_task(conn, title="self nested meta", assignee="worker")
        other = kb.create_task(
            conn,
            title="other",
            assignee="worker",
            completion_contract="https://github.com/acme/repo/pull/78",
        )
        assert other
        _insert_run(
            conn,
            self_meta,
            status="blocked",
            outcome="blocked",
            metadata='{"prs": ["https:\\/\\/github.com\\/acme\\/repo\\/pull\\/78"]}',
        )
        kb.add_comment(
            conn, self_meta, author="worker", body="Waiting on https://github.com/acme/repo/pull/78"
        )
        assert kbd.check_respawn_guard(conn, self_meta) == "active_pr"


def test_coordinator_receipt_summary_and_worker_output_do_not_mark_as_own(
    kanban_home: Path,
) -> None:
    """Narrative ``summary`` / ``result`` fields inside a coordinator's own
    receipt and diagnostic ``worker_output`` crash stdout must not claim
    ownership of a sibling card's proven PR."""
    with kbc.connect() as conn:
        coord, _s336, _s338, _s339 = _seed_foreign_pr_board(conn)
        pr_336 = "https://github.com/example/project/pull/336"
        _complete_with_verified_receipt(
            conn,
            coord,
            summary=f"Noted sibling completion of {pr_336}",
            result=f"See {pr_336}",
            metadata={"wave": 1},
        )
        old_ts = int(time.time()) - 7200
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status = 'ready' WHERE id = ?", (coord,))
            conn.execute("UPDATE task_runs SET ended_at = ? WHERE task_id = ?", (old_ts, coord))
        _insert_run(
            conn,
            coord,
            status="crashed",
            outcome="crashed",
            ended_at=old_ts + 60,
            metadata={"worker_output": f"Printed sibling URL {pr_336} before exit"},
        )
        assert kbd.check_respawn_guard(conn, coord) is None


def test_mixed_own_and_foreign_refs_fail_closed_and_preserve_handoff_timing(
    kanban_home: Path,
) -> None:
    """Mixed own+foreign PR URLs stay guarded; a foreign comment after a valid
    handoff does not re-lock a card whose own PR was already handed off."""
    with kbc.connect() as conn:
        coord, _s336, _s338, _s339 = _seed_foreign_pr_board(conn)
        pr_336 = "https://github.com/example/project/pull/336"
        pr_own = "https://github.com/example/project/pull/999"

        same_cmt = kb.create_task(conn, title="mixed same comment", assignee="dev")
        kb.add_comment(
            conn, same_cmt, author="dev", body=f"Builds on {pr_336} and opens {pr_own}"
        )
        assert kbd.check_respawn_guard(conn, same_cmt) == "active_pr"

        kb.add_comment(conn, coord, author="worker", body=f"Coordinator opened {pr_own}")
        assert kbd.check_respawn_guard(conn, coord) == "active_pr"

        handed = kb.create_task(conn, title="handed off", assignee="dev")
        kb.add_comment(conn, handed, author="dev", body=f"Opened {pr_own}")
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE task_comments SET created_at = created_at - 120 WHERE task_id = ?",
                (handed,),
            )
        assert kb.assign_task(conn, handed, "closer") is True
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE task_events SET created_at = created_at - 60 "
                "WHERE task_id = ? AND kind = 'assigned'",
                (handed,),
            )
        kb.add_comment(conn, handed, author="worker", body=f"FYI sibling shipped {pr_336}")
        assert kbd.check_respawn_guard(conn, handed) is None


def test_unknown_ambiguous_freeform_and_segment_boundary_fail_closed(kanban_home: Path) -> None:
    """Unknown ownership, free-form ``pr_url``/``pr`` review metadata,
    comment-only mentions, contested multi-card ownership, non-exact prose,
    failed acceptance, crashed runs, prefix/segment-boundary collisions
    (``/pull/12%33``), corrupt JSON, NUL-prefixed BLOBs, invalid UTF-8,
    unsupported/bad-digest/wrong-board/mismatched-run receipts, and orphan
    owners all fail closed."""
    with kbc.connect() as conn:
        # 1. Unknown PR (no structured owner anywhere).
        unknown = kb.create_task(conn, title="unknown pr", assignee="dev")
        kb.add_comment(conn, unknown, author="dev", body="Opened https://github.com/acme/repo/pull/500")
        assert kbd.check_respawn_guard(conn, unknown) == "active_pr"

        # 2. Free-form review/audit metadata (pr_url / pr) must NOT clear the author's active_pr.
        author_card = kb.create_task(conn, title="author crashed", assignee="dev")
        kb.add_comment(
            conn, author_card, author="dev", body="Opened https://github.com/acme/repo/pull/490"
        )
        reviewer_card = kb.create_task(conn, title="audit card", assignee="reviewer")
        _insert_run(
            conn,
            reviewer_card,
            status="done",
            outcome="completed",
            metadata={
                "action": "reviewed",
                "pr_url": "https://github.com/acme/repo/pull/490",
                "pr": "https://github.com/acme/repo/pull/490",
            },
        )
        assert kbd.check_respawn_guard(conn, author_card) == "active_pr"

        # 3. Comment-only / summary-only mention on another card must NOT prove ownership.
        comment_only_other = kb.create_task(conn, title="other comment only", assignee="dev")
        kb.add_comment(
            conn, comment_only_other, author="dev", body="Opened https://github.com/acme/repo/pull/501"
        )
        _insert_run(
            conn,
            comment_only_other,
            status="done",
            outcome="completed",
            summary="Shipped https://github.com/acme/repo/pull/501",
            metadata={"note": "see https://github.com/acme/repo/pull/501"},
        )
        ref_comment_only = kb.create_task(conn, title="cites comment-only pr", assignee="dev")
        kb.add_comment(
            conn, ref_comment_only, author="dev", body="See https://github.com/acme/repo/pull/501"
        )
        assert kbd.check_respawn_guard(conn, ref_comment_only) == "active_pr"

        # 4. Contested / multi-card ownership.
        owner_a = kb.create_task(conn, title="owner a", assignee="dev")
        owner_b = kb.create_task(conn, title="owner b", assignee="dev")
        pr_335 = "https://github.com/acme/repo/pull/335"
        _insert_run(conn, owner_a, status="done", outcome="completed", metadata={"published_pr": pr_335})
        _insert_run(conn, owner_b, status="done", outcome="completed", metadata={"published_pr": pr_335})
        ref_contested = kb.create_task(conn, title="cites contested", assignee="dev")
        kb.add_comment(conn, ref_contested, author="dev", body=f"Citing {pr_335}")
        assert kbd.check_respawn_guard(conn, ref_contested) == "active_pr"

        # 5. Non-exact prose in metadata["published_pr"].
        prose_owner = kb.create_task(conn, title="prose pr meta", assignee="dev")
        _insert_run(
            conn,
            prose_owner,
            status="done",
            outcome="completed",
            metadata={"published_pr": "https://github.com/acme/repo/pull/324 (draft, notes)"},
        )
        ref_prose = kb.create_task(conn, title="cites prose pr", assignee="dev")
        kb.add_comment(
            conn, ref_prose, author="dev", body="See https://github.com/acme/repo/pull/324"
        )
        assert kbd.check_respawn_guard(conn, ref_prose) == "active_pr"

        # 6. Failed pr_acceptance (ok=False).
        bad_accept = kb.create_task(conn, title="failed accept", assignee="dev")
        with kb.write_txn(conn):
            kb._append_event(
                conn,
                bad_accept,
                "pr_acceptance",
                {"ok": False, "pr_url": "https://github.com/acme/repo/pull/502"},
            )
        ref_bad_accept = kb.create_task(conn, title="cites failed accept", assignee="dev")
        kb.add_comment(
            conn, ref_bad_accept, author="dev", body="See https://github.com/acme/repo/pull/502"
        )
        assert kbd.check_respawn_guard(conn, ref_bad_accept) == "active_pr"

        # 7. Crashed foreign run metadata.
        crashed_other = kb.create_task(conn, title="crashed other", assignee="dev")
        _insert_run(
            conn,
            crashed_other,
            status="crashed",
            outcome="crashed",
            metadata={"published_pr": "https://github.com/acme/repo/pull/503"},
        )
        ref_crashed = kb.create_task(conn, title="cites crashed", assignee="dev")
        kb.add_comment(
            conn, ref_crashed, author="dev", body="See https://github.com/acme/repo/pull/503"
        )
        assert kbd.check_respawn_guard(conn, ref_crashed) == "active_pr"

        # 8. Prefix & segment-boundary collisions (/pull/33 vs /pull/339, and /pull/12%33 vs /pull/12).
        owner_339 = kb.create_task(conn, title="owner 339", assignee="dev")
        _insert_run(
            conn,
            owner_339,
            status="done",
            outcome="completed",
            metadata={"published_pr": "https://github.com/acme/repo/pull/339"},
        )
        ref_33 = kb.create_task(conn, title="cites 33", assignee="dev")
        kb.add_comment(conn, ref_33, author="dev", body="Opened https://github.com/acme/repo/pull/33")
        assert kbd.check_respawn_guard(conn, ref_33) == "active_pr"

        owner_12 = kb.create_task(
            conn,
            title="owner 12",
            assignee="dev",
            completion_contract="https://github.com/acme/repo/pull/12",
        )
        assert owner_12
        ref_12_pct = kb.create_task(conn, title="cites 12%33", assignee="dev")
        kb.add_comment(
            conn, ref_12_pct, author="dev", body="Opened https://github.com/acme/repo/pull/12%33"
        )
        assert kbd.check_respawn_guard(conn, ref_12_pct) == "active_pr"

        # 9. Corrupt JSON + NUL-prefixed BLOB + invalid UTF-8 bytes in metadata fail closed.
        for pr_num, bad_meta in [
            (504, '{corrupt "published_pr": "https://github.com/acme/repo/pull/504"'),
            (506, b"\x00https://github.com/acme/repo/pull/506"),
            (
                507,
                b'{"published_pr":"https://github.com/acme/repo/pull/507","note":"\xff"}',
            ),
        ]:
            clean = kb.create_task(conn, title=f"clean {pr_num}", assignee="dev")
            bad = kb.create_task(conn, title=f"bad {pr_num}", assignee="dev")
            _insert_run(
                conn,
                clean,
                status="done",
                outcome="completed",
                metadata={"published_pr": f"https://github.com/acme/repo/pull/{pr_num}"},
            )
            _insert_run(conn, bad, status="done", outcome="completed", metadata=bad_meta)
            ref = kb.create_task(conn, title=f"cites {pr_num}", assignee="dev")
            kb.add_comment(conn, ref, author="dev", body=f"See https://github.com/acme/repo/pull/{pr_num}")
            assert kbd.check_respawn_guard(conn, ref) == "active_pr"

        # 10. Invalid UTF-8 bytes alone cannot establish positive foreign ownership.
        bad_utf8_only = kb.create_task(conn, title="invalid utf8 owner", assignee="dev")
        _insert_run(
            conn,
            bad_utf8_only,
            status="done",
            outcome="completed",
            metadata=b'{"published_pr":"https://github.com/acme/repo/pull/508","bad":"\xff"}',
        )
        ref_508 = kb.create_task(conn, title="cites 508", assignee="dev")
        kb.add_comment(conn, ref_508, author="dev", body="See https://github.com/acme/repo/pull/508")
        assert kbd.check_respawn_guard(conn, ref_508) == "active_pr"

        # 11. Receipt integrity checks: wrong board_id, bad sha256, unsupported schema,
        #     missing artifacts/input_rev, and mismatched run_id all fail closed.
        rcpt_wrong_board = kb.create_task(conn, title="wrong board receipt", assignee="dev")
        _insert_raw_receipt(
            conn,
            rcpt_wrong_board,
            completion_id="rcpt_wrong_board",
            board_id="brd_foreign_other",
            metadata={"published_pr": "https://github.com/acme/repo/pull/509"},
        )
        ref_509 = kb.create_task(conn, title="cites 509", assignee="dev")
        kb.add_comment(conn, ref_509, author="dev", body="See https://github.com/acme/repo/pull/509")
        assert kbd.check_respawn_guard(conn, ref_509) == "active_pr"

        rcpt_bad_sha = kb.create_task(conn, title="bad sha receipt", assignee="dev")
        _insert_raw_receipt(
            conn,
            rcpt_bad_sha,
            completion_id="rcpt_bad_sha",
            sha256="0" * 64,
            metadata={"published_pr": "https://github.com/acme/repo/pull/510"},
        )
        ref_510 = kb.create_task(conn, title="cites 510", assignee="dev")
        kb.add_comment(conn, ref_510, author="dev", body="See https://github.com/acme/repo/pull/510")
        assert kbd.check_respawn_guard(conn, ref_510) == "active_pr"

        rcpt_bad_schema = kb.create_task(conn, title="unsupported schema receipt", assignee="dev")
        with kb.write_txn(conn):
            real_bid = kbrr.ensure_board_id(conn)
        _insert_raw_receipt(
            conn,
            rcpt_bad_schema,
            completion_id="rcpt_bad_schema",
            board_id=real_bid,
            manifest_override={
                "schema": "kanban.result_receipt.v1",
                "completion_id": "rcpt_bad_schema",
                "board_id": real_bid,
                "task_id": rcpt_bad_schema,
                "status": "done",
                "metadata": {"published_pr": "https://github.com/acme/repo/pull/511"},
            },
        )
        ref_511 = kb.create_task(conn, title="cites 511", assignee="dev")
        kb.add_comment(conn, ref_511, author="dev", body="See https://github.com/acme/repo/pull/511")
        assert kbd.check_respawn_guard(conn, ref_511) == "active_pr"

        rcpt_bad_run = kb.create_task(conn, title="mismatched run_id receipt", assignee="dev")
        _insert_raw_receipt(
            conn,
            rcpt_bad_run,
            completion_id="rcpt_bad_run",
            board_id=real_bid,
            run_id=99,
            manifest_override={
                "schema": "kanban_result_manifest_v2",
                "artifact_uri": f"receipt://{real_bid}/rcpt_bad_run/manifest",
                "completion_id": "rcpt_bad_run",
                "board_id": real_bid,
                "task_id": rcpt_bad_run,
                "input_rev": "rev_rcpt_bad_run",
                "attempt": 1,
                "run_id": 100,
                "status": "done",
                "artifacts": [],
                "metadata": {"published_pr": "https://github.com/acme/repo/pull/512"},
            },
        )
        ref_512 = kb.create_task(conn, title="cites 512", assignee="dev")
        kb.add_comment(conn, ref_512, author="dev", body="See https://github.com/acme/repo/pull/512")
        assert kbd.check_respawn_guard(conn, ref_512) == "active_pr"

        # 12. Orphan run row whose task_id does not exist in tasks -> fail closed.
        _insert_run(
            conn,
            "t_nonexistent_orphan",
            status="done",
            outcome="completed",
            metadata={"published_pr": "https://github.com/acme/repo/pull/505"},
        )
        ref_orphan = kb.create_task(conn, title="cites orphan 505", assignee="dev")
        kb.add_comment(
            conn, ref_orphan, author="dev", body="See https://github.com/acme/repo/pull/505"
        )
        assert kbd.check_respawn_guard(conn, ref_orphan) == "active_pr"


def test_scale_oversized_pr_number_and_deep_json_do_not_crash(kanban_home: Path) -> None:
    """1,001 distinct PR URLs in one comment, 4,301-digit PR numbers, and deeply nested
    JSON metadata must not raise SQLite depth errors, ValueError, or RecursionError."""
    with kbc.connect() as conn:
        many_urls = kb.create_task(conn, title="many urls", assignee="dev")
        body_1001 = " ".join(f"https://github.com/acme/repo/pull/{i}" for i in range(1, 1002))
        kb.add_comment(conn, many_urls, author="dev", body=body_1001)
        assert kbd.check_respawn_guard(conn, many_urls) == "active_pr"

        huge_pr = kb.create_task(conn, title="huge pr digits", assignee="dev")
        kb.add_comment(
            conn, huge_pr, author="dev", body="Opened https://github.com/acme/repo/pull/" + ("9" * 4301)
        )
        assert kbd.check_respawn_guard(conn, huge_pr) == "active_pr"

        deep_owner = kb.create_task(conn, title="deep json", assignee="dev")
        deep_json = ("[" * 2500) + '"https://github.com/acme/repo/pull/888"' + ("]" * 2500)
        _insert_run(conn, deep_owner, status="done", outcome="completed", metadata=deep_json)
        clean_888 = kb.create_task(conn, title="clean 888", assignee="dev")
        _insert_run(
            conn,
            clean_888,
            status="done",
            outcome="completed",
            metadata={"published_pr": "https://github.com/acme/repo/pull/888"},
        )
        ref_888 = kb.create_task(conn, title="cites 888", assignee="dev")
        kb.add_comment(conn, ref_888, author="dev", body="See https://github.com/acme/repo/pull/888")
        assert kbd.check_respawn_guard(conn, ref_888) == "active_pr"


def test_historical_schema_missing_receipt_columns_and_blob_rows_stay_safe(
    kanban_home: Path,
) -> None:
    """Historical ``kanban_result_receipts`` table missing ``manifest_json`` (or absent
    entirely) and BLOB/invalid UTF-8 cells must never crash ``check_respawn_guard``."""
    with kbc.connect() as conn:
        owner = kb.create_task(conn, title="owner", assignee="dev")
        coord = kb.create_task(conn, title="coord", assignee="dev")
        unknown = kb.create_task(conn, title="unknown", assignee="dev")
        pr_600 = "https://github.com/acme/repo/pull/600"
        pr_601 = "https://github.com/acme/repo/pull/601"
        _insert_run(conn, owner, status="done", outcome="completed", metadata={"published_pr": pr_600})
        kb.add_comment(conn, coord, author="dev", body=f"Sibling {pr_600}")
        kb.add_comment(conn, unknown, author="dev", body=f"Own {pr_601}")

        blob_task = kb.create_task(conn, title="blob", assignee="dev")
        _insert_run(
            conn,
            blob_task,
            status="done",
            outcome="completed",
            metadata=b"\xff\xfehttps://github.com/acme/repo/pull/600",
        )

        with kb.write_txn(conn):
            conn.execute("DROP TABLE kanban_result_receipts")
            conn.execute("CREATE TABLE kanban_result_receipts (completion_id TEXT PRIMARY KEY, task_id TEXT)")

        assert kbd.check_respawn_guard(conn, coord) == "active_pr"
        assert kbd.check_respawn_guard(conn, unknown) == "active_pr"

        with kb.write_txn(conn):
            conn.execute("DROP TABLE kanban_result_receipts")
            conn.execute(
                "UPDATE task_runs SET metadata = ? WHERE task_id = ?",
                (sqlite3.Binary(b"\xff\xfeunrelated"), blob_task),
            )
        assert kbd.check_respawn_guard(conn, coord) is None


def test_scheduled_wake_lifts_active_pr_and_re_guards_on_newer_pr_comment(
    kanban_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A recurring scheduled card waking via ``release_due_scheduled``
    (``unblocked`` with ``auto == 'scheduled_until'``) must not stay wedged by
    a pre-wake PR comment — including deterministic same-second ordering under
    a frozen clock. A newer PR comment posted AFTER the wake re-engages
    ``active_pr``, and a plain manual unblock without ``scheduled_until`` stays
    fail-closed."""
    import hermes_cli.profiles as profmod

    monkeypatch.setattr(profmod, "profile_exists", lambda _name: True)
    frozen = 1_800_000_000
    monkeypatch.setattr(time, "time", lambda: float(frozen))

    with kbc.connect() as conn:
        # 1. Recurring auditor receives PR comment, schedules itself, wakes on deadline.
        auditor = kb.create_task(conn, title="recurring auditor", assignee="worker")
        claimed = kb.claim_task(conn, auditor)
        assert claimed is not None
        kb.add_comment(
            conn,
            auditor,
            author="peer",
            body="Audit target https://github.com/acme/repo/pull/452 ready for review.",
        )
        assert kb.schedule_task(
            conn,
            auditor,
            reason="Next scheduled audit pass",
            expected_run_id=claimed.current_run_id,
            until=frozen - 10,
        )
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE task_comments SET created_at = ? WHERE task_id = ?",
                (frozen - 120, auditor),
            )
        released = kb.release_due_scheduled(conn, now=frozen)
        assert released == [auditor]
        auditor_task = kb.get_task(conn, auditor)
        assert auditor_task is not None and auditor_task.status == "ready"
        assert kbd.check_respawn_guard(conn, auditor) is None

        res = kbd.dispatch_once(conn, dry_run=True)
        assert auditor in [s[0] for s in res.spawned]
        assert auditor not in dict(res.respawn_guarded)

        # 2. Exact same-second comment -> schedule -> release_due_scheduled lifts via linked comment_id.
        same_sec = kb.create_task(conn, title="same-second schedule wake", assignee="worker")
        c2 = kb.claim_task(conn, same_sec)
        assert c2 is not None
        kb.add_comment(
            conn, same_sec, author="worker", body="Holding https://github.com/acme/repo/pull/361"
        )
        assert kb.schedule_task(
            conn, same_sec, reason="Check score later", expected_run_id=c2.current_run_id, until=frozen - 5
        )
        assert kb.release_due_scheduled(conn, now=frozen) == [same_sec]
        assert kbd.check_respawn_guard(conn, same_sec) is None

        # A NEW own PR comment posted AFTER the wake in the SAME frozen second re-engages active_pr.
        kb.add_comment(
            conn, same_sec, author="worker", body="Opened https://github.com/acme/repo/pull/362"
        )
        assert kbd.check_respawn_guard(conn, same_sec) == "active_pr"

        # 3. Plain block -> manual unblock (without auto='scheduled_until') stays fail-closed.
        manual = kb.create_task(conn, title="manual unblock", assignee="worker")
        c3 = kb.claim_task(conn, manual)
        assert c3 is not None
        kb.add_comment(
            conn, manual, author="worker", body="Opened https://github.com/acme/repo/pull/363"
        )
        assert kb.block_task(
            conn, manual, reason="paused", expected_run_id=c3.current_run_id
        )
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE task_comments SET created_at = ? WHERE task_id = ?",
                (frozen - 60, manual),
            )
        assert kb.unblock_task(conn, manual) is True
        assert kbd.check_respawn_guard(conn, manual) == "active_pr"


def test_same_second_review_transitions_lift_in_order_and_fail_closed_in_reverse(
    kanban_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under a frozen clock:
    - PR comment -> ``request_changes`` (even followed by a trailing non-PR note)
      lifts ``active_pr``.
    - ``request_changes`` -> PR comment stays guarded (``active_pr``).
    - PR comment -> ``reopen_review_task`` -> trailing non-PR CLI reason comment
      lifts ``active_pr``.
    - Unlinked raw-SQL PR comment tied on the same second stays fail-closed."""
    frozen = 1_800_001_000
    monkeypatch.setattr(time, "time", lambda: float(frozen))

    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="same second changes_requested", assignee="dev")
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None
        assert kb.request_review(
            conn, tid, summary="PR ready", reviewer="reviewer", expected_run_id=claimed.current_run_id
        )
        rclaim = kb.claim_review_task(conn, tid)
        assert rclaim is not None
        kb.add_comment(
            conn, tid, author="reviewer", body="Please fix nits on https://github.com/acme/repo/pull/414"
        )
        ok, implementer = kb.request_changes(
            conn, tid, reason="fix nits", expected_run_id=rclaim.current_run_id
        )
        assert (ok, implementer) == (True, "dev")
        # Trailing non-PR comment in the same second must NOT undo the lift.
        kb.add_comment(conn, tid, author="operator", body="Plain follow-up note without PR URL")
        assert kbd.check_respawn_guard(conn, tid) is None

        # Reverse order in the same second: implementer opens a new PR after changes_requested -> guarded!
        kb.add_comment(
            conn, tid, author="dev", body="Opened follow-up https://github.com/acme/repo/pull/415"
        )
        assert kbd.check_respawn_guard(conn, tid) == "active_pr"

        # Same-second review_reopened + trailing CLI non-PR reason comment lifts cleanly.
        reopen_id = kb.create_task(conn, title="same second review_reopened", assignee="dev")
        c2 = kb.claim_task(conn, reopen_id)
        assert c2 is not None
        assert kb.request_review(
            conn, reopen_id, summary="ready", reviewer="reviewer", expected_run_id=c2.current_run_id
        )
        kb.add_comment(
            conn, reopen_id, author="operator", body="Reopening https://github.com/acme/repo/pull/416"
        )
        assert kb.reopen_review_task(conn, reopen_id) is True
        kb.add_comment(conn, reopen_id, author="operator", body="CHANGES REQUESTED: address lint")
        assert kbd.check_respawn_guard(conn, reopen_id) is None

        # Unlinked legacy raw-SQL comment tied on the same second fails closed.
        legacy = kb.create_task(conn, title="unlinked legacy tie", assignee="dev")
        with kb.write_txn(conn):
            conn.execute(
                "INSERT INTO task_comments (task_id, author, body, created_at) VALUES (?, 'dev', ?, ?)",
                (legacy, "Opened https://github.com/acme/repo/pull/417", frozen),
            )
            conn.execute(
                "INSERT INTO task_events (task_id, kind, payload, created_at) VALUES (?, 'changes_requested', ?, ?)",
                (legacy, json.dumps({"reason": "fix"}), frozen),
            )
        assert kbd.check_respawn_guard(conn, legacy) == "active_pr"


def test_initial_zero_run_promotions_across_all_paths_and_after_failed_launch(
    kanban_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ``todo`` child card with zero prior ``task_runs`` that received a parent
    PR citation before being promoted to ``ready`` via ``recompute_ready``
    (``promoted``), ``promote_task`` (``promoted_manual``), or dashboard
    ``status`` must lift ``active_pr`` — and retain that lift even if its first
    launch fails with an infrastructure ``spawn_failed`` run. A card that
    already had runs prior to promotion stays guarded."""
    frozen = 1_800_002_000
    monkeypatch.setattr(time, "time", lambda: float(frozen))

    with kbc.connect() as conn:
        # 1. Automatic recompute_ready promotion (`promoted`) + survives later failed launch.
        parent = kb.create_task(conn, title="parent", assignee="dev")
        child = kb.create_task(conn, title="child auto", assignee="dev", parents=[parent])
        child_before = kb.get_task(conn, child)
        assert child_before is not None and child_before.status == "todo"
        kb.add_comment(
            conn, child, author="parent-worker", body="Parent PR https://github.com/acme/repo/pull/410"
        )
        assert kb.complete_task(conn, parent, summary="parent done") is True
        kb.recompute_ready(conn)
        child_after = kb.get_task(conn, child)
        assert child_after is not None and child_after.status == "ready"
        assert kbd.check_respawn_guard(conn, child) is None

        # Infrastructure spawn refusal creates a task_runs row; once cooldown elapses,
        # pre-promotion PR citation must still stay lifted.
        _insert_run(
            conn,
            child,
            status="failed",
            outcome="spawn_failed",
            metadata={"infrastructure": True},
            ended_at=frozen - 1000,
        )
        assert kbd.check_respawn_guard(conn, child) is None

        # A NEW PR comment posted after the promotion must still guard.
        monkeypatch.setattr(time, "time", lambda: float(frozen + 5))
        kb.add_comment(conn, child, author="dev", body="Opened https://github.com/acme/repo/pull/419")
        assert kbd.check_respawn_guard(conn, child) == "active_pr"

        # 2. Manual CLI promotion (`promote_task` -> `promoted_manual`).
        monkeypatch.setattr(time, "time", lambda: float(frozen))
        manual_child = kb.create_task(conn, title="child manual", assignee="dev")
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status = 'todo' WHERE id = ?", (manual_child,))
        kb.add_comment(
            conn, manual_child, author="parent-worker", body="Parent PR https://github.com/acme/repo/pull/412"
        )
        ok, err = kb.promote_task(conn, manual_child, actor="operator", reason="ready now")
        assert (ok, err) == (True, None)
        assert kbd.check_respawn_guard(conn, manual_child) is None

        # 3. Dashboard `todo -> ready` status transition (`status` event stamped with from_status/zero_prior_runs).
        dash_child = kb.create_task(conn, title="child dashboard", assignee="dev")
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status = 'todo' WHERE id = ?", (dash_child,))
        kb.add_comment(
            conn, dash_child, author="parent-worker", body="Parent PR https://github.com/acme/repo/pull/413"
        )
        with kb.write_txn(conn):
            payload = kb._promotion_event_payload(
                conn, dash_child, "todo", "ready", status="ready", requested_status="ready"
            )
            conn.execute("UPDATE tasks SET status = 'ready' WHERE id = ?", (dash_child,))
            kb._append_event(conn, dash_child, "status", payload, created_at=frozen)
        assert kbd.check_respawn_guard(conn, dash_child) is None

        # 4. A card that ALREADY ran before promotion stays guarded.
        ran_before = kb.create_task(conn, title="already ran", assignee="dev")
        _insert_run(conn, ran_before, status="crashed", outcome="crashed", ended_at=frozen - 7200)
        kb.add_comment(
            conn, ran_before, author="dev", body="Opened https://github.com/acme/repo/pull/411"
        )
        with kb.write_txn(conn):
            payload = kb._promotion_event_payload(conn, ran_before, "todo", "ready")
            kb._append_event(conn, ran_before, "promoted", payload, created_at=frozen + 10)
        assert kbd.check_respawn_guard(conn, ran_before) == "active_pr"


def test_respawn_guarded_events_dedupe_across_ticks_including_legacy_iso_timestamps(
    kanban_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Consecutive ticks with the same guard reason write only ONE
    ``respawn_guarded`` DB event (even when an older ISO-text ``created_at``
    row exists on the card), while ``DispatchResult.respawn_guarded`` still
    reports the card every tick. A reason change or an intervening event emits
    a fresh row."""
    import hermes_cli.profiles as profmod

    monkeypatch.setattr(profmod, "profile_exists", lambda _name: True)

    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="guarded card", assignee="dev")
        # Legacy ISO-text timestamp sorts above INTEGER in SQLite; dedupe must use append order (rowid).
        with kb.write_txn(conn):
            conn.execute(
                "INSERT INTO task_events (task_id, kind, payload, created_at) "
                "VALUES (?, 'commented', '{\"author\":\"legacy\"}', '2026-01-01T00:00:00Z')",
                (tid,),
            )
        kb.add_comment(
            conn, tid, author="dev", body="Opened https://github.com/acme/repo/pull/901"
        )

        # dry_run writes zero respawn_guarded events.
        dry = kbd.dispatch_once(conn, dry_run=True, spawn_fn=lambda *_a: None)
        assert dry.respawn_guarded == [(tid, "active_pr")]
        assert [e.kind for e in kb.list_events(conn, tid)].count("respawn_guarded") == 0

        # Five real ticks with identical reason -> 1 DB row, reported in-memory every tick.
        for _ in range(5):
            tick = kbd.dispatch_once(conn, dry_run=False, spawn_fn=lambda *_a: None)
            assert tick.respawn_guarded == [(tid, "active_pr")]
        guarded_events = [e for e in kb.list_events(conn, tid) if e.kind == "respawn_guarded"]
        assert len(guarded_events) == 1
        assert guarded_events[0].payload == {"reason": "active_pr"}

        # Reason change (active_pr -> rate_limit_cooldown) appends a second row, then dedupes again.
        now = int(time.time())
        with kb.write_txn(conn):
            conn.execute(
                "INSERT INTO task_runs (task_id, profile, status, outcome, started_at, ended_at) "
                "VALUES (?, 'dev', 'rate_limited', 'rate_limited', ?, ?)",
                (tid, now, now),
            )
        for _ in range(3):
            tick = kbd.dispatch_once(conn, dry_run=False, spawn_fn=lambda *_a: None)
            assert tick.respawn_guarded == [(tid, "rate_limit_cooldown")]
        guarded_events = [e for e in kb.list_events(conn, tid) if e.kind == "respawn_guarded"]
        assert [e.payload for e in guarded_events] == [
            {"reason": "active_pr"},
            {"reason": "rate_limit_cooldown"},
        ]

        # Intervening event on the task (e.g. comment) -> next guarded tick records one fresh row.
        kb.add_comment(conn, tid, author="operator", body="Still waiting on quota")
        for _ in range(3):
            tick = kbd.dispatch_once(conn, dry_run=False, spawn_fn=lambda *_a: None)
            assert tick.respawn_guarded == [(tid, "rate_limit_cooldown")]
        guarded_events = [e for e in kb.list_events(conn, tid) if e.kind == "respawn_guarded"]
        assert len(guarded_events) == 3


def test_tick_scope_invalidates_on_external_connection_commit(
    kanban_home: Path,
) -> None:
    """If another SQLite connection commits a competing PR owner (or deletes
    the sole owner) mid-tick inside ``pr_ownership_scope``, the next guard
    check must invalidate the cached index and fail closed."""
    from hermes_cli.kanban_dispatch.pr_ownership import pr_ownership_scope

    with kbc.connect() as conn1, kbc.connect() as conn2:
        owner_a = kb.create_task(
            conn1,
            title="owner a",
            assignee="worker",
            completion_contract="https://github.com/acme/repo/pull/777",
        )
        coord1 = kb.create_task(conn1, title="coord 1", assignee="worker")
        coord2 = kb.create_task(conn1, title="coord 2", assignee="worker")
        kb.add_comment(conn1, coord1, author="worker", body="See https://github.com/acme/repo/pull/777")
        kb.add_comment(conn1, coord2, author="worker", body="See https://github.com/acme/repo/pull/777")
        assert owner_a

        with pr_ownership_scope(conn1):
            assert kbd.check_respawn_guard(conn1, coord1) is None

            # Another connection commits a second owner for PR #777 mid-tick.
            kb.create_task(
                conn2,
                title="competing owner b",
                assignee="worker",
                completion_contract="https://github.com/acme/repo/pull/777",
            )
            assert kbd.check_respawn_guard(conn1, coord2) == "active_pr"


def test_existing_guards_handoff_timing_and_tick_scope_preserved(
    kanban_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Other respawn guards (``blocker_auth``, ``recent_success``, same-second
    ``assigned`` tie via real ``add_comment`` + ``assign_task``) remain intact,
    and ``dispatch_once`` reuses one board ownership scan per unchanged tick."""
    import hermes_cli.kanban_dispatch.pr_ownership as po
    import hermes_cli.profiles as profmod

    monkeypatch.setattr(profmod, "profile_exists", lambda _name: True)

    with kbc.connect() as conn:
        coord, _s336, _s338, _s339 = _seed_foreign_pr_board(conn)
        coord2 = kb.create_task(conn, title="second coord", assignee="worker")
        kb.add_comment(
            conn, coord2, author="worker", body="See https://github.com/example/project/pull/336"
        )

        scans = 0
        real_build = po._build_board_index

        def counting_build(c, rx):
            nonlocal scans
            scans += 1
            return real_build(c, rx)

        monkeypatch.setattr(po, "_build_board_index", counting_build)
        res = kbd.dispatch_once(conn, dry_run=True)
        assert {coord, coord2} <= {s[0] for s in res.spawned}
        assert scans == 1, "expected one board publication scan shared across ready cards in a tick"

        # Adding a second owner on the same connection invalidates on the next tick.
        kb.create_task(
            conn,
            title="competing 336",
            assignee="worker",
            completion_contract="https://github.com/example/project/pull/336",
        )
        res2 = kbd.dispatch_once(conn, dry_run=True)
        assert dict(res2.respawn_guarded).get(coord2) == "active_pr"

        _insert_run(conn, coord, status="done", outcome="completed", ended_at=int(time.time()) - 60)
        assert kbd.check_respawn_guard(conn, coord) == "recent_success"

        auth_task = kb.create_task(conn, title="auth blocked", assignee="worker")
        _insert_run(
            conn,
            auth_task,
            status="failed",
            outcome="gave_up",
            error="429 quota exceeded",
            ended_at=int(time.time()) - 10,
        )
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET last_failure_error = '429 quota exceeded' WHERE id = ?",
                (auth_task,),
            )
        assert kbd.check_respawn_guard(conn, auth_task) == "blocker_auth"

        # Same-second assigned handoff via real add_comment + assign_task stays fail-closed.
        frozen = 1_800_003_000
        monkeypatch.setattr(time, "time", lambda: float(frozen))
        tie = kb.create_task(conn, title="same second assigned tie", assignee="dev")
        kb.add_comment(conn, tie, author="dev", body="Opened https://github.com/acme/repo/pull/700")
        assert kb.assign_task(conn, tie, "closer") is True
        assert kbd.check_respawn_guard(conn, tie) == "active_pr"


def test_kanban_db_dispatch_imports_cleanly_before_kanban_db() -> None:
    """Importing ``hermes_cli.kanban_db_dispatch`` before ``hermes_cli.kanban_db``
    must not trigger a circular ImportError."""
    proc = subprocess.run(
        [sys.executable, "-c", "import hermes_cli.kanban_db_dispatch as m; assert callable(m.check_respawn_guard)"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
