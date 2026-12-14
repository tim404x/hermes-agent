"""Regression and contract tests for distinguishing upstream/parent handoff PR
URLs from worker-owned PRs in the ``active_pr`` respawn guard, plus
``respawn_guarded`` event deduplication.

Contract:
- A comment on ``task_id`` citing a GitHub PR URL does NOT trigger ``active_pr``
  when it is valid UTF-8, every PR URL ends on a clean segment boundary (or
  paired Markdown emphasis delimiter), and either:
  1. Cross-task provenance proves the comment was posted by a dispatcher-owned
     worker on a different existing task (``source_task_id != task_id`` on the
     linked ``commented`` event), and none of the cited PR URLs is self-claimed
     or ambiguous for ``task_id``; OR
  2. No ``source_task_id`` was recorded on the comment AND explicit structured
     board publication evidence (``tasks.completion_contract``,
     ``pr_contract_bound``, ``pr_acceptance(ok=True)``, canonical verified
     ``kanban_result_receipts`` manifests, or ``completed``/``review_requested``
     ``task_runs.metadata.published_pr``) attributes every cited PR URL in that
     comment to one or more distinct existing other tasks and not to ``task_id``.
- Explicit self-provenance (``source_task_id == task_id``), conflicting or
  malformed provenance, and non-existent ``source_task_id`` values ALWAYS fail
  closed and never fall through to structured foreign ownership.
- Everything ambiguous fails closed (keeps ``active_pr``): genuine worker-owned
  PR comments (including ``local-only`` cards), mixed own+foreign comments,
  free-form metadata keys (``pr_url``/``pr``) alone without cross-task
  provenance, non-publication run outcomes, duplicate JSON keys, BLOB task IDs,
  invalid UTF-8 comment bodies, tampered/malformed receipts, unrecognized URL
  segment continuations, and oversized PR numbers.
- Tick-scoped ownership caching invalidates on local/cross-connection writes,
  rejects snapshots raced by a concurrent commit, and never caches caller-owned
  uncommitted transactions.
- Consecutive identical ``respawn_guarded`` DB events are deduplicated by
  append order (``rowid DESC``), immune to legacy ISO-text ``created_at`` rows.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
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
            "(task_id, profile, status, outcome, started_at, ended_at, summary, metadata) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (task_id, profile, status, outcome, st, en, summary, raw_meta),
        )
        assert cur.lastrowid is not None
        return int(cur.lastrowid)


def _complete_with_verified_receipt(
    conn: sqlite3.Connection,
    task_id: str,
    *,
    metadata: dict | None = None,
    summary: str = "completed",
    clear_run_metadata: bool = False,
) -> kbrr.ResultReceipt:
    claimed = kb.claim_task(conn, task_id)
    assert claimed is not None
    assert kb.complete_task(
        conn,
        task_id,
        summary=summary,
        metadata=metadata,
        expected_run_id=claimed.current_run_id,
    )
    receipts = kbrr.list_result_receipts(conn, task_id)
    assert receipts
    receipt = receipts[-1]
    kbrr.verify_result_receipt(conn, receipt, check_artifacts=False)
    if clear_run_metadata:
        with kb.write_txn(conn):
            conn.execute("UPDATE task_runs SET metadata = NULL WHERE task_id = ?", (task_id,))
    return receipt


def test_parent_handoff_comment_pr505_does_not_trip_active_pr(
    kanban_home: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Parent handoff comment citing PR #505 on a dependency-waiting child card:

    A child card links an incomplete parent and blocks with ``kind='dependency'``
    (parking in ``todo``). The parent posts a handoff comment on the child citing
    the parent's PR #505, then completes with ``metadata.published_pr`` set to
    PR #505. When ``recompute_ready`` promotes the child back to ``ready``,
    ``active_pr`` must NOT fire — both for legacy comments without
    ``source_task_id`` and for comments carrying cross-task ``source_task_id``
    provenance.
    """
    import hermes_cli.config as cfgmod
    import hermes_cli.profiles as profmod

    monkeypatch.setattr(profmod, "profile_exists", lambda name: True)
    monkeypatch.setattr(cfgmod, "load_config", lambda *a, **k: {})

    pr505 = "https://github.com/example/repo/pull/505"
    handoff_body = (
        "[PARENT HANDOFF READY · PR #505 (`a1b2c3d4`)]\n\n"
        f"- **PR:** {pr505} (`fix/upstream-patch` -> `feat/downstream-stack`)\n"
        "- All CI checks passed."
    )

    with kbc.connect() as conn:
        # Case A: Legacy comment (no source_task_id) resolved via parent's
        # structured published_pr metadata.
        parent = kb.create_task(conn, title="parent fix", assignee="worker")
        child = kb.create_task(conn, title="downstream consumer", assignee="worker")
        child_claim = kb.claim_task(conn, child)
        assert child_claim is not None
        kb.link_tasks(conn, parent, child, expected_child_run_id=child_claim.current_run_id)
        assert kb.block_task(
            conn, child, reason=f"Waiting on parent {parent}",
            kind="dependency", expected_run_id=child_claim.current_run_id,
        )
        child_row = kb.get_task(conn, child)
        assert child_row is not None and child_row.status == "todo"

        parent_claim = kb.claim_task(conn, parent)
        assert parent_claim is not None
        kb.add_comment(conn, child, author="worker", body=handoff_body, kind="note")
        assert kb.complete_task(
            conn,
            parent,
            summary="Upstream fix ready in PR #505",
            metadata={"published_pr": pr505},
            expected_run_id=parent_claim.current_run_id,
        )
        child_after = kb.get_task(conn, child)
        assert child_after is not None and child_after.status == "ready"

        assert kbd.check_respawn_guard(conn, child) is None
        res = kbd.dispatch_once(conn, dry_run=True)
        assert child in [s[0] for s in res.spawned]
        assert dict(res.respawn_guarded).get(child) is None

        # Case B: Cross-task source_task_id provenance (upstream handoff citing
        # PR #502 before upstream finishes, or when upstream only wrote pr_url).
        pr502 = "https://github.com/example/repo/pull/502"
        upstream = kb.create_task(conn, title="upstream adapter", assignee="worker")
        consumer = kb.create_task(conn, title="consumer pipeline", assignee="worker")
        kb.add_comment(
            conn,
            consumer,
            author="worker",
            body=f"[UPSTREAM HANDOFF FROM `{upstream}`]\n- **PR:** **{pr502}**",
            kind="note",
            source_task_id=upstream,
        )
        assert kbd.check_respawn_guard(conn, consumer) is None

        _insert_run(conn, upstream, outcome="completed", metadata={"pr_url": pr502})
        assert kbd.check_respawn_guard(conn, consumer) is None


def test_multi_wave_foreign_pr_ownership_does_not_trip_active_pr(kanban_home: Path) -> None:
    """When two upstream wave cards both published the same PR, a downstream
    consumer receiving a handoff comment citing that PR must NOT trip
    ``active_pr``, while both owning wave cards still fail closed."""
    pr496 = "https://github.com/example/repo/pull/496"
    old_end = int(time.time()) - 7200  # outside recent_success 1h window
    with kbc.connect() as conn:
        wave1 = kb.create_task(conn, title="wave1", assignee="worker")
        wave2 = kb.create_task(conn, title="wave2", assignee="worker")
        consumer = kb.create_task(conn, title="consumer", assignee="worker")

        _insert_run(
            conn, wave1, outcome="completed", metadata={"published_pr": pr496},
            started_at=old_end - 300, ended_at=old_end,
        )
        _insert_run(
            conn, wave2, outcome="completed", metadata={"published_pr": pr496},
            started_at=old_end - 300, ended_at=old_end,
        )

        kb.add_comment(conn, consumer, author="worker", body=f"Wire {pr496} into pipeline.")
        kb.add_comment(conn, wave1, author="worker", body=f"Opened {pr496}")
        kb.add_comment(conn, wave2, author="worker", body=f"Stacked on {pr496}")

        assert kbd.check_respawn_guard(conn, consumer) is None
        assert kbd.check_respawn_guard(conn, wave1) == "active_pr"
        assert kbd.check_respawn_guard(conn, wave2) == "active_pr"


def test_explicit_provenance_cannot_be_overridden_by_foreign_contract(kanban_home: Path) -> None:
    """Self-provenance (``source_task_id == task_id``), conflicting source
    events, malformed ``source_task_id``, and non-existent ``source_task_id``
    must ALWAYS fail closed — even when another task lists the exact same PR
    in ``completion_contract`` or ``published_pr``."""
    pr_shared = "https://github.com/example/repo/pull/601"
    with kbc.connect() as conn:
        # Another task claims pr_shared in completion_contract.
        kb.create_task(conn, title="other card", assignee="w", completion_contract=pr_shared)

        # 1. Own worker posted the comment (source_task_id == self) -> MUST stay guarded!
        self_card = kb.create_task(conn, title="author card", assignee="w")
        kb.add_comment(
            conn, self_card, author="w", body=f"Opened {pr_shared}",
            source_task_id=self_card,
        )
        assert kbd.check_respawn_guard(conn, self_card) == "active_pr"

        # 2. Non-existent source_task_id -> MUST stay guarded even with foreign owner!
        ghost_card = kb.create_task(conn, title="ghost src", assignee="w")
        kb.add_comment(
            conn, ghost_card, author="w", body=f"Opened {pr_shared}",
            source_task_id="t_does_not_exist",
        )
        assert kbd.check_respawn_guard(conn, ghost_card) == "active_pr"

        # 3. Conflicting commented events for same comment_id -> MUST stay guarded!
        conflict_card = kb.create_task(conn, title="conflict src", assignee="w")
        other1 = kb.create_task(conn, title="other1", assignee="w")
        other2 = kb.create_task(conn, title="other2", assignee="w")
        cid = kb.add_comment(
            conn, conflict_card, author="w", body=f"Handoff {pr_shared}",
            source_task_id=other1,
        )
        with kb.write_txn(conn):
            kb._append_event(
                conn, conflict_card, "commented",
                {"author": "w", "len": 10, "kind": "note", "comment_id": cid, "source_task_id": other2},
            )
        assert kbd.check_respawn_guard(conn, conflict_card) == "active_pr"

        # 4. Malformed non-string source_task_id -> MUST stay guarded!
        bad_src_card = kb.create_task(conn, title="bad src", assignee="w")
        cid_bad = kb.add_comment(conn, bad_src_card, author="w", body=f"Handoff {pr_shared}")
        with kb.write_txn(conn):
            kb._append_event(
                conn, bad_src_card, "commented",
                {"author": "w", "len": 10, "kind": "note", "comment_id": cid_bad, "source_task_id": 12345},
            )
        assert kbd.check_respawn_guard(conn, bad_src_card) == "active_pr"


def test_own_worker_pr_comment_and_mixed_comments_stay_guarded(kanban_home: Path) -> None:
    """Genuine worker-owned open PR comments, mixed own+foreign comments, and
    handoff ordering with newer foreign comments behave correctly."""
    pr501 = "https://github.com/example/repo/pull/501"
    pr505 = "https://github.com/example/repo/pull/505"
    with kbc.connect() as conn:
        parent = kb.create_task(conn, title="parent", assignee="worker")
        _insert_run(conn, parent, outcome="completed", metadata={"published_pr": pr505})

        # 1. Card with BOTH its own PR comment (PR #501) AND a parent handoff
        # comment (PR #505) stays guarded because of its own PR comment.
        own_card = kb.create_task(conn, title="own pr", assignee="worker")
        kb.add_comment(
            conn, own_card, author="worker", body=f"Opened {pr501}",
            source_task_id=own_card,
        )
        kb.add_comment(
            conn, own_card, author="worker", body=f"Parent handoff {pr505}",
            source_task_id=parent,
        )
        assert kbd.check_respawn_guard(conn, own_card) == "active_pr"

        # 2. Handoff ordering: backdate own PR comment, hand off to closer,
        # then parent posts a NEWER foreign handoff comment -> still None!
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE task_comments SET created_at = created_at - 60 WHERE task_id = ?",
                (own_card,),
            )
        assert kb.assign_task(conn, own_card, "closer") is True
        kb.add_comment(
            conn, own_card, author="worker", body=f"Newer parent note {pr505}",
            source_task_id=parent,
        )
        assert kbd.check_respawn_guard(conn, own_card) is None

        # 3. Single comment mixing foreign PR #505 and unowned/self PR #501 fails closed.
        mixed = kb.create_task(conn, title="mixed", assignee="worker")
        kb.add_comment(conn, mixed, author="worker", body=f"Built {pr501} on top of {pr505}")
        assert kbd.check_respawn_guard(conn, mixed) == "active_pr"

        claimed_card = kb.create_task(
            conn, title="self claimed", assignee="worker", completion_contract=pr501,
        )
        kb.add_comment(
            conn, claimed_card, author="worker",
            body=f"Cross-note citing {pr505} and {pr501}",
            source_task_id=parent,
        )
        assert kbd.check_respawn_guard(conn, claimed_card) == "active_pr"


def test_structured_publication_sources_and_fail_closed_boundaries(kanban_home: Path) -> None:
    """Verify explicit structured publication sources clear foreign PR citations
    while corrupt JSON/UTF-8/BLOB/receipts and bad URL boundaries fail closed."""
    with kbc.connect() as conn:
        # 1. tasks.completion_contract
        pr1 = "https://github.com/example/repo/pull/101"
        kb.create_task(conn, title="contract owner", assignee="w", completion_contract=pr1)
        c1 = kb.create_task(conn, title="c1", assignee="w")
        kb.add_comment(conn, c1, author="w", body=f"See **{pr1}**")
        assert kbd.check_respawn_guard(conn, c1) is None

        # 2. pr_contract_bound event
        pr2 = "https://github.com/example/repo/pull/102"
        o2 = kb.create_task(conn, title="bound owner", assignee="w")
        with kb.write_txn(conn):
            kb._append_event(conn, o2, "pr_contract_bound", {"pr": pr2})
        c2 = kb.create_task(conn, title="c2", assignee="w")
        kb.add_comment(conn, c2, author="w", body=f"See {pr2}/files")
        assert kbd.check_respawn_guard(conn, c2) is None

        # 3. pr_acceptance(ok=True) vs ok=False
        pr3 = "https://github.com/example/repo/pull/103"
        pr3_bad = "https://github.com/example/repo/pull/104"
        o3 = kb.create_task(conn, title="accept owner", assignee="w")
        with kb.write_txn(conn):
            kb._append_event(conn, o3, "pr_acceptance", {"ok": True, "pr_url": pr3})
            kb._append_event(conn, o3, "pr_acceptance", {"ok": False, "pr_url": pr3_bad})
        c3 = kb.create_task(conn, title="c3", assignee="w")
        kb.add_comment(conn, c3, author="w", body=f"See {pr3}")
        assert kbd.check_respawn_guard(conn, c3) is None
        c3_bad = kb.create_task(conn, title="c3_bad", assignee="w")
        kb.add_comment(conn, c3_bad, author="w", body=f"See {pr3_bad}")
        assert kbd.check_respawn_guard(conn, c3_bad) == "active_pr"

        # 4. Canonical verified receipt (even with run metadata cleared)
        pr4 = "https://github.com/example/repo/pull/105"
        o4 = kb.create_task(conn, title="receipt owner", assignee="w")
        _complete_with_verified_receipt(
            conn, o4, metadata={"published_pr": pr4}, clear_run_metadata=True,
        )
        c4 = kb.create_task(conn, title="c4", assignee="w")
        kb.add_comment(conn, c4, author="w", body=f"See {pr4}")
        assert kbd.check_respawn_guard(conn, c4) is None

        # 5. Tampered / bad-digest / unsupported-schema receipt fails closed
        pr4_bad = "https://github.com/example/repo/pull/115"
        o4_bad = kb.create_task(conn, title="bad receipt owner", assignee="w")
        board_id = kbrr.ensure_board_id(conn)
        bad_manifest = json.dumps({
            "schema": "kanban_result_manifest_v999",
            "completion_id": "rcpt_bad",
            "board_id": board_id,
            "task_id": o4_bad,
            "input_rev": "rev0",
            "attempt": 1,
            "run_id": 1,
            "status": "done",
            "artifact_uri": f"receipt://{board_id}/rcpt_bad/manifest",
            "artifacts": [],
            "metadata": {"published_pr": pr4_bad},
        })
        with kb.write_txn(conn):
            conn.execute(
                "INSERT INTO kanban_result_receipts "
                "(completion_id, board_id, task_id, input_rev, attempt, run_id, status, "
                "artifact_uri, sha256, manifest_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    "rcpt_bad", board_id, o4_bad, "rev0", 1, 1, "done",
                    f"receipt://{board_id}/rcpt_bad/manifest",
                    hashlib.sha256(bad_manifest.encode("utf-8")).hexdigest(),
                    bad_manifest, int(time.time()),
                ),
            )
        c4_bad = kb.create_task(conn, title="c4_bad", assignee="w")
        kb.add_comment(conn, c4_bad, author="w", body=f"See {pr4_bad}")
        assert kbd.check_respawn_guard(conn, c4_bad) == "active_pr"

        # 6. Free-form pr_url on another task without source_task_id fails closed
        pr5 = "https://github.com/example/repo/pull/106"
        reviewer = kb.create_task(conn, title="review card", assignee="w")
        _insert_run(conn, reviewer, outcome="completed", metadata={"pr_url": pr5})
        author_card = kb.create_task(conn, title="author card", assignee="w")
        kb.add_comment(conn, author_card, author="w", body=f"Opened {pr5}")
        assert kbd.check_respawn_guard(conn, author_card) == "active_pr"

        # 7. Duplicate JSON keys in metadata fail closed
        pr_dup = "https://github.com/example/repo/pull/108"
        dup_owner = kb.create_task(conn, title="dup key owner", assignee="w")
        _insert_run(
            conn, dup_owner, outcome="completed",
            metadata=(
                '{"published_pr": "https://github.com/example/repo/pull/109", '
                f'"published_pr": "{pr_dup}"}}'
            ),
        )
        c_dup = kb.create_task(conn, title="c_dup", assignee="w")
        kb.add_comment(conn, c_dup, author="w", body=f"See {pr_dup}")
        assert kbd.check_respawn_guard(conn, c_dup) == "active_pr"

        # 8. BLOB tasks.id with valid completion_contract fails closed
        pr_blob = "https://github.com/example/repo/pull/110"
        with kb.write_txn(conn):
            conn.execute(
                "INSERT INTO tasks (id, title, body, status, assignee, created_at, completion_contract) "
                "VALUES (?, 'blob id', '', 'done', 'w', ?, ?)",
                (b"t_blob_owner", int(time.time()), pr_blob),
            )
        c_blob = kb.create_task(conn, title="c_blob", assignee="w")
        kb.add_comment(conn, c_blob, author="w", body=f"See {pr_blob}")
        assert kbd.check_respawn_guard(conn, c_blob) == "active_pr"

        # 9. Invalid UTF-8 bytes in comment body fail closed even for a foreign PR
        c_bad_utf8 = kb.create_task(conn, title="bad utf8 comment", assignee="w")
        with kb.write_txn(conn):
            conn.execute(
                "INSERT INTO task_comments (task_id, author, body, created_at, kind) "
                "VALUES (?, 'w', ?, ?, 'note')",
                (c_bad_utf8, b"bad \xff bytes " + pr1.encode("utf-8"), int(time.time())),
            )
        assert kbd.check_respawn_guard(conn, c_bad_utf8) == "active_pr"

        # 10. Bad URL segment boundaries fail closed (including unclosed Markdown chars)
        for suffix in ("%33", "_extra", "*extra"):
            c_seg = kb.create_task(conn, title=f"bad seg {suffix}", assignee="w")
            kb.add_comment(conn, c_seg, author="w", body=f"Check {pr1}{suffix}")
            assert kbd.check_respawn_guard(conn, c_seg) == "active_pr"

        # 11. Oversized PR digits fail closed without raising
        c8 = kb.create_task(conn, title="huge pr", assignee="w")
        kb.add_comment(conn, c8, author="w", body="https://github.com/example/repo/pull/" + "9" * 40)
        assert kbd.check_respawn_guard(conn, c8) == "active_pr"

        # 12. Diagnostic worker_output in a crashed run does NOT self-claim a foreign PR
        c9 = kb.create_task(conn, title="coord crashed printing sibling", assignee="w")
        _insert_run(conn, c9, outcome="crashed", metadata={"worker_output": f"saw {pr1}"})
        kb.add_comment(conn, c9, author="w", body=f"Handoff {pr1}")
        assert kbd.check_respawn_guard(conn, c9) is None


def test_pr_ownership_cache_concurrency_rollback_and_scan_reuse(
    kanban_home: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tick-scoped board ownership cache:
    1. Invalidates on cross-connection WAL commits;
    2. Refuses to cache a snapshot raced by a concurrent WAL commit during build;
    3. Never caches uncommitted state from a caller-owned transaction rollback;
    4. Builds the board index at most ONCE across multiple guarded cards in one tick.
    """
    import hermes_cli.config as cfgmod
    import hermes_cli.profiles as profmod
    from hermes_cli.kanban_dispatch import pr_ownership as po

    monkeypatch.setattr(profmod, "profile_exists", lambda name: True)
    monkeypatch.setattr(cfgmod, "load_config", lambda *a, **k: {})

    pr200 = "https://github.com/example/repo/pull/200"
    pr201 = "https://github.com/example/repo/pull/201"
    pr202 = "https://github.com/example/repo/pull/202"

    with kbc.connect() as conn1, kbc.connect() as conn2:
        owner = kb.create_task(conn1, title="owner", assignee="w", completion_contract=pr200)
        card = kb.create_task(conn1, title="consumer", assignee="w")
        kb.add_comment(conn1, card, author="w", body=f"Waiting on {pr200}")

        # 1. Cross-connection delete invalidates tick cache.
        with po.pr_ownership_scope(conn1):
            assert kbd.check_respawn_guard(conn1, card) is None
            with kb.write_txn(conn2):
                conn2.execute("DELETE FROM tasks WHERE id = ?", (owner,))
            assert kbd.check_respawn_guard(conn1, card) == "active_pr"

        # 2. Concurrent WAL delete DURING index construction must not poison cache.
        owner2 = kb.create_task(conn1, title="owner2", assignee="w", completion_contract=pr201)
        card2 = kb.create_task(conn1, title="consumer2", assignee="w")
        kb.add_comment(conn1, card2, author="w", body=f"Waiting on {pr201}")
        real_scan = po._scan_tasks_and_contracts
        raced = [False]

        def racing_scan(c, idx, rx):
            real_scan(c, idx, rx)
            if not raced[0]:
                raced[0] = True
                with kb.write_txn(conn2):
                    conn2.execute("DELETE FROM tasks WHERE id = ?", (owner2,))

        monkeypatch.setattr(po, "_scan_tasks_and_contracts", racing_scan)
        with po.pr_ownership_scope(conn1):
            assert kbd.check_respawn_guard(conn1, card2) == "active_pr"
            assert kbd.check_respawn_guard(conn1, card2) == "active_pr"
        monkeypatch.setattr(po, "_scan_tasks_and_contracts", real_scan)

        # 3. Caller-owned transaction rollback must never leave stale cached ownership.
        card3 = kb.create_task(conn1, title="consumer3", assignee="w")
        kb.add_comment(conn1, card3, author="w", body=f"Waiting on {pr202}")
        with po.pr_ownership_scope(conn1):
            conn1.execute("BEGIN")
            conn1.execute(
                "INSERT INTO tasks (id, title, body, status, assignee, created_at, completion_contract) "
                "VALUES ('t_rolled_back', 'tmp', '', 'done', 'w', ?, ?)",
                (int(time.time()), pr202),
            )
            assert kbd.check_respawn_guard(conn1, card3) is None
            conn1.rollback()
            assert kbd.check_respawn_guard(conn1, card3) == "active_pr"

        # 4. Multiple guarded cards in one dispatch_once tick build the index ONCE.
        for i in range(3):
            g = kb.create_task(conn1, title=f"guarded-{i}", assignee="w")
            kb.add_comment(conn1, g, author="w", body=f"Opened https://github.com/example/repo/pull/{800 + i}")
        builds = [0]
        real_build = po._build_board_index

        def counting_build(c, rx):
            builds[0] += 1
            return real_build(c, rx)

        monkeypatch.setattr(po, "_build_board_index", counting_build)
        kbd.dispatch_once(conn1, dry_run=False)
        assert builds[0] == 1


def test_respawn_guarded_events_deduplicated_across_ticks_and_legacy_iso(
    kanban_home: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeated dispatcher ticks must write one ``respawn_guarded`` DB event per
    consecutive identical guard streak (even with legacy ISO-text timestamps),
    while still reporting the card in ``DispatchResult.respawn_guarded``."""
    import hermes_cli.config as cfgmod
    import hermes_cli.profiles as profmod

    monkeypatch.setattr(profmod, "profile_exists", lambda name: True)
    monkeypatch.setattr(cfgmod, "load_config", lambda *a, **k: {})

    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="guarded card", assignee="worker")
        with kb.write_txn(conn):
            conn.execute(
                "INSERT INTO task_events (task_id, run_id, kind, payload, created_at) "
                "VALUES (?, NULL, 'commented', '{}', '2026-01-01T00:00:00Z')",
                (tid,),
            )
        kb.add_comment(
            conn, tid, author="worker",
            body="Opened https://github.com/example/repo/pull/777",
        )
        res1 = kbd.dispatch_once(conn, dry_run=False)
        res2 = kbd.dispatch_once(conn, dry_run=False)
        res3 = kbd.dispatch_once(conn, dry_run=False)

        assert dict(res1.respawn_guarded).get(tid) == "active_pr"
        assert dict(res2.respawn_guarded).get(tid) == "active_pr"
        assert dict(res3.respawn_guarded).get(tid) == "active_pr"

        guarded_rows = [e for e in kb.list_events(conn, tid) if e.kind == "respawn_guarded"]
        assert len(guarded_rows) == 1

        kb.add_comment(conn, tid, author="worker", body="Still waiting on CI")
        res4 = kbd.dispatch_once(conn, dry_run=False)
        assert dict(res4.respawn_guarded).get(tid) == "active_pr"
        guarded_rows_after = [e for e in kb.list_events(conn, tid) if e.kind == "respawn_guarded"]
        assert len(guarded_rows_after) == 2


def test_legacy_task_comments_without_id_column_still_guards(kanban_home: Path) -> None:
    """A legacy ``task_comments`` table lacking an explicit ``id`` column must
    not crash ``check_respawn_guard`` and must preserve ``active_pr``."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="legacy comments", assignee="w")
        with kb.write_txn(conn):
            conn.execute("DROP TABLE task_comments")
            conn.execute(
                "CREATE TABLE task_comments ("
                "task_id TEXT NOT NULL, author TEXT NOT NULL, "
                "body TEXT NOT NULL, created_at INTEGER NOT NULL)"
            )
            conn.execute(
                "INSERT INTO task_comments (task_id, author, body, created_at) VALUES (?, 'w', ?, ?)",
                (tid, "Opened https://github.com/example/repo/pull/912", int(time.time())),
            )
        assert kbd.check_respawn_guard(conn, tid) == "active_pr"


def test_kanban_comment_tool_stamps_source_task_id_for_owned_worker_only(
    kanban_home: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end tool test:
    - Dispatcher-owned worker on ``parent`` commenting on ``child`` stamps
      ``source_task_id == parent`` -> child is NOT guarded.
    - Worker commenting on its own ``child`` stamps ``source_task_id == child``
      -> child IS guarded.
    - Non-owned inherited context (e.g. cron fired beside a worker where
      ``owned_kanban_task()`` returns None) does NOT stamp ``source_task_id``.
    """
    from tools import kanban_tools as kt

    pr505 = "https://github.com/example/repo/pull/505"
    pr501 = "https://github.com/example/repo/pull/501"
    pr508 = "https://github.com/example/repo/pull/508"
    with kbc.connect() as conn:
        parent = kb.create_task(conn, title="parent", assignee="worker")
        child = kb.create_task(conn, title="child", assignee="worker")
        other = kb.create_task(conn, title="other", assignee="worker")

    # 1. Parent worker posts handoff comment on child via kanban_comment tool.
    monkeypatch.setenv("HERMES_KANBAN_TASK", parent)
    monkeypatch.setenv("HERMES_PROFILE", "worker")
    raw_resp = kt._handle_comment({
        "task_id": child,
        "body": f"[PARENT HANDOFF] PR ready: {pr505}",
    })
    resp = json.loads(raw_resp)
    assert resp["ok"] is True
    cid = resp["comment_id"]

    with kbc.connect() as conn:
        commented = [e for e in kb.list_events(conn, child) if e.kind == "commented"][-1]
        assert commented.payload is not None
        assert commented.payload["comment_id"] == cid
        assert commented.payload["source_task_id"] == parent
        assert kbd.check_respawn_guard(conn, child) is None

    # 2. Child's own worker posts its own PR comment -> MUST trigger active_pr.
    monkeypatch.setenv("HERMES_KANBAN_TASK", child)
    raw_own = kt._handle_comment({
        "task_id": child,
        "body": f"Opened own PR: {pr501}",
    })
    assert json.loads(raw_own)["ok"] is True
    with kbc.connect() as conn:
        assert kbd.check_respawn_guard(conn, child) == "active_pr"

    # 3. Non-owned inherited env (owned_kanban_task() -> None) omits source_task_id.
    monkeypatch.setenv("HERMES_KANBAN_TASK", parent)
    monkeypatch.setattr(kt, "owned_kanban_task", lambda: None)
    raw_inherited = kt._handle_comment({
        "task_id": other,
        "body": f"Unowned context citing {pr508}",
    })
    assert json.loads(raw_inherited)["ok"] is True
    with kbc.connect() as conn:
        ev = [e for e in kb.list_events(conn, other) if e.kind == "commented"][-1]
        assert ev.payload is not None
        assert "source_task_id" not in ev.payload
        assert kbd.check_respawn_guard(conn, other) == "active_pr"
