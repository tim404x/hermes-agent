"""Regression tests for PR-B Workstream 2: Atomic Delegation Completion + Delivery Outbox.

Reproduces and guards against the P0 contradiction where an async delegation row ended up
with ``state='running'`` and ``delivery_state='delivered'`` (or enqueued an externally
deliverable completion event after the durable terminal commit failed).
"""
from __future__ import annotations

import sqlite3
import time

import pytest

from agent.subagents import background as bg
from persistence.authority.coordination import OwnerStamp
from persistence.core.errors import AuthorityRefusal
from persistence_assembly import open_persistence, profile_scope
from terminal_backends.process_registry import process_registry


def _dispatch_sample(store, delegation_id: str = "deleg-atomic-1") -> None:
    now = time.time()
    store.coordination.record_delegation_dispatch(
        delegation_id=delegation_id,
        origin_session="agent:main:telegram:dm:1",
        origin_ui_session_id="ui-1",
        parent_session_id="parent-1",
        dispatched_at=now,
        owner=OwnerStamp(pid=1234, started_at=1),
        task={"goal": "audit", "group_id": "g1"},
    )


def test_repository_rejects_delivered_without_terminal_state_and_event(tmp_path):
    """Repository must refuse claiming or marking 'delivered' while state='running' or event is NULL."""
    with open_persistence(profile_scope(home=tmp_path)) as store:
        _dispatch_sample(store, "d-running")

        # Cannot claim or mark delivered before terminal state & event are durably committed.
        assert store.coordination.claim_delivery(delegation_id="d-running", claim_id="c1") is False
        assert store.coordination.complete_delivery(delegation_id="d-running", claim_id="c1") is False
        assert store.coordination.mark_delegation_delivered(delegation_id="d-running") is False

        # Cannot commit non-terminal state='running' or event=None via record_delegation_completion.
        with pytest.raises(AuthorityRefusal) as exc_state:
            store.coordination.record_delegation_completion(
                delegation_id="d-running",
                state="running",
                completed_at=time.time(),
                event={"status": "running"},
                result={"summary": "nope"},
            )
        assert exc_state.value.reason == "invalid_params"

        with pytest.raises(AuthorityRefusal) as exc_event:
            store.coordination.record_delegation_completion(
                delegation_id="d-running",
                state="completed",
                completed_at=time.time(),
                event=None,
                result={"summary": "nope"},
            )
        assert exc_event.value.reason == "invalid_params"

        # Verify raw DB row never entered the contradictory running+delivered state.
        conn = sqlite3.connect(str(tmp_path / "state.db"))
        row = conn.execute(
            "SELECT state, delivery_state, event_json FROM async_delegations WHERE delegation_id=?",
            ("d-running",),
        ).fetchone()
        conn.close()
        assert row == ("running", "pending", None)

        # Once terminal state + event commit atomically, claim + complete succeed cleanly.
        store.coordination.record_delegation_completion(
            delegation_id="d-running",
            state="completed",
            completed_at=time.time(),
            event={"delegation_id": "d-running", "status": "completed", "summary": "ok"},
            result={"status": "completed", "summary": "ok"},
            delivery="pending",
        )
        assert store.coordination.claim_delivery(delegation_id="d-running", claim_id="c2") is True
        assert store.coordination.complete_delivery(delegation_id="d-running", claim_id="c2") is True

        conn = sqlite3.connect(str(tmp_path / "state.db"))
        final_row = conn.execute(
            "SELECT state, delivery_state, delivered_at FROM async_delegations WHERE delegation_id=?",
            ("d-running",),
        ).fetchone()
        conn.close()
        assert final_row[0] == "completed"
        assert final_row[1] == "delivered"
        assert final_row[2] is not None


def test_background_withholds_external_notification_when_durable_commit_fails(monkeypatch):
    """When _persist_completion raises, _push_completion_event must NOT enqueue an externally
    deliverable notification onto completion_queue."""
    pushed: list[dict] = []

    class _FakeQueue:
        def put(self, item):
            pushed.append(item)

    monkeypatch.setattr(process_registry, "completion_queue", _FakeQueue())
    monkeypatch.setattr(
        bg,
        "_persist_completion",
        lambda *_a, **_k: (_ for _ in ()).throw(sqlite3.OperationalError("database is locked")),
    )

    record = {
        "delegation_id": "deleg-fail-commit",
        "goal": "audit",
        "parent_session_id": "p1",
        "parent_session_key": "agent:main:telegram:dm:1",
        "group_id": "g1",
        "dispatched_at": time.time(),
        "batch_id": "b1",
        "batch_size": 1,
    }
    bg._push_completion_event(record, {"status": "completed", "summary": "done"}, "completed")
    assert pushed == [], "External completion notification must not be enqueued when durable commit failed"
