"""Only durable files may cross the completion/review boundary."""
from pathlib import Path

import pytest

from gateway.kanban_watchers_common import resolve_kanban_artifact_paths
from hermes_cli import kanban_db as kb
from tests.hermes_cli.test_kanban_relative_artifacts import _task, conn  # noqa: F401


@pytest.mark.parametrize("finish", [kb.complete_task, kb.request_review])
@pytest.mark.parametrize("kind", ["dir", "scratch"])
@pytest.mark.parametrize("bad", ["out/absent", "../other", "link", "absolute-link"])
def test_claimed_handoff_is_atomic(conn, tmp_path, finish, kind, bad):
    tid, root = _task(conn, tmp_path, kind)
    run = kb.claim_task(conn, tid)
    outside = root.parent / "other"
    outside.write_text("not a deliverable")
    (root / "link").symlink_to(outside)
    if bad == "absolute-link":
        bad = str(root / "link")
    with pytest.raises(kb.ArtifactPreservationError):
        finish(conn, tid, summary="report", expected_run_id=run.current_run_id,
               metadata={"artifacts": ["out/report.md", bad]})
    assert kb.get_task(conn, tid).status == "running" and root.exists()
    assert not kb.list_result_receipts(conn, tid) and not kb.list_attachments(conn, tid)
    assert not any(e.kind in ("completed", "review_requested") for e in kb.list_events(conn, tid))


def test_manual_refusals_never_become_uploads(conn, tmp_path):
    tid, root = _task(conn, tmp_path, "dir")
    outside = root.parent / "other"
    outside.write_text("not a deliverable")
    (root / "link").symlink_to(outside)
    Path("link").write_text("decoy")
    assert kb.complete_task(conn, tid, summary="report", metadata={"artifacts": ["out/report.md", "link"]})
    payload = next(e.payload for e in kb.list_events(conn, tid) if e.kind == "completed")
    assert payload["missing_artifacts"] == ["link"]
    receipt, = kb.list_result_receipts(conn, tid)
    entry, = kb.verify_result_receipt(conn, receipt)["artifacts"]
    assert Path(entry["path"]).read_text() == "real"
    assert resolve_kanban_artifact_paths(adapter=None, event_payload=payload, task=None) == [entry["path"]]
