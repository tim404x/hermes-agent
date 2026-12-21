"""Regression tests for clean Kanban notification ping layout."""

from types import SimpleNamespace

import pytest

from gateway.kanban_watchers_notifier import (
    _KanbanNotification,
    _clip_words,
    _fmt_completed,
    _fmt_review_requested,
)


def _make_notif(title: str, board: str = "default", assignee: str = "kepler", task_id: str = "t_26d60a34"):
    d = {
        "sub": {"task_id": task_id, "platform": "telegram", "chat_id": "123", "delivery_mode": "notify+wake"},
        "task": SimpleNamespace(title=title, assignee=assignee, result=None),
        "board": board,
        "events": [],
    }
    return _KanbanNotification(runner=None, d=d, platform_cls=None, sub_fail_counts={})


def test_clip_words_avoids_mid_word_cutoff():
    text = "Built live benchmark on 4xH100 and root-fixed commercial-clean Arm 2B ViPE dense bundle adjustment"
    out = _clip_words(text, 45)
    assert out.endswith("...")
    assert len(out) <= 45
    assert "commer" not in out


def test_review_requested_layout_hides_default_board_and_uses_blockquote():
    long_title = (
        "MONO WORLD M3 (Arm 2B): ViPE 1.2.0 Dual-Masked Dense DBA + DA3Metric + GTSAM 4.3 "
        "Challenger vs Arm 2A on Real Hub Phone Captures"
    )
    n = _make_notif(long_title, board="default", assignee="kepler")
    ev = SimpleNamespace(payload={"summary": "Completed 4xH100 benchmark cleanly and verified HTTP 404 teardown."})
    msg, wake, _ = _fmt_review_requested(ev, n)
    assert "[default]" not in msg
    assert "\u2014" not in msg
    assert msg.startswith("🟣 **KANBAN | Review** | `@kepler` | `t_26d60a34`\n\n**")
    assert "\n\n> " not in msg
    assert "\n\nCompleted 4xH100 benchmark cleanly" in msg
    assert wake == "Completed 4xH100 benchmark cleanly and verified HTTP 404 teardown."


def test_non_default_board_is_displayed_and_completed_uses_clean_card():
    n = _make_notif("Ship release", board="mlops", assignee="kepler", task_id="t_abc123")
    ev = SimpleNamespace(payload={"summary": "All gates passed."})
    msg, _, _ = _fmt_completed(ev, n)
    assert "`mlops` |" in msg
    assert msg.startswith("🟢 **KANBAN | Done** | `mlops` | `@kepler` | `t_abc123`\n\n**Ship release**\n\nAll gates passed.")


@pytest.mark.parametrize("source", ["completed", "review_requested", "legacy_result"])
def test_normal_title_and_handoff_reach_ping_and_wake_intact(source):
    title = "Check " * 29 + "routes"
    summary = "Verified each route. " * 28 + "Tests green."
    assert (len(title), len(summary)) == (180, 600)
    n = _make_notif(title)
    if source == "legacy_result":
        n.task.result = summary
        ev = SimpleNamespace(kind="completed", payload={})
    else:
        ev = SimpleNamespace(kind=source, payload={"summary": summary})
    msg = n.format_event(ev)
    assert msg.endswith(f"**{title}**\n\n{summary}")
    assert "..." not in msg
    assert n.wake_handoff == summary


def test_oversized_handoff_clips_at_whole_words_for_ping_and_wake():
    title = "Route " * 49 + "checks"
    summary = "verified " * 210
    n = _make_notif(title)
    msg = n.format_event(SimpleNamespace(kind="completed", payload={"summary": summary}))
    _, heading, body = msg.split("\n\n")
    assert heading == f"**{title}**"
    # Both cutoffs fall inside a word; keep only the preceding complete words.
    assert body == " ".join(["verified"] * 199) + "..."
    assert n.wake_handoff == " ".join(["verified"] * 66) + "..."
    assert len(msg) < 4096


@pytest.mark.parametrize("kind", ["blocked", "block_loop_detected", "changes_requested", "gave_up"])
def test_reasons_fit_a_thousand_characters(kind):
    n = _make_notif("Check routes")
    reason = "Check " * 166 + "logs"
    key = "error" if kind == "gave_up" else "reason"
    assert len(reason) == 1000
    assert reason in n.format_event(SimpleNamespace(kind=kind, payload={key: reason}))
