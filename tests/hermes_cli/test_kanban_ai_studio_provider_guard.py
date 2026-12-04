"""The billing route is the provider, not the spelling of a model or delegation option."""
from types import SimpleNamespace

import pytest

from gateway.session_kanban import kanban_launch_policy
from hermes_cli import kanban_db as kb, kanban_db_dispatch as dispatch
from hermes_cli.kanban_db_connect import connect_closing
from persistence.core.errors import AuthorityRefusal
from tests.hermes_cli.test_kanban_worker_model_preflight import dispatch_profile


NEON = "google/gemini-4-neon"


@pytest.mark.parametrize("provider", ["gemini", " GOOGLE-ai-studio "])
def test_studio_declaration_does_not_create_or_change_a_card(dispatch_profile, provider):
    with connect_closing(board="work") as conn:
        with pytest.raises(ValueError, match="AI Studio"):
            kb.create_task(conn, title="denied", assignee="worker", provider_override=provider, model_override=NEON)
        assert not conn.execute("SELECT 1 FROM tasks").fetchall()
        tid = kb.create_task(conn, title="allowed", assignee="worker", provider_override="vertex", model_override=NEON)
        with pytest.raises(ValueError, match="AI Studio"):
            kb.set_model_override(conn, tid, NEON, provider=provider)
        row = kb.get_task(conn, tid)
        assert row is not None and row.provider_override == "vertex"


@pytest.mark.parametrize("profile_provider,pin,allowed", [
    ("vertex", "gemini", False),  # a row queued before admission validation existed
    ("gemini", None, False),     # profile inheritance
    ("vertex", None, True),
    ("gemini", "vertex", True),   # the effective override wins
    ("vertex", "openai-api", True),
])
def test_dispatch_checks_effective_provider_before_worker_spawn(dispatch_profile, profile_provider, pin, allowed):
    profile, spawned = dispatch_profile
    (profile / "config.yaml").write_text(f"model:\n  provider: {profile_provider}\n  default: {NEON}\n")
    with connect_closing(board="work") as conn:
        tid = kb.create_task(conn, title="a queued card", assignee="worker", board="work")
        if pin:
            model = "gpt-6.2-astra" if pin == "openai-api" else NEON
            conn.execute("UPDATE tasks SET model_override=?, provider_override=? WHERE id=?", (model, pin, tid))
            conn.commit()
        result = dispatch.dispatch_once(conn, board="work")
        assert bool(result.spawned) == bool(spawned) == allowed
        if not allowed:
            row = kb.get_task(conn, tid)
            assert row is not None and row.worker_pid is None and "AI Studio" in (row.last_failure_error or "")


@pytest.mark.parametrize("provider,pin", [("gemini", None), ("vertex", "google"), ("vertex", "gemini")])
def test_owner_rechecks_legacy_pin_or_inherited_provider(tmp_path, provider, pin):
    cfg = {"model": {"default": NEON, "provider": provider}}
    row = SimpleNamespace(model_override=NEON, provider_override=pin, reasoning_effort=None)
    with pytest.raises(AuthorityRefusal) as failure:
        kanban_launch_policy(row, str(tmp_path), cfg)
    assert (failure.value.reason, failure.value.field) == ("invalid_params", "provider")
    assert "AI Studio" in failure.value.detail
