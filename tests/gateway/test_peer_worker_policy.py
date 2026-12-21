"""Policy admission through worker context and live registry, using a temporary project only."""
from dataclasses import asdict
import json
import os
from pathlib import Path
from types import SimpleNamespace

from gateway import session_kanban as session
from gateway.session_contract import SessionActor
from hermes_cli import kanban_db_dispatch as dispatch, kanban_peers as peers
from tests.hermes_cli.test_kanban_peers import _default_members, env_board  # noqa: F401
from tools import kanban_tools  # noqa: F401
from tools.registry import registry
from tools.schemas import get_tool_definitions


def test_peer_claim_to_worker_binding(env_board, tmp_path, monkeypatch):
    conn, project, _, revision = env_board
    ids = peers.create(conn, goal="Verify binding", project_id=project, members=_default_members())
    actor = SessionActor("owner", str(tmp_path), frozenset({"session:create"}), "transport")
    client = SimpleNamespace(native_owner=True, authority=SimpleNamespace(profile_id=str(tmp_path)), actor=actor)
    monkeypatch.setattr("hermes_cli.profiles.resolve_profile_env", lambda name: str(tmp_path))
    monkeypatch.setattr(session, "_watch_submitter", lambda *_: None)
    config = {"platform_toolsets": {"cli": ["terminal", "file"]}, "fallback_model": "wrong-family"}
    for role in ("@builder", "@verifier", "@coordinator"):
        launched = []
        dispatch.dispatch_once(conn, spawn_fn=lambda task, path, *, board: (launched.append(task) or 999999))
        task, = launched
        assert task.id == ids[role]
        params = dict(board="default", task_id=task.id, run_id=task.current_run_id, claim_lock=task.claim_lock)
        policy, _ = session.build_kanban_policy(client, params, config)
        assert (policy.provider, policy.model) == (task.provider_override, task.model_override)
        assert "kanban" in policy.toolsets
        with monkeypatch.context() as patch:
            patch.setattr(os, "environ", os.environ.copy())
            patch.chdir(tmp_path)
            session.bind_worker_context({"policy": asdict(policy)})
            assert Path.cwd() == Path(task.workspace_path)
            assert os.environ["HERMES_KANBAN_PEER_TASK"] == task.id
            tools = get_tool_definitions(enabled_toolsets=list(policy.toolsets), quiet_mode=True)
            assert "swarm_board" in {d["function"]["name"] for d in tools}
            api = registry.get_entry("swarm_board").handler
            board = json.loads(api({"action": "read"}))
            assert board["role"] == role
            if role == "@coordinator":
                assert board["state"] == "verified"
                continue
            args = dict(revision=revision, message="test", seen=board["seen"])
            if role == "@builder":
                args.update(action="handoff", to="@verifier")
            else:
                args.update(action="verified", to="@coordinator")
            assert json.loads(api(args))["peer_parked"]
