"""Exercise the operator → worker boundary with real projects, claims and tool dispatch."""
import argparse
import json
import subprocess

import pytest

from agent.kanban_stop import session_called_kanban_terminal
from agent.transports.hermes_tools_mcp_server import EXPOSED_TOOLS
from hermes_cli import kanban, kanban_parser, projects_db
from hermes_cli import kanban_db as kb, kanban_db_connect as kbc
from tools import kanban_tools  # noqa: F401 - registers handlers
from tools.registry import registry
from tools.toolsets import TOOLSETS


def cli(*argv):
    root = argparse.ArgumentParser()
    kanban_parser.build_parser(root.add_subparsers())
    return kanban.kanban_command(root.parse_args(["kanban", *argv]))


@pytest.fixture
def cohort(tmp_path, monkeypatch, capsys):
    for key in ("TASK", "RUN_ID", "BOARD", "DB", "WORKSPACES_ROOT"):
        monkeypatch.delenv("HERMES_KANBAN_" + key, raising=False)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_PROFILE", "default")
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.org",
                    "commit", "-qm", "base", "--allow-empty"], cwd=repo, check=True)
    with projects_db.connect_closing() as db:
        project = projects_db.create_project(db, name="Example", primary_path=str(repo))
    worker = dict(profile="default", provider="openai-codex", model="gpt-6.3-astra", files=[])
    roster = {"@builder": dict(worker, files=["lib/engine.py"]), "@coordinator": worker,
              "@verifier": dict(worker, provider="vertex", model="google/gemini-4-neon")}
    path = tmp_path / "roster.json"
    path.write_text(json.dumps(roster))
    assert cli("peer-create", "Fix engine", "--project", project, "--members", str(path)) == 0
    ids = json.loads(capsys.readouterr().out)
    with kbc.connect_closing() as conn:
        yield ids, conn, repo


def bind(monkeypatch, conn, tid):
    claim = kb.claim_task(conn, tid)
    assert claim and claim.current_run_id
    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    monkeypatch.setenv("HERMES_KANBAN_PEER_TASK", tid)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(claim.current_run_id))


def invoke(**kwargs):
    return json.loads(registry.get_entry("swarm_board").handler(kwargs))


def terminal(result):
    return session_called_kanban_terminal([{"role": "tool", "name": "swarm_board",
                                            "content": json.dumps(result)}])


def test_claimed_worker_only(cohort, monkeypatch):
    ids, conn, repo = cohort
    assert "swarm_board" in EXPOSED_TOOLS
    assert "swarm_board" in TOOLSETS["kanban"]["tools"]
    assert "error" in invoke(action="read")
    bind(monkeypatch, conn, ids["@builder"])
    for bad in ({"task_id": ids["@verifier"]}, {"board": "other"}, {"sender": "@verifier"}):
        assert "error" in invoke(action="read", **bad)
    read = invoke(action="read")
    assert read["role"] == "@builder" and not terminal(read)
    monkeypatch.delenv("HERMES_KANBAN_RUN_ID")
    assert "error" in invoke(action="note", message="unbound")


def test_peer_tools_are_discoverable_and_generic_mutations_cannot_bypass_board(cohort, monkeypatch):
    from tools.schemas import get_tool_definitions
    ids, conn, _ = cohort
    bind(monkeypatch, conn, ids["@builder"])
    def names():
        return {td["function"]["name"] for td in get_tool_definitions(quiet_mode=True)
                if td.get("type") == "function"}
    monkeypatch.delenv("HERMES_KANBAN_PEER_TASK")
    assert "swarm_board" not in names()
    monkeypatch.setenv("HERMES_KANBAN_PEER_TASK", ids["@builder"])
    assert "swarm_board" in names()
    for name, args in (("kanban_comment", {"task_id": ids["@verifier"], "body": "wrong channel"}),
                       ("kanban_schedule", {"reason": "wrong park"}),
                       ("kanban_complete", {"summary": "skip review"}),
                       ("kanban_block", {"reason": "skip coordinator"})):
        error = json.loads(registry.get_entry(name).handler(args))["error"]
        assert "swarm_board" in error
    assert kb.get_task(conn, ids["@builder"]).status == "running"
    assert invoke(action="escalate", message="decision", seen=invoke(action="read")["seen"])["ok"]
    bind(monkeypatch, conn, ids["@coordinator"])
    result = json.loads(registry.get_entry("kanban_complete").handler({"summary": "reviewed escalation"}))
    assert "error" not in result
    assert kb.get_task(conn, ids["@coordinator"]).status == "done"


def test_dispatch_handoff_and_stop_guard(cohort, monkeypatch):
    from hermes_cli.kanban_dispatch import peer_signal
    ids, conn, repo = cohort
    bind(monkeypatch, conn, ids["@builder"])
    epoch = peer_signal.generation()
    msg = invoke(action="note", message="checking")
    assert msg["ok"] and not terminal(msg) and peer_signal.generation() == epoch
    seen = invoke(action="read")["seen"]
    rejected = invoke(action="handoff", seen=seen, to="@unknown", message="ready")
    assert "error" in rejected and not terminal(rejected)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    receipt = invoke(action="handoff", seen=seen, to="@verifier", message="ready", revision=revision)
    assert receipt["ok"] and terminal(receipt)
    assert peer_signal.generation() != epoch
    assert kb.get_task(conn, ids["@builder"]).status == "scheduled"
    assert kb.get_task(conn, ids["@verifier"]).status == "ready"
    assert "error" in invoke(action="note", message="old run")
    bind(monkeypatch, conn, ids["@verifier"])
    assert revision in json.dumps(invoke(action="read")["events"])


def test_operator_swap_is_for_sleepers_only(cohort, capsys, monkeypatch):
    ids, conn, _ = cohort
    args = ("peer-swap", ids["@coordinator"], "@verifier", "--provider", "gemini", "--model", "gemini-4-neon")
    assert cli(*args) == 0
    assert kb.get_task(conn, ids["@verifier"]).provider_override == "gemini"
    bind(monkeypatch, conn, ids["@builder"])
    assert cli(*args) != 0
    assert "error" in invoke(action="swap", to="@verifier", provider="vertex", model="google/gemini-4-neon")


@pytest.mark.asyncio
async def test_interrupted_wait_preserves_normal_notifier_and_timer(tmp_path, monkeypatch):
    import asyncio
    from gateway.kanban_watchers import GatewayKanbanWatchersMixin
    from hermes_cli.kanban_dispatch import peer_signal

    monkeypatch.setenv("HERMES_KANBAN_HOME", str(tmp_path))
    runner = GatewayKanbanWatchersMixin()
    runner._running = True
    loop = asyncio.get_running_loop()
    clock = loop.time()
    sleeps = []

    async def wait(seconds):
        nonlocal clock
        assert seconds > 0 and len(sleeps) < 5, sleeps
        sleeps.append(seconds)
        clock += seconds
        if len(sleeps) == 1:
            peer_signal.notify()

    monkeypatch.setattr(loop, "time", lambda: clock)
    monkeypatch.setattr(asyncio, "sleep", wait)
    await runner._sleep_between_ticks(60, peer_epoch=peer_signal.generation())
    assert sleeps == [1.0]  # peer change interrupts the long wait
    await runner._sleep_between_ticks(3)
    assert sleeps == [1.0, 3.0]  # ordinary notifier uses one cancellable timer
    await runner._sleep_between_ticks(2, peer_epoch=peer_signal.generation())
    assert sleeps == [1.0, 3.0, 1.0, 1.0]  # quiet peer wait expires on schedule
    assert not runner._watcher_naps


def test_verify_real_worker_route_and_worktree_on_wake(cohort, monkeypatch):
    from types import SimpleNamespace
    from gateway.session_kanban import _enforce_peer_route, kanban_launch_policy
    from hermes_cli import kanban_db_workspace as workspace

    ids, conn, repo = cohort
    assert cli("peer-swap", ids["@coordinator"], "@verifier", "--provider", "gemini", "--model", "gemini-4-neon") == 0
    bind(monkeypatch, conn, ids["@builder"])
    builder = workspace.resolve_workspace(kb.get_task(conn, ids["@builder"]))
    assert builder != repo and (builder / ".git").is_file()
    seen = invoke(action="read")["seen"]
    reject = invoke(action="handoff", to="@verifier", message="not a commit", seen=seen, revision="0" * 40)
    assert "error" in reject and not terminal(reject)
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=builder, text=True).strip()
    assert invoke(action="handoff", to="@verifier", message="test", seen=seen, revision=rev)["ok"]
    bind(monkeypatch, conn, ids["@verifier"])
    verifier = kb.get_task(conn, ids["@verifier"])
    other = workspace.resolve_workspace(verifier)
    assert other not in (builder, repo) and (other / ".git").is_file()
    policy = kanban_launch_policy(verifier, str(other), {})
    assert policy.model == "gemini-4-neon"
    pin = [verifier.provider_override, verifier.model_override]
    bound = SimpleNamespace(provider="gemini", model=policy.model, _fallback_chain=["wrong family"])
    _enforce_peer_route(bound, pin)
    assert not bound._fallback_chain
    bound._fallback_activated = True
    with pytest.raises(ValueError, match="runtime route"):
        _enforce_peer_route(bound, pin)
    with pytest.raises(ValueError, match="runtime route"):
        _enforce_peer_route(SimpleNamespace(provider="openai-codex", model="gpt-6.3-astra"), pin)


def test_mcp_receipt_requires_matching_call_and_success():
    from agent.kanban_stop import peer_parked
    native = {"ok": True, "peer_parked": True}
    messages = [{"role": "assistant", "tool_calls": [{"id": "c", "function": {
        "name": "mcp.hermes-tools.swarm_board"}}]}, {"role": "tool", "tool_call_id": "c",
        "content": json.dumps({"content": [{"type": "text", "text": json.dumps(native)}]})}]
    assert peer_parked(messages) and session_called_kanban_terminal(messages)
    messages[-1]["tool_call_id"] = "wrong"
    assert not peer_parked(messages)
    messages[-1].update(tool_call_id="c", content=json.dumps({"error": "stale"}))
    assert not session_called_kanban_terminal(messages)


def test_native_round_stops_before_another_inference(cohort, monkeypatch):
    from types import SimpleNamespace
    from agent import turn_tool_round as rounds
    from agent.compaction.turn_compaction_guard import TurnCompactionGuard
    from agent.kanban_stop import worker_guidance
    from run_agent import AIAgent

    ids, conn, _ = cohort
    bind(monkeypatch, conn, ids["@builder"])
    assert "swarm_board" in worker_guidance("unrelated")
    assert registry.get_entry("swarm_board").check_fn()
    agent = AIAgent.__new__(AIAgent)
    agent.quiet_mode, agent.verbose_logging = True, False
    agent.provider, agent.model, agent.session_id = "openai-codex", "gpt-6.3-astra", "isolated"
    agent.valid_tool_names, agent.tools = {"swarm_board"}, []
    agent._invalid_tool_retries = agent._invalid_json_retries = 0
    agent._tool_guardrail_halt_decision = agent.stream_delta_callback = None
    agent._flush_messages_to_session_db = lambda *args: True
    agent._emit_interim_assistant_message = lambda *args: None
    args = dict(action="escalate", message="decision", seen=invoke(action="read")["seen"])
    call = SimpleNamespace(id="call_peer", type="function", function=SimpleNamespace(
        name="swarm_board", arguments=json.dumps(args)))
    msg = SimpleNamespace(content=None, tool_calls=[call])
    monkeypatch.setattr(rounds, "stage_tool_call_message", lambda *a, **kw: ({"role": "assistant",
        "tool_calls": [{"id": call.id, "function": vars(call.function)}]}, False))

    def execute(_, messages, *rest):
        messages.append({"role": "tool", "name": "swarm_board", "tool_call_id": call.id,
                         "content": json.dumps(invoke(**args))})
    agent._execute_tool_calls = execute
    verdict = rounds.run_tool_round(agent, assistant_message=msg, finish_reason="tool_calls",
        messages=[], conversation_history=[], api_call_count=1, effective_task_id=ids["@builder"],
        user_message="go", system_message="", active_system_prompt="", compression_attempts=0,
        max_compression_attempts=1, final_response=None, failed=False, _turn_exit_reason=None,
        truncated_tool_call_retries=0, current_turn_user_idx=0,
        turn_compaction_guard=TurnCompactionGuard())
    assert verdict.action == "break" and not verdict.failed
    assert kb.get_task(conn, ids["@builder"]).status == "scheduled"
    assert kb.get_task(conn, ids["@coordinator"]).status == "ready"
