"""The shipped peer-swarm recipe must be executable on a disposable board."""
import json
from pathlib import Path
import re
import shlex

from tests.hermes_cli.test_kanban_peers import env_board  # noqa: F401
from tests.tools.test_swarm_board import cli
from hermes_cli import kanban_peers as peers, kanban_db as kb


def test_operator_recipe(tmp_path, env_board, monkeypatch, capsys):
    conn, project, _, revision = env_board
    skill = Path(__file__).resolve().parents[2] / "optional-skills/devops/peer-swarm/SKILL.md"
    text = skill.read_text(encoding="utf-8")
    manifest, = re.findall(r"```json\n(.*?)```", text, re.S)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "members.json").write_text(manifest, encoding="utf-8")
    create, swap = [shlex.split(cmd) for cmd in re.findall(r"^hermes kanban (peer-.*)$", text, re.M)]
    assert cli(*[project if a == "$PROJECT_ID" else a for a in create]) == 0
    ids = json.loads(capsys.readouterr().out)
    builder = kb.claim_task(conn, ids["@builder"])
    cursor = peers.act(conn, builder.id, builder.current_run_id, action="read")["seen"]
    peers.act(conn, builder.id, builder.current_run_id, action="handoff", seen=cursor,
              to="@verifier", revision=revision, message="test")
    assert cli(*[ids["@coordinator"] if a == "$COORDINATOR_ID" else a for a in swap]) == 0
    task = kb.get_task(conn, builder.id)
    assert task.status == "scheduled" and task.model_override == swap[-1]
