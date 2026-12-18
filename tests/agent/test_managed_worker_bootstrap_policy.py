"""Regression tests: managed_worker bootstrap must not trigger prepare_launch runtime imports.

Upstream commit b05508ac66b added config_backend_selection.selected_backend_name() inside
venv_sync._in_process_venv_is_current(), which transitively imports hermes_cli.env_loader
during ``import hermes_bootstrap``. Because ``agent/managed_worker.py`` imports
``hermes_bootstrap`` at module load before calling ``bind_worker_policy()``, every managed
worker on a self-managed PM install crashed with:
``RuntimeError: worker policy must bind before runtime imports``.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from hermes_cli import steward, venv_sync
from pm import environments

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_is_managed_worker_script_exact_identity(tmp_path):
    root = tmp_path.resolve()
    agent_dir = root / "agent"
    agent_dir.mkdir()
    worker = agent_dir / "managed_worker.py"
    worker.write_text("", encoding="utf-8")

    other_dir = root / "other"
    other_dir.mkdir()
    decoy = other_dir / "managed_worker.py"
    decoy.write_text("", encoding="utf-8")

    other_in_agent = agent_dir / "other.py"
    other_in_agent.write_text("", encoding="utf-8")
    symlink_decoy = other_dir / "alias_worker.py"
    symlink_decoy.symlink_to(other_in_agent)

    # Symlinked agent/ directory pointing at real_agent/ must still resolve cleanly.
    sym_root = (tmp_path / "sym_root").resolve()
    real_agent = (tmp_path / "real_agent").resolve()
    real_agent.mkdir()
    real_worker = real_agent / "managed_worker.py"
    real_worker.write_text("", encoding="utf-8")
    sym_root.mkdir()
    (sym_root / "agent").symlink_to(real_agent)

    assert venv_sync._is_managed_worker_script(root, str(worker)) is True
    assert venv_sync._is_managed_worker_script(sym_root, str(sym_root / "agent" / "managed_worker.py")) is True
    assert venv_sync._is_managed_worker_script(sym_root, str(real_worker)) is True
    assert venv_sync._is_managed_worker_script(root, str(decoy)) is False
    assert venv_sync._is_managed_worker_script(root, str(other_in_agent)) is False
    assert venv_sync._is_managed_worker_script(root, str(symlink_decoy)) is False
    assert venv_sync._is_managed_worker_script(root, "") is False


def test_prepare_launch_skips_managed_worker_while_ordinary_script_checks_currency(tmp_path, monkeypatch):
    """With bypass env vars cleared on a self-managed checkout, an ordinary script reaches
    ``_launch_venv_is_current`` while ``agent/managed_worker.py`` short-circuits before it."""
    root = tmp_path.resolve()
    (root / ".git").mkdir()
    (root / "pyproject.toml").write_text("[project]\nname='hermes'\n", encoding="utf-8")
    (root / "agent").mkdir()
    worker = root / "agent" / "managed_worker.py"
    worker.write_text("", encoding="utf-8")
    ordinary = root / "cli.py"
    ordinary.write_text("", encoding="utf-8")

    # conftest sets HERMES_DISABLE_LAZY_INSTALLS=1; clear it and stub the self-managed stamp.
    monkeypatch.delenv("HERMES_DISABLE_LAZY_INSTALLS", raising=False)
    monkeypatch.setattr(environments, "named_install_state_dir", lambda: None)
    monkeypatch.setattr(steward, "read_install_stamp", lambda _r: {"updateMechanism": "self"})

    class _ReachedCurrencyCheck(RuntimeError):
        pass

    calls: list[Path] = []

    def spy_currency(project_root: Path) -> bool:
        calls.append(project_root)
        raise _ReachedCurrencyCheck

    monkeypatch.setattr(venv_sync, "_launch_venv_is_current", spy_currency)

    # Control: ordinary launch MUST reach _launch_venv_is_current (proving test setup exercises the real path).
    monkeypatch.setattr(sys, "argv", [str(ordinary)])
    try:
        venv_sync.prepare_launch(root, [])
    except _ReachedCurrencyCheck:
        pass
    assert calls == [root], "control launch did not reach _launch_venv_is_current; test setup is bypassing too early"

    # Subject: managed_worker MUST skip _launch_venv_is_current entirely.
    calls.clear()
    monkeypatch.setattr(sys, "argv", [str(worker)])
    assert venv_sync.prepare_launch(root, []) is None
    assert calls == []


def test_managed_worker_subprocess_binds_policy_without_runtime_imports(tmp_path):
    """Fresh subprocess with bypass env vars removed and a self-managed install stamp:
    calling prepare_launch as ``agent/managed_worker.py`` must not import ``hermes_cli.env_loader``
    (or any other ``_RUNTIME_IMPORTS`` entry), allowing ``_bind_worker_config`` to succeed."""
    root = tmp_path.resolve() / "checkout"
    (root / ".git").mkdir(parents=True)
    (root / "pyproject.toml").write_text("[project]\nname='hermes'\n", encoding="utf-8")
    (root / "agent").mkdir()
    worker = root / "agent" / "managed_worker.py"
    worker.write_text("", encoding="utf-8")

    env = os.environ.copy()
    # tests/conftest.py installs child_lazy_install_fence which re-injects =1 if the key is absent;
    # set "0" explicitly so prepare_launch exercises the real currency path in the child.
    env["HERMES_DISABLE_LAZY_INSTALLS"] = "0"
    env.pop("HERMES_INSTALL_NAME", None)
    env["HERMES_HOME"] = str(tmp_path / "hermes-home")
    env["PYTHONPATH"] = str(REPO_ROOT)

    script = f"""
import sys
from pathlib import Path
from agent.safe_worker_policy import _RUNTIME_IMPORTS, _bind_worker_config
from hermes_cli import steward, venv_sync
from pm import environments

root = Path({str(root)!r}).resolve()
environments.named_install_state_dir = lambda: None
steward.read_install_stamp = lambda _r: {{"updateMechanism": "self"}}
# Simulate the exact b05508ac66b crash path if prepare_launch does NOT short-circuit.
def _boom_currency(_r):
    import hermes_cli.env_loader  # noqa: F401
    return True
venv_sync._launch_venv_is_current = _boom_currency

sys.argv = [str(root / 'agent' / 'managed_worker.py')]
res = venv_sync.prepare_launch(root, [])
assert res is None, f'expected None, got {{res!r}}'
leaked = _RUNTIME_IMPORTS.intersection(sys.modules)
assert not leaked, f'runtime imports leaked before bind_worker_policy: {{leaked}}'
_bind_worker_config({{'model': {{'default': 'test'}}}})
print('OK')
"""
    # Control inside the same fresh subprocess: ordinary argv0 MUST hit _boom_currency and leak env_loader.
    control_script = script.replace(
        "sys.argv = [str(root / 'agent' / 'managed_worker.py')]",
        "sys.argv = [str(root / 'cli.py')]",
    )
    control_proc = subprocess.run(
        [sys.executable, "-c", control_script],
        check=False,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert control_proc.returncode != 0, (
        f"control subprocess did not hit _boom_currency! stdout={control_proc.stdout} stderr={control_proc.stderr}"
    )

    proc = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "OK" in proc.stdout
