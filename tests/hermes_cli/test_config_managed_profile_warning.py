"""Regression tests for managed team/build.py profile write warnings (RSI-20261224-1)."""

from __future__ import annotations

import json
from pathlib import Path

from hermes_cli import config as cfg


def _seed_team_root(tmp_path: Path) -> Path:
    root = tmp_path / ".hermes"
    team = root / "team"
    team.mkdir(parents=True)
    (team / "build.py").write_text("#!/usr/bin/env python3\n", encoding="utf-8")
    (team / "bots.json").write_text(
        json.dumps(
            {
                "bots": {
                    "neo": {"profile": "default"},
                    "neo-cos": {"profile": "neo-cos"},
                    "spark": {"profile": "spark", "deleted": True},
                }
            }
        ),
        encoding="utf-8",
    )
    return root


def _use_home(monkeypatch, home_dir: Path) -> None:
    home_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(home_dir))
    monkeypatch.delenv("HERMES_MANAGED", raising=False)
    monkeypatch.setattr(cfg, "is_managed", lambda: False)


def test_save_config_warns_on_managed_team_profile(tmp_path, monkeypatch, capsys):
    root = _seed_team_root(tmp_path)
    bot_home = root / "profiles" / "neo-cos"
    _use_home(monkeypatch, bot_home)

    cfg.save_config({"display": {"skin": "claude"}})

    err = capsys.readouterr().err
    assert "is managed by" in err
    assert str(root / "team" / "build.py") in err
    assert str(root / "team" / "overrides" / "neo-cos.yaml") in err
    assert err.count("is managed by") == 1


def test_set_config_value_warns_once_on_managed_team_profile(tmp_path, monkeypatch, capsys):
    root = _seed_team_root(tmp_path)
    bot_home = root / "profiles" / "neo-cos"
    _use_home(monkeypatch, bot_home)
    (bot_home / "config.yaml").write_text("display:\n  skin: default\n", encoding="utf-8")

    cfg.set_config_value("display.skin", "claude")

    captured = capsys.readouterr()
    assert "Set display.skin" in captured.out
    assert captured.err.count("is managed by") == 1
    assert str(root / "team" / "overrides" / "neo-cos.yaml") in captured.err


def test_main_default_config_does_not_warn(tmp_path, monkeypatch, capsys):
    root = _seed_team_root(tmp_path)
    _use_home(monkeypatch, root)
    (root / "config.yaml").write_text("display:\n  skin: default\n", encoding="utf-8")

    cfg.save_config({"display": {"skin": "claude"}})
    cfg.set_config_value("display.skin", "default")

    assert "is managed by" not in capsys.readouterr().err


def test_standalone_unmanaged_and_deleted_profiles_do_not_warn(tmp_path, monkeypatch, capsys):
    root = _seed_team_root(tmp_path)

    # 1. Profile not listed in team/bots.json
    sandbox_home = root / "profiles" / "sandbox"
    _use_home(monkeypatch, sandbox_home)
    cfg.save_config({"display": {"skin": "claude"}})
    cfg.set_config_value("display.skin", "default")

    # 2. Deleted bot entry in team/bots.json
    deleted_home = root / "profiles" / "spark"
    _use_home(monkeypatch, deleted_home)
    cfg.save_config({"display": {"skin": "claude"}})
    cfg.set_config_value("display.skin", "default")

    # 3. Standalone Hermes root without team/build.py
    standalone_profile = tmp_path / "standalone" / "profiles" / "neo-cos"
    _use_home(monkeypatch, standalone_profile)
    cfg.save_config({"display": {"skin": "claude"}})

    assert "is managed by" not in capsys.readouterr().err
