"""Replaying the Kanban carry must extend, not replace, the host registry."""
import runpy

import hermes_constants
from agent import skill_utils


def test_force_load_registry_preserves_host_and_worker_skills(monkeypatch):
    monkeypatch.setattr(hermes_constants, "FORCE_LOADED_SKILLS", ("host-only",), raising=False)
    module = runpy.run_path(skill_utils.__file__)
    required = {"host-only", "sdlc-review", "requesting-code-review", "humanizer"}
    assert required <= module["FORCE_LOADED_SKILLS"]
    assert required | {"hermes-agent"} <= module["ESSENTIAL_SKILLS"]
