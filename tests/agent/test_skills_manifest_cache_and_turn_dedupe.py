"""Regression tests for shared physical-root skills manifest caching & same-turn delta dedupe.

Covers:
1. Symlinked multi-profile roots share ONE validated physical-root manifest without repeating full
   ``os.walk`` traversals across profiles.
2. Active in-process edits (``clear_skills_system_prompt_cache`` / ``bump_generation``) invalidate
   immediately.
3. Out-of-process edits — both creating a new skill AND editing an existing SKILL.md in place
   without touching directory entries — are detected immediately.
4. Per-profile visibility and cross-profile isolation are preserved (separate physical dirs and
   shared symlinked roots with different disabled-skill lists).
5. Same-turn ``turn_context`` prompt build + ``stage_skills_index_note`` skips the duplicate second
   skills walk, while mid-turn generation bumps and subsequent turns still re-evaluate.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from agent import prompt_builder as pb
from agent import skill_index
from agent import system_prompt as sp
from agent.skills_index_delta import stage_skills_index_note


def _write_skill(skills_root: Path, category: str, name: str, description: str) -> Path:
    path = skills_root / category / name / "SKILL.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"---\nname: {name}\ndescription: {description}\n---\nBody of {name}.\n", encoding="utf-8")
    return path


def _make_agent(home: Path) -> SimpleNamespace:
    return SimpleNamespace(
        valid_tool_names={"skills_list", "skill_view", "skill_manage"},
        platform="cli",
        provider="openrouter",
        api_mode="chat_completions",
        model="test-model",
        session_id="s-skills-cache",
        skip_context_files=True,
        load_soul_identity=False,
        _memory_store=None,
        _memory_manager=None,
        _environment_probe=False,
        _bot_mode_protocol=False,
        _tool_use_enforcement=False,
        _execution_guidance=False,
        pass_session_id=False,
        _session_db=SimpleNamespace(db_path=str(home / "state.db")),
    )


def test_shared_symlink_roots_share_validated_manifest_without_re_walking(tmp_path, monkeypatch):
    shared_skills = tmp_path / "shared" / "skills"
    _write_skill(shared_skills, "devops", "alpha", "Alpha skill.")
    _write_skill(shared_skills, "devops", "beta", "Beta skill.")

    prof_a = tmp_path / "profiles" / "a"
    prof_b = tmp_path / "profiles" / "b"
    prof_a.mkdir(parents=True)
    prof_b.mkdir(parents=True)
    (prof_a / "skills").symlink_to(shared_skills)
    (prof_b / "skills").symlink_to(shared_skills)

    monkeypatch.setattr(pb, "get_disabled_skill_names", lambda *_: set())
    pb.clear_skills_system_prompt_cache(clear_snapshot=True)
    skill_index.clear()

    # Warm via profile A.
    m_a = pb._build_skills_manifest(prof_a / "skills")
    assert "devops/alpha/SKILL.md" in m_a
    assert "devops/beta/SKILL.md" in m_a

    # Profile B points to the same physical skills tree -> must NOT build a second _RootIndex or os.walk.
    with patch.object(os, "walk", side_effect=AssertionError("must not call os.walk on cached physical root")), \
         patch.object(skill_index, "_RootIndex", side_effect=AssertionError("must reuse validated physical _RootIndex")):
        m_b = pb._build_skills_manifest(prof_b / "skills")
    assert m_b == m_a


def test_out_of_process_new_skill_and_inplace_edit_detected_immediately(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(pb, "get_disabled_skill_names", lambda *_: set())
    pb.clear_skills_system_prompt_cache(clear_snapshot=True)
    skill_index.clear()

    skills = tmp_path / "skills"
    alpha = _write_skill(skills, "devops", "alpha", "Initial alpha.")
    old_ts = alpha.stat().st_mtime - 30.0
    os.utime(alpha, (old_ts, old_ts))

    p1 = pb.build_skills_system_prompt()
    assert "- alpha: Initial alpha." in p1

    # 1. Out-of-process in-place edit to existing SKILL.md (parent directory entries unchanged!).
    inplace_code = (
        "import pathlib, sys; p = pathlib.Path(sys.argv[1]); "
        "p.write_text('---\\nname: alpha\\ndescription: Updated alpha description.\\n---\\nBody.\\n', encoding='utf-8')"
    )
    subprocess.run([sys.executable, "-c", inplace_code, str(alpha)], check=True)
    p2 = pb.build_skills_system_prompt()
    assert "- alpha: Updated alpha description." in p2

    # 2. Out-of-process creation of a brand-new SKILL.md.
    new_skill = skills / "devops" / "gamma" / "SKILL.md"
    create_code = (
        "import pathlib, sys; p = pathlib.Path(sys.argv[1]); p.parent.mkdir(parents=True, exist_ok=True); "
        "p.write_text('---\\nname: gamma\\ndescription: Gamma out-of-proc.\\n---\\nBody.\\n', encoding='utf-8')"
    )
    subprocess.run([sys.executable, "-c", create_code, str(new_skill)], check=True)
    p3 = pb.build_skills_system_prompt()
    assert "- gamma: Gamma out-of-proc." in p3


def test_active_in_process_edit_and_cross_profile_isolation(tmp_path, monkeypatch):
    shared_skills = tmp_path / "shared" / "skills"
    _write_skill(shared_skills, "devops", "alpha", "Alpha skill.")
    _write_skill(shared_skills, "devops", "secret-bot", "Bot-only skill.")

    prof_a = tmp_path / "profiles" / "a"
    prof_b = tmp_path / "profiles" / "b"
    prof_c = tmp_path / "profiles" / "c"
    for p in (prof_a, prof_b, prof_c):
        p.mkdir(parents=True)
    (prof_a / "skills").symlink_to(shared_skills)
    (prof_b / "skills").symlink_to(shared_skills)
    # Profile C has its own distinct physical skills dir.
    _write_skill(prof_c / "skills", "devops", "c-only", "Only in C.")

    disabled_by_home = {
        str(prof_a): {"secret-bot"},
        str(prof_b): set(),
        str(prof_c): set(),
    }

    def fake_disabled(_platform=None):
        from hermes_constants import get_hermes_home
        return disabled_by_home.get(str(get_hermes_home()), set())

    monkeypatch.setattr(pb, "get_disabled_skill_names", fake_disabled)
    pb.clear_skills_system_prompt_cache(clear_snapshot=True)
    skill_index.clear()

    pa = pb.build_skills_system_prompt(skills_dir_override=prof_a / "skills")
    pb_text = pb.build_skills_system_prompt(skills_dir_override=prof_b / "skills")
    pc = pb.build_skills_system_prompt(skills_dir_override=prof_c / "skills")

    assert "- alpha:" in pa and "secret-bot" not in pa and "c-only" not in pa
    assert "- alpha:" in pb_text and "- secret-bot:" in pb_text and "c-only" not in pb_text
    assert "- c-only:" in pc and "alpha" not in pc and "secret-bot" not in pc

    # Active in-process edit + cache clear immediately updates profile A and B, not C.
    _write_skill(shared_skills, "devops", "delta", "Delta added live.")
    pb.clear_skills_system_prompt_cache(clear_snapshot=False)

    pa2 = pb.build_skills_system_prompt(skills_dir_override=prof_a / "skills")
    pc2 = pb.build_skills_system_prompt(skills_dir_override=prof_c / "skills")
    assert "- delta: Delta added live." in pa2
    assert "delta" not in pc2


def test_same_turn_prompt_build_skips_duplicate_skills_walk_in_stage_delta(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(pb, "get_disabled_skill_names", lambda *_: set())
    pb.clear_skills_system_prompt_cache(clear_snapshot=True)
    skill_index.clear()

    skills = tmp_path / "skills"
    _write_skill(skills, "devops", "alpha", "Alpha skill.")
    agent = _make_agent(tmp_path)

    calls = {"count": 0}
    real_skills_prompt = sp._skills_prompt

    def counting_skills_prompt(*args, **kwargs):
        calls["count"] += 1
        return real_skills_prompt(*args, **kwargs)

    monkeypatch.setattr(sp, "_skills_prompt", counting_skills_prompt)

    # Simulate turn_context arming the same-turn snapshot, building prompt, then calling stage_skills_index_note.
    agent._turn_skills_snapshot_active = True
    agent._turn_skills_prompt_snapshot = None
    try:
        full_prompt = sp.build_system_prompt(agent)
        assert calls["count"] == 1
        staged = stage_skills_index_note(agent, full_prompt, [])
        assert staged is False
        # Must NOT have re-walked skills a second time in the same turn.
        assert calls["count"] == 1
    finally:
        agent._turn_skills_snapshot_active = False
        agent._turn_skills_prompt_snapshot = None

    # Next turn (snapshot cleared) MUST check disk again and pick up a newly added skill.
    _write_skill(skills, "devops", "beta", "Beta next turn.")
    staged_next = stage_skills_index_note(agent, full_prompt, [])
    assert staged_next is True
    assert calls["count"] == 2
    assert "beta" in agent._skills_index_note

    # Mid-turn generation bump invalidates the same-turn snapshot so stage_skills_index_note re-checks.
    agent._turn_skills_snapshot_active = True
    agent._turn_skills_prompt_snapshot = None
    try:
        full_prompt2 = sp.build_system_prompt(agent)
        assert calls["count"] == 3
        _write_skill(skills, "devops", "gamma", "Gamma mid-turn.")
        pb.clear_skills_system_prompt_cache(clear_snapshot=False)
        staged_mid = stage_skills_index_note(agent, full_prompt2, [])
        assert staged_mid is True
        assert calls["count"] == 4
        assert "gamma" in agent._skills_index_note
    finally:
        agent._turn_skills_snapshot_active = False
        agent._turn_skills_prompt_snapshot = None


def test_same_turn_snapshot_invalidates_when_tool_surface_or_profile_root_changes(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(pb, "get_disabled_skill_names", lambda *_: set())
    pb.clear_skills_system_prompt_cache(clear_snapshot=True)
    skill_index.clear()

    skills = tmp_path / "skills"
    _write_skill(skills, "devops", "alpha", "Alpha skill.")
    gated = skills / "devops" / "tool-gated" / "SKILL.md"
    gated.parent.mkdir(parents=True, exist_ok=True)
    gated.write_text(
        "---\nname: tool-gated\ndescription: Needs special_tool.\nmetadata:\n  hermes:\n    requires_toolsets:\n      - special_ts\n---\nBody.\n",
        encoding="utf-8",
    )
    import tools.schemas as tool_schemas
    real_get_ts = tool_schemas.get_toolset_for_tool
    monkeypatch.setattr(
        tool_schemas, "get_toolset_for_tool",
        lambda name: "special_ts" if name == "special_tool" else real_get_ts(name),
    )

    agent = _make_agent(tmp_path)
    agent._turn_skills_snapshot_active = True
    agent._turn_skills_prompt_snapshot = None
    try:
        full_prompt = sp.build_system_prompt(agent)
        assert "tool-gated" not in full_prompt
        # Simulate mid-turn tool injection adding special_tool BEFORE stage_skills_index_note.
        agent.valid_tool_names = set(agent.valid_tool_names) | {"special_tool"}
        staged = stage_skills_index_note(agent, full_prompt, [])
        assert staged is True
        assert "tool-gated" in agent._skills_index_note
    finally:
        agent._turn_skills_snapshot_active = False
        agent._turn_skills_prompt_snapshot = None

    # Profile root change via _session_db.db_path MUST also invalidate the same-turn snapshot.
    other_home = tmp_path / "other-profile"
    _write_skill(other_home / "skills", "devops", "profile-two-skill", "Only in profile 2.")
    agent2 = _make_agent(tmp_path)
    agent2._turn_skills_snapshot_active = True
    agent2._turn_skills_prompt_snapshot = None
    try:
        prompt_a = sp.build_system_prompt(agent2)
        assert "profile-two-skill" not in prompt_a
        agent2._session_db = SimpleNamespace(db_path=str(other_home / "state.db"))
        staged2 = stage_skills_index_note(agent2, prompt_a, [])
        assert staged2 is True
        assert "profile-two-skill" in agent2._skills_index_note
    finally:
        agent2._turn_skills_snapshot_active = False
        agent2._turn_skills_prompt_snapshot = None


def test_manifest_cache_uses_per_root_locks_so_slow_root_never_blocks_healthy_root(tmp_path, monkeypatch):
    import threading

    root_slow = tmp_path / "slow-root"
    root_fast = tmp_path / "fast-root"
    _write_skill(root_slow, "devops", "slow-skill", "Slow.")
    _write_skill(root_fast, "devops", "fast-skill", "Fast.")
    pb.clear_skills_system_prompt_cache(clear_snapshot=True)
    skill_index.clear()

    entered_slow = threading.Event()
    release_slow = threading.Event()
    real_stat_key = skill_index.stat_key
    slow_prefix = os.path.realpath(root_slow)

    # Block INSIDE real skill_index.root_index() (at stat_key) to prove skill_index itself does not
    # hold its global _lock across directory validation/reconstruction.
    def blocking_stat_key(path):
        if os.path.realpath(path).startswith(slow_prefix):
            entered_slow.set()
            release_slow.wait(5.0)
        return real_stat_key(path)

    monkeypatch.setattr(skill_index, "stat_key", blocking_stat_key)

    t_slow = threading.Thread(target=pb._build_skills_manifest, args=(root_slow,))
    t_slow.start()
    assert entered_slow.wait(5.0)
    try:
        # Healthy root B MUST complete immediately even while root A is blocked inside skill_index.
        m_fast = pb._build_skills_manifest(root_fast)
        assert "devops/fast-skill/SKILL.md" in m_fast
    finally:
        release_slow.set()
        t_slow.join(5.0)
