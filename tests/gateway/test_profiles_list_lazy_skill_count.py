"""Regression test: gateway profiles.list passes lazy_skill_count=True and evicts cache
when a profile's skills directory is removed.

Polled ``profiles.list`` (``gateway/session_group_controls.py:_profiles``) must never
perform a synchronous skills-tree walk (``_walk_skill_count``) on the request thread.
"""
from __future__ import annotations

import shutil
import threading
from types import SimpleNamespace

import pytest

from gateway.session_contract import SessionActor
from gateway.session_group_controls import _profiles
from hermes_cli import profiles as profiles_mod


def _join_skill_count_threads() -> None:
    for thread in threading.enumerate():
        if thread.name == 'hermes-skill-count':
            thread.join(timeout=10)


def test_profiles_list_passes_lazy_skill_count_and_evicts_removed_skills_dir(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    skills = tmp_path / 'skills' / 'cat'
    for idx in range(3):
        (skills / f's{idx}').mkdir(parents=True)
        (skills / f's{idx}' / 'SKILL.md').write_text('# skill\n', encoding='utf-8')

    profiles_mod._SKILL_COUNT_CACHE.clear()
    profiles_mod._SKILL_COUNT_NEXT_CHECK.clear()

    request_tid = threading.get_ident()
    bg_walks: list[str] = []
    real_walk = profiles_mod._walk_skill_count

    def fail_if_sync_walk(skills_dir):
        if threading.get_ident() == request_tid:
            pytest.fail('_profiles() walked skills synchronously on the request thread')
        bg_walks.append(threading.current_thread().name)
        return real_walk(skills_dir)

    seen_lazy_flags: list[bool] = []
    real_profile_info = profiles_mod._profile_info

    def spy_profile_info(name, path, *, is_default, alias_name=None, lazy_skill_count=False):
        seen_lazy_flags.append(lazy_skill_count)
        return real_profile_info(
            name, path, is_default=is_default, alias_name=alias_name, lazy_skill_count=lazy_skill_count
        )

    monkeypatch.setattr(profiles_mod, '_walk_skill_count', fail_if_sync_walk)
    monkeypatch.setattr(profiles_mod, '_profile_info', spy_profile_info)

    actor = SessionActor('owner', str(tmp_path), frozenset({'session:read'}), 'fixture')
    authority = SimpleNamespace(profile_id=str(tmp_path))

    first = _profiles(authority, actor, tmp_path, {'include_sessions': False})
    assert seen_lazy_flags == [True]
    assert first['profiles'][0]['skill_count'] in (0, 3)

    _join_skill_count_threads()
    assert bg_walks == ['hermes-skill-count']

    # Subsequent poll inside recheck window serves the cached count without walking.
    warm = _profiles(authority, actor, tmp_path, {'include_sessions': False})
    assert warm['profiles'][0]['skill_count'] == 3
    assert bg_walks == ['hermes-skill-count']

    # Removing the profile's entire skills/ directory and letting the next refresh run must
    # evict the cached count so subsequent polls return 0 without walking on the request thread.
    shutil.rmtree(tmp_path / 'skills')
    profiles_mod._SKILL_COUNT_NEXT_CHECK.clear()
    _profiles(authority, actor, tmp_path, {'include_sessions': False})
    _join_skill_count_threads()
    after_remove = _profiles(authority, actor, tmp_path, {'include_sessions': False})
    assert after_remove['profiles'][0]['skill_count'] == 0
    assert bg_walks == ['hermes-skill-count']
