"""Regression tests for batch managed worker native numerical thread-pool caps."""
from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from gateway import session_managed_worker as managed

_EXPECTED_KEYS = (
    'OMP_NUM_THREADS',
    'OPENBLAS_NUM_THREADS',
    'MKL_NUM_THREADS',
    'NUMEXPR_NUM_THREADS',
    'VECLIB_MAXIMUM_THREADS',
)


def test_apply_batch_thread_caps_injects_defaults_without_mutating_caller_env(monkeypatch):
    for key in _EXPECTED_KEYS:
        monkeypatch.delenv(key, raising=False)
    caller = {'PATH': '/usr/bin:/bin', 'HERMES_HOME': '/tmp/h'}
    result = managed._apply_batch_thread_caps(caller, batch=True)
    assert result is not caller
    for key in _EXPECTED_KEYS:
        assert result[key] == '4'
        assert key not in caller
        assert key not in os.environ


def test_apply_batch_thread_caps_handles_none_env_for_batch_workers(monkeypatch):
    for key in _EXPECTED_KEYS:
        monkeypatch.delenv(key, raising=False)
    result = managed._apply_batch_thread_caps(None, batch=True)
    assert isinstance(result, dict)
    for key in _EXPECTED_KEYS:
        assert result[key] == '4'


def test_apply_batch_thread_caps_preserves_explicit_overrides_and_fills_empty_values():
    caller = {
        'OMP_NUM_THREADS': '8',
        'OPENBLAS_NUM_THREADS': '1',
        'MKL_NUM_THREADS': '',
        'NUMEXPR_NUM_THREADS': '   ',
    }
    result = managed._apply_batch_thread_caps(caller, batch=True)
    assert result['OMP_NUM_THREADS'] == '8'
    assert result['OPENBLAS_NUM_THREADS'] == '1'
    assert result['MKL_NUM_THREADS'] == '4'
    assert result['NUMEXPR_NUM_THREADS'] == '4'
    assert result['VECLIB_MAXIMUM_THREADS'] == '4'


def test_apply_batch_thread_caps_leaves_interactive_workers_unchanged():
    caller = {'PATH': '/usr/bin:/bin'}
    assert managed._apply_batch_thread_caps(caller, batch=False) is caller
    assert managed._apply_batch_thread_caps(None, batch=False) is None


@pytest.mark.asyncio
@pytest.mark.parametrize('allow_scope', [False, True])
async def test_spawn_registered_worker_applies_batch_caps_and_preserves_overrides(monkeypatch, tmp_path, allow_scope):
    for key in _EXPECTED_KEYS:
        monkeypatch.delenv(key, raising=False)
    base_env = {
        'PATH': '/usr/bin:/bin',
        'HERMES_HOME': str(tmp_path),
        'OMP_NUM_THREADS': '2',
    }
    monkeypatch.setattr(managed, '_worker_env', lambda _auth: dict(base_env))
    if allow_scope:
        monkeypatch.setattr(
            managed, '_managed_worker_scope_argv',
            lambda cmd, env, *, batch: (cmd, 'hermes-managed-1-deadbeef.scope', dict(env)),
        )

    captured = {}

    async def fake_acquire(popen_fn, argv, **kwargs):
        captured['env'] = dict(kwargs['env'])
        return SimpleNamespace(pid=99999, poll=lambda: None, stdin=MagicMock(), stdout=MagicMock(), stderr=None)

    monkeypatch.setattr('gateway.session_worker_spawn.acquire_process', fake_acquire)
    monkeypatch.setattr('gateway.session_managed_worker_log.worker_log_path', lambda _pid: None)
    monkeypatch.setattr('terminal_backends.local._normalize_child_priority', lambda *a, **kw: None)

    authority = SimpleNamespace(profile_id=str(tmp_path), pending_stop_causes={})
    ref = SimpleNamespace(session_id='s-batch')
    row = {'generation': 1, 'payload': {'unattended': True}}
    policy = SimpleNamespace(kanban_json='{"task_id":"t_1"}')

    spawned = await managed._spawn_registered_worker(authority, ref, row, policy, allow_scope=allow_scope)
    assert spawned is not None
    assert captured['env']['OMP_NUM_THREADS'] == '2'
    assert captured['env']['OPENBLAS_NUM_THREADS'] == '4'
    assert captured['env']['MKL_NUM_THREADS'] == '4'
    assert captured['env']['NUMEXPR_NUM_THREADS'] == '4'
    assert captured['env']['VECLIB_MAXIMUM_THREADS'] == '4'


@pytest.mark.asyncio
async def test_spawn_registered_worker_does_not_inject_caps_for_interactive(monkeypatch, tmp_path):
    for key in _EXPECTED_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(managed, '_worker_env', lambda _auth: {'PATH': '/usr/bin:/bin', 'HERMES_HOME': str(tmp_path)})

    captured = {}

    async def fake_acquire(popen_fn, argv, **kwargs):
        captured['env'] = dict(kwargs['env'])
        return SimpleNamespace(pid=99998, poll=lambda: None, stdin=MagicMock(), stdout=MagicMock(), stderr=None)

    monkeypatch.setattr('gateway.session_worker_spawn.acquire_process', fake_acquire)
    monkeypatch.setattr('gateway.session_managed_worker_log.worker_log_path', lambda _pid: None)
    monkeypatch.setattr('terminal_backends.local._normalize_child_priority', lambda *a, **kw: None)

    authority = SimpleNamespace(profile_id=str(tmp_path), pending_stop_causes={})
    ref = SimpleNamespace(session_id='s-interactive')
    row = {'generation': 1, 'payload': {'finite': False, 'unattended': False}}
    policy = SimpleNamespace(kanban_json=None)

    spawned = await managed._spawn_registered_worker(authority, ref, row, policy, allow_scope=False)
    assert spawned is not None
    for key in _EXPECTED_KEYS:
        assert key not in captured['env']
