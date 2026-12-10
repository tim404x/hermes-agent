"""Regression tests for managed_worker systemd transient scope isolation.

Covers:
1. Batch managed workers (Kanban, unattended, finite, hermes_launched) wrap into
   ``hermes-batch.slice`` (nice=10, CPUWeight=30, IOWeight=30, memory_max=False) with
   prefix ``hermes-managed`` and skip ``_normalize_child_priority``.
2. Interactive managed workers wrap into their own ``hermes-managed`` transient scope
   outside ``hermes-gateway.service`` without batch throttling (slice_name=None, nice=0,
   memory_max=False).
3. Manager endpoint resolution uses the gateway environment (never a worker's private
   ``XDG_RUNTIME_DIR``), and restores exact worker ``XDG_RUNTIME_DIR``,
   ``DBUS_SESSION_BUS_ADDRESS``, and ``INVOCATION_ID`` (including unsetting when absent).
4. Graceful fallback to direct spawn + ``_normalize_child_priority`` on non-Linux, missing
   ``INVOCATION_ID``, non-supervised gateway, unavailable probe, lost user bus, or
   pre-``hello`` wrapper EOF when the user manager disappears after preflight.
5. Scope cleanup on ``ManagedWorker.close()`` (retries after transient ``False``,
   idempotent after ``True``), on ``acquire_process`` single/double cancellation, and via
   strict ``sweep_dead_managed_scopes()``.
6. Real Linux end-to-end scope test: JSON-line stdio pipe framing, ``verify_worker_identity``,
   cgroup placement in ``hermes-batch.slice``, unlimited ``memory.max``, exact worker env
   preservation (both absent and explicit ``INVOCATION_ID``), survival of a registered
   ``process_registry`` background job past ``close()`` into a second turn's recovery,
   and reaping an unregistered ``setsid``-escaped grandchild on ``ManagedWorker.close()``.
"""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import textwrap
import threading
import time
from types import SimpleNamespace

import psutil
import pytest

from gateway import cgroup_cleanup
from gateway import session_managed_worker as managed
from gateway import systemd_scope
from gateway.session_worker_reservation import verify_worker_identity
from gateway.session_worker_spawn import acquire_process
from terminal_backends.process_registry import ProcessRegistry


def _arm_supervised_linux(monkeypatch, *, available=True, bus_addr='unix:path=/run/user/1000/bus',
                          runtime_dir='/run/user/1000'):
    monkeypatch.setattr(systemd_scope, '_IS_LINUX', True)
    monkeypatch.setenv('INVOCATION_ID', 'gw-invocation-id')
    monkeypatch.setattr(systemd_scope, '_is_supervised_gateway_process', lambda: True)
    monkeypatch.setattr(systemd_scope, '_systemd_run_user_scope_available', lambda: available)
    monkeypatch.setattr(managed, '_managed_scope_degraded_warned', False)

    def fake_bus_env(base_env=None):
        out = dict(os.environ if base_env is None else base_env)
        if bus_addr is not None:
            out['XDG_RUNTIME_DIR'] = runtime_dir
            out['DBUS_SESSION_BUS_ADDRESS'] = bus_addr
        return out

    monkeypatch.setattr(systemd_scope, 'systemd_user_bus_env', fake_bus_env)


@pytest.mark.parametrize(
    'row,policy,expected_batch',
    [
        ({'payload': {}}, SimpleNamespace(kanban_json='{"task_id":"t_1"}'), True),
        ({'payload': {'unattended': True}}, SimpleNamespace(kanban_json=None), True),
        ({'payload': {'finite': True}}, SimpleNamespace(kanban_json=None), True),
        ({'payload': {'hermes_launched': True}}, SimpleNamespace(kanban_json=None), True),
        ({'payload': {'finite': False, 'unattended': False}}, SimpleNamespace(kanban_json=None), False),
        ({'admission_id': 'a'}, None, False),
    ],
)
def test_is_batch_managed_worker_classification(row, policy, expected_batch):
    assert managed._is_batch_managed_worker(row, policy) is expected_batch


@pytest.mark.platforms('linux')
def test_batch_managed_worker_scope_argv_uses_hermes_batch_slice_without_memory_max(monkeypatch):
    _arm_supervised_linux(monkeypatch)
    captured = {}

    def fake_build(inner, *, unit_suffix, **kwargs):
        captured['inner'] = list(inner)
        captured['unit_suffix'] = unit_suffix
        captured['kwargs'] = dict(kwargs)
        return ['/usr/bin/systemd-run', '--user', '--scope', '--unit', f"{kwargs['prefix']}-{unit_suffix}", '--', *inner]

    monkeypatch.setattr(systemd_scope, '_build_systemd_scope_argv', fake_build)
    cmd = [sys.executable, '-m', 'agent.managed_worker']
    worker_env = {
        'PATH': '/usr/bin:/bin',
        'HERMES_HOME': '/tmp/h',
        'XDG_RUNTIME_DIR': '/run/user/1000',
        'DBUS_SESSION_BUS_ADDRESS': 'unix:path=/run/user/1000/bus',
    }
    argv, unit, spawn_env = managed._managed_worker_scope_argv(cmd, worker_env, batch=True)
    assert unit is not None
    assert unit.startswith(f'hermes-managed-{os.getpid()}-')
    assert unit.endswith('.scope')
    assert argv[0] == '/usr/bin/systemd-run'
    # INVOCATION_ID is absent in worker_env, so the inner env trampoline explicitly unsets it.
    assert captured['inner'][1:] == ['-u', 'INVOCATION_ID', '--', *cmd]
    assert captured['kwargs'] == {
        'prefix': 'hermes-managed',
        'memory_max': False,
        'slice_name': systemd_scope.HERMES_BATCH_SLICE,
        'nice': systemd_scope._DEFAULT_BATCH_NICE,
        'cpu_weight': systemd_scope._DEFAULT_BATCH_CPU_WEIGHT,
        'io_weight': systemd_scope._DEFAULT_BATCH_IO_WEIGHT,
    }
    assert spawn_env['DBUS_SESSION_BUS_ADDRESS'] == 'unix:path=/run/user/1000/bus'
    assert spawn_env is not worker_env


@pytest.mark.platforms('linux')
def test_interactive_managed_worker_scope_argv_isolates_outside_batch_slice(monkeypatch):
    _arm_supervised_linux(monkeypatch)
    captured = {}

    def fake_build(inner, *, unit_suffix, **kwargs):
        captured['inner'] = list(inner)
        captured['kwargs'] = dict(kwargs)
        return ['/usr/bin/systemd-run', '--user', '--scope', '--unit', f"{kwargs['prefix']}-{unit_suffix}", '--', *inner]

    monkeypatch.setattr(systemd_scope, '_build_systemd_scope_argv', fake_build)
    cmd = [sys.executable, '-m', 'agent.managed_worker']
    worker_env = {
        'PATH': '/usr/bin:/bin',
        'XDG_RUNTIME_DIR': '/run/user/1000',
        'DBUS_SESSION_BUS_ADDRESS': 'unix:path=/run/user/1000/bus',
        'INVOCATION_ID': 'worker-own-invocation',
    }
    argv, unit, _spawn_env = managed._managed_worker_scope_argv(cmd, worker_env, batch=False)
    assert unit is not None and unit.startswith(f'hermes-managed-{os.getpid()}-')
    assert argv[0] == '/usr/bin/systemd-run'
    assert captured['inner'][1:] == ['--', 'INVOCATION_ID=worker-own-invocation', *cmd]
    assert captured['kwargs'] == {
        'prefix': 'hermes-managed',
        'memory_max': False,
        'nice': 0,
    }
    assert 'slice_name' not in captured['kwargs']
    assert 'cpu_weight' not in captured['kwargs']


@pytest.mark.platforms('linux')
def test_real_bus_resolver_uses_gateway_bus_and_restores_worker_env(tmp_path, monkeypatch):
    """Exercise the real ``systemd_user_bus_env`` resolver with distinct gateway and worker
    runtime directories (each with a real owned Unix domain ``bus`` socket).

    Proves:
    - ``systemd-run`` always receives the gateway's manager bus, even when the worker has
      its own private runtime dir + socket or omits ``XDG_RUNTIME_DIR`` completely.
    - The worker's private ``XDG_RUNTIME_DIR``, ``DBUS_SESSION_BUS_ADDRESS``, and
      ``INVOCATION_ID`` are restored (or unset when absent) by the inner ``env`` trampoline.
    - A worker missing ``XDG_RUNTIME_DIR`` never marks scopes unavailable gateway-wide.
    """
    gw_rt = tmp_path / 'gw-rt'
    wk_rt = tmp_path / 'wk-rt'
    gw_rt.mkdir(mode=0o700)
    wk_rt.mkdir(mode=0o700)
    gw_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    wk_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        gw_sock.bind(str(gw_rt / 'bus'))
        wk_sock.bind(str(wk_rt / 'bus'))

        monkeypatch.setenv('INVOCATION_ID', 'gw-inv-123')
        monkeypatch.setenv('XDG_RUNTIME_DIR', str(gw_rt))
        monkeypatch.setenv('DBUS_SESSION_BUS_ADDRESS', f'unix:path={gw_rt / "bus"}')
        monkeypatch.setattr(systemd_scope, '_is_supervised_gateway_process', lambda: True)
        monkeypatch.setattr(systemd_scope, '_systemd_run_user_scope_available', lambda: True)
        monkeypatch.setattr(systemd_scope, '_SYSTEMD_SCOPE_AVAILABLE', True)
        monkeypatch.setattr(managed, '_managed_scope_degraded_warned', False)

        captured = {}

        def fake_build(inner, *, unit_suffix, **kwargs):
            captured['inner'] = list(inner)
            return ['/usr/bin/systemd-run', '--user', '--scope', '--', *inner]

        monkeypatch.setattr(systemd_scope, '_build_systemd_scope_argv', fake_build)
        cmd = [sys.executable, '-m', 'agent.managed_worker']

        # Case 1: worker has its own private runtime dir + bus socket + custom INVOCATION_ID.
        worker_private = {
            'PATH': '/usr/bin:/bin',
            'XDG_RUNTIME_DIR': str(wk_rt),
            'DBUS_SESSION_BUS_ADDRESS': f'unix:path={wk_rt / "bus"}',
            'INVOCATION_ID': 'wk-inv-999',
        }
        _argv, unit, spawn_env = managed._managed_worker_scope_argv(cmd, worker_private, batch=True)
        assert unit is not None
        assert spawn_env['XDG_RUNTIME_DIR'] == str(gw_rt)
        assert spawn_env['DBUS_SESSION_BUS_ADDRESS'] == f'unix:path={gw_rt / "bus"}'
        assert captured['inner'][1:] == [
            '--',
            f'XDG_RUNTIME_DIR={wk_rt}',
            f'DBUS_SESSION_BUS_ADDRESS=unix:path={wk_rt / "bus"}',
            'INVOCATION_ID=wk-inv-999',
            *cmd,
        ]
        # Caller dict never mutated.
        assert worker_private['XDG_RUNTIME_DIR'] == str(wk_rt)

        # Case 2: worker omits XDG_RUNTIME_DIR, DBUS_SESSION_BUS_ADDRESS, and INVOCATION_ID
        # while the gateway lives at a non-default runtime dir.
        worker_stripped = {'PATH': '/usr/bin:/bin', 'HERMES_HOME': str(tmp_path / 'h')}
        _argv2, unit2, spawn_env2 = managed._managed_worker_scope_argv(cmd, worker_stripped, batch=True)
        assert unit2 is not None
        assert spawn_env2['XDG_RUNTIME_DIR'] == str(gw_rt)
        assert spawn_env2['DBUS_SESSION_BUS_ADDRESS'] == f'unix:path={gw_rt / "bus"}'
        assert captured['inner'][1:] == [
            '-u', 'XDG_RUNTIME_DIR', '-u', 'DBUS_SESSION_BUS_ADDRESS', '-u', 'INVOCATION_ID', '--', *cmd,
        ]
        assert systemd_scope._SYSTEMD_SCOPE_AVAILABLE is True
    finally:
        gw_sock.close()
        wk_sock.close()


@pytest.mark.parametrize('mode', ['non_linux', 'no_invocation', 'not_gateway', 'probe_false', 'lost_bus'])
def test_scope_argv_graceful_fallbacks(monkeypatch, mode):
    _arm_supervised_linux(monkeypatch)
    lost_bus_calls = []
    monkeypatch.setattr(systemd_scope, 'scoped_spawn_lost_user_bus', lambda env: lost_bus_calls.append(env) or True)
    if mode == 'non_linux':
        monkeypatch.setattr(systemd_scope, '_IS_LINUX', False)
    elif mode == 'no_invocation':
        monkeypatch.delenv('INVOCATION_ID', raising=False)
    elif mode == 'not_gateway':
        monkeypatch.setattr(systemd_scope, '_is_supervised_gateway_process', lambda: False)
    elif mode == 'probe_false':
        monkeypatch.setattr(systemd_scope, '_systemd_run_user_scope_available', lambda: False)
    elif mode == 'lost_bus':
        _arm_supervised_linux(monkeypatch, bus_addr=None)
        monkeypatch.setattr(systemd_scope, 'scoped_spawn_lost_user_bus', lambda env: lost_bus_calls.append(env) or True)

    cmd = [sys.executable, '-m', 'agent.managed_worker']
    env = {'PATH': '/usr/bin:/bin'}
    argv, unit, spawn_env = managed._managed_worker_scope_argv(cmd, env, batch=True)
    assert argv == cmd
    assert unit is None
    assert spawn_env is env
    if mode == 'lost_bus' and os.name != 'nt':
        assert len(lost_bus_calls) == 1


@pytest.mark.platforms('not linux')
def test_scope_argv_non_linux_host_returns_direct_command(monkeypatch):
    monkeypatch.setenv('INVOCATION_ID', 'non-linux-inv')
    cmd = [sys.executable, '-m', 'agent.managed_worker']
    env = {'PATH': '/usr/bin:/bin'}
    argv, unit, spawn_env = managed._managed_worker_scope_argv(cmd, env, batch=True)
    assert argv == cmd and unit is None and spawn_env is env


@pytest.mark.platforms('linux')
@pytest.mark.asyncio
async def test_spawn_registered_worker_batch_vs_interactive_fallback_and_stop_retry(monkeypatch):
    _arm_supervised_linux(monkeypatch)
    stop_results = iter([False, True, True])
    stops = []
    normalized = []
    build_calls = []
    popens = []

    def fake_stop(unit, *, no_block=False):
        stops.append((unit, no_block))
        return next(stop_results)

    monkeypatch.setattr(systemd_scope, '_stop_systemd_unit', fake_stop)
    monkeypatch.setattr('terminal_backends.local._normalize_child_priority', lambda pid, **kw: normalized.append((pid, kw)))
    monkeypatch.setattr(managed, '_worker_env', lambda authority: {'PATH': os.environ['PATH']})
    monkeypatch.setattr('gateway.session_managed_worker_log.worker_log_path', lambda _p: None)

    def fake_build(inner, *, unit_suffix, **kwargs):
        build_calls.append(dict(kwargs))
        return ['/usr/bin/systemd-run', '--user', '--scope', '--unit', f"{kwargs['prefix']}-{unit_suffix}", '--', *inner]

    monkeypatch.setattr(systemd_scope, '_build_systemd_scope_argv', fake_build)
    real_popen = subprocess.Popen

    def fake_popen(argv, **kwargs):
        popens.append(list(argv))
        return real_popen([sys.executable, '-c', 'import sys; sys.stdin.read()'], **{k: v for k, v in kwargs.items() if k != 'env'})

    monkeypatch.setattr(managed.subprocess, 'Popen', fake_popen)

    authority = SimpleNamespace(profile_id='profile', pending_results={})
    batch_row = {'admission_id': 'a1', 'generation': 1, 'payload': {}}
    batch_policy = SimpleNamespace(kanban_json='{"task_id":"t_1"}')
    interactive_row = {'admission_id': 'a2', 'generation': 1, 'payload': {'finite': False, 'unattended': False}}
    interactive_policy = SimpleNamespace(kanban_json=None)

    # Batch admission -> hermes-batch.slice, nice=10, CPUWeight=30, IOWeight=30, memory_max=False.
    w_batch, _, _ = await managed._spawn_registered_worker(authority, SimpleNamespace(session_id='sb'), batch_row, batch_policy)
    try:
        assert w_batch.systemd_unit is not None
        assert build_calls[-1] == {
            'prefix': 'hermes-managed',
            'memory_max': False,
            'slice_name': systemd_scope.HERMES_BATCH_SLICE,
            'nice': systemd_scope._DEFAULT_BATCH_NICE,
            'cpu_weight': systemd_scope._DEFAULT_BATCH_CPU_WEIGHT,
            'io_weight': systemd_scope._DEFAULT_BATCH_IO_WEIGHT,
        }
        assert normalized == []
    finally:
        # First close() sees transient False from _stop_systemd_unit -> stays eligible for retry.
        w_batch.close()
        # Second close() succeeds -> marks stopped; third close() is an idempotent no-op.
        w_batch.close()
        w_batch.close()
    assert stops == [(w_batch.systemd_unit, True), (w_batch.systemd_unit, True)]

    # Interactive admission -> own hermes-managed scope without batch slice/weights, nice=0.
    w_inter, _, _ = await managed._spawn_registered_worker(authority, SimpleNamespace(session_id='si'), interactive_row, interactive_policy)
    try:
        assert w_inter.systemd_unit is not None
        assert build_calls[-1] == {
            'prefix': 'hermes-managed',
            'memory_max': False,
            'nice': 0,
        }
        assert normalized == []
    finally:
        w_inter.close()
    assert stops[-1] == (w_inter.systemd_unit, True)

    # Fallback path: unavailable probe falls back to direct spawn + _normalize_child_priority.
    monkeypatch.setattr(systemd_scope, '_systemd_run_user_scope_available', lambda: False)
    w_direct, _, _ = await managed._spawn_registered_worker(authority, SimpleNamespace(session_id='sd'), batch_row, batch_policy)
    try:
        assert w_direct.systemd_unit is None
        assert popens[-1] == [sys.executable, '-m', 'agent.managed_worker']
        assert len(normalized) == 1
    finally:
        w_direct.close()


@pytest.mark.platforms('linux')
@pytest.mark.asyncio
async def test_cancelled_scoped_spawn_stops_scope_unit(monkeypatch):
    _arm_supervised_linux(monkeypatch)
    stops = []
    monkeypatch.setattr(systemd_scope, '_stop_systemd_unit', lambda unit, *, no_block=False: stops.append((unit, no_block)) or True)
    monkeypatch.setattr(managed, '_worker_env', lambda authority: {'PATH': os.environ['PATH']})
    monkeypatch.setattr('gateway.session_managed_worker_log.worker_log_path', lambda _p: None)
    monkeypatch.setattr(
        systemd_scope, '_build_systemd_scope_argv',
        lambda inner, *, unit_suffix, **kwargs: ['/usr/bin/systemd-run', '--user', '--scope', '--unit', f"{kwargs['prefix']}-{unit_suffix}", '--', *inner],
    )

    entered, release, created = (threading.Event() for _ in range(3))
    real_popen = subprocess.Popen
    children = []

    def slow_popen(_argv, **kwargs):
        entered.set()
        assert release.wait(10)
        child = real_popen([sys.executable, '-c', 'import sys; sys.stdin.read()'], **{k: v for k, v in kwargs.items() if k != 'env'})
        children.append(child)
        created.set()
        return child

    monkeypatch.setattr(managed.subprocess, 'Popen', slow_popen)
    authority = SimpleNamespace(profile_id='profile', pending_results={})
    task = asyncio.create_task(managed._spawn_registered_worker(
        authority, SimpleNamespace(session_id='s-cancel'), {'admission_id': 'c1', 'generation': 1, 'payload': {'finite': True}}, None))
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        task.cancel()
        assert await task is None
        release.set()
        assert await asyncio.to_thread(created.wait, 5)
        await asyncio.to_thread(children[0].wait, 5)
        deadline = time.monotonic() + 5
        while not stops and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        assert len(stops) == 1
        assert stops[0][0].startswith(f'hermes-managed-{os.getpid()}-')
        assert stops[0][1] is True
    finally:
        release.set()
        for child in children:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=5)
            child.stdin.close()
            child.stdout.close()


@pytest.mark.asyncio
async def test_acquire_process_double_cancellation_still_runs_shielded_close(monkeypatch):
    """A second cancellation while cleanup is queued on a saturated executor must not cancel
    ``worker.close()`` and leak the spawned process/scope."""
    loop = asyncio.get_running_loop()
    blocker = threading.Event()
    closed = threading.Event()
    entered_spawn = threading.Event()
    release_spawn = threading.Event()
    jam_futures = []
    stops = []
    task_ref = []

    class FakeWorker:
        def __init__(self, process, *, systemd_unit=None):
            self.process = process
            self.systemd_unit = systemd_unit
            # Occupy the 1-thread executor BEFORE acquire_process submits worker.close, then
            # schedule a second cancellation on the next loop tick while close() is queued.
            jam_futures.append(loop.run_in_executor(None, blocker.wait, 5))
            if task_ref:
                loop.call_soon(task_ref[0].cancel)

        def close(self):
            stops.append(self.systemd_unit)
            closed.set()

    monkeypatch.setattr(managed, 'ManagedWorker', FakeWorker)
    one_thread = ThreadPoolExecutor(max_workers=1)
    old_executor = loop._default_executor
    loop.set_default_executor(one_thread)
    try:
        def spawn():
            entered_spawn.set()
            assert release_spawn.wait(5)
            return SimpleNamespace(pid=99999)

        task = asyncio.create_task(acquire_process(spawn, systemd_unit='hermes-managed-123-deadbeef.scope'))
        task_ref.append(task)
        while not entered_spawn.is_set():
            await asyncio.sleep(0.005)
        # Let create() store state['process'] on the worker thread WITHOUT yielding the event
        # loop, then cancel so acquire_process wakes up into the `if process is not None:`
        # cleanup branch deterministically.
        release_spawn.set()
        threading.Event().wait(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        # Unblock the queued executor slot and verify shielded worker.close() still ran.
        blocker.set()
        for fut in jam_futures:
            await fut
        assert closed.wait(5), 'shielded worker.close() was cancelled and never ran'
        assert stops == ['hermes-managed-123-deadbeef.scope']
    finally:
        release_spawn.set()
        blocker.set()
        loop._default_executor = old_executor
        one_thread.shutdown(wait=True)


@pytest.mark.platforms('linux')
@pytest.mark.asyncio
async def test_execute_managed_falls_back_to_direct_spawn_on_pre_hello_bus_loss(monkeypatch):
    """If ``systemd-run`` exits before ``hello`` because the user manager disappeared after
    preflight, ``execute_managed`` reaps the wrapper and retries once via direct spawn with
    ``_normalize_child_priority`` instead of recording a lost attempt."""
    _arm_supervised_linux(monkeypatch)
    normalized = []
    stops = []
    spawn_calls = []

    monkeypatch.setattr(systemd_scope, '_stop_systemd_unit', lambda unit, *, no_block=False: stops.append(unit) or True)
    monkeypatch.setattr('terminal_backends.local._normalize_child_priority', lambda pid, **kw: normalized.append(pid))
    monkeypatch.setattr(managed, '_worker_env', lambda authority: {'PATH': os.environ['PATH']})
    monkeypatch.setattr('gateway.session_managed_worker_log.worker_log_path', lambda _p: None)
    monkeypatch.setattr(
        systemd_scope, '_build_systemd_scope_argv',
        lambda inner, *, unit_suffix, **kwargs: ['/usr/bin/systemd-run', '--user', '--scope', '--unit', f"{kwargs['prefix']}-{unit_suffix}", '--', *inner],
    )
    # Manager disappears right after preflight: _scoped_wrapper_lost_manager confirms unavailable.
    monkeypatch.setattr(managed, '_scoped_wrapper_lost_manager', lambda: True)

    real_popen = subprocess.Popen

    def fake_popen(argv, **kwargs):
        spawn_calls.append(list(argv))
        clean_kwargs = {k: v for k, v in kwargs.items() if k != 'env'}
        if argv[0] == '/usr/bin/systemd-run':
            # Simulate systemd-run failing before execing Python (immediate EOF on stdout).
            return real_popen([sys.executable, '-c', 'import sys; sys.exit(1)'], **clean_kwargs)
        # Direct retry: emit a valid hello frame then block until owner closes.
        return real_popen(
            [sys.executable, '-c', 'import json, sys; sys.stdout.write(json.dumps({"type":"hello","pid":123,"birth":1.0,"ancestors":[]})+"\\n"); sys.stdout.flush(); sys.stdin.read()'],
            **clean_kwargs,
        )

    monkeypatch.setattr(managed.subprocess, 'Popen', fake_popen)

    observed_hello = {}

    async def fake_tracked_write(_authority, fn):
        observed_hello['called'] = True
        raise RuntimeError('stop_after_fallback_hello_verified')

    monkeypatch.setattr('gateway.session_runtime_workers.tracked_write', fake_tracked_write)
    monkeypatch.setattr('gateway.session_context_refs.managed_turn_text', lambda *a, **k: asyncio.sleep(0, result=('hi', None)))

    authority = SimpleNamespace(
        profile_id='profile',
        pending_results={},
        pending_stops={},
        adopt_agent=lambda sid, gen, w: None,
    )
    ref = SimpleNamespace(session_id='s-fallback')
    row = {'admission_id': 'adm-1', 'generation': 1, 'principal_id': 'p', 'payload': {'text': 'hi', 'finite': True}}
    policy = SimpleNamespace(kanban_json=None)

    with pytest.raises(RuntimeError, match='stop_after_fallback_hello_verified'):
        await managed.execute_managed(authority, ref, row, policy)

    assert len(spawn_calls) == 2
    assert spawn_calls[0][0] == '/usr/bin/systemd-run'
    assert spawn_calls[1] == [sys.executable, '-m', 'agent.managed_worker']
    assert len(stops) == 1
    assert len(normalized) == 1
    assert observed_hello.get('called') is True


def test_sweep_dead_managed_scopes_reaps_only_dead_gateway_managed_scopes(monkeypatch):
    live = os.getpid()
    monkeypatch.setattr('gateway.status._pid_exists', lambda pid: pid == live)
    units = [
        'hermes-managed-4242-aabbcc01.scope',
        f'hermes-managed-{live}-aabbcc02.scope',
        'hermes-managed-4242-aabbcc03.scope',
        'hermes-managed-4242.scope',           # missing 8-hex suffix: never touched
        'hermes-managed-0-aabbcc05.scope',     # invalid PID 0: never touched
        'hermes-managed-badname.scope',
        'hermes-worker-kanban-t_1-run-1.scope',
        'hermes-fg-4242-aabbcc04.scope',
    ]
    listing = ''.join(f'{u} loaded active running Scope\n' for u in units).encode()
    stops = []

    def fake_run(argv, **_kw):
        if 'list-units' in argv:
            return subprocess.CompletedProcess(argv, 0, stdout=listing, stderr=b'')
        stops.append(list(argv))
        return subprocess.CompletedProcess(argv, 0, stdout=b'', stderr=b'')

    monkeypatch.setattr(shutil, 'which', lambda name, *a, **k: f'/usr/bin/{name}')
    monkeypatch.setattr(subprocess, 'run', fake_run)

    assert cgroup_cleanup.reap_managed_scopes() is True
    assert stops == [
        ['/usr/bin/systemctl', '--user', '--no-block', 'stop', 'hermes-managed-4242-aabbcc01.scope'],
        ['/usr/bin/systemctl', '--user', '--no-block', 'stop', 'hermes-managed-4242-aabbcc03.scope'],
    ]


def _pid_gone(pid: int) -> bool:
    try:
        return psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True


@pytest.mark.platforms('linux')
@pytest.mark.asyncio
async def test_real_linux_batch_scope_stdio_env_background_survival_and_setsid_cleanup(tmp_path, request, monkeypatch):
    """End-to-end Linux verification against the real user systemd manager:
    - ``_managed_worker_scope_argv(..., batch=True)`` places the child in ``hermes-batch.slice``
      with ``memory.max == 'max'`` (no 1–4 GiB worker cap).
    - JSON-line stdin/stdout framing works cleanly with zero stray stderr bytes, and
      ``verify_worker_identity`` passes.
    - Worker env is preserved verbatim: absent ``DBUS_SESSION_BUS_ADDRESS`` /
      ``XDG_RUNTIME_DIR`` / ``INVOCATION_ID`` stay absent inside the child, and an explicit
      ``INVOCATION_ID`` is preserved rather than replaced by ``systemd-run``.
    - A registered ``process_registry.spawn_local(...)`` job launched inside the batch
      managed worker gets its own ``hermes-worker-proc_*.scope`` (also in ``hermes-batch.slice``),
      **survives** ``ManagedWorker.close()``, and a fresh ``ProcessRegistry`` adopts its
      checkpoint and reads its full output and exit code.
    - An unregistered ``setsid``-escaped grandchild inside the worker's ``hermes-managed-*``
      scope **still dies** when ``ManagedWorker.close()`` stops the scope.
    """
    if not (systemd_scope._IS_LINUX and systemd_scope._systemd_run_user_scope_available()):
        pytest.skip('real systemd-run --user --scope unavailable in this environment')

    monkeypatch.setenv('INVOCATION_ID', 'real-e2e-gw-invocation')
    monkeypatch.setattr(systemd_scope, '_is_supervised_gateway_process', lambda: True)

    home = tmp_path / 'hermes-home'
    home.mkdir(mode=0o700)
    user_home = tmp_path / 'user-home'
    user_home.mkdir()
    (user_home / '.hushlogin').touch()
    stderr_file = tmp_path / 'worker.stderr'
    repo_root = str(Path(__file__).resolve().parents[2])

    child_code = textwrap.dedent(f"""
        import os, subprocess, sys
        from pathlib import Path
        import psutil
        from agent import runtime_session_store
        runtime_session_store._worker_process = True
        from agent.managed_worker import encode_frame, read_frame
        from hermes_cli.process_identity import worker_birth
        from terminal_backends.process_registry import process_registry

        # 1) Unregistered setsid-escaped grandchild (must die when ManagedWorker.close() stops the scope).
        escaped = subprocess.Popen(
            [sys.executable, '-c', 'import time; time.sleep(120)'],
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        # 2) Registered background job (must get its own hermes-worker-proc_*.scope and survive close()).
        bg_cmd = 'sleep 2; echo BG_SURVIVED_42; (exit 7)'
        bg_session = process_registry.spawn_local(bg_cmd, cwd={str(tmp_path)!r})

        me = psutil.Process(os.getpid())
        hello = {{'type': 'hello', 'pid': os.getpid(), 'birth': worker_birth(me), 'ancestors': [os.getppid()]}}
        sys.stdout.buffer.write(encode_frame(hello))
        sys.stdout.buffer.flush()

        req = read_frame(sys.stdin.buffer)
        cg = Path('/proc/self/cgroup').read_text(encoding='utf-8').strip()
        rel = cg.split('0::', 1)[1].lstrip('/')
        mem_max = (Path('/sys/fs/cgroup') / rel / 'memory.max').read_text(encoding='utf-8').strip()
        bg_cg = Path(f'/proc/{{bg_session.pid}}/cgroup').read_text(encoding='utf-8').strip()
        reply = {{
            'type': 'pong',
            'echo': req,
            'cgroup': cg,
            'mem_max': mem_max,
            'escaped_pid': escaped.pid,
            'escaped_pgrp': os.getpgid(escaped.pid),
            'bg_session_id': bg_session.id,
            'bg_unit': bg_session.systemd_unit,
            'bg_cgroup': bg_cg,
            'marker': os.environ.get('HERMES_SCOPE_TEST_MARKER'),
            'dbus': os.environ.get('DBUS_SESSION_BUS_ADDRESS'),
            'xdg_runtime': os.environ.get('XDG_RUNTIME_DIR'),
            'invocation_id': os.environ.get('INVOCATION_ID'),
        }}
        sys.stdout.buffer.write(encode_frame(reply))
        sys.stdout.buffer.flush()
        sys.stdin.buffer.read()
    """)

    worker_env = {
        'PATH': os.environ['PATH'],
        'HOME': str(user_home),
        'HERMES_HOME': str(home),
        'PYTHONPATH': repo_root,
        'HERMES_SCOPE_TEST_MARKER': 'preserved-ok',
    }
    cmd = [sys.executable, '-u', '-c', child_code]
    argv, scope_unit, spawn_env = managed._managed_worker_scope_argv(cmd, worker_env, batch=True)
    assert scope_unit is not None
    owned_units = {scope_unit}
    request.node.live_system_guard_owned_units = owned_units

    stderr_fh = stderr_file.open('wb')
    process = await asyncio.to_thread(
        lambda: subprocess.Popen(
            argv,
            cwd=repo_root,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stderr_fh,
            env=spawn_env,
            **managed.WORKER_POPEN,
        )
    )
    stderr_fh.close()
    worker = managed.ManagedWorker(process, systemd_unit=scope_unit)
    escaped_pid = None
    bg_unit = None
    try:
        hello = await worker.next_frame(timeout=15, ack=0)
        pid, _birth = verify_worker_identity(process, hello)
        assert pid == process.pid

        await asyncio.to_thread(worker.send, {'type': 'ping', 'nonce': 42})
        reply = await worker.next_frame(timeout=15, ack=0)
        assert reply['type'] == 'pong'
        assert reply['echo'] == {'type': 'ping', 'nonce': 42}
        assert 'hermes-batch.slice' in reply['cgroup']
        assert scope_unit in reply['cgroup']
        assert reply['mem_max'] == 'max'
        assert reply['marker'] == 'preserved-ok'
        assert reply['dbus'] is None
        assert reply['xdg_runtime'] is None
        assert reply['invocation_id'] is None  # unset, never leaked from systemd-run

        bg_session_id = reply['bg_session_id']
        bg_unit = reply['bg_unit']
        assert bg_unit.startswith(f'hermes-worker-{bg_session_id}')
        owned_units.add(bg_unit)
        assert bg_unit in reply['bg_cgroup']
        assert 'hermes-batch.slice' in reply['bg_cgroup']

        escaped_pid = reply['escaped_pid']
        assert reply['escaped_pgrp'] != process.pid

        await asyncio.to_thread(worker.close)
        assert stderr_file.read_bytes() == b''

        # 1) Unregistered setsid-escaped grandchild dies with the per-turn scope.
        deadline = time.monotonic() + 10
        while not _pid_gone(escaped_pid) and time.monotonic() < deadline:
            await asyncio.sleep(0.1)
        assert _pid_gone(escaped_pid), 'setsid-escaped grandchild outlived ManagedWorker.close() scope stop'

        # 2) Registered background job survived close() in its own scope and delivers full output.
        monkeypatch.setenv('HERMES_HOME', str(home))
        adopter = ProcessRegistry()
        adopter.recover_from_checkpoint()
        waited = await asyncio.to_thread(adopter.wait, bg_session_id, timeout=30)
        assert waited['status'] == 'exited', waited
        assert waited['exit_code'] == 7, waited
        assert 'BG_SURVIVED_42' in waited['output'], waited
    finally:
        await asyncio.to_thread(worker.close)
        if escaped_pid is not None and not _pid_gone(escaped_pid):
            systemd_scope._stop_systemd_unit(scope_unit, no_block=False)
        if bg_unit:
            systemd_scope._stop_systemd_unit(bg_unit, no_block=True)

    # Also prove an explicit worker INVOCATION_ID is preserved (not replaced by systemd-run).
    explicit_env = {**worker_env, 'INVOCATION_ID': 'explicit-worker-inv-42'}
    argv2, unit2, spawn_env2 = managed._managed_worker_scope_argv(
        [sys.executable, '-c', 'import json, os; print(json.dumps(os.environ.get("INVOCATION_ID")), flush=True)'],
        explicit_env,
        batch=True,
    )
    assert unit2 is not None
    owned_units.add(unit2)
    proc2 = await asyncio.to_thread(
        lambda: subprocess.run(argv2, env=spawn_env2, capture_output=True, text=True, timeout=15, check=True)
    )
    assert json.loads(proc2.stdout.strip()) == 'explicit-worker-inv-42'
