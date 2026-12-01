"""End-to-end real gateway generation saves versus normal state.db traffic, including durable commit."""

import json
import statistics
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import UTC, datetime

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.session import SessionEntry, SessionSource, SessionStore
from persistence.sqlite import _holder
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_session


@pytest.mark.parametrize('mode', ['wal', 'delete'])
def test_gateway_10k_competing_writers(tmp_path, monkeypatch, mode):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    if mode == 'delete':
        monkeypatch.setattr(_holder, 'apply_wal_with_fallback', lambda conn, **_: conn.execute('PRAGMA journal_mode=DELETE').fetchone()[0])
    store = SessionStore(tmp_path / 'sessions', GatewayConfig(write_sessions_json=False))
    try:
        store._ensure_loaded()
        db, holder = store.persistence, raw_holder(store.persistence)
        assert holder._conn.execute('PRAGMA journal_mode').fetchone()[0] == mode
        now = datetime.now(UTC)
        for index in range(10_000):
            key = f'agent:main:peer:{index}'
            store._entries[key] = SessionEntry(key, f's-{index}', now, now,
                origin=SessionSource(Platform.TELEGRAM, chat_id=str(index)),
                prompt_pin={'version': 1, 'context_prompt': 'p' * 4096, 'context_key': 'key', 'redact_pii': False})
        store._save_entries()
        for index in range(32):
            seed_session(db, f'admission-target-{index}', 'api_server')
        epoch = db.runtime.begin_epoch(instance_id='bench-owner')
        mutex = _holder.writer_mutex_until
        local = threading.local()
        holds, totals, blocks, writes, commits = (defaultdict(list) for _ in range(5))
        execute = holder._execute_write

        def record_body_end(callback, *args, **kwargs):
            def body(conn):
                result = callback(conn)
                local.body_end = time.perf_counter()
                return result
            return execute(body, *args, **kwargs)

        @contextmanager
        def timed_mutex(*args, **kwargs):
            operation = local.operation
            with mutex(*args, **kwargs):
                start = time.perf_counter()
                local.body_end = None
                changed = holder._conn.total_changes
                work = []
                holder._conn.set_progress_handler(lambda: work.append(1), 128)
                try:
                    yield
                finally:
                    holder._conn.set_progress_handler(None, 0)
                    blocks[operation].append(len(work))
                    writes[operation].append(holder._conn.total_changes - changed)
            holds[operation].append((time.perf_counter() - start) * 1000)
            if local.body_end is not None:
                commits[operation].append((time.perf_counter() - local.body_end) * 1000)

        def measure(name, func, *args, **kwargs):
            local.operation = name
            start = time.perf_counter()
            func(*args, **kwargs)
            totals[name].append((time.perf_counter() - start) * 1000)

        stop, running = threading.Event(), threading.Event()

        def traffic():
            index = 0
            while index < 200 and (not stop.is_set() or index < 20):
                measure('upsert', db.routing.upsert_routing_entry, 'direct', json.dumps({'session_id': f'direct-{index}'}))
                measure('admit', db.admissions.admit, epoch=epoch, principal_id='tester', session_id=f'admission-target-{index % 32}',
                        request_id=f'request-{index}', payload={'text': str(index)})
                measure('retire', db.routing.fence_retired_routes, [f'outside-{index}'], namespace='other')
                index += 1
                running.set()

        with monkeypatch.context() as measuring, ThreadPoolExecutor(max_workers=1) as workers:
            measuring.setattr(_holder, 'writer_mutex_until', timed_mutex)
            measuring.setattr(holder, '_execute_write', record_body_end)
            for version in range(5):
                measure('point control', db.routing.upsert_routing_entry, 'floor', json.dumps({'session_id': str(version)}))
            peer = workers.submit(traffic)
            try:
                assert running.wait(10) or peer.result()
                for version in range(20):
                    store._entries['agent:main:peer:2'].last_prompt_tokens = version + 1
                    store._entries['agent:main:peer:2'].session_id = f'new-{version}'
                    measure('save', store._save_entries)
            finally:
                stop.set()
                peer.result(timeout=20)
        for name in totals:
            print(f'{mode} {name} n={len(totals[name])} elapsed median/max ms '
                  f'{statistics.median(totals[name]):.3f}/{max(totals[name]):.3f}; mutex n={len(holds[name])} '
                  f'median/max ms {statistics.median(holds[name]):.3f}/{max(holds[name]):.3f}; '
                  f'post-body commit/release median/max ms {statistics.median(commits[name]):.3f}/{max(commits[name]):.3f}; '
                  f'max 128-VM blocks={max(blocks[name])}, max changes={max(writes[name])}')
        assert len(totals['save']) == 20 and all(len(totals[name]) >= 20 for name in ('upsert', 'retire', 'admit'))
        assert sum(count != 0 for count in writes['save']) == 20
        assert max(writes['save']) <= 3 and max(blocks['save']) < 16
        assert len(holds['save']) == 20 and all(max(blocks[name]) < 16 for name in ('upsert', 'admit'))
        assert max(blocks['retire']) < 32
        result = db.routing.load_routing_entries(routing_scope=store._routing_scope())
        assert len(result) == 10_000 and json.loads(result['agent:main:peer:2'])['last_prompt_tokens'] == 20
    finally:
        store.close_all_db_handles()


@pytest.mark.parametrize('mode', ['wal', 'delete'])
def test_gateway_local_cold_tier_competing_writers(tmp_path, monkeypatch, mode):
    """Real receipt-backed local routes with mirror enabled: demoting idle automation routes shrinks
    the hot index, sessions.json mirror, serialization work, and save latency under competing traffic."""
    from datetime import timedelta

    from persistence import SessionId
    from persistence.authority.bindings import NewSessionBinding, local_session_id

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    if mode == 'delete':
        monkeypatch.setattr(_holder, 'apply_wal_with_fallback', lambda conn, **_: conn.execute('PRAGMA journal_mode=DELETE').fetchone()[0])
    store = SessionStore(tmp_path / 'sessions', GatewayConfig(write_sessions_json=True))
    try:
        store._ensure_loaded()
        db = store.persistence
        assert db is not None
        holder = raw_holder(db)
        assert holder._conn.execute('PRAGMA journal_mode').fetchone()[0] == mode
        epoch = db.runtime.begin_epoch(instance_id='bench-local-cold')
        now = datetime.now(UTC)
        old_dt = now - timedelta(days=2)
        old_ts = time.time() - 2 * 86400.0
        n_cold, n_hot = 400, 40
        sample_origin = None
        sample_sid = None
        for idx in range(n_cold + n_hot):
            is_cold = idx < n_cold
            sid = local_session_id(str(tmp_path), 'owner', f'local-bench-{idx}')
            route = f'agent:main:local:dm:{sid}'
            origin = SessionSource(Platform.LOCAL, chat_id=sid, chat_type='dm', user_id='owner')
            dt = old_dt if is_cold else now
            entry = SessionEntry(
                route, sid, dt, dt, origin=origin,
                yolo=(False if idx == 0 else None),
                model_override=({'model': 'custom/m', 'provider': 'openai'} if idx == 0 else None),
                prompt_pin={'version': 1, 'context_prompt': 'p' * 2048, 'context_key': 'k', 'redact_pii': False},
            )
            binding = NewSessionBinding(
                profile_id=str(tmp_path),
                principal_id='owner',
                request_id=f'local-bench-{idx}',
                session_id=SessionId(sid),
                route=route,
                entry=entry.to_dict(),
                policy={'source': 'cron' if is_cold else 'cli', 'model': 'm', 'cwd': '/w', 'request_json': '{}'},
                created_source='cron' if is_cold else 'cli',
            )
            db.bindings.reserve(epoch=epoch, binding=binding, owner=None)
            if is_cold:
                db.sessions.end(SessionId(sid), reason='cron_complete')
                holder._write_sql('UPDATE sessions SET ended_at=? WHERE id=?', (old_ts, sid))
            store._entries[route] = entry
            if idx == 0:
                sample_origin, sample_sid = origin, sid
        store._save_entries()
        mirror_path = tmp_path / 'sessions' / 'sessions.json'
        before_bytes = mirror_path.stat().st_size
        assert len(store._entries) == n_cold + n_hot

        # Demote the 400 old automation routes while keeping 40 interactive routes hot
        demoted = store.demote_cold_local_routes(86400, batch_size=64, max_batches=16)
        assert demoted == n_cold
        assert len(store._entries) == n_hot
        after_bytes = mirror_path.stat().st_size
        assert after_bytes < before_bytes * 0.25

        # Competing writers (upsert + admit + retire) alongside bounded full saves
        for idx in range(8):
            seed_session(db, f'admit-local-{idx}', 'api_server')
        mutex = _holder.writer_mutex_until
        local = threading.local()
        holds, blocks, writes = (defaultdict(list) for _ in range(3))

        @contextmanager
        def timed_mutex(*args, **kwargs):
            op = getattr(local, 'operation', 'other')
            with mutex(*args, **kwargs):
                start = time.perf_counter()
                changed = holder._conn.total_changes
                work = []
                holder._conn.set_progress_handler(lambda: work.append(1), 128)
                try:
                    yield
                finally:
                    holder._conn.set_progress_handler(None, 0)
                    blocks[op].append(len(work))
                    writes[op].append(holder._conn.total_changes - changed)
            holds[op].append((time.perf_counter() - start) * 1000)

        stop, running = threading.Event(), threading.Event()
        hot_key = next(iter(store._entries))

        def traffic():
            i = 0
            while i < 40 and (not stop.is_set() or i < 8):
                local.operation = 'upsert'
                db.routing.upsert_routing_entry('direct', json.dumps({'session_id': f'd-{i}'}))
                local.operation = 'admit'
                db.admissions.admit(epoch=epoch, principal_id='tester', session_id=f'admit-local-{i % 8}',
                                    request_id=f'req-local-{i}', payload={'text': str(i)})
                local.operation = 'retire'
                db.routing.fence_retired_routes([f'out-local-{i}'], namespace='other')
                i += 1
                running.set()

        with monkeypatch.context() as m, ThreadPoolExecutor(max_workers=1) as pool:
            m.setattr(_holder, 'writer_mutex_until', timed_mutex)
            fut = pool.submit(traffic)
            try:
                assert running.wait(10) or fut.result()
                for v in range(8):
                    store._entries[hot_key].last_prompt_tokens = v + 1
                    local.operation = 'save'
                    store._save_entries()
            finally:
                stop.set()
                fut.result(timeout=20)

        assert len(holds['save']) == 8 and max(writes['save']) <= 3 and max(blocks['save']) < 16
        # First touch on a cold route promotes with exact identity + mutable parity
        assert sample_origin is not None and sample_sid is not None
        promoted = store.get_or_create_session(sample_origin)
        assert promoted.session_id == sample_sid
        assert promoted.yolo is False
        assert promoted.model_override == {'model': 'custom/m', 'provider': 'openai'}
    finally:
        store.close_all_db_handles()
