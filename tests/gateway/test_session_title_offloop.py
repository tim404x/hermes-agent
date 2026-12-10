"""Off-loop title lookup preparation, owner-loop revalidation, and sibling/roster loop progress."""
from __future__ import annotations

import asyncio
from datetime import datetime
from pathlib import Path
import threading
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.session import SessionEntry, SessionSource, SessionStore
from gateway.session_authority import initialize_session_authority
from gateway.session_contract import SessionActor
from gateway.session_controls import AuthorityConnection
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage
from persistence.core.identity import SessionId
from persistence_assembly import close_stores_under, store_location
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_messages, seed_session


async def _make_authority(tmp_path, monkeypatch):
    from gateway import run

    monkeypatch.setattr(
        run, '_load_gateway_config',
        lambda *_args, **_kwargs: {'model': {'default': 'fixture'}, 'platform_toolsets': {'cli': [], 'gui': []}},
    )
    monkeypatch.setattr(run, '_resolve_gateway_model', lambda config: 'fixture')
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    runner = run.GatewayRunner.__new__(run.GatewayRunner)
    runner.adapters = {}
    runner.session_store = store
    runner._session_db = store.persistence
    runner._draining = False
    runner._cached_agent_for = lambda route: None
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    profile_dir = str(store_location(store.persistence.scope).parent)
    authority = await initialize_session_authority(runner, profile_id=profile_dir, instance_id='test')
    authority._schedule = lambda ref: None
    return authority, store, runner


def _connect(authority, *, user_id='owner', profile_id=None, capabilities=None, operator=False, scope='profile'):
    identity = {
        'user_id': user_id,
        'provider': 'local',
        'profile_id': profile_id or authority.profile_id,
        'instance_id': authority.instance_id,
        'native_bootstrap': True,
        'profile_scope': scope,
    }
    if capabilities is not None:
        identity['capabilities'] = list(capabilities)
    return AuthorityConnection(authority, SimpleNamespace(write=lambda frame: None), identity, operator=operator)


async def _create_bot_chat(conn, authority, *, request_id='bot-chat', title='Bot Chat', hidden=True, source='gui'):
    cwd = str(store_location(authority.persistence.scope).parent)
    reply = await conn.dispatch({
        'id': request_id,
        'method': 'session.create',
        'params': {
            'request_id': request_id,
            'source': source,
            'cwd': cwd,
            'title': title,
            'hidden': hidden,
        },
    })
    assert 'result' in reply, reply
    return reply['result']['stored_session_id']


async def _heartbeat_while_blocked(coro_factory, entered: threading.Event, release: threading.Event, *, min_ticks=3):
    """Drive *coro_factory()* while verifying the event loop keeps ticking before releasing the worker."""
    ticks = 0
    done_waiting = asyncio.Event()

    async def heartbeat():
        nonlocal ticks
        while not done_waiting.is_set():
            ticks += 1
            if entered.is_set() and ticks >= min_ticks:
                release.set()
            await asyncio.sleep(0)

    hb_task = asyncio.create_task(heartbeat())
    try:
        result = await coro_factory()
    finally:
        release.set()
        done_waiting.set()
        await hb_task
    return result, ticks


@pytest.mark.asyncio
async def test_title_lookup_missing_and_stored_control_allow_loop_tick():
    """Ported ops regression guard: missing title lookup and stored-picker control both let the loop tick."""
    for stored in (False, True):
        entered = threading.Event()
        tick = threading.Event()
        observed = []
        loop = asyncio.get_running_loop()

        def delayed_read(*args, **kwargs):
            entered.set()
            loop.call_soon_threadsafe(tick.set)
            observed.append(tick.wait(2.0))
            return [] if stored else None

        conn = SimpleNamespace(actor=SimpleNamespace(capabilities={'session:read'}), authority=object())
        if stored:
            with patch('gateway.session_listing.stored_picker_sessions', delayed_read):
                await AuthorityConnection.list_sessions(conn, None, {'scope': 'stored'})
        else:
            fake = SimpleNamespace(sessions=SimpleNamespace(get=delayed_read, resolve_by_title=lambda name: None))
            with patch('gateway.session_persistence.authority_persistence', return_value=fake):
                answer = await AuthorityConnection.list_sessions(conn, None, {'title': 'Bot Chat'})
                assert answer == {'sessions': [], 'scope': 'stored'}
        assert entered.is_set(), f'read path was not exercised (stored={stored})'
        assert observed == [True], f'read held the gateway event loop (stored={stored})'


@pytest.mark.asyncio
async def test_existing_title_lookup_runs_off_loop_with_single_title_read_and_on_loop_auth(tmp_path, monkeypatch):
    """Existing hidden Bot Chat: storage reads run off-loop while loop heartbeats advance; auth/publish stay on loop."""
    authority, _store, _runner = await _make_authority(tmp_path, monkeypatch)
    conn = _connect(authority)
    try:
        sid = await _create_bot_chat(conn, authority)
        authority.sessions.clear()  # force cold restore on lookup

        loop_tid = threading.get_ident()
        entered = threading.Event()
        release = threading.Event()
        resolve_calls = []
        auth_threads = []
        publish_threads = []

        orig_resolve_title = authority.persistence.sessions.resolve_by_title
        orig_authorize = authority.authorize
        from gateway import session_local_recovery
        orig_publish = session_local_recovery.publish_local_session

        def tracked_resolve_by_title(title):
            resolve_calls.append((title, threading.get_ident()))
            entered.set()
            assert release.wait(2.0), 'event loop stalled and failed to advance heartbeat'
            return orig_resolve_title(title)

        def tracked_authorize(actor, ref, cap):
            auth_threads.append(threading.get_ident())
            return orig_authorize(actor, ref, cap)

        def tracked_publish(auth, session_id, prepared, *, route_proof=None):
            publish_threads.append(threading.get_ident())
            return orig_publish(auth, session_id, prepared, route_proof=route_proof)

        monkeypatch.setattr(authority.persistence.sessions, 'resolve_by_title', tracked_resolve_by_title)
        monkeypatch.setattr(authority, 'authorize', tracked_authorize)
        monkeypatch.setattr(session_local_recovery, 'publish_local_session', tracked_publish)

        reply, ticks = await _heartbeat_while_blocked(
            lambda: conn.dispatch({'id': 1, 'method': 'session.list', 'params': {'title': 'Bot Chat', 'include_hidden': True}}),
            entered,
            release,
        )
        assert ticks >= 3
        assert 'result' in reply, reply
        assert reply['result']['scope'] == 'stored'
        rows = reply['result']['sessions']
        assert len(rows) == 1
        assert rows[0]['session_id'] == sid
        assert rows[0]['id'] == sid
        assert rows[0]['resolved_id'] == sid
        assert rows[0]['title'] == 'Bot Chat'
        assert rows[0]['root_title'] == 'Bot Chat'
        assert rows[0]['running'] is True
        # No repeated resolve_by_title call and storage ran strictly off the owner loop.
        assert len(resolve_calls) == 1
        assert resolve_calls[0][1] != loop_tid
        # Authority publication and final authorization stayed strictly on the owner loop.
        assert publish_threads and all(tid == loop_tid for tid in publish_threads)
        assert auth_threads and all(tid == loop_tid for tid in auth_threads)
    finally:
        await conn.close()
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_title_lookup_compression_tip_and_handed_off_lineage_dedup(tmp_path, monkeypatch):
    """Compression tips resolve cleanly for local, legacy, and handed-off chats without repeated lineage walks."""
    authority, store, _runner = await _make_authority(tmp_path, monkeypatch)
    conn = _connect(authority)
    try:
        db = authority.persistence
        # 1. Local canonical Bot Chat compressed to a child tip.
        sid = await _create_bot_chat(conn, authority, request_id='compressed-bot', title='Bot Chat')
        assert db.coordination.try_acquire_compression_lock(session_id=sid, holder='fixture')
        try:
            db.lineage.publish_compression_child(
                sid,
                CompressionChild(session_id='compressed-tip', source='gui'),
                [NewMessage.from_live({'role': 'user', 'content': 'after compress'})],
                compression_lock_holder='fixture',
            )
        finally:
            db.coordination.release_compression_lock(session_id=sid, holder='fixture')

        listed = await conn.dispatch({'id': 2, 'method': 'session.list', 'params': {'title': 'Bot Chat'}})
        assert 'result' in listed, listed
        assert listed['result']['sessions'][0]['session_id'] == sid
        assert listed['result']['sessions'][0]['id'] == sid
        assert listed['result']['sessions'][0]['root_title'] == 'Bot Chat'

        # 2. Handed-off messaging chat compressed to a tip: logical_owner runs once, off-loop, never under _lock.
        route = 'agent:main:telegram:dm:777'
        origin = SessionSource(platform=Platform.TELEGRAM, chat_id='777', user_id='owner', chat_type='dm')
        seed_session(db, 'msg-root', 'telegram', chat_id='777', user_id='owner', session_key=route,
                     title='Handoff Chat')
        db.sessions.end('msg-root', 'compression')
        seed_session(db, 'msg-tip', 'telegram', chat_id='777', user_id='owner', session_key=route,
                     parent_session_id='msg-root')
        raw_holder(db)._execute_write(
            lambda c: c.execute("UPDATE sessions SET created_source = 'gui' WHERE id IN ('msg-root', 'msg-tip')"),
        )
        now = datetime.now()
        with store._lock:
            store._loaded = True
            store._entries[route] = SessionEntry(
                session_key=route, session_id='msg-tip', created_at=now, updated_at=now,
                origin=origin, platform=Platform.TELEGRAM, chat_type='dm',
            )

        loop_tid = threading.get_ident()
        logical_calls = []
        orig_logical = authority.logical_owner

        def tracked_logical_owner(session_id):
            # Lock/I/O guard: session_store._lock must NEVER be held across SQLite lineage reads.
            acquired = store._lock.acquire(blocking=False)
            if acquired:
                store._lock.release()
            logical_calls.append((session_id, threading.get_ident(), acquired))
            return orig_logical(session_id)

        monkeypatch.setattr(authority, 'logical_owner', tracked_logical_owner)
        handed = await conn.dispatch({'id': 3, 'method': 'session.list', 'params': {'title': 'Handoff Chat'}})
        assert 'result' in handed, handed
        assert handed['result']['sessions'][0]['session_id'] == 'msg-root'
        assert handed['result']['sessions'][0]['resolved_id'] == 'msg-root'
        assert handed['result']['sessions'][0]['running'] is True
        assert 'msg-root' in authority.sessions
        assert not authority.sessions['msg-root'].detached
        # Deduplicated: logical_owner ran once (for msg-tip), off the owner loop, and outside store._lock.
        assert len(logical_calls) == 1, logical_calls
        assert logical_calls[0][1] != loop_tid
        assert logical_calls[0][2] is True, 'session_store._lock was held across SQLite logical_owner read'
    finally:
        await conn.close()
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_title_lookup_enforces_cross_profile_and_foreign_owner_without_cold_publish(tmp_path, monkeypatch):
    """Cross-profile and foreign actors are refused on the owner loop without mounting cold sessions."""
    authority, _store, _runner = await _make_authority(tmp_path, monkeypatch)
    owner_conn = _connect(authority, user_id='owner')
    foreign_conn = _connect(authority, user_id='stranger')
    try:
        sid = await _create_bot_chat(owner_conn, authority)
        authority.sessions.clear()  # cold session

        # Foreign principal on same profile: refused as not_found and never published.
        foreign_reply = await foreign_conn.dispatch({'id': 1, 'method': 'session.list', 'params': {'title': 'Bot Chat'}})
        assert foreign_reply['error']['message'] == 'not_found', foreign_reply
        assert sid not in authority.sessions

        # Cross-profile actor: refused as profile_mismatch and never published.
        cross_actor = SessionActor(
            owner_conn.actor.subject, '/other/profile', frozenset({'session:read'}), 'cross-transport',
        )
        cross_conn = SimpleNamespace(authority=authority, actor=cross_actor)
        from persistence.core.errors import AuthorityRefusal
        with pytest.raises(AuthorityRefusal, match='profile_mismatch'):
            await AuthorityConnection.list_sessions(cross_conn, None, {'title': 'Bot Chat'})
        assert sid not in authority.sessions

        # Deliberately archived Bot Chat stays hidden/empty and unmounted.
        db = authority.persistence
        raw_holder(db)._execute_write(
            lambda c: c.execute('UPDATE sessions SET archived = 1, auto_archived = 0 WHERE id = ?', (sid,)),
        )
        archived_reply = await owner_conn.dispatch({'id': 2, 'method': 'session.list', 'params': {'title': 'Bot Chat'}})
        assert archived_reply['result'] == {'sessions': [], 'scope': 'stored'}
        assert sid not in authority.sessions
    finally:
        await owner_conn.close()
        await foreign_conn.close()
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_title_lookup_revalidates_stale_local_and_handed_off_routes(tmp_path, monkeypatch):
    """A route mutation landing during off-loop preparation forces owner-loop revalidation and re-preparation."""
    authority, store, _runner = await _make_authority(tmp_path, monkeypatch)
    conn = _connect(authority)
    try:
        db = authority.persistence
        # 1. Local route hijacked by a non-lineage session with history mid-flight -> revalidation catches conflict.
        sid = await _create_bot_chat(conn, authority, request_id='stale-local', title='Bot Chat')
        route = authority.sessions[sid].route
        authority.sessions.clear()
        seed_session(db, 'other-live', 'cli', chat_id='other-live', user_id='owner')
        seed_messages(db, 'other-live', {'role': 'user', 'content': 'non-empty history'})

        from gateway import session_local_title
        orig_prepare = session_local_title._prepare_titled_lookup
        first_entered = threading.Event()
        first_release = threading.Event()
        calls = 0

        def staggered_prepare(auth, name, *, include_root=False):
            nonlocal calls
            calls += 1
            result = orig_prepare(auth, name, include_root=include_root)
            if calls == 1:
                first_entered.set()
                assert first_release.wait(2.0)
            return result

        monkeypatch.setattr(session_local_title, '_prepare_titled_lookup', staggered_prepare)

        async def mutate_local_route_when_paused():
            while not first_entered.is_set():
                await asyncio.sleep(0)
            with store._lock:
                store._entries[route].session_id = 'other-live'
            first_release.set()

        mutator = asyncio.create_task(mutate_local_route_when_paused())
        try:
            reply = await conn.dispatch({'id': 10, 'method': 'session.list', 'params': {'title': 'Bot Chat'}})
        finally:
            first_release.set()
            await mutator
        assert calls == 2, f'expected stale route re-preparation, got {calls} calls'
        assert reply['error']['message'] == 'admission_conflict', reply
        assert sid not in authority.sessions

        # 2. Handed-off messaging chat whose lane moves to /new mid-flight -> revalidation mounts it DETACHED.
        msg_route = 'agent:main:telegram:dm:888'
        origin = SessionSource(platform=Platform.TELEGRAM, chat_id='888', user_id='owner', chat_type='dm')
        seed_session(db, 'handoff-old', 'telegram', chat_id='888', user_id='owner', session_key=msg_route,
                     title='Moved Chat')
        raw_holder(db)._execute_write(
            lambda c: c.execute("UPDATE sessions SET created_source = 'gui' WHERE id = 'handoff-old'"),
        )
        seed_session(db, 'handoff-new', 'telegram', chat_id='888', user_id='owner', session_key=msg_route)
        now = datetime.now()
        with store._lock:
            store._loaded = True
            store._entries[msg_route] = SessionEntry(
                session_key=msg_route, session_id='handoff-old', created_at=now, updated_at=now,
                origin=origin, platform=Platform.TELEGRAM, chat_type='dm',
            )

        calls = 0
        first_entered.clear()
        first_release.clear()

        async def move_lane_when_paused():
            while not first_entered.is_set():
                await asyncio.sleep(0)
            with store._lock:
                store._entries[msg_route].session_id = 'handoff-new'
            first_release.set()

        mutator2 = asyncio.create_task(move_lane_when_paused())
        try:
            reply2 = await conn.dispatch({'id': 11, 'method': 'session.list', 'params': {'title': 'Moved Chat'}})
        finally:
            first_release.set()
            await mutator2
        assert calls == 2, f'expected stale handed-off route re-preparation, got {calls} calls'
        assert 'result' in reply2, reply2
        assert reply2['result']['sessions'][0]['session_id'] == 'handoff-old'
        assert authority.sessions['handoff-old'].detached is True
    finally:
        await conn.close()
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_sibling_create_resume_latest_and_roster_keep_reads_off_loop(tmp_path, monkeypatch):
    """Sibling lookup paths (create title=, resume title=, resume latest=) and profiles.list stay off-loop."""
    authority, _store, _runner = await _make_authority(tmp_path, monkeypatch)
    conn = _connect(authority)
    try:
        sid = await _create_bot_chat(conn, authority, request_id='sibling-bot', title='Bot Chat')
        cli_sid = await _create_bot_chat(
            conn, authority, request_id='latest-cli', title='CLI Work', hidden=False, source='cli',
        )
        seed_messages(authority.persistence, cli_sid, {'role': 'user', 'content': 'hi'})

        # 1. session.create with existing title runs lookup off-loop.
        entered, release = threading.Event(), threading.Event()
        orig_get = authority.persistence.sessions.get

        def blocking_get(session_id):
            if session_id == 'Bot Chat':
                entered.set()
                assert release.wait(2.0), 'session.create title= held the event loop'
            return orig_get(session_id)

        monkeypatch.setattr(authority.persistence.sessions, 'get', blocking_get)
        created, ticks = await _heartbeat_while_blocked(
            lambda: conn.dispatch({'id': 20, 'method': 'session.create', 'params': {'title': 'Bot Chat'}}),
            entered,
            release,
        )
        assert ticks >= 3
        assert created['result']['stored_session_id'] == sid

        # 2. session.resume with title= runs lookup off-loop.
        entered.clear()
        release.clear()
        resumed, ticks = await _heartbeat_while_blocked(
            lambda: conn.dispatch({'id': 21, 'method': 'session.resume', 'params': {'title': 'Bot Chat'}}),
            entered,
            release,
        )
        assert ticks >= 3
        assert resumed['result']['session_id'] == sid

        # 3. session.resume with latest='cli' runs search off-loop.
        monkeypatch.setattr(authority.persistence.sessions, 'get', orig_get)
        entered.clear()
        release.clear()
        orig_search = authority.persistence.sessions.search_sessions

        def blocking_search(*args, **kwargs):
            entered.set()
            assert release.wait(2.0), 'session.resume latest= held the event loop'
            return orig_search(*args, **kwargs)

        monkeypatch.setattr(authority.persistence.sessions, 'search_sessions', blocking_search)
        latest, ticks = await _heartbeat_while_blocked(
            lambda: conn.dispatch({'id': 22, 'method': 'session.resume', 'params': {'latest': 'cli'}}),
            entered,
            release,
        )
        assert ticks >= 3
        assert latest['result']['session_id'] == cli_sid

        # 4. profiles.list keeps profile_matches_home and served_profile_name off the owner loop.
        loop_tid = threading.get_ident()
        matcher_threads = []
        import hermes_cli.profiles as profiles_mod
        orig_matches = profiles_mod.profile_matches_home

        def tracked_matches(name, home=None):
            matcher_threads.append(threading.get_ident())
            return orig_matches(name, home)

        monkeypatch.setattr(profiles_mod, 'profile_matches_home', tracked_matches)
        # Dispatch profiles.list directly with explicit own profile so profile_matches_home runs.
        from gateway.session_group_controls import dispatch_group_control
        roster = await dispatch_group_control(conn, 'profiles.list', {'profile': 'default', 'include_sessions': False})
        assert roster['profiles']
        assert matcher_threads and all(tid != loop_tid for tid in matcher_threads)
    finally:
        await conn.close()
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_sibling_for_routes_cached_without_per_call_path_resolve(tmp_path, monkeypatch):
    """Warm host-scoped sibling routing uses hermes_home_key without per-request Path.resolve() syscalls."""
    from gateway.run_runtime import initialize_gateway_runtime
    from gateway.runtime_ownership import process_ownership
    from gateway.session_authorities import authority_for_profile_id, owner_scope
    from hermes_constants import reset_hermes_home_key_cache
    from tests.gateway.test_session_authorities_multiplex import _reserve_homes, _runner

    reset_hermes_home_key_cache()
    root, homes = _reserve_homes(tmp_path, monkeypatch, names=('alpha', 'beta'))
    for _, home in homes:
        (home / 'config.yaml').write_text('model:\n  default: fixture\nplatform_toolsets:\n  cli: []\n')
    process_ownership.reserve([home for _, home in homes])
    runner, conn = None, None
    try:
        runner = _runner(root, homes)
        await initialize_gateway_runtime(runner)
        ids = {name: str(home.resolve()) for name, home in homes}
        default_auth = authority_for_profile_id(runner, ids['default'])
        conn = _connect(default_auth, scope='host', operator=True)
        # Prime the cache with one lookup per profile.
        assert conn._sibling_for('default') is None
        beta_conn = conn._sibling_for('beta')
        assert beta_conn is not None and beta_conn.authority.profile_id == ids['beta']
        # Subsequent warm lookups must not invoke Path.resolve().
        resolves = []
        orig_resolve = Path.resolve

        def tracked_resolve(self, *args, **kwargs):
            resolves.append(str(self))
            return orig_resolve(self, *args, **kwargs)

        monkeypatch.setattr(Path, 'resolve', tracked_resolve)
        assert conn._sibling_for('default') is None
        assert conn._sibling_for('beta') is beta_conn
        assert conn._sibling_for('alpha').authority.profile_id == ids['alpha']
        assert resolves == [], f'warm _sibling_for still called Path.resolve(): {resolves}'
    finally:
        if conn is not None:
            with owner_scope(conn.authority):
                await conn.close()
        for auth in list(getattr(runner, 'session_authorities', []) or []):
            close_stores_under(auth.persistence.scope.profile_dir)
        for _, home in homes:
            process_ownership.release(Path(home))
        reset_hermes_home_key_cache()


@pytest.mark.asyncio
async def test_title_lookup_never_undoes_midflight_reset_or_leaks_cold_catchup_or_foreign_title(tmp_path, monkeypatch):
    """Covers reviewer-verified edge cases: mid-flight /new reset, foreign cold catch-up, Relay _restored_source lock
    safety, exact-ID root metadata isolation, and handed-off transport_profile revalidation."""
    authority, store, runner = await _make_authority(tmp_path, monkeypatch)
    owner_conn = _connect(authority, user_id='owner')
    stranger_conn = _connect(authority, user_id='stranger')
    try:
        db = authority.persistence
        # 1. Mid-flight /new reset between prepare_local_session and route snapshot must NOT revert route to parent.
        sid = await _create_bot_chat(owner_conn, authority, request_id='reset-race', title='Reset Chat')
        route = authority.sessions[sid].route
        authority.sessions.clear()

        from gateway import session_local_recovery
        orig_prepare_local = session_local_recovery.prepare_local_session
        injected_reset = False

        def prepare_then_commit_reset(auth, target_sid, **kwargs):
            nonlocal injected_reset
            result = orig_prepare_local(auth, target_sid, **kwargs)
            if not injected_reset and target_sid == sid:
                injected_reset = True
                # Simulate a committed /new: new empty child session + updated durable receipt + updated route.
                receipt = db.bindings.receipt(sid)
                new_entry = dict(receipt.entry, session_id='reset-child')
                db.bindings.reset_target(
                    epoch=authority.epoch, parent_session_id=sid, entry=new_entry,
                )
                with store._lock:
                    store._entries[route].session_id = 'reset-child'
            return result

        monkeypatch.setattr(session_local_recovery, 'prepare_local_session', prepare_then_commit_reset)
        replied = await owner_conn.dispatch({'id': 30, 'method': 'session.list', 'params': {'title': 'Reset Chat'}})
        assert 'result' in replied, replied
        assert injected_reset is True
        assert store._entries[route].session_id == 'reset-child', 'title lookup undid committed /new reset'
        monkeypatch.setattr(session_local_recovery, 'prepare_local_session', orig_prepare_local)

        # 2. Foreign reader hitting a cold session needing compression catch-up gets not_found without catch-up write.
        cu_sid = await _create_bot_chat(owner_conn, authority, request_id='cu-cold', title='CatchUp Chat')
        authority.sessions.clear()
        assert db.coordination.try_acquire_compression_lock(session_id=cu_sid, holder='fx')
        try:
            db.lineage.publish_compression_child(
                cu_sid, CompressionChild(session_id=SessionId('cu-tip'), source='gui'),
                [NewMessage.from_live({'role': 'user', 'content': 'compressed'})],
                compression_lock_holder='fx',
            )
        finally:
            db.coordination.release_compression_lock(session_id=cu_sid, holder='fx')

        adopt_calls = []
        from gateway import session_local_adoption
        orig_adopt = session_local_adoption.adopt_before_restore

        async def spy_adopt(auth, target_sid, **kwargs):
            adopt_calls.append(target_sid)
            return await orig_adopt(auth, target_sid, **kwargs)

        monkeypatch.setattr(session_local_adoption, 'adopt_before_restore', spy_adopt)
        foreign_cu = await stranger_conn.dispatch({'id': 31, 'method': 'session.list', 'params': {'title': 'CatchUp Chat'}})
        assert foreign_cu['error']['message'] == 'not_found', foreign_cu
        assert adopt_calls == [], 'foreign actor triggered cold compression catch-up write'

        # 3. Exact-ID lookup never leaks metadata from an unrelated session whose title equals that ID.
        a_sid = await _create_bot_chat(owner_conn, authority, request_id='id-a', title='Session A', hidden=False)
        await _create_bot_chat(owner_conn, authority, request_id='id-b', title=a_sid, hidden=False)
        exact = await owner_conn.dispatch({'id': 32, 'method': 'session.list', 'params': {'title': a_sid}})
        assert 'result' in exact, exact
        row = exact['result']['sessions'][0]
        assert row['session_id'] == a_sid
        assert row['id'] == a_sid
        assert row['root_title'] == 'Session A'

        # 4. Handed-off _restored_source runs off-loop and never holds session_store._lock, and transport_profile
        #    mutation mid-flight invalidates the route snapshot and forces re-preparation.
        ho_route = 'agent:main:telegram:dm:999'
        origin = SessionSource(platform=Platform.TELEGRAM, chat_id='999', user_id='owner', chat_type='dm')
        seed_session(db, 'relay-ho', 'telegram', chat_id='999', user_id='owner', session_key=ho_route,
                     title='Relay Handoff')
        raw_holder(db)._execute_write(
            lambda c: c.execute("UPDATE sessions SET created_source = 'gui' WHERE id = 'relay-ho'"),
        )
        now = datetime.now()
        with store._lock:
            store._loaded = True
            store._entries[ho_route] = SessionEntry(
                session_key=ho_route, session_id='relay-ho', created_at=now, updated_at=now,
                origin=origin, platform=Platform.TELEGRAM, chat_type='dm', transport_profile='bot-a',
            )

        loop_tid = threading.get_ident()
        restore_calls = []
        mutated_profile = False

        def spy_restored_source(entry):
            nonlocal mutated_profile
            acquired = store._lock.acquire(blocking=False)
            if acquired:
                store._lock.release()
            restore_calls.append((entry.transport_profile, threading.get_ident(), acquired))
            if not mutated_profile:
                mutated_profile = True
                # Swap transport_profile on the route mid-flight so the first snapshot must be rejected.
                with store._lock:
                    store._entries[ho_route] = SessionEntry(
                        session_key=ho_route, session_id='relay-ho', created_at=now, updated_at=now,
                        origin=origin, platform=Platform.TELEGRAM, chat_type='dm', transport_profile='bot-b',
                    )
            return entry.origin

        monkeypatch.setattr(runner, '_restored_source', spy_restored_source)
        ho_reply = await owner_conn.dispatch({'id': 33, 'method': 'session.list', 'params': {'title': 'Relay Handoff'}})
        assert 'result' in ho_reply, ho_reply
        assert len(restore_calls) == 2, f'expected transport_profile change to trigger re-prepare: {restore_calls}'
        assert [c[0] for c in restore_calls] == ['bot-a', 'bot-b']
        assert all(tid != loop_tid and unlocked for _, tid, unlocked in restore_calls)

        # 5. Real untracked compression (child NOT in receipt lineage): foreign gets not_found without
        #    writing, while legitimate owner adopts via 4-tuple owned_receipt() and resolves cleanly.
        ut_sid = await _create_bot_chat(owner_conn, authority, request_id='ut-cold', title='Untracked Chat')
        ut_receipt = db.bindings.receipt(ut_sid)
        ut_route = ut_receipt.route
        authority.sessions.clear()
        with store._lock:
            store._entries.pop(ut_route, None)
        seed_session(db, 'ut-child', 'local', chat_id=ut_sid, user_id=ut_receipt.principal_id,
                     session_key=ut_route, parent_session_id=ut_sid)
        db.sessions.end(ut_sid, 'compression')
        assert db.bindings.compression_adoptable(ut_receipt), 'fixture must create a genuine untracked compression'

        adopt_calls.clear()
        foreign_ut = await stranger_conn.dispatch({'id': 34, 'method': 'session.list', 'params': {'title': 'Untracked Chat'}})
        assert foreign_ut['error']['message'] == 'not_found', foreign_ut
        assert adopt_calls == [], 'foreign actor triggered untracked compression adoption'

        owner_ut = await owner_conn.dispatch({'id': 35, 'method': 'session.list', 'params': {'title': 'Untracked Chat'}})
        assert 'result' in owner_ut, owner_ut
        assert adopt_calls == [ut_sid]
        assert owner_ut['result']['sessions'][0]['session_id'] == ut_sid

        # 6. Stale cold title publication is fenced on durable delete/rename/archive/receipt-reset
        #    even when the cold route was absent (route_snapshot == None before and after).
        from gateway import session_local_title
        for case_idx, mutation in enumerate(('delete', 'rename', 'archive', 'receipt_reset'), start=1):
            title_name = 'Bot Chat' if mutation == 'archive' else f'Fenced Cold {case_idx}'
            fenced_sid = await _create_bot_chat(
                owner_conn, authority, request_id=f'fence-{case_idx}', title=title_name,
            )
            fenced_route = db.bindings.receipt(fenced_sid).route
            authority.sessions.clear()
            with store._lock:
                store._entries.pop(fenced_route, None)
            orig_prepare = session_local_title._prepare_titled_lookup
            prepare_calls = 0

            def prepare_then_mutate(auth, name, *, include_root=False):
                nonlocal prepare_calls
                res = orig_prepare(auth, name, include_root=include_root)
                if name == title_name:
                    prepare_calls += 1
                    if prepare_calls == 1:
                        if mutation == 'delete':
                            db.sessions.delete(fenced_sid, media_root=tmp_path)
                        elif mutation == 'rename':
                            db.sessions.set_title(fenced_sid, f'Renamed {case_idx}')
                        elif mutation == 'archive':
                            raw_holder(db)._execute_write(
                                lambda c: c.execute(
                                    'UPDATE sessions SET archived = 1, auto_archived = 0 WHERE id = ?',
                                    (fenced_sid,),
                                ),
                            )
                        else:
                            rec = db.bindings.receipt(fenced_sid)
                            db.bindings.reset_target(
                                epoch=authority.epoch, parent_session_id=fenced_sid,
                                entry=dict(rec.entry, session_id='cold-reset-child'),
                            )
                return res

            monkeypatch.setattr(session_local_title, '_prepare_titled_lookup', prepare_then_mutate)
            resp = await owner_conn.dispatch({'id': 40 + case_idx, 'method': 'session.list', 'params': {'title': title_name}})
            monkeypatch.setattr(session_local_title, '_prepare_titled_lookup', orig_prepare)
            assert prepare_calls == 2, f'{mutation} did not trip durable fence: prepare_calls={prepare_calls}'
            if mutation == 'receipt_reset':
                assert 'result' in resp and store._entries[fenced_route].session_id == 'cold-reset-child'
            else:
                assert resp.get('result', {}).get('sessions') == [], f'{mutation} republished stale session: {resp}'
                assert fenced_sid not in authority.sessions, f'{mutation} resurrected live session'
                assert fenced_route not in store._entries, f'{mutation} resurrected route entry'

        # 7. prepare_handed_off_mount deep-copies the route entry and origin so _restored_source
        #    mutations never leak onto shared session_store._entries[route].
        ho_route2 = 'agent:main:telegram:dm:1001'
        shared_origin = SessionSource(platform=Platform.TELEGRAM, chat_id='1001', user_id='owner', chat_type='dm')
        seed_session(db, 'relay-copy', 'telegram', chat_id='1001', user_id='owner', session_key=ho_route2,
                     title='Relay Copy')
        raw_holder(db)._execute_write(
            lambda c: c.execute("UPDATE sessions SET created_source = 'gui' WHERE id = 'relay-copy'"),
        )
        shared_entry = SessionEntry(
            session_key=ho_route2, session_id='relay-copy', created_at=now, updated_at=now,
            origin=shared_origin, platform=Platform.TELEGRAM, chat_type='dm', transport_profile='bot-x',
        )
        with store._lock:
            store._entries[ho_route2] = shared_entry

        def mutating_restored_source(entry):
            entry.origin.user_name = 'mutated-offloop'
            entry.session_id = 'mutated-id'
            return entry.origin

        monkeypatch.setattr(runner, '_restored_source', mutating_restored_source)
        from gateway.session_route_recovery import prepare_handed_off_mount
        prepared_ho = prepare_handed_off_mount(authority, 'relay-copy', resolve_source=True)
        assert prepared_ho is not None
        assert shared_entry.origin.user_name is None, 'shared store entry origin was mutated off-loop'
        assert shared_entry.session_id == 'relay-copy', 'shared store entry was mutated off-loop'
    finally:
        await owner_conn.close()
        await stranger_conn.close()
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_unadoptable_bot_chat_fallback_runs_off_loop_and_keeps_detached_check_on_loop(tmp_path, monkeypatch):
    """Upstream owner-only Bot Chat fallback runs SQLite checks off-loop while keeping authority.sessions on-loop."""
    import gateway.session_worker_reservation as reservation
    from gateway.session_authority import LiveSession
    from gateway.session_bot import async_unadoptable_bot_chat

    monkeypatch.setattr(reservation, 'owner_worker_subject', lambda: 'uid:1000')
    authority, store, _runner = await _make_authority(tmp_path, monkeypatch)
    owner_conn = _connect(
        authority,
        user_id='uid:1000',
        capabilities=('session:read', 'session:create', 'session:submit', 'session:control'),
    )
    stranger_conn = _connect(
        authority,
        user_id='uid:2000',
        capabilities=('session:read', 'session:create'),
    )
    try:
        db = authority.persistence
        loop_tid = threading.get_ident()
        profile_dir = str(store_location(db.scope).parent)

        # 1. Foreign-login Desktop Bot Chat: owner fallback runs off-loop while loop heartbeats advance,
        #    and still refuses not_found without displacing the row.
        seed_session(db, 'desktop_foreign', 'desktop', title='Bot Chat')
        raw_holder(db)._execute_write(
            lambda c: c.execute("UPDATE sessions SET user_id = 'github:alice' WHERE id = 'desktop_foreign'"),
        )
        orig_get_by_title = db.sessions.get_by_title
        entered, release = threading.Event(), threading.Event()
        fallback_threads = []

        def blocking_get_by_title(title):
            fallback_threads.append(threading.get_ident())
            entered.set()
            assert release.wait(2.0), 'unadoptable Bot Chat fallback held the gateway event loop'
            return orig_get_by_title(title)

        monkeypatch.setattr(db.sessions, 'get_by_title', blocking_get_by_title)

        # Non-owner fast-path refusal never invokes get_by_title.
        stranger_reply = await stranger_conn.dispatch(
            {'id': 50, 'method': 'session.list', 'params': {'title': 'Bot Chat', 'include_hidden': True}},
        )
        assert stranger_reply['error']['message'] == 'not_found', stranger_reply
        assert fallback_threads == []

        desktop_reply, ticks = await _heartbeat_while_blocked(
            lambda: owner_conn.dispatch(
                {'id': 51, 'method': 'session.list', 'params': {'title': 'Bot Chat', 'include_hidden': True}},
            ),
            entered,
            release,
        )
        assert ticks >= 3
        assert desktop_reply['error']['message'] == 'not_found', desktop_reply
        assert fallback_threads and all(tid != loop_tid for tid in fallback_threads)
        assert db.sessions.get_by_title is blocking_get_by_title
        monkeypatch.setattr(db.sessions, 'get_by_title', orig_get_by_title)
        assert db.sessions.get_by_title('Bot Chat').session_id == 'desktop_foreign'

        # 2. Unadoptable TUI Bot Chat: both session.list and session.create run fallback off-loop,
        #    and session.create displaces the holder and mints a bound local Bot Chat.
        db.sessions.delete('desktop_foreign', media_root=tmp_path)
        seed_session(db, 'unadoptable_tui', 'tui', title='Bot Chat')
        raw_holder(db)._execute_write(
            lambda c: c.execute("UPDATE sessions SET user_id = 'nous:acct' WHERE id = 'unadoptable_tui'"),
        )
        seed_messages(db, 'unadoptable_tui', {'role': 'user', 'content': 'earlier'})

        monkeypatch.setattr(db.sessions, 'get_by_title', blocking_get_by_title)
        for req_id, method, params in (
            (52, 'session.list', {'title': 'Bot Chat', 'include_hidden': True}),
            (53, 'session.create', {'title': 'Bot Chat', 'hidden': True, 'cwd': profile_dir}),
        ):
            fallback_threads.clear()
            entered.clear()
            release.clear()
            reply, ticks = await _heartbeat_while_blocked(
                lambda m=method, p=params, i=req_id: owner_conn.dispatch({'id': i, 'method': m, 'params': p}),
                entered,
                release,
            )
            assert ticks >= 3
            assert 'result' in reply, reply
            assert fallback_threads and all(tid != loop_tid for tid in fallback_threads)
            if method == 'session.list':
                assert reply['result'] == {'sessions': [], 'scope': 'stored'}
        monkeypatch.setattr(db.sessions, 'get_by_title', orig_get_by_title)
        new_row = db.sessions.get_by_title('Bot Chat')
        assert new_row is not None and new_row.session_id != 'unadoptable_tui'
        assert str(new_row.chat_id or '').startswith('local-')
        assert db.sessions.get('unadoptable_tui').title == 'Bot Chat (tui unadoptable_tui)'

        # 3. Handed-off Bot Chat with a mounted detached live session: SQLite runs off-loop while
        #    authority.sessions.get runs strictly on the owner loop thread.
        db.sessions.delete(new_row.session_id, media_root=tmp_path)
        ho_route = 'agent:main:telegram:dm:12345'
        origin = SessionSource(platform=Platform.TELEGRAM, chat_id='12345', user_id='uid:1000', chat_type='dm')
        seed_session(db, 'ho_bot', 'telegram', chat_id='12345', user_id='uid:1000', session_key=ho_route,
                     title='Bot Chat')
        raw_holder(db)._execute_write(
            lambda c: c.execute("UPDATE sessions SET created_source = 'gui' WHERE id = 'ho_bot'"),
        )
        from gateway.session_detached import detach
        live_detached = LiveSession(origin, ho_route)
        detach(authority, live_detached, 'ho_bot')

        sessions_read_threads = []

        class _TrackedSessions(dict):
            def get(self, key, default=None):
                sessions_read_threads.append((key, threading.get_ident()))
                return super().get(key, default)

        tracked_sessions = _TrackedSessions(authority.sessions)
        tracked_sessions['ho_bot'] = live_detached
        monkeypatch.setattr(authority, 'sessions', tracked_sessions)

        fallback_threads.clear()
        entered.clear()
        release.clear()
        monkeypatch.setattr(db.sessions, 'get_by_title', blocking_get_by_title)
        displaced, ticks = await _heartbeat_while_blocked(
            lambda: async_unadoptable_bot_chat(authority, owner_conn.actor, 'Bot Chat'),
            entered,
            release,
        )
        assert ticks >= 3
        assert displaced == 'ho_bot'
        assert fallback_threads and all(tid != loop_tid for tid in fallback_threads)
        assert ('ho_bot', loop_tid) in sessions_read_threads
        assert all(tid == loop_tid for _, tid in sessions_read_threads)
    finally:
        await owner_conn.close()
        await stranger_conn.close()
        close_stores_under(authority.persistence.scope.profile_dir)
