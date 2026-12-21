"""Title-keyed local session selection, resolved read-only by the authority.

``hermes chat --resume <title>`` / ``-c <title> [--create-if-missing]`` used to open
SessionDB in the client; the zero-writer client now sends the name and the owner
applies the classic CLI rule (``hermes_cli.main._resolve_session_by_name_or_id``).
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass

from persistence.core.errors import AuthorityRefusal

# Bounded re-preparation attempts when a route or store lock moves while the worker reads.
_MAX_PREPARE_ATTEMPTS = 4


@dataclass(frozen=True)
class _DurableFence:
    """Durable SQLite snapshot fencing stale off-loop title/target publication against concurrent
    delete, rename, archive, retirement, compression, or cold receipt changes (including when the
    cold route was absent from ``session_store._entries``)."""
    owner_id: str
    matched_sid: str
    tip_id: str
    owner_state: tuple | None
    matched_state: tuple | None = None
    tip_state: tuple | None = None
    receipt_state: tuple | None = None


@dataclass(frozen=True)
class _PreparedLocalTarget:
    kind: str  # 'missing' | 'corrupt' | 'retry' | 'catch_up' | 'refused' | 'unbound_local' | 'bound' | 'legacy'
    owner_id: str | None = None
    owner_row: object | None = None
    owner_subject: str | None = None
    prepared: tuple | None = None
    route_snapshot: tuple | None = None
    route_stray: bool = False
    refusal: AuthorityRefusal | None = None
    legacy_row: object | None = None
    fence: _DurableFence | None = None


@dataclass(frozen=True)
class _PreparedTitleLookup:
    kind: str  # 'handed_off' | 'local'
    root_row: object | None = None
    owner_id: str | None = None
    owner_row: object | None = None
    mount_plan: tuple | None = None
    route_snapshot: tuple | None = None
    other_conversation: bool = False
    restored_source: object | None = None
    local: _PreparedLocalTarget | None = None
    fence: _DurableFence | None = None


def _route_snapshot(store, route):
    from gateway.session_route_recovery import route_snapshot
    return route_snapshot(store, route)


def _row_fence_state(row) -> tuple | None:
    if row is None:
        return None
    return (
        getattr(row, 'runtime_revision', 0),
        getattr(row, 'title', None),
        bool(getattr(row, 'archived', False)),
        bool(getattr(row, 'auto_archived', False)),
        getattr(row, 'session_key', None),
    )


def _is_durably_retired(store, session_id: str) -> bool:
    runtime = getattr(store, 'runtime', None)
    retired_fn = getattr(runtime, 'retired_session', None)
    return bool(callable(retired_fn) and retired_fn(session_id))


def _get_session_meta(store, session_id: str):
    """Read scalar session metadata without flushing queued token counts or fetching prompt blobs."""
    getter = getattr(store.sessions, 'get_metadata', None)
    return getter(session_id) if callable(getter) else store.sessions.get(session_id)


def _build_durable_fence(
    store, *, owner_id: str, owner_row, matched_sid: str, matched_row, tip_id: str, tip_row,
    receipt_state: tuple | None = None,
) -> _DurableFence:
    if matched_row is None and matched_sid != owner_id:
        matched_row = tip_row if matched_sid == tip_id else _get_session_meta(store, matched_sid)
    return _DurableFence(
        owner_id=owner_id,
        matched_sid=matched_sid,
        tip_id=tip_id,
        owner_state=_row_fence_state(owner_row),
        matched_state=_row_fence_state(matched_row) if matched_sid != owner_id else None,
        tip_state=_row_fence_state(tip_row) if tip_id not in (owner_id, matched_sid) else None,
        receipt_state=receipt_state,
    )


def _durable_fence_matches(authority, fence: _DurableFence) -> bool:
    """Off-loop read-only check that durable session/receipt revision and retirement did not move
    between preparation and publication."""
    from gateway.session_persistence import authority_persistence
    store = authority_persistence(authority)
    if _is_durably_retired(store, fence.owner_id):
        return False
    cur_owner = _get_session_meta(store, fence.owner_id)
    if cur_owner is None or _row_fence_state(cur_owner) != fence.owner_state:
        return False
    if fence.matched_sid != fence.owner_id:
        if _is_durably_retired(store, fence.matched_sid):
            return False
        cur_matched = _get_session_meta(store, fence.matched_sid)
        if cur_matched is None or _row_fence_state(cur_matched) != fence.matched_state:
            return False
    if fence.tip_id not in (fence.owner_id, fence.matched_sid):
        if _is_durably_retired(store, fence.tip_id):
            return False
        cur_tip = _get_session_meta(store, fence.tip_id)
        if cur_tip is None or _row_fence_state(cur_tip) != fence.tip_state:
            return False
    if store.lineage.tip(fence.matched_sid) != fence.tip_id:
        return False
    if fence.receipt_state is not None:
        try:
            latest = store.bindings.receipt(fence.owner_id)
        except AuthorityRefusal:
            return False
        if (latest.current_target, tuple(latest.lineage), latest.route) != fence.receipt_state:
            return False
    return True


async def _verify_durable_fence(authority, owner_id: str | None, fence: _DurableFence | None) -> bool:
    """Verify durable fence off-loop and confirm owner-loop liveness/retirement did not change."""
    if fence is None or owner_id is None:
        return True
    from gateway.read_executor import read_to_thread
    live_before = authority.sessions.get(owner_id)
    retired_local_before = owner_id in getattr(authority, 'retired_local', ())
    retired_route_before = getattr(authority, 'retired_routes', {}).get(owner_id)
    if not await read_to_thread(_durable_fence_matches, authority, fence):
        return False
    if authority.sessions.get(owner_id) is not live_before:
        return False
    if (owner_id in getattr(authority, 'retired_local', ())) != retired_local_before:
        return False
    if getattr(authority, 'retired_routes', {}).get(owner_id) != retired_route_before:
        return False
    return True


def _validated_receipt_subject(receipt, source) -> str | None:
    if source is not None and isinstance(getattr(source, 'user_id', None), str) and source.user_id:
        return source.user_id
    principal = receipt.get('principal_id') if isinstance(receipt, dict) else None
    return principal if isinstance(principal, str) and principal else None


def _receipt_owner_subject(authority, owner_id) -> str | None:
    """Validated principal of *owner_id*'s stored receipt so cold catch-up/refusal paths enforce
    owner isolation before writing or surfacing diagnostics."""
    from gateway.session_local_recovery import owned_receipt
    try:
        receipt, source, _route, _entry = owned_receipt(authority, owner_id)
    except (AuthorityRefusal, KeyError, TypeError, ValueError, AttributeError):
        return None
    return _validated_receipt_subject(receipt, source)


def _adoptable_untracked_compression(authority, store, owner_id: str, sid: str) -> tuple[bool, str | None]:
    """Read-only check for whether *sid* is an adoptable untracked compression continuation of
    *owner_id*'s validated receipt, returning ``(True, validated_principal)`` when adoptable."""
    from gateway.session_local_adoption import _binding
    from gateway.session_local_recovery import owned_receipt
    try:
        receipt, source, _route, _entry = owned_receipt(authority, owner_id)
        binding = _binding(receipt)
        if not store.bindings.compression_adoptable(binding):
            return False, None
        judged = store.bindings.restorable(binding)
    except (AuthorityRefusal, KeyError, TypeError, ValueError, AttributeError):
        return False, None
    if sid not in judged.lineage:
        return False, None
    return True, _validated_receipt_subject(receipt, source)


def _prepare_local_target(
    authority, sid, *, tip_row=None, resolve_tip=False, matched_sid=None, matched_row=None,
) -> _PreparedLocalTarget:
    """Off-loop read-only preparation for ``resolve_local_target``.

    Never mutates ``authority.sessions`` or adapters, and never holds ``session_store._lock`` across SQLite I/O.
    """
    from gateway.session_local_recovery import (
        _CatchUpPending, _stray_route_target, prepare_local_session,
    )
    from gateway.session_persistence import authority_persistence
    store = authority_persistence(authority)
    orig_sid = matched_sid if matched_sid is not None else sid
    if resolve_tip:
        sid = store.lineage.tip(sid)
        tip_row = None
    row = tip_row if tip_row is not None else _get_session_meta(store, sid)
    if row is None or _is_durably_retired(store, sid):
        return _PreparedLocalTarget(kind='missing')
    marks = store.bindings.binding_marks(row.chat_id or sid, lineage_of=sid if row.chat_id else None)
    bound = marks.policy or marks.legacy
    if bound and row.chat_id and marks.lineage_owner != row.chat_id:
        adoptable, subject = _adoptable_untracked_compression(authority, store, row.chat_id, sid)
        owner_row = row if row.chat_id == sid else _get_session_meta(store, row.chat_id)
        if adoptable:
            return _PreparedLocalTarget(
                kind='catch_up', owner_id=row.chat_id, owner_row=owner_row, owner_subject=subject,
            )
        return _PreparedLocalTarget(
            kind='refused', owner_id=row.chat_id, owner_row=owner_row,
            owner_subject=_receipt_owner_subject(authority, row.chat_id),
            refusal=AuthorityRefusal('storage_unavailable'),
        )
    if bound or str(row.chat_id or '').startswith('local-'):
        owner_id = row.chat_id
        if _is_durably_retired(store, owner_id):
            return _PreparedLocalTarget(kind='missing')
        owner_row = row if owner_id == sid else _get_session_meta(store, owner_id)
        if not bound:
            fence = _build_durable_fence(
                store, owner_id=owner_id, owner_row=owner_row,
                matched_sid=orig_sid, matched_row=matched_row, tip_id=sid, tip_row=row,
            ) if owner_row is not None else None
            return _PreparedLocalTarget(kind='unbound_local', owner_id=owner_id, owner_row=owner_row, fence=fence)
        try:
            item = prepare_local_session(authority, owner_id, catch_up=False)
        except _CatchUpPending:
            return _PreparedLocalTarget(
                kind='catch_up', owner_id=owner_id, owner_row=owner_row,
                owner_subject=_receipt_owner_subject(authority, owner_id),
            )
        except AuthorityRefusal as exc:
            return _PreparedLocalTarget(
                kind='refused', owner_id=owner_id, owner_row=owner_row,
                owner_subject=_receipt_owner_subject(authority, owner_id), refusal=exc,
            )
        receipt, _, route, entry, _ = item
        session_store = authority.runner.session_store
        entry_locked = getattr(session_store, '_entry_locked', None)
        if not callable(entry_locked) and not getattr(session_store, '_loaded', True):
            session_store._ensure_loaded()
        with session_store._lock:
            if callable(entry_locked):
                entry_locked(route)
            snapshot = _route_snapshot(session_store, route)
        lineage = tuple(receipt.get('lineage', [owner_id]))
        stray = False
        if snapshot is not None and snapshot[0] != entry.session_id:
            # Close the /new race: if the durable receipt advanced between prepare_local_session
            # and our route snapshot, a newly reset empty child would sit outside the old receipt's
            # lineage and look like a stray. Re-read the receipt outside _lock and retry if it moved.
            try:
                latest = store.bindings.receipt(owner_id)
            except AuthorityRefusal:
                return _PreparedLocalTarget(kind='retry', owner_id=owner_id)
            if (latest.current_target != entry.session_id
                    or tuple(latest.lineage) != lineage):
                return _PreparedLocalTarget(kind='retry', owner_id=owner_id)
            if snapshot[0] not in lineage:
                stray = _stray_route_target(authority, receipt, snapshot[0])
        fence = _build_durable_fence(
            store, owner_id=owner_id, owner_row=owner_row,
            matched_sid=orig_sid, matched_row=matched_row, tip_id=sid, tip_row=row,
            receipt_state=(entry.session_id, lineage, route),
        ) if owner_row is not None else None
        return _PreparedLocalTarget(
            kind='bound', owner_id=owner_id, owner_row=owner_row,
            prepared=item, route_snapshot=snapshot, route_stray=stray, fence=fence,
        )
    # Unbound rows still fall back to legacy adoption; load the full flushed record ONLY on
    # this cold adoption branch so model_config, billing_provider and billing_base_url are
    # preserved into durable policy. Hot bound-session switches stay on get_metadata above.
    full_row = store.sessions.get(row.session_id)
    if full_row is None or _is_durably_retired(store, full_row.session_id):
        return _PreparedLocalTarget(kind='missing')
    fence = _build_durable_fence(
        store, owner_id=full_row.session_id, owner_row=full_row,
        matched_sid=orig_sid, matched_row=matched_row, tip_id=sid, tip_row=full_row,
    )
    return _PreparedLocalTarget(kind='legacy', owner_id=full_row.session_id, owner_row=full_row, legacy_row=full_row, fence=fence)


def _resolve_root_row(store, *, direct, sid, tip_row, owner_id, owner_row):
    """Root record for ``session.list title=`` from the already-authorized lineage only."""
    if direct is not None:
        return owner_row if owner_row is not None else direct
    root_id = sid
    if root_id == owner_id and owner_row is not None:
        return owner_row
    if tip_row is not None and root_id == tip_row.session_id:
        return tip_row
    return _get_session_meta(store, root_id) if root_id else owner_row


def _prepare_titled_lookup(authority, name, *, include_root=False) -> _PreparedTitleLookup | None:
    """Off-loop read-only preparation for title-based session lookup."""
    from gateway.session_persistence import authority_persistence
    store = authority_persistence(authority)
    direct = _get_session_meta(store, name)
    sid = direct.session_id if direct is not None else store.sessions.resolve_by_title(name)
    if not sid or _is_durably_retired(store, sid):
        return None
    tip_id = store.lineage.tip(sid)
    tip_row = direct if (direct is not None and tip_id == direct.session_id) else _get_session_meta(store, tip_id)
    if tip_row is None or _is_durably_retired(store, tip_id):
        return None
    from gateway.session_route_recovery import prepare_handed_off_mount
    handed = prepare_handed_off_mount(authority, tip_row.session_id, tip_row=tip_row, resolve_source=True)
    if handed is not None:
        owner_id, owner_row, plan, route_snapshot, other_conv, restored_source = handed
        if owner_row is None or _is_durably_retired(store, owner_id):
            return None
        root_row = _resolve_root_row(
            store, direct=direct, sid=sid, tip_row=tip_row, owner_id=owner_id, owner_row=owner_row,
        ) if include_root else None
        fence = _build_durable_fence(
            store, owner_id=owner_id, owner_row=owner_row,
            matched_sid=sid, matched_row=direct, tip_id=tip_id, tip_row=tip_row,
        )
        return _PreparedTitleLookup(
            kind='handed_off', root_row=root_row, owner_id=owner_id, owner_row=owner_row,
            mount_plan=plan, route_snapshot=route_snapshot, other_conversation=other_conv,
            restored_source=restored_source, fence=fence,
        )
    local = _prepare_local_target(
        authority, tip_row.session_id, tip_row=tip_row, matched_sid=sid, matched_row=direct,
    )
    root_row = _resolve_root_row(
        store, direct=direct, sid=sid, tip_row=tip_row, owner_id=local.owner_id, owner_row=local.owner_row,
    ) if include_root and local.owner_id else None
    return _PreparedTitleLookup(kind='local', root_row=root_row, local=local)


def _check_owner_loop_read(authority, actor):
    from gateway.session_authorities import require_serving
    require_serving(authority)
    if actor.profile_id != authority.profile_id:
        raise AuthorityRefusal('profile_mismatch')
    if 'session:read' not in actor.capabilities:
        raise AuthorityRefusal('permission_denied')


def _publish_handed_off(authority, actor, prepared: _PreparedTitleLookup):
    """Owner-loop revalidation, mount publication and authorization. Returns None to retry."""
    from gateway.session_contract import SessionRef
    from gateway.session_route_recovery import publish_routed_session
    _check_owner_loop_read(authority, actor)
    plan, owner_id = prepared.mount_plan, prepared.owner_id
    if plan is None or owner_id is None:
        raise AuthorityRefusal('storage_unavailable')
    route = plan[0]
    session_store = authority.runner.session_store
    if not session_store._lock.acquire(blocking=False):
        return None
    try:
        if _route_snapshot(session_store, route) != prepared.route_snapshot:
            return None
        ref = SessionRef(authority.profile_id, owner_id)
        if owner_id not in authority.sessions:
            ref = publish_routed_session(
                authority, owner_id, plan,
                other_conversation=prepared.other_conversation,
                source=prepared.restored_source,
            )
    finally:
        session_store._lock.release()
    authority.authorize(actor, ref, 'session:read')
    return ref


def _publish_bound_local(authority, actor, local: _PreparedLocalTarget):
    """Owner-loop revalidation, publication and authorization for a bound local session. Returns None to retry."""
    from gateway.owner_identity import same_owner
    from gateway.session_contract import SessionRef
    from gateway.session_history_mount import is_history_mount
    from gateway.session_local import LocalSessionAdapter
    from gateway.session_local_recovery import _route_already_restored, local_adapter, publish_local_session
    _check_owner_loop_read(authority, actor)
    prepared, owner_id = local.prepared, local.owner_id
    if prepared is None or owner_id is None:
        raise AuthorityRefusal('storage_unavailable')
    receipt, source, route, entry, policy = prepared
    ref = SessionRef(authority.profile_id, owner_id)
    live = authority.sessions.get(owner_id)
    cold_or_history = live is None or is_history_mount(live)
    if cold_or_history:
        if not same_owner(source.user_id, actor.subject) and 'session:operator' not in actor.capabilities:
            raise AuthorityRefusal('permission_denied')
    else:
        authority.authorize(actor, ref, 'session:read')
    session_store = authority.runner.session_store
    lineage = receipt.get('lineage', [owner_id])
    if not cold_or_history and live is not None and _route_already_restored(session_store, route, entry.session_id, lineage):
        # Warm read-only fast path: validate in-memory invariants without ever entering a route write.
        adapter = local_adapter(authority)
        if not isinstance(adapter, LocalSessionAdapter) or adapter.authority is not authority:
            raise AuthorityRefusal('runtime_draining')
        if not adapter.authorize_source(live.source) or live.source.to_dict() != source.to_dict():
            raise AuthorityRefusal('storage_unavailable')
        if _route_snapshot(session_store, route) != local.route_snapshot:
            return None
        if adapter.policies.get(source.chat_id) == policy:
            return ref
        # Policy differs from receipt on an already-restored live route: let publish_local_session
        # repair the missed publication (or raise LocalPolicyPending if a refresh/move is active)
        # without passing route_proof as a stale startup off-loop snapshot.
        return publish_local_session(authority, owner_id, prepared)
    if not session_store._lock.acquire(blocking=False):
        return None
    try:
        if _route_snapshot(session_store, route) != local.route_snapshot:
            return None
        publish_local_session(authority, owner_id, prepared,
                              route_proof=(local.route_snapshot, local.route_stray))
    finally:
        session_store._lock.release()
    if cold_or_history:
        authority.authorize(actor, ref, 'session:read')
    return ref


def _check_cold_or_live_owner(authority, actor, owner_id: str, owner_subject: str | None, *, require_known_subject: bool):
    """Verify read ownership on the owner loop before cold catch-up writes or diagnostic refusals."""
    from gateway.owner_identity import same_owner
    from gateway.session_contract import SessionRef
    _check_owner_loop_read(authority, actor)
    if owner_id in authority.sessions:
        authority.authorize(actor, SessionRef(authority.profile_id, owner_id), 'session:read')
        return
    if owner_subject is not None:
        if not same_owner(owner_subject, actor.subject) and 'session:operator' not in actor.capabilities:
            raise AuthorityRefusal('permission_denied')
    elif require_known_subject and 'session:operator' not in actor.capabilities:
        raise AuthorityRefusal('storage_unavailable')


async def _finalize_local_target(authority, actor, local: _PreparedLocalTarget, *, catch_up_tried: set[str]):
    """Owner-loop step for a prepared local target. Returns ``(ref, owner_row)`` or ``None`` to retry."""
    from gateway.session_contract import SessionRef
    if local.kind == 'retry':
        return None
    if local.kind == 'missing':
        raise AuthorityRefusal('not_found')
    if local.kind == 'corrupt':
        raise AuthorityRefusal('storage_unavailable')
    owner_id = local.owner_id
    if owner_id is None:
        raise AuthorityRefusal('storage_unavailable')
    if local.kind == 'unbound_local':
        if not await _verify_durable_fence(authority, owner_id, local.fence):
            return None
        ref = SessionRef(authority.profile_id, owner_id)
        authority.authorize(actor, ref, 'session:read')
        return ref, local.owner_row
    if local.kind == 'catch_up':
        _check_cold_or_live_owner(authority, actor, owner_id, local.owner_subject, require_known_subject=True)
        if owner_id in catch_up_tried:
            raise AuthorityRefusal('storage_unavailable')
        catch_up_tried.add(owner_id)
        from gateway.session_local_adoption import adopt_before_restore
        await adopt_before_restore(authority, owner_id)
        return None
    if local.kind == 'refused':
        _check_cold_or_live_owner(authority, actor, owner_id, local.owner_subject, require_known_subject=False)
        raise local.refusal if local.refusal is not None else AuthorityRefusal('storage_unavailable')
    if local.kind == 'legacy':
        if not await _verify_durable_fence(authority, owner_id, local.fence):
            return None
        from gateway.session_local_migration import async_adopt_legacy_session
        sid = await async_adopt_legacy_session(authority, actor, local.legacy_row)
        return await _finish_adopted_local(authority, actor, sid, catch_up_tried=catch_up_tried)
    if not await _verify_durable_fence(authority, owner_id, local.fence):
        return None
    ref = _publish_bound_local(authority, actor, local)
    return None if ref is None else (ref, local.owner_row)


async def _finish_adopted_local(authority, actor, sid: str, *, catch_up_tried: set[str]):
    from gateway.read_executor import read_to_thread
    for _ in range(_MAX_PREPARE_ATTEMPTS):
        adopted = await read_to_thread(_prepare_local_target, authority, sid)
        if adopted.kind == 'legacy':
            raise AuthorityRefusal('storage_unavailable')
        done = await _finalize_local_target(authority, actor, adopted, catch_up_tried=catch_up_tried)
        if done is not None:
            return done
        await asyncio.sleep(0)
    raise AuthorityRefusal('storage_unavailable', detail='session route kept changing during adoption')


async def async_resolve_titled_session(authority, actor, name, *, missing_ok=False, with_rows=False):
    """Async twin of :func:`resolve_titled_session`: storage and lineage reads run off the owner loop
    on the dedicated read executor, while authority/route publication, live-session checks and final
    authorization stay on the owner loop."""
    if not isinstance(name, str) or not name.strip():
        raise AuthorityRefusal('invalid_params')
    from gateway.read_executor import read_to_thread
    catch_up_tried: set[str] = set()
    for _ in range(_MAX_PREPARE_ATTEMPTS):
        prepared = await read_to_thread(_prepare_titled_lookup, authority, name, include_root=with_rows)
        if prepared is None:
            if missing_ok:
                return None
            raise AuthorityRefusal('not_found')
        try:
            if prepared.kind == 'handed_off':
                if not await _verify_durable_fence(authority, prepared.owner_id, prepared.fence):
                    await asyncio.sleep(0)
                    continue
                ref = _publish_handed_off(authority, actor, prepared)
                if ref is not None:
                    return (ref, prepared.owner_row, prepared.root_row) if with_rows else ref
            elif prepared.local is not None:
                done = await _finalize_local_target(authority, actor, prepared.local, catch_up_tried=catch_up_tried)
                if done is not None:
                    ref, owner_row = done
                    return (ref, owner_row, prepared.root_row) if with_rows else ref
        except AuthorityRefusal as exc:
            if exc.reason == 'permission_denied':
                raise AuthorityRefusal('not_found') from None
            raise
        await asyncio.sleep(0)
    raise AuthorityRefusal('storage_unavailable', detail='session route kept changing during title lookup')


def _search_latest_scope(authority, family, workspace_key):
    from agent.session_source import CLI_FAMILY_SOURCES
    from gateway.session_persistence import authority_persistence
    from persistence.conversation.sessions import SessionWindow
    families = {'cli': sorted(CLI_FAMILY_SOURCES), 'tui': ['tui']}
    store = authority_persistence(authority)
    sources = [*families[family], 'local']
    return [row.session.session_id for row in store.sessions.search_sessions(
        sources=sources, local_created_sources=[family], window=SessionWindow(limit=50),
        workspace_key=workspace_key, skip_launch_stubs=True,
    )]


async def async_resolve_latest_session(authority, actor, family, workspace=None):
    """Async twin of :func:`resolve_latest_session` with lazy workspace-first off-loop lookup."""
    if family not in ('cli', 'tui') or (workspace is not None and (not isinstance(workspace, str) or not workspace)):
        raise AuthorityRefusal('invalid_params')
    from gateway.read_executor import read_to_thread
    seen: set[str] = set()
    for scope in ([workspace] if workspace else []) + [None]:
        candidates = await read_to_thread(_search_latest_scope, authority, family, scope)
        for sid in candidates:
            if sid in seen:
                continue
            seen.add(sid)
            catch_up_tried: set[str] = set()
            for _ in range(_MAX_PREPARE_ATTEMPTS):
                local = await read_to_thread(_prepare_local_target, authority, sid, resolve_tip=True)
                try:
                    done = await _finalize_local_target(authority, actor, local, catch_up_tried=catch_up_tried)
                except AuthorityRefusal as exc:
                    if exc.reason in {'permission_denied', 'not_found', 'profile_mismatch'}:
                        break
                    raise
                if done is not None:
                    return done[0]
                await asyncio.sleep(0)
            else:
                raise AuthorityRefusal('storage_unavailable', detail='session route kept changing during latest lookup')
    raise AuthorityRefusal('not_found')


async def resolve_settled_title(authority, actor, name, *, missing_ok=False, with_rows=False):
    """A by-title open can discover its logical owner only during resolution. If that
    owner's policy is being published, wait and resolve afresh: the name may have moved."""
    from gateway.session_local_recovery import LocalPolicyPending
    from gateway.session_policy_refresh import refresh_settled
    try:
        return await async_resolve_titled_session(
            authority, actor, name, missing_ok=missing_ok, with_rows=with_rows)
    except LocalPolicyPending as exc:
        live = authority.sessions[exc.session_id]
        await refresh_settled(authority, exc.session_id)
        async with live.mutation_lock:
            pass  # join a workspace move without holding its lock during resolution
    return await async_resolve_titled_session(
        authority, actor, name, missing_ok=missing_ok, with_rows=with_rows)


def resolve_titled_session(authority, actor, name, *, missing_ok=False):
    """Exact session id first, then title (latest ``"<title> #N"`` continuation wins over
    the bare title), projected forward to the compression tip. Only a local session the
    actor may read is returned, or one a messaging lane took over from a local surface
    (``handed_off_ref``); a foreign or other non-local match is ``not_found`` so another
    principal's titles are never confirmed."""
    if not isinstance(name, str) or not name.strip():
        raise AuthorityRefusal('invalid_params')
    from gateway.session_persistence import authority_persistence
    store = authority_persistence(authority)
    row = store.sessions.get(name)
    # Title-as-identity (not a literal id): skip deliberately archived rows so a
    # retired hidden Bot Chat is not treated as still occupying the name (#139779).
    # Recoverable auto-archives stay resolvable for unarchive_recoverable_session.
    sid = row.session_id if row else store.sessions.resolve_by_title(name)
    tip = store.sessions.get(store.lineage.tip(sid)) if sid else None
    if tip is None:
        if missing_ok:
            return None
        raise AuthorityRefusal('not_found')
    from gateway.session_route_recovery import handed_off_ref
    moved = handed_off_ref(authority, tip.session_id, tip_row=tip)
    try:
        if moved is not None:
            authority.authorize(actor, moved, 'session:read')
            return moved
        from gateway.session_local_migration import resolve_local_target
        ref = resolve_local_target(authority, actor, tip.session_id)
    except AuthorityRefusal as exc:
        if exc.reason == 'permission_denied':
            raise AuthorityRefusal('not_found') from None
        raise
    return ref


def resolve_latest_session(authority, actor, family, workspace=None):
    """The most recently active session of a surface family (``cli`` = classic CLI incl. its finite
    one-shot runs, ``tui``), scoped to ``workspace`` (git root / cwd) first and then global: the
    classic ``hermes -c`` / ``--resume latest`` rule (``hermes_cli.main._resolve_last_session``),
    applied by the owner so the client opens no database. Only a local session the actor may read
    counts; another principal's sessions are skipped, never confirmed."""
    from agent.session_source import CLI_FAMILY_SOURCES
    families = {'cli': sorted(CLI_FAMILY_SOURCES), 'tui': ['tui']}
    if family not in families or (workspace is not None and (not isinstance(workspace, str) or not workspace)):
        raise AuthorityRefusal('invalid_params')
    from gateway.session_local_migration import resolve_local_target
    from gateway.session_persistence import authority_persistence
    from persistence.conversation.sessions import SessionWindow
    store = authority_persistence(authority)
    # The owner's own rows are stored ``local``, with the family in ``created_source``.
    sources = [*families[family], 'local']
    for scope in ([workspace] if workspace else []) + [None]:
        # A launch stub (the CLI crashed or a resume failed before the first turn) is the newest row
        # and carries the surface from its insert. It has no messages and no admission, so it is never
        # "latest"; a session whose first prompt is admitted but not yet written still is.
        for row in store.sessions.search_sessions(sources=sources, local_created_sources=[family], window=SessionWindow(limit=50),
                                                  workspace_key=scope, skip_launch_stubs=True):
            tip = store.lineage.tip(row.session.session_id)
            try:
                return resolve_local_target(authority, actor, tip)
            except AuthorityRefusal as exc:
                if exc.reason not in {'permission_denied', 'not_found', 'profile_mismatch'}:
                    raise
    raise AuthorityRefusal('not_found')


def validate_title(title):
    from persistence.conversation.sessions import sanitize_title
    try:
        cleaned = sanitize_title(title) if isinstance(title, str) else None
    except ValueError:
        cleaned = None
    if cleaned is None:
        raise AuthorityRefusal('invalid_params')
    return cleaned


def title_new_session(authority, ref, title):
    """User-provenance title on a just-created local session (auto-titling never overwrites it).
    A concurrent creator that won the unique title is a conflict, not a silent orphan."""
    from gateway.session_persistence import authority_persistence
    try:
        authority_persistence(authority).sessions.set_title(ref.session_id, title)
    except ValueError:
        raise AuthorityRefusal('admission_conflict') from None
