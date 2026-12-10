"""Trusted cron producer and owner execution of the existing scheduler contract.

Public callers name a persisted job, never supply agent policy or arbitrary jobs.
The ordinary admission ledger owns execution; the scheduler owns final delivery.
"""
import asyncio
from contextvars import ContextVar
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import threading
import time

from gateway.session_contract import SessionActor, SessionRef
from gateway.session_persistence import authority_persistence
from persistence.authority.bindings import cron_request_id
from persistence.authority.vocabulary import CRON_PRINCIPAL_ID
from persistence.core.errors import AuthorityRefusal

_execution: ContextVar[tuple | None] = ContextVar('cron_owner_execution', default=None)
_owners = {}

# How long a finished cron turn holds a restart-when-idle wait for its firer to read the terminal
# receipt. The firer polls ``status`` at most every 2 s; a firer that never comes back (crashed
# worker) stops holding after this, and receipt recovery settles its run after the restart.
CRON_TAIL_GRACE_S = 60.0
# After the owner answers a terminal ``status``/``recover``, the reply still has to leave on the
# firer's connection: keep holding this long so a restart can't close the socket under it.
CRON_TAIL_ACK_LINGER_S = 3.0


def _unobserved(authority):
    """``admission_id -> (monotonic deadline, job_id, session_id)`` for cron turns this owner
    executed whose firer has not yet received the terminal receipt."""
    unobserved = getattr(authority, '_cron_unobserved', None)
    if unobserved is None:
        unobserved = authority._cron_unobserved = {}
    return unobserved


def _note_terminal_read(authority, admission_id):
    """The firer is being answered with the outcome: release its hold once the reply has left."""
    unobserved = _unobserved(authority)
    held = unobserved.get(admission_id)
    if held is not None:
        unobserved[admission_id] = (min(held[0], time.monotonic() + CRON_TAIL_ACK_LINGER_S),) + held[1:]


def unobserved_cron_units(runner):
    """One restart-wait unit per cron turn that finished here but whose firer has not received the
    result yet (a restart-safe worker polls ``cron.status`` over the gateway connection).

    The turn itself holds the wait while it executes (an executing session); the scheduler's
    in-flight key of a scoped worker does not (``get_restart_wait_cron_counts``: the worker outlives
    the gateway). Between the turn ending and the worker's next poll neither held it, so a deferred
    restart stopped the gateway in that gap: the worker lost its connection before it saw the
    receipt, gave up as ``unknown``, paused the job and sent a false failure notice (morning brief,
    24 Nov 2026). Bounded by ``CRON_TAIL_GRACE_S`` per turn."""
    from gateway.session_authorities import all_authorities
    now = time.monotonic()
    units = []
    for authority in all_authorities(runner):
        unobserved = getattr(authority, '_cron_unobserved', None) or {}
        for admission_id, (deadline, job_id, session_id) in list(unobserved.items()):
            if now >= deadline:
                unobserved.pop(admission_id, None)
                continue
            units.append({'kind': 'cron_tail', 'job_id': job_id, 'session': session_id,
                          'id': admission_id, 'pid': os.getpid()})
    return units


def bind_owner(authority):
    home = authority_persistence(authority).scope.profile_dir
    _owners[home] = (os.getpid(), authority, asyncio.get_running_loop())


def unbind_owner(authority):
    home = authority_persistence(authority).scope.profile_dir
    bound = _owners.get(home)
    if bound is not None and bound[1] is authority:
        del _owners[home]


def owner_for_home(home):
    bound = _owners.get(Path(home).resolve())
    if bound is not None and bound[0] == os.getpid() and not bound[2].is_closed():
        return bound[1:]
    return None


async def _admit_local_delivery(authority, chat_id, text, metadata) -> str | None:
    from gateway.config import Platform
    from gateway.session_authorities import owner_scope
    from gateway.session_automation import admit_route_wake
    from gateway.session_local_recovery import local_adapter_map, restore_local_session
    from gateway.session_persistence import authority_persistence
    from gateway.session_route_recovery import mountable, restore_routed_session
    with owner_scope(authority):
        live = authority.sessions.get(chat_id)
        if live is None:  # a job may name a segment its chat was compressed past: the owner takes it
            chat_id = authority_persistence(authority).bindings.lineage_owner(chat_id)
            live = authority.sessions.get(chat_id)
        if live is None and mountable(authority, chat_id):
            # A messaging conversation a reminder set from the app names (gateway/session_detached.py),
            # not mounted (a restart): it mounts off the chat, or on it when the chat names it again.
            restore_routed_session(authority, chat_id)
        elif live is None or live.source is None or live.source.platform == Platform.LOCAL:
            restore_local_session(authority, chat_id)  # a chat closed before this fire, as for completions
        source = authority.sessions[chat_id].source
        # Off the chat its app viewers take it (as a note); back on the chat (its /resume) it is that
        # conversation's own turn there.
        adapter = (local_adapter_map(authority)[Platform.LOCAL] if source.platform == Platform.LOCAL
                   else authority.runner._adapter_for_source(source))
        admitted = await admit_route_wake(authority.runner, adapter, source, text, 'cron', metadata)
        return None if admitted else f"local chat {chat_id}: delivery refused: the chat has no committed route"


def deliver_to_local_chat(home, chat_id, text, *, diagnostic=False):
    """Admit a cron result into local chat *chat_id*'s FIFO; at the head it is written into the chat's
    history as a note, never a turn (``session_completion_notes``). A local chat has no push transport
    (``LocalSessionAdapter.send`` only acknowledges a turn's own output), so only the owner in this
    process can deliver. Called off the owner loop; None once admitted, else the error."""
    owner = owner_for_home(home)
    if owner is None:
        return f"local chat {chat_id}: no gateway in this process owns its session"
    authority, loop = owner
    metadata = {'notification_category': 'diagnostic'} if diagnostic else {}
    from gateway.session_local_recovery import LocalSessionGone
    try:
        return asyncio.run_coroutine_threadsafe(
            _admit_local_delivery(authority, chat_id, text, metadata), loop).result(timeout=60)
    except LocalSessionGone:
        return f"local chat {chat_id}: destination no longer exists. Update the cron job's delivery target."
    except (AuthorityRefusal, KeyError, TimeoutError) as exc:  # unknown chat, refused admission, stalled owner
        return f"local chat {chat_id}: delivery not confirmed: {exc!r}"


def current_execution():
    return _execution.get()


def bind_execution(authority, session_id, job_id, execution_id):
    """Bind this context's cron admission ``(authority, session_id, job_id, execution_id)``, the
    layout ``current_execution()`` readers index; returns the ``ContextVar`` reset token."""
    return _execution.set((authority, session_id, job_id, execution_id))


def _actor(authority, actor):
    if actor is None:
        return SessionActor(CRON_PRINCIPAL_ID, authority.profile_id,
                         frozenset({'session:create', 'session:submit', 'session:read', 'session:control'}), 'cron-ticker')
    if actor.profile_id != authority.profile_id:
        raise AuthorityRefusal('profile_mismatch')
    if not {'session:create', 'session:submit', 'session:control'} <= actor.capabilities:
        raise AuthorityRefusal('permission_denied')
    # Cron fires belong to the profile scheduler, not the transport that observes
    # them. The same execution ID from ticker and CLI must dedupe together.
    return SessionActor(CRON_PRINCIPAL_ID, authority.profile_id, actor.capabilities, actor.transport_id)


def _create(authority, actor, params):
    from cron.jobs import get_job
    from persistence.authority.bindings import local_session_id
    from gateway.session_local_recovery import restore_local_session
    from gateway.session_policy import build_policy, bind_launch_key
    from gateway.run import _load_gateway_config
    from cron.scheduler import _load_cron_job_config
    from gateway.config import Platform
    from gateway.session import SessionSource, SessionEntry
    from gateway.session_lifecycle import _now

    if set(params) != {'job_id', 'request_id', 'extra_prompt'}:
        raise AuthorityRefusal('invalid_params')
    jid, request_id, extra = params['job_id'], params['request_id'], params['extra_prompt']
    if (not isinstance(jid, str) or not jid or not isinstance(request_id, str)
            or not request_id or len(request_id) > 256 or (extra is not None and not isinstance(extra, str))):
        raise AuthorityRefusal('invalid_params')
    execution_id, request_id = request_id, cron_request_id(jid, request_id)
    sid = local_session_id(authority.profile_id, actor.subject, request_id)
    if authority_persistence(authority).sessions.get(sid) is not None:
        return restore_local_session(authority, sid), request_id
    if ':' in execution_id:
        # Fresh admissions only: ``cron:<job>:<execution>`` then splits at its one ``:`` after the
        # job. Ledger ids are hex, so only a hand-made id has one; an identity admitted before this
        # guard keeps its exact retry above, and run history files it by its stored policy.
        raise AuthorityRefusal('invalid_params')
    job = get_job(jid)
    if job is None or job.get('no_agent'):
        raise AuthorityRefusal('not_found')
    config = _load_gateway_config()
    private = {}
    launch = {'source': 'cli', 'request_id': request_id, 'toolsets': []}
    if job.get('workdir'):
        launch['cwd'] = job['workdir']
    policy = build_policy(launch, config, private_secrets=private)
    policy = replace(policy, source='cron', platform='cron', model=_load_cron_job_config(job, jid, job.get('name') or jid).model,
                     request_json=json.dumps({'cron_job': job, 'extra_prompt': extra, 'request_id': request_id}))
    policy = bind_launch_key(authority, sid, policy, None, config_secrets=private)
    from gateway.session_local_recovery import local_source
    source = local_source(authority, sid, actor.subject)
    route = authority.runner.session_store._generate_session_key(source)
    now = _now()
    entry = SessionEntry(route, sid, now, now, origin=source, platform=Platform.LOCAL)
    # The staged creation receipt: ``operation('submit')`` commits it off the owner loop.
    return {'profile_id': authority.profile_id, 'principal_id': actor.subject, 'request_id': request_id,
            'session_id': sid, 'route': route, 'entry': entry.to_dict(), 'policy': asdict(policy)}, request_id


# What a message typed into a scheduled job's session settles with (see ``execute``); its text is
# ``gateway.errors.cron_session_read_only``, rendered in the owning profile's language.
CRON_SESSION_READ_ONLY_SURFACE = {'layer': 'gateway', 'code': 'cron_session_read_only', 'retryable': False}

# Run-side verdicts run_job stamps on the job dict for the firing scheduler's bookkeeping tail
# (cron/quota_hold.py parks past a closed usage window; cron/unreachable_retry.py re-runs a
# never-reached model or a turn the locked store stopped before any tool ran). They cross the
# authority boundary inside the cron result.
RUN_JOB_FLAGS = ('_model_unreachable', '_session_storage_busy', '_quota_hold_seconds')


async def operation(authority, name, params, actor=None):
    actor = _actor(authority, actor)
    from gateway.session_authorities import require_serving
    require_serving(authority)  # released ownership: nothing here is ours to touch
    # Only new work is fenced by a drain. ``recover``/``status``/``cancel`` observe or stop work
    # already admitted, which the drain is waiting for: refusing them makes the firer give up
    # (CronExecutionUnknown pauses the job) on every restart that overlaps a cron run.
    if name == 'recover':
        from persistence.authority.bindings import local_session_id
        if (set(params) != {'job_id', 'request_id', 'extra_prompt'}
                or any(not isinstance(params[k], str) or not params[k] for k in ('job_id', 'request_id'))
                or (params['extra_prompt'] is not None and not isinstance(params['extra_prompt'], str))):
            raise AuthorityRefusal('invalid_params')
        request_id = cron_request_id(params['job_id'], params['request_id'])
        sid = local_session_id(authority.profile_id, actor.subject, request_id)
        rows = await asyncio.to_thread(authority_persistence(authority).admissions.list, session_id=sid, pending_only=False)
        from gateway.owner_identity import same_owner
        row = next((r for r in rows if r.request_id == request_id and same_owner(r.principal_id, actor.subject)), None)
        if row is None:
            # ``consumes_prepared``: this owner reads gate output a firer forwards on the admission
            # journal (cron/scheduler_pregate.py) AND sees that firer's journal: it echoes the
            # nonce the firer just wrote beside it, so a remote owner (or a stale marker) never matches.
            from cron.scheduler_authority import journal_path
            try:
                nonce = journal_path(params['job_id'], params['request_id']).with_suffix('.pregate').read_text(encoding='utf-8-sig')
            except OSError:
                nonce = ''
            if nonce:
                return {'status': 'missing', 'result': None, 'consumes_prepared': nonce}
            return {'status': 'missing', 'result': None}
        state = await operation(authority, 'status', {'session_id': sid, 'admission_id': row.admission_id}, actor)
        from gateway.session_local_recovery import restore_local_session
        restore_local_session(authority, sid)
        try:
            from gateway.config import Platform
            from gateway.session_local_recovery import local_adapter_map
            policy = local_adapter_map(authority)[Platform.LOCAL].policies[sid]
            frozen = json.loads(policy.request_json)
            if frozen['extra_prompt'] != params['extra_prompt']:
                raise AuthorityRefusal('admission_conflict')
            state['job'] = frozen['cron_job']
            # The receipt a firer whose submit answer was lost polls, exactly as if it had arrived.
            state.update(session_id=sid, admission_id=row.admission_id)
            return state
        finally:
            if state.get('status') == 'terminal':
                from gateway.session_retirement import retire_idle_cron
                retire_idle_cron(authority, sid, authority.sessions.get(sid))
    if name == 'submit':
        authority._require_admission_open()
        from gateway.session_authorities import owner_scope
        # The job id, jobs file and gateway config belong to the OWNING profile.
        with owner_scope(authority):
            ref, request_id = _create(authority, actor, params)
        from functools import partial
        from gateway.session_runtime_workers import tracked_write
        created_fresh = isinstance(ref, dict)
        if created_fresh:
            # The creation commit waits on the writer off the owner loop, like session.create (N50).
            from gateway.session_local import commit_local_session
            from gateway.session_local_recovery import restore_local_session
            await tracked_write(authority, partial(
                commit_local_session, authority_persistence(authority), epoch=authority.epoch, receipt=ref))
            ref = restore_local_session(authority, ref['session_id'])
        from gateway.session_authority import admission_row
        store = authority_persistence(authority)

        def admit():
            from gateway.session_queued_controls import read_launch_source
            read_launch_source(authority, ref.session_id)
            return admission_row(store.admissions.admit(
                epoch=authority.epoch, principal_id=actor.subject, session_id=ref.session_id, request_id=request_id,
                payload={'text': params['extra_prompt'] or ''}, gate=authority.gate_refusal())[0])

        try:
            receipt = await tracked_write(
                authority, admit, then=partial(authority._admitted, ref, None), ordered=True,
                after=partial(authority._schedule_admitted, ref))
        except AuthorityRefusal:
            if created_fresh:
                await asyncio.to_thread(_end_unadmitted_cron_session, store, ref.session_id)
            from gateway.session_retirement import retire_idle_cron
            retire_idle_cron(authority, ref.session_id, authority.sessions.get(ref.session_id))
            raise
        except BaseException:
            from gateway.session_retirement import retire_idle_cron
            retire_idle_cron(authority, ref.session_id, authority.sessions.get(ref.session_id))
            raise
        return {'session_id': ref.session_id, 'admission_id': receipt.admission_id}
    if set(params) != {'session_id', 'admission_id'} or name not in {'status', 'cancel'}:
        raise AuthorityRefusal('invalid_params')
    ref = SessionRef(authority.profile_id, params['session_id'])
    authority.authorize(actor, ref, 'session:submit')
    # The firer polls this every <= 2 s per running job: one worker hop reads the row (and a terminal
    # row's saved result), so slow storage delays the poll, never the owner loop.
    row, saved = await asyncio.to_thread(_read_admission, authority_persistence(authority), params['admission_id'],
                                         name == 'status')
    from gateway.owner_identity import same_owner
    if row is None or row['target_session_id'] != ref.session_id or not same_owner(row['principal_id'], actor.subject):
        raise AuthorityRefusal('permission_denied')
    if name == 'cancel':
        if row['status'] == 'queued':
            row = await authority.cancel_or_claimed(actor, ref, row['admission_id']) or {'status': 'terminal'}
        if row['status'] == 'started':
            # The claim commits before execute() registers its event; latching the
            # cancellation on the admission here means that window cannot lose it.
            _cancellations(authority).setdefault(row['admission_id'], threading.Event()).set()
        return {'ok': True}
    result, flags = None, {}
    if row['status'] == 'terminal':
        # The firer is answered with the outcome: its turn stops holding a restart once it has left.
        _note_terminal_read(authority, row['admission_id'])
        from gateway.session_retirement import retire_idle_cron
        retire_idle_cron(authority, ref.session_id, authority.sessions.get(ref.session_id))
        result = saved['result'].get('cron_result') if saved else None
        flags = (saved['result'].get('cron_job_flags') or {}) if saved else {}
        if result is None:
            result = [False, '', '', row.get('outcome') or 'unknown_execution']
    from cron.scheduler_liveness import owner_progress
    return {'status': row['status'], 'result': result, 'job_flags': flags,
            'progress_at': owner_progress.get(row['request_id'].rsplit(':', 1)[-1])}


def _read_admission(store, admission_id, with_result):
    """``(row, saved result)`` of a cron admission, read in a worker thread; the result only for a
    terminal row a ``status`` poll asked about (``cancel`` never reads it)."""
    from gateway.session_authority import admission_row
    row = admission_row(store.admissions.get(admission_id=admission_id))
    if not with_result or row is None or row['status'] != 'terminal':
        return row, None
    from gateway.session_results import admission_result
    return row, admission_result(store, admission_id)


def _cancellations(authority):
    cancellations = getattr(authority, '_cron_cancellations', None)
    if cancellations is None:
        cancellations = authority._cron_cancellations = {}
    return cancellations


async def rpc(connection, name, params):
    return await operation(connection.authority, name, params, connection.actor)


def scheduler_execution_id(job_id, request_id):
    """The scheduler's execution id this admission carries: ``_create`` admits under
    ``cron:<job>:<request_id>`` and the ticker's ``request_id`` IS its ``cron/executions`` row id."""
    return request_id.removeprefix(cron_request_id(job_id, ''))


def _run_identified(run_job, job, execution_id, **kwargs):
    """``run_job`` inside this fire's cron identity (``ctx.current_cron_execution()``).

    The scheduler binds it in the FIRING thread, but the owner executes on its own loop, whose
    context never saw that binding; re-bind it here from the same ledger row, in the profile scope
    the caller entered (so the row and the profile name are this profile's)."""
    from cron.execution_identity import enter_cron_execution, exit_cron_execution
    from cron.executions import get_execution
    token = enter_cron_execution(job, execution_id, get_execution(execution_id) or {})
    try:
        return run_job(job, execution_id=execution_id, **kwargs)
    finally:
        exit_cron_execution(token)


def _local_cron_policy(authority, source):
    """The chat's frozen cron policy from the LOCAL adapter map, or None.

    Read-only on the owner loop: never mutates ``runner._profile_adapters`` and never resolves a
    transport through ``runner._adapter_for_source`` (execution owns transport resolution and
    missing-policy reporting)."""
    from gateway.config import Platform
    if source is None or source.platform != Platform.LOCAL:
        return None
    chat_id = getattr(source, 'chat_id', None)
    if chat_id is None:
        return None
    runner = authority.runner
    registry = getattr(runner, 'session_authorities', None)
    name = registry.profile_name(authority) if registry is not None else None
    adapters = ((getattr(runner, '_profile_adapters', None) or {}).get(name) if name is not None
                else getattr(runner, 'adapters', None))
    adapter = (adapters or {}).get(Platform.LOCAL)
    policy = getattr(adapter, 'policies', {}).get(chat_id)
    return policy if policy is not None and policy.source == 'cron' else None


def refuses_input(authority, ref, row, policy=None):
    """Whether *row* is input a scheduled job's session refuses read-only: anything but that session's
    own frozen fire. With no *policy* given, the session's current one decides; a session that is not
    (or no longer, once an Inbox item is continued) a scheduled job's refuses nothing here."""
    source = getattr(authority.sessions.get(ref.session_id), 'source', None)
    if policy is None:
        policy = _local_cron_policy(authority, source)
        if policy is None:
            return False
    data = json.loads(policy.request_json)
    return (row['payload'] != {'text': data['extra_prompt'] or ''}
            or row['request_id'] != data['request_id']
            or source is None
            or row['principal_id'] != source.user_id)


def _end_unadmitted_cron_session(store, session_id):
    """End a freshly committed cron session whose first admission was definitely refused,
    so the row does not remain open (``ended_at=NULL``) and permanently block cold demotion."""
    from persistence.core.errors import STORE_FAILURES
    from persistence.core.identity import SessionId
    try:
        if not store.admissions.list(session_id=session_id, pending_only=False):
            store.sessions.end(SessionId(session_id), reason='cron_suppressed')
    except (*STORE_FAILURES, OSError):
        pass


def _sync_cron_lineage_target(authority, owner_session_id, route):
    """Repoint a hot local cron route to its rotated compression tip if ``run_job`` compressed."""
    import logging
    from gateway.session_cold_routes import compression_ancestor_chain
    from gateway.session_persistence import StorageIOUnderMemoryLock
    session_store = getattr(getattr(authority, 'runner', None), 'session_store', None)
    repoint = getattr(session_store, 'repoint_local_lineage_target', None)
    if not route or not callable(repoint):
        return
    try:
        owner_store = authority_persistence(authority)
        status = owner_store.bindings.local_binding_status(owner_session_id, route=route)
        if status.kind == 'valid' and status.target_id and str(status.target_id) != owner_session_id:
            tip = str(status.target_id)
            comp_ancestors = compression_ancestor_chain(owner_store, tip, status.lineage or ())
            if comp_ancestors:
                repoint(route, owner_session_id, tip, lineage=comp_ancestors)
    except StorageIOUnderMemoryLock:
        raise
    except Exception as exc:
        logging.getLogger(__name__).warning(
            'gateway.session_cron: failed to sync compressed lineage target for %s: %s',
            route, exc,
        )


async def execute(authority, ref, row, policy):
    from cron.scheduler import run_job
    from gateway.run import _profile_runtime_scope
    data = json.loads(policy.request_json)
    if refuses_input(authority, ref, row, policy):
        # A cron session only runs its own frozen fire; anything else typed into it fails with a
        # descriptor the viewer can render (and offer a new chat for), never a generic failure.
        from agent.i18n import t
        text = t('gateway.errors.cron_session_read_only')
        authority.pending_results[row['admission_id']] = {'result': {
            'final_response': '', 'messages': [], 'failed': True, 'completed': False,
            'error': text, 'error_surface': dict(CRON_SESSION_READ_ONLY_SURFACE)},
            'usage': {}}
        return text
    cancellations = _cancellations(authority)
    cancel = cancellations.setdefault(row['admission_id'], threading.Event())
    execution_id = scheduler_execution_id(data['cron_job']['id'], row['request_id'])
    # The frozen snapshot predates the fire's ledger row; the run's progress stamps need its id.
    job = dict(data['cron_job'], execution_id=execution_id)
    live = authority.sessions.get(ref.session_id)
    route = live.route if live is not None else None
    token = bind_execution(authority, ref.session_id, job['id'], execution_id)
    try:
        from cron.cancellation import CancelRequest, _CombinedCancelEvent

        from agent.runtime_scope import bind_turn, claim_fence

        def _run_and_sync():
            try:
                return _run_identified(run_job, job, execution_id,
                                       extra_prompt=data['extra_prompt'], cancel_event=stop)
            finally:
                _sync_cron_lineage_target(authority, ref.session_id, route)

        with (_profile_runtime_scope(authority_persistence(authority).scope.profile_dir),
              bind_turn(ref.session_id, row['admission_id'], claim_fence(row))):
            # The forwarded ``cron.cancel`` carries no reason, so the operator's marker is read here
            # first: a stopped agent run reports "cancelled on request", not a lost fire claim.
            stop = _CombinedCancelEvent(CancelRequest(execution_id), cancel)
            result = await asyncio.to_thread(_run_and_sync)
        # run_job stamps run-side verdicts on ITS job copy (quota hold, unreachable model); the
        # firing scheduler's bookkeeping reads them off its own dict, so they ride the result.
        flags = {key: job[key] for key in RUN_JOB_FLAGS if key in job}
        if flags.get('_quota_hold_seconds'):
            # The window is relative to the failure: a firer or recovery that reads this receipt
            # later holds only what is left of it (cron.quota_hold.age_hold_flag).
            from cron.quota_hold import HOLD_FROM_KEY
            from hermes_time import now as _hermes_now
            flags[HOLD_FROM_KEY] = _hermes_now().isoformat()
        authority.pending_results[row['admission_id']] = {
            'result': {'final_response': result[2], 'cron_result': list(result), 'cron_job_flags': flags,
                       'failed': not result[0], 'completed': result[0]}, 'usage': {}}
        if not result[0]:
            raise RuntimeError(result[3] or 'cron execution failed')
        return result[2]
    finally:
        from cron.scheduler_liveness import owner_progress
        owner_progress.pop(execution_id, None)
        _execution.reset(token)
        cancellations.pop(row['admission_id'], None)
        # Hold a restart until the firer reads this turn's receipt (bounded): see unobserved_cron_units.
        _unobserved(authority)[row['admission_id']] = (time.monotonic() + CRON_TAIL_GRACE_S, job['id'], ref.session_id)
