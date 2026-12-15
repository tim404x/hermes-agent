"""Desktop's message reactions (``message.react``) on the owner's transcript.

The sidecar handler looked the session up in its own table, which never holds an authority
session, and the ``message.*`` namespace never falls back to it, so every reaction was rolled back
as "Could not react". The write is the same ``SessionDB.set_message_reaction`` (Tapback semantics,
rows of the session's visible resume lineage only), on the conversation's current physical session.
"""
from functools import partial

from gateway.session_busy_controls import authorize
from persistence.core.errors import AuthorityRefusal

_FIELDS = frozenset({'session_id', 'profile', 'row_id', 'newest_role', 'emoji', 'author'})


def _parse(params):
    row_id, newest_role, emoji = params.get('row_id'), params.get('newest_role'), params.get('emoji')
    author = params.get('author') or 'user'
    if (set(params) - _FIELDS or (row_id is not None and type(row_id) is not int)
            or (row_id is None and newest_role not in {'user', 'assistant'})
            or (emoji is not None and (not isinstance(emoji, str) or not emoji.strip()))
            or author not in {'user', 'agent'}):
        raise AuthorityRefusal('invalid_params')
    return row_id, newest_role, emoji.strip() if emoji else None, author


def _write(authority, ref, live, requested, row_id, newest_role, emoji, author):
    from gateway.session_local_recovery import stored_transcript_target
    from gateway.session_persistence import authority_persistence
    store = authority_persistence(authority)
    # Use the same physical tip as attach, not a messaging lane's logical root. A local
    # receipt can also span resets: a stale physical id must not follow one into another chat.
    target = stored_transcript_target(authority, ref, live)
    if requested not in (ref.session_id, target) and requested not in store.lineage.resume_lineage_ids(target):
        return row_id, None
    return write_reaction(store, target, row_id, newest_role, emoji, author)


def write_reaction(store, target, row_id, newest_role, emoji, author):
    """Apply one tapback to the profile's visible transcript, for both Desktop transports."""
    if row_id is None:
        row_id = store.messages.latest_row_id(target, role=newest_role)
        if row_id is None:
            return None, None
    reactions = store.messages.set_reaction(target, row_id, emoji, author=author)
    if reactions is None:
        # SQLite already accepts visible ancestors. A stale target or a segment-only writer
        # can still miss. Row ownership alone is not permission: both segments must belong
        # to the same verified display lineage, never a fork, reset, or unrelated session.
        from persistence.core.conventions import RowVisibility
        state = store.messages.message_storage_state(row_id)
        if state is None or state.session_id == target or state.visibility == RowVisibility.REWOUND:
            return row_id, None
        lineage = store.lineage.resume_lineage_ids(store.lineage.tip(target))
        if target not in lineage or state.session_id not in lineage or not store.sessions.owns_session(state.session_id):
            return row_id, None
        reactions = store.messages.set_reaction(state.session_id, row_id, emoji, author=author)
        if reactions is None:
            return row_id, None
    return row_id, [{'emoji': r.emoji, 'author': r.author, 'at': r.at, **({'seen': True} if r.seen else {})}
                    for r in reactions]


async def react(connection, ref, params):
    row_id, newest_role, emoji, author = _parse(params)
    authority = connection.authority
    requested = ref.session_id
    if not isinstance(requested, str) or not requested:
        raise AuthorityRefusal('not_found')
    if requested not in authority.sessions:
        # The picker can name a stored segment before resume. Authorize on its owner:
        # authorize() itself restores cold routes and enforces read-only mounts.
        from gateway.session_authorities import admission_owner
        from gateway.session_contract import SessionRef
        from gateway.session_persistence import authority_persistence
        owner = await authority_persistence(authority).aio.call(admission_owner, authority, requested)
        ref = SessionRef(ref.profile_id, owner)
    authorize(connection, ref, params, 'session:submit')
    from gateway.session_runtime_workers import tracked_write
    row_id, reactions = await tracked_write(authority, partial(
        _write, authority, ref, authority.sessions[ref.session_id], requested, row_id, newest_role, emoji, author))
    if reactions is None:
        raise AuthorityRefusal('not_found')
    return {'row_id': row_id, 'reactions': reactions}
