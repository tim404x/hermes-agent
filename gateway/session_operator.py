"""Private provenance for already-authorized operator input.

Operator access is profile-local, not account linking or a change of authorship.
It never claims unowned legacy history: that still requires the native migration
path. Only SessionAuthority.submit writes this envelope after authorization;
public submission parameters cannot supply it.
"""
from functools import partial

from gateway.owner_identity import host_owner_subject, same_owner
from persistence.core.errors import AuthorityRefusal

# Fields ``SessionAuthority.submit`` commits for a local session's input; producers commit their own envelope.
LOCAL_INPUT_FIELDS = frozenset({'text', 'attachments_v1', 'finite', 'unattended', 'hermes_launched', 'surface_v1', 'display_v1',
                                'cli_turn_v1', 'kanban_card_v1'})


def require_private_owner(actor):
    if 'session:operator' not in actor.capabilities or actor.subject != host_owner_subject():
        raise AuthorityRefusal('permission_denied')


async def private_slack_view(authority, actor, ref, source):
    """Open an owner-only LOCAL companion, never rebind the native Slack route.

    The ordinary local creation receipt is idempotent per profile, principal and Slack
    session. No Slack-provided content is copied into the local system prompt, and no
    operator content is persisted on the Slack lane, even during compaction or a crash.
    """
    from gateway.session_local import stage_client_session, commit_local_session
    from gateway.session_local_recovery import restore_local_session
    from gateway.session_persistence import authority_persistence
    from gateway.session_policy import policy_for_source
    from gateway.session_runtime_workers import tracked_write
    require_private_owner(actor)
    authority.authorize(actor, ref, 'session:submit')
    origin = {'session_id': ref.session_id, 'chat_id': str(source.chat_id),
              'thread_id': str(source.thread_id or '')}
    params = {'request_id': 'private-slack-view:' + ref.session_id, 'source': 'gui'}
    staged = await stage_client_session(authority, actor, params)
    if isinstance(staged, dict):
        staged['policy']['private_slack_origin'] = origin
        await tracked_write(authority, partial(commit_local_session, authority_persistence(authority),
                                               epoch=authority.epoch, receipt=staged))
        staged = restore_local_session(authority, staged['session_id'])
    # Never adopt a different session that happened to use the same creation key.
    private = authority.sessions[staged.session_id].source
    policy = policy_for_source(authority.runner, private)
    if private.user_id != actor.subject or getattr(policy, 'private_slack_origin', None) != origin:
        raise AuthorityRefusal('admission_conflict')
    return staged


def is_viewer_input(row):
    """A row a session viewer submitted through ``session.submit`` (a client's own prompt), not a producer
    admission: ``local_automation_v1`` (plugin injection, delegation completions, process and watch notices,
    /loop, heartbeat), a hosted-room task (``hosted:`` request id) or any other envelope."""
    return (not str(row['request_id']).startswith('hosted:')
            and {'text'} <= set(row['payload']) <= LOCAL_INPUT_FIELDS | {'local_operator_v1'})


def check_local_input(authority, ref, row, *, source=None):
    payload = row['payload']
    allowed = set(LOCAL_INPUT_FIELDS)
    if 'local_operator_v1' in payload:
        allowed.add('local_operator_v1')
        if payload['local_operator_v1'] != {
                'profile_id': authority.profile_id, 'session_id': ref.session_id,
                'principal_id': row['principal_id']}:
            raise AuthorityRefusal('permission_denied')
    else:
        source = source or authority.sessions[ref.session_id].source
        if not same_owner(source.user_id, row['principal_id']):  # the rule submit() stamped by
            raise AuthorityRefusal('permission_denied')
    if not {'text'} <= set(payload) <= allowed:
        raise AuthorityRefusal('permission_denied')
