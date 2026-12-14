import pytest
from tests.contracts.authority.test_subagent_ledger_contract import _dispatch, seed, S, T0


@pytest.mark.parametrize('stop', [False, True])
def test_late_result_and_duplicate_share_one_first_commit(backend, scope_a, stop):
    coord = backend.open(scope_a).coordination
    _dispatch(coord, 'u-test', parent='p-test', origin_session='route-test')
    seed(coord, 'sa-test', S.RUNNING, now=T0, unit_id='u-test')
    if stop:
        coord.supersede_subagents_for_session(note='test stop', session_key='route-test')
    def finish(decision, text, when):
        payload={'type':'async_delegation', 'status':'completed', 'results':[{'summary':text,'auto_resume':True}]}
        return coord.record_delegation_completion(delegation_id='u-test', state='completed',
                    completed_at=when,event=payload,result=payload,delivery=decision)
    assert finish('delivered','first',T0+2) == ('dropped' if stop else 'delivered')
    first=coord.get_delegation(delegation_id='u-test')
    assert first.result['results'][0]['summary'] == 'first'
    if stop:
        assert 'auto_resume' not in first.result['results'][0]
    assert finish('pending','duplicate',T0+3) is None
    assert coord.get_delegation(delegation_id='u-test') == first
    assert not coord.claim_delivery(delegation_id='u-test',claim_id='cannot-reopen')


def test_worker_completion_preserves_a_prior_stop(backend, scope_a):
    from tests.contracts.workers.test_worker_delegations_contract import DELEGATION, SESSION, LedgerWorker, seed_delegations
    worker = LedgerWorker(backend, scope_a, seed_delegations(backend, scope_a))
    worker.dispatch()
    coord = worker.store.coordination
    seed(coord, 'sa-worker', S.RUNNING, now=T0, unit_id=DELEGATION)
    coord.supersede_subagents_for_session(note='test stop',parent_session_id=SESSION)
    assert worker.row().delivery_state == 'dropped'
    worker.complete(result={'summary':'kept','auto_resume':True})
    row = worker.row()
    assert row.state == 'completed' and row.delivery_state == 'dropped'
    assert row.result == {'summary':'kept'}
    assert worker.pending_event() is None