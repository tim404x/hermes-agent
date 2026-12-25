import json
from unittest.mock import patch
import pytest
from agent.vault_backends.base import UnlockRequired
from agent.vault_backends.onepassword import OnePasswordLoginBackend


def test_bound_card():
    vault, uid = 'a'*26, 'b'*26
    origin = 'https://payments.google.com'
    binding = dict(item_id=uid, vault_id=vault, title='Test', origin=origin)
    row = dict(id=uid, title='Test', category='CREDIT_CARD', vault=dict(id=vault), additional_information='private')
    backend = OnePasswordLoginBackend({'payment_binding': binding})
    def external(*args):
        if 'Login' in args:
            return '[]'
        assert '--cache=false' in args
        if 'get' in args:
            assert args[args.index('--vault')+1] == vault
        else:
            assert '--vault' not in args
        if 'list' in args:
            return json.dumps([row])
        assert args[2] == uid
        return json.dumps(dict(row, fields=[dict(id=k,value=v) for k,v in [('ccnum','test-number'),('cvv','test-code'),('expiry','203111')]]))
    with patch.object(backend,'is_unlocked',return_value=True), patch.object(backend,'_run',side_effect=external) as cli:
        meta, = backend.list_items()
        assert meta.kind == 'payment' and meta.allowed_origins == (origin,)
        assert 'private' not in repr(meta) and cli.call_count == 2
        with pytest.raises(RuntimeError):
            backend.resolve_password(meta.id)
        assert backend.resolve_otp(meta.id) is None
        assert backend.resolve_secret(meta.id) == dict(card_number='test-number',cvc='test-code',exp_month='11',exp_year='2031')
        with pytest.raises(RuntimeError):
            backend.resolve_secret(meta.id)
        for key, val in [('title','Other'),('category','LOGIN'),('vault',{'id':'c'*26})]:
            with patch.dict(row,{key:val}):
                assert not backend.list_items()
        for value in ['https://*.google.com','http://payments.google.com','https://payments.google.com/checkout',None]:
            with patch.dict(binding,origin=value):
                assert not backend.list_items()


@pytest.fixture
def listed_card():
    binding = dict(vault_id="a" * 26, item_id="b" * 26, title="Test", origin="https://example.test")
    card = dict(id=binding["item_id"], title="Test", category="CREDIT_CARD", vault={"id": binding["vault_id"]})
    login = dict(id="c" * 26, title="Login", urls=[{"href": "https://login.example.test"}])
    backend = OnePasswordLoginBackend({"payment_binding": binding})
    with patch.object(backend, "is_unlocked", return_value=True) as unlocked, patch.object(backend, "_run") as run:
        run.side_effect = [json.dumps([login]), json.dumps([card])]
        login_meta, payment = backend.list_items()
        assert login_meta.kind == "login" and payment.kind == "payment"
        run.reset_mock(side_effect=True)
        yield backend, payment.id, unlocked, run, login, card


def test_locked_bound_card_prompts_without_reading(listed_card):
    backend, handle, unlocked, run, _, _ = listed_card
    unlocked.return_value = False
    with pytest.raises(UnlockRequired) as exc:
        backend.resolve_secret(handle)
    assert exc.value.backend is backend
    run.assert_not_called()


def test_bound_card_rethrows_session_expiry_and_consumes_handle(listed_card):
    backend, handle, _, run, _, _ = listed_card
    expired = UnlockRequired(backend)
    run.side_effect = expired
    with pytest.raises(UnlockRequired) as exc:
        backend.resolve_secret(handle)
    assert exc.value is expired
    with pytest.raises(RuntimeError, match="^Unlisted payment item$"):
        backend.resolve_secret(handle)
    run.assert_called_once()


def test_unlisted_card_cannot_trigger_read_and_other_errors_stay_generic(listed_card):
    backend, handle, _, run, _, _ = listed_card
    with pytest.raises(RuntimeError, match="^Unlisted payment item$"):
        backend.resolve_secret("op:card:" + "d" * 26)
    run.assert_not_called()
    run.side_effect = RuntimeError("synthetic backend detail")
    with pytest.raises(RuntimeError, match="^Cannot resolve bound payment item$"):
        backend.resolve_secret(handle)
    run.assert_called_once()


@pytest.mark.parametrize("payload", [
    pytest.param(lambda c: None, id="null"),
    pytest.param(lambda c: 1, id="number"),
    pytest.param(lambda c: c, id="object"),
    pytest.param(lambda c: "text", id="string"),
    pytest.param(lambda c: [None, c], id="null-row"),
    pytest.param(lambda c: [c, [c]], id="array-row"),
    pytest.param(lambda c: [c, dict(c, vault="invalid")], id="string-vault"),
    pytest.param(lambda c: [dict(c, vault=[1]), c], id="list-vault"),
    pytest.param(lambda c: [c, dict(c, vault=None)], id="null-vault"),
    pytest.param(lambda c: [c, dict(c, vault={})], id="missing-vault-id"),
    pytest.param(lambda c: [c, dict(c, vault={"id": [1]})], id="invalid-vault-id"),
    pytest.param(lambda c: [c, dict(c, title=None, id="d" * 26)], id="unknown-title"),
    pytest.param(lambda c: [c, dict(c, title="Other", id=[1])], id="unknown-item-id"),
    pytest.param(lambda c: [c, c], id="duplicate-row"),
    pytest.param(lambda c: [c, dict(c, id="d" * 26)], id="duplicate-title-in-vault"),
    pytest.param(lambda c: [c, dict(c, title="Other")], id="conflicting-item-id"),
])
def test_bad_card_metadata_keeps_logins_and_revokes_previous_handle(listed_card, payload):
    backend, handle, _, run, login, card = listed_card
    run.side_effect = [json.dumps([login]), json.dumps(payload(card))]
    items = backend.list_items()
    assert [(item.kind, item.id) for item in items] == [("login", "op:" + login["id"])]
    with pytest.raises(RuntimeError, match="^Unlisted payment item$"):
        backend.resolve_secret(handle)
    assert run.call_count == 2


def test_same_title_in_other_vault_is_not_ambiguous(listed_card):
    backend, handle, _, run, login, card = listed_card
    other = dict(card, id="d" * 26, vault={"id": "e" * 26})
    run.side_effect = [json.dumps([login]), json.dumps([other, card])]
    assert [item.id for item in backend.list_items()] == ["op:" + login["id"], handle]
