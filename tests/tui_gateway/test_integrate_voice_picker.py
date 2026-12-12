"""Cross-carry regressions: separate explicit usage reads, order spoken and ack notes."""
from types import SimpleNamespace


def test_picker_usage_is_an_explicit_uncached_read_not_inventory(tmp_path, monkeypatch):
    from tui_gateway import server
    home = tmp_path / 'alpha'
    home.mkdir()
    monkeypatch.setattr(server, '_profile_home', lambda name: home if name == 'alpha' else None)
    monkeypatch.setattr(server, '_model_picker_context', lambda agent: SimpleNamespace())
    calls = []

    def build(ctx, **flags):
        calls.append(flags)
        return {'kind': 'usage' if flags.get('picker_usage') else 'inventory', 'call': len(calls)}

    monkeypatch.setattr('hermes_cli.inventory.build_model_options_payload', build)

    def read(**extra):
        return server._methods['model.options'](1, {'profile': 'alpha', **extra})['result']

    first = read()
    assert first == {'kind': 'inventory', 'call': 1}
    assert read(picker_usage=True) == {'kind': 'usage', 'call': 2}
    assert read(picker_usage=True, refresh=True) == {'kind': 'usage', 'call': 3}
    assert read(picker_usage='true') == read(picker_usage=1) == read() == first
    assert len(calls) == 3
    assert calls[1]['refresh'] is False and calls[2]['refresh'] is True
    assert read(refresh=True) == {'kind': 'inventory', 'call': 4}


def test_spoken_notes_and_ack_first_stay_in_order():
    from agent.ack_first import ACK_FIRST_NOTE, stage_ack_first
    from agent.turn_context import _merge_gateway_notes
    agent = SimpleNamespace(_gateway_turn_context_notes='GATEWAY NOTE', interim_assistant_callback=lambda *a, **k: None)
    stage_ack_first(agent, 'plan the trip', person_turn=True)
    row = {'role': 'user', 'content': 'plan the trip'}
    merged = _merge_gateway_notes(agent, [row], 0, '', 'SPOKEN NOTE')
    assert merged.startswith('SPOKEN NOTE\n\nGATEWAY NOTE')
    assert merged.endswith(ACK_FIRST_NOTE)
    assert row['content'] == 'plan the trip'
    assert _merge_gateway_notes(agent, [row], 0, '', '') == ''
