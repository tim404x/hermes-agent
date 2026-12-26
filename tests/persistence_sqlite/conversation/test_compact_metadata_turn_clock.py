"""Fast metadata must retain the running turn clock without reading replay-heavy fields."""
from contextlib import nullcontext
import sqlite3
from types import SimpleNamespace
from unittest.mock import patch

from persistence.sqlite.conversation._store.sessions import get_session_metadata
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session


def test_compact_metadata_active_and_cleared_clock(tmp_path):
    with open_persistence(profile_scope(home=tmp_path)) as store:
        sessions = store.sessions
        seed_session(store, 'compact', 'desktop', system_prompt='x' * 100000, model_config={'large': 'x' * 100000})
        sessions.touch_activity('compact', 1790000001, description='tool', turn_started_at=1790000000)
        assert sessions.get('compact').turn_started_at == 1790000000
        holder = sessions._store.holder()
        with patch.object(holder, 'flush_for_read', side_effect=AssertionError('unexpected flush')):
            assert sessions.get_metadata('compact').turn_started_at == 1790000000
            assert not {'system_prompt', 'model_config', 'tool_names'}.intersection(get_session_metadata(holder, 'compact'))
        sessions.clear_activity_labels('compact')
        assert sessions.get_metadata('compact').turn_started_at is None
        assert sessions.get_metadata('missing') is None


def test_clockless_schema_keeps_existing_scalar_metadata():
    with sqlite3.connect(':memory:') as conn:
        conn.row_factory = sqlite3.Row
        conn.execute('CREATE TABLE sessions(id TEXT, title TEXT, model_config TEXT)')
        conn.execute("INSERT INTO sessions VALUES ('legacy', 'kept', 'excluded')")
        holder = SimpleNamespace(_read_ctx=lambda: nullcontext(conn))
        assert get_session_metadata(holder, 'legacy') == {'id': 'legacy', 'title': 'kept'}
