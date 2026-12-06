"""Regression tests for SQLite trigger performance fixes:
1. ``sessions_list_revision_model_config_update`` ignores ``$._usage_anchor``-only writes.
2. Normal message inserts populate ``display_order`` inline so ``messages_display_order_insert``
   and ``messages_visible_list_rev_v1_update`` never double-fire per inserted row.
"""

from __future__ import annotations

import json

from persistence.sqlite._schema_ddl import SESSIONS_LIST_REVISION_KEY
from persistence.sqlite.conversation._store.list_revision import REVISION_KEY as VISIBLE_REV_KEY
from persistence.sqlite.conversation._store.messages import (
    append_message,
    append_messages_batch,
    get_messages,
)
from persistence.sqlite.conversation._store.sessions import create_session
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder


def _list_rev(holder) -> int:
    row = holder._read_one("SELECT value FROM state_meta WHERE key = ?", (SESSIONS_LIST_REVISION_KEY,))
    return int(row[0]) if row is not None else 0


def _visible_rev(holder) -> int:
    row = holder._read_one("SELECT value FROM state_meta WHERE key = ?", (VISIBLE_REV_KEY,))
    return int(row[0]) if row is not None else 0


def test_model_config_usage_anchor_only_update_does_not_bump_sessions_list_revision(tmp_path):
    with open_persistence(profile_scope(home=tmp_path)) as handle:
        holder = raw_holder(handle)
        create_session(holder, "s-anchor", "desktop")

        # 1. NULL -> {"_usage_anchor": ...} must NOT bump sessions_list_revision
        before = _list_rev(holder)
        holder._execute_write(
            lambda conn: conn.execute(
                "UPDATE sessions SET model_config = ? WHERE id = 's-anchor'",
                (json.dumps({"_usage_anchor": {"prompt_tokens": 100, "completion_tokens": 10}}),),
            )
        )
        assert _list_rev(holder) == before

        # 2. Updating ONLY _usage_anchor again must NOT bump sessions_list_revision
        holder._execute_write(
            lambda conn: conn.execute(
                "UPDATE sessions SET model_config = ? WHERE id = 's-anchor'",
                (json.dumps({"_usage_anchor": {"prompt_tokens": 250, "completion_tokens": 42}}),),
            )
        )
        assert _list_rev(holder) == before

        # 3. Adding a real key (provider) beside _usage_anchor MUST bump sessions_list_revision
        holder._execute_write(
            lambda conn: conn.execute(
                "UPDATE sessions SET model_config = ? WHERE id = 's-anchor'",
                (json.dumps({"provider": "openai", "_usage_anchor": {"prompt_tokens": 250}}),),
            )
        )
        after_provider = _list_rev(holder)
        assert after_provider == before + 1

        # 4. Updating ONLY _usage_anchor with provider unchanged must NOT bump
        holder._execute_write(
            lambda conn: conn.execute(
                "UPDATE sessions SET model_config = ? WHERE id = 's-anchor'",
                (json.dumps({"provider": "openai", "_usage_anchor": {"prompt_tokens": 999}}),),
            )
        )
        assert _list_rev(holder) == after_provider

        # 5. Clearing ONLY _usage_anchor with provider unchanged must NOT bump
        holder._execute_write(
            lambda conn: conn.execute(
                "UPDATE sessions SET model_config = ? WHERE id = 's-anchor'",
                (json.dumps({"provider": "openai"}),),
            )
        )
        assert _list_rev(holder) == after_provider

        # 6. Changing _delegate_from MUST bump
        holder._execute_write(
            lambda conn: conn.execute(
                "UPDATE sessions SET model_config = ? WHERE id = 's-anchor'",
                (json.dumps({"provider": "openai", "_delegate_from": "parent-1"}),),
            )
        )
        after_delegate = _list_rev(holder)
        assert after_delegate == after_provider + 1

        # 7. Non-JSON model_config update MUST bump
        holder._execute_write(
            lambda conn: conn.execute(
                "UPDATE sessions SET model_config = 'not-valid-json' WHERE id = 's-anchor'"
            )
        )
        assert _list_rev(holder) == after_delegate + 1


def test_message_inserts_do_not_double_fire_display_order_and_visible_list_triggers(tmp_path):
    with open_persistence(profile_scope(home=tmp_path)) as handle:
        holder = raw_holder(handle)
        create_session(holder, "s-vis", "desktop")

        # Install a test-only spy trigger to count AFTER UPDATE fires on messages directly.
        def _install_spy(conn):
            conn.execute("CREATE TEMP TABLE IF NOT EXISTS _msg_update_spy (n INTEGER)")
            conn.execute(
                "CREATE TEMP TRIGGER IF NOT EXISTS _spy_messages_update "
                "AFTER UPDATE ON messages BEGIN INSERT INTO _msg_update_spy VALUES (new.id); END"
            )

        holder._execute_write(_install_spy)

        def _spy_updates() -> int:
            return int(holder._conn.execute("SELECT COUNT(*) FROM _msg_update_spy").fetchone()[0])

        # Single append_message: 0 UPDATEs on messages (no messages_display_order_insert cascade);
        # visible_list_revision bumps by +2 (1 messages INSERT + 1 sessions.message_count UPDATE), not +3.
        rev0 = _visible_rev(holder)
        id1 = append_message(holder, "s-vis", role="user", content="hello", timestamp=100.0)
        assert _spy_updates() == 0
        assert _visible_rev(holder) == rev0 + 2
        row1 = holder._read_one("SELECT id, display_order FROM messages WHERE id = ?", (id1,))
        assert tuple(row1) == (id1, id1)

        # Duplicate display_identity across separate append_message calls collapses display_order to id1
        rev1 = _visible_rev(holder)
        id2 = append_message(holder, "s-vis", role="user", content="hello", timestamp=100.0)
        assert _spy_updates() == 0
        assert _visible_rev(holder) == rev1 + 2
        row2 = holder._read_one("SELECT id, display_order FROM messages WHERE id = ?", (id2,))
        assert tuple(row2) == (id2, id1)

        # Batch insert of 3 messages (including an intra-batch duplicate): 0 UPDATEs on messages;
        # visible_list_revision bumps by +4 (3 messages INSERTs + 1 sessions.message_count UPDATE), not +7.
        rev2 = _visible_rev(holder)
        count = append_messages_batch(
            holder,
            "s-vis",
            [
                {"role": "assistant", "content": "reply-1", "timestamp": 200.0},
                {"role": "assistant", "content": "reply-1", "timestamp": 200.0},
                {"role": "user", "content": "follow-up", "timestamp": 300.0},
            ],
        )
        assert count == 3
        assert _spy_updates() == 0
        assert _visible_rev(holder) == rev2 + 4

        rows = holder._read_all(
            "SELECT id, content, display_order FROM messages WHERE session_id = 's-vis' ORDER BY id"
        )
        assert len(rows) == 5
        # Intra-batch duplicate collapsed to the first reply-1 row's id
        assert rows[2][2] == rows[2][0]
        assert rows[3][2] == rows[2][0]
        assert rows[4][2] == rows[4][0]

        # Display read projects 3 unique logical messages in chronological order
        displayed = get_messages(holder, "s-vis", include_compacted=True)
        assert [m["content"] for m in displayed] == ["hello", "reply-1", "follow-up"]

        # Legacy/external INSERT omitting display_order STILL fires messages_display_order_insert
        def _legacy_insert(conn):
            cur1 = conn.execute(
                "INSERT INTO messages (session_id, role, content, timestamp, message_uid) "
                "VALUES ('s-vis', 'user', 'legacy-1', 400.0, 'uid-leg-1')"
            )
            cur2 = conn.execute(
                "INSERT INTO messages (session_id, role, content, timestamp, message_uid, display_identity) "
                "VALUES ('s-vis', 'user', 'legacy-2', 401.0, 'uid-leg-2', X'01020304')"
            )
            cur3 = conn.execute(
                "INSERT INTO messages (session_id, role, content, timestamp, message_uid, display_identity) "
                "VALUES ('s-vis', 'user', 'legacy-2', 401.0, 'uid-leg-3', X'01020304')"
            )
            return cur1.lastrowid, cur2.lastrowid, cur3.lastrowid

        leg1, leg2, leg3 = holder._execute_write(_legacy_insert)
        assert _spy_updates() == 3
        assert holder._read_one("SELECT display_order FROM messages WHERE id = ?", (leg1,))[0] == leg1
        assert holder._read_one("SELECT display_order FROM messages WHERE id = ?", (leg2,))[0] == leg2
        assert holder._read_one("SELECT display_order FROM messages WHERE id = ?", (leg3,))[0] == leg2
