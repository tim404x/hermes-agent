"""Desktop can address either a live runtime or a stored transcript on its owner profile."""
from contextlib import closing
from types import SimpleNamespace

import pytest

from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import SessionLineageKind
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_read import message_reactions
from tests.fixtures.storage_seed import seed_messages, seed_session
from tui_gateway import server


@pytest.fixture
def store(tmp_path, monkeypatch):
    with closing(open_persistence(profile_scope(home=tmp_path))) as db:
        monkeypatch.setattr(server, "_get_db", lambda: db)
        yield db


def _react(sid, **target):
    return server.handle_request({"id": 1, "method": "message.react", "params": {
        "session_id": sid, "emoji": "❤️", "author": "user", **target}})


def test_stored_telegram_reactions_use_only_the_selected_profile(store, tmp_path, monkeypatch):
    home = tmp_path / "profiles" / "work"
    home.mkdir(parents=True)
    monkeypatch.setattr(server, "_profile_home", lambda name: home if name == "work" else None)
    with closing(open_persistence(profile_scope(home=home))) as work:
        # Both the session id and SQLite row ids collide across profiles.
        for db in (store, work):
            sid = seed_session(db, "stored-chat", "telegram")
            user, reply = seed_messages(db, sid, {"role": "user", "content": "question"},
                                       {"role": "assistant", "content": "answer"})
        assert sid not in server._sessions
        added = _react(sid, profile="work", row_id=user)
        assert added.get("result", {}).get("row_id") == user, added
        newest = _react(sid, profile="work", newest_role="assistant")
        assert newest.get("result", {}).get("row_id") == reply, newest
        for row in (user, reply):
            assert [r.emoji for r in message_reactions(work, sid, row)] == ["❤️"]
            assert not message_reactions(store, sid, row)
        assert sid not in server._sessions
        monkeypatch.setitem(server._sessions, "launch-runtime", {"session_key": sid})
        assert _react("launch-runtime", profile="work", row_id=user)["error"]["code"] == 4001
        assert not message_reactions(store, sid, user)


def test_live_and_stored_reactions_are_confined_to_the_display_lineage(store, monkeypatch):
    root = seed_session(store, "root", "telegram")
    [old] = seed_messages(store, root, {"role": "assistant", "content": "before compression"})
    store.lineage.publish_compression_child(
        root, CompressionChild(session_id="tip", source="telegram"),
        [NewMessage(role="assistant", content="after compression")], require_compression_lease=False)
    other = seed_session(store, "other", "telegram")
    [foreign] = seed_messages(store, other, {"role": "assistant", "content": "unrelated"})
    monkeypatch.setitem(server._sessions, "live", {"session_key": root, "agent": SimpleNamespace(session_id="tip")})

    added = _react("live", row_id=old)
    assert added.get("result", {}).get("row_id") == old, added
    assert [r.emoji for r in message_reactions(store, root, old)] == ["❤️"]
    cleared = _react("tip", row_id=old)
    assert cleared.get("result", {}).get("reactions") == [], cleared
    assert not message_reactions(store, root, old)
    newest = _react(root, newest_role="assistant")
    assert newest.get("result", {}).get("row_id") == store.messages.latest_row_id("tip", role="assistant"), newest
    # A reconnect can still refer to the old live key while another surface has rotated.
    monkeypatch.setitem(server._sessions, "stale", {"session_key": root})
    cleared = _react("stale", row_id=newest["result"]["row_id"])
    assert cleared.get("result", {}).get("reactions") == [], cleared
    for sid in ("live", "tip", "stale"):
        assert _react(sid, row_id=foreign)["error"]["code"] == 4040
    assert not message_reactions(store, other, foreign)


def test_segment_only_write_retries_the_verified_parent_but_not_a_branch(store, monkeypatch):
    root = seed_session(store, "parent", "telegram")
    [row] = seed_messages(store, root, {"role": "user", "content": "before compression"})
    store.lineage.publish_compression_child(
        root, CompressionChild(session_id="tip", source="telegram"),
        [NewMessage(role="user", content="summary")], require_compression_lease=False)
    branch = seed_session(store, "branch", "telegram", parent_session_id=root,
                          lineage_kind=SessionLineageKind.BRANCH)
    # Simulate a writer that only accepts the physical segment. Keep the real lineage checks,
    # transaction and readback; SQLite normally handles this ancestor in its first write.
    write = store.messages.set_reaction

    def segment_only(sid, row_id, emoji, *, author):
        if store.messages.message_storage_state(row_id).session_id != sid:
            return None
        return write(sid, row_id, emoji, author=author)

    monkeypatch.setattr(store.messages, "set_reaction", segment_only)
    assert _react(branch, row_id=row)["error"]["code"] == 4040
    assert not message_reactions(store, root, row)
    added = _react("tip", row_id=row)
    assert added.get("result", {}).get("row_id") == row, added
    assert [r.emoji for r in message_reactions(store, root, row)] == ["❤️"]
