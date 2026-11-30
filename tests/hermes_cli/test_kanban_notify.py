import asyncio
import pytest

from pathlib import Path
from types import SimpleNamespace
from hermes_cli import kanban as kc
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_notify as kbn
from unittest.mock import AsyncMock, MagicMock, patch

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    # Allow the kanban notifier path-validator to upload artifacts the
    # tests write under ``tmp_path``. Without this, every artifact-delivery
    # test silently drops files because ``tmp_path`` isn't inside the
    # default ``MEDIA_DELIVERY_SAFE_ROOTS`` cache dirs.
    monkeypatch.setenv("HERMES_MEDIA_ALLOW_DIRS", str(tmp_path))
    kb.init_db()
    return home

def test_notify_sub_delivery_mode_persists_and_last_write_wins(kanban_home):
    """delivery_mode persists; an explicit re-subscribe is last-write-wins, a
    ``None`` re-subscribe leaves the existing mode untouched, an unknown value
    is ignored, and none of this clobbers the notifier_profile owner."""
    import hermes_cli.kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_notify as kbn

    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="mode sub task", assignee="worker1")
        # Fresh sub without a mode -> defaults to "notify".
        kbn.add_notify_sub(
            conn, task_id=tid, platform="telegram", chat_id="chat1",
            notifier_profile="owner-a",
        )
        subs = kbn.list_notify_subs(conn, tid)
        assert len(subs) == 1
        assert subs[0]["delivery_mode"] == "notify"
        assert subs[0]["notifier_profile"] == "owner-a"

        # Explicit re-subscribe changes the mode (last-write-wins) and must NOT
        # overwrite the existing owner (owner self-heals only when unset).
        kbn.add_notify_sub(
            conn, task_id=tid, platform="telegram", chat_id="chat1",
            notifier_profile="owner-b", delivery_mode="wake",
        )
        subs = kbn.list_notify_subs(conn, tid)
        assert len(subs) == 1
        assert subs[0]["delivery_mode"] == "wake"
        assert subs[0]["notifier_profile"] == "owner-a"

        # A None re-subscribe leaves the existing mode untouched.
        kbn.add_notify_sub(conn, task_id=tid, platform="telegram", chat_id="chat1")
        subs = kbn.list_notify_subs(conn, tid)
        assert subs[0]["delivery_mode"] == "wake"

        # An unknown mode is ignored (treated like None: no clobber).
        kbn.add_notify_sub(
            conn, task_id=tid, platform="telegram", chat_id="chat1",
            delivery_mode="bogus",
        )
        subs = kbn.list_notify_subs(conn, tid)
        assert subs[0]["delivery_mode"] == "wake"
    finally:
        conn.close()

def test_notify_subscribe_cli_records_discord_multiplex_anchors(kanban_home):
    """The CLI must persist thread route anchors without dropping existing metadata."""
    import argparse

    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="thread route", assignee="worker")
        kbn.add_notify_sub(
            conn, task_id=tid, platform="discord", chat_id="thread",
            thread_id="thread", delivery_metadata={"chat_type": "thread", "existing": "keep"},
        )

    parser = argparse.ArgumentParser()
    kc.build_parser(parser.add_subparsers(dest="command"))
    args = parser.parse_args([
        "kanban", "notify-subscribe", tid, "--platform", "discord", "--chat-id", "thread",
        "--thread-id", "thread", "--chat-type", "thread", "--parent-chat-id", "parent",
        "--guild-id", "guild",
    ])
    assert kc.kanban_command(args) == 0

    with kbc.connect() as conn:
        sub = kbn.list_notify_subs(conn, tid)[0]
    assert sub["delivery_metadata"] == {
        "chat_type": "thread", "existing": "keep", "parent_chat_id": "parent", "guild_id": "guild",
    }

def test_notify_sub_chat_type_persists_and_last_write_wins(kanban_home):
    """chat_type persists, defaults to 'dm', an explicit re-subscribe is
    last-write-wins, and a None re-subscribe leaves it untouched. The
    active-wake path replays this field so the woken turn keys to the
    operator's real channel."""
    import hermes_cli.kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_notify as kbn

    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="chat_type sub", assignee="worker1")
        # Fresh sub without chat_type -> defaults to "dm".
        kbn.add_notify_sub(conn, task_id=tid, platform="telegram", chat_id="chat1")
        subs = kbn.list_notify_subs(conn, tid)
        assert subs[0]["chat_type"] == "dm"

        # Explicit re-subscribe corrects the recorded chat_type (last-write-wins).
        kbn.add_notify_sub(
            conn, task_id=tid, platform="telegram", chat_id="chat1",
            chat_type="group",
        )
        subs = kbn.list_notify_subs(conn, tid)
        assert subs[0]["chat_type"] == "group"

        # A None re-subscribe (here changing only the mode) must NOT clobber
        # the recorded chat_type.
        kbn.add_notify_sub(
            conn, task_id=tid, platform="telegram", chat_id="chat1",
            delivery_mode="wake",
        )
        subs = kbn.list_notify_subs(conn, tid)
        assert subs[0]["chat_type"] == "group"
        assert subs[0]["delivery_mode"] == "wake"
    finally:
        conn.close()

def test_notify_sub_user_id_backfills_legacy_senderless_rows(kanban_home):
    import hermes_cli.kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_notify as kbn

    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="legacy sub", assignee="worker1")
        kbn.add_notify_sub(conn, task_id=tid, platform="telegram", chat_id="chat1")
        assert kbn.list_notify_subs(conn, tid)[0]["user_id"] is None

        kbn.add_notify_sub(
            conn, task_id=tid, platform="telegram", chat_id="chat1", user_id="640466638",
        )
        subs = kbn.list_notify_subs(conn, tid)
    finally:
        conn.close()

    assert subs[0]["user_id"] == "640466638"

def test_notify_sub_user_id_alt_persists_and_backfills_legacy_rows(kanban_home):
    """user_id_alt is persisted with the notify subscription routing tuple and
    can backfill a pre-existing row created before the alt id was known."""
    import hermes_cli.kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_notify as kbn

    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="alt sub", assignee="worker1")
        kbn.add_notify_sub(
            conn, task_id=tid, platform="telegram", chat_id="chat1",
            user_id="open-id",
        )
        subs = kbn.list_notify_subs(conn, tid)
        assert subs[0]["user_id"] == "open-id"
        assert subs[0]["user_id_alt"] is None

        kbn.add_notify_sub(
            conn, task_id=tid, platform="telegram", chat_id="chat1",
            user_id="open-id", user_id_alt="union-id",
        )
        subs = kbn.list_notify_subs(conn, tid)
    finally:
        conn.close()

    assert subs[0]["user_id"] == "open-id"
    assert subs[0]["user_id_alt"] == "union-id"

@pytest.mark.asyncio
async def test_notifier_notify_plus_wake_sends_and_wakes(kanban_home):
    """notify+wake delivers the passive message AND wakes the agent; a plain
    notify sub only sends. The agent is woken only for the notify+wake sub."""
    import hermes_cli.kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_notify as kbn
    from gateway.run import GatewayRunner
    from gateway.config import Platform

    conn = kbc.connect()
    try:
        passive_tid = kb.create_task(conn, title="passive task", assignee="worker1")
        active_tid = kb.create_task(conn, title="active task", assignee="worker1")
        kbn.add_notify_sub(conn, task_id=passive_tid, platform="telegram", chat_id="chat1")
        kbn.add_notify_sub(
            conn, task_id=active_tid, platform="telegram", chat_id="chat1",
            delivery_mode="notify+wake",
        )
        kb.block_task(conn, passive_tid, reason="passive block")
        kb.block_task(conn, active_tid, reason="active block")
    finally:
        conn.close()

    runner = object.__new__(GatewayRunner)
    runner._owns_kanban_dispatcher_lock = lambda: True
    runner._running = True
    runner._kanban_sub_fail_counts = {}

    fake_adapter = MagicMock()
    sent_msgs: list[str] = []

    async def _send(chat_id, msg, metadata=None):
        sent_msgs.append(msg)

    fake_adapter.send = AsyncMock(side_effect=_send)
    runner.adapters = {Platform.TELEGRAM: fake_adapter}

    _orig_sleep = asyncio.sleep
    tick_count = 0

    async def _fast_sleep(_):
        nonlocal tick_count
        await _orig_sleep(0)
        tick_count += 1
        if tick_count >= 3:
            runner._running = False

    wake_mock = AsyncMock()
    with patch("gateway.run.asyncio.sleep", side_effect=_fast_sleep), \
         patch("gateway.wake.deliver_wake", new=wake_mock):
        await asyncio.wait_for(
            runner._kanban_notifier_watcher(interval=1),
            timeout=10.0,
        )

    # Both subs still get a passive send (notify AND notify+wake send).
    assert len(sent_msgs) == 2
    assert any("passive block" in m for m in sent_msgs)
    assert any("active block" in m for m in sent_msgs)
    # Only the notify+wake sub woke the agent, exactly once.
    wake_mock.assert_awaited_once()
    assert active_tid in wake_mock.await_args.kwargs["text"]

@pytest.mark.asyncio
async def test_notifier_plain_notify_never_wakes_even_with_session_id(kanban_home):
    """Plain/default notify must remain passive even when the task carries a
    creator session_id. This guards against the older unconditional wake path
    that forged adapter.handle_message events after every terminal delivery."""
    import hermes_cli.kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_notify as kbn
    from gateway.run import GatewayRunner
    from gateway.config import Platform

    conn = kbc.connect()
    try:
        tid = kb.create_task(
            conn,
            title="legacy passive task",
            assignee="worker1",
            session_id="origin-session-id",
        )
        kbn.add_notify_sub(conn, task_id=tid, platform="telegram", chat_id="chat1")
        kb.block_task(conn, tid, reason="plain notify block")
    finally:
        conn.close()

    runner = object.__new__(GatewayRunner)
    runner._owns_kanban_dispatcher_lock = lambda: True
    runner._running = True
    runner._kanban_sub_fail_counts = {}
    fake_adapter = MagicMock()
    fake_adapter.send = AsyncMock()
    fake_adapter.handle_message = AsyncMock()
    runner.adapters = {Platform.TELEGRAM: fake_adapter}

    _orig_sleep = asyncio.sleep
    tick_count = 0

    async def _fast_sleep(_):
        nonlocal tick_count
        await _orig_sleep(0)
        tick_count += 1
        if tick_count >= 3:
            runner._running = False

    wake_mock = AsyncMock()
    with patch("gateway.run.asyncio.sleep", side_effect=_fast_sleep), \
         patch("gateway.wake.deliver_wake", new=wake_mock):
        await asyncio.wait_for(
            runner._kanban_notifier_watcher(interval=1),
            timeout=10.0,
        )

    fake_adapter.send.assert_awaited_once()
    wake_mock.assert_not_awaited()
    fake_adapter.handle_message.assert_not_awaited()

@pytest.mark.asyncio
async def test_notifier_notify_wake_does_not_wake_on_status_event(kanban_home):
    """notify+wake wakes on terminal outcomes, not on dashboard status churn."""
    import hermes_cli.kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_notify as kbn
    from gateway.run import GatewayRunner
    from gateway.config import Platform

    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="status-only task", assignee="worker1")
        kbn.add_notify_sub(
            conn, task_id=tid, platform="telegram", chat_id="chat1",
            delivery_mode="notify+wake",
        )
        kb._append_event(conn, tid, kind="status", payload={"status": "review"})
    finally:
        conn.close()

    runner = object.__new__(GatewayRunner)
    runner._owns_kanban_dispatcher_lock = lambda: True
    runner._running = True
    runner._kanban_sub_fail_counts = {}
    fake_adapter = MagicMock()
    fake_adapter.send = AsyncMock()
    runner.adapters = {Platform.TELEGRAM: fake_adapter}

    _orig_sleep = asyncio.sleep
    tick_count = 0

    async def _fast_sleep(_):
        nonlocal tick_count
        await _orig_sleep(0)
        tick_count += 1
        if tick_count >= 3:
            runner._running = False

    wake_mock = AsyncMock()
    with patch("gateway.run.asyncio.sleep", side_effect=_fast_sleep), \
         patch("gateway.wake.deliver_wake", new=wake_mock):
        await asyncio.wait_for(
            runner._kanban_notifier_watcher(interval=1),
            timeout=10.0,
        )

    fake_adapter.send.assert_awaited_once()
    wake_mock.assert_not_awaited()

@pytest.mark.asyncio
async def test_notifier_wake_forwards_persisted_chat_type_and_user_id(kanban_home):
    """The active-wake call must carry the subscription's persisted chat_type and
    user_id so ``deliver_wake`` resolves the operator's real (e.g. group)
    session instead of a hardcoded one."""
    import hermes_cli.kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_notify as kbn
    from gateway.run import GatewayRunner
    from gateway.config import Platform

    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="group wake", assignee="worker1")
        kbn.add_notify_sub(
            conn, task_id=tid, platform="telegram", chat_id="grp1",
            user_id="op-42", chat_type="group", delivery_mode="wake",
            notifier_profile="owner-profile",
        )
        kb.block_task(conn, tid, reason="group block")
    finally:
        conn.close()

    runner = object.__new__(GatewayRunner)
    runner._owns_kanban_dispatcher_lock = lambda: True
    runner._running = True
    runner._kanban_sub_fail_counts = {}
    fake_adapter = MagicMock()
    fake_adapter.send = AsyncMock()
    runner.adapters = {Platform.TELEGRAM: fake_adapter}
    runner._profile_adapters = {"owner-profile": {Platform.TELEGRAM: fake_adapter}}
    runner._authorization_adapter = lambda platform, profile=None: fake_adapter

    _orig_sleep = asyncio.sleep
    tick_count = 0

    async def _fast_sleep(_):
        nonlocal tick_count
        await _orig_sleep(0)
        tick_count += 1
        if tick_count >= 3:
            runner._running = False

    wake_mock = AsyncMock()
    with patch("gateway.run.asyncio.sleep", side_effect=_fast_sleep), \
         patch("gateway.wake.deliver_wake", new=wake_mock):
        await asyncio.wait_for(
            runner._kanban_notifier_watcher(interval=1),
            timeout=10.0,
        )

    wake_mock.assert_awaited_once()
    source = wake_mock.await_args.kwargs["source"]
    assert source.chat_type == "group"
    assert source.user_id == "op-42"
    assert source.profile == "owner-profile"

@pytest.mark.asyncio
async def test_notifier_wake_only_skips_send_and_advances_cursor(kanban_home):
    """wake-only: NO passive send, the agent is woken exactly once, and the
    cursor advances so repeated ticks do not re-wake."""
    import hermes_cli.kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_notify as kbn
    from gateway.run import GatewayRunner
    from gateway.config import Platform

    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="wake only task", assignee="worker1")
        kbn.add_notify_sub(
            conn, task_id=tid, platform="telegram", chat_id="chat1",
            delivery_mode="wake",
        )
        kb.block_task(conn, tid, reason="wake only block")
    finally:
        conn.close()

    runner = object.__new__(GatewayRunner)
    runner._owns_kanban_dispatcher_lock = lambda: True
    runner._running = True
    runner._kanban_sub_fail_counts = {}

    fake_adapter = MagicMock()
    fake_adapter.send = AsyncMock()
    runner.adapters = {Platform.TELEGRAM: fake_adapter}

    _orig_sleep = asyncio.sleep
    tick_count = 0

    async def _fast_sleep(_):
        nonlocal tick_count
        await _orig_sleep(0)
        tick_count += 1
        if tick_count >= 3:
            runner._running = False

    wake_mock = AsyncMock()
    with patch("gateway.run.asyncio.sleep", side_effect=_fast_sleep), \
         patch("gateway.wake.deliver_wake", new=wake_mock):
        await asyncio.wait_for(
            runner._kanban_notifier_watcher(interval=1),
            timeout=10.0,
        )

    # wake-only never uses the passive transport...
    fake_adapter.send.assert_not_awaited()
    # ...and wakes the agent exactly once across several ticks (proves the
    # cursor advanced; otherwise it would re-wake on every poll).
    wake_mock.assert_awaited_once()
    assert tid in wake_mock.await_args.kwargs["text"]

    # The subscription survives (blocked is non-terminal) but its cursor moved
    # past the blocked event.
    conn = kbc.connect()
    try:
        subs = kbn.list_notify_subs(conn, tid)
    finally:
        conn.close()
    assert len(subs) == 1
    assert int(subs[0]["last_event_id"]) > 0

@pytest.mark.asyncio
@pytest.mark.parametrize('kind', ["gave_up", "crashed", "timed_out"])
async def test_notifier_unsubs_after_abnormal_events(kind, kanban_home):
    """
    Event kinds gave_up / crashed / timed_out send a notification but DO
    NOT delete the subscription. The dispatcher may respawn the task and
    fire the same event kind again (e.g. a worker that crashes, gets
    reclaimed, and crashes a second time); the user must hear about the
    second event too. Subscriptions are removed only when the task hits
    a truly final status (done / archived) — see the comment on
    TERMINAL_KINDS in gateway/run.py and PR #21398.
    """
    import hermes_cli.kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_notify as kbn
    from gateway.run import GatewayRunner
    from gateway.config import Platform

    conn = kbc.connect()

    try:
        tid = kb.create_task(conn, title=f"test {kind} task", assignee="worker1")
        kbn.add_notify_sub(conn, task_id=tid, platform="telegram", chat_id="chat1")
        kb._append_event(conn, tid, kind=kind)
    finally:
        conn.close()

    runner = object.__new__(GatewayRunner)
    runner._owns_kanban_dispatcher_lock = lambda: True
    runner._running = True
    runner._kanban_sub_fail_counts = {}

    fake_adapter = MagicMock()

    async def _send_and_stop(chat_id, msg, metadata=None):
        runner._running = False

    fake_adapter.send = AsyncMock(side_effect=_send_and_stop)
    runner.adapters = {Platform.TELEGRAM: fake_adapter}

    _orig_sleep = asyncio.sleep

    async def _fast_sleep(_):
        await _orig_sleep(0)

    with patch("gateway.run.asyncio.sleep", side_effect=_fast_sleep):
        await asyncio.wait_for(
            runner._kanban_notifier_watcher(interval=1),
            timeout=10.0,
        )

    # The user is notified about the abnormal event...
    fake_adapter.send.assert_called_once()
    sent = fake_adapter.send.call_args[0][1]
    assert tid in sent

    # ...but the subscription survives so a respawn-then-same-event cycle
    # reaches the user too. The cursor (last_event_id) advanced inside
    # the same write txn as the claim, so the same event won't re-fire.
    conn = kbc.connect()
    try:
        subs = kbn.list_notify_subs(conn, tid)
    finally:
        conn.close()
    assert len(subs) == 1, (
        f"Subscription should survive {kind!r} so the next cycle of the "
        f"same event reaches the user; got {subs!r}"
    )
    assert int(subs[0]["last_event_id"]) >= 1, (
        "Cursor should have advanced past the delivered event "
        "(claim_unseen_events_for_sub advances atomically inside the "
        "same write txn as the read)."
    )

@pytest.mark.asyncio
async def test_notifier_wakes_origin_for_review_and_keeps_subscription(kanban_home):
    from gateway.config import Platform
    from gateway.run import GatewayRunner

    with kbc.connect() as conn:
        task_id = kb.create_task(conn, title="review handoff", assignee="builder")
        kbn.add_notify_sub(
            conn,
            task_id=task_id,
            platform="telegram",
            chat_id="chat1",
        )
        task = kb.claim_task(conn, task_id, claimer="builder:1")
        assert task is not None
        assert kb.request_review(
            conn,
            task_id,
            summary="Implementation and tests ready.",
            reviewer="reviewer",
            expected_run_id=task.current_run_id,
        )

    runner = object.__new__(GatewayRunner)
    runner._running = True
    runner._kanban_sub_fail_counts = {}
    # This legacy subscription has no notifier-profile stamp. Current gateway
    # ownership rules intentionally expose such rows only to the singleton
    # dispatcher owner, which this focused watcher harness represents.
    runner._kanban_dispatcher_lock_handle = object()
    delivered: list[str] = []

    async def _send(chat_id, message, metadata=None):
        delivered.append(message)
        runner._running = False

    adapter = MagicMock()
    adapter.name = "telegram"
    adapter.send = AsyncMock(side_effect=_send)
    runner.adapters = {Platform.TELEGRAM: adapter}

    real_sleep = asyncio.sleep

    async def _fast_sleep(_seconds):
        await real_sleep(0)

    with patch("gateway.run.asyncio.sleep", side_effect=_fast_sleep):
        await asyncio.wait_for(
            runner._kanban_notifier_watcher(interval=1),
            timeout=10.0,
        )

    assert any("Implementation and tests ready" in message for message in delivered)
    with kbc.connect() as conn:
        assert kbn.list_notify_subs(conn), "review is non-final; subscription must survive"

@pytest.mark.asyncio
async def test_gateway_create_autosubscribes_on_explicit_board(kanban_home):
    """`/kanban --board <slug> create ...` must subscribe on that board.

    The gateway handler currently auto-subscribes after `/kanban create`,
    but the create detection must still work when the shared `--board`
    flag appears before the subcommand, and the subscription must land in
    that board's DB rather than the ambient/default board.
    """
    from gateway.run import GatewayRunner
    from gateway.config import Platform

    kb.create_board("projx")

    runner = object.__new__(GatewayRunner)
    runner._owns_kanban_dispatcher_lock = lambda: True
    source = SimpleNamespace(
        platform=Platform.TELEGRAM,
        chat_id="chat1",
        chat_type="dm",
        thread_id="20197",
        user_id="u1",
    )
    event = SimpleNamespace(
        text='/kanban --board projx create "hello" --assignee alice',
        source=source,
        message_id="462",
        reply_to_message_id=None,
    )

    out = await GatewayRunner._handle_kanban_command(runner, event)

    assert "subscribed" in out.lower()

    conn = kbc.connect(board="projx")
    try:
        subs = kbn.list_notify_subs(conn)
        tasks = kb.list_tasks(conn)
    finally:
        conn.close()

    assert [t.title for t in tasks] == ["hello"]
    assert len(subs) == 1
    assert subs[0]["chat_id"] == "chat1"
    assert subs[0]["thread_id"] == "20197"
    assert subs[0]["delivery_metadata"] == {
        "chat_type": "dm",
        "direct_messages_topic_id": "20197",
        "telegram_dm_topic_reply_fallback": True,
        "telegram_reply_to_message_id": "462",
        "thread_id": "20197",
    }

    conn = kbc.connect(board="default")
    try:
        assert kbn.list_notify_subs(conn) == []
    finally:
        conn.close()

@pytest.mark.parametrize(
    "chat_type,thread_id,thread_sessions_per_user",
    [
        # Isolated group/channel: no thread, so the participant id is appended
        # to the key when group_sessions_per_user is on.
        ("channel", None, False),
        # Thread with per-user isolation on: the participant id is still
        # appended, so the alt id must survive the round-trip here too.
        ("group", "th-42", True),
    ],
)
@pytest.mark.asyncio
async def test_gateway_autosubscribe_roundtrips_user_id_alt_for_session_key(
    kanban_home, chat_type, thread_id, thread_sessions_per_user,
):
    """The gateway `/kanban create` auto-subscribe must persist ``user_id_alt``
    so a replayed wake rebuilds the *same* session key as the original event.

    ``build_session_key`` keys the participant on ``user_id_alt or user_id``
    (Signal UUID / Feishu union_id carry the canonical participant in the alt
    slot). If the subscription row drops ``user_id_alt``, the replayed source
    falls back to ``user_id`` and lands in a different session — the woken turn
    answers into a parallel conversation. Drive the real handler and compare the
    key built from the original source with the key rebuilt from the persisted
    row.
    """
    from gateway.run import GatewayRunner
    from gateway.config import Platform
    from gateway.session import SessionSource, build_session_key

    runner = object.__new__(GatewayRunner)
    runner._owns_kanban_dispatcher_lock = lambda: True
    # user_id != user_id_alt is the whole point: the alt id is the canonical
    # participant, so dropping it silently corrupts the session key.
    source = SimpleNamespace(
        platform=Platform.TELEGRAM,
        chat_id="chat1",
        chat_type=chat_type,
        thread_id=thread_id,
        user_id="open-id",
        user_id_alt="union-id",
    )
    event = SimpleNamespace(
        text='/kanban create "hello" --assignee alice',
        source=source,
    )

    out = await GatewayRunner._handle_kanban_command(runner, event)
    assert "subscribed" in out.lower()

    conn = kbc.connect()
    try:
        subs = kbn.list_notify_subs(conn)
    finally:
        conn.close()
    assert len(subs) == 1
    row = subs[0]
    assert row["user_id"] == "open-id"
    assert row["user_id_alt"] == "union-id"

    original = SessionSource(
        platform=Platform.TELEGRAM,
        chat_id="chat1",
        chat_type=chat_type,
        thread_id=thread_id,
        user_id="open-id",
        user_id_alt="union-id",
    )
    # Reconstruct exactly as the wake path does: from the persisted row.
    replayed = SessionSource(
        platform=Platform(row["platform"]),
        chat_id=row["chat_id"],
        chat_type=row["chat_type"],
        thread_id=row["thread_id"] or None,
        user_id=row["user_id"],
        user_id_alt=row["user_id_alt"],
    )

    original_key = build_session_key(
        original, thread_sessions_per_user=thread_sessions_per_user
    )
    replayed_key = build_session_key(
        replayed, thread_sessions_per_user=thread_sessions_per_user
    )
    assert original_key == replayed_key
    # Regression guard: the canonical alt id — not the raw user_id — is what
    # keys the participant. Proves the alt id actually reached the key.
    assert "union-id" in replayed_key
    assert "open-id" not in replayed_key

@pytest.mark.asyncio
async def test_notifier_artifact_delivery_skips_missing_files(kanban_home, tmp_path, monkeypatch):
    """Pre-receipt events still deliver existing files and skip informational paths."""
    import hermes_cli.kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_notify as kbn
    from gateway.run import GatewayRunner
    from gateway.config import Platform

    # Allow ``tmp_path`` through the media-delivery safety filter. See the
    # companion test for the full explanation.
    monkeypatch.setenv("HERMES_MEDIA_ALLOW_DIRS", str(tmp_path))

    real_pdf = tmp_path / "real.pdf"
    real_pdf.write_bytes(b"%PDF-fake")

    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="t", assignee="worker1")
        kbn.add_notify_sub(conn, task_id=tid, platform="telegram", chat_id="chat1")
        with kb.write_txn(conn):
            kb._append_event(conn, tid, 'completed', {'summary': 'legacy result',
                             'artifacts': [str(real_pdf), str(tmp_path / 'absent.pdf')]})
    finally:
        conn.close()

    runner = object.__new__(GatewayRunner)
    runner._owns_kanban_dispatcher_lock = lambda: True
    runner._running = True
    runner._kanban_sub_fail_counts = {}
    runner._kanban_dispatcher_lock_handle = object()

    fake_adapter = MagicMock()
    fake_adapter.name = "telegram"

    documents_uploaded: list = []

    async def _send(chat_id, msg, metadata=None):
        runner._running = False

    async def _send_document(chat_id, file_path, metadata=None, **_kw):
        documents_uploaded.append(file_path)

    fake_adapter.send = AsyncMock(side_effect=_send)
    fake_adapter.send_document = AsyncMock(side_effect=_send_document)
    fake_adapter.send_multiple_images = AsyncMock()
    from gateway.platforms.base import BasePlatformAdapter
    fake_adapter.extract_local_files = BasePlatformAdapter.extract_local_files

    runner.adapters = {Platform.TELEGRAM: fake_adapter}

    _orig_sleep = asyncio.sleep

    async def _fast_sleep(_):
        await _orig_sleep(0)

    with patch("gateway.run.asyncio.sleep", side_effect=_fast_sleep):
        await asyncio.wait_for(
            runner._kanban_notifier_watcher(interval=1),
            timeout=10.0,
        )

    # Only the real file was uploaded.
    assert len(documents_uploaded) == 1
    assert "real.pdf" in documents_uploaded[0]

@pytest.mark.asyncio
async def test_notifier_uploads_review_handoff_artifacts(kanban_home, tmp_path, monkeypatch):
    """A review handoff's files are uploaded from the durable staged copy —
    not the scratch original the reviewer's completion is about to delete."""
    import hermes_cli.kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_notify as kbn
    from hermes_cli import kanban_db_workspace as kbw
    from gateway.run import GatewayRunner
    from gateway.config import Platform

    monkeypatch.setenv("HERMES_MEDIA_ALLOW_DIRS", str(tmp_path))

    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="review handoff", assignee="worker1")
        kbn.add_notify_sub(conn, task_id=tid, platform="telegram", chat_id="chat1")
        ws = kbw.resolve_workspace(kb.get_task(conn, tid))
        kbw.set_workspace_path(conn, tid, ws)
        scratch = ws / "report.pdf"
        scratch.write_bytes(b"%PDF-fake")
        kb.claim_task(conn, tid)
        run_id = kb.get_task(conn, tid).current_run_id
        # The summary names the scratch original, which still exists at
        # handoff time: it must not ride along as a second upload.
        assert kb.request_review(
            conn, tid, summary=f"ready for review: {scratch}",
            metadata={"artifacts": [str(scratch)]}, expected_run_id=run_id)
        handoff = [e for e in kb.list_events(conn, tid) if e.kind == "review_requested"][-1]
        attachments = kb.list_attachments(conn, tid)
    finally:
        conn.close()
    staged_path = handoff.payload["artifacts"][0]
    assert staged_path != str(scratch), "handoff must name the staged copy, not the scratch original"
    assert scratch.exists(), "scratch original survives until the reviewer completes"
    assert staged_path == attachments[0].stored_path

    runner = object.__new__(GatewayRunner)
    runner._owns_kanban_dispatcher_lock = lambda: True
    runner._running = True
    runner._kanban_sub_fail_counts = {}
    runner._kanban_dispatcher_lock_handle = object()

    fake_adapter = MagicMock()
    fake_adapter.name = "telegram"

    documents_uploaded: list = []

    async def _send(chat_id, msg, metadata=None):
        runner._running = False

    async def _send_document(chat_id, file_path, metadata=None, **_kw):
        documents_uploaded.append(file_path)

    fake_adapter.send = AsyncMock(side_effect=_send)
    fake_adapter.send_document = AsyncMock(side_effect=_send_document)
    fake_adapter.send_multiple_images = AsyncMock()
    from gateway.platforms.base import BasePlatformAdapter
    fake_adapter.extract_local_files = BasePlatformAdapter.extract_local_files

    runner.adapters = {Platform.TELEGRAM: fake_adapter}

    _orig_sleep = asyncio.sleep

    async def _fast_sleep(_):
        await _orig_sleep(0)

    with patch("gateway.run.asyncio.sleep", side_effect=_fast_sleep):
        await asyncio.wait_for(
            runner._kanban_notifier_watcher(interval=1),
            timeout=10.0,
        )

    assert documents_uploaded == [staged_path]
    assert str(scratch) not in documents_uploaded


# ---------------------------------------------------------------------------
# Passive artifact upload guard when wake_agent is active
# ---------------------------------------------------------------------------


def _make_notifier_runner_and_adapter(tmp_path):
    from gateway.config import Platform
    from gateway.platforms.base import BasePlatformAdapter
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner._owns_kanban_dispatcher_lock = lambda: True
    runner._running = True
    runner._kanban_sub_fail_counts = {}
    runner._kanban_dispatcher_lock_handle = object()

    adapter = MagicMock()
    adapter.name = "telegram"
    adapter.send = AsyncMock()
    adapter.send_document = AsyncMock()
    adapter.send_multiple_images = AsyncMock()
    adapter.send_video = AsyncMock()
    adapter.extract_local_files = BasePlatformAdapter.extract_local_files
    runner.adapters = {Platform.TELEGRAM: adapter}
    return runner, adapter


async def _run_notifier_ticks(runner, *, wake_mock, ticks: int = 2):
    real_sleep = asyncio.sleep
    seen = 0

    async def _fast_sleep(_):
        nonlocal seen
        await real_sleep(0)
        seen += 1
        if seen >= ticks:
            runner._running = False

    with patch("gateway.run.asyncio.sleep", side_effect=_fast_sleep), \
         patch("gateway.wake.deliver_wake", new=wake_mock):
        await asyncio.wait_for(
            runner._kanban_notifier_watcher(interval=1),
            timeout=10.0,
        )


@pytest.mark.asyncio
async def test_notifier_wake_agent_skips_raw_artifacts_on_review_and_passes_paths_in_wake(
    kanban_home, tmp_path, monkeypatch,
):
    """notify+wake on review_requested must NOT dump raw PNGs/docs to Telegram;
    artifacts stay in durable attachments and their paths ride in the wake text."""
    from hermes_cli import kanban_db_workspace as kbw

    monkeypatch.setenv("HERMES_MEDIA_ALLOW_DIRS", str(tmp_path))

    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="chart review", assignee="kepler")
        kbn.add_notify_sub(
            conn, task_id=tid, platform="telegram", chat_id="chat1",
            delivery_mode="notify+wake",
        )
        task_obj = kb.get_task(conn, tid)
        assert task_obj is not None
        ws = kbw.resolve_workspace(task_obj)
        kbw.set_workspace_path(conn, tid, ws)
        chart = ws / "fig1_trajectory.png"
        chart.write_bytes(b"\x89PNG\r\n\x1a\nfake")
        report = ws / "scorecard.pdf"
        report.write_bytes(b"%PDF-fake")
        kb.claim_task(conn, tid)
        claimed = kb.get_task(conn, tid)
        assert claimed is not None
        run_id = claimed.current_run_id
        assert kb.request_review(
            conn, tid, summary=f"Ready for review: {chart}",
            metadata={"artifacts": [str(chart), str(report)]},
            expected_run_id=run_id,
        )
        attachments = kb.list_attachments(conn, tid)

    staged_paths = [a.stored_path for a in attachments]
    assert len(staged_paths) == 2
    assert all(Path(p).is_file() for p in staged_paths)

    runner, adapter = _make_notifier_runner_and_adapter(tmp_path)
    wake_mock = AsyncMock()
    await _run_notifier_ticks(runner, wake_mock=wake_mock, ticks=3)

    adapter.send.assert_awaited_once()
    adapter.send_multiple_images.assert_not_awaited()
    adapter.send_document.assert_not_awaited()
    wake_mock.assert_awaited_once()
    assert wake_mock.await_args is not None
    wake_text = wake_mock.await_args.kwargs["text"]
    assert "not auto-uploaded" in wake_text
    for path in staged_paths:
        assert path in wake_text


@pytest.mark.asyncio
async def test_notifier_wake_agent_skips_raw_artifacts_on_completed_receipt_and_legacy(
    kanban_home, tmp_path, monkeypatch,
):
    """notify+wake on completed (both receipt-backed pinned outputs and legacy
    pre-receipt events) must NOT dump raw PNGs/docs; outbox still settles and
    wake payload carries the durable artifact paths."""
    from hermes_cli import kanban_result_receipts as kbrr

    monkeypatch.setenv("HERMES_MEDIA_ALLOW_DIRS", str(tmp_path))

    chart = tmp_path / "fig2_eval.png"
    chart.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    legacy_chart = tmp_path / "legacy_plot.png"
    legacy_chart.write_bytes(b"\x89PNG\r\n\x1a\nfake2")

    with kbc.connect() as conn:
        receipt_tid = kb.create_task(conn, title="receipt completion", assignee="kepler")
        kbn.add_notify_sub(
            conn, task_id=receipt_tid, platform="telegram", chat_id="chat1",
            delivery_mode="notify+wake",
        )
        assert kb.complete_task(
            conn, receipt_tid, summary="Benchmarks done.",
            metadata={"artifacts": [str(chart)]},
        )
        receipt, = kbrr.list_result_receipts(conn, receipt_tid)
        pinned_path = receipt.manifest["artifacts"][0]["path"]

        legacy_tid = kb.create_task(conn, title="legacy completion", assignee="kepler")
        kbn.add_notify_sub(
            conn, task_id=legacy_tid, platform="telegram", chat_id="chat1",
            delivery_mode="notify+wake",
        )
        with kb.write_txn(conn):
            kb._append_event(
                conn, legacy_tid, "completed",
                {"summary": "Legacy done.", "artifacts": [str(legacy_chart)]},
            )

    assert Path(pinned_path).is_file()

    runner, adapter = _make_notifier_runner_and_adapter(tmp_path)
    wake_mock = AsyncMock()
    await _run_notifier_ticks(runner, wake_mock=wake_mock, ticks=3)

    assert adapter.send.await_count == 2
    adapter.send_multiple_images.assert_not_awaited()
    adapter.send_document.assert_not_awaited()
    assert wake_mock.await_count == 2
    wake_texts = [call.kwargs["text"] for call in wake_mock.await_args_list]
    assert any(pinned_path in txt and "not auto-uploaded" in txt for txt in wake_texts)
    assert any(str(legacy_chart) in txt and "not auto-uploaded" in txt for txt in wake_texts)

    with kbc.connect() as conn:
        ob = kbrr.get_outbox_entry(conn, receipt.completion_id)
        assert ob is not None and ob.status == "delivered"


@pytest.mark.asyncio
async def test_notifier_wake_only_passes_artifact_paths_without_passive_upload(
    kanban_home, tmp_path, monkeypatch,
):
    """wake-only mode skips both text ping and raw file upload while carrying
    pinned artifact paths in the wake text and settling the outbox."""
    from hermes_cli import kanban_result_receipts as kbrr

    monkeypatch.setenv("HERMES_MEDIA_ALLOW_DIRS", str(tmp_path))
    chart = tmp_path / "wake_only_chart.png"
    chart.write_bytes(b"\x89PNG\r\n\x1a\nfake")

    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="wake only chart", assignee="kepler")
        kbn.add_notify_sub(
            conn, task_id=tid, platform="telegram", chat_id="chat1",
            delivery_mode="wake",
        )
        assert kb.complete_task(
            conn, tid, summary="Finished.",
            metadata={"artifacts": [str(chart)]},
        )
        receipt, = kbrr.list_result_receipts(conn, tid)
        pinned_path = receipt.manifest["artifacts"][0]["path"]

    runner, adapter = _make_notifier_runner_and_adapter(tmp_path)
    wake_mock = AsyncMock()
    await _run_notifier_ticks(runner, wake_mock=wake_mock, ticks=3)

    adapter.send.assert_not_awaited()
    adapter.send_multiple_images.assert_not_awaited()
    adapter.send_document.assert_not_awaited()
    wake_mock.assert_awaited_once()
    assert wake_mock.await_args is not None
    wake_text = wake_mock.await_args.kwargs["text"]
    assert pinned_path in wake_text
    assert "not auto-uploaded" in wake_text

    with kbc.connect() as conn:
        ob = kbrr.get_outbox_entry(conn, receipt.completion_id)
        assert ob is not None and ob.status == "delivered"


@pytest.mark.asyncio
async def test_notifier_non_wake_direct_sub_keeps_uploading_artifacts(
    kanban_home, tmp_path, monkeypatch,
):
    """Non-wake direct-user subscriptions (delivery_mode='notify') continue
    uploading PNG artifacts directly on both review_requested and completed."""
    monkeypatch.setenv("HERMES_MEDIA_ALLOW_DIRS", str(tmp_path))
    chart = tmp_path / "direct_chart.png"
    chart.write_bytes(b"\x89PNG\r\n\x1a\nfake")

    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="direct user chart", assignee="kepler")
        kbn.add_notify_sub(
            conn, task_id=tid, platform="telegram", chat_id="chat1",
            delivery_mode="notify",
        )
        assert kb.complete_task(
            conn, tid, summary="Direct delivery.",
            metadata={"artifacts": [str(chart)]},
        )

    runner, adapter = _make_notifier_runner_and_adapter(tmp_path)
    wake_mock = AsyncMock()
    await _run_notifier_ticks(runner, wake_mock=wake_mock, ticks=3)

    adapter.send.assert_awaited_once()
    adapter.send_multiple_images.assert_awaited_once()
    wake_mock.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "event_kind,config_value,delivery_mode,expect_upload",
    [
        ("completed", False, "notify", False),
        ("completed", True, "notify+wake", True),
        ("review_requested", False, "notify", False),
        ("review_requested", True, "notify+wake", True),
    ],
)
async def test_notifier_passive_artifact_uploads_config_override(
    kanban_home, tmp_path, monkeypatch, event_kind, config_value, delivery_mode, expect_upload,
):
    """kanban.passive_artifact_uploads explicitly overrides the auto policy for
    both receipt-backed completions and unpinned review_requested handoffs."""
    monkeypatch.setenv("HERMES_MEDIA_ALLOW_DIRS", str(tmp_path))
    (kanban_home / "config.yaml").write_text(
        f"kanban:\n  passive_artifact_uploads: {'true' if config_value else 'false'}\n",
        encoding="utf-8",
    )
    chart = tmp_path / "override_chart.png"
    chart.write_bytes(b"\x89PNG\r\n\x1a\nfake")

    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="config override", assignee="kepler")
        kbn.add_notify_sub(
            conn, task_id=tid, platform="telegram", chat_id="chat1",
            delivery_mode=delivery_mode,
        )
        if event_kind == "completed":
            assert kb.complete_task(
                conn, tid, summary="Done.",
                metadata={"artifacts": [str(chart)]},
            )
        else:
            kb.claim_task(conn, tid)
            claimed = kb.get_task(conn, tid)
            assert claimed is not None
            assert kb.request_review(
                conn, tid, summary="Review ready.",
                metadata={"artifacts": [str(chart)]},
                expected_run_id=claimed.current_run_id,
            )

    runner, adapter = _make_notifier_runner_and_adapter(tmp_path)
    wake_mock = AsyncMock()
    await _run_notifier_ticks(runner, wake_mock=wake_mock, ticks=3)

    adapter.send.assert_awaited_once()
    if expect_upload:
        adapter.send_multiple_images.assert_awaited_once()
    else:
        adapter.send_multiple_images.assert_not_awaited()
    if delivery_mode == "notify+wake":
        wake_mock.assert_awaited_once()
        assert wake_mock.await_args is not None
        wake_text = wake_mock.await_args.kwargs["text"]
        assert "inspect and explain" in wake_text
        assert "not auto-uploaded" not in wake_text
    else:
        wake_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_notifier_wake_discovers_legacy_task_result_path_once(
    kanban_home, tmp_path, monkeypatch,
):
    """Legacy completed event whose artifact path lives only in task.result
    must suppress passive upload on notify+wake and carry that path once in wake."""
    monkeypatch.setenv("HERMES_MEDIA_ALLOW_DIRS", str(tmp_path))
    chart = tmp_path / "legacy_result_chart.png"
    chart.write_bytes(b"\x89PNG\r\n\x1a\nfake")

    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="legacy result path", assignee="kepler")
        kbn.add_notify_sub(
            conn, task_id=tid, platform="telegram", chat_id="chat1",
            delivery_mode="notify+wake",
        )
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET result = ? WHERE id = ?", (f"See chart: {chart}", tid))
            kb._append_event(conn, tid, "completed", {"summary": "Done"})

    runner, adapter = _make_notifier_runner_and_adapter(tmp_path)
    wake_mock = AsyncMock()
    await _run_notifier_ticks(runner, wake_mock=wake_mock, ticks=3)

    adapter.send.assert_awaited_once()
    adapter.send_multiple_images.assert_not_awaited()
    wake_mock.assert_awaited_once()
    assert wake_mock.await_args is not None
    wake_text = wake_mock.await_args.kwargs["text"]
    assert wake_text.count(str(chart)) == 1
    assert "not auto-uploaded" in wake_text


@pytest.mark.asyncio
async def test_notifier_wake_filters_missing_and_disallowed_unpinned_paths(
    kanban_home, tmp_path, monkeypatch,
):
    """Unpinned review/legacy payloads must not instruct the woken agent to
    inspect missing or policy-disallowed files."""
    allowed_dir = tmp_path / "allowed"
    allowed_dir.mkdir()
    monkeypatch.setenv("HERMES_MEDIA_ALLOW_DIRS", str(allowed_dir))

    good_chart = allowed_dir / "good.png"
    good_chart.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    missing_chart = allowed_dir / "missing.png"
    disallowed_secret = allowed_dir / ".env"
    disallowed_secret.write_text("SECRET=1\n", encoding="utf-8")

    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="filter check", assignee="kepler")
        kbn.add_notify_sub(
            conn, task_id=tid, platform="telegram", chat_id="chat1",
            delivery_mode="notify+wake",
        )
        with kb.write_txn(conn):
            kb._append_event(
                conn, tid, "review_requested",
                {
                    "summary": "Review ready.",
                    "artifacts": [str(good_chart), str(missing_chart), str(disallowed_secret)],
                },
            )

    runner, adapter = _make_notifier_runner_and_adapter(tmp_path)
    wake_mock = AsyncMock()
    await _run_notifier_ticks(runner, wake_mock=wake_mock, ticks=3)

    adapter.send.assert_awaited_once()
    adapter.send_multiple_images.assert_not_awaited()
    wake_mock.assert_awaited_once()
    assert wake_mock.await_args is not None
    wake_text = wake_mock.await_args.kwargs["text"]
    assert str(good_chart) in wake_text
    assert str(missing_chart) not in wake_text
    assert str(disallowed_secret) not in wake_text


@pytest.mark.asyncio
@pytest.mark.parametrize("error_kind", ["oserror", "config_backend_unavailable", "failed_config_read"])
async def test_notifier_rewinds_without_uploading_on_config_read_failure(
    kanban_home, tmp_path, monkeypatch, caplog, error_kind,
):
    """A config read error (OSError, ConfigBackendUnavailable, FailedConfigRead)
    must release the outbox lease, rewind the claim without uploading or waking,
    avoid logging raw exception/YAML text, and allow immediate re-collection on
    the very next tick once config recovers."""
    from gateway.config import Platform
    from gateway.kanban_watchers_notifier import _KanbanNotification, _notifier_collect
    from hermes_cli import kanban_result_receipts as kbrr
    from hermes_cli.config_backend import ConfigBackendUnavailable
    from hermes_cli.config_read_errors import FailedConfigRead

    monkeypatch.setenv("HERMES_MEDIA_ALLOW_DIRS", str(tmp_path))
    chart = tmp_path / "protected.png"
    chart.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    secret_marker = "sk-secret-yaml-line-9999"

    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="cfg read fail", assignee="kepler")
        kbn.add_notify_sub(
            conn, task_id=tid, platform="telegram", chat_id="chat1",
            delivery_mode="notify",
        )
        initial_cursor = int(kbn.list_notify_subs(conn, tid)[0]["last_event_id"])
        assert kb.complete_task(
            conn, tid, summary="Done.",
            metadata={"artifacts": [str(chart)]},
        )
        receipt, = kbrr.list_result_receipts(conn, tid)

    runner, adapter = _make_notifier_runner_and_adapter(tmp_path)
    deliveries = _notifier_collect(
        runner, kb, notifier_profile="default", gc_due=False, gc_retention_days=30,
    )
    assert len(deliveries) == 1

    notif = _KanbanNotification(
        runner, deliveries[0], platform_cls=Platform, sub_fail_counts=runner._kanban_sub_fail_counts,
    )
    from hermes_cli.config import load_config_readonly as _real_load_config_readonly
    failed_once = False

    def _broken_load():
        nonlocal failed_once
        if failed_once:
            return _real_load_config_readonly()
        failed_once = True
        if error_kind == "oserror":
            raise OSError(f"transient disk error: {secret_marker}")
        if error_kind == "config_backend_unavailable":
            raise ConfigBackendUnavailable(f"backend unavailable: {secret_marker}")
        return FailedConfigRead({}, error=OSError(f"parse failure: {secret_marker}"))

    wake_mock = AsyncMock()
    with caplog.at_level("WARNING"), \
         patch("hermes_cli.config.load_config_readonly", side_effect=_broken_load), \
         patch("gateway.wake.deliver_wake", new=wake_mock):
        await notif.deliver()

    adapter.send.assert_not_awaited()
    adapter.send_multiple_images.assert_not_awaited()
    adapter.send_document.assert_not_awaited()
    wake_mock.assert_not_awaited()
    assert secret_marker not in caplog.text, "raw config error details must not leak to logs"
    with kbc.connect() as conn:
        sub = kbn.list_notify_subs(conn, tid)[0]
        assert int(sub["last_event_id"]) == initial_cursor, "claim must be rewound for retry"
        ob = kbrr.get_outbox_entry(conn, receipt.completion_id)
        assert ob is not None and ob.status == "pending"
        assert secret_marker not in (ob.last_error or "")

    # Config recovers: the released outbox lease allows immediate re-collection on the next tick.
    recovered = _notifier_collect(
        runner, kb, notifier_profile="default", gc_due=False, gc_retention_days=30,
    )
    assert len(recovered) == 1, "released delivery lease must allow immediate retry"
    with patch("gateway.wake.deliver_wake", new=wake_mock):
        await _KanbanNotification(
            runner, recovered[0], platform_cls=Platform, sub_fail_counts=runner._kanban_sub_fail_counts,
        ).deliver()
    adapter.send.assert_awaited_once()
    adapter.send_multiple_images.assert_awaited_once()
    with kbc.connect() as conn:
        ob = kbrr.get_outbox_entry(conn, receipt.completion_id)
        assert ob is not None and ob.status == "delivered"


@pytest.mark.asyncio
async def test_notifier_wake_only_and_blocked_succeed_when_policy_config_unreadable(
    kanban_home, tmp_path, monkeypatch,
):
    """Unreadable upload policy must never block wake-only completions or
    text-only blocked alerts where passive file upload is not possible."""
    from gateway.config import Platform
    from gateway.kanban_watchers_notifier import _KanbanNotification, _notifier_collect
    from hermes_cli import kanban_result_receipts as kbrr
    from hermes_cli.config_backend import ConfigBackendUnavailable

    monkeypatch.setenv("HERMES_MEDIA_ALLOW_DIRS", str(tmp_path))
    chart = tmp_path / "wake_ok.png"
    chart.write_bytes(b"\x89PNG\r\n\x1a\nfake")

    with kbc.connect() as conn:
        wake_tid = kb.create_task(conn, title="wake only resilient", assignee="kepler")
        kbn.add_notify_sub(
            conn, task_id=wake_tid, platform="telegram", chat_id="chat1",
            delivery_mode="wake",
        )
        assert kb.complete_task(
            conn, wake_tid, summary="Done.",
            metadata={"artifacts": [str(chart)]},
        )
        receipt, = kbrr.list_result_receipts(conn, wake_tid)

        blocked_tid = kb.create_task(conn, title="blocked alert", assignee="kepler")
        kbn.add_notify_sub(
            conn, task_id=blocked_tid, platform="telegram", chat_id="chat1",
            delivery_mode="notify",
        )
        kb.block_task(conn, blocked_tid, reason="needs input")

    runner, adapter = _make_notifier_runner_and_adapter(tmp_path)
    deliveries = _notifier_collect(
        runner, kb, notifier_profile="default", gc_due=False, gc_retention_days=30,
    )
    assert len(deliveries) == 2

    notifs = [
        _KanbanNotification(
            runner, item, platform_cls=Platform, sub_fail_counts=runner._kanban_sub_fail_counts,
        )
        for item in deliveries
    ]
    wake_mock = AsyncMock()
    with patch(
        "gateway.kanban_watchers_notifier._passive_artifact_uploads_allowed",
        side_effect=ConfigBackendUnavailable("backend down"),
    ), patch("gateway.wake.deliver_wake", new=wake_mock):
        for n in notifs:
            await n.deliver()

    wake_mock.assert_awaited_once()
    adapter.send.assert_awaited_once()
    adapter.send_multiple_images.assert_not_awaited()
    with kbc.connect() as conn:
        ob = kbrr.get_outbox_entry(conn, receipt.completion_id)
        assert ob is not None and ob.status == "delivered"


@pytest.mark.asyncio
async def test_notifier_malformed_artifact_path_does_not_abort_wake_or_tick(
    kanban_home, tmp_path, monkeypatch,
):
    """A malformed path (e.g. embedded NUL) in review artifacts must be skipped
    individually so valid artifacts, the wake, and sibling subscriptions still deliver."""
    monkeypatch.setenv("HERMES_MEDIA_ALLOW_DIRS", str(tmp_path))
    good_chart = tmp_path / "valid_chart.png"
    good_chart.write_bytes(b"\x89PNG\r\n\x1a\nfake")

    with kbc.connect() as conn:
        tid1 = kb.create_task(conn, title="malformed path task", assignee="kepler")
        kbn.add_notify_sub(
            conn, task_id=tid1, platform="telegram", chat_id="chat1",
            delivery_mode="notify+wake",
        )
        with kb.write_txn(conn):
            kb._append_event(
                conn, tid1, "review_requested",
                {"summary": "Ready", "artifacts": ["~\x00bad.png", str(good_chart)]},
            )
        tid2 = kb.create_task(conn, title="sibling task", assignee="kepler")
        kbn.add_notify_sub(
            conn, task_id=tid2, platform="telegram", chat_id="chat1",
            delivery_mode="notify+wake",
        )
        kb.block_task(conn, tid2, reason="sibling block")

    runner, adapter = _make_notifier_runner_and_adapter(tmp_path)
    wake_mock = AsyncMock()
    await _run_notifier_ticks(runner, wake_mock=wake_mock, ticks=3)

    assert adapter.send.await_count == 2
    assert wake_mock.await_count == 2
    wake_texts = [call.kwargs["text"] for call in wake_mock.await_args_list]
    assert any(str(good_chart) in txt for txt in wake_texts)
    assert any(tid2 in txt for txt in wake_texts)


@pytest.mark.asyncio
async def test_notifier_repeated_review_reusing_filename_deduplicates_scratch_original(
    kanban_home, tmp_path, monkeypatch,
):
    """When Round 2 review reuses the same scratch filename (staged as plot_1.png),
    the wake must list only the durable staged copy and not the scratch original."""
    from hermes_cli import kanban_db_workspace as kbw

    monkeypatch.setenv("HERMES_MEDIA_ALLOW_DIRS", str(tmp_path))

    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="two review rounds", assignee="kepler")
        kbn.add_notify_sub(
            conn, task_id=tid, platform="telegram", chat_id="chat1",
            delivery_mode="notify+wake",
        )
        task_obj = kb.get_task(conn, tid)
        assert task_obj is not None
        ws = kbw.resolve_workspace(task_obj)
        kbw.set_workspace_path(conn, tid, ws)
        scratch = ws / "plot.png"
        scratch.write_bytes(b"\x89PNG\r\n\x1a\nround1")

        # Round 1 review stages plot.png -> attachments/<tid>/plot.png
        kb.claim_task(conn, tid)
        run1 = kb.get_task(conn, tid)
        assert run1 is not None
        assert kb.request_review(
            conn, tid, summary=f"Round 1 ready: {scratch}",
            metadata={"artifacts": [str(scratch)]},
            expected_run_id=run1.current_run_id,
        )
        # Rework requested -> Round 2 overwrites scratch plot.png and stages as plot_1.png
        rev1 = kb.claim_review_task(conn, tid)
        assert rev1 is not None
        ok, _ = kb.request_changes(conn, tid, reason="fix axis", expected_run_id=rev1.current_run_id)
        assert ok
        scratch.write_bytes(b"\x89PNG\r\n\x1a\nround2")
        run2 = kb.claim_task(conn, tid)
        assert run2 is not None
        assert kb.request_review(
            conn, tid, summary=f"Round 2 ready: {scratch}",
            metadata={"artifacts": [str(scratch)]},
            expected_run_id=run2.current_run_id,
        )
        review_events = [e for e in kb.list_events(conn, tid) if e.kind == "review_requested"]
        assert len(review_events) == 2
        round2_payload = review_events[-1].payload
        assert round2_payload is not None
        round2_staged = round2_payload["artifacts"][0]
        assert round2_staged.endswith("plot_1.png")
        # Advance cursor past Round 1 + changes_requested so we inspect Round 2 cleanly.
        kbn.advance_notify_cursor(
            conn, task_id=tid, platform="telegram", chat_id="chat1",
            new_cursor=review_events[-1].id - 1,
        )

    runner, adapter = _make_notifier_runner_and_adapter(tmp_path)
    wake_mock = AsyncMock()
    await _run_notifier_ticks(runner, wake_mock=wake_mock, ticks=3)

    adapter.send.assert_awaited_once()
    adapter.send_multiple_images.assert_not_awaited()
    wake_mock.assert_awaited_once()
    assert wake_mock.await_args is not None
    wake_text = wake_mock.await_args.kwargs["text"]
    assert f"- {round2_staged}" in wake_text
    assert f"- {scratch}" not in wake_text


@pytest.mark.asyncio
async def test_notifier_wake_lists_all_21_handoff_artifacts_without_truncation(
    kanban_home, tmp_path, monkeypatch,
):
    """A handoff with 21 validated artifacts outside managed scratch must list
    all 21 paths in the wake payload with zero silent truncation."""
    monkeypatch.setenv("HERMES_MEDIA_ALLOW_DIRS", str(tmp_path))
    files = []
    for i in range(21):
        p = tmp_path / f"fig_{i:02d}.png"
        p.write_bytes(b"\x89PNG\r\n\x1a\nfake")
        files.append(str(p))

    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="21 charts", assignee="kepler")
        kbn.add_notify_sub(
            conn, task_id=tid, platform="telegram", chat_id="chat1",
            delivery_mode="notify+wake",
        )
        with kb.write_txn(conn):
            kb._append_event(
                conn, tid, "review_requested",
                {"summary": "All 21 charts ready.", "artifacts": files},
            )

    runner, adapter = _make_notifier_runner_and_adapter(tmp_path)
    wake_mock = AsyncMock()
    await _run_notifier_ticks(runner, wake_mock=wake_mock, ticks=3)

    adapter.send_multiple_images.assert_not_awaited()
    wake_mock.assert_awaited_once()
    assert wake_mock.await_args is not None
    wake_text = wake_mock.await_args.kwargs["text"]
    for fpath in files:
        assert fpath in wake_text


@pytest.mark.asyncio
async def test_notifier_non_push_adapter_wake_notes_not_auto_uploaded_even_when_override_true(
    kanban_home, tmp_path, monkeypatch,
):
    """A non-push adapter skips passive sends on notify+wake even when
    kanban.passive_artifact_uploads is true, so its wake text must still note
    that artifacts were not auto-uploaded and carry the inspect instruction."""
    from gateway.config import Platform

    monkeypatch.setenv("HERMES_MEDIA_ALLOW_DIRS", str(tmp_path))
    (kanban_home / "config.yaml").write_text(
        "kanban:\n  passive_artifact_uploads: true\n",
        encoding="utf-8",
    )
    chart = tmp_path / "api_chart.png"
    chart.write_bytes(b"\x89PNG\r\n\x1a\nfake")

    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="api_server wake", assignee="kepler")
        kbn.add_notify_sub(
            conn, task_id=tid, platform="api_server", chat_id="sess-1",
            delivery_mode="notify+wake",
        )
        assert kb.complete_task(
            conn, tid, summary="Done.",
            metadata={"artifacts": [str(chart)]},
        )

    runner, adapter = _make_notifier_runner_and_adapter(tmp_path)
    adapter.name = "api_server"
    adapter.supports_async_delivery = False
    runner.adapters = {Platform.API_SERVER: adapter}
    wake_mock = AsyncMock()
    await _run_notifier_ticks(runner, wake_mock=wake_mock, ticks=3)

    adapter.send.assert_not_awaited()
    adapter.send_multiple_images.assert_not_awaited()
    wake_mock.assert_awaited_once()
    assert wake_mock.await_args is not None
    wake_text = wake_mock.await_args.kwargs["text"]
    assert "not auto-uploaded" in wake_text
    assert "inspect and explain" in wake_text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "launch_val,sub_val,expect_upload",
    [
        (True, False, False),
        (False, True, True),
    ],
)
async def test_notifier_multiplex_passive_artifact_policy_uses_subscriber_profile_config(
    kanban_home, tmp_path, monkeypatch, launch_val, sub_val, expect_upload,
):
    """Under multiplex_profiles, kanban.passive_artifact_uploads must be read
    from the subscriber profile's config inside owner_scope, not the launch profile."""
    from gateway.config import Platform

    monkeypatch.setenv("HERMES_MEDIA_ALLOW_DIRS", str(tmp_path))
    (kanban_home / "config.yaml").write_text(
        f"kanban:\n  passive_artifact_uploads: {'true' if launch_val else 'false'}\n",
        encoding="utf-8",
    )
    sub_home = kanban_home / "profiles" / "sub-prof"
    sub_home.mkdir(parents=True)
    (sub_home / "config.yaml").write_text(
        f"kanban:\n  passive_artifact_uploads: {'true' if sub_val else 'false'}\n",
        encoding="utf-8",
    )

    chart = tmp_path / "multiplex_chart.png"
    chart.write_bytes(b"\x89PNG\r\n\x1a\nfake")

    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="multiplex chart", assignee="kepler")
        kbn.add_notify_sub(
            conn, task_id=tid, platform="telegram", chat_id="chat1",
            delivery_mode="notify", notifier_profile="sub-prof",
        )
        assert kb.complete_task(
            conn, tid, summary="Done.",
            metadata={"artifacts": [str(chart)]},
        )

    runner, primary_adapter = _make_notifier_runner_and_adapter(tmp_path)
    _, sub_adapter = _make_notifier_runner_and_adapter(tmp_path)
    runner._active_profile_name = lambda: "default"
    runner.adapters = {Platform.TELEGRAM: primary_adapter}
    runner.config = SimpleNamespace(multiplex_profiles=True, profile_routes=[])  # type: ignore[assignment]
    runner._profile_adapters = {"sub-prof": {Platform.TELEGRAM: sub_adapter}}
    runner._authorization_adapter = (
        lambda platform, profile=None: sub_adapter if profile == "sub-prof" else primary_adapter
    )
    runner._resolve_profile_home_for_source = lambda source: sub_home

    wake_mock = AsyncMock()
    await _run_notifier_ticks(runner, wake_mock=wake_mock, ticks=3)

    sub_adapter.send.assert_awaited_once()
    primary_adapter.send.assert_not_awaited()
    if expect_upload:
        sub_adapter.send_multiple_images.assert_awaited_once()
    else:
        sub_adapter.send_multiple_images.assert_not_awaited()

# ---------------------------------------------------------------------------
# Migration backfill: pre-delivery_mode gateway subscriptions keep active wake.
#
# Before the delivery_mode column existed, the notifier woke the originating
# session unconditionally whenever the task carried a session_id — so every
# pre-existing gateway subscription had de facto active wake. The column's
# 'notify' DEFAULT alone would silently disable that on upgrade. The migration
# backfills first-add rows: gateway platforms -> 'notify+wake', tui -> 'notify'.
# ---------------------------------------------------------------------------

def test_migration_backfills_legacy_gateway_subs_to_notify_wake(kanban_home):
    from hermes_cli.kanban_db_connect import _migrate_add_optional_columns

    with kbc.connect() as conn:
        task_id = kb.create_task(conn, title="legacy sub upgrade")
        # Simulate a pre-delivery_mode database: drop the column entirely,
        # then insert legacy-shaped rows (one gateway, one tui).
        conn.execute("ALTER TABLE kanban_notify_subs DROP COLUMN delivery_mode")
        conn.execute(
            "INSERT INTO kanban_notify_subs "
            "(task_id, platform, chat_id, thread_id, created_at) "
            "VALUES (?, 'telegram', 'legacy-chat', '', 1)",
            (task_id,),
        )
        conn.execute(
            "INSERT INTO kanban_notify_subs "
            "(task_id, platform, chat_id, thread_id, created_at) "
            "VALUES (?, 'tui', 'tui-session-1', '', 1)",
            (task_id,),
        )
        # Re-run the idempotent migration: first-add of delivery_mode must
        # backfill gateway rows to notify+wake and leave tui rows on notify.
        _migrate_add_optional_columns(conn)
        rows = {
            r["platform"]: r["delivery_mode"]
            for r in conn.execute(
                "SELECT platform, delivery_mode FROM kanban_notify_subs "
                "WHERE task_id = ?",
                (task_id,),
            )
        }
    assert rows["telegram"] == "notify+wake", (
        "Legacy gateway subscription lost active wake across the upgrade"
    )
    assert rows["tui"] == "notify"

def test_migration_backfill_runs_only_on_first_add(kanban_home):
    from hermes_cli.kanban_db_connect import _migrate_add_optional_columns

    with kbc.connect() as conn:
        task_id = kb.create_task(conn, title="explicit downgrade survives")
        kbn.add_notify_sub(
            conn,
            task_id=task_id,
            platform="telegram",
            chat_id="chat-x",
            delivery_mode="notify",
        )
        # Column already exists -> re-running the migration must NOT touch
        # the user's explicit 'notify' choice.
        _migrate_add_optional_columns(conn)
        row = conn.execute(
            "SELECT delivery_mode FROM kanban_notify_subs WHERE task_id = ?",
            (task_id,),
        ).fetchone()
    assert row["delivery_mode"] == "notify"

# ---------------------------------------------------------------------------
# Issue #73030: _inherit_notify_subs (link_tasks / decompose path) must copy
# EVERY routing column — chat_type, user_id_alt, delivery_mode, and
# delivery_metadata. Before the fix it copied only platform/chat/thread/user/
# profile, so a DM-originated child completion fell back to chat_type='group'
# and woke a fresh group-scoped session instead of the originating DM, and
# Telegram DM-topic subs lost their persisted reply-fallback metadata.
# ---------------------------------------------------------------------------

def _add_full_parent_sub(kb, conn, parent):
    kbn.add_notify_sub(
        conn, task_id=parent, platform="telegram", chat_id="chat1",
        thread_id="topic1", user_id="user1", user_id_alt="alt-1",
        chat_type="dm", notifier_profile="default",
        delivery_mode="notify+wake",
        delivery_metadata={"reply_fallback": "general", "topic_name": "ops"},
    )

def _assert_full_inherited_sub(subs):
    assert len(subs) == 1
    s = subs[0]
    assert s["platform"] == "telegram"
    assert s["chat_id"] == "chat1"
    assert s["thread_id"] == "topic1"
    assert s["user_id"] == "user1"
    assert s["user_id_alt"] == "alt-1", "user_id_alt dropped during inheritance"
    assert s["chat_type"] == "dm", (
        "chat_type dropped during inheritance — wake would key to a "
        "group-scoped session instead of the originating DM (issue #73030)"
    )
    assert s["delivery_mode"] == "notify+wake"
    md = s["delivery_metadata"]
    assert md and md.get("reply_fallback") == "general", (
        "delivery_metadata dropped during inheritance (issue #73030)"
    )

def test_link_tasks_inherits_all_routing_columns(kanban_home):
    import hermes_cli.kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_notify as kbn

    conn = kbc.connect()
    try:
        parent = kb.create_task(conn, title="root", assignee=None)
        _add_full_parent_sub(kb, conn, parent)
        # Pre-existing child, linked after the fact — exercises
        # _inherit_notify_subs directly (not the create_task parents path).
        child = kb.create_task(conn, title="existing child", assignee="w1")
        kb.link_tasks(conn, parent, child)
        subs = kbn.list_notify_subs(conn, child)
    finally:
        conn.close()
    _assert_full_inherited_sub(subs)

def test_create_with_parents_inherits_delivery_metadata(kanban_home):
    import hermes_cli.kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_notify as kbn

    conn = kbc.connect()
    try:
        parent = kb.create_task(conn, title="root", assignee=None)
        _add_full_parent_sub(kb, conn, parent)
        child = kb.create_task(
            conn, title="graph child", assignee="w1", parents=[parent],
        )
        subs = kbn.list_notify_subs(conn, child)
    finally:
        conn.close()
    _assert_full_inherited_sub(subs)

# ---------------------------------------------------------------------------
# Stale done-subscription GC (purge_stale_done_notify_subs)
# ---------------------------------------------------------------------------

def _make_done_task_with_sub(kb, conn, *, title, chat_id):
    tid = kb.create_task(conn, title=title, assignee="worker1")
    kbn.add_notify_sub(
        conn, task_id=tid, platform="telegram", chat_id=chat_id,
        notifier_profile="default",
    )
    assert kb.complete_task(conn, tid, summary="done")
    from hermes_cli import kanban_result_receipts as receipts
    receipt, = receipts.list_result_receipts(conn, tid)
    receipts.mark_outbox_delivered(conn, [receipt.completion_id], tid, platform='telegram', chat_id=chat_id)
    return tid

def _backdate_task(kb, conn, tid, *, days):
    """Push a task's entire event history + completion into the past."""
    past = int(__import__("time").time()) - days * 86400
    with kb.write_txn(conn):
        conn.execute(
            "UPDATE task_events SET created_at = ? WHERE task_id = ?",
            (past, tid),
        )
        conn.execute(
            "UPDATE tasks SET completed_at = ?, created_at = ? WHERE id = ?",
            (past, past, tid),
        )

def test_gc_purges_stale_done_sub_keeps_fresh_one(kanban_home):
    import hermes_cli.kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_notify as kbn

    conn = kbc.connect()
    try:
        stale = _make_done_task_with_sub(kb, conn, title="old done", chat_id="c-stale")
        fresh = _make_done_task_with_sub(kb, conn, title="new done", chat_id="c-fresh")
        _backdate_task(kb, conn, stale, days=45)

        purged = kbn.purge_stale_done_notify_subs(conn, max_age_days=30)

        assert purged == 1
        assert kbn.list_notify_subs(conn, stale) == []
        # A done task inside the retention window keeps its subscription —
        # it may still be reopened for review corrections.
        assert len(kbn.list_notify_subs(conn, fresh)) == 1
    finally:
        conn.close()

def test_gc_honors_configured_retention_days(kanban_home):
    import hermes_cli.kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_notify as kbn
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    # The watcher reads kanban.done_sub_retention_days from config; the
    # shipped default must exist and drive the sweep when passed through.
    default_days = DEFAULT_CONFIG["kanban"]["done_sub_retention_days"]
    assert isinstance(default_days, int) and default_days > 0

    conn = kbc.connect()
    try:
        tid = _make_done_task_with_sub(kb, conn, title="ten days old", chat_id="c-10d")
        _backdate_task(kb, conn, tid, days=10)

        # Under the shipped default (>= 30d) a 10-day-old done task is fresh.
        assert kbn.purge_stale_done_notify_subs(conn, max_age_days=default_days) == 0
        assert len(kbn.list_notify_subs(conn, tid)) == 1

        # A tighter user-configured retention purges the same row.
        assert kbn.purge_stale_done_notify_subs(conn, max_age_days=7) == 1
        assert kbn.list_notify_subs(conn, tid) == []

        # Zero (and below) disables the sweep entirely.
        tid2 = _make_done_task_with_sub(kb, conn, title="ancient", chat_id="c-anc")
        _backdate_task(kb, conn, tid2, days=3650)
        assert kbn.purge_stale_done_notify_subs(conn, max_age_days=0) == 0
        assert len(kbn.list_notify_subs(conn, tid2)) == 1
    finally:
        conn.close()

def test_gc_spares_reopened_task_even_when_old(kanban_home):
    import hermes_cli.kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_notify as kbn

    conn = kbc.connect()
    try:
        tid = _make_done_task_with_sub(kb, conn, title="reopened", chat_id="c-reopen")
        _backdate_task(kb, conn, tid, days=90)
        # Reopen: the task leaves ``done``, so even with an ancient event
        # history the GC must not touch its subscription.
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status = 'ready' WHERE id = ?", (tid,))
            kb._append_event(conn, tid, "status", {"status": "ready"})
        # Backdate the reopen event too — status alone must protect it.
        _backdate_task(kb, conn, tid, days=90)

        assert kbn.purge_stale_done_notify_subs(conn, max_age_days=30) == 0
        assert len(kbn.list_notify_subs(conn, tid)) == 1
    finally:
        conn.close()

def _set_task_status(kb, conn, tid, status):
    """Force a task into ``status`` with a matching status event."""
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET status = ? WHERE id = ?", (status, tid))
        kb._append_event(conn, tid, "status", {"status": status})

def test_gc_purges_blocked_task_that_never_done(kanban_home):
    import hermes_cli.kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_notify as kbn

    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="stuck blocked", assignee="worker1")
        kbn.add_notify_sub(
            conn, task_id=tid, platform="telegram", chat_id="c-blocked",
            notifier_profile="default",
        )
        _set_task_status(kb, conn, tid, "blocked")
        _backdate_task(kb, conn, tid, days=45)

        purged = kbn.purge_stale_done_notify_subs(conn, max_age_days=30)

        assert purged == 1
        assert kbn.list_notify_subs(conn, tid) == []
    finally:
        conn.close()
