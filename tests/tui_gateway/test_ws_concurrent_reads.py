"""The WS concurrent-read lane (#134889 GW-18 review): waiting context reads stay bounded, a server
shutdown or client hang-up never waits for reads that have not started, and a reply the read lane
cannot send never cancels the control handler the serial lane is running.

The real ``handle_ws`` dispatcher; only ``_dispatch_request`` is a gated async stand-in.
"""
import asyncio
import json

import pytest

from tui_gateway import server
from tui_gateway import ws as ws_mod


class Socket:
    def __init__(self):
        self.inbound = asyncio.Queue()
        self.received = 0
        self.sent = []
        self.fail_ids = set()

    async def accept(self):
        pass

    async def send_text(self, line):
        frame = json.loads(line)
        if frame.get("id") in self.fail_ids:
            raise RuntimeError("peer gone")
        self.sent.append(frame)

    async def receive_text(self):
        item = await self.inbound.get()
        if item is None:
            raise ws_mod._WebSocketDisconnect()
        self.received += 1
        return json.dumps(item)

    async def close(self):
        pass


@pytest.fixture
def rig(monkeypatch):
    gates, log = {}, []

    async def dispatch(authority, req, method, transport):
        log.append(f"start:{req['id']}")
        try:
            gate = gates.get(method)
            if gate is not None:
                await gate.wait()
        except asyncio.CancelledError:
            log.append(f"cancelled:{req['id']}")
            raise
        log.append(f"done:{req['id']}")
        return {"jsonrpc": "2.0", "id": req["id"], "result": {}}

    monkeypatch.setattr(ws_mod, "_dispatch_request", dispatch)
    monkeypatch.setattr(ws_mod, "_start_backend_liveness", lambda: None)
    monkeypatch.setattr(server, "_ensure_skin_watcher", lambda: None)
    monkeypatch.setattr(server, "_ensure_lease_watcher", lambda: None)
    monkeypatch.setattr(server, "_WS_ORPHAN_REAP_GRACE_S", 0)
    monkeypatch.setattr(server, "_close_sessions_for_transport", lambda transport, end_reason: (log.append("teardown"), (0, 0))[1])
    return Socket(), gates, log


@pytest.fixture
def owner(monkeypatch):
    """The socket is bound to a session authority with one restored session, ``live``."""
    class Owner:
        authority = type("Authority", (), {"sessions": {"live": object()}})()
        actor = type("Actor", (), {"profile_id": "home"})()
        host_scoped = False

        def awaits_profile_start(self, req, held=()):
            return None

        def serving_connection(self, params):
            return self

        async def close(self):
            pass

    monkeypatch.setattr(ws_mod, "_authority_connection", lambda *a: Owner())
    monkeypatch.setattr(server, "_skin_home_for", lambda profile_id: None)


@pytest.fixture
def lanes(monkeypatch):
    """The socket's dispatch lanes, captured as ``handle_ws`` builds them (ordering checkpoints)."""
    built = []

    class Recorded(ws_mod._WSDispatchLanes):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            built.append(self)

    monkeypatch.setattr(ws_mod, "_WSDispatchLanes", Recorded)
    return built


async def serial_lane_holds(lanes, head, queued):
    """Checkpoint: the serial lane is inside *head*'s handler with *queued* frames still waiting
    behind it, i.e. the dispatcher has not taken them."""
    return await settle(lambda: bool(lanes) and (lanes[0].active_serial_req or (None,))[0] == head
                        and lanes[0].pending.qsize() == queued)


def rpc(req_id, method="session.context_breakdown", **params):
    return {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}


async def settle(predicate, timeout=5.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            return False
        await asyncio.sleep(0.01)
    return True


@pytest.mark.asyncio
async def test_waiting_context_reads_keep_reader_backpressure(rig):
    sock, gates, log = rig
    gates["session.context_breakdown"] = release = asyncio.Event()
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    burst = ws_mod._WS_DISPATCH_QUEUE_MAX * 4
    for n in range(burst):
        sock.inbound.put_nowait(rpc(n))
    try:
        # A bounded reader parks with frames unread; give it every chance to drain them all.
        assert not await settle(lambda: sock.inbound.empty(), timeout=2.0)
        bound = ws_mod._WS_DISPATCH_QUEUE_MAX + ws_mod._WS_CONCURRENT_READ_LIMIT + ws_mod._WS_WAITING_READ_LIMIT + 2
        assert sock.received <= bound, (sock.received, bound)
        assert sum(entry.startswith("start:") for entry in log) == ws_mod._WS_CONCURRENT_READ_LIMIT
    finally:
        release.set()
    assert await settle(lambda: sock.inbound.empty())
    sock.inbound.put_nowait(None)
    await asyncio.wait_for(task, 30)
    assert len(sock.sent) == burst + 1  # gateway.ready + one reply per read


@pytest.mark.asyncio
async def test_server_shutdown_does_not_wait_for_a_running_context_read(rig):
    sock, gates, log = rig
    gates["session.context_breakdown"] = release = asyncio.Event()
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    sock.inbound.put_nowait(rpc(1))
    try:
        assert await settle(lambda: "start:1" in log)
        task.cancel()
        done, _ = await asyncio.wait({task}, timeout=5)
        assert task in done, "socket shutdown still waits for the slow context read"
        assert "cancelled:1" in log
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_hang_up_drops_reads_that_never_started(rig):
    sock, gates, log = rig
    gates["session.context_breakdown"] = release = asyncio.Event()
    limit = ws_mod._WS_CONCURRENT_READ_LIMIT
    total = limit + 4
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    for n in range(total):
        sock.inbound.put_nowait(rpc(n))
    assert await settle(lambda: sock.received == total and sum(e.startswith("start:") for e in log) == limit)
    sock.inbound.put_nowait(None)
    assert not await settle(lambda: "teardown" in log, timeout=2.0), "teardown ran under a started read"
    release.set()
    await asyncio.wait_for(task, 10)
    assert sorted(e for e in log if e.startswith("start:")) == sorted(f"start:{i}" for i in range(limit))
    assert log[-1] == "teardown"


@pytest.mark.asyncio
async def test_a_failed_read_reply_does_not_cancel_the_running_control(rig):
    """The serial lane's handler (a submit, an interrupt, a mutate) finishes; then the link ends."""
    sock, gates, log = rig
    gates["prompt.submit"] = release = asyncio.Event()
    gates["session.context_breakdown"] = read_gate = asyncio.Event()
    sock.fail_ids.add("read")
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    sock.inbound.put_nowait(rpc("read"))
    assert await settle(lambda: "start:read" in log)
    sock.inbound.put_nowait(rpc("submit", "prompt.submit"))
    assert await settle(lambda: "start:submit" in log)
    read_gate.set()  # the read's reply now fails while the submit is mid-await
    assert await settle(lambda: "done:read" in log)
    assert not await settle(lambda: task.done(), timeout=2.0), "the link ended under the running control"
    release.set()
    await asyncio.wait_for(task, 10)
    assert "cancelled:submit" not in log and "done:submit" in log
    assert log[-1] == "teardown"


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["session.transcript", "session.account_usage", "model.options", "profiles.list", "session.list"])
async def test_a_slow_stored_read_never_holds_an_interrupt(rig, method):
    """A picker paging a long stored transcript must not queue the socket's interrupt behind it (#150091).
    The picker's on-demand usage read (``model.options`` + ``picker_usage``) must not hold a model switch."""
    sock, gates, log = rig
    gates[method] = release = asyncio.Event()
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    read = rpc(1, method)
    if method == "model.options":
        read["params"] = {"picker_usage": True}
    sock.inbound.put_nowait(read)
    sock.inbound.put_nowait(rpc(2, "session.mutate" if method == "model.options" else "session.interrupt"))
    sock.inbound.put_nowait(rpc(3, "prompt.submit"))
    try:
        assert await settle(lambda: "done:2" in log and "done:3" in log), log
        assert "done:1" not in log
    finally:
        release.set()
    sock.inbound.put_nowait(None)
    await asyncio.wait_for(task, 30)


# Desktop's post-create burst, in the order it sends it, right before the chat's first prompt.submit.
DESKTOP_BURST = ("subagent.list", "process.list", "config.get", "commands.catalog",
                 "model.options", "complete.path", "session.active_list")


@pytest.mark.asyncio
async def test_a_slow_read_burst_never_delays_the_prompt_submit_behind_it(rig, owner):
    """Every read of the burst hangs (a loaded gateway: catalog and model list took ~3 s each);
    the prompt the user sent after it still starts at once, and the reads all still answer."""
    sock, gates, log = rig
    release = asyncio.Event()
    for method in DESKTOP_BURST:
        gates[method] = release
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    for n, method in enumerate(DESKTOP_BURST):
        sock.inbound.put_nowait(rpc(f"r{n}", method, session_id="live"))
    sock.inbound.put_nowait(rpc("submit", "prompt.submit"))
    try:
        assert await settle(lambda: "done:submit" in log), log
        assert not any(e.startswith("done:r") for e in log)
    finally:
        release.set()
    assert await settle(lambda: sum(e.startswith("done:r") for e in log) == len(DESKTOP_BURST)), log
    sock.inbound.put_nowait(None)
    await asyncio.wait_for(task, 30)


@pytest.mark.asyncio
async def test_a_control_read_finishes_before_the_pause_sent_after_it(rig, lanes):
    """``session.control.read`` can save the goal it loaded (an expired wait cleared on read), and its
    reply repaints a client's loop state: run beside a later ``/loop pause`` it would undo the
    persisted pause or repaint 'active' over it. It stays in arrival order with the writes."""
    sock, gates, log = rig
    gates["session.control.read"] = release = asyncio.Event()
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    sock.inbound.put_nowait(rpc("read", "session.control.read"))
    sock.inbound.put_nowait(rpc("pause", "command.dispatch"))
    try:
        assert await serial_lane_holds(lanes, "read", queued=1), log
    finally:
        release.set()
    assert await settle(lambda: "done:pause" in log), log
    assert log.index("done:read") < log.index("start:pause")
    sock.inbound.put_nowait(None)
    await asyncio.wait_for(task, 30)


@pytest.mark.asyncio
async def test_concurrent_read_limit_is_four_and_runs_safe_reads_in_parallel(rig):
    assert ws_mod._WS_CONCURRENT_READ_LIMIT == 4
    assert "model.options" not in ws_mod._WS_CONCURRENT_READ_METHODS
    assert {"profiles.list", "session.list"} <= ws_mod._WS_CONCURRENT_READ_METHODS
    sock, gates, log = rig
    release = asyncio.Event()
    for method in ("profiles.list", "session.list"):
        gates[method] = release
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    methods = ["profiles.list", "session.list", "profiles.list", "session.list"]
    for idx, method in enumerate(methods):
        sock.inbound.put_nowait(rpc(idx, method))
    try:
        assert await settle(lambda: sum(e.startswith("start:") for e in log) == 4), log
    finally:
        release.set()
    sock.inbound.put_nowait(None)
    await asyncio.wait_for(task, 30)
    assert len(sock.sent) == 5  # gateway.ready + 4 replies


@pytest.mark.asyncio
async def test_model_options_stays_serialized_against_config_set(rig):
    """model.options probes custom providers and can rewrite config.yaml, so it must serialize with config.set."""
    sock, gates, log = rig
    gates["model.options"] = release = asyncio.Event()
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    sock.inbound.put_nowait(rpc("opts", "model.options"))
    sock.inbound.put_nowait(rpc("cfg", "config.set"))
    try:
        assert await settle(lambda: "start:opts" in log)
        # config.set MUST NOT overtake an in-flight model.options.
        assert not await settle(lambda: "start:cfg" in log, timeout=0.3), log
    finally:
        release.set()
    assert await settle(lambda: "done:cfg" in log)
    assert log.index("done:opts") < log.index("start:cfg"), log
    sock.inbound.put_nowait(None)
    await asyncio.wait_for(task, 30)


@pytest.mark.asyncio
async def test_session_list_with_title_stays_serialized_while_plain_session_list_is_concurrent(rig):
    """session.list(title=...) can commit legacy adoption and must serialize; plain session.list stays concurrent."""
    sock, gates, log = rig
    gates["session.list"] = release = asyncio.Event()
    task = asyncio.create_task(ws_mod.handle_ws(sock))

    # 1. Titled session.list blocks following serial control (prompt.submit).
    sock.inbound.put_nowait({"jsonrpc": "2.0", "id": "titled", "method": "session.list", "params": {"title": "Bot Chat"}})
    sock.inbound.put_nowait(rpc("submit", "prompt.submit"))
    try:
        assert await settle(lambda: "start:titled" in log)
        assert not await settle(lambda: "start:submit" in log, timeout=0.3), log
    finally:
        release.set()
    assert await settle(lambda: "done:submit" in log)
    assert log.index("done:titled") < log.index("start:submit"), log

    # 2. Plain session.list (no title) runs concurrently while prompt.submit overtakes it.
    gates["session.list"] = release2 = asyncio.Event()
    sock.inbound.put_nowait({"jsonrpc": "2.0", "id": "plain", "method": "session.list", "params": {"scope": "stored"}})
    sock.inbound.put_nowait(rpc("interrupt", "session.interrupt"))
    try:
        assert await settle(lambda: "start:plain" in log and "done:interrupt" in log), log
        assert "done:plain" not in log
    finally:
        release2.set()
    assert await settle(lambda: "done:plain" in log)
    sock.inbound.put_nowait(None)
    await asyncio.wait_for(task, 30)


@pytest.mark.asyncio
@pytest.mark.parametrize("bound", ["cold-session", "legacy"])
async def test_a_burst_read_that_may_write_keeps_arrival_order(rig, lanes, request, bound):
    """A read whose dispatch can commit state stays in order with the write after it: one naming a
    session the authority has not restored (its first dispatch adopts that session's compression
    catch-up), and any burst read on a socket with no authority (unaudited legacy handlers)."""
    if bound == "cold-session":
        request.getfixturevalue("owner")
    sock, gates, log = rig
    gates["commands.catalog"] = release = asyncio.Event()
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    sock.inbound.put_nowait(rpc("read", "commands.catalog", session_id="cold"))
    sock.inbound.put_nowait(rpc("write", "session.mutate"))
    try:
        assert await serial_lane_holds(lanes, "read", queued=1), log
    finally:
        release.set()
    assert await settle(lambda: "done:write" in log), log
    assert log.index("done:read") < log.index("start:write")
    sock.inbound.put_nowait(None)
    await asyncio.wait_for(task, 30)


@pytest.mark.asyncio
async def test_a_picker_usage_read_naming_a_session_is_answered_without_an_authority(rig):
    """The picker's usage read keeps main's lane on a socket with no session authority, session id
    or not: it is answered and the socket keeps serving (a crashed dispatcher left it unanswered)."""
    sock, _gates, log = rig
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    sock.inbound.put_nowait(rpc("usage", "model.options", picker_usage=True, session_id="s1"))
    sock.inbound.put_nowait(rpc("after", "session.mutate"))
    assert await settle(lambda: {"usage", "after"} <= {f.get("id") for f in sock.sent}, timeout=5.0), log
    sock.inbound.put_nowait(None)
    await asyncio.wait_for(task, 30)


@pytest.mark.asyncio
async def test_profile_targeted_concurrent_read_respects_hold_for_profile_start(rig, monkeypatch):
    """A profile-targeted concurrent read waits behind a held profile start and does not leak read_admission."""
    sock, _gates, log = rig
    profile_started = asyncio.Event()

    class _FakeAuthorityConn:
        def __init__(self):
            self.actor = type("A", (), {"profile_id": "default"})()

        def awaits_profile_start(self, req, held=()):
            params = req.get("params") if isinstance(req, dict) else None
            prof = params.get("profile") if isinstance(params, dict) else None
            if prof != "new-bot":
                return None
            if "new-bot" in held:
                return ("new-bot", None)
            return None if profile_started.is_set() else ("new-bot", profile_started)

        async def close(self):
            pass

    monkeypatch.setattr(ws_mod, "_authority_connection", lambda *_a, **_k: _FakeAuthorityConn())
    monkeypatch.setattr(server, "_skin_home_for", lambda _p: None)

    task = asyncio.create_task(ws_mod.handle_ws(sock))
    # Send a profile-targeted concurrent read while "new-bot" is still starting, plus a plain default-profile interrupt.
    sock.inbound.put_nowait({"jsonrpc": "2.0", "id": "held-list", "method": "session.list", "params": {"profile": "new-bot"}})
    sock.inbound.put_nowait(rpc("interrupt", "session.interrupt"))

    # Default-profile interrupt completes immediately; held-list MUST wait for profile_started!
    assert await settle(lambda: "done:interrupt" in log), log
    assert not await settle(lambda: "start:held-list" in log, timeout=0.3), log

    profile_started.set()
    assert await settle(lambda: "done:held-list" in log), log

    # Verify read_admission did not leak: a full batch of reads still runs cleanly.
    total_reads = ws_mod._WS_CONCURRENT_READ_LIMIT + ws_mod._WS_WAITING_READ_LIMIT + 2
    for idx in range(total_reads):
        sock.inbound.put_nowait(rpc(f"after-{idx}", "session.list"))
    assert await settle(lambda: f"done:after-{total_reads - 1}" in log), log

    sock.inbound.put_nowait(None)
    await asyncio.wait_for(task, 30)


@pytest.mark.asyncio
async def test_a_write_before_the_submit_keeps_its_place(rig, owner, lanes):
    """A setting the user changed before sending (a model pick) commits before the prompt starts,
    and a read sent after that write never observes the state from before it."""
    sock, gates, log = rig
    gates["session.mutate"] = release = asyncio.Event()
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    for frame in (rpc("write", "session.mutate"), rpc("read", "commands.catalog"), rpc("submit", "prompt.submit")):
        sock.inbound.put_nowait(frame)
    try:
        assert await serial_lane_holds(lanes, "write", queued=2), log
    finally:
        release.set()
    assert await settle(lambda: "done:submit" in log and "done:read" in log), log
    assert log.index("done:write") < log.index("start:read") and log.index("done:write") < log.index("start:submit")
    sock.inbound.put_nowait(None)
    await asyncio.wait_for(task, 30)


@pytest.mark.asyncio
async def test_interrupt_admits_even_when_concurrent_reads_saturate_read_pool(monkeypatch):
    """Saturating concurrent blocking reads uses the dedicated read executor and NEVER starves
    an interrupt that runs on the default executor."""
    import concurrent.futures
    import threading
    from gateway.read_executor import read_to_thread

    sock = Socket()
    read_block = threading.Event()
    reads_running = 0
    reads_lock = threading.Lock()
    all_saturated = threading.Event()
    log: list[str] = []

    def blocking_read(req_id):
        nonlocal reads_running
        with reads_lock:
            reads_running += 1
            if reads_running >= ws_mod._WS_CONCURRENT_READ_LIMIT:
                all_saturated.set()
        read_block.wait(timeout=10)
        return {"ok": req_id}

    async def dispatch(authority, req, method, transport):
        rid = req["id"]
        log.append(f"start:{rid}")
        if method in ws_mod._WS_CONCURRENT_READ_METHODS:
            result = await read_to_thread(blocking_read, rid)
        else:
            # Control/interrupt uses the default executor — must NOT be starved by the 4 blocked reads!
            result = await asyncio.to_thread(lambda: {"interrupted": True})
        log.append(f"done:{rid}")
        return {"jsonrpc": "2.0", "id": rid, "result": result}

    monkeypatch.setattr(ws_mod, "_dispatch_request", dispatch)
    monkeypatch.setattr(ws_mod, "_start_backend_liveness", lambda: None)
    monkeypatch.setattr(server, "_ensure_skin_watcher", lambda: None)
    monkeypatch.setattr(server, "_ensure_lease_watcher", lambda: None)
    monkeypatch.setattr(server, "_WS_ORPHAN_REAP_GRACE_S", 0)
    monkeypatch.setattr(server, "_close_sessions_for_transport", lambda *_a, **_k: (0, 0))

    # Constrain the loop's default executor to a SINGLE worker thread: if concurrent reads leaked
    # onto the default executor, the 4 blocked reads would completely deadlock session.interrupt.
    loop = asyncio.get_running_loop()
    tiny_default = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="tiny-default")
    old_default = getattr(loop, "_default_executor", None)
    loop.set_default_executor(tiny_default)
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    try:
        for i in range(ws_mod._WS_CONCURRENT_READ_LIMIT):
            sock.inbound.put_nowait(rpc(f"r{i}", "session.list"))
        assert await settle(lambda: all_saturated.is_set(), timeout=5.0), log

        sock.inbound.put_nowait(rpc("int", "session.interrupt"))
        assert await settle(lambda: "done:int" in log, timeout=2.0), f"interrupt starved by saturated reads: {log}"
    finally:
        read_block.set()
        sock.inbound.put_nowait(None)
        await asyncio.wait_for(task, 15)
        if old_default is not None:
            loop.set_default_executor(old_default)
        else:
            loop._default_executor = None  # type: ignore[attr-defined]
        tiny_default.shutdown(wait=True)


@pytest.mark.asyncio
async def test_held_concurrent_reads_use_read_pool_and_limit_without_touching_default_executor(monkeypatch):
    """Held concurrent reads resuming after _hold_for_profile_start MUST still respect the
    concurrent read limit (concurrent_read_slots / read_admission) and bind _ws_read_dispatch_pool
    so they never spill onto the default executor."""
    import concurrent.futures
    import threading
    from gateway.read_executor import active_read_executor, read_to_thread

    sock = Socket()
    profile_started = asyncio.Event()
    read_block = threading.Event()
    active_reads = 0
    max_active_reads = 0
    active_lock = threading.Lock()
    all_four_blocked = threading.Event()
    seen_executors: dict[str, object] = {}
    seen_threads: dict[str, str] = {}
    log: list[str] = []

    class _FakeAuthorityConn:
        def __init__(self):
            self.actor = type("A", (), {"profile_id": "default"})()

        def awaits_profile_start(self, req, held=()):
            params = req.get("params") if isinstance(req, dict) else None
            prof = params.get("profile") if isinstance(params, dict) else None
            if prof != "starting-bot":
                return None
            if "starting-bot" in held:
                return ("starting-bot", None)
            return None if profile_started.is_set() else ("starting-bot", profile_started)

        async def close(self):
            pass

    def blocking_work(rid):
        nonlocal active_reads, max_active_reads
        with active_lock:
            active_reads += 1
            max_active_reads = max(max_active_reads, active_reads)
            seen_threads[rid] = threading.current_thread().name
            if active_reads >= ws_mod._WS_CONCURRENT_READ_LIMIT:
                all_four_blocked.set()
        try:
            if rid.startswith("bg-"):
                read_block.wait(timeout=10)
            return {"ok": rid}
        finally:
            with active_lock:
                active_reads -= 1

    async def dispatch(authority, req, method, transport):
        rid = req["id"]
        log.append(f"start:{rid}")
        if method in ws_mod._WS_CONCURRENT_READ_METHODS:
            seen_executors[rid] = active_read_executor()
            result = await read_to_thread(blocking_work, rid)
        else:
            result = await asyncio.to_thread(lambda: {"thread": threading.current_thread().name})
        log.append(f"done:{rid}")
        return {"jsonrpc": "2.0", "id": rid, "result": result}

    monkeypatch.setattr(ws_mod, "_dispatch_request", dispatch)
    monkeypatch.setattr(ws_mod, "_authority_connection", lambda *_a, **_k: _FakeAuthorityConn())
    monkeypatch.setattr(server, "_skin_home_for", lambda _p: None)
    monkeypatch.setattr(ws_mod, "_start_backend_liveness", lambda: None)
    monkeypatch.setattr(server, "_ensure_skin_watcher", lambda: None)
    monkeypatch.setattr(server, "_ensure_lease_watcher", lambda: None)
    monkeypatch.setattr(server, "_WS_ORPHAN_REAP_GRACE_S", 0)
    monkeypatch.setattr(server, "_close_sessions_for_transport", lambda *_a, **_k: (0, 0))

    loop = asyncio.get_running_loop()
    tiny_default = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="tiny-default")
    old_default = getattr(loop, "_default_executor", None)
    loop.set_default_executor(tiny_default)
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    try:
        # 1. Saturate all 4 concurrent_read_slots with blocking reads on default profile.
        for i in range(ws_mod._WS_CONCURRENT_READ_LIMIT):
            sock.inbound.put_nowait(rpc(f"bg-{i}", "session.list"))
        assert await settle(lambda: all_four_blocked.is_set(), timeout=5.0), log

        # 2. Enqueue a held concurrent read targeting "starting-bot", then finish the profile start
        # while all 4 concurrent_read_slots are still occupied!
        sock.inbound.put_nowait(
            {"jsonrpc": "2.0", "id": "held-read", "method": "session.list", "params": {"profile": "starting-bot"}}
        )
        await asyncio.sleep(0.05)
        profile_started.set()

        # Held read MUST NOT bypass concurrent_read_slots while 4 reads are running!
        assert not await settle(lambda: "start:held-read" in log, timeout=0.25), log

        # Release the 4 blocking reads -> held read now runs on _ws_read_dispatch_pool (never tiny-default!).
        read_block.set()
        assert await settle(lambda: "done:held-read" in log, timeout=5.0), log

        assert seen_executors["held-read"] is ws_mod._ws_read_dispatch_pool
        assert not seen_threads["held-read"].startswith("tiny-default"), seen_threads
        assert max_active_reads <= ws_mod._WS_CONCURRENT_READ_LIMIT
    finally:
        read_block.set()
        profile_started.set()
        sock.inbound.put_nowait(None)
        await asyncio.wait_for(task, 15)
        if old_default is not None:
            loop.set_default_executor(old_default)
        else:
            loop._default_executor = None  # type: ignore[attr-defined]
        tiny_default.shutdown(wait=True)


@pytest.mark.asyncio
async def test_async_owner_scope_and_agentless_stats_use_scoped_read_executor(tmp_path, monkeypatch):
    """async_owner_scope (multiplex owner prep) and session_usage.stats (agentless context reads)
    route through read_to_thread onto the scoped read executor instead of the default executor."""
    import concurrent.futures
    import threading
    from types import SimpleNamespace
    from gateway import session_authorities, session_usage
    from gateway.read_executor import use_read_executor

    threads_seen: list[str] = []
    dedicated = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="dedicated-read")
    try:
        # 1. async_owner_scope in multiplex mode.
        prof_home = tmp_path / "prof"
        prof_home.mkdir()
        monkeypatch.setattr(
            session_authorities,
            "_prepare_owner_scope",
            lambda home: (threads_seen.append(threading.current_thread().name), ({}, None))[1],
        )
        from contextlib import nullcontext
        monkeypatch.setattr("gateway.run._profile_runtime_scope", lambda *_a, **_k: nullcontext())
        authority = SimpleNamespace(
            profile_id=str(prof_home),
            runner=SimpleNamespace(config=SimpleNamespace(multiplex_profiles=True)),
        )
        with use_read_executor(dedicated):
            async with session_authorities.async_owner_scope(authority):
                pass

        # 2. session_usage.stats when agent is None (both compacted_context and stored_warm_until).
        monkeypatch.setattr(
            session_usage,
            "compacted_context",
            lambda *_a: (threads_seen.append(threading.current_thread().name), {"context_tokens": 0})[1],
        )
        monkeypatch.setattr(
            session_usage,
            "stored_warm_until",
            lambda *_a: (threads_seen.append(threading.current_thread().name), 1234.0)[1],
        )

        async def _resolve(*_a):
            return None

        conn = SimpleNamespace(
            actor=None,
            authority=SimpleNamespace(
                resolve=_resolve,
                agent=lambda _ref: None,
                sessions={},
                persistence=SimpleNamespace(
                    lineage=SimpleNamespace(tip=lambda sid: sid),
                    sessions=SimpleNamespace(get=lambda _sid: None),
                ),
            ),
        )
        with use_read_executor(dedicated):
            res = await session_usage.stats(conn, SimpleNamespace(session_id="s1"), {"session_id": "s1"})
        assert res["prompt_cache_warm_until"] == 1234.0
        assert len(threads_seen) == 3
        assert all(name.startswith("dedicated-read") for name in threads_seen), threads_seen
    finally:
        dedicated.shutdown(wait=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("params", [
    {"session_id": "live", "refresh": True},
    {"session_id": "live", "refresh": True, "picker_usage": True},
    {"session_id": "cold"},
])
async def test_owner_model_discovery_that_may_write_stays_in_order(rig, owner, lanes, params):
    sock, gates, log = rig
    gates["model.options"] = release = asyncio.Event()
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    sock.inbound.put_nowait(rpc("opts", "model.options", **params))
    sock.inbound.put_nowait(rpc("cfg", "config.set"))
    try:
        assert await serial_lane_holds(lanes, "opts", queued=1), log
    finally:
        release.set()
        sock.inbound.put_nowait(None)
        await asyncio.wait_for(task, 10)
    assert log.index("done:opts") < log.index("start:cfg")
    assert lanes[0].read_admission._value == ws_mod._WS_CONCURRENT_READ_LIMIT + ws_mod._WS_WAITING_READ_LIMIT


@pytest.mark.asyncio
async def test_held_owner_reads_use_the_serving_profile_and_return_admission(rig, owner, lanes, monkeypatch):
    """A held lane keeps FIFO but only a warm sibling read may take a dedicated slot."""
    from types import SimpleNamespace
    from gateway.read_executor import active_read_executor

    sock, gates, log = rig
    started = asyncio.Event()
    connection = ws_mod._authority_connection()
    sibling = SimpleNamespace(authority=SimpleNamespace(sessions={}))

    def wait_for_start(req, held):
        if req["params"].get("profile") != "other":
            return None
        if "other" in held:
            return "other", None
        return None if started.is_set() else ("other", started)

    connection.awaits_profile_start = wait_for_start
    connection.serving_connection = lambda params: sibling if params.get("profile") == "other" else connection
    monkeypatch.setattr(ws_mod, "_authority_connection", lambda *a: connection)
    dispatch = ws_mod._dispatch_request
    executors = {}

    async def record(authority, req, method, transport):
        executors[req["id"]] = active_read_executor()
        return await dispatch(authority, req, method, transport)

    monkeypatch.setattr(ws_mod, "_dispatch_request", record)
    gates["commands.catalog"] = release = asyncio.Event()
    task = asyncio.create_task(ws_mod.handle_ws(sock))
    capacity = ws_mod._WS_CONCURRENT_READ_LIMIT + ws_mod._WS_WAITING_READ_LIMIT
    try:
        for frame in (
            rpc("warm", "commands.catalog", profile="other", session_id="sibling"),
            rpc("cold", "commands.catalog", profile="other", session_id="live"),
            rpc("titled", "session.list", profile="other", title="Bot Chat"),
            rpc("refresh", "model.options", profile="other", refresh=True),
            rpc("after", "ping"),
        ):
            sock.inbound.put_nowait(frame)
        assert await settle(lambda: "done:after" in log), log
        assert list(executors) == ["after"]
        assert lanes[0].read_admission._value == capacity
        sibling.authority.sessions["sibling"] = object()  # only live once the profile starts
        started.set()
        assert await settle(lambda: "start:warm" in log), log
        assert list(executors) == ["after", "warm"]
        assert executors["warm"] is ws_mod._ws_read_dispatch_pool
        assert lanes[0].read_admission._value == capacity - 1
        assert lanes[0].concurrent_read_slots._value == ws_mod._WS_CONCURRENT_READ_LIMIT - 1
        release.set()
        assert await settle(lambda: "done:refresh" in log), log
        assert list(executors) == ["after", "warm", "cold", "titled", "refresh"]
        assert all(executors[k] is None for k in ("cold", "titled", "refresh"))
        assert lanes[0].read_admission._value == capacity
        assert lanes[0].concurrent_read_slots._value == ws_mod._WS_CONCURRENT_READ_LIMIT
    finally:
        started.set()
        release.set()
        sock.inbound.put_nowait(None)
        await asyncio.wait_for(task, 10)
