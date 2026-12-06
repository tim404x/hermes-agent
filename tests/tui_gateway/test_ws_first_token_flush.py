"""Regression tests for 0 ms first-token flushing per streaming channel in ``WSTransport.write``."""
from __future__ import annotations

import asyncio
import json
import threading
import time

from tui_gateway import ws as ws_mod


def _event(event_type: str, text: str, *, session_id: str | None = None) -> dict:
    params: dict = {"type": event_type, "payload": {"text": text}}
    if session_id is not None:
        params["session_id"] = session_id
    return {
        "jsonrpc": "2.0",
        "method": "event",
        "params": params,
    }


def _run_with_loop(fn):
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    try:
        return fn(loop)
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=2)
        loop.close()


def _wait_count(items: list, expected: int, timeout: float = 1.0) -> bool:
    deadline = time.monotonic() + timeout
    while len(items) < expected and time.monotonic() < deadline:
        time.sleep(0.005)
    return len(items) >= expected


def test_first_message_and_reasoning_deltas_flush_immediately_while_second_coalesces(monkeypatch):
    """Token #1 on each streaming channel ('reasoning' and 'message') must flush immediately
    (0 ms) even when _TOKEN_COALESCE_S is huge, while delta #2+ wait for the coalesce timer
    and exact wire ordering is preserved."""
    monkeypatch.setattr(ws_mod, "_TOKEN_COALESCE_S", 5.0)
    sent: list[dict] = []

    class FakeWS:
        async def send_text(self, line: str) -> None:
            sent.append(json.loads(line))

    def scenario(loop):
        transport = ws_mod.WSTransport(FakeWS(), loop, peer="ttft-test")
        try:
            # 1. First reasoning.delta flushes immediately (0 ms — never waits for the 5s timer).
            assert transport.write(_event("reasoning.delta", "r1")) is True
            assert _wait_count(sent, 1, timeout=0.5), f"first reasoning.delta did not flush at 0 ms: {sent}"
            assert sent[0]["params"]["payload"]["text"] == "r1"

            # 2. Second reasoning.delta coalesces behind _TOKEN_COALESCE_S (does NOT flush immediately).
            assert transport.write(_event("reasoning.delta", "r2")) is True
            time.sleep(0.05)
            assert len(sent) == 1, f"second reasoning.delta should coalesce, got {sent}"

            # 3. First message.delta flushes immediately at 0 ms AND flushes buffered r2 ahead of it!
            assert transport.write(_event("message.delta", "m1")) is True
            assert _wait_count(sent, 3, timeout=0.5), f"first message.delta did not flush at 0 ms: {sent}"
            assert [f["params"]["payload"]["text"] for f in sent] == ["r1", "r2", "m1"]

            # 4. Second message.delta coalesces behind _TOKEN_COALESCE_S.
            assert transport.write(_event("message.delta", "m2")) is True
            time.sleep(0.05)
            assert len(sent) == 3, f"second message.delta should coalesce, got {sent}"

            # 5. Non-streaming frame flushes m2 ahead of itself AND resets the per-channel latch.
            assert transport.write(_event("tool.start", "t1")) is True
            assert [f["params"]["payload"]["text"] for f in sent] == ["r1", "r2", "m1", "m2", "t1"]

            # 6. Next burst: thinking.delta #1 AND message.delta #1 both flush immediately at 0 ms!
            assert transport.write(_event("thinking.delta", "th1")) is True
            assert _wait_count(sent, 6, timeout=0.5), f"post-reset thinking.delta #1 stalled: {sent}"
            assert sent[-1]["params"]["payload"]["text"] == "th1"

            assert transport.write(_event("message.delta", "m3")) is True
            assert _wait_count(sent, 7, timeout=0.5), f"post-reset message.delta #1 stalled: {sent}"
            assert [f["params"]["payload"]["text"] for f in sent] == ["r1", "r2", "m1", "m2", "t1", "th1", "m3"]
        finally:
            loop.call_soon_threadsafe(transport.close)

    _run_with_loop(scenario)


def test_write_async_non_streaming_frame_resets_first_token_latch(monkeypatch):
    """A non-streaming frame sent via write_async() also flushes buffered tokens ahead of it
    and resets the per-channel first-token latch."""
    monkeypatch.setattr(ws_mod, "_TOKEN_COALESCE_S", 5.0)
    sent: list[dict] = []

    class FakeWS:
        async def send_text(self, line: str) -> None:
            sent.append(json.loads(line))

    def scenario(loop):
        transport = ws_mod.WSTransport(FakeWS(), loop, peer="ttft-async-test")
        try:
            assert transport.write(_event("message.delta", "a1")) is True
            assert _wait_count(sent, 1, timeout=0.5)
            assert transport.write(_event("message.delta", "a2")) is True
            time.sleep(0.03)
            assert len(sent) == 1

            # Non-streaming write_async flushes a2 + reply in order and resets latch.
            fut = asyncio.run_coroutine_threadsafe(
                transport.write_async({"jsonrpc": "2.0", "id": 1, "result": {"ok": True}}),
                loop,
            )
            assert fut.result(timeout=1.0) is True
            assert len(sent) == 3
            assert sent[1]["params"]["payload"]["text"] == "a2"
            assert sent[2]["id"] == 1

            # Next message.delta flushes immediately at 0 ms.
            assert transport.write(_event("message.delta", "b1")) is True
            assert _wait_count(sent, 4, timeout=0.5)
            assert sent[3]["params"]["payload"]["text"] == "b1"
        finally:
            loop.call_soon_threadsafe(transport.close)

    _run_with_loop(scenario)


def test_write_async_and_write_many_never_overtake_first_token_flush(monkeypatch):
    """All outbound paths (0 ms first-token flush, write, write_async, write_many_if_current_async)
    must go through ONE strictly ordered FIFO send queue so turn.complete / message.complete can
    never overtake delta #1 even when write_async runs on the loop before the drain task starts."""
    monkeypatch.setattr(ws_mod, "_TOKEN_COALESCE_S", 5.0)
    sent: list[dict] = []

    async def scenario():
        loop = asyncio.get_running_loop()
        first_entered = asyncio.Event()
        release_first = asyncio.Event()

        class SlowFirstWS:
            async def send_text(self, line: str) -> None:
                frame = json.loads(line)
                if not sent:
                    first_entered.set()
                    await release_first.wait()
                sent.append(frame)

        transport = ws_mod.WSTransport(SlowFirstWS(), loop, peer="fifo-order-test")
        try:
            # Schedule delta #1 (0 ms flush) AND immediately call write_async(message.complete)
            # plus write_many_if_current_async(turn.complete) BEFORE yielding the loop!
            assert transport.write(_event("message.delta", "delta-1", session_id="s1")) is True
            t_complete = asyncio.create_task(
                transport.write_async(_event("message.complete", "final-1", session_id="s1")),
            )
            t_turn = asyncio.create_task(
                transport.write_many_if_current_async(
                    [_event("turn.complete", "done-1", session_id="s1")],
                    lambda: True,
                ),
            )
            await asyncio.wait_for(first_entered.wait(), timeout=2.0)
            release_first.set()
            assert await asyncio.wait_for(asyncio.gather(t_complete, t_turn), timeout=2.0) == [True, True]
            assert [f["params"]["type"] for f in sent] == [
                "message.delta", "message.complete", "turn.complete",
            ], f"frames reordered on wire: {sent}"
        finally:
            transport.close()

    asyncio.run(scenario())


def test_first_token_latch_keyed_by_session_and_channel_without_cross_reset(monkeypatch):
    """Concurrent sessions on one WS each flush their own first token at 0 ms, and an unrelated
    socket frame or another session's non-streaming frame must never cross-reset a session's latch."""
    monkeypatch.setattr(ws_mod, "_TOKEN_COALESCE_S", 5.0)
    sent: list[dict] = []

    class FakeWS:
        async def send_text(self, line: str) -> None:
            sent.append(json.loads(line))

    def scenario(loop):
        transport = ws_mod.WSTransport(FakeWS(), loop, peer="multi-session-latch")
        try:
            # Session A delta #1 flushes at 0 ms; delta #2 coalesces.
            assert transport.write(_event("message.delta", "a1", session_id="sess-a")) is True
            assert _wait_count(sent, 1, timeout=0.5)
            assert transport.write(_event("message.delta", "a2", session_id="sess-a")) is True
            time.sleep(0.03)
            assert len(sent) == 1

            # Session B delta #1 flushes at 0 ms (carrying buffered a2 ahead of it in order).
            assert transport.write(_event("message.delta", "b1", session_id="sess-b")) is True
            assert _wait_count(sent, 3, timeout=0.5)
            assert [f["params"]["payload"]["text"] for f in sent] == ["a1", "a2", "b1"]

            # Unrelated socket-wide frame (no session_id) must NOT reset sess-a or sess-b latches.
            fut = asyncio.run_coroutine_threadsafe(
                transport.write_async({"jsonrpc": "2.0", "id": 99, "result": {"ok": True}}),
                loop,
            )
            assert fut.result(timeout=1.0) is True
            assert len(sent) == 4
            assert transport.write(_event("message.delta", "b2", session_id="sess-b")) is True
            time.sleep(0.03)
            assert len(sent) == 4, "unrelated socket frame must not reset sess-b first-token latch"

            # Non-streaming frame for sess-a flushes b2 + resets ONLY sess-a (not sess-b).
            assert transport.write(_event("tool.start", "a-tool", session_id="sess-a")) is True
            assert len(sent) == 6
            # sess-b delta #3 still coalesces (sess-b latch untouched).
            assert transport.write(_event("message.delta", "b3", session_id="sess-b")) is True
            time.sleep(0.03)
            assert len(sent) == 6, "sess-a non-streaming frame must not cross-reset sess-b"
            # sess-a delta #1 after tool.start flushes immediately at 0 ms!
            assert transport.write(_event("message.delta", "a3", session_id="sess-a")) is True
            assert _wait_count(sent, 8, timeout=0.5)
            assert [f["params"]["payload"]["text"] for f in sent[4:]] == ["b2", "a-tool", "b3", "a3"]
        finally:
            loop.call_soon_threadsafe(transport.close)

    _run_with_loop(scenario)
