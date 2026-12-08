"""Private regression fixture: isolate WSTransport slow-write stages.

Separates:
  1. loop scheduling delay (event loop blocked synchronously before _start_drain runs)
  2. per-peer FIFO queue wait (earlier batch stuck in flight on the same peer while loop is healthy)
  3. per-peer _send_lock wait (lock held by another coroutine on the same peer while loop is healthy)
  4. socket send_text I/O backpressure (send_text blocked > _WS_WRITE_TIMEOUT_S while loop ticks freely)
  5. healthy sibling peer unaffected while a slow peer stalls in stages 2-4
"""
from __future__ import annotations

import asyncio
import logging
import re
import threading
import time

import pytest

from tui_gateway import ws as ws_mod
from tui_gateway.ws import WSTransport


def _run_loop_in_thread():
    loop = asyncio.new_event_loop()
    ready = threading.Event()

    def _main():
        asyncio.set_event_loop(loop)
        ready.set()
        loop.run_forever()

    th = threading.Thread(target=_main, daemon=True)
    th.start()
    ready.wait(timeout=5.0)
    return loop, th


def _stop_loop(loop, th):
    async def _shutdown():
        cur = asyncio.current_task()
        pending = [t for t in asyncio.all_tasks() if t is not cur and not t.done()]
        for t in pending:
            t.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    try:
        asyncio.run_coroutine_threadsafe(_shutdown(), loop).result(timeout=2.0)
    except Exception:
        pass
    loop.call_soon_threadsafe(loop.stop)
    th.join(timeout=5.0)
    loop.close()


class _GateWS:
    """WebSocket stub whose send_text can pause on a threading/asyncio gate."""

    def __init__(self, loop: asyncio.AbstractEventLoop, *, block_first_n: int = 0) -> None:
        self._loop = loop
        self.sent: list[str] = []
        self.block_first_n = block_first_n
        self.entered_send = threading.Event()
        self._release_ev: asyncio.Event | None = None

    def release(self) -> None:
        def _set():
            if self._release_ev is not None:
                self._release_ev.set()

        self._loop.call_soon_threadsafe(_set)

    async def send_text(self, line: str) -> None:
        if len(self.sent) < self.block_first_n:
            if self._release_ev is None:
                self._release_ev = asyncio.Event()
            self.entered_send.set()
            await self._release_ev.wait()
        self.sent.append(line)

    async def close(self, code: int = 1000) -> None:
        if self._release_ev is not None:
            self._release_ev.set()


def _parse_stage_fields(log_text: str) -> dict[str, str]:
    out = {}
    for m in re.finditer(r"(\w+)=([^\s]+)", log_text):
        out[m.group(1)] = m.group(2)
    return out


def test_stage_1_loop_schedule_stall_isolated(monkeypatch, caplog):
    """True event-loop blockage must be attributed to stage=loop_schedule with loop_schedule_ms >= timeout."""
    monkeypatch.setattr(ws_mod, "_WS_WRITE_TIMEOUT_S", 0.12)
    monkeypatch.setattr(ws_mod, "_WS_SEND_DEADLINE_S", 2.0)
    loop, th = _run_loop_in_thread()
    try:
        ws = _GateWS(loop, block_first_n=0)
        t = WSTransport(ws, loop, peer="127.0.0.1:41001")
        loop_blocked = threading.Event()
        release_loop = threading.Event()

        def _block_loop():
            loop_blocked.set()
            release_loop.wait(timeout=2.0)

        loop.call_soon_threadsafe(_block_loop)
        assert loop_blocked.wait(timeout=2.0)

        with caplog.at_level(logging.WARNING, logger="tui_gateway.ws"):
            ok = t.write({"jsonrpc": "2.0", "id": 1, "result": {"ok": True}})
        release_loop.set()
        assert ok is True  # frame left in flight, transport not closed

        slow_lines = [r.getMessage() for r in caplog.records if "ws write slow" in r.getMessage()]
        assert len(slow_lines) == 1
        fields = _parse_stage_fields(slow_lines[0])
        assert fields.get("stage") == "loop_schedule", f"expected stage=loop_schedule, got: {slow_lines[0]}"
        assert float(fields["loop_schedule_ms"]) >= 100.0
        assert float(fields["socket_send_ms"]) == 0.0
        assert float(fields["send_lock_ms"]) == 0.0
    finally:
        _stop_loop(loop, th)


def test_stage_2_per_peer_queue_wait_isolated_while_loop_healthy(monkeypatch, caplog):
    """Earlier frame stuck in send_text queues batch #2 behind it while loop & sibling peer stay fast."""
    monkeypatch.setattr(ws_mod, "_WS_WRITE_TIMEOUT_S", 0.12)
    monkeypatch.setattr(ws_mod, "_WS_SEND_DEADLINE_S", 2.0)
    loop, th = _run_loop_in_thread()
    try:
        slow_ws = _GateWS(loop, block_first_n=1)
        fast_ws = _GateWS(loop, block_first_n=0)
        t_slow = WSTransport(slow_ws, loop, peer="127.0.0.1:41002")
        t_fast = WSTransport(fast_ws, loop, peer="127.0.0.1:41003")

        # Enqueue batch #1 on slow peer asynchronously so it parks inside send_text.
        f1 = asyncio.run_coroutine_threadsafe(
            t_slow.write_async({"jsonrpc": "2.0", "id": 1, "result": {"seq": 1}}), loop
        )
        assert slow_ws.entered_send.wait(timeout=2.0)

        # Sibling peer on the SAME event loop must remain instant (<50ms).
        t0 = time.perf_counter()
        assert t_fast.write({"jsonrpc": "2.0", "id": 99, "result": {"fast": True}}) is True
        assert (time.perf_counter() - t0) * 1000 < 50.0

        # Batch #2 on slow peer waits in _outbound FIFO behind batch #1 -> stage=queue_wait!
        with caplog.at_level(logging.WARNING, logger="tui_gateway.ws"):
            ok = t_slow.write({"jsonrpc": "2.0", "id": 2, "result": {"seq": 2}})
        slow_ws.release()
        assert f1.result(timeout=2.0) is True
        assert ok is True

        slow_lines = [r.getMessage() for r in caplog.records if "ws write slow" in r.getMessage()]
        assert len(slow_lines) == 1
        fields = _parse_stage_fields(slow_lines[0])
        assert fields.get("stage") == "queue_wait", f"expected stage=queue_wait, got: {slow_lines[0]}"
        assert float(fields["queue_wait_ms"]) >= 100.0
        assert float(fields["loop_schedule_ms"]) < 50.0
        assert int(fields["queue_depth"]) >= 1
    finally:
        _stop_loop(loop, th)


def test_stage_3_send_lock_wait_isolated(monkeypatch, caplog):
    """Hold _send_lock directly on a peer while loop ticks freely -> stage=send_lock."""
    monkeypatch.setattr(ws_mod, "_WS_WRITE_TIMEOUT_S", 0.12)
    monkeypatch.setattr(ws_mod, "_WS_SEND_DEADLINE_S", 2.0)
    loop, th = _run_loop_in_thread()
    try:
        ws = _GateWS(loop, block_first_n=0)
        t = WSTransport(ws, loop, peer="127.0.0.1:41004")

        asyncio.run_coroutine_threadsafe(t._send_lock.acquire(), loop).result(timeout=2.0)
        try:
            with caplog.at_level(logging.WARNING, logger="tui_gateway.ws"):
                ok = t.write({"jsonrpc": "2.0", "id": 3, "result": {"locked": True}})
        finally:
            loop.call_soon_threadsafe(t._send_lock.release)
        assert ok is True

        slow_lines = [r.getMessage() for r in caplog.records if "ws write slow" in r.getMessage()]
        assert len(slow_lines) == 1
        fields = _parse_stage_fields(slow_lines[0])
        assert fields.get("stage") == "send_lock", f"expected stage=send_lock, got: {slow_lines[0]}"
        assert float(fields["send_lock_ms"]) >= 100.0
        assert float(fields["loop_schedule_ms"]) < 50.0
        assert float(fields["socket_send_ms"]) == 0.0
    finally:
        _stop_loop(loop, th)


def test_stage_4_socket_send_backpressure_isolated_while_loop_ticks(monkeypatch, caplog):
    """Socket send_text stalls past _WS_WRITE_TIMEOUT_S (< _WS_SEND_DEADLINE_S) while loop ticks -> stage=socket_send."""
    monkeypatch.setattr(ws_mod, "_WS_WRITE_TIMEOUT_S", 0.12)
    monkeypatch.setattr(ws_mod, "_WS_SEND_DEADLINE_S", 2.0)
    loop, th = _run_loop_in_thread()
    try:
        ws = _GateWS(loop, block_first_n=1)
        t = WSTransport(ws, loop, peer="127.0.0.1:41005")

        # Verify event loop ticks continuously during the write timeout!
        ticks = []
        stop_ticks = threading.Event()

        async def _ticker():
            while not stop_ticks.is_set():
                ticks.append(time.monotonic())
                await asyncio.sleep(0.01)

        tick_fut = asyncio.run_coroutine_threadsafe(_ticker(), loop)
        with caplog.at_level(logging.WARNING, logger="tui_gateway.ws"):
            ok = t.write({"jsonrpc": "2.0", "id": 4, "result": {"socket_backpressure": True}})
        stop_ticks.set()
        ws.release()
        tick_fut.result(timeout=2.0)
        assert ok is True
        assert len(ticks) >= 5, f"event loop should have ticked freely, got {len(ticks)} ticks"

        slow_lines = [r.getMessage() for r in caplog.records if "ws write slow" in r.getMessage()]
        assert len(slow_lines) == 1
        fields = _parse_stage_fields(slow_lines[0])
        assert fields.get("stage") == "socket_send", f"expected stage=socket_send, got: {slow_lines[0]}"
        assert float(fields["socket_send_ms"]) >= 100.0
        assert float(fields["loop_schedule_ms"]) < 50.0
        assert float(fields["send_lock_ms"]) < 50.0
        assert float(fields["serialize_ms"]) >= 0.0
        assert int(fields["frame_bytes"]) > 0
        # Must remain compatible with ops_detectors.py STALL regex:
        assert re.search(r"ws write slow \(loop stalled >[\d.]+s\)", slow_lines[0])
    finally:
        _stop_loop(loop, th)


def test_stage_1b_loop_stalled_after_create_task_before_drain_first_step(monkeypatch, caplog):
    """If the loop stalls after _start_drain creates the drain task but before _drain_outbound's
    first step executes, attribute to stage=loop_schedule (never stage=queue_wait queue_depth=0)."""
    monkeypatch.setattr(ws_mod, "_WS_WRITE_TIMEOUT_S", 0.12)
    monkeypatch.setattr(ws_mod, "_WS_SEND_DEADLINE_S", 2.0)
    loop, th = _run_loop_in_thread()
    try:
        ws = _GateWS(loop, block_first_n=0)
        t = WSTransport(ws, loop, peer="127.0.0.1:41006")
        release_loop = threading.Event()
        orig_start_drain = t._start_drain

        def _stall_after_create_task():
            orig_start_drain()
            # Block the loop right after create_task(_drain_outbound) before the task takes step 1.
            release_loop.wait(timeout=2.0)

        monkeypatch.setattr(t, "_start_drain", _stall_after_create_task)
        with caplog.at_level(logging.WARNING, logger="tui_gateway.ws"):
            ok = t.write({"jsonrpc": "2.0", "id": 5, "result": {"after_create_task": True}})
        release_loop.set()
        assert ok is True

        slow_lines = [r.getMessage() for r in caplog.records if "ws write slow" in r.getMessage()]
        assert len(slow_lines) == 1
        fields = _parse_stage_fields(slow_lines[0])
        assert fields.get("stage") == "loop_schedule", f"expected stage=loop_schedule, got: {slow_lines[0]}"
        assert float(fields["loop_schedule_ms"]) >= 100.0
        assert float(fields["queue_wait_ms"]) == 0.0
    finally:
        _stop_loop(loop, th)
