"""display.steer_cancels_model_call: a steer sent while a model request is in flight cancels that
request after a debounce and the loop retries with every buffered text (a burst cancels once).
During tool execution, once a tool call is streaming, or with the flag off, steering is unchanged."""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.prompt_builder import STEER_DISPLAY_KIND, STEER_MARKER_OPEN
from tools.registry import registry

_TOOL = "steer_cancel_probe"
_TOOL_HOOK: dict = {}


def _probe_tool(args, **_kwargs):
    hook = _TOOL_HOOK.get("during_tool")
    if hook is not None:
        hook()
    return "probe ok"


registry.register(
    name=_TOOL,
    toolset="utility",
    schema={
        "name": _TOOL,
        "description": "probe tool for the steer-cancel tests",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    handler=_probe_tool,
    override=True,
)

DEBOUNCE = 0.3
EPSILON = 0.6  # generous: thread wake-up + the stub's 10 ms interrupt poll on a loaded CI box


def _agent(enabled: bool):
    from run_agent import AIAgent

    tool_schema = {
        "type": "function",
        "function": {
            "name": _TOOL,
            "description": "probe tool for the steer-cancel tests",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    }
    with (
        patch("model_tools.get_tool_definitions", return_value=[tool_schema]),
        patch("model_tools.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(
            api_key="test-key-1234567890",
            base_url="https://openrouter.ai/api/v1",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )
    agent.client = MagicMock()
    agent._disable_streaming = True
    agent._cached_system_prompt = "You are helpful."
    agent._use_prompt_caching = False
    agent.tool_delay = 0
    agent.compression_enabled = False
    agent.save_trajectories = False
    agent._steer_cancels_model_call = enabled
    agent._steer_cancel_debounce_s = DEBOUNCE
    return agent


def _tool_call_response(call_id="call_1"):
    from tests.agent.test_run_agent import _mock_response

    tool_call = SimpleNamespace(
        id=call_id, type="function", function=SimpleNamespace(name=_TOOL, arguments="{}"),
    )
    return _mock_response(content=None, finish_reason="tool_calls", tool_calls=[tool_call])


def _final(text):
    from tests.agent.test_run_agent import _mock_response

    return _mock_response(content=text, finish_reason="stop")


class _SlowModel:
    """Stub provider. ``slow_first`` makes call 1 a cancellable ``slow_s`` request (it polls the
    interrupt flag like the real interruptible call); ``first`` is what call 1 returns when it is
    not cancelled; later calls return ``final``."""

    def __init__(self, agent, *, slow_s=20.0, first=None, final=None, before_first_wait=None):
        self.agent = agent
        self.slow_s = slow_s
        self.first = first if first is not None else _final("uncancelled answer")
        self.final = final if final is not None else _final("answer with the steer")
        self.before_first_wait = before_first_wait
        self.requests: list = []
        self.request_started: list = []
        self.cancelled_at: list = []
        self.entered = threading.Event()

    def __call__(self, api_kwargs):
        self.requests.append([dict(m) for m in api_kwargs["messages"]])
        self.request_started.append(time.monotonic())
        if len(self.requests) == 1:
            if self.before_first_wait is not None:
                self.before_first_wait()
            self.entered.set()
            deadline = time.monotonic() + self.slow_s
            while time.monotonic() < deadline:
                if self.agent._interrupt_requested:
                    self.cancelled_at.append(time.monotonic())
                    raise InterruptedError("request cancelled")
                time.sleep(0.01)
            return self.first
        return self.final


def _run(agent, model, prompt="do the thing", **kw):
    agent._interruptible_api_call = model
    out = {}
    with (
        patch.object(agent, "_flush_messages_to_session_db"),
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
    ):
        worker = threading.Thread(target=lambda: out.update(result=agent.run_conversation(prompt, **kw)))
        worker.start()
        yield  # caller sends the steers while the turn runs
        worker.join(timeout=30)
    assert not worker.is_alive()
    yield out["result"]


def _drive(agent, model, steer_plan, prompt="do the thing"):
    """Start the turn on a worker thread, wait until call 1 is in flight, then send each steer
    (``(delay_after_previous_s, text)``). Returns (result, steer_send_times)."""
    gen = _run(agent, model, prompt)
    next(gen)
    assert model.entered.wait(timeout=10)
    sent = []
    for delay, text in steer_plan:
        time.sleep(delay)
        sent.append(time.monotonic())
        assert agent.steer(text) is True
    result = next(gen)
    return result, sent


def _texts(rows):
    return "\n".join(str(r.get("api_content") or r.get("content") or "") for r in rows)


@pytest.fixture(autouse=True)
def _clear_tool_hook():
    _TOOL_HOOK.clear()
    yield
    _TOOL_HOOK.clear()


class TestSteerCancelsModelCall:
    def test_steer_mid_call_cancels_after_debounce_and_retries_with_it(self):
        agent = _agent(enabled=True)
        model = _SlowModel(agent)
        result, sent = _drive(agent, model, [(0.2, "use postgres")])

        assert len(model.cancelled_at) == 1
        latency = model.cancelled_at[0] - sent[0]
        assert DEBOUNCE - 0.05 <= latency <= DEBOUNCE + EPSILON, latency
        assert len(model.requests) == 2
        # The retried request carries the steer exactly once, as the last row.
        retry = model.requests[1]
        assert _texts(retry).count("use postgres") == 1
        assert retry[-1]["role"] == "user" and "use postgres" in str(retry[-1]["content"])
        # Single assistant answer; transcript order user -> placeholder -> steer row -> answer.
        assert result["completed"] is True
        assert result["final_response"] == "answer with the steer"
        msgs = result["messages"]
        assert [m["role"] for m in msgs[-4:]] == ["user", "assistant", "user", "assistant"]
        steer_row = msgs[-2]
        assert steer_row.get("display_kind") == STEER_DISPLAY_KIND
        assert str(steer_row["content"]).startswith(STEER_MARKER_OPEN)
        assert sum(_texts([m]).count("use postgres") for m in msgs) == 1
        assert [m for m in msgs if m["role"] == "assistant" and m.get("content") == "answer with the steer"]
        assert result.get("pending_steer") is None
        assert agent._pending_steer is None and agent._pending_redirect is None

    def test_burst_of_three_cancels_once_and_delivers_all(self):
        agent = _agent(enabled=True)
        model = _SlowModel(agent)
        result, sent = _drive(agent, model, [(0.2, "one"), (0.1, "two"), (0.1, "three")])

        assert len(model.cancelled_at) == 1
        assert len(model.requests) == 2
        # Trailing debounce: fires one debounce after the LAST message of the burst.
        assert DEBOUNCE - 0.05 <= model.cancelled_at[0] - sent[-1] <= DEBOUNCE + EPSILON
        last = str(model.requests[1][-1]["content"])
        assert last.index("one") < last.index("two") < last.index("three")
        msgs = result["messages"]
        for word in ("one", "two", "three"):
            assert sum(_texts([m]).count(word) for m in msgs if m["role"] == "user") == 1
        assert result["final_response"] == "answer with the steer"
        assert result.get("pending_steer") is None

    def test_steady_stream_is_capped_at_three_debounces(self):
        agent = _agent(enabled=True)
        model = _SlowModel(agent)
        plan = [(0.05, "msgA")] + [(0.2, f"m{i}x") for i in range(8)]  # keeps restarting the debounce
        result, sent = _drive(agent, model, plan)
        assert model.cancelled_at, "never cancelled"
        assert model.cancelled_at[0] - sent[0] <= 3 * DEBOUNCE + EPSILON
        # Every message lands exactly once: in the transcript, handed back as the next prompt, or
        # (sent after the turn ended, which the gateway would refuse) still in the buffer.
        all_text = "\n".join([
            _texts([m for m in result["messages"] if m["role"] == "user"]),
            str(result.get("pending_steer") or ""), str(agent._pending_steer or ""),
        ])
        for _, text in plan:
            assert all_text.count(text) == 1, text

    def test_spaced_steers_never_trip_the_redirect_restart_cap(self):
        agent = _agent(enabled=True)
        cancels = []

        def model(api_kwargs):
            # Every request is slow and cancellable; the one after the last steer answers.
            n = len(model.requests) + 1
            model.requests.append([dict(m) for m in api_kwargs["messages"]])
            model.entered.set()
            end = time.monotonic() + (1.0 if n >= 3 else 20.0)
            while time.monotonic() < end:
                if agent._interrupt_requested:
                    cancels.append(n)
                    raise InterruptedError("cancel")
                time.sleep(0.01)
            return _final("done")

        model.requests = []
        model.entered = threading.Event()
        steers = [(0.1, "s1")] + [(DEBOUNCE + 0.3, f"s{i}") for i in range(2, 6)]
        result, _ = _drive(agent, model, steers)
        assert result["completed"] is True
        assert result["final_response"] == "done"
        assert len(cancels) <= 2  # per-response budget
        everywhere = "\n".join([
            _texts([m for m in result["messages"] if m["role"] == "user"]),
            str(result.get("pending_steer") or ""), str(agent._pending_steer or ""),
        ])
        for _, text in steers:
            assert everywhere.count(text) == 1, text

    def test_flag_off_keeps_todays_behaviour(self):
        agent = _agent(enabled=False)
        model = _SlowModel(agent, slow_s=1.0)
        result, _ = _drive(agent, model, [(0.1, "late note")])

        assert model.cancelled_at == []
        assert len(model.requests) == 1
        assert result["final_response"] == "uncancelled answer"
        # Unchanged: the steer is handed back as the next turn's prompt.
        assert result["pending_steer"] == "late note"

    def test_steer_during_tool_is_unchanged(self):
        agent = _agent(enabled=True)
        model = _SlowModel(agent, slow_s=0.0, first=_tool_call_response())
        _TOOL_HOOK["during_tool"] = lambda: (agent.steer("note during tool"), time.sleep(DEBOUNCE * 2))
        agent._interruptible_api_call = model
        with (
            patch.object(agent, "_flush_messages_to_session_db"),
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
        ):
            result = agent.run_conversation("run the tool")

        assert model.cancelled_at == []
        assert len(model.requests) == 2
        second = model.requests[1]
        assert [m["role"] for m in second[-3:]] == ["assistant", "tool", "user"]
        assert "note during tool" in str(second[-1]["content"])
        assert result["final_response"] == "answer with the steer"
        assert result.get("pending_steer") is None

    def test_streaming_tool_call_is_not_cancelled(self):
        agent = _agent(enabled=True)
        model = _SlowModel(
            agent, slow_s=DEBOUNCE * 3, first=_tool_call_response(),
            before_first_wait=lambda: agent._fire_tool_gen_started(_TOOL),
        )
        result, _ = _drive(agent, model, [(0.05, "after the tool please")])

        assert model.cancelled_at == []
        assert len(model.requests) == 2
        second = model.requests[1]
        assert second[-2]["role"] == "tool"
        assert "after the tool please" in str(second[-1]["content"])
        assert result["final_response"] == "answer with the steer"


class TestSteerCancelUnits:
    def _bare(self, enabled=True, active=True):
        agent = _agent(enabled=enabled)
        if active:
            agent._model_request_active.set()
        return agent

    def test_fire_after_request_finished_keeps_the_steer_buffered(self):
        agent = self._bare()
        assert agent.steer("keep me") is True
        agent._model_request_active.clear()
        assert agent._fire_steer_cancel(agent._steer_cancel_gen) is False
        assert agent._pending_steer == "keep me"
        assert agent._pending_redirect is None
        assert agent._interrupt_requested is False

    def test_stale_timer_generation_is_a_no_op(self):
        agent = self._bare()
        agent.steer("first")
        stale = agent._steer_cancel_gen
        agent.steer("second")
        assert agent._fire_steer_cancel(stale) is False
        assert agent._pending_steer == "first\nsecond"
        agent._steer_cancel_timer.cancel()

    def test_fire_moves_ticketed_parts_and_marks_them_consumed(self):
        agent = self._bare()
        agent.steer("plain")
        agent.steer("transfer", ticket="t1")
        agent._steer_cancel_timer.cancel()
        assert agent._fire_steer_cancel(agent._steer_cancel_gen) is True
        assert agent._pending_steer is None
        assert agent._steer_ticket_fates == {"t1": True}
        assert agent._pending_redirect == "plain\ntransfer"  # raw text; the row shape comes from the flag
        assert agent._pending_redirect_steer_only is True
        assert agent._interrupt_requested is True
        # Consumed: a later gateway settlement must not re-queue it.
        assert agent.withdraw_steer("t1") is False

    def test_hard_stop_pending_refuses_and_keeps_buffer(self):
        agent = self._bare()
        agent.steer("x")
        agent._steer_cancel_timer.cancel()
        agent._interrupt_requested = True
        assert agent._fire_steer_cancel(agent._steer_cancel_gen) is False
        assert agent._pending_steer == "x"

    def _fired(self, *steers):
        agent = self._bare()
        for text, ticket in steers:
            agent.steer(text, ticket=ticket)
        agent._steer_cancel_timer.cancel()
        assert agent._fire_steer_cancel(agent._steer_cancel_gen) is True
        assert agent._pending_steer is None
        return agent

    def test_soft_stop_after_fire_puts_the_steers_back(self):
        agent = self._fired(("plain", None), ("transfer", "t1"))
        agent.interrupt()  # soft stop (watchdog, gateway shutdown) before the loop applied it
        assert agent._pending_redirect is None
        assert agent._pending_steer == "plain\ntransfer"
        # Unsettled again: the finalizer hands back the plain one, the transfer stays withdrawable.
        assert agent._drain_leftover_steer() == "plain"
        assert agent.withdraw_steer("t1") is True

    def test_hard_stop_after_fire_settles_like_a_never_upgraded_steer(self):
        agent = self._fired(("transfer", "t1"))
        agent.interrupt(hard_cancel=True)
        agent.clear_interrupt(hard_cancel=True)
        assert agent._pending_steer is None
        # Dropped unread -> the gateway puts the queued prompt back in its queue.
        assert agent.withdraw_steer("t1") is True

    def test_clear_without_preserve_puts_the_steers_back(self):
        agent = self._fired(("note", None))
        agent.clear_interrupt()
        assert agent._pending_steer == "note"

    def test_applied_redirect_clears_the_side_record(self):
        agent = self._fired(("note", None))
        assert agent._drain_pending_redirect() == "note"
        assert agent._applied_redirect_steer_only is True
        agent.interrupt()
        assert agent._pending_steer is None  # nothing to restore: it was delivered

    def test_explicit_redirect_merged_with_steer_is_not_a_steer_row(self):
        agent = self._bare()
        assert agent.redirect("explicit correction") is True
        agent.steer("then a steer")
        agent._steer_cancel_timer.cancel()
        assert agent._fire_steer_cancel(agent._steer_cancel_gen) is True
        assert agent._pending_redirect == "explicit correction\n\n[Additional user correction]\nthen a steer"
        assert agent._pending_redirect_steer_only is False

    def test_cancel_budget_per_response_and_subagents(self):
        agent = self._bare()
        agent._steer_cancels_since_response = 2
        agent.steer("x")
        assert agent._steer_cancel_timer is None
        child = self._bare()
        child._delegate_depth = 1
        child.steer("x")
        assert child._steer_cancel_timer is None

    def test_no_timer_when_disabled_or_idle_or_executing_tools(self):
        assert self._bare(enabled=False)._maybe_arm_steer_cancel() is False
        idle = self._bare(active=False)
        idle.steer("x")
        assert idle._steer_cancel_timer is None
        busy = self._bare()
        busy._executing_tools = True
        busy.steer("x")
        assert busy._steer_cancel_timer is None
        streaming = self._bare()
        streaming._fire_tool_gen_started(_TOOL)
        streaming.steer("x")
        assert streaming._steer_cancel_timer is None
        # A new request resets the tool-call flag.
        streaming._reset_stream_delivery_tracking()
        assert streaming._model_streaming_tool_call is False


class TestSteerCancelConfig:
    def test_defaults_are_off(self):
        from hermes_cli.config_defaults import DEFAULT_CONFIG

        assert DEFAULT_CONFIG["display"]["steer_cancels_model_call"] is False
        assert DEFAULT_CONFIG["display"]["steer_cancel_debounce_seconds"] == 1.5

    @pytest.mark.parametrize(
        ("display", "enabled", "debounce"),
        [
            ({}, False, 1.5),
            ({"steer_cancels_model_call": True, "steer_cancel_debounce_seconds": 2}, True, 2.0),
            ({"steer_cancels_model_call": "yes", "steer_cancel_debounce_seconds": "bad"}, True, 1.5),
            ({"steer_cancels_model_call": "false", "steer_cancel_debounce_seconds": -1}, False, 0.0),
        ],
    )
    def test_apply_display_config_reads_the_keys(self, display, enabled, debounce):
        from agent.agent_init import _apply_display_config

        agent = SimpleNamespace()
        try:
            _apply_display_config(agent, {"display": display, "agent": {}}, "cli")
        except Exception:
            pass  # later sections may need a full agent; ours run first
        assert agent._steer_cancels_model_call is enabled
        assert agent._steer_cancel_debounce_s == debounce


class TestSteerCancelConcurrencyAndSettlement:
    """Concurrent Stop / turn-end settlement vs debounced steer-cancel timer.

    Verifies the canonical ``_pending_redirect_lock -> _pending_steer_lock`` lock order
    (no AB-BA deadlock), atomic restoration of unapplied redirect-buffered steers,
    atomic cancel-budget accounting, and exact-once ticket fate."""

    @staticmethod
    def _bare(*, enabled: bool = True, active: bool = True, debounce: float = 60.0):
        agent = _agent(enabled=enabled)
        agent._steer_cancel_debounce_s = debounce
        if active:
            agent._model_request_active.set()
        return agent

    def test_concurrent_stop_finalizer_and_debounce_never_deadlock_and_preserve_ticket_fate(self):
        from agent.interrupt_control import is_user_stop, settle_turn_end_steer

        for i in range(40):
            agent = self._bare()
            ticket = f"t-race-{i}"
            agent.steer("plain")
            agent.steer("transfer", ticket=ticket)
            gen = agent._steer_cancel_gen
            if agent._steer_cancel_timer is not None:
                agent._steer_cancel_timer.cancel()

            barrier = threading.Barrier(3)
            out: dict = {}
            errors: list[BaseException] = []

            def _run_debounce():
                try:
                    barrier.wait(timeout=2.0)
                    out["fired"] = agent._fire_steer_cancel(gen)
                except BaseException as exc:
                    errors.append(exc)

            def _run_stop():
                try:
                    barrier.wait(timeout=2.0)
                    agent.hard_interrupt()
                except BaseException as exc:
                    errors.append(exc)

            def _run_settle():
                try:
                    barrier.wait(timeout=2.0)
                    out["leftover"] = settle_turn_end_steer(agent).leftover
                except BaseException as exc:
                    errors.append(exc)

            threads = [
                threading.Thread(target=_run_debounce, daemon=True),
                threading.Thread(target=_run_stop, daemon=True),
                threading.Thread(target=_run_settle, daemon=True),
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=2.0)
                assert not t.is_alive(), f"Deadlock in concurrent stop/settle/debounce round {i}"
            assert not errors, f"Worker raised in round {i}: {errors!r}"

            # No redirect was ever drained/delivered to the model, so the ticketed steer MUST be
            # reclaimable exactly once in EVERY interleaving.
            assert agent.withdraw_steer(ticket) is True, f"Ticket lost in round {i}: out={out}"
            assert agent.withdraw_steer(ticket) is False, f"Ticket reclaimed twice in round {i}"
            if is_user_stop(agent):
                # Stop won after settlement: leftover (if handed back before Stop) was ticketless only.
                assert out.get("leftover") in (None, "plain")
            else:
                # Stop won before settlement: settlement observed Stop and dropped everything.
                assert out.get("leftover") is None
                assert agent._pending_steer is None
                assert agent._pending_redirect is None

    def test_turn_end_settlement_restores_unapplied_redirect_steers_for_normal_and_stop(self):
        from agent.interrupt_control import _REASON_HARD_STOP
        from agent.turn_finalizer import _settle_leftover_steer

        # Subcase A: normal / soft-interrupt turn end with an unapplied steer-upgraded redirect
        # carrying both ticketless and ticketed parts, plus a newer ticketless steer.
        agent = self._bare()
        agent.steer("plain-1")
        agent.steer("transfer-1", ticket="t-1")
        agent._steer_cancel_timer.cancel()
        assert agent._fire_steer_cancel(agent._steer_cancel_gen) is True
        # Second ticketless steer arrives after the redirect was staged.
        agent.steer("plain-2")
        if agent._steer_cancel_timer is not None:
            agent._steer_cancel_timer.cancel()

        result: dict = {}
        _settle_leftover_steer(agent, result)
        assert result["pending_steer"] == "plain-1\nplain-2"
        assert result["has_pending_steer"] is True
        assert agent._pending_redirect is None
        assert agent._pending_steer == "transfer-1"
        assert agent.withdraw_steer("t-1") is True
        assert agent.withdraw_steer("t-1") is False

        # Subcase B: user Stop at turn end drops unapplied redirect-buffered steers unread
        # without scheduling pending_steer or setting has_pending_steer; ticket stays reclaimable once.
        stopped = self._bare()
        stopped.steer("plain-stop")
        stopped.steer("transfer-stop", ticket="t-stop")
        stopped._steer_cancel_timer.cancel()
        assert stopped._fire_steer_cancel(stopped._steer_cancel_gen) is True
        # Simulate user Stop state set directly before settlement.
        stopped._hard_interrupt_requested.set()
        stopped._tool_interrupt_reason = _REASON_HARD_STOP

        stop_result: dict = {}
        _settle_leftover_steer(stopped, stop_result)
        assert "pending_steer" not in stop_result
        assert "has_pending_steer" not in stop_result
        assert stopped._pending_redirect is None
        assert stopped._pending_steer is None
        assert stopped.withdraw_steer("t-stop") is True
        assert stopped.withdraw_steer("t-stop") is False

    def test_stale_timer_generation_blocked_after_settlement_and_stop(self):
        from agent.interrupt_control import settle_turn_end_steer

        agent = self._bare()
        agent.steer("first", ticket="t-keep")
        stale_gen = agent._steer_cancel_gen
        agent._steer_cancel_timer.cancel()

        # Settlement invalidates stale_gen while keeping the ticketed steer buffered.
        assert settle_turn_end_steer(agent).leftover is None
        assert agent._pending_steer == "first"
        # Even if a new request is active, the stale generation from before settlement is rejected.
        agent._model_request_active.set()
        assert agent._fire_steer_cancel(stale_gen) is False
        assert agent._pending_redirect is None
        assert int(getattr(agent, "_steer_cancels_since_response", 0)) == 0
        assert agent.withdraw_steer("t-keep") is True
        assert agent.withdraw_steer("t-keep") is False

    def test_concurrent_debounce_fire_enforces_cancel_budget_atomically(self):
        from agent.interrupt_control import _MAX_STEER_CANCELS_PER_RESPONSE

        agent = self._bare()
        agent._steer_cancels_since_response = _MAX_STEER_CANCELS_PER_RESPONSE - 1
        agent.steer("only-once", ticket="t-budget")
        gen = agent._steer_cancel_gen
        agent._steer_cancel_timer.cancel()

        barrier = threading.Barrier(2)
        results: list[bool] = []
        errors: list[BaseException] = []

        def _fire():
            try:
                barrier.wait(timeout=2.0)
                results.append(agent._fire_steer_cancel(gen))
            except BaseException as exc:
                errors.append(exc)

        t1 = threading.Thread(target=_fire, daemon=True)
        t2 = threading.Thread(target=_fire, daemon=True)
        t1.start()
        t2.start()
        t1.join(timeout=2.0)
        t2.join(timeout=2.0)
        assert not t1.is_alive() and not t2.is_alive()
        assert not errors
        assert len(results) == 2
        assert results.count(True) == 1
        assert results.count(False) == 1
        assert agent._steer_cancels_since_response == _MAX_STEER_CANCELS_PER_RESPONSE
        assert agent._pending_redirect == "only-once"
        assert agent._pending_steer is None

    def test_restart_cap_preserves_ticket_ownership_and_chronological_order(self):
        from agent.turn_iteration_prep import apply_retry_restarts
        from agent.turn_finalizer import _settle_leftover_steer

        agent = self._bare()
        agent.steer("same text", ticket="t-dup-1")
        agent.steer("same text", ticket="t-dup-2")
        agent.steer("older plain")
        agent._steer_cancel_timer.cancel()
        assert agent._fire_steer_cancel(agent._steer_cancel_gen) is True
        # A newer unticketed steer arrives after the redirect was staged.
        agent.steer("newer plain")
        agent._steer_cancel_timer.cancel()

        retry = SimpleNamespace(
            restart_with_redirected_messages=True,
            restart_with_compressed_messages=False,
            restart_with_rebuilt_messages=False,
        )
        verdict = apply_retry_restarts(
            agent,
            _retry=retry,
            response=None,
            interrupted=False,
            messages=[],
            conversation_history=[],
            user_message="hi",
            api_kwargs={},
            current_turn_user_idx=0,
            final_response="",
            retry_count=0,
            max_retries=1,
            api_call_count=1,
            restart_count=1,
            length_continue_retries=0,
            _preflight_compression_blocked=False,
            _turn_exit_reason=None,
        )
        assert verdict.action == "break"
        assert verdict._turn_exit_reason == "redirect_restart_limit_exceeded"
        assert agent._pending_redirect is None

        result: dict = {}
        _settle_leftover_steer(agent, result)
        # Older plain text stays ahead of newer plain text; both identical-text tickets stay
        # individually withdrawable once each.
        assert result["pending_steer"] == "older plain\nnewer plain"
        assert result["has_pending_steer"] is True
        assert agent.withdraw_steer("t-dup-1") is True
        assert agent.withdraw_steer("t-dup-1") is False
        assert agent.withdraw_steer("t-dup-2") is True
        assert agent.withdraw_steer("t-dup-2") is False

    def test_withdraw_staged_redirect_ticket_has_no_resurrection_on_stop(self):
        from agent.interrupt_control import settle_turn_end_steer

        agent = self._bare()
        agent.steer("staged transfer", ticket="t-staged")
        agent.steer("unseen transfer", ticket="t-unseen")
        agent._steer_cancel_timer.cancel()
        assert agent._fire_steer_cancel(agent._steer_cancel_gen) is True

        # Observing False while staged settles t-staged once and for all; a later Stop cannot resurrect it.
        assert agent._steer_ticket_fates == {"t-staged": True, "t-unseen": True}
        assert agent.withdraw_steer("t-staged") is False

        # A subsequent hard Stop + settlement restores and drops unread t-unseen (reclaimable once),
        # while t-staged stays settled (False).
        agent.hard_interrupt()
        settlement = settle_turn_end_steer(agent)
        assert settlement.leftover is None
        assert settlement.user_stop is True
        assert agent.withdraw_steer("t-staged") is False
        assert agent.withdraw_steer("t-unseen") is True
        assert agent.withdraw_steer("t-unseen") is False

    def test_fire_steer_cancel_captures_abort_hook_under_lock_not_replacement_request(self):
        agent = self._bare()
        aborted: list[tuple[str, str]] = []
        hook1_entered = threading.Event()
        release_hook1 = threading.Event()

        def _abort_old(reason):
            aborted.append(("old", reason))
            hook1_entered.set()
            release_hook1.wait(timeout=2.0)

        def _abort_replacement(reason):
            aborted.append(("replacement", reason))

        agent._active_request_abort = _abort_old
        agent.steer("cancel old")
        gen = agent._steer_cancel_gen
        agent._steer_cancel_timer.cancel()

        # Simulate replacement request registering its new abort hook as soon as _pending_redirect_lock
        # releases; _fire_steer_cancel must only invoke the snapshotted old abort hook.
        orig_invoke = agent._invoke_redirect_abort

        def _swap_before_invoke(abort_fn):
            agent._active_request_abort = _abort_replacement
            release_hook1.set()
            return orig_invoke(abort_fn)

        agent._invoke_redirect_abort = _swap_before_invoke
        assert agent._fire_steer_cancel(gen) is True
        assert aborted == [("old", "redirect_abort")]

    def test_spoken_steer_cancel_preserves_voice_mode_through_redirect_and_restart_cap(self):
        from agent.voice_turn_route import flag_spoken_redirect, spoken_mode

        # Subcase A: spoken steer upgraded to redirect keeps voice metadata on drain + row flagging.
        agent = self._bare()
        agent.steer("check pricing", voice="live")
        agent._steer_cancel_timer.cancel()
        assert agent._fire_steer_cancel(agent._steer_cancel_gen) is True
        drained = agent._drain_pending_redirect()
        assert drained == "check pricing"
        assert spoken_mode(agent._redirect_last_drain_voices) == "live"
        row = flag_spoken_redirect(agent, {"role": "user", "content": drained, "api_content": drained})
        assert (row.get("display_metadata") or {}).get("voice_aside") is True

        # Subcase B: spoken ticketed steer hitting restart cap restores both ticket AND voice mode.
        capped = self._bare()
        capped.steer("keep voice", ticket="t-voice-1", voice="chained")
        capped._steer_cancel_timer.cancel()
        assert capped._fire_steer_cancel(capped._steer_cancel_gen) is True
        assert capped._requeue_unapplied_redirect() is True
        assert capped._pending_redirect is None
        restored = capped._pending_steer_parts
        assert len(restored) == 1
        assert restored[0].ticket == "t-voice-1"
        assert restored[0].text == "keep voice"
        assert restored[0].voice == "chained"
        assert capped.withdraw_steer("t-voice-1") is True
        assert capped.withdraw_steer("t-voice-1") is False
