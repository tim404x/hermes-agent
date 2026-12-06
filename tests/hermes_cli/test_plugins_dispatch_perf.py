"""Focused tests for plugin hook signature caching and session lifecycle call-identity keys."""
from __future__ import annotations

import gc
import inspect
import threading
import types

from hermes_cli import plugins_dispatch as dispatch
from hermes_cli.plugins import PluginManager


def test_hook_callback_kwargs_caches_inspect_signature(monkeypatch):
    """inspect.signature() is called once per ordinary function or bound method across repeated
    hook invocations, and is invalidated on _clear_hook_signature_cache()."""
    dispatch._clear_hook_signature_cache()
    real_signature = inspect.signature
    sig_calls = []

    def counting_signature(obj, *args, **kwargs):
        sig_calls.append(obj)
        return real_signature(obj, *args, **kwargs)

    monkeypatch.setattr(dispatch.inspect, "signature", counting_signature)

    def narrow_fn(session_id, model=None):
        return (session_id, model)

    def wide_fn(**kwargs):
        return kwargs

    class BoundHandler:
        def on_event(self, session_id):
            return session_id

    class UnhashableBoundOwner:
        __hash__ = None  # type: ignore[assignment]

        def on_event(self, session_id):
            return session_id

    handler = BoundHandler()
    unhashable_owner = UnhashableBoundOwner()
    payload = {"session_id": "s-1", "model": "m-1", "extra": "ignored"}

    for _ in range(5):
        assert PluginDispatchMixin_kwargs(narrow_fn, payload) == {"session_id": "s-1", "model": "m-1"}
        assert PluginDispatchMixin_kwargs(wide_fn, payload) == payload
        # Fresh bound-method wrapper on every call still hits the id(__func__) cache.
        assert PluginDispatchMixin_kwargs(handler.on_event, payload) == {"session_id": "s-1"}
        # Bound method on an unhashable instance hits cache without calling __hash__.
        assert PluginDispatchMixin_kwargs(unhashable_owner.on_event, payload) == {"session_id": "s-1"}

    assert len(sig_calls) == 4

    # Clearing the cache on plugin reload forces fresh introspection once more.
    dispatch._clear_hook_signature_cache()
    assert PluginDispatchMixin_kwargs(narrow_fn, payload) == {"session_id": "s-1", "model": "m-1"}
    assert len(sig_calls) == 5


def test_hook_signature_cache_equal_callables_mutated_call_and_unhashable_bound():
    """Equal callable instances get independent signatures; mutating __call__ reflects the new
    signature immediately; unhashable callables and bound methods wrapping unhashable callables
    never crash or invoke user __hash__/__eq__ under the cache lock."""
    dispatch._clear_hook_signature_cache()
    payload = {"alpha": 1, "beta": 2, "gamma": 3}

    class EqualCallableBase:
        def __hash__(self):
            return 42

        def __eq__(self, other):
            return isinstance(other, EqualCallableBase)

    class EqualCallableA(EqualCallableBase):
        def __call__(self, alpha):
            return alpha

    class EqualCallableB(EqualCallableBase):
        def __call__(self, beta):
            return beta

    a, b = EqualCallableA(), EqualCallableB()
    assert a == b
    assert PluginDispatchMixin_kwargs(a, payload) == {"alpha": 1}
    assert PluginDispatchMixin_kwargs(b, payload) == {"beta": 2}

    class MutatingCall:
        def __call__(self, alpha):
            return alpha

    mut = MutatingCall()
    assert PluginDispatchMixin_kwargs(mut, payload) == {"alpha": 1}
    MutatingCall.__call__ = lambda self, gamma: gamma  # type: ignore[method-assign]
    assert PluginDispatchMixin_kwargs(mut, payload) == {"gamma": 3}

    class UnhashableCallable:
        __hash__ = None  # type: ignore[assignment]

        def __eq__(self, other):
            return self is other

        def __call__(self, self_arg, beta):
            return (self_arg, beta)

    unhashable = UnhashableCallable()
    assert PluginDispatchMixin_kwargs(unhashable, {"self_arg": 9, **payload}) == {
        "self_arg": 9,
        "beta": 2,
    }
    bound_unhashable = types.MethodType(unhashable, object())
    assert PluginDispatchMixin_kwargs(bound_unhashable, payload) == {"beta": 2}


def test_hook_signature_cache_never_deadlocks_on_reentrant_hash_eq_or_clear():
    """Re-entrant __hash__/__eq__/__del__ calling cache APIs never deadlocks the cache lock."""
    dispatch._clear_hook_signature_cache()
    payload = {"session_id": "s-1", "extra": "ignored"}

    class ReentrantCallable:
        def __hash__(self):
            dispatch._clear_hook_signature_cache()
            return 7

        def __eq__(self, other):
            dispatch._clear_hook_signature_cache()
            return self is other

        def __call__(self, session_id):
            return session_id

        def __del__(self):
            dispatch._clear_hook_signature_cache()

    def make_closure_with_reentrant_finalizer():
        sentinel = ReentrantCallable()

        def hook(session_id):
            return (sentinel, session_id)

        return hook

    done = threading.Event()

    def run_reentrant_sequence():
        rc = ReentrantCallable()
        assert PluginDispatchMixin_kwargs(rc, payload) == {"session_id": "s-1"}
        fn = make_closure_with_reentrant_finalizer()
        assert PluginDispatchMixin_kwargs(fn, payload) == {"session_id": "s-1"}
        del rc, fn
        gc.collect()
        dispatch._clear_hook_signature_cache()
        done.set()

    worker = threading.Thread(target=run_reentrant_sequence, daemon=True)
    worker.start()
    assert done.wait(timeout=3.0), "hook signature cache deadlocked on re-entrant hash/eq/clear"
    worker.join(timeout=3.0)


def PluginDispatchMixin_kwargs(cb, payload):
    return dispatch.PluginDispatchMixin._hook_callback_kwargs(cb, payload)


def test_concurrent_on_session_start_distinct_session_ids_do_not_collide(monkeypatch):
    """Concurrent on_session_start invocations with distinct session_ids must not collapse
    onto gate_key=None and skip the second session's hook."""
    monkeypatch.setattr("hermes_cli.plugins._resolve_hook_callback_timeout", lambda: 5.0)
    both_entered = threading.Barrier(2, timeout=3.0)
    seen = []
    lock = threading.Lock()

    def on_start(session_id=None, **_kwargs):
        with lock:
            seen.append(session_id)
        both_entered.wait()
        return session_id

    mgr = PluginManager()
    mgr._hooks["on_session_start"] = [on_start]

    results = {}

    def fire(sid):
        results[sid] = mgr.invoke_hook("on_session_start", session_id=sid)

    t1 = threading.Thread(target=fire, args=("sess-alpha",), daemon=True)
    t2 = threading.Thread(target=fire, args=("sess-beta",), daemon=True)
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    assert sorted(seen) == ["sess-alpha", "sess-beta"]
    assert results == {"sess-alpha": ["sess-alpha"], "sess-beta": ["sess-beta"]}


def test_concurrent_on_session_end_distinct_session_ids_do_not_collide(monkeypatch):
    """Concurrent on_session_end invocations with distinct session_ids (even without turn_id)
    must not collapse onto gate_key=None."""
    monkeypatch.setattr("hermes_cli.plugins._resolve_hook_callback_timeout", lambda: 5.0)
    both_entered = threading.Barrier(2, timeout=3.0)
    seen = []
    lock = threading.Lock()

    def on_end(session_id=None, **_kwargs):
        with lock:
            seen.append(session_id)
        both_entered.wait()
        return session_id

    mgr = PluginManager()
    mgr._hooks["on_session_end"] = [on_end]

    results = {}

    def fire(sid):
        results[sid] = mgr.invoke_hook("on_session_end", session_id=sid)

    t1 = threading.Thread(target=fire, args=("sess-1",), daemon=True)
    t2 = threading.Thread(target=fire, args=("sess-2",), daemon=True)
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    assert sorted(seen) == ["sess-1", "sess-2"]
    assert results == {"sess-1": ["sess-1"], "sess-2": ["sess-2"]}


def test_hook_signature_cache_intervening_clear_with_reentrant_param_name_del_never_deadlocks(monkeypatch):
    """An intervening _clear_hook_signature_cache() during inspect.signature() when the old cache
    dict holds a parameter-name object whose __del__ calls _clear_hook_signature_cache() MUST NOT
    deadlock (no local cache dict ref may be held across inspection and dropped inside the lock)."""
    dispatch._clear_hook_signature_cache()
    real_signature = inspect.signature
    del_called = threading.Event()

    class _ReentrantParamName(str):
        def __del__(self):
            dispatch._clear_hook_signature_cache()
            del_called.set()

    def seed_fn(session_id):
        return session_id

    def target_fn(model):
        return model

    # Step 1: Populate the current _HOOK_FUNC_SIG_CACHE dict with an entry whose frozenset holds
    # a _ReentrantParamName object (only referenced by this cache dict!).
    def seed_signature(obj, *args, **kwargs):
        if obj is seed_fn:
            param = inspect.Parameter(_ReentrantParamName("session_id"), inspect.Parameter.POSITIONAL_OR_KEYWORD)
            return inspect.Signature(parameters=[param])
        if obj is target_fn:
            # Intervening clear while target_fn is mid-inspection!
            # Previously, target_fn's frame held the old cache dict in local `cache` across
            # _compute_accepted_hook_kwargs, then dropped its last ref INSIDE the second lock -> DEADLOCK!
            dispatch._clear_hook_signature_cache()
        return real_signature(obj, *args, **kwargs)

    monkeypatch.setattr(dispatch.inspect, "signature", seed_signature)

    done = threading.Event()

    def run_sequence():
        assert PluginDispatchMixin_kwargs(seed_fn, {"session_id": "s1", "extra": 1}) == {"session_id": "s1"}
        # Now call target_fn: first lookup misses on the old dict (holding seed_fn's entry),
        # inspection triggers _clear_hook_signature_cache(), then second lock stores target_fn.
        assert PluginDispatchMixin_kwargs(target_fn, {"model": "m1", "extra": 1}) == {"model": "m1"}
        gc.collect()
        done.set()

    worker = threading.Thread(target=run_sequence, daemon=True)
    worker.start()
    assert done.wait(timeout=3.0), "deadlocked dropping evicted hook-signature cache dict under lock"
    worker.join(timeout=3.0)
    assert del_called.is_set()
