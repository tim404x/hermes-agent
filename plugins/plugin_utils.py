"""Thread-safe lazy singletons for plugin authors (stdlib-only).

The ``if _client is None: _client = Expensive()`` footgun: two threads pass the guard, both
build, the second leaks the first's connections. :func:`lazy_singleton` decorates a zero-arg
accessor; :class:`SingletonSlot` is the manual slot when the instance depends on an argument.
"""

from __future__ import annotations

import functools
import os
import threading
from pathlib import Path
from typing import Callable, Generic, Optional, Sequence, TypeVar, cast

__all__ = ["SingletonSlot", "build_batch_worker_command", "lazy_singleton"]

T = TypeVar("T")


class SingletonSlot(Generic[T]):
    """Thread-safe lazy slot: caches the first successfully-built instance ("first config wins").
    The factory runs at most once under concurrent first calls; if it raises, nothing is cached
    and the next call retries. ``_slot.get(lambda: Honcho(**resolve(config)))``."""

    __slots__ = ("_lock", "_set", "_value")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._value: Optional[T] = None
        self._set = False

    def get(self, factory: Callable[[], T]) -> T:
        # Fast path without the lock: a bool + ref read is atomic under the GIL.
        if self._set:
            return cast(T, self._value)
        with self._lock:
            if self._set:
                return cast(T, self._value)
            value = factory()
            self._value = value
            self._set = True
            return value

    def peek(self) -> Optional[T]:
        """Return the cached instance without building it (None if unset)."""
        return self._value if self._set else None

    def reset(self) -> None:
        """Drop the cached instance so the next ``get()`` rebuilds it."""
        with self._lock:
            self._value = None
            self._set = False


def lazy_singleton(factory: Callable[[], T]) -> Callable[[], T]:
    """Wrap a zero-argument factory into a thread-safe lazy singleton accessor (factory runs once
    even under concurrent first calls; on raise the next call retries). ``.reset()`` drops it."""
    slot: SingletonSlot[T] = SingletonSlot()

    @functools.wraps(factory)
    def accessor() -> T:
        return slot.get(factory)

    accessor.reset = slot.reset  # type: ignore[attr-defined]
    return accessor


def build_batch_worker_command(
    cmd: Sequence[str],
    *,
    target_home: Path,
    unit_suffix: str,
    extra_env: Optional[dict[str, str]] = None,
) -> tuple[list[str], dict[str, str], bool]:
    """Build ``(argv, env, scoped)`` for an isolated, low-priority background plugin worker.

    Uses ``served_profile_child_env(..., inherit_credentials=False)`` so profile B's worker
    never inherits profile A's credentials or scratch paths, and wraps ``cmd`` into
    ``hermes-batch.slice`` via ``gateway.systemd_scope`` when Linux systemd user scopes are
    available.
    """
    resolved_home = Path(target_home).resolve()
    base_cmd = list(cmd)
    try:
        from terminal_backends.local import served_profile_child_env

        env = served_profile_child_env(
            target_home=resolved_home,
            inherit_credentials=False,
        )
    except Exception:
        # Minimal safe fallback if local backend is unavailable in stripped environments.
        # Never forward TMPDIR (which may point at the launching profile's private scratch dir).
        env = {
            k: v
            for k, v in os.environ.items()
            if k in {"PATH", "HOME", "USER", "LANG", "LC_ALL", "TERM", "XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS"}
        }
        env["HERMES_HOME"] = str(resolved_home)

    repo_root = str(Path(__file__).resolve().parents[1])
    existing_pp = env.get("PYTHONPATH", "")
    pp_parts = [p for p in existing_pp.split(os.pathsep) if p]
    if repo_root not in pp_parts:
        pp_parts.insert(0, repo_root)
    env["PYTHONPATH"] = os.pathsep.join(pp_parts)
    if extra_env:
        env.update(extra_env)

    try:
        from gateway import systemd_scope

        if systemd_scope._IS_LINUX and systemd_scope._systemd_run_user_scope_available():
            scoped_argv = systemd_scope._build_systemd_scope_argv(
                base_cmd,
                unit_suffix=unit_suffix,
                slice_name=systemd_scope.HERMES_BATCH_SLICE,
                nice=systemd_scope._DEFAULT_BATCH_NICE,
                cpu_weight=systemd_scope._DEFAULT_BATCH_CPU_WEIGHT,
                io_weight=systemd_scope._DEFAULT_BATCH_IO_WEIGHT,
            )
            if scoped_argv != base_cmd:
                env.update(systemd_scope.systemd_user_bus_env(env))
                return scoped_argv, env, True
    except Exception:
        pass
    return base_cmd, env, False
