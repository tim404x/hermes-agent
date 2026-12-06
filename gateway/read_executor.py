"""Scoped bounded executor for concurrent read-only WS projections.

Concurrent WS read lanes bind a dedicated ``ThreadPoolExecutor`` in their task context so
saturating slow read projections (large transcripts, multi-profile scans, usage probes) can
never starve the event loop's default executor or serial control RPCs (interrupts,
``prompt.submit``, ``session.create``).
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import contextvars
import functools
from typing import Any, Callable, Iterator

_read_executor: contextvars.ContextVar[concurrent.futures.Executor | None] = contextvars.ContextVar(
    "hermes_ws_read_executor",
    default=None,
)


@contextlib.contextmanager
def use_read_executor(executor: concurrent.futures.Executor | None) -> Iterator[None]:
    """Bind *executor* as the thread offload target for read-only calls in this task context."""
    token = _read_executor.set(executor)
    try:
        yield
    finally:
        _read_executor.reset(token)


def active_read_executor() -> concurrent.futures.Executor | None:
    """Currently bound read executor for this task context, or ``None``."""
    return _read_executor.get()


async def read_to_thread(func: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
    """Offload a read-only blocking call to the scoped read executor when bound, else default executor."""
    executor = _read_executor.get()
    if executor is None:
        return await asyncio.to_thread(func, *args, **kwargs)
    ctx = contextvars.copy_context()
    call = functools.partial(ctx.run, func, *args, **kwargs)
    return await asyncio.get_running_loop().run_in_executor(executor, call)
