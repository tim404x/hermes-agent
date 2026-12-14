"""Isolated thread-pool executors for the multiplexed gateway process.

Under a single multiplexed gateway running 6+ profiles on one asyncio event loop, routing
SQLite writes, profile scope loads, delivery ledger writes, and topic recovery through
``asyncio.to_thread()`` shares Python's single default executor (~32 threads). When one
heavy profile (e.g. Neo or Kepler on a 13-15 GB ``state.db``) holds its SQLite writer
mutex, queued writes fill the default executor and freeze completely idle sibling profiles
(Forge, Apex, Atlas, Delta).

This module partitions blocking work into isolated, bounded pools:
- **Per-profile DB write executors** (``max_workers=4`` per profile): a stuck writer in
  profile A can occupy at most 4 threads in A's pool and can never starve profile B or
  fast ingress.
- **Per-profile DB read executors** (``max_workers=4`` per profile): keeps quick reads
  like ``admissions.get`` off the event loop without competing against writers.
- **Fast ingress/scope executor** (``max_workers=16``): serves profile scope prefetch and
  lightweight topic recovery with zero DB-writer head-of-line blocking.
- **Delivery ledger executor** (``max_workers=4``): dedicated to the standalone
  ``delivery_ledger.db`` so final-reply persistence never waits on ``state.db`` pools.
"""
from __future__ import annotations

import asyncio
import contextvars
import functools
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, TypeVar

T = TypeVar("T")

PROFILE_DB_WRITE_WORKERS = 4
PROFILE_DB_READ_WORKERS = 4
INGRESS_WORKERS = 16
DELIVERY_LEDGER_WORKERS = 4

_LOCK = threading.Lock()
_PROFILE_WRITE_POOLS: dict[str, ThreadPoolExecutor] = {}
_PROFILE_READ_POOLS: dict[str, ThreadPoolExecutor] = {}
_INGRESS_POOL: ThreadPoolExecutor | None = None
_DELIVERY_LEDGER_POOL: ThreadPoolExecutor | None = None

_SLUG_RE = re.compile(r"[^A-Za-z0-9_-]+")


def _safe_slug(profile_key: str) -> str:
    raw = str(profile_key or "default").strip()
    if "/" in raw or "\\" in raw:
        raw = Path(raw).name or raw
    slug = _SLUG_RE.sub("-", raw).strip("-")
    return (slug or "default")[:24]


def authority_profile_key(authority: Any) -> str:
    """Stable per-profile key derived from a session authority or persistence handle."""
    if authority is None:
        return "default"
    if isinstance(authority, (str, Path)):
        val = str(authority).strip()
        return val or "default"
    pid = getattr(authority, "profile_id", None)
    if isinstance(pid, str) and pid.strip():
        return pid.strip()
    home = getattr(authority, "home", None)
    if isinstance(home, (str, Path)) and str(home).strip():
        return str(Path(home).resolve())
    pdir = getattr(getattr(getattr(authority, "persistence", None), "scope", None), "profile_dir", None)
    if isinstance(pdir, (str, Path)) and str(pdir).strip():
        return str(Path(pdir).resolve())
    return "default"


def profile_write_executor(profile_key: Any) -> ThreadPoolExecutor:
    """Bounded per-profile DB-write executor (``max_workers=4``)."""
    key = authority_profile_key(profile_key)
    with _LOCK:
        pool = _PROFILE_WRITE_POOLS.get(key)
        if pool is None or getattr(pool, "_shutdown", False):
            pool = ThreadPoolExecutor(
                max_workers=PROFILE_DB_WRITE_WORKERS,
                thread_name_prefix=f"hermes-dbw-{_safe_slug(key)}",
            )
            _PROFILE_WRITE_POOLS[key] = pool
        return pool


def profile_read_executor(profile_key: Any) -> ThreadPoolExecutor:
    """Bounded per-profile DB-read executor (``max_workers=4``)."""
    key = authority_profile_key(profile_key)
    with _LOCK:
        pool = _PROFILE_READ_POOLS.get(key)
        if pool is None or getattr(pool, "_shutdown", False):
            pool = ThreadPoolExecutor(
                max_workers=PROFILE_DB_READ_WORKERS,
                thread_name_prefix=f"hermes-dbr-{_safe_slug(key)}",
            )
            _PROFILE_READ_POOLS[key] = pool
        return pool


def ingress_executor() -> ThreadPoolExecutor:
    """Shared fast ingress/scope executor isolated from all DB-write pools."""
    global _INGRESS_POOL
    with _LOCK:
        if _INGRESS_POOL is None or getattr(_INGRESS_POOL, "_shutdown", False):
            _INGRESS_POOL = ThreadPoolExecutor(
                max_workers=INGRESS_WORKERS,
                thread_name_prefix="hermes-ingress",
            )
        return _INGRESS_POOL


def delivery_ledger_executor() -> ThreadPoolExecutor:
    """Dedicated executor for standalone ``delivery_ledger.db`` I/O."""
    global _DELIVERY_LEDGER_POOL
    with _LOCK:
        if _DELIVERY_LEDGER_POOL is None or getattr(_DELIVERY_LEDGER_POOL, "_shutdown", False):
            _DELIVERY_LEDGER_POOL = ThreadPoolExecutor(
                max_workers=DELIVERY_LEDGER_WORKERS,
                thread_name_prefix="hermes-ledger",
            )
        return _DELIVERY_LEDGER_POOL


async def run_in_executor_with_context(
    executor: ThreadPoolExecutor,
    func: Callable[..., T],
    /,
    *args: Any,
    **kwargs: Any,
) -> T:
    """Run *func* in *executor* while propagating current ``contextvars`` (matching ``asyncio.to_thread``)."""
    loop = asyncio.get_running_loop()
    ctx = contextvars.copy_context()
    call = functools.partial(ctx.run, func, *args, **kwargs)
    return await loop.run_in_executor(executor, call)


async def run_in_profile_write_executor(
    authority: Any, func: Callable[..., T], /, *args: Any, **kwargs: Any,
) -> T:
    return await run_in_executor_with_context(profile_write_executor(authority), func, *args, **kwargs)


async def run_in_profile_read_executor(
    authority: Any, func: Callable[..., T], /, *args: Any, **kwargs: Any,
) -> T:
    return await run_in_executor_with_context(profile_read_executor(authority), func, *args, **kwargs)


async def run_in_ingress_executor(func: Callable[..., T], /, *args: Any, **kwargs: Any) -> T:
    return await run_in_executor_with_context(ingress_executor(), func, *args, **kwargs)


async def run_in_delivery_ledger_executor(func: Callable[..., T], /, *args: Any, **kwargs: Any) -> T:
    return await run_in_executor_with_context(delivery_ledger_executor(), func, *args, **kwargs)


def shutdown_multiplex_executors(*, wait: bool = False) -> None:
    """Shut down and clear all cached multiplex executors (for clean shutdown / tests)."""
    global _INGRESS_POOL, _DELIVERY_LEDGER_POOL
    with _LOCK:
        pools = list(_PROFILE_WRITE_POOLS.values()) + list(_PROFILE_READ_POOLS.values())
        _PROFILE_WRITE_POOLS.clear()
        _PROFILE_READ_POOLS.clear()
        if _INGRESS_POOL is not None:
            pools.append(_INGRESS_POOL)
            _INGRESS_POOL = None
        if _DELIVERY_LEDGER_POOL is not None:
            pools.append(_DELIVERY_LEDGER_POOL)
            _DELIVERY_LEDGER_POOL = None
    for pool in pools:
        try:
            pool.shutdown(wait=wait, cancel_futures=not wait)
        except Exception:
            pass
