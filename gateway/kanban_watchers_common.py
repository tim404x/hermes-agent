"""Plumbing shared by the kanban notifier and dispatcher loops.

Thread offload, board enumeration, live-config coercers and the singleton
dispatcher lock live here so the notifier, dispatcher and mixin modules read
them from one place.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
from contextvars import Context
from pathlib import Path
from typing import Any, Callable, Optional

# Keep the logger name run.py used so extracted log records are unchanged.
logger = logging.getLogger("gateway.run")


def _run_in_fresh_context(func: Callable[..., Any], /, *args: Any) -> Any:
    """Run *func* in an empty ``Context`` so request-local ContextVars stay behind.

    ``asyncio.to_thread`` copies the caller's context; a lingering
    ``delegate_task`` child marker would make ``write_txn`` false-trip for
    these process-owned writers. An empty Context keeps the DB guard intact
    for real children without exempting dispatcher writes.
    """
    return Context().run(func, *args)


async def _to_thread_process_service(func: Callable[..., Any], /, *args: Any) -> Any:
    """Offload blocking process-service work without inheriting request ContextVars."""
    return await asyncio.to_thread(_run_in_fresh_context, func, *args)


def _list_boards(kb: Any) -> list:
    """Enumerate live boards; fall back to the default board when listing fails."""
    try:
        return kb.list_boards(include_archived=False)
    except Exception:
        return [kb.read_board_metadata(kb.DEFAULT_BOARD)]


def _board_slugs(kb: Any) -> list:
    return [b.get("slug") or kb.DEFAULT_BOARD for b in _list_boards(kb)]


def _cap_int(raw: Any) -> Optional[int]:
    """Parse one ``kanban.*`` concurrency cap: a positive int, else None (unset, invalid or < 1).

    Silent so the dispatcher's per-tick re-read cannot log every tick;
    :func:`_positive_int_setting` adds the one-time boot log lines.
    """
    if raw is None:
        return None
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return None
    return value if value >= 1 else None


def _positive_int_setting(kanban_cfg: dict, key: str) -> Optional[int]:
    """Parse an optional ``kanban.<key>`` int cap at boot, logging the outcome once."""
    raw = kanban_cfg.get(key)
    value = _cap_int(raw)
    if raw is not None and value is None:
        logger.warning("kanban dispatcher: invalid kanban.%s=%r (must be an integer >= 1); ignoring", key, raw)
    elif value is not None:
        logger.info("kanban dispatcher: %s=%d", key, value)
    return value


def _resolve_auto_decompose_settings(load_config: Callable[[], Any]) -> tuple[bool, int]:
    """Live (enabled, per_tick) auto-decompose settings, re-read every dispatcher tick.

    Fails safe: a config read error returns ``(False, 3)`` rather than
    re-enabling a feature the user turned off. ``per_tick`` is clamped to ``>= 1``.

    Read fresh from config on every dispatcher tick (#49638) so that flipping ``kanban.auto_decompose:
    false`` to STOP runaway fan-out takes effect on the next tick instead of requiring a gateway restart.
    Auto-decompose is a safety toggle — a user who sees it create and launch tasks they didn't intend
    reaches for this flag to halt it, and a stale boot-captured value silently ignoring that change is the
    bug reported in #49638.
    """
    try:
        cfg = load_config()
    except Exception:
        return False, 3
    kcfg = cfg.get("kanban", {}) if isinstance(cfg, dict) else {}
    try:
        per_tick = int(kcfg.get("auto_decompose_per_tick", 3) or 3)
    except (TypeError, ValueError):
        per_tick = 3
    return bool(kcfg.get("auto_decompose", True)), max(per_tick, 1)


def _gc_retention_days() -> int:
    """``kanban.done_sub_retention_days`` (default 30; 0 disables), re-read per sweep; fails safe to 30."""
    try:
        from hermes_cli.config import load_config

        return int(((load_config() or {}).get("kanban") or {}).get("done_sub_retention_days", 30))
    except Exception:
        return 30


def _kanban_dispatch_allowed() -> bool:
    """False while the global emergency stop (`hermes pause`) is engaged.

    Checked every tick before spawning, so a pause applies on the next tick;
    in-flight workers are never touched. Fails open if estop is unimportable.
    """
    try:
        from agent.estop import check_paused
    except ImportError:
        return True
    return not check_paused("kanban", logger)


def _acquire_singleton_lock(lock_path) -> tuple[Optional[object], str]:
    """Take the exclusive, non-blocking advisory lock for the sole dispatcher.

    Only one gateway machine-wide may run the embedded dispatcher: concurrent
    dispatchers double reclaim frequency and claim events, and with
    ``wal_autocheckpoint=0`` concurrent manual checkpoints can corrupt index
    pages. ``dispatch_in_gateway`` is the primary control; this is the backstop.

    Returns ``(handle, "held")`` (release via :func:`_release_singleton_lock`),
    ``(None, "contended")`` when another process holds it (caller must NOT
    dispatch), or ``(None, "unavailable")`` when locking cannot be performed
    (caller falls back to config control).
    """
    try:
        from gateway.status import _try_acquire_file_lock  # deferred; same package
    except ImportError:
        return None, "unavailable"
    try:
        Path(lock_path).parent.mkdir(parents=True, exist_ok=True)
        handle = open(str(lock_path), "a+", encoding="utf-8")  # windows-footgun: ok (append-mode lock handle, write not read)
    except OSError:
        return None, "unavailable"
    if not _try_acquire_file_lock(handle):
        handle.close()
        return None, "contended"
    return handle, "held"


def _release_singleton_lock(handle) -> None:
    """Release a lock acquired via :func:`_acquire_singleton_lock`."""
    if handle is None:
        return
    with contextlib.suppress(Exception):
        from gateway.status import _release_file_lock

        _release_file_lock(handle)
    with contextlib.suppress(Exception):
        handle.close()


def _extract_prose_paths(adapter: Any, text: str) -> list[str]:
    """Extract local file references from summary/result prose, safe on mock adapters."""
    from gateway.platforms.base import BasePlatformAdapter

    extractor = getattr(adapter, "extract_local_files", None)
    if callable(extractor):
        try:
            res = extractor(text)
            if isinstance(res, tuple) and res and isinstance(res[0], (list, tuple)):
                return [p for p in res[0] if isinstance(p, str)]
        except Exception:
            pass
    return BasePlatformAdapter.extract_local_files(text)[0]


def _safe_resolved_path(path: str) -> Optional[str]:
    """Expand and resolve *path* safely; returns None for malformed/unresolvable inputs."""
    if not path or "\x00" in path:
        return None
    try:
        return str(Path(os.path.expanduser(path)).resolve())
    except (OSError, RuntimeError, ValueError):
        return None


def resolve_kanban_artifact_paths(
    *, adapter: Any, event_payload: Optional[dict], task: Any,
) -> list[str]:
    """Discover, deduplicate, and policy-filter unpinned Kanban artifact paths.

    Sources, in priority order: ``event_payload['artifacts']``,
    ``event_payload['summary']``, then ``task.result`` (legacy). Missing files,
    malformed paths, and paths disallowed by media delivery policy are dropped.
    Shared by both passive artifact uploads and wake-payload artifact listing so
    both paths apply identical discovery and safety rules.
    """
    raw_paths: list[str] = []
    prose_paths: list[str] = []
    staged_sources: set[str] = set()
    if isinstance(event_payload, dict):
        raw = event_payload.get("artifacts")
        if isinstance(raw, (list, tuple)):
            raw_paths += [item for item in raw if isinstance(item, str)]
        sources_map = event_payload.get("artifact_sources")
        if isinstance(sources_map, dict):
            for src in sources_map.values():
                if isinstance(src, str) and src:
                    resolved = _safe_resolved_path(src)
                    if resolved:
                        staged_sources.add(resolved)
        summary = event_payload.get("summary")
        if isinstance(summary, str) and summary:
            prose_paths += _extract_prose_paths(adapter, summary)
    if task is not None and getattr(task, "result", None):
        prose_paths += _extract_prose_paths(adapter, str(task.result))
    # A staged copy and the scratch original it was copied from are the
    # same deliverable; on a review handoff (including repeated rounds where a
    # reused filename is disambiguated as plot_1.png) the original still exists,
    # so prose mentions of it must not list or upload the file a second time.
    staged_names = {os.path.basename(p) for p in raw_paths if p and "\x00" not in p}
    for p in prose_paths:
        if not p or "\x00" in p:
            continue
        resolved = _safe_resolved_path(p)
        if resolved and resolved in staged_sources:
            continue
        if os.path.basename(p) in staged_names:
            continue
        raw_paths.append(p)
    candidates: list[str] = []
    refused = event_payload.get("missing_artifacts") if isinstance(event_payload, dict) else None
    for path in raw_paths:
        if isinstance(refused, (list, tuple)) and path in refused:
            continue
        if not path or "\x00" in path:
            continue
        try:
            expanded = os.path.expanduser(path)
            if expanded and expanded not in candidates and os.path.isfile(expanded):
                candidates.append(expanded)
        except (OSError, RuntimeError, ValueError):
            continue
    if not candidates:
        return []
    from gateway.platforms.base import BasePlatformAdapter
    return BasePlatformAdapter.filter_local_delivery_paths(candidates)
