"""Persistent per-profile provider quarantine for terminal disabled-account / ToS-revoked errors.

When a provider reports that the service/account itself has been disabled (e.g. Antigravity
``service has been disabled in this account``), retrying burns turns and latency on a permanently
dead route, and frozen ``state_meta`` session policies keep pinning turns back onto that dead
provider across restarts.

This module records quarantined providers under ``<profile_home>/provider_quarantine.json`` so
both in-process turns and managed workers skip the disabled provider with zero wire attempts and
auto-rebind frozen policies to a healthy fallback or the profile's live default route.
"""
from __future__ import annotations

import contextlib
import json
import logging
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Mapping, Optional

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]

from hermes_constants import get_hermes_home

logger = logging.getLogger(__name__)

QUARANTINE_FILENAME = "provider_quarantine.json"
DEFAULT_QUARANTINE_TTL_SECONDS = 7 * 24 * 60 * 60.0  # 7 days unless cleared or re-authed

_CACHE_LOCK = threading.Lock()
_WRITE_LOCKS_GUARD = threading.Lock()
_WRITE_LOCKS: dict[Path, threading.RLock] = {}
# resolved_path -> (mtime_ns, size, entries_dict)
_CACHE: dict[Path, tuple[int, int, dict[str, dict[str, Any]]]] = {}


def _path_lock(path: Path) -> threading.RLock:
    with _WRITE_LOCKS_GUARD:
        lock = _WRITE_LOCKS.get(path)
        if lock is None:
            lock = threading.RLock()
            _WRITE_LOCKS[path] = lock
        return lock


@contextlib.contextmanager
def _serialized_quarantine_rw(path: Path):
    """Serialize read-modify-write across both threads and sibling worker processes."""
    lock = _path_lock(path)
    with lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        lock_file = path.parent / f".{QUARANTINE_FILENAME}.lock"
        if fcntl is None:
            yield
            return
        fd = os.open(str(lock_file), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)


def _normalize_provider(provider: Optional[str]) -> str:
    return str(provider or "").strip().lower()


def _quarantine_path(home: Optional[str | Path] = None) -> Path:
    base = Path(home) if isinstance(home, (str, Path)) and str(home).strip() else get_hermes_home()
    return base.resolve() / QUARANTINE_FILENAME


def _load_entries(path: Path) -> dict[str, dict[str, Any]]:
    try:
        st = path.stat()
    except OSError:
        with _CACHE_LOCK:
            _CACHE.pop(path, None)
        return {}
    with _CACHE_LOCK:
        cached = _CACHE.get(path)
        if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
            return dict(cached[2])
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        entries = raw if isinstance(raw, dict) else {}
        normalized = {
            _normalize_provider(k): dict(v)
            for k, v in entries.items()
            if _normalize_provider(k) and isinstance(v, dict)
        }
    except Exception:
        logger.debug("Failed to read provider quarantine file %s", path, exc_info=True)
        normalized = {}
    with _CACHE_LOCK:
        _CACHE[path] = (st.st_mtime_ns, st.st_size, normalized)
    return dict(normalized)


def _save_entries(path: Path, entries: dict[str, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".provider_quarantine_", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(entries, fh, indent=2, sort_keys=True)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    try:
        st = path.stat()
        with _CACHE_LOCK:
            _CACHE[path] = (st.st_mtime_ns, st.st_size, dict(entries))
    except OSError:
        with _CACHE_LOCK:
            _CACHE.pop(path, None)


def quarantine_provider(
    provider: str,
    *,
    reason: str = "",
    home: Optional[str | Path] = None,
    ttl_seconds: Optional[float] = DEFAULT_QUARANTINE_TTL_SECONDS,
    now: Optional[float] = None,
) -> bool:
    """Persistently quarantine *provider* for *home* (defaults to current ``get_hermes_home()``)."""
    slug = _normalize_provider(provider)
    if not slug:
        return False
    ts = float(now if now is not None else time.time())
    expires_at = None if ttl_seconds is None else ts + max(0.0, float(ttl_seconds))
    path = _quarantine_path(home)
    try:
        with _serialized_quarantine_rw(path):
            entries = _load_entries(path)
            entries[slug] = {
                "provider": slug,
                "reason": str(reason or "")[:300],
                "quarantined_at": ts,
                "expires_at": expires_at,
            }
            _save_entries(path, entries)
        logger.warning(
            "Quarantined disabled provider %r at %s (reason=%s)",
            slug,
            path,
            str(reason or "")[:160],
        )
        return True
    except Exception:
        logger.debug("Failed to persist provider quarantine for %r", slug, exc_info=True)
        return False


def get_provider_quarantine(
    provider: Optional[str],
    *,
    home: Optional[str | Path] = None,
    now: Optional[float] = None,
) -> Optional[dict[str, Any]]:
    """Return the active quarantine entry for *provider*, or ``None`` if healthy/expired."""
    slug = _normalize_provider(provider)
    if not slug:
        return None
    path = _quarantine_path(home)
    entry = _load_entries(path).get(slug)
    if not entry:
        return None
    expires_at = entry.get("expires_at")
    ts = float(now if now is not None else time.time())
    if isinstance(expires_at, (int, float)) and ts >= float(expires_at):
        return None
    return dict(entry)


def is_provider_quarantined(
    provider: Optional[str],
    *,
    home: Optional[str | Path] = None,
    now: Optional[float] = None,
) -> bool:
    return get_provider_quarantine(provider, home=home, now=now) is not None


def clear_provider_quarantine(provider: Optional[str], *, home: Optional[str | Path] = None) -> bool:
    """Remove *provider* from quarantine (returns True if an entry was removed)."""
    slug = _normalize_provider(provider)
    if not slug:
        return False
    path = _quarantine_path(home)
    try:
        with _serialized_quarantine_rw(path):
            entries = _load_entries(path)
            if slug not in entries:
                return False
            entries.pop(slug, None)
            _save_entries(path, entries)
        return True
    except Exception:
        logger.debug("Failed to clear provider quarantine for %r", slug, exc_info=True)
        return False


def is_provider_disabled_in_config(provider: Optional[str], config: Optional[Mapping[str, Any]]) -> bool:
    """True when *provider* is disabled via ``plugins.disabled`` / ``plugins.disabled_by_update``
    or ``providers.<provider>.enabled: false`` in *config*."""
    slug = _normalize_provider(provider)
    if not slug or not isinstance(config, Mapping):
        return False
    plugins_cfg = config.get("plugins")
    if isinstance(plugins_cfg, Mapping):
        for key in ("disabled", "disabled_by_update"):
            vals = plugins_cfg.get(key)
            if isinstance(vals, (list, tuple, set, frozenset)):
                if any(_normalize_provider(v) == slug for v in vals):
                    return True
    providers_cfg = config.get("providers")
    if isinstance(providers_cfg, Mapping):
        for pname, pval in providers_cfg.items():
            if _normalize_provider(pname) == slug and isinstance(pval, Mapping):
                if pval.get("enabled") is False:
                    return True
    return False


def provider_unavailable_reason(
    provider: Optional[str],
    *,
    live_config: Optional[Mapping[str, Any]] = None,
    home: Optional[str | Path] = None,
    now: Optional[float] = None,
) -> Optional[str]:
    """Return a short reason string when *provider* is disabled in live config or quarantined, else None."""
    slug = _normalize_provider(provider)
    if not slug:
        return None
    if is_provider_disabled_in_config(slug, live_config):
        return f"provider {slug!r} is disabled in profile config"
    q = get_provider_quarantine(slug, home=home, now=now)
    if q is not None:
        detail = q.get("reason") or "account disabled"
        return f"provider {slug!r} is quarantined ({detail})"
    return None
