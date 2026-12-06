"""Memos for ``profiles.list``'s per-profile fields, each keyed on the file(s) it derives from.

The Bots roster polls ``profiles.list`` every 5s PER CONNECTION, and two groups of fields on every
row are recomputed from disk each time even though nothing has changed:

- the **session fields** (``last_session`` / ``worker_session`` / ``canonical_session``) — a
  read-only ``state.db`` open plus a listing query plus the canonical-title lookup, per profile;
- the **ui_meta fields** (``ui_meta`` / ``ui_meta_revisions``) — a second parse of that profile's
  ``profile.yaml``, which the listing body already parsed once for description/display_name.

Both are pure functions of the files they read, so while those files have not moved there is
nothing to recompute: an idle fleet re-derived identical rows every five seconds for every bot.

Signatures carry each file's ``(mtime_ns, size)`` so a write landing inside one mtime tick still
invalidates; ``profile.yaml`` also carries its inode, because the atomic writers rename a temp file
into place. A profile missing the file a memo keys on is never cached — reading it costs nothing,
and one written later must be picked up.

Only DERIVED values live here. The raw readers keep their uncached contract: ``_read_profile_yaml``
is also used by the ui_meta CAS writer, which reads that document, mutates it and writes it back, and
a stale read there would overwrite a newer file.

This is a module of its own because ``methods_profiles``'s bodies are rebound onto ``server.py``'s
globals (``method_ctx.bind_module``), which COPIES module-level dicts rather than sharing them — a
cache declared there would be written to one copy and read from another.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Callable, Optional

from utils import mtime_is_racy

# Each keyed by resolved profile path. One entry per profile the roster has painted; a removed
# profile leaves one stale entry, so a memo is dropped whole once it grows past any plausible fleet.
_SESSION_CACHE: dict[str, tuple[tuple, dict]] = {}
_UI_META_CACHE: dict[str, tuple[tuple, dict]] = {}
# The canonical gateway's rows also depend on who reads them (its owner filter): keyed by
# (profile path, reader).
_READER_SESSION_CACHE: dict[tuple, tuple[tuple, dict]] = {}
_MAX_ENTRIES = 512



def _file_parts(path: Path, *, with_inode: bool = False) -> Optional[tuple]:
    try:
        stat = path.stat()
    except OSError:
        return None
    return (path.name, stat.st_mtime_ns, stat.st_size) + ((stat.st_ino,) if with_inode else ())


def _cached(cache: dict, key: Any, signature: Optional[tuple], compute: Callable[[], dict],
            copier: Callable[[dict], dict]) -> dict[str, Any]:
    """``compute()``'s fields, reused while *signature* holds. No signature means no cache."""
    if signature is None:
        return compute()
    hit = cache.get(key)
    if hit is not None and hit[0] == signature:
        return copier(hit[1])
    fields = compute()
    if len(cache) >= _MAX_ENTRIES:
        cache.clear()
    cache[key] = (signature, copier(fields))
    return fields


def store_signature(profile_path: str | Path) -> Optional[tuple]:
    """``(name, mtime_ns, size)`` per session-store file, or None when the profile has no store.

    The pair the change watcher already trusts for ``sessions.changed``. None too while a file's
    mtime is fresh enough that a same-tick, same-size WAL rewrite could still hide behind it.
    """
    store = Path(profile_path) / "state.db"
    real = Path(os.path.realpath(store)) if os.path.islink(store) else store  # SQLite keeps the WAL beside it
    parts = [p for p in map(_file_parts, (store, real.with_name(f"{real.name}-wal"))) if p is not None]
    # Our own read-only open creates an EMPTY -wal sidecar on a store that never had one; it
    # carries no frames, so it must not read as "the store moved" on the very next poll.
    parts = [p for p in parts if not (p[0].endswith("-wal") and p[2] == 0)]
    if any(mtime_is_racy(p[1]) for p in parts):
        return None
    return tuple(parts) or None


def profile_yaml_signature(profile_dir: str | Path) -> Optional[tuple]:
    """``(name, mtime_ns, size, inode)`` of the profile's ``profile.yaml``, or None when absent."""
    return _file_parts(Path(profile_dir) / "profile.yaml", with_inode=True)


def visible_store_signature(store: Any) -> Optional[tuple]:
    """Revision-keyed store signature via ``visible_list_revision`` + indexed newest non-archived
    session & max rowid (immune to ``mtime_is_racy`` on active WAL DBs, while observing cron and
    internal worker sessions too), or ``None`` when the store lacks the triggers."""
    try:
        inner = getattr(store, "_store", None)
        if inner is None:
            inner = getattr(getattr(store, "sessions", None), "_store", None) or store
        holder = inner.holder() if hasattr(inner, "holder") else inner
        if holder is None or (getattr(holder, "_conn", None) is not None and holder._conn.in_transaction):
            return None
        from persistence.sqlite.conversation._store.list_revision import visible_list_revision

        def _read_sig(conn):
            rev = visible_list_revision(conn)
            if rev is None:
                return None
            max_row = conn.execute("SELECT COALESCE(MAX(rowid), 0) FROM sessions").fetchone()
            freshest = conn.execute(
                "SELECT id, source, title, COALESCE(last_activity_at, started_at) AS la FROM sessions "
                "WHERE archived = 0 AND hidden = 0 "
                "ORDER BY COALESCE(last_activity_at, started_at) DESC, started_at DESC LIMIT 1"
            ).fetchone()
            fresh_stamp = (freshest[0], freshest[1], freshest[2], freshest[3]) if freshest is not None else None
            return (rev, int(max_row[0]) if max_row is not None else 0, fresh_stamp)

        sig_parts = holder._read_retrying_ioerr(_read_sig)
        if sig_parts is None:
            return None
        ident = getattr(holder, "_db_file_identity", None)
        if ident is None:
            path = getattr(holder, "db_path", None)
            if path is not None:
                st = Path(path).stat()
                ident = (st.st_dev, st.st_ino)
        if ident is None:
            return None
        return ("visible_rev", ident, *sig_parts)
    except Exception:
        return None


def cached_session_fields(profile_path: str | Path, compute: Callable[[], dict],
                          *, signature: Optional[tuple] = None) -> dict[str, Any]:
    """``compute()``'s fields, reused while the profile's session store has not moved."""
    sig = signature if signature is not None else store_signature(profile_path)
    return _cached(_SESSION_CACHE, str(profile_path), sig, compute, dict)


def cached_reader_session_fields(profile_path: str | Path, reader: tuple,
                                 compute: Callable[[], dict],
                                 *, signature: Optional[tuple] = None) -> dict[str, Any]:
    """``cached_session_fields`` for fields that also depend on *reader*, a hashable principal key."""
    sig = signature if signature is not None else store_signature(profile_path)
    return _cached(_READER_SESSION_CACHE, (str(profile_path), reader), sig,
                   compute, dict)


def cached_ui_meta_fields(profile_dir: str | Path, compute: Callable[[], dict]) -> dict[str, Any]:
    """``compute()``'s fields, reused while the profile's ``profile.yaml`` has not changed.

    Copied deeply: ``ui_meta`` is a nested mapping the caller hands to a client.
    """
    return _cached(_UI_META_CACHE, str(profile_dir), profile_yaml_signature(profile_dir),
                   compute, copy.deepcopy)


def invalidate(profile_path: str | Path | None = None) -> None:
    """Drop one profile's memos, or all of them. For tests and for a caller that knows better."""
    for cache in (_SESSION_CACHE, _UI_META_CACHE):
        if profile_path is None:
            cache.clear()
        else:
            cache.pop(str(profile_path), None)
    for key in [key for key in _READER_SESSION_CACHE if profile_path is None or key[0] == str(profile_path)]:
        _READER_SESSION_CACHE.pop(key, None)
