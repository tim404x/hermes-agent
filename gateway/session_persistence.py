"""SessionStore storage plumbing: per-profile storage interface handle resolution and the routing-index
load/save paths (state.db gateway_routing primary, sessions.json legacy mirror). Mixin split out of
``gateway/session.py``; bound onto ``SessionStore`` via the MRO."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import logging
import json
import threading
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional
from uuid import uuid4
from persistence.core.errors import DeclarativeDrift, PersistenceError, StoreContention
from persistence.core.io_guard import StorageIOUnderMemoryLock
from utils import atomic_json_write

if TYPE_CHECKING:
    from gateway.session import SessionEntry, SessionSource

# Log-record parity with the origin module.
logger = logging.getLogger("gateway.session")

# "Nothing pinned" sentinel: lets the resolvers tell "resolve from the active scope" from a deliberate
# ``store._db = x`` (a store handle the readers use as is, or None for the JSONL fallback).
_DB_UNPINNED = object()
_LAZY_LOCK_INIT = threading.Lock()

# Turn state a delegate route drops when it is handed back to its chat session (``_owner_route_entry``),
# and every field that hand-back rewrites.
OWNER_HAND_BACK_RESET: dict[str, Any] = dict(
    active_turn_token=None, active_turn_started_at=None, resume_pending=False, resume_reason=None,
    last_resume_marked_at=None, suspended=False)
_HAND_BACK_FIELDS = ("session_id", *OWNER_HAND_BACK_RESET)

# Minimum spacing between retries of a routing save that reached sessions.json but not state.db.
_ROUTING_DB_RETRY_INTERVAL_S = 5.0

# Self-documenting sentinel written first into sessions.json; "_" keys are skipped on load.
_SESSIONS_JSON_README = (
    "LEGACY MIRROR of the gateway routing index (the primary copy lives in the gateway_routing "
    "table in ~/.hermes/state.db). Maps messaging session keys (agent:main:<platform>:...) to "
    "active session IDs. This is NOT the session list. ALL sessions (CLI, TUI, and gateway) live "
    "in ~/.hermes/state.db and are shown by `hermes sessions list` and `/sessions`. Disable this "
    "file with `gateway.write_sessions_json: false` in config.yaml."
)


def authority_persistence(authority):
    """*authority*'s storage interface handle, the one it was built with."""
    return authority.persistence


def owner_rule():
    """The host data the store's owner rule reads (``OwnerRule``): this machine's owner subject, the dashboard
    sign-in providers whose stamps name that owner (a plugin-registered provider counts too), and every shipped
    messaging platform's label."""
    from gateway.owner_identity import _BUNDLED_LOGINS, host_owner_subject
    from hermes_cli.dashboard_auth.registry import list_session_providers
    from persistence.authority.vocabulary import OwnerRule
    return OwnerRule(host_subject=host_owner_subject(),
                     login_providers=_BUNDLED_LOGINS | {provider.name for provider in list_session_providers()},
                     messaging_labels=_messaging_labels())


@functools.lru_cache(maxsize=1)
def _messaging_labels():
    """Every platform Hermes ships: the enum and the bundled platform plugins. A runtime-registered catalog plugin
    (hermes-mobile's ``mobile``) is not in it: its rows are routed, which excludes them."""
    from gateway.config import Platform
    bundled, aliases = Platform._scan_bundled_plugin_platforms()
    return frozenset({platform.value for platform in Platform} | set(bundled) | set(aliases))


def _is_live_system_guard(exc: BaseException) -> bool:
    """Test-isolation guard: must stay a loud failure and is never cached."""
    return isinstance(exc, RuntimeError) and "live-system guard" in str(exc)


def _is_non_cacheable_guard(exc: BaseException) -> bool:
    """Test-isolation and memory-lock guards must stay loud failures and are never cached."""
    return _is_live_system_guard(exc) or isinstance(exc, StorageIOUnderMemoryLock)


def _fails_only_on_platform(data: dict) -> bool:
    """*data* names a platform ``Platform()`` cannot resolve yet and parses once that name is a known one."""
    from gateway.config import Platform
    from gateway.session import SessionEntry
    origin = data.get("origin")
    name = origin.get("platform") if isinstance(origin, dict) else None
    try:
        Platform(name)
        return False  # resolvable (or missing): the row is broken some other way
    except (ValueError, TypeError):
        pass
    try:
        SessionEntry.from_dict(_with_platform(data, "local"))
    except (ValueError, KeyError, TypeError):
        return False
    return True


def _with_platform(data: dict, name: str) -> dict:
    """*data* (a routing row) with its platform fields set to *name*."""
    return {**data, "platform": name, "origin": {**data["origin"], "platform": name}}


def _held_row_entry(data: dict):
    """A held row as a ``SessionEntry`` under a stand-in platform, for platform-independent checks."""
    from gateway.session import SessionEntry
    return SessionEntry.from_dict(_with_platform(data, "local"))


def _apply_to_held_row(data: dict, mutate) -> Optional[dict]:
    """Run a platform-independent whole-index verdict (turn-marker recovery or discard) on a held row now,
    through a stand-in platform, so it reaches the row on disk even if the process exits before the
    plugin registers. The new row, or None when *mutate* left it unchanged."""
    entry = _held_row_entry(data)
    if not mutate(entry):
        return None
    return _with_platform({**data, **entry.to_dict()}, data["origin"]["platform"])


@dataclass(frozen=True)
class _Mirror:
    digest: str
    owner: str | None
    entries: dict
    pending: dict
    allow_missing: bool


@dataclass
class _PrimaryLoad:
    ok: bool
    entries: dict[str, Any]
    unparsed: dict[str, Any]
    baseline: dict[str, Any]
    original: dict[str, str]
    repairs: dict[str, str]
    mirror_owner: str | None
    partial_rows: dict[str, str] | None = None


class _RoutingJournalError(RuntimeError):
    """A durable fallback cannot safely be replayed or replaced."""


def _read_mirror(directory, scope):
    try:
        raw = (directory / 'sessions.json').read_bytes()
    except FileNotFoundError:
        return None
    data = json.loads(raw.decode('utf-8-sig'))
    if not isinstance(data, dict):
        raise ValueError('expected a routing mirror object')
    journal = data.get('_routing_journal', {})
    if not isinstance(journal, dict):
        raise _RoutingJournalError('invalid routing journal')
    pending = journal.get('edits', {}) if journal.get('scope') == scope else {}
    if not isinstance(pending, dict) or not all(not key.startswith('_') and isinstance(pair, list) and len(pair) == 2
            and all(value is None or isinstance(value, str) for value in pair) for key, pair in pending.items()):
        raise _RoutingJournalError('invalid pending routing edits')
    return _Mirror(hashlib.sha256(raw).hexdigest(), data.get('_routing_db'),
                   {key: value for key, value in data.items() if not key.startswith('_') and isinstance(value, dict)},
                   pending, not journal.get('primary') or bool(data.get('_routing_db')))


def _mirror_projection(rows, backup):
    entries = {}
    for key, text in rows.items():
        try:
            entry = json.loads(text)
        except (ValueError, TypeError):
            entry = backup.get(key)
        if isinstance(entry, dict):
            entries[key] = entry
    return entries


class SessionPersistenceMixin:
    """SessionStore storage plumbing: storage interface handle resolution and routing-index load/save."""

    if TYPE_CHECKING:
        sessions_dir: Path
        _lock: Any
        _entries: dict[str, Any]
        _loaded: bool
        _routing_db_loaded: bool
        _routing_fallback_baseline: Optional[dict[str, Any]]
        _session_owner_hints: dict[str, Any]
        def _lazy(self, name: str, factory: Any) -> Any: ...

    def retire_runtime_sessions(self, session_ids):
        """Publish committed retirement; durable fences reject delayed saves."""
        with self._lock:
            targets = set(session_ids)
            # Only a load or reconciliation pass reading rows off-lock can bring a retired route
            # back; a read that starts after this call sees the committed delete.
            if not self._loaded or getattr(self, "_reconcile_in_progress", False):
                self._lazy("_retired_during_load", set).update(targets)
            self._drop_routes_locked(self._route_keys_for_sessions_locked(targets))
            for sid in targets:
                self._session_owner_hints.pop(sid, None)

    def _route_keys_for_sessions_locked(self, session_ids) -> list[str]:
        """Every key routing to one of *session_ids*, live or held (platform not registered yet), once
        each. Lock held."""
        held = getattr(self, "_unparsed_routes", None) or {}
        live = [key for key, entry in self._entries.items() if entry.session_id in session_ids]
        return list(dict.fromkeys(live + [key for key, data in held.items() if data["session_id"] in session_ids]))

    def _drop_routes_locked(self, keys) -> None:
        """Drop *keys* from the live index AND the held rows: a held copy left behind is written back by
        the next full save, so the route outlives its removal. Lock held."""
        held = getattr(self, "_unparsed_routes", None) or {}
        key_revs = getattr(self, "_key_revisions", None)
        fences = getattr(self, "_key_persistence_fences", None)
        drop_epoch = getattr(self, "_drop_route_epoch_locked", None)
        for key in keys:
            self._entries.pop(key, None)
            held.pop(key, None)
            if key_revs is not None:
                key_revs.pop(key, None)
            if fences is not None:
                fences.pop(key, None)
            if drop_epoch is not None:
                drop_epoch(key)

    def fence_retired_routes(self, session_ids, *, namespace, expiring=()) -> None:
        """Durably retire *session_ids* in the routing index's own database (fences + route
        drop in one transaction). A delete committed in another profile's store fences only that
        store; the shared index lives in the launch home, so its saves need the fence here too,
        keyed by the deleting profile's routing *namespace* (``retire_gateway_routes``).
        Raises when the routing store cannot take the fence: the delete must not report success."""
        store = self._routing_persistence
        if store is None:
            raise RuntimeError("routing store unavailable for deletion fence")
        store.routing.fence_retired_routes(session_ids, namespace=namespace, expiring=expiring)

    def strip_retired_mirror_routes(self, session_ids=None) -> None:
        """Prevent an existing mirror from replaying retired routes after their fences expire.
        With writes disabled, consume a legacy import in SQLite without modifying the backup."""
        store = self._routing_persistence
        sessions_file = self.sessions_dir / "sessions.json"
        if store is None or not sessions_file.exists():
            return
        targets = None if session_ids is None else set(session_ids)
        with self._lazy("_save_lock", threading.Lock):  # never interleaves with a full save's write
            if not getattr(self, '_write_sessions_json', True):
                mirror = _read_mirror(self.sessions_dir, self._routing_scope())
                if mirror:
                    self._reconcile_mirror(store.routing, {}, mirror)
                return
            with open(sessions_file, "r", encoding="utf-8-sig") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                return
            if '_routing_journal' in data:
                mirror = _read_mirror(self.sessions_dir, self._routing_scope())
                rows = store.routing.load_routing_entries(routing_scope=self._routing_scope(), fresh=True)
                self._reconcile_mirror(store.routing, rows, mirror)
                rows = store.routing.load_routing_entries(routing_scope=self._routing_scope(), fresh=True)
                _, owner = store.routing.save_routing_edits({}, set(), {}, routing_scope=self._routing_scope(), mirror=True)
                data = {'_routing_db': owner, **_mirror_projection(rows, mirror.entries)}
                self._pending_routing_edits = {}
                self._save_sessions_json(data)
                return
            kept = {}
            for key, entry in data.items():
                sid = entry.get("session_id") if isinstance(entry, dict) else None
                if (key.startswith("_") or not isinstance(sid, str) or (targets is not None and sid not in targets)
                        or not store.routing.route_retired(key, json.dumps({"session_id": sid}))):
                    kept[key] = entry
            if len(kept) < len(data):
                atomic_json_write(sessions_file, kept, mode=0o600)

    def _open_persistence_for_active_scope(self, home: Optional[Path] = None):
        """Storage interface handle for the active profile scope's store. ``home`` pins the profile;
        otherwise the scope follows the context-local HERMES_HOME (resolved per call so multiplexed
        profiles reach their own store). Handles are cached per profile folder; failed opens enter
        a bounded backoff during which callers get None and keep using the JSONL fallback.

        Resolving here rather than once in ``__init__`` is the whole fix for #88532: it lets the scoping
        that the multiplexed inbound path already performs actually reach session storage.
        """
        from hermes_constants import get_hermes_home
        from persistence_assembly import open_persistence, profile_scope

        scope = profile_scope(home=Path(home) if home is not None else Path(get_hermes_home()))

        def _open():
            try:
                return open_persistence(scope, eager=True)
            except Exception as e:
                if not _is_non_cacheable_guard(e):
                    print(f"[gateway] Warning: SQLite session store unavailable, falling back to JSONL: {e}")
                raise

        return self._db_handle_cache.get(scope.profile_dir, _open, non_cacheable=_is_non_cacheable_guard)

    def _pinned_db(self):
        """Return the explicitly pinned DB (``store._db = x``), else ``_DB_UNPINNED``."""
        return getattr(self, "_db_pinned", _DB_UNPINNED)

    @property
    def _db(self):
        """The store pinned with ``store._db = x``, else None. A pin holds for every later read (tests install
        one, or disable storage with ``store._db = None``): the readers use a pinned store handle as is, and any
        other pin gives them no handle; unpinned it is None, and readers resolve the scope's handle per call so a
        multiplexed profile's writes reach its own store."""
        pinned = self._pinned_db()
        return None if pinned is _DB_UNPINNED else pinned

    @_db.setter
    def _db(self, value) -> None:
        self._db_pinned = value

    def _scoped_persistence(self):
        """The storage interface handle for the active scope: a pinned store's own, else the cached handle on
        the scope's ``state.db`` (None while its open fails)."""
        pinned = self._pinned_db()
        if pinned is not _DB_UNPINNED:
            return self._persistence_beside(pinned)
        return self._open_persistence_for_active_scope()

    @property
    def _routing_persistence(self):
        """The storage interface handle on the one store that owns the routing index, whatever scope is
        active. ``_entries`` is one flat dict holding every profile's keys, so it must persist to ONE file
        (``_routing_home``), not whichever profile is scoped — otherwise a mid-turn rewrite and the unscoped
        startup load see different copies and crash markers under a secondary profile go unrecovered. A
        pinned store still wins; bare test instances lacking the handle cache report none.

        Resolving it from the active scope made that file whichever profile happened to be scoped at the
        time: a whole-index rewrite during one profile's turn copied every other profile's routing rows into
        that profile's store, and startup — which runs unscoped — then loaded a different copy than the one
        the last writer produced. See #66887.
        """
        pinned = self._pinned_db()
        if pinned is not _DB_UNPINNED:
            return self._persistence_beside(pinned)
        home = getattr(self, "_routing_home", None)
        try:
            if home is None:
                return self._open_persistence_for_active_scope()
            return self._open_persistence_for_active_scope(home=home)
        except StorageIOUnderMemoryLock:
            raise
        except (AttributeError, RuntimeError):  # a bare instance without the cache, or the live-system guard
            return None

    def _named_profile_for_key(self, session_key: Optional[str]) -> Optional[str]:
        """The non-default profile that owns *session_key*, or None (ambient store is authoritative:
        multiplexing off, or legacy ``agent:main``). Deliberately does NOT cover "that profile has
        no directory" — ownership and resolvability are separate questions for ``_persistence_for_key``."""
        if not getattr(self.config, "multiplex_profiles", False):
            return None
        profile = self._profile_from_session_key(session_key)
        return None if not profile or profile == "default" else profile

    def _profile_home_for_key(self, session_key: Optional[str]) -> Optional[Path]:
        """HERMES_HOME of the profile owning *session_key*, or None (no named owner or
        unresolvable)."""
        profile = self._named_profile_for_key(session_key)
        if profile is None:
            return None
        cache = self._profile_home_cache
        if profile in cache:
            return cache[profile]
        home: Optional[Path] = None
        try:
            from hermes_cli.profiles import get_profile_dir, profile_exists
            if profile_exists(profile):
                home = Path(get_profile_dir(profile))
        except Exception as exc:
            logger.debug("Could not resolve profile home for %r: %s", session_key, exc)
            home = None
        # Only hits are memoized: a profile directory can be provisioned *after* startup (enrollment
        # bridge), and a cached miss would pin that profile's rows to the ambient store for life.
        if home is not None:
            cache[profile] = home
        return home

    def _persistence_for_key(self, session_key: Optional[str]):
        """The storage interface handle on the store holding *session_key*'s rows, whatever scope is
        active (the owning profile is encoded in the key). The active scope follows the ambient
        HERMES_HOME that only the inbound message path installs; unscoped background work (expiry
        watcher) would otherwise write profile rows into the ROOT store until the stale-route self-heal
        drops a live conversation.

        Background work runs unscoped while operating on every profile's keys out of the single process-wide
        ``_entries`` dict — ``_session_housekeeping_watcher`` is the clearest case — so it reads and writes the
        ROOT store for rows that actually live under ``profiles/<name>/state.db``. The two writers then
        drift apart on the same logical session until the routing index disagrees with the row and the
        #54878 self-heal drops a live conversation (#66887).
        """
        pinned = self._pinned_db()
        if pinned is not _DB_UNPINNED:
            return self._persistence_beside(pinned)
        profile = self._named_profile_for_key(session_key)
        if profile is None:
            # Default-profile (``agent:main``) rows belong to the launch home, not to whichever
            # profile's scope happens to be active: a scoped drain tick or cron mirror touching a
            # default chat used to write its rows into the secondary's store (#102157's picture).
            routing_home = getattr(self, "_routing_home", None)
            if routing_home is None or not getattr(self.config, "multiplex_profiles", False):
                return self._open_persistence_for_active_scope()
            try:
                return self._open_persistence_for_active_scope(home=routing_home)
            except StorageIOUnderMemoryLock:
                raise
            except (AttributeError, RuntimeError):
                return None
        home = self._profile_home_for_key(session_key)
        if home is None:
            # Falling back to the ambient store would split ONE session identity across two
            # physical stores — fail closed; callers already handle a missing store.
            logger.warning(
                "gateway.session: profile %r has no resolvable home (key %r); refusing to fall "
                "back to the ambient store", profile, session_key)
            return None
        try:
            return self._open_persistence_for_active_scope(home=home)
        except StorageIOUnderMemoryLock:
            raise
        except (AttributeError, RuntimeError):
            return None  # degrades to the JSONL fallback, as a failed open does

    def _owner_key_lookup_for_session_id(self, session_id: Optional[str]) -> tuple[Optional[str], bool]:
        """Return ``(owner_key, lookup_ok)`` for *session_id*.

        ``lookup_ok=False`` indicates the cold-tier reverse lookup failed (storage error / unavailable
        routing DB) so callers like ``_persistence_for_session_id`` fail closed instead of falling back
        to the launch root store for a demoted secondary-profile session.
        """
        if not session_id:
            return None, True
        try:
            for entry in list(self._entries.values()):
                if entry.session_id == session_id:
                    return entry.session_key, True
        except Exception:
            pass  # bare stores / foreign entry objects in suites
        hint = (getattr(self, "_session_owner_hints", None) or {}).get(session_id)
        if hint is not None:
            return hint, True
        cold_lookup = getattr(self, "_cold_owner_key_lookup", None)
        if callable(cold_lookup):
            res: Any = cold_lookup(session_id)
            return (res[0], bool(res[1]))
        return None, True

    def _owner_key_for_session_id(self, session_id: Optional[str]) -> Optional[str]:
        """The routing key that owns *session_id*, or None. The published index is authoritative;
        ``_session_owner_hints`` covers the window where ownership is proven but routing not yet
        published, and cold-scope lookup covers demoted local routes. Deliberately lock-free:
        several callers already hold ``_lock``."""
        key, _ok = self._owner_key_lookup_for_session_id(session_id)
        return key

    def _persistence_for_session_id(self, session_id: Optional[str]):
        """The storage interface handle on the store holding *session_id*'s row (owner from the index or a
        pre-published hint; unknown ids fall back to the ambient store; failed cold lookup defers)."""
        if not session_id:
            return self._scoped_persistence()
        owner_key, ok = self._owner_key_lookup_for_session_id(session_id)
        if not ok:
            return None
        return self._persistence_for_key(owner_key)

    @property
    def persistence(self):
        """The storage interface handle for the active profile scope, one per profile, opened on first
        use and closed by ``close_all_db_handles``; None while ``_db`` is pinned or while the handle cannot open
        (the cache's backoff decides when the next read tries again)."""
        if self._pinned_db() is not _DB_UNPINNED:
            return None
        return self._open_persistence_for_active_scope()

    def _persistence_beside(self, db):
        """The storage interface handle of *db* (a pinned store): *db* itself when it is one, else None."""
        from persistence_assembly import Persistence
        return db if isinstance(db, Persistence) else None

    def close_all_db_handles(self) -> None:
        """Close every storage interface handle this store opened (one per profile). Closing only the active scope's
        would strand secondary profiles' stores with their WAL lock held ('database is locked' on restart). A pinned
        store is the pinner's."""

        def _close(handle) -> None:
            try:
                handle.close()
            except StorageIOUnderMemoryLock:
                raise
            except Exception as exc:
                logger.debug("Storage handle close error during handle sweep: %s", exc)

        self._db_handle_cache.close_all(_close)

    def _get_lock_attr(self, name: str) -> threading.Lock:
        """Return ``self.<name>``, initializing it race-free even on bare ``object.__new__`` stores."""
        lock = getattr(self, name, None)
        if lock is not None:
            return lock
        with _LAZY_LOCK_INIT:
            lock = getattr(self, name, None)
            if lock is None:
                lock = threading.Lock()
                setattr(self, name, lock)
            return lock

    def _without_lock(self):
        """Release ``self._lock`` around storage I/O when this thread holds it."""
        lock = getattr(self, "_lock", None)
        release = getattr(lock, "temporarily_released", None)
        return release() if callable(release) else contextlib.nullcontext()

    def _ensure_loaded(self) -> None:
        """Load sessions index from disk if not already loaded (storage I/O outside ``_lock``)."""
        with self._lock:
            if self._loaded and getattr(self, '_routing_db_loaded', None) is not False:
                self._promote_held_routes_locked()
                if not self._routing_db_retry_due():
                    return
            needs_initial = not self._loaded
            needs_reconcile = self._loaded and getattr(self, '_routing_db_loaded', None) is False
        if needs_initial:
            self._load_initial_unlocked()
        elif needs_reconcile:
            owes_save = self._reconcile_recovered_routing()
            if owes_save:
                self._retry_routing_db_sync_unlocked()
        else:
            with self._get_lock_attr("_load_lock"):
                if self._routing_db_retry_due():
                    self._retry_routing_db_sync_unlocked()
        with self._lock:
            self._promote_held_routes_locked()

    def _retry_routing_db_sync_unlocked(self) -> None:
        """Write the index to state.db again after a save that reached only sessions.json (a failed
        replace or fence write-back, or a reconciled /stop)."""
        if self._routing_persistence is None:
            return
        with self._lock:
            data, generation = self._snapshot_routing_locked(reconcile=False)
        try:
            saved = self._persist_routing_data(data, generation)
        except StorageIOUnderMemoryLock:
            raise
        except Exception as exc:
            saved = False
            logger.warning("gateway.session: routing retry to state.db failed: %s", exc, exc_info=True)
        if not saved:
            with self._get_lock_attr("_save_lock"):
                self._mark_routing_db_sync(failed=True)

    def _reopen_handed_back_owners_unlocked(self, reopens, handed_back, delegate_entries) -> bool:
        """Reopen each owner row a cold load handed a delegate route back to (*reopens*: key, owner),
        off ``_lock``. A failed reopen puts the route back on its delegate child, as state.db has it, so
        the next message retries the hand-back instead of forking a new chat. True when one failed."""
        failed = []
        for key, owner in reopens:
            store = self._persistence_for_key(key)
            try:
                if store is not None:
                    store.sessions.reopen(owner)
            except StorageIOUnderMemoryLock:
                raise
            except Exception as exc:
                logger.warning("gateway.session: could not reopen %s to hand route %r back; keeping its "
                               "delegate route for a retry: %s", owner, key, exc, exc_info=True)
                failed.append(key)
        if not reopens:
            return False
        with self._lock:
            for key in failed:
                published, handed = handed_back[key]
                if self._entries.get(key) is not published:
                    continue
                # Undo only the hand-back on the published entry: a setting changed on it while the
                # reopen ran (model, /yolo, a /stop) is newer than either copy and stays.
                for field, value in handed.items():
                    if getattr(published, field) == value:
                        setattr(published, field, getattr(delegate_entries[key], field))
            pending = self._lazy("_rows_pending", set)
            for _, owner in reopens:
                pending.discard(owner)
        return bool(failed)

    def _entry_locked(self, session_key: str) -> Optional[SessionEntry]:
        """Load the index and return the entry for *session_key*. Lock held."""
        self._ensure_loaded_locked()
        return self._entries.get(session_key)

    def _routing_scope(self) -> str:
        """Namespace for this store's gateway_routing rows: the resolved sessions_dir, so stores
        with different dirs never share entries."""
        try:
            return str(Path(self.sessions_dir).resolve())
        except Exception:
            return str(self.sessions_dir)

    @staticmethod
    def _chat_labels_meta_key(platform, scope_id, chat_id) -> str:
        return f"gateway_chat_labels:{getattr(platform, 'value', platform)}:{scope_id or ''}:{chat_id}"

    def record_chat_labels(self, source: SessionSource) -> bool:
        """Persist *source*'s ``chat_name`` / ``chat_topic`` as the chat's current labels, at the
        moment they are observed; True once written. A session origin cannot answer "what is this
        chat called now": it is written when its session is created, which can be after a newer
        observation (a delayed first turn), and a reset inherits it under a fresh ``created_at``.

        False when there is no database handle right now (open failed, backoff, JSONL fallback):
        nothing was written, so the caller must not treat these labels as recorded."""
        store = self._routing_persistence
        if store is None:
            return False
        store.state_meta.set(self._chat_labels_meta_key(source.platform, source.scope_id, source.chat_id),
                             json.dumps([source.chat_name, source.chat_topic]))
        return True

    def chat_labels(self, platform, scope_id, chat_id) -> Optional[tuple]:
        """The ``(chat_name, chat_topic)`` last recorded for a chat, or None when none was. Raises
        when the store cannot be read, including when there is no database handle right now:
        "unreadable now" is not "never labelled"."""
        store = self._routing_persistence
        if store is None:
            raise LookupError("session database unavailable")
        raw = store.state_meta.get(self._chat_labels_meta_key(platform, scope_id, chat_id))
        if not raw:
            return None
        chat_name, chat_topic = json.loads(raw)
        return chat_name, chat_topic

    def _load_routing_rows_into(self, entries: dict[str, Any], held: dict[str, Any]) -> bool:
        """Load state.db routing entries into *entries*/*held*; False when unavailable or failed."""
        store = self._routing_persistence
        if store is None:
            return False
        try:
            for key, entry_json in store.routing.load_routing_entries(routing_scope=self._routing_scope()).items():
                entry = self._routing_entry_from_json(key, entry_json)
                if entry is not None:
                    entries[key] = entry
                else:
                    self._keep_unparsed_route(key, entry_json, held=held)
            return True
        except StorageIOUnderMemoryLock:
            raise
        except Exception as e:
            logger.warning("gateway.session: state.db routing load failed: %s", e, exc_info=True)
            return False

    def _parse_routing_rows(self, rows: dict[str, str]) -> tuple[dict[str, Any], dict[str, Any]]:
        """Parse routing JSON rows into ``(entries, unparsed)`` without mutating ``self``."""
        entries: dict[str, Any] = {}
        unparsed: dict[str, Any] = {}
        for key, text in rows.items():
            entry = self._routing_entry_from_json(key, text)
            if entry is not None:
                entries[key] = entry
            else:
                with contextlib.suppress(ValueError):
                    data = json.loads(text)
                    if isinstance(data, dict) and data.get("session_id") and _fails_only_on_platform(data):
                        unparsed[key] = data
        return entries, unparsed

    def _install_routing_rows(self, rows):
        entries, unparsed = self._parse_routing_rows(rows)
        self._entries.clear()
        self._entries.update(entries)
        self._unparsed_routes = unparsed

    def _load_routing_rows_locked(self) -> bool:
        """Load state.db routing entries into ``_entries``; False when there is no loader or the
        load failed (warned). Lock held."""
        return self._load_routing_rows_into(self._entries, self._lazy("_unparsed_routes", dict))

    def _keep_unparsed_route(self, key: str, entry_json: str, *, held: Optional[dict[str, Any]] = None) -> None:
        """Hold a row that fails to parse ONLY because its platform's plugin is not registered (installed
        after boot, a secondary profile's, not installed yet), so the next full save writes it back instead
        of deleting it and a later start that has the plugin loads it. A row broken any other way is not
        held: it stays skipped and a valid sessions.json copy can still replace it."""
        with contextlib.suppress(ValueError):
            data = json.loads(entry_json)
            if isinstance(data, dict) and data.get("session_id") and _fails_only_on_platform(data):
                target = held if held is not None else self._lazy("_unparsed_routes", dict)
                target[key] = data

    def _promote_held_routes_locked(self) -> None:
        """Move a held row into the live index once its platform resolves (a multiplexed profile's plugin
        registers after the index loaded), so its own state (/stop's ``suspended``, ``resume_pending``) applies
        on the next lookup instead of a recovered entry replacing it; drop a held copy whose key the live
        index already owns, so a later prune or delete of that entry cannot restore it. A promoted row already
        carries every whole-index verdict given while it was held (``_update_all_entries_locked``). Lock held."""
        from gateway.config import Platform
        held = getattr(self, "_unparsed_routes", None) or {}
        for key, data in list(held.items()):
            if key not in self._entries:
                if data["origin"].get("platform") not in Platform._value2member_map_:
                    continue  # still unregistered: no registry lookup per call
                entry = self._routing_entry_from_json(key, json.dumps(data))
                if entry is None:
                    continue
                self._entries[key] = entry
            del held[key]

    @staticmethod
    def _routing_entry_from_json(key: str, entry_json: str) -> Optional[SessionEntry]:
        """Parse one gateway_routing row; None (with a warning) when invalid."""
        from gateway.session import SessionEntry
        try:
            entry_data = json.loads(entry_json)
            if isinstance(entry_data, dict):
                return SessionEntry.from_dict(entry_data)
        except (ValueError, KeyError, TypeError) as e:
            logger.warning("Skipping invalid routing entry %r: %s", key, e)
        return None

    def _evaluate_stale_entries(
        self, snapshot: list[tuple[str, Any, str, int]],
        *, defer_reopens: Optional[list[tuple[str, str]]] = None,
    ):
        """Check ended sessions in state.db outside ``_lock``; returns ``(stale_map, recovered_map)``."""
        stale_candidates: dict[str, tuple[Any, str, int]] = {}
        recovered_candidates: dict[str, tuple[Any, str, int, Any]] = {}
        try:
            for key, entry, observed_sid, observed_epoch in snapshot:
                # Ask the store that owns the key, not the ambient handle, or a live
                # secondary-profile session gets pruned on the root copy.
                store = self._persistence_for_key(key)
                if store is None:
                    continue
                row = store.sessions.get(observed_sid)
                if row is None or row.end_reason is None:
                    continue
                verdict = self._stale_entry_verdict(key, entry, row, defer_reopens=defer_reopens)
                if verdict == "prune":
                    stale_candidates[key] = (entry, observed_sid, observed_epoch)
                elif verdict is not None:
                    recovered_candidates[key] = (entry, observed_sid, observed_epoch, verdict)
        except StorageIOUnderMemoryLock:
            raise
        except Exception as exc:
            logger.warning("gateway.session: stale-entry pruning skipped due to DB error: %s", exc)
            return {}, {}
        return stale_candidates, recovered_candidates

    def _load_initial_unlocked(self) -> None:
        """Initial load + stale-session prune with ``_lock`` held only for pure-RAM commits.

        Lock order: ``_load_lock`` -> ``_save_lock`` (for I/O, never holding ``_lock``), and
        non-blocking ``_save_lock`` acquisition inside ``_lock`` for the microsecond publication
        commit so ``_lock`` never blocks behind SQLite writes. Any post-prune persistence runs
        strictly AFTER releasing ``_load_lock`` to avoid self-deadlock on fallback recovery.
        """
        needs_prune_save = False
        prune_save_data: Optional[dict[str, Any]] = None
        prune_save_gen = 0
        reopens_to_run: list[tuple[str, str]] = []
        handed_back: dict[str, tuple[Any, dict[str, Any]]] = {}
        pre_prune_entries: dict[str, Any] = {}
        save_lock = self._get_lock_attr('_save_lock')
        with self._get_lock_attr('_load_lock'):
            while True:
                with self._lock:
                    if self._loaded:
                        return
                    pre_entries = dict(self._entries)
                    pre_snapshot = {k: e.to_dict() for k, e in pre_entries.items()}
                    pre_epochs = dict(getattr(self, "_route_epochs", None) or {})
                self.sessions_dir.mkdir(parents=True, exist_ok=True)
                with save_lock:
                    persisted_before = getattr(self, '_persisted_routing_generation', 0)
                    mirror = self._startup_mirror()
                    fetched = self._fetch_primary(mirror)
                    if fetched.ok:
                        entries, unparsed = fetched.entries, fetched.unparsed
                        baseline = fetched.baseline
                        original = fetched.original
                        repairs = fetched.repairs
                        mirror_owner = fetched.mirror_owner
                        pending: dict[str, Any] = {}
                        db_loaded = True
                    else:
                        fallback_rows: dict[str, str] = {}
                        if mirror is not None:
                            fallback_rows.update({key: json.dumps(value) for key, value in mirror.entries.items()})
                        if fetched.partial_rows is not None:
                            fallback_rows.update(fetched.partial_rows)
                        entries, unparsed = self._parse_routing_rows(fallback_rows)
                        if mirror is None and fetched.partial_rows is None and pre_entries:
                            self._heal_missing_origins(pre_entries.values())
                            baseline = {**deepcopy(unparsed), **{k: e.to_dict() for k, e in pre_entries.items()}}
                        else:
                            self._heal_missing_origins(entries.values())
                            baseline = {**deepcopy(unparsed), **{k: e.to_dict() for k, e in entries.items()}}
                        original = {}
                        repairs = {}
                        mirror_owner = mirror.owner if mirror is not None else getattr(self, '_mirror_owner', None)
                        pending = mirror.pending if mirror is not None else getattr(self, '_pending_routing_edits', {})
                        db_loaded = False

                # Evaluate startup stale-session pruning BEFORE publishing self._loaded = True
                # so concurrent readers never observe unpruned ended routes.
                candidate_entries = dict(entries)
                for key, entry in pre_entries.items():
                    if key not in unparsed:
                        candidate_entries.setdefault(key, entry)
                prune_snap = [
                    (key, entry, entry.session_id, pre_epochs.get(key, 0))
                    for key, entry in candidate_entries.items()
                ]
                deferred_reopens: list[tuple[str, str]] = []
                if '_prune_stale_entries_dict' in getattr(self, '__dict__', ()):
                    mut_entries = dict(candidate_entries)
                    mut_held = dict(unparsed)
                    p_stale, _p_rec = self._prune_stale_entries_dict(
                        mut_entries, mut_held, defer_reopens=deferred_reopens)
                    stale_candidates = {
                        k: (candidate_entries[k], candidate_entries[k].session_id, pre_epochs.get(k, 0))
                        for k in p_stale if k in candidate_entries
                    }
                    recovered_candidates = {
                        k: (candidate_entries[k], candidate_entries[k].session_id, pre_epochs.get(k, 0), v)
                        for k, v in mut_entries.items()
                        if k in candidate_entries and v is not candidate_entries[k]
                    }
                else:
                    stale_candidates, recovered_candidates = (
                        self._evaluate_stale_entries(prune_snap, defer_reopens=deferred_reopens) if prune_snap else ({}, {})
                    )

                wait_for_save = False
                with self._lock:
                    if self._loaded:
                        return
                    if not save_lock.acquire(blocking=False):
                        wait_for_save = True
                    else:
                        try:
                            if getattr(self, '_persisted_routing_generation', 0) != persisted_before:
                                continue
                            retired_ids = getattr(self, "_retired_during_load", None) or set()
                            current_entries = dict(self._entries)
                            current_epochs = getattr(self, "_route_epochs", None) or {}
                            # Classify pre-load RAM entries vs concurrent mutations during fetch:
                            # - Concurrent additions/modifications win over fetched rows.
                            # - Concurrent deletions of pre-existing keys are not resurrected.
                            # - Unchanged pre-existing keys survive if absent from fetched rows.
                            mutated_live: dict[str, Any] = {}
                            unchanged_live: dict[str, Any] = {}
                            for key, entry in current_entries.items():
                                if key not in pre_snapshot or entry.to_dict() != pre_snapshot[key]:
                                    mutated_live[key] = entry
                                else:
                                    unchanged_live[key] = entry
                            self._entries.clear()
                            for key, entry in entries.items():
                                if entry.session_id not in retired_ids:
                                    self._entries[key] = entry
                            self._unparsed_routes = {
                                key: val for key, val in unparsed.items()
                                if val.get("session_id") not in retired_ids
                            }
                            self._lazy('_entry_snapshots', dict).clear()
                            for key, entry in unchanged_live.items():
                                if key not in self._unparsed_routes:
                                    self._entries.setdefault(key, entry)
                            for key, entry in mutated_live.items():
                                self._unparsed_routes.pop(key, None)
                                self._entries[key] = entry

                            stale_keys: list[str] = []
                            recovered_keys = 0
                            pre_prune_entries = dict(self._entries)
                            for key, (observed, observed_sid, observed_epoch) in stale_candidates.items():
                                if key in mutated_live:
                                    continue
                                current = self._entries.get(key)
                                if (current is observed and current.session_id == observed_sid
                                        and current_epochs.get(key, 0) == observed_epoch):
                                    stale_keys.append(key)
                            for key, (observed, observed_sid, observed_epoch, verdict) in recovered_candidates.items():
                                if key in mutated_live:
                                    continue
                                current = self._entries.get(key)
                                if (current is observed and current.session_id == observed_sid
                                        and current_epochs.get(key, 0) == observed_epoch):
                                    self._entries[key] = verdict
                                    recovered_keys += 1
                            if stale_keys:
                                self._drop_routes_locked(stale_keys)
                            needs_prune_save = bool(stale_keys or recovered_keys)

                            reopens_to_run = [
                                (k, owner) for k, owner in deferred_reopens
                                if owner not in retired_ids
                                and k in recovered_candidates
                                and self._entries.get(k) is recovered_candidates[k][3]
                            ]
                            if reopens_to_run:
                                self._lazy("_rows_pending", set).update(owner for _, owner in reopens_to_run)
                                handed_back = {
                                    k: (self._entries[k], {f: getattr(self._entries[k], f) for f in _HAND_BACK_FIELDS})
                                    for k, _ in reopens_to_run
                                }
                            if retired_ids:
                                retired_ids.clear()

                            self._routing_baseline = baseline
                            if db_loaded:
                                self._routing_fallback_baseline = None
                                self._routing_original = original
                                if repairs:
                                    self._lazy('_routing_repairs', dict).update(repairs)
                                self._mirror_owner = mirror_owner
                                self._pending_routing_edits = pending
                                pre_load_gen = getattr(self, '_last_unreconciled_generation', 0)
                                if pre_load_gen > getattr(self, '_persisted_routing_generation', 0):
                                    self._recovered_fallback = (pre_load_gen, {})
                            else:
                                self._routing_fallback_baseline = deepcopy(baseline)
                                if mirror is not None:
                                    self._pending_routing_edits = pending
                                    self._mirror_owner = mirror_owner
                            self._routing_db_loaded = db_loaded
                            self._loaded = True
                            if needs_prune_save:
                                prune_save_data = self._routing_data_locked()
                                prune_save_gen = self._next_full_snapshot_generation_locked()
                            break
                        finally:
                            save_lock.release()
                if wait_for_save:
                    # Wait for the competing writer outside _lock, then retry cleanly.
                    with save_lock:
                        pass
        if reopens_to_run:
            if self._reopen_handed_back_owners_unlocked(reopens_to_run, handed_back, pre_prune_entries) and needs_prune_save:
                with self._lock:
                    prune_save_data = self._routing_data_locked()
                    prune_save_gen = self._next_full_snapshot_generation_locked()
        if needs_prune_save:
            if '_save' in getattr(self, '__dict__', ()):
                self._save()
            elif prune_save_data is not None:
                self._persist_routing_data(prune_save_data, prune_save_gen)

    def _ensure_loaded_locked(self) -> None:
        """Load primary routes and transactionally consume any legacy import or fallback edits.

        Releases ``_lock`` around storage I/O so SQLite never runs under the in-memory lock.
        """
        if self._loaded:
            owes_save = False
            if getattr(self, '_routing_db_loaded', None) is False:
                with self._without_lock():
                    owes_save = self._reconcile_recovered_routing()
            self._promote_held_routes_locked()
            # A failed write leaves ``_routing_db_sync_pending`` set for a later call to retry.
            if owes_save:
                self._save()
            elif self._routing_db_retry_due() and self._routing_persistence is not None:
                try:
                    self._save()
                except StorageIOUnderMemoryLock:
                    raise
                except Exception as exc:
                    logger.warning("gateway.session: routing retry to state.db failed: %s", exc, exc_info=True)
            return
        with self._without_lock():
            self._load_initial_unlocked()
        self._promote_held_routes_locked()

    def _heal_missing_origins(self, entries) -> None:
        for entry in entries:
            if entry.origin is None:
                entry.origin = self._stored_origin(entry)

    def _stored_origin(self, entry: SessionEntry) -> Optional[SessionSource]:
        """*entry*'s messaging source rebuilt from its conversation row, if it still routes to the
        entry's key. A routing entry persisted without an origin (#146696) otherwise leaves restart
        resume, route recovery and wakes nothing to route by until the chat speaks again. Local and
        API routes are left alone: their receipts, not the row, name their owner."""
        import sqlite3

        from gateway.session_route_recovery import _messaging_platform, _row_source
        from persistence.core.errors import STORE_FAILURES
        store = self._persistence_for_key(entry.session_key)
        try:
            row = store.sessions.get(entry.session_id) if store is not None else None
        except (sqlite3.Error, *STORE_FAILURES):
            return None
        platform = row and _messaging_platform(entry.platform.value if entry.platform else row.source)
        source = _row_source(row, platform, self._named_profile_for_key(entry.session_key)) if platform else None
        if source is None or source.platform != platform:
            return None
        return source if self._generate_session_key(source) == entry.session_key else None

    def _import_legacy_sessions_json_into(
        self, entries: dict[str, Any], held: dict[str, Any], db_had_entries: bool,
    ) -> int:
        """Legacy import: sessions.json fills only keys *entries*/*held* lack. Returns how many
        mirror entries it skipped as retired routes."""
        from gateway.session import SessionEntry
        sessions_file = self.sessions_dir / "sessions.json"
        retired = 0
        if not sessions_file.exists():
            return retired
        try:
            with open(sessions_file, "r", encoding="utf-8-sig") as f:
                data = json.load(f)
            imported = 0
            for key, entry_data in data.items():
                # "_"-prefixed keys are sentinels (e.g. "_README"), not entries.
                # A held unparsed DB row is the newer copy too (state.db first).
                if key.startswith("_") or key in entries or key in held:
                    continue
                if not isinstance(entry_data, dict):  # corrupt file must not abort the whole load
                    logger.warning(
                        "Skipping invalid session entry %r: expected dict, got %s", key,
                        type(entry_data).__name__)
                    continue
                try:
                    store = self._routing_persistence
                    if store is not None and store.routing.route_retired(key, json.dumps(
                            {'session_id': entry_data['session_id']})):
                        retired += 1
                        continue
                    entries[key] = SessionEntry.from_dict(entry_data)
                    imported += 1
                except (ValueError, KeyError, TypeError) as e:
                    logger.warning("Skipping invalid session entry %r: %s", key, e)
                    self._keep_unparsed_route(key, json.dumps(entry_data), held=held)
            if imported and db_had_entries:
                logger.info(
                    "gateway.session: imported %d legacy sessions.json entr%s missing from "
                    "state.db routing table", imported, "y" if imported == 1 else "ies")
        except Exception as e:
            logger.warning("gateway.session: failed to load legacy sessions.json: %s", e, exc_info=True)
        return retired

    def _startup_mirror(self):
        try:
            return _read_mirror(self.sessions_dir, self._routing_scope())
        except (ValueError, OSError) as exc:
            if isinstance(exc, OSError) and getattr(self, '_write_sessions_json', True):
                raise
            logger.warning('gateway.session: cannot read sessions.json: %s', exc)
            return None

    def _reconcile_mirror(self, routing, rows, mirror):
        missing = {}
        for key in mirror.entries.keys() - rows.keys() if mirror.allow_missing else ():
            data = mirror.entries[key]
            text = json.dumps(data)
            if self._routing_entry_from_json(key, text) is not None or _fails_only_on_platform(data):
                missing[key] = text
        resolved = routing.reconcile_routing_mirror(missing, mirror.pending, digest=mirror.digest,
                                                    owner=mirror.owner, routing_scope=self._routing_scope())
        return any(value is None for value in resolved.values())

    @staticmethod
    def _load_routing_entries_compat(routing, scope: str) -> dict[str, str]:
        try:
            return routing.load_routing_entries(routing_scope=scope, fresh=True)
        except TypeError:
            return routing.load_routing_entries(routing_scope=scope)

    def _fetch_primary(self, mirror) -> _PrimaryLoad:
        """Read authoritative routing rows and reconcile *mirror* without holding ``_lock``."""
        if '_load_routing_rows_into' in getattr(self, '__dict__', ()):
            entries: dict[str, Any] = {}
            unparsed: dict[str, Any] = {}
            ok = self._load_routing_rows_into(entries, unparsed)
            if not ok:
                return _PrimaryLoad(False, {}, {}, {}, {}, {}, mirror.owner if mirror else None)
            if mirror is not None and mirror.allow_missing:
                for key, data in mirror.entries.items():
                    if key in entries or key in unparsed:
                        continue
                    text = json.dumps(data)
                    entry = self._routing_entry_from_json(key, text)
                    if entry is not None:
                        entries[key] = entry
                    elif _fails_only_on_platform(data):
                        self._keep_unparsed_route(key, text, held=unparsed)
            self._heal_missing_origins(entries.values())
            baseline = {**deepcopy(unparsed), **{k: e.to_dict() for k, e in entries.items()}}
            return _PrimaryLoad(True, entries, unparsed, baseline, {}, {}, mirror.owner if mirror else None)
        store = self._routing_persistence
        if store is None:
            return _PrimaryLoad(False, {}, {}, {}, {}, {}, mirror.owner if mirror else None)
        scope = self._routing_scope()
        try:
            rows = self._load_routing_entries_compat(store.routing, scope)
        except (StoreContention, DeclarativeDrift, StorageIOUnderMemoryLock):
            raise
        except (OSError, RuntimeError, PersistenceError) as exc:
            logger.warning('gateway.session: state.db routing load failed: %s', exc)
            return _PrimaryLoad(False, {}, {}, {}, {}, {}, mirror.owner if mirror else None)
        has_reconcile = callable(getattr(store.routing, 'reconcile_routing_mirror', None))
        strip = False
        if mirror is not None and has_reconcile:
            try:
                strip = self._reconcile_mirror(store.routing, rows, mirror)
                rows = self._load_routing_entries_compat(store.routing, scope)
            except (StoreContention, DeclarativeDrift, StorageIOUnderMemoryLock):
                raise
            except (OSError, RuntimeError, PersistenceError) as exc:
                logger.warning('gateway.session: routing mirror reconciliation failed: %s', exc)
                return _PrimaryLoad(False, {}, {}, {}, {}, {}, mirror.owner if mirror else None, partial_rows=rows)
        elif mirror is not None and mirror.allow_missing:
            rows = dict(rows)
            route_retired = getattr(store.routing, 'route_retired', None)
            for key, data in mirror.entries.items():
                if key in rows:
                    continue
                text = json.dumps(data)
                if callable(route_retired):
                    sid = data.get('session_id')
                    if isinstance(sid, str) and route_retired(key, json.dumps({'session_id': sid})):
                        continue
                if self._routing_entry_from_json(key, text) is not None or _fails_only_on_platform(data):
                    rows[key] = text
        entries, unparsed = self._parse_routing_rows(rows)
        baseline = {**deepcopy(unparsed), **{k: e.to_dict() for k, e in entries.items()}}
        original = {key: text for key, text in rows.items() if key in baseline and
                    json.loads(text) != baseline[key]}
        repairs: dict[str, str] = {}
        mirror_owner = mirror.owner if mirror else None
        if mirror and callable(getattr(store.routing, 'route_retired', None)):
            for key in (rows.keys() - baseline.keys()) & mirror.entries.keys():
                text = json.dumps(mirror.entries[key])
                entry = self._routing_entry_from_json(key, text)
                if entry and not store.routing.route_retired(key, text):
                    entries[key] = entry
                    repairs[key] = rows[key]
        self._heal_missing_origins(entries.values())
        if strip and self._write_sessions_json and callable(getattr(store.routing, 'save_routing_edits', None)):
            try:
                _, owner = store.routing.save_routing_edits({}, set(), {}, routing_scope=scope, mirror=True)
                mirror_owner = owner
                refreshed = {**deepcopy(unparsed), **{k: e.to_dict() for k, e in entries.items()}}
                self._save_sessions_json({**refreshed, '_routing_db': owner})
            except (OSError, PersistenceError) as exc:
                logger.warning('gateway.session: could not refresh consumed mirror: %s', exc)
        return _PrimaryLoad(True, entries, unparsed, baseline, original, repairs, mirror_owner)

    def _load_primary(self, mirror):
        fetched = self._fetch_primary(mirror)
        if not fetched.ok:
            if not self._loaded and fetched.partial_rows is not None and mirror is not None:
                self._install_routing_rows(
                    {**{key: json.dumps(value) for key, value in mirror.entries.items()}, **fetched.partial_rows})
            return False
        self._entries.clear()
        self._entries.update(fetched.entries)
        self._unparsed_routes = fetched.unparsed
        self._lazy('_entry_snapshots', dict).clear()
        self._routing_baseline = fetched.baseline
        self._routing_original = fetched.original
        if fetched.repairs:
            self._lazy('_routing_repairs', dict).update(fetched.repairs)
        if mirror or fetched.mirror_owner is not None:
            self._mirror_owner = fetched.mirror_owner
        self._routing_db_loaded = True
        self._pending_routing_edits = {}
        return True

    def _import_legacy_sessions_json(self, db_had_entries: bool) -> int:
        """Legacy import: sessions.json fills only keys the DB lacks. Lock held."""
        return self._import_legacy_sessions_json_into(
            self._entries, self._lazy("_unparsed_routes", dict), db_had_entries)

    def _prune_stale_entries_dict(
        self, entries: dict[str, Any], held: dict[str, Any],
        *, defer_reopens: Optional[list[tuple[str, str]]] = None,
    ) -> tuple[list[str], int]:
        """Evaluate stale routing entries in *entries* against state.db; returns ``(stale_keys, recovered_keys)``."""
        if not entries:
            return [], 0
        stale_keys: list[str] = []
        recovered_keys = 0
        try:
            for key, entry in list(entries.items()):
                store = self._persistence_for_key(key)
                if store is None:
                    continue
                row = store.sessions.get(entry.session_id)
                if row is None or row.end_reason is None:
                    continue
                verdict = self._stale_entry_verdict(key, entry, row, defer_reopens=defer_reopens)
                if verdict == "prune":
                    stale_keys.append(key)
                elif verdict is not None:
                    entries[key] = verdict
                    recovered_keys += 1
        except StorageIOUnderMemoryLock:
            raise
        except Exception as exc:
            logger.warning("gateway.session: stale-entry pruning skipped due to DB error: %s", exc, exc_info=True)
            return [], 0
        for key in stale_keys:
            entries.pop(key, None)
            held.pop(key, None)
        return stale_keys, recovered_keys

    def _prune_stale_sessions_unlocked(self) -> None:
        """Remove routing entries whose session has ended in state.db (startup, outside ``_lock``).
        Stale == ``end_reason IS NOT NULL``; rows absent from the DB are kept; a ``None`` DB handle
        is a no-op; DB errors are non-fatal."""
        with self._lock:
            if not self._entries:
                return
            epochs = getattr(self, "_route_epochs", None) or {}
            snapshot = [
                (key, entry, entry.session_id, epochs.get(key, 0))
                for key, entry in self._entries.items()
            ]
        stale_candidates, recovered_candidates = self._evaluate_stale_entries(snapshot)
        if not stale_candidates and not recovered_candidates:
            return
        with self._lock:
            epochs = getattr(self, "_route_epochs", None) or {}
            stale_keys: list[str] = []
            recovered_keys = 0
            for key, (observed, observed_sid, observed_epoch) in stale_candidates.items():
                current = self._entries.get(key)
                if (current is observed and current.session_id == observed_sid
                        and epochs.get(key, 0) == observed_epoch):
                    stale_keys.append(key)
            for key, (observed, observed_sid, observed_epoch, verdict) in recovered_candidates.items():
                current = self._entries.get(key)
                if (current is observed and current.session_id == observed_sid
                        and epochs.get(key, 0) == observed_epoch):
                    self._entries[key] = verdict
                    recovered_keys += 1
            self._drop_routes_locked(stale_keys)
        if stale_keys or recovered_keys:
            if '_save' in getattr(self, '__dict__', ()):
                self._save()
            else:
                self._save_entries()

    def _prune_stale_sessions_locked(self) -> None:
        """Remove routing entries whose session has ended in state.db (startup)."""
        with self._without_lock():
            self._prune_stale_sessions_unlocked()

    def _stale_entry_verdict(self, key: str, entry, row, *, defer_reopens: Optional[list[tuple[str, str]]] = None):
        """For a routing entry whose row has ended: ``"prune"``, a replacement entry (repoint), or
        None (keep as-is)."""
        from gateway.session_lifecycle import _now
        local_target = self._local_receipt_target(entry)
        if local_target is not None:
            # The authority's receipt names the route's target (a compression child after a
            # split); its first admitted turn reopens a stamped row. A peer-row recovery here
            # adopted an empty, never-admitted replacement instead (#140642).
            if local_target == entry.session_id:
                return None
            import copy
            repointed = copy.copy(entry)
            repointed.session_id = local_target
            logger.warning(
                "gateway.session: repointing stale sessions.json entry %r from ended %s "
                "(end_reason=%r) to its local receipt target %s", key, entry.session_id,
                row.end_reason, local_target)
            return repointed
        recovered_entry = None
        from gateway.session_lifecycle import is_delegate_child_row
        if (entry.origin is not None and is_delegate_child_row(row.as_session_row())
                and not self._route_reset_reason(entry)):
            # A route a finished delegate child took over goes back to the chat it was taken from, as
            # the same entry retargeted. A failed proof read or reopen raises into the caller, which
            # keeps every route this boot.
            owner = self._poisoned_route_owner(key, entry.session_id)
            if owner is not None:
                if defer_reopens is not None:
                    defer_reopens.append((key, owner))
                else:
                    self._persistence_for_key(key).sessions.reopen(owner)
                restored = self._owner_route_entry(entry, owner)
                logger.warning("gateway.session: route %r was taken over by delegate session %s; handed "
                               "back to its chat session %s", key, entry.session_id, owner)
                return restored
        if entry.origin is not None:
            try:
                recovered_entry = self._recover_session_from_db(
                    session_key=key, source=entry.origin, now=_now(), raise_on_lookup_error=True)
            except StorageIOUnderMemoryLock:
                raise
            except Exception as exc:
                # Indeterminate: keep the only routing handle.
                logger.debug(
                    "gateway.session: recovery lookup failed for stale sessions.json entry %r -> "
                    "%s: %s", key, entry.session_id, exc)
                return None
        # Compression-ended parent with a newer live child for the same peer: repoint instead of
        # dropping, or queued/resume-pending work vanishes until the next message.
        if recovered_entry is not None and recovered_entry.session_id != entry.session_id:
            logger.warning(
                "gateway.session: repointing stale sessions.json entry %r from ended %s "
                "(end_reason=%r) to recovered %s", key, entry.session_id, row.end_reason,
                recovered_entry.session_id)
            if entry.prompt_pin and (
                self._compression_tip_for_session_id(entry.session_id, session_key=key) == recovered_entry.session_id
            ):
                # The compression child continues this conversation: its internal turns keep the
                # pinned system bytes (the rebuilt entry is minimal and would drop them).
                recovered_entry.prompt_pin = entry.prompt_pin
            return recovered_entry
        # Same-id recovery == successful resume: keep the ORIGINAL entry object (the recovered one
        # is rebuilt minimal and would drop counters, model_override, resume markers, metadata).
        # A non-None recovery with the SAME session id is a successful resume (all recovery gates passed,
        # row reopened): keep the routing entry — it is proven valid, not a dead route (#95957). Nothing in
        # sessions.json changes, so no save is needed for this branch.
        if recovered_entry is not None:
            logger.info(
                "gateway.session: reopened ended session %s for sessions.json entry %r "
                "(end_reason=%r); keeping route", entry.session_id, key, row.end_reason)
            return None
        logger.warning(
            "gateway.session: pruning stale sessions.json entry %r -> %s (end_reason=%r); left by "
            "a crashed gateway", key, entry.session_id, row.end_reason)
        return "prune"

    def _entries_as_dicts(self) -> dict[str, Any]:
        """Reuse unchanged wire rows. Even off the SQLite lock, re-encoding every history pin
        starves threads trying to get the GIL back to finish their commit. The comparison copy
        must not alias in-place edits to origin, policy or nested metadata. Session lock held."""
        previous = self._lazy('_entry_snapshots', dict)
        for key in previous.keys() - self._entries.keys():
            del previous[key]
        rows = {}
        for key, entry in self._entries.items():
            fields = vars(entry)
            cached = previous.get(key)
            metadata = json.dumps(entry.metadata) if entry.metadata else ''
            if cached is None or cached[0] != fields or cached[1] != metadata:
                cached = previous[key] = (deepcopy(fields), metadata, entry.to_dict())
            rows[key] = cached[2]
        return rows

    def _save(self) -> None:
        """Persist the routing index; snapshots under ``_lock`` and writes outside it."""
        lock = getattr(self, "_lock", None)
        held_fn = getattr(lock, "held_by_current_thread", None)
        if callable(held_fn) and not held_fn():
            self._save_entries()
            return
        data, generation = self._snapshot_routing_locked()
        with self._without_lock():
            self._persist_routing_data(data, generation)

    def _next_routing_generation_locked(self) -> int:
        """Bump and return the shared routing counter (lock held). Full snapshots AND single-entry
        fast saves MUST allocate from this one counter: the stale-write protection is a total order
        over serialization times and silently breaks otherwise."""
        self._routing_generation = getattr(self, "_routing_generation", 0) + 1
        if not getattr(self, "_loaded", False) or getattr(self, '_routing_db_loaded', None) is False:
            self._last_unreconciled_generation = self._routing_generation
        return self._routing_generation

    def _next_full_snapshot_generation_locked(self) -> int:
        """Allocate the generation for a whole-index snapshot taken now (lock held) and record it, so a
        candidate write numbered below it knows the snapshot may lack the candidate and retries."""
        generation = self._next_routing_generation_locked()
        self._last_full_snapshot_generation = generation
        return generation

    def _reconcile_recovered_routing(self) -> bool:
        """Merge authoritative rows after a fallback-only startup load (storage I/O outside ``_lock``).
        Returns True when local edits kept over the recovered DB rows owe state.db a save."""
        save_lock = self._get_lock_attr('_save_lock')
        with self._get_lock_attr('_load_lock'):
            with self._lock:
                self._reconcile_in_progress = True
            try:
                while True:
                    with self._lock:
                        if getattr(self, '_routing_db_loaded', None) is not False:
                            return False
                    with save_lock:
                        if getattr(self, '_routing_db_loaded', None) is not False:
                            return False
                        persisted_before = getattr(self, '_persisted_routing_generation', 0)
                        fb = getattr(self, '_routing_fallback_baseline', None)
                        fallback_baseline = dict(fb) if fb is not None else dict(getattr(self, '_routing_baseline', {}))
                        mirror = self._startup_mirror()
                        fetched = self._fetch_primary(mirror)
                        if not fetched.ok:
                            return False
                    wait_for_save = False
                    with self._lock:
                        if getattr(self, '_routing_db_loaded', None) is not False:
                            return False
                        if not save_lock.acquire(blocking=False):
                            wait_for_save = True
                        else:
                            try:
                                if getattr(self, '_persisted_routing_generation', 0) != persisted_before:
                                    continue
                                retired_ids = getattr(self, "_retired_during_load", None) or set()
                                current = self._routing_data_locked()
                                changed = {key for key, value in current.items() if fallback_baseline.get(key) != value}
                                live = {key: self._entries[key] for key in changed if key in self._entries}
                                held = {key: current[key] for key in changed - live.keys()}
                                deleted = fallback_baseline.keys() - current.keys()
                                self._entries.clear()
                                for key, entry in fetched.entries.items():
                                    if entry.session_id not in retired_ids:
                                        self._entries[key] = entry
                                self._unparsed_routes = {
                                    key: val for key, val in fetched.unparsed.items()
                                    if val.get("session_id") not in retired_ids
                                }
                                self._lazy('_entry_snapshots', dict).clear()
                                self._drop_routes_locked(deleted | changed)
                                self._entries.update(live)
                                self._unparsed_routes.update(held)
                                self._routing_baseline = fetched.baseline
                                self._routing_original = fetched.original
                                if fetched.repairs:
                                    self._lazy('_routing_repairs', dict).update(fetched.repairs)
                                self._mirror_owner = fetched.mirror_owner
                                self._pending_routing_edits = {}
                                self._recovered_fallback = (
                                    getattr(self, '_last_unreconciled_generation', 0),
                                    fallback_baseline,
                                )
                                self._routing_db_loaded = True
                                self._routing_fallback_baseline = None
                                self._db_replace_floor = getattr(self, "_routing_generation", 0)
                                if retired_ids:
                                    retired_ids.clear()
                                return (
                                    bool(getattr(self, "_routing_db_sync_pending", False))
                                    and self._routing_data_locked() != fetched.baseline
                                )
                            finally:
                                save_lock.release()
                    if wait_for_save:
                        with save_lock:
                            pass
            finally:
                with self._lock:
                    self._reconcile_in_progress = False
                    retired = getattr(self, "_retired_during_load", None)
                    if retired:
                        retired.clear()

    def _reconcile_recovered_routing_locked(self) -> bool:
        """Merge authoritative rows after a fallback-only startup load."""
        if getattr(self, '_routing_db_loaded', None) is not False:
            return False
        with self._without_lock():
            return self._reconcile_recovered_routing()

    def _snapshot_routing_locked(self, *, reconcile: bool = True) -> tuple[dict[str, Any], int]:
        """Capture immutable routing data and a monotonic generation."""
        if reconcile:
            self._reconcile_recovered_routing_locked()
        return self._routing_data_locked(), self._next_full_snapshot_generation_locked()

    def _routing_save_locked(self, *replaced: str) -> tuple[dict[str, Any], int]:
        """Snapshot for ``_persist_routing_data`` after ``_lock`` is released, taken in the critical
        section that mutated the index: its generation orders it after every earlier write, so a
        delayed older rewrite is skipped and an older fast UPSERT yields to it. Each *replaced* key
        now names another route: its revision moves on, superseding a ``_save_entry`` still running
        for the old one. Never reads state.db (``_snapshot_routing_locked`` may): ``_ensure_loaded``
        reconciles a fallback-only load off-lock, and until then the save reaches only the mirror.
        Lock held."""
        for key in replaced:
            self._bump_key_revision_locked(key)
        return self._routing_data_locked(), self._next_full_snapshot_generation_locked()

    def _routing_data_locked(self) -> dict[str, Any]:
        """Every row a full write persists: held unparsed rows, then live entries (a live entry under the
        same key wins). Lock held."""
        return {**deepcopy(getattr(self, "_unparsed_routes", None) or {}), **self._entries_as_dicts()}

    def _apply_cold_transitions_to_snapshot(self, data: dict[str, Any], generation: int) -> dict[str, Any]:
        """Reconcile in-flight cold demotions and promotions against a full-save snapshot. ``_save_lock`` held.

        Does not pop transition markers prior to commit; ``_prune_completed_cold_transitions`` drops
        superseded markers only after ``_save_generation`` succeeds so a failed write cannot leave an
        older delayed snapshot unprotected.
        """
        cold_demoted = getattr(self, "_cold_demoted_entries", None)
        cold_promoted = getattr(self, "_cold_promoted_pending", None)
        if not cold_demoted and not cold_promoted:
            return data
        fast_persisted = getattr(self, "_fast_persisted_entries", None) or {}
        data = dict(data)
        if cold_demoted:
            for key, popped_gen in list(cold_demoted.items()):
                if key in fast_persisted:
                    # Step 3 clears _fast_persisted_entries[key], so any entry present now was
                    # written strictly after the cold demotion and supersedes it.
                    continue
                if popped_gen is not None and generation > popped_gen:
                    # Snapshot was captured strictly after the demotion pop (e.g. post re-promotion).
                    continue
                # Snapshot was captured before or during demotion: unconditionally omit key so a
                # delayed full save (even one older than an intermediate fast save) never restores
                # a stale payload to hot and erases the newer cold row.
                data.pop(key, None)
        if cold_promoted:
            for key, (entry_json, pub_gen) in list(cold_promoted.items()):
                if pub_gen is not None and generation > pub_gen:
                    continue
                if key not in data:
                    data[key] = json.loads(entry_json)
        return data

    def _prune_completed_cold_transitions(self, generation: int) -> None:
        """Drop cold-transition markers superseded by *generation*. ``_save_lock`` held."""
        fast_persisted = getattr(self, "_fast_persisted_entries", None) or {}
        cold_demoted = getattr(self, "_cold_demoted_entries", None)
        if cold_demoted:
            for key in [
                k for k, pgen in cold_demoted.items()
                if k in fast_persisted or (pgen is not None and pgen <= generation)
            ]:
                del cold_demoted[key]
        cold_promoted = getattr(self, "_cold_promoted_pending", None)
        if cold_promoted:
            for key in [k for k, (_, pgen) in cold_promoted.items() if pgen is not None and pgen <= generation]:
                del cold_promoted[key]

    def _persist_routing_data(self, data: dict[str, Any], generation: int) -> bool:
        """Serialize all whole-index writers through one durable write lock. False when state.db
        was due this snapshot (and every route fenced while it ran) and did not take all of it: the
        store then owes a retry (``_routing_db_sync_pending``), which ``_ensure_loaded`` runs."""
        with self._lazy("_save_lock", threading.Lock):
            if generation <= getattr(self, "_persisted_routing_generation", 0):
                return True  # a newer save landed: its outcome owns the retry flag
            recovery = getattr(self, '_recovered_fallback', None)
            if recovery and generation <= recovery[0]:
                fallback = recovery[1]
                merged = dict(self._routing_baseline)
                for key in fallback.keys() - data.keys():
                    merged.pop(key, None)
                merged.update((key, value) for key, value in data.items() if fallback.get(key) != value)
                data = merged
            data = self._apply_cold_transitions_to_snapshot(data, generation)
            # Fold in fast upserts and externally committed routes numbered above this snapshot:
            # they were serialized after us and a delayed full rewrite must not regress them.
            fast_persisted = getattr(self, "_fast_persisted_entries", None)
            newer: dict[str, tuple[int, str]] = {}
            for source in (fast_persisted or {}, getattr(self, "_key_persistence_fences", None) or {}):
                for key, (revision, entry_json) in list(source.items()):
                    if revision > generation and revision > newer.get(key, (0, ""))[0]:
                        newer[key] = (revision, entry_json)
            for key, (_, entry_json) in newer.items():
                data[key] = json.loads(entry_json)
            applied = {key: revision for key, (revision, _) in newer.items()}
            baseline = getattr(self, '_routing_baseline', {})
            puts = {key: text for key, value in data.items() if value is not baseline.get(key)
                    and (text := json.dumps(value)) != json.dumps(baseline.get(key))}
            deletes = baseline.keys() - data.keys()
            db_saved, retired = self._save_generation(data, puts, deletes, baseline)
            db_due = self._db_index_replace_allowed(generation)
            db_failed = not db_saved
            if retired:
                data = {k: v for k, v in data.items() if k not in retired}
            store = self._routing_persistence
            mirrored: dict[str, int] = {}
            while True:
                late = {key: fence for key, fence in list((getattr(self, "_key_persistence_fences", None) or {}).items())
                        if fence[0] > max(applied.get(key, generation), mirrored.get(key, generation))}
                if not late:
                    break
                mirror_written = True
                for key, (revision, entry_json) in late.items():
                    if db_saved and store is not None:
                        try:
                            store.routing.upsert_routing_entry(key, entry_json, routing_scope=self._routing_scope())
                            self._lazy("_fast_persisted_entries", dict)[key] = (revision, entry_json)
                            applied[key] = revision
                            getattr(self, '_routing_original', {}).pop(key, None)
                        except Exception as exc:
                            # state.db lacks this route: its fence stays for the next save, the
                            # mirror carries it meanwhile, and the store owes state.db a retry.
                            logger.warning("gateway.session: routing write-back of %r failed: %s", key, exc, exc_info=True)
                            db_saved, db_failed, mirror_written = False, True, False
                    data[key] = json.loads(entry_json)
                    mirrored[key] = revision
                    mirror_written = False  # the mirror already written lacks this route: rewrite it
                write_mirror = getattr(self, "_write_sessions_json", True) or not db_saved
                if write_mirror and not mirror_written:
                    if db_failed:
                        self._mark_routing_db_sync(failed=True)  # before a mirror failure can raise
                    owner = getattr(self, '_mirror_owner', None)
                    payload = {**data, '_routing_db': owner} if owner is not None else data
                    self._write_routing_mirror(payload, db_saved)
            if db_due or db_failed:
                self._mark_routing_db_sync(failed=db_failed)
            self._routing_baseline = data
            self._persisted_routing_generation = generation
            if recovery and generation >= recovery[0]:
                self._recovered_fallback = None
            # This rewrite supersedes fast records at or below its generation; newer ones stay for
            # the next delayed full writer.
            if fast_persisted:
                for key in [k for k, (rev, _) in fast_persisted.items() if rev <= generation]:
                    del fast_persisted[key]
            self._prune_completed_cold_transitions(generation)
            return not db_failed

    def _mark_routing_db_sync(self, *, failed: bool) -> None:
        """Record whether the latest whole-index save owed to state.db left it behind (``_save_lock`` held)."""
        from time import monotonic
        if failed:
            self._routing_db_sync_pending = True
            self._routing_db_retry_at = monotonic() + _ROUTING_DB_RETRY_INTERVAL_S
        else:
            self._routing_db_sync_pending = False

    def _routing_db_retry_due(self) -> bool:
        """A save that reached only sessions.json is owed to state.db and its retry spacing has passed."""
        from time import monotonic
        return bool(getattr(self, "_routing_db_sync_pending", False)) and (
            monotonic() >= getattr(self, "_routing_db_retry_at", 0.0))

    def _write_routing_mirror(self, data: dict[str, Any], db_saved: bool) -> None:
        """Write the sessions.json mirror of a full save; a failure raises only when state.db was not written."""
        try:
            self._save_sessions_json(data)
        except Exception as exc:
            if not db_saved:
                raise
            # state.db is authoritative: a failed legacy mirror must not report the
            # already-committed primary write as failed.
            logger.warning(
                "gateway.session: sessions.json mirror save failed after state.db commit: "
                "%s", exc)

    def _db_index_replace_allowed(self, generation: int) -> bool:
        """Whether a whole-index snapshot at *generation* may replace state.db's routing index. Not while a
        fallback-only load awaits reconciliation, nor for a snapshot taken before reconciliation merged the
        durable rows: either holds only the fallback map and would delete every DB-only route. Such a save
        writes the sessions.json mirror alone."""
        if getattr(self, "_routing_db_loaded", False):
            return generation > getattr(self, "_db_replace_floor", 0)
        return getattr(self, "_routing_fallback_baseline", None) is None

    def _save_generation(self, data, puts, deletes, baseline):
        write_mirror = getattr(self, '_write_sessions_json', True)
        pending = getattr(self, '_pending_routing_edits', {})
        scope = self._routing_scope()
        try:
            store = self._routing_persistence
            if store is None or getattr(self, '_routing_db_loaded', None) is False:
                raise OSError('state.db routing unavailable')
            save_edits = getattr(store.routing, 'save_routing_edits', None)
            if callable(save_edits):
                if pending:
                    mirror = _read_mirror(self.sessions_dir, scope)
                    if mirror is None or mirror.pending != pending:
                        raise _RoutingJournalError('pending routing journal changed before replay')
                    store.routing.reconcile_routing_mirror({}, pending, digest=mirror.digest, owner=mirror.owner, routing_scope=scope)
                    for key in pending:
                        getattr(self, '_routing_original', {}).pop(key, None)
                    self._pending_routing_edits = pending = {}
                originals = getattr(self, '_routing_original', {})
                prior = {key: originals.get(key) or json.dumps(baseline[key]) for key in puts if key in baseline}
                retired, owner = save_edits(puts, deletes,
                    {key: value['session_id'] for key, value in data.items()}, routing_scope=scope, mirror=write_mirror,
                    repairs=getattr(self, '_routing_repairs', {}), prior=prior)
            else:
                replace_entries = getattr(store.routing, 'replace_routing_entries', None)
                if callable(replace_entries):
                    retired = replace_entries(
                        {k: json.dumps(v) for k, v in data.items()}, routing_scope=scope) or set()
                else:
                    save_entries = getattr(store.routing, 'save_routing_entries', None)
                    if callable(save_entries):
                        save_entries({k: json.dumps(v) for k, v in data.items()})
                    retired = set()
                owner = None
        except (StoreContention, DeclarativeDrift, _RoutingJournalError, StorageIOUnderMemoryLock):
            raise
        except (OSError, RuntimeError, PersistenceError) as exc:
            if not write_mirror:
                raise
            logger.warning('gateway.session: state.db routing save failed; journaling gateway edits: %s', exc)
            journal = dict(pending)
            for key in puts.keys() | deletes:
                before = getattr(self, '_routing_original', {}).get(key) or getattr(self, '_routing_repairs', {}).get(key)
                if key in journal:
                    before = journal[key][0]
                elif before is None and key in baseline:
                    before = json.dumps(baseline[key])
                journal[key] = [before, puts.get(key)]
            self._save_sessions_json({**data, '_routing_db': getattr(self, '_mirror_owner', None),
                                      '_routing_journal': {'scope': scope, 'generation': uuid4().hex, 'edits': journal,
                                                           'primary': getattr(self, '_routing_db_loaded', None) is True}})
            self._pending_routing_edits = journal
            return False, set()
        self._pending_routing_edits = {}
        self._routing_repairs = {}
        originals = getattr(self, '_routing_original', {})
        for key in puts.keys() | deletes:
            originals.pop(key, None)
        if not write_mirror:
            return True, retired
        self._mirror_owner = owner
        try:
            self._save_sessions_json({**{key: value for key, value in data.items() if key not in retired}, '_routing_db': owner})
        except (OSError, TypeError, ValueError) as exc:
            logger.warning('gateway.session: sessions.json mirror save failed after state.db commit: %s', exc)
        return True, retired

    def _save_sessions_json(self, data: dict[str, Any]) -> None:
        """Write the legacy sessions.json mirror of the routing index (atomic + fsync)."""
        atomic_json_write(self.sessions_dir / "sessions.json", {"_README": _SESSIONS_JSON_README, **data},
                          mode=0o600, fsync_dir='required' if '_routing_journal' in data else False)

    def _save_entries(self) -> None:
        """Snapshot latest state under ``_lock`` and persist after releasing it."""
        if getattr(self, '_routing_db_loaded', None) is False:
            self._reconcile_recovered_routing()
        with self._lock:
            data, generation = self._snapshot_routing_locked(reconcile=False)
        self._persist_routing_data(data, generation)

    def _save_entry(
        self, session_key: str, *, entry_data: Optional[dict[str, Any]] = None,
        lock_held: bool = False, revision: Optional[int] = None) -> bool:
        """Persist ONE routing entry via UPSERT — the per-turn fast path (a full rewrite fsyncs a
        multi-MB sessions.json). The key -> session_id mapping never changes here: structural
        transitions use the full rewrite (which also refreshes the sessions.json mirror; it may lag
        in metadata only). The revision comes from the shared routing generation counter; under
        ``_save_lock`` the upsert is skipped if a full snapshot or a newer fast save of this key
        already persisted (the reverse case lives in ``_persist_routing_data``). No DB or a failed
        upsert falls back to the full rewrite. ``entry_data`` persists a candidate BEFORE it is
        published to the live entry (failure-atomic transitions); the fallback carries it too."""
        guard = contextlib.nullcontext() if lock_held else self._lock
        if revision is not None and entry_data is not None:
            entry_json = json.dumps(dict(entry_data))
        else:
            with guard:
                entry = self._entries.get(session_key)
                if entry is None:
                    return False
                serialized = dict(entry_data) if entry_data is not None else entry.to_dict()
                # The O(n) full snapshot is deferred to the fallback branch.
                entry_json, revision = json.dumps(serialized), self._bump_key_revision_locked(session_key)
        store = self._routing_persistence
        if store is not None:
            with guard:
                if (getattr(self, "_key_revisions", None) or {}).get(session_key) != revision:
                    return False  # superseded (a newer write or published route) or dropped
            fences = self._lazy("_key_persistence_fences", dict)
            try:
                with self._lazy("_save_lock", threading.Lock):
                    if getattr(self, "_persisted_routing_generation", 0) >= revision:
                        return False
                    fast_persisted = self._lazy("_fast_persisted_entries", dict)
                    persisted = fast_persisted.get(session_key)
                    if persisted is not None and persisted[0] >= revision:
                        return False
                    fence = fences.get(session_key)
                    if fence is not None and fence[0] > revision:
                        return False
                    if getattr(self, '_pending_routing_edits', {}) or getattr(self, '_routing_db_loaded', None) is False:
                        raise OSError('gateway routing reconciliation pending')
                    recovery = getattr(self, '_recovered_fallback', None)
                    if recovery and revision <= recovery[0]:
                        raise OSError('gateway routing reconciliation superseded fast save')
                    cold_demoted = getattr(self, '_cold_demoted_entries', None)
                    if cold_demoted and session_key in cold_demoted:
                        popped_gen = cold_demoted[session_key]
                        if popped_gen is None or revision <= popped_gen:
                            return False
                    scope = self._routing_scope()
                    store.routing.upsert_routing_entry(session_key, entry_json, routing_scope=scope)
                    fast_persisted[session_key] = (revision, entry_json)
                    written_rev = revision
                    written_json = entry_json
                    repaired = False
                    while True:
                        fence = fences.get(session_key)
                        if fence is None or fence[0] <= written_rev:
                            break
                        store.routing.upsert_routing_entry(session_key, fence[1], routing_scope=scope)
                        fast_persisted[session_key] = fence
                        written_rev = fence[0]
                        written_json = fence[1]
                        repaired = True
                    self._lazy('_routing_baseline', dict)[session_key] = json.loads(written_json)
                    getattr(self, '_routing_original', {}).pop(session_key, None)
                    getattr(self, '_cold_demoted_entries', {}).pop(session_key, None)
                    getattr(self, '_cold_promoted_pending', {}).pop(session_key, None)
                    if repaired:
                        return False
                return True
            except StorageIOUnderMemoryLock:
                raise
            except Exception as exc:
                logger.warning(
                    "gateway.session: single-entry routing save failed for %r (%s); falling back "
                    "to full index rewrite", session_key, exc)
        if entry_data is not None:
            # Full-snapshot fallback carrying the candidate transition (fenced by per-key revision).
            with guard:
                key_revs = getattr(self, "_key_revisions", None) or {}
                if key_revs.get(session_key, revision) != revision:
                    return False
                fallback_data = self._routing_data_locked()
                self._last_full_snapshot_generation = max(
                    getattr(self, "_last_full_snapshot_generation", 0), revision)
            fallback_data[session_key] = dict(entry_data)
            self._persist_routing_data(fallback_data, revision)
            return True
        self._save_entries()
        return True

    def _key_write_lock(self, session_key: str) -> threading.Lock:
        """Fixed-size striped lock (32 stripes) serializing durable-before-publish candidate writes
        for *session_key* without unbounded per-key lock growth or blocking unrelated sessions."""
        stripes = getattr(self, "_entry_write_stripes", None)
        if stripes is None:
            with self._lock:
                stripes = self._lazy("_entry_write_stripes", lambda: tuple(threading.Lock() for _ in range(32)))
        return stripes[hash(session_key) % len(stripes)]

    def _bump_key_revision_locked(self, session_key: str) -> int:
        """Allocate the next routing generation and record it as *session_key*'s current revision. Lock held."""
        rev = self._next_routing_generation_locked()
        self._lazy("_key_revisions", dict)[session_key] = rev
        return rev

    def _publish_route_locked(self, entry: SessionEntry, entry_json: str) -> int:
        """Publish *entry* (its committed row serialized as *entry_json*) and fence its key's persistence
        at a new revision. Lock held; takes no other lock, so the owner event loop may call it. Workers
        read the fence under ``_save_lock``: an older candidate skips its UPSERT (or writes this row back
        if its UPSERT was already running) and a delayed full save folds this row in."""
        key = entry.session_key
        self._entries[key] = entry
        revision = self._bump_key_revision_locked(key)
        fences = self._lazy("_key_persistence_fences", dict)
        persisted = getattr(self, "_persisted_routing_generation", 0)
        for stale in [k for k, (rev, _) in fences.items() if rev <= persisted]:
            del fences[stale]  # a full save at or above it has landed: nothing left to fence
        fences[key] = (revision, entry_json)
        return revision

    def publish_external_route(self, entry: SessionEntry) -> None:
        """Publish an independently committed route (reset/compress) into memory. Takes only ``_lock``,
        never a key write stripe or ``_save_lock``, so it does not wait on a worker's SQLite or file I/O.
        It does not write the row itself (its commit did): a candidate save still running for the old
        route restores the committed row from the fence on its worker thread (``_save_entry``)."""
        entry_json = json.dumps(entry.to_dict())
        with self._lock:
            self._publish_route_locked(entry, entry_json)

    def _persist_entry_candidate(self, session_key: str, prepare_locked, publish_locked) -> bool:
        """Shared durable-before-publish protocol for per-entry candidate writes (turn markers,
        prompt pins) without holding ``_lock`` across SQLite I/O.

        ``prepare_locked(entry)`` runs under ``_lock`` and returns:
        - ``("abort", None, None)`` -> return False without writing
        - ``("noop", None, None)`` -> already matches; return True without writing
        - ``("write", candidate_dict, token_state)`` -> persist candidate off-lock, then call
          ``publish_locked(current_entry, token_state)`` under ``_lock`` if the entry is unchanged.
        """
        with self._key_write_lock(session_key):
            self._ensure_loaded()
            while True:
                with self._lock:
                    entry = self._entries.get(session_key)
                    if entry is None:
                        return False
                    action, candidate, state = prepare_locked(entry)
                    if action == "abort":
                        return False
                    if action == "noop":
                        return True
                    observed = entry
                    revision = self._bump_key_revision_locked(session_key)
                saved = self._save_entry(session_key, entry_data=candidate, revision=revision)
                with self._lock:
                    current = self._entries.get(session_key)
                    if current is not observed:
                        return False
                    key_rev = (getattr(self, "_key_revisions", None) or {}).get(session_key)
                    if (
                        saved is False
                        or key_rev != revision
                        or getattr(self, "_last_full_snapshot_generation", 0) > revision
                        or getattr(self, "_persisted_routing_generation", 0) > revision
                    ):
                        # A concurrent write on THIS key, or a whole-index snapshot taken since the
                        # revision (it may lack the candidate and land after it): retry above it.
                        continue
                    return bool(publish_locked(current, state))
