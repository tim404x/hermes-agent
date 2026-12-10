"""Receipt-safe hot/cold tiering for inactive local gateway routes.

Local automation sessions (``cron``, ``oneshot``, ``kanban``) leave one routing row per
conversation in ``gateway_routing`` because #140642 forbids dropping a receipt-backed route.
Moving eligible idle local routes from the hot scope (``<sessions_dir>``) into the companion
cold scope (``cold:<sessions_dir>``) in the same launch ``state.db`` keeps ``SessionStore._entries``,
full-save serialization and ``sessions.json`` bounded while preserving every mutable route field
and full authority invariants on first touch.

Lock hierarchy (must never invert):
- ``_lock`` is NEVER held across SQLite I/O.
- ``_lock`` is NEVER acquired while holding ``_save_lock``.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from collections.abc import Collection
from copy import deepcopy
from typing import TYPE_CHECKING, Any, Optional

from persistence.core.errors import STORE_FAILURES, AuthorityRefusal
from persistence.core.io_guard import StorageIOUnderMemoryLock
from persistence.gateway.routing import cold_routing_scope

if TYPE_CHECKING:
    from gateway.session import SessionEntry, SessionSource

logger = logging.getLogger("gateway.session")

_COLD_ELIGIBLE_LOCAL_SOURCES = frozenset({"cron", "oneshot", "kanban"})

_SAME_TARGET_PRESERVED_FIELDS = (
    "created_at",
    "updated_at",
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "total_tokens",
    "estimated_cost_usd",
    "cost_status",
    "last_prompt_tokens",
    "was_auto_reset",
    "auto_reset_reason",
    "reset_had_activity",
    "prev_session_id",
    "is_fresh_reset",
    "expiry_finalized",
    "suspended",
    "resume_pending",
    "resume_reason",
    "last_resume_marked_at",
)


def _parse_local_dm_owner_id(session_key: Optional[str]) -> Optional[str]:
    """Return the owner ``chat_id`` for a local DM key ``agent:<ns>:local:dm:<chat_id>``, else None.

    Uses ``split(':', 4)`` so colons inside ``chat_id`` are preserved intact.
    """
    if not session_key or not isinstance(session_key, str):
        return None
    parts = session_key.split(":", 4)
    if (
        len(parts) != 5
        or parts[0] != "agent"
        or not parts[1]
        or parts[2] != "local"
        or parts[3] != "dm"
        or not parts[4]
    ):
        return None
    return parts[4]


def compression_ancestor_chain(
    owner_store: Any,
    tip_id: str,
    lineage: Collection[str],
) -> frozenset[str]:
    """Return validated compression-only ancestors of *tip_id* within *lineage*.

    Walks ``parent_session_id`` backwards from *tip_id* strictly across ``is_compression_child``
    edges, stopping at any ``session_reset`` boundary. Does not include *tip_id* itself.
    """
    if not tip_id or not lineage:
        return frozenset()
    allowed = {str(sid) for sid in lineage if sid}
    if tip_id not in allowed:
        return frozenset()
    ancestors: set[str] = set()
    cur = tip_id
    for _ in range(len(allowed)):
        row = owner_store.sessions.get(cur)
        if row is None or not owner_store.lineage.is_compression_child(row):
            break
        parent = getattr(row, "parent_session_id", None)
        parent_id = str(parent) if parent else ""
        if not parent_id or parent_id not in allowed or parent_id in ancestors or parent_id == tip_id:
            break
        ancestors.add(parent_id)
        cur = parent_id
    return frozenset(ancestors)


def hydrate_entry_from_cold(target_entry: SessionEntry, cold_entry: SessionEntry) -> None:
    """Copy preserved mutable route fields from *cold_entry* onto *target_entry* in place.

    Route-level settings (``yolo``, ``model_override``, ``prompt_pin``, ``metadata``,
    ``transport_profile``, ``display_name``) carry across lineage; target-specific counters,
    timestamps and lifecycle flags carry only when both entries name the same physical target.
    """
    target_entry.yolo = cold_entry.yolo
    target_entry.model_override = (
        dict(cold_entry.model_override) if cold_entry.model_override else None
    )
    target_entry.prompt_pin = dict(cold_entry.prompt_pin) if cold_entry.prompt_pin else None
    target_entry.metadata = deepcopy(cold_entry.metadata) if cold_entry.metadata else {}
    if cold_entry.transport_profile is not None:
        target_entry.transport_profile = cold_entry.transport_profile
    if cold_entry.display_name is not None:
        target_entry.display_name = cold_entry.display_name
    if cold_entry.session_id == target_entry.session_id:
        for attr in _SAME_TARGET_PRESERVED_FIELDS:
            setattr(target_entry, attr, getattr(cold_entry, attr))


class SessionColdRoutesMixin:
    """Hot/cold routing tier operations mixed into ``SessionStore``."""

    def _bump_route_epoch_locked(self, session_key: str) -> int:
        """Advance the monotonic mutation counter so an overlapping cold sweep aborts its pop. Lock held."""
        seq = getattr(self, "_route_epoch_seq", 0) + 1
        self._route_epoch_seq = seq
        epochs = self._lazy("_route_epochs", dict)
        epochs[session_key] = seq
        return seq

    def _drop_route_epoch_locked(self, session_key: str) -> None:
        """Reclaim a removed/demoted key's epoch entry without risking ABA (global counter stays monotonic)."""
        epochs = getattr(self, "_route_epochs", None)
        if epochs is not None:
            epochs.pop(session_key, None)

    def _is_route_pinned_safe(self, session_key: str, owner_sid: str) -> bool:
        """Whether live authority state pins *session_key* / *owner_sid*; fails closed (True)."""
        fn = getattr(self, "_is_route_pinned_fn", None)
        if fn is None:
            return False
        try:
            return bool(fn(session_key, owner_sid))
        except StorageIOUnderMemoryLock:
            raise
        except Exception as exc:
            logger.warning(
                "is_route_pinned_fn raised during cold demotion for %s; keeping route hot: %s",
                session_key, exc, exc_info=True,
            )
            return True

    def _cold_owner_key_lookup(self, session_id: Optional[str]) -> tuple[Optional[str], bool]:
        """O(1) indexed fallback lookup of a cold-demoted route key by physical *session_id*.

        Returns ``(key, lookup_ok)`` where ``lookup_ok=False`` signals a storage failure / unavailable
        routing DB so callers never fall back to the launch root store for a demoted secondary session.
        """
        if not session_id:
            return None, True
        if self._pinned_db() is None:
            return None, True
        if not hasattr(self, "sessions_dir"):
            return None, True
        store = self._routing_persistence
        if store is None:
            return None, False
        routing = getattr(store, "routing", None)
        lookup_fn = getattr(routing, "routing_key_for_session", None)
        if not callable(lookup_fn):
            return None, True
        try:
            key = lookup_fn(
                session_id, routing_scope=cold_routing_scope(self._routing_scope()),
            )
            return (str(key) if isinstance(key, str) and key else None), True
        except (*STORE_FAILURES, sqlite3.Error, OSError):
            return None, False

    def _cold_owner_key_for_session_id(self, session_id: Optional[str]) -> Optional[str]:
        """O(1) indexed fallback lookup of a cold-demoted route key by physical *session_id*."""
        key, _ok = self._cold_owner_key_lookup(session_id)
        return key

    def peek_cold_local_entry(
        self,
        session_key: str,
        *,
        expected_session_id: Optional[str] = None,
        lineage: Optional[Collection[str]] = None,
        fail_closed: bool = False,
    ) -> Optional[SessionEntry]:
        """Read-only O(1) lookup of a cold-stored local route entry for metadata hydration.

        When ``fail_closed=True`` (used by ``prepare_local_session``), unavailable routing storage,
        read errors, or corrupt cold JSON raise ``AuthorityRefusal('storage_unavailable')`` so
        restoration never silently drops persisted overrides and overwrites the cold copy on retry.
        """
        if _parse_local_dm_owner_id(session_key) is None:
            return None
        if self._pinned_db() is None:
            return None
        routing_store = self._routing_persistence
        if routing_store is None:
            if fail_closed:
                raise AuthorityRefusal("storage_unavailable")
            return None
        cold_scope = cold_routing_scope(self._routing_scope())
        try:
            raw = routing_store.routing.load_routing_entry(session_key, routing_scope=cold_scope)
        except (*STORE_FAILURES, sqlite3.Error, OSError) as exc:
            if fail_closed:
                raise AuthorityRefusal("storage_unavailable") from exc
            return None
        if raw is None:
            return None
        entry = self._routing_entry_from_json(session_key, raw)
        if entry is None:
            if fail_closed:
                raise AuthorityRefusal("storage_unavailable")
            return None
        if expected_session_id is not None and entry.session_id != expected_session_id:
            if lineage is None or entry.session_id not in lineage:
                return None
        return entry

    def _build_entry_from_binding_status(
        self, session_key: str, status, *, source: Optional[SessionSource] = None,
    ) -> Optional[SessionEntry]:
        """Rebuild a ``SessionEntry`` from a validated ``LocalBindingStatus`` receipt copy."""
        from gateway.session import SessionEntry

        if not status.entry or not status.target_id:
            return None
        try:
            raw_entry = deepcopy(dict(status.entry))
            entry = SessionEntry.from_dict(raw_entry)
        except (ValueError, KeyError, TypeError):
            return None
        if entry.session_key != session_key:
            return None
        entry.session_id = str(status.target_id)
        origin_dict = raw_entry.get("origin")
        if (
            entry.origin is not None
            and isinstance(origin_dict, dict)
            and "profile" not in origin_dict
        ):
            profile = (
                source.profile
                if source is not None and getattr(source, "profile", None) is not None
                else self._named_profile_for_key(session_key)
            )
            entry.origin.profile = profile
        return entry

    def _assert_local_route_not_bound(self, session_key: str) -> None:
        """Fail closed before ``force_new=True`` can mint over a receipt-bound/retired/corrupt local DM."""
        owner_sid = _parse_local_dm_owner_id(session_key)
        if owner_sid is None or self._pinned_db() is None:
            return
        owner_store = self._persistence_for_key(session_key)
        if owner_store is None:
            raise AuthorityRefusal("storage_unavailable")
        try:
            status = owner_store.bindings.local_binding_status(owner_sid, route=session_key)
        except (*STORE_FAILURES, sqlite3.Error, OSError) as exc:
            raise AuthorityRefusal("storage_unavailable") from exc
        if status.kind == "valid":
            raise AuthorityRefusal(
                "admission_conflict",
                field="force_new",
                detail="cannot replace receipt-bound local route",
            )
        if status.kind == "retired":
            raise AuthorityRefusal("not_found")
        if status.kind == "refused":
            raise AuthorityRefusal("storage_unavailable")
        routing_store = self._routing_persistence
        if routing_store is not None:
            cold_scope = cold_routing_scope(self._routing_scope())
            try:
                cold_raw = routing_store.routing.load_routing_entry(
                    session_key, routing_scope=cold_scope,
                )
            except (*STORE_FAILURES, sqlite3.Error, OSError) as exc:
                raise AuthorityRefusal("storage_unavailable") from exc
            if cold_raw is not None:
                raise AuthorityRefusal("storage_unavailable")

    def _resolve_cold_local_route(
        self,
        session_key: str,
        *,
        source: Optional[SessionSource] = None,
        promote: bool = False,
        fail_closed: bool = False,
    ) -> Optional[SessionEntry]:
        """Resolve a local DM route absent from hot ``_entries`` against owning authority + cold scope.

        Always called WITHOUT holding ``self._lock`` or ``self._save_lock``.
        When ``fail_closed=True`` (used by ``get_or_create_session``), retired, refused, orphaned,
        or storage-unavailable bindings raise ``AuthorityRefusal`` instead of falling through to
        recovery or minting a replacement ID.
        """
        owner_sid = _parse_local_dm_owner_id(session_key)
        if owner_sid is None:
            return None
        if self._pinned_db() is None:
            return None
        owner_store = self._persistence_for_key(session_key)
        if owner_store is None:
            if fail_closed:
                raise AuthorityRefusal("storage_unavailable")
            return None
        bindings = getattr(owner_store, "bindings", None)
        status_fn = getattr(bindings, "local_binding_status", None)
        if not callable(status_fn):
            if fail_closed:
                raise AuthorityRefusal("storage_unavailable")
            return None
        try:
            status = status_fn(owner_sid, route=session_key)
        except (*STORE_FAILURES, sqlite3.Error, OSError) as exc:
            if fail_closed:
                raise AuthorityRefusal("storage_unavailable") from exc
            return None

        if status.kind == "retired":
            if fail_closed:
                raise AuthorityRefusal("not_found")
            return None
        if status.kind == "refused":
            if fail_closed:
                raise AuthorityRefusal("storage_unavailable")
            return None

        routing_store = self._routing_persistence
        hot_scope = self._routing_scope()
        cold_scope = cold_routing_scope(hot_scope)

        if status.kind == "absent":
            if fail_closed and routing_store is not None:
                try:
                    cold_raw = routing_store.routing.load_routing_entry(
                        session_key, routing_scope=cold_scope,
                    )
                except (*STORE_FAILURES, sqlite3.Error, OSError) as exc:
                    raise AuthorityRefusal("storage_unavailable") from exc
                if cold_raw is not None:
                    raise AuthorityRefusal("storage_unavailable")
            return None

        target_id = str(status.target_id or "")
        if not target_id:
            if fail_closed:
                raise AuthorityRefusal("storage_unavailable")
            return None
        lineage = status.lineage or (target_id,)

        if not promote:
            return self._read_cold_local_route(
                session_key, status, target_id, lineage,
                routing_store=routing_store, cold_scope=cold_scope,
                source=source, fail_closed=fail_closed,
            )

        return self._promote_cold_local_route(
            session_key, status, target_id, lineage,
            routing_store=routing_store, hot_scope=hot_scope, cold_scope=cold_scope,
            source=source, fail_closed=fail_closed,
        )

    def _read_cold_local_route(
        self,
        session_key: str,
        status,
        target_id: str,
        lineage: tuple[str, ...],
        *,
        routing_store,
        cold_scope: str,
        source: Optional[SessionSource],
        fail_closed: bool,
    ) -> Optional[SessionEntry]:
        """Read-only lookup of a validated cold local route (no promotion, no locks)."""
        retired_probe = json.dumps({"session_id": target_id})
        if routing_store is not None:
            try:
                if routing_store.routing.route_retired(session_key, retired_probe):
                    if fail_closed:
                        raise AuthorityRefusal("not_found")
                    return None
                cold_raw = routing_store.routing.load_routing_entry(
                    session_key, routing_scope=cold_scope,
                )
            except AuthorityRefusal:
                raise
            except (*STORE_FAILURES, sqlite3.Error, OSError) as exc:
                if fail_closed:
                    raise AuthorityRefusal("storage_unavailable") from exc
                return None
            if cold_raw is not None:
                entry = self._routing_entry_from_json(session_key, cold_raw)
                if entry is not None and entry.session_id in lineage:
                    if entry.session_id != target_id:
                        entry.session_id = target_id
                    return entry
        entry = self._build_entry_from_binding_status(session_key, status, source=source)
        if entry is None and fail_closed:
            raise AuthorityRefusal("storage_unavailable")
        return entry

    def _promote_cold_local_route(
        self,
        session_key: str,
        status,
        target_id: str,
        lineage: tuple[str, ...],
        *,
        routing_store,
        hot_scope: str,
        cold_scope: str,
        source: Optional[SessionSource],
        fail_closed: bool,
    ) -> Optional[SessionEntry]:
        """Promote a validated cold local route into hot SQLite scope and in-memory ``_entries``."""
        self._ensure_loaded()
        with self._lock:
            self._ensure_loaded_locked()
            existing = self._entries.get(session_key)
            if existing is not None:
                return existing

        if routing_store is None:
            if fail_closed:
                raise AuthorityRefusal("storage_unavailable")
            return None

        fallback_entry = self._build_entry_from_binding_status(
            session_key, status, source=source,
        )
        fallback_json = json.dumps(fallback_entry.to_dict()) if fallback_entry is not None else None
        entry: Optional[SessionEntry] = None
        try:
            with self._lazy("_save_lock", threading.Lock):
                res = routing_store.routing.promote_routing_entry(
                    session_key,
                    hot_scope=hot_scope,
                    cold_scope=cold_scope,
                    fallback_entry_json=fallback_json,
                )
                if res.status == "retired":
                    if fail_closed:
                        raise AuthorityRefusal("not_found")
                    return None
                if res.status != "promoted" or res.entry_json is None:
                    if fail_closed:
                        raise AuthorityRefusal("storage_unavailable")
                    return None
                needs_rewrite = False
                candidate = self._routing_entry_from_json(session_key, res.entry_json)
                if candidate is not None and candidate.session_id in lineage:
                    entry = candidate
                    if entry.session_id != target_id:
                        entry.session_id = target_id
                        needs_rewrite = True
                else:
                    if fallback_entry is None:
                        if fail_closed:
                            raise AuthorityRefusal("storage_unavailable")
                        return None
                    entry = fallback_entry
                    needs_rewrite = True
                entry_dict = entry.to_dict()
                entry_json = json.dumps(entry_dict)
                if needs_rewrite:
                    retired, _ = routing_store.routing.save_routing_edits(
                        {session_key: entry_json},
                        set(),
                        {session_key: target_id},
                        routing_scope=hot_scope,
                        mirror=False,
                    )
                    if session_key in retired:
                        if fail_closed:
                            raise AuthorityRefusal("not_found")
                        return None
                self._lazy("_routing_baseline", dict)[session_key] = entry_dict
                getattr(self, "_routing_original", {}).pop(session_key, None)
                getattr(self, "_cold_demoted_entries", {}).pop(session_key, None)
                self._lazy("_cold_promoted_pending", dict)[session_key] = (entry_json, None)
        except AuthorityRefusal:
            raise
        except (*STORE_FAILURES, sqlite3.Error, OSError) as exc:
            if fail_closed:
                raise AuthorityRefusal("storage_unavailable") from exc
            logger.debug("gateway.session: cold route promotion failed for %s: %s", session_key, exc)
            return None

        # Publish into _entries strictly AFTER releasing _save_lock (lock-order invariant).
        with self._lock:
            existing = self._entries.get(session_key)
            if existing is not None:
                published = existing
            else:
                self._entries[session_key] = published = entry
                self._bump_route_epoch_locked(session_key)
            pub_gen = getattr(self, "_routing_generation", 0)

        with self._lazy("_save_lock", threading.Lock):
            pending = getattr(self, "_cold_promoted_pending", None)
            if pending and session_key in pending:
                rec = pending[session_key]
                if rec[1] is None:
                    if getattr(self, "_persisted_routing_generation", 0) >= pub_gen:
                        pending.pop(session_key, None)
                    else:
                        pending[session_key] = (rec[0], pub_gen)
        return published

    def _delete_cold_routes_for_session_id(self, session_id: str) -> int:
        """Delete any cold-scope routing rows pointing to *session_id* (outside ``_lock``)."""
        routing_store = self._routing_persistence
        if not session_id or routing_store is None:
            return 0
        cold_scope = cold_routing_scope(self._routing_scope())
        removed = 0
        seen: set[str] = set()
        try:
            with self._lazy("_save_lock", threading.Lock):
                while True:
                    cold_key = routing_store.routing.routing_key_for_session(
                        session_id, routing_scope=cold_scope,
                    )
                    if not cold_key or cold_key in seen:
                        break
                    seen.add(cold_key)
                    routing_store.routing.save_routing_edits(
                        {}, {cold_key}, {}, routing_scope=cold_scope, mirror=False,
                    )
                    getattr(self, "_cold_demoted_entries", {}).pop(cold_key, None)
                    removed += 1
        except (*STORE_FAILURES, sqlite3.Error, OSError) as exc:
            logger.debug("gateway.session: cold-route removal failed for %s: %s", session_id, exc)
        return removed

    def _is_receipt_protected_for_prune(self, key: str, entry: Optional[SessionEntry] = None) -> bool:
        """True if *key* is a local DM backed by an authority receipt (or unreadable/refused DB)."""
        owner_sid = _parse_local_dm_owner_id(key)
        if owner_sid is None or self._pinned_db() is None:
            return False
        owner_store = self._persistence_for_key(key)
        if owner_store is None:
            return True  # fail closed
        try:
            status = owner_store.bindings.local_binding_status(owner_sid, route=key)
        except (*STORE_FAILURES, sqlite3.Error, OSError):
            return True  # fail closed
        return status.kind in ("valid", "refused")

    def _collect_cold_demotion_candidates(
        self,
        cursor: Optional[str],
        checked_keys: set[str],
        inflight: set[str],
        cutoff_epoch: float,
        batch_size: int,
    ) -> tuple[list[tuple[str, Any, str, str, int, dict[str, Any]]], Optional[str], bool, bool]:
        """Step 1 (under ``_lock`` only, pure RAM): snapshot up to *batch_size* idle local candidates.

        Scans keys in sorted order strictly after *cursor* so ineligible entries at the front of the
        index can never starve eligible entries behind them.
        Returns ``(candidates, next_cursor, more_unchecked, aborted)``.
        """
        candidates: list[tuple[str, Any, str, str, int, dict[str, Any]]] = []
        next_cursor = cursor
        more_unchecked = False
        self._ensure_loaded()
        with self._lock:
            self._ensure_loaded_locked()
            if getattr(self, "_routing_db_loaded", None) is False or getattr(self, "_pending_routing_edits", {}):
                return [], cursor, False, True
            epochs = self._lazy("_route_epochs", dict)
            rows_pending = getattr(self, "_rows_pending", ())
            keys = sorted(self._entries.keys())
            for key in keys:
                if cursor is not None and key <= cursor:
                    continue
                if key in checked_keys:
                    next_cursor = key
                    continue
                entry = self._entries.get(key)
                if entry is None:
                    next_cursor = key
                    continue
                owner_sid = _parse_local_dm_owner_id(key)
                if owner_sid is None or self._is_candidate_active_in_memory(
                    key, entry, owner_sid, rows_pending, inflight, cutoff_epoch,
                ):
                    checked_keys.add(key)
                    next_cursor = key
                    continue
                if len(candidates) >= batch_size:
                    more_unchecked = True
                    break
                checked_keys.add(key)
                next_cursor = key
                candidates.append((
                    key, entry, owner_sid, entry.session_id,
                    epochs.get(key, 0), entry.to_dict(),
                ))
        if not more_unchecked:
            next_cursor = None
        return candidates, next_cursor, more_unchecked, False

    @staticmethod
    def _is_candidate_active_in_memory(
        key: str, entry: Any, owner_sid: str, rows_pending: Any, inflight: set[str], cutoff_epoch: float,
    ) -> bool:
        return bool(
            entry.active_turn_token
            or entry.suspended
            or entry.resume_pending
            or entry.session_id in rows_pending
            or owner_sid in rows_pending
            or key in inflight
            or entry.updated_at.timestamp() > cutoff_epoch
        )

    def repoint_local_lineage_target(
        self,
        session_key: str,
        expected_session_id: str,
        new_session_id: str,
        *,
        lineage: Optional[Collection[str]] = None,
        expected_epoch: Optional[int] = None,
        only_if_idle: bool = False,
        inflight_lock: Optional[threading.Lock] = None,
        refresh_mirror: bool = True,
    ) -> Optional[tuple[Any, int, dict[str, Any]]]:
        """CAS-repoint a hot local DM route from a stale compression ancestor to its validated tip.

        Idempotent across split RAM-vs-persisted state: if RAM already names ``new_session_id``
        while the persisted baseline still names a validated ancestor (or is absent), persists the
        reconciled target. Preserves ``updated_at`` and all mutable route fields. Never holds
        ``_lock`` across SQLite I/O. When ``refresh_mirror`` is True and ``sessions.json`` is
        enabled, uses the structural save path so the fallback mirror reflects the identity change.
        """
        owner_sid = _parse_local_dm_owner_id(session_key)
        if (
            owner_sid is None
            or not expected_session_id
            or not new_session_id
            or expected_session_id == new_session_id
        ):
            return None
        self._ensure_loaded()
        inflight: set[str] = set()
        if only_if_idle:
            lock = inflight_lock or self._lazy("_inflight_lock", threading.Lock)
            with lock:
                inflight = set(self._lazy("_inflight_sessions", dict).keys())
            if session_key in inflight:
                return None
        allowed_from = {str(sid) for sid in lineage if sid} if lineage is not None else {expected_session_id}
        allowed_from.add(expected_session_id)
        with self._lock:
            self._ensure_loaded_locked()
            if only_if_idle and (
                getattr(self, "_routing_db_loaded", None) is False
                or getattr(self, "_pending_routing_edits", {})
            ):
                return None
            current = self._entries.get(session_key)
            if current is None:
                return None
            epochs = self._lazy("_route_epochs", dict)
            if expected_epoch is not None and epochs.get(session_key, 0) != expected_epoch:
                return None
            if only_if_idle:
                rows_pending = getattr(self, "_rows_pending", ())
                if (
                    current.active_turn_token
                    or current.suspended
                    or current.resume_pending
                    or current.session_id in rows_pending
                    or new_session_id in rows_pending
                    or owner_sid in rows_pending
                ):
                    return None
            if current.session_id == new_session_id:
                baseline = getattr(self, "_routing_baseline", None) or {}
                base_entry = baseline.get(session_key)
                base_sid = base_entry.get("session_id") if isinstance(base_entry, dict) else None
                if base_sid == new_session_id:
                    return None
                if base_sid is not None and base_sid not in allowed_from:
                    return None
            elif current.session_id in allowed_from:
                current.session_id = new_session_id
            else:
                return None
            new_epoch = self._bump_route_epoch_locked(session_key)
            new_dict = current.to_dict()
        if refresh_mirror and getattr(self, "_write_sessions_json", True):
            self._save_entries()
        else:
            self._save_entry(session_key)
        return current, new_epoch, new_dict

    def _reset_stale_route_from_binding(
        self,
        session_key: str,
        expected_session_id: str,
        status: Any,
        *,
        expected_epoch: int,
        inflight_lock: threading.Lock,
    ) -> Optional[tuple[Any, int, dict[str, Any]]]:
        """Replace a stale pre-reset hot entry with the fresh post-reset receipt entry.

        Unlike compression repointing, a ``session_reset`` edge must NOT carry pre-reset
        overrides, prompt pins, metadata, or counters onto the reset child.
        """
        owner_sid = _parse_local_dm_owner_id(session_key)
        raw_entry = getattr(status, "entry", None)
        tip = str(getattr(status, "target_id", "") or "")
        if owner_sid is None or not tip or not isinstance(raw_entry, dict):
            return None
        from gateway.session import SessionEntry
        fresh_dict = dict(raw_entry)
        fresh_dict["session_id"] = tip
        fresh_dict["session_key"] = session_key
        fresh_entry = SessionEntry.from_dict(fresh_dict)
        with inflight_lock:
            if session_key in self._lazy("_inflight_sessions", dict):
                return None
        with self._lock:
            self._ensure_loaded_locked()
            if getattr(self, "_routing_db_loaded", None) is False or getattr(self, "_pending_routing_edits", {}):
                return None
            current = self._entries.get(session_key)
            if current is None or current.session_id != expected_session_id:
                return None
            epochs = self._lazy("_route_epochs", dict)
            if epochs.get(session_key, 0) != expected_epoch:
                return None
            rows_pending = getattr(self, "_rows_pending", ())
            if (
                current.active_turn_token
                or current.suspended
                or current.resume_pending
                or current.session_id in rows_pending
                or tip in rows_pending
                or owner_sid in rows_pending
            ):
                return None
            if fresh_entry.origin is None:
                fresh_entry.origin = current.origin
            self._entries[session_key] = fresh_entry
            new_epoch = self._bump_route_epoch_locked(session_key)
            new_dict = fresh_entry.to_dict()
        self._save_entry(session_key)
        return fresh_entry, new_epoch, new_dict

    def _sync_hot_entry_for_demotion(
        self,
        session_key: str,
        entry_obj: Any,
        owner_sid: str,
        *,
        expected_epoch: int,
        inflight_lock: threading.Lock,
    ) -> Optional[tuple[Any, int, dict[str, Any]]]:
        """Persist an untouched eligible RAM-only or split-state entry to hot SQLite before CAS demotion."""
        with inflight_lock:
            if session_key in self._lazy("_inflight_sessions", dict):
                return None
        with self._lock:
            self._ensure_loaded_locked()
            if getattr(self, "_routing_db_loaded", None) is False or getattr(self, "_pending_routing_edits", {}):
                return None
            current = self._entries.get(session_key)
            if current is not entry_obj:
                return None
            epochs = self._lazy("_route_epochs", dict)
            if epochs.get(session_key, 0) != expected_epoch:
                return None
            rows_pending = getattr(self, "_rows_pending", ())
            if (
                current.active_turn_token
                or current.suspended
                or current.resume_pending
                or current.session_id in rows_pending
                or owner_sid in rows_pending
            ):
                return None
            new_epoch = self._bump_route_epoch_locked(session_key)
            new_dict = current.to_dict()
        self._save_entry(session_key)
        return current, new_epoch, new_dict

    def _filter_cold_demotion_eligible(
        self,
        candidates: list[tuple[str, Any, str, str, int, dict[str, Any]]],
        cutoff_epoch: float,
        sources: frozenset[str],
        inflight_lock: threading.Lock,
        *,
        routing_store: Any = None,
        hot_scope: Optional[str] = None,
        repaired_out: Optional[list[bool]] = None,
    ) -> list[tuple[str, Any, str, int, dict[str, Any], str]]:
        """Step 2 (no locks held): verify runtime callbacks and owning profile DB eligibility."""
        eligible: list[tuple[str, Any, str, int, dict[str, Any], str]] = []
        rstore = routing_store if routing_store is not None else self._routing_persistence
        hscope = hot_scope if hot_scope is not None else self._routing_scope()
        for key, entry_obj, owner_sid, target_sid, epoch_0, expected_dict in candidates:
            if self._has_active_processes_safe(key, context="cold_demote"):
                continue
            if self._is_route_pinned_safe(key, owner_sid):
                continue
            with inflight_lock:
                if key in self._lazy("_inflight_sessions", dict):
                    continue
            owner_store = self._persistence_for_key(key)
            if owner_store is None:
                continue
            repoint_mode: Optional[str] = None
            repointed_tip: Optional[str] = None
            repointed_lineage: Optional[tuple[str, ...]] = None
            reset_status: Any = None
            try:
                ok = owner_store.bindings.local_demotion_eligible(
                    owner_sid,
                    route=key,
                    expected_target_id=target_sid,
                    ended_before=cutoff_epoch,
                    allowed_sources=sources,
                )
                if not ok:
                    status = owner_store.bindings.local_binding_status(owner_sid, route=key)
                    if (
                        status.kind == "valid"
                        and status.target_id
                        and str(status.target_id) != target_sid
                        and target_sid in (status.lineage or ())
                    ):
                        tip = str(status.target_id)
                        lineage = tuple(str(sid) for sid in (status.lineage or ()))
                        if owner_store.bindings.local_demotion_eligible(
                            owner_sid,
                            route=key,
                            expected_target_id=tip,
                            ended_before=cutoff_epoch,
                            allowed_sources=sources,
                        ):
                            comp_ancestors = compression_ancestor_chain(owner_store, tip, lineage)
                            ok = True
                            repointed_tip = tip
                            if target_sid in comp_ancestors:
                                repoint_mode = "compress"
                                repointed_lineage = tuple(comp_ancestors)
                            else:
                                repoint_mode = "reset"
                                reset_status = status
            except (*STORE_FAILURES, sqlite3.Error, OSError) as exc:
                logger.debug("gateway.session: cold demotion check failed for %s: %s", key, exc)
                ok = False
            if not ok:
                continue
            if repoint_mode == "compress" and repointed_tip is not None:
                try:
                    repointed = self.repoint_local_lineage_target(
                        key,
                        target_sid,
                        repointed_tip,
                        lineage=repointed_lineage,
                        expected_epoch=epoch_0,
                        only_if_idle=True,
                        inflight_lock=inflight_lock,
                        refresh_mirror=False,
                    )
                except (*STORE_FAILURES, sqlite3.Error, OSError) as exc:
                    logger.debug("gateway.session: stale-ancestor repoint failed for %s: %s", key, exc)
                    repointed = None
                if repointed is None:
                    continue
                entry_obj, epoch_0, expected_dict = repointed
                if repaired_out is not None:
                    repaired_out.append(True)
            elif repoint_mode == "reset" and reset_status is not None:
                try:
                    repointed = self._reset_stale_route_from_binding(
                        key,
                        target_sid,
                        reset_status,
                        expected_epoch=epoch_0,
                        inflight_lock=inflight_lock,
                    )
                except (*STORE_FAILURES, sqlite3.Error, OSError) as exc:
                    logger.debug("gateway.session: stale-reset rebuild failed for %s: %s", key, exc)
                    repointed = None
                if repointed is None:
                    continue
                entry_obj, epoch_0, expected_dict = repointed
                if repaired_out is not None:
                    repaired_out.append(True)
            elif rstore is not None:
                # Reconcile RAM-only eligible routes (e.g. fresh cron / post-demotion recover)
                # and split state (RAM already names validated tip, hot SQLite still names ancestor).
                try:
                    persisted_raw = rstore.routing.load_routing_entry(key, routing_scope=hscope)
                except (*STORE_FAILURES, sqlite3.Error, OSError) as exc:
                    logger.debug("gateway.session: hot routing read failed for %s: %s", key, exc)
                    continue
                needs_sync = persisted_raw is None
                if not needs_sync and persisted_raw is not None:
                    try:
                        persisted_dict = json.loads(persisted_raw)
                    except (TypeError, ValueError):
                        persisted_dict = None
                    persisted_sid = persisted_dict.get("session_id") if isinstance(persisted_dict, dict) else None
                    if persisted_sid and persisted_sid != target_sid:
                        try:
                            status = owner_store.bindings.local_binding_status(owner_sid, route=key)
                            if (
                                status.kind == "valid"
                                and str(status.target_id or "") == target_sid
                                and persisted_sid in (status.lineage or ())
                            ):
                                needs_sync = True
                        except (*STORE_FAILURES, sqlite3.Error, OSError):
                            needs_sync = False
                if needs_sync:
                    try:
                        synced = self._sync_hot_entry_for_demotion(
                            key,
                            entry_obj,
                            owner_sid,
                            expected_epoch=epoch_0,
                            inflight_lock=inflight_lock,
                        )
                    except (*STORE_FAILURES, sqlite3.Error, OSError) as exc:
                        logger.debug("gateway.session: hot entry sync failed for %s: %s", key, exc)
                        synced = None
                    if synced is None:
                        continue
                    entry_obj, epoch_0, expected_dict = synced
                    if repaired_out is not None:
                        repaired_out.append(True)
            eligible.append((
                key, entry_obj, owner_sid, epoch_0, expected_dict, json.dumps(expected_dict),
            ))
        return eligible

    def _commit_cold_demotion_batch(
        self,
        routing_store: Any,
        eligible: list[tuple[str, Any, str, int, dict[str, Any], str]],
        hot_scope: str,
        cold_scope: str,
    ) -> set[str]:
        """Step 3 (under ``_save_lock`` ONLY, NO ``_lock``): atomic CAS hot -> cold move in launch DB."""
        with self._lazy("_save_lock", threading.Lock):
            if getattr(self, "_pending_routing_edits", {}) or getattr(self, "_routing_db_loaded", None) is False:
                return set()
            baseline = getattr(self, "_routing_baseline", None) or {}
            originals = getattr(self, "_routing_original", None) or {}
            expected_json_by_key: dict[str, str] = {}
            for key, _, _, _, expected_dict, entry_json in eligible:
                if key in baseline and baseline[key] != expected_dict:
                    continue
                expected_json_by_key[key] = originals.get(key) or entry_json
            if not expected_json_by_key:
                return set()
            demoted = routing_store.routing.demote_routing_entries(
                expected_json_by_key, hot_scope=hot_scope, cold_scope=cold_scope,
            )
            if demoted:
                caches = (
                    getattr(self, "_routing_baseline", None),
                    getattr(self, "_fast_persisted_entries", None),
                    getattr(self, "_routing_original", None),
                    getattr(self, "_routing_repairs", None),
                )
                cold_demoted = self._lazy("_cold_demoted_entries", dict)
                for key in demoted:
                    for cache in caches:
                        if cache is not None:
                            cache.pop(key, None)
                    cold_demoted[key] = None
            return demoted

    def _finalize_cold_demotion_batch(
        self,
        eligible: list[tuple[str, Any, str, int, dict[str, Any], str]],
        demoted: set[str],
        inflight_lock: threading.Lock,
    ) -> int:
        """Step 4: re-check callbacks outside ``_lock``, guarded pop under ``_lock``, re-persist races."""
        newly_blocked = {
            key for key, _, owner_sid, _, _, _ in eligible
            if key in demoted and (
                self._has_active_processes_safe(key, context="cold_demote")
                or self._is_route_pinned_safe(key, owner_sid)
            )
        }
        popped_keys: list[str] = []
        re_persist_keys: list[str] = []
        with self._lock:
            with inflight_lock:
                inflight_now = set(self._lazy("_inflight_sessions", dict).keys())
            epochs = self._lazy("_route_epochs", dict)
            rows_pending = getattr(self, "_rows_pending", ())
            entry_snapshots = getattr(self, "_entry_snapshots", None)
            for key, entry_obj, owner_sid, epoch_0, expected_dict, _ in eligible:
                if key not in demoted:
                    continue
                current = self._entries.get(key)
                if current is None:
                    continue
                mutated = (
                    current is not entry_obj
                    or epochs.get(key, 0) != epoch_0
                    or key in newly_blocked
                    or key in inflight_now
                    or current.active_turn_token
                    or current.suspended
                    or current.resume_pending
                    or current.session_id in rows_pending
                    or owner_sid in rows_pending
                    or current.to_dict() != expected_dict
                )
                if mutated:
                    re_persist_keys.append(key)
                else:
                    self._entries.pop(key, None)
                    if entry_snapshots is not None:
                        entry_snapshots.pop(key, None)
                    self._drop_route_epoch_locked(key)
                    popped_keys.append(key)
            popped_gen = (
                self._next_routing_generation_locked()
                if popped_keys
                else getattr(self, "_routing_generation", 0)
            )

        self._record_cold_demotion_pop_generations(demoted, popped_keys, popped_gen)
        for key in re_persist_keys:
            self._save_entry(key)
        return len(popped_keys)

    def _record_cold_demotion_pop_generations(
        self, demoted: set[str], popped_keys: list[str], popped_gen: int,
    ) -> None:
        """Stamp ``popped_gen`` on popped keys and immediately clear unpopped keys from ``_cold_demoted_entries``."""
        with self._lazy("_save_lock", threading.Lock):
            cold_demoted = getattr(self, "_cold_demoted_entries", None)
            if not cold_demoted:
                return
            persisted_gen = getattr(self, "_persisted_routing_generation", 0)
            popped_set = set(popped_keys)
            for key in popped_keys:
                if key in cold_demoted and cold_demoted[key] is None:
                    if persisted_gen >= popped_gen:
                        cold_demoted.pop(key, None)
                    else:
                        cold_demoted[key] = popped_gen
            for key in demoted:
                if key not in popped_set:
                    cold_demoted.pop(key, None)

    def demote_cold_local_routes(
        self,
        max_age_seconds: int,
        *,
        batch_size: int = 64,
        max_batches: int = 32,
        allowed_sources: Optional[Collection[str]] = None,
    ) -> int:
        """Move eligible inactive local DM routes from hot scope into ``cold:<scope>``.

        Strictly follows the 4-step batch protocol (never holds ``_lock`` during I/O, never
        acquires ``_lock`` while holding ``_save_lock``). Returns the total number of routes
        demoted in this sweep.
        """
        self._cold_demote_has_backlog = False
        if not max_age_seconds or max_age_seconds <= 0 or batch_size <= 0 or max_batches <= 0:
            return 0
        sources = _COLD_ELIGIBLE_LOCAL_SOURCES if allowed_sources is None else frozenset(allowed_sources)
        routing_store = self._routing_persistence
        if not sources or routing_store is None:
            return 0

        self._ensure_loaded()
        if getattr(self, "_routing_db_loaded", None) is False or getattr(self, "_pending_routing_edits", {}):
            return 0

        hot_scope = self._routing_scope()
        cold_scope = cold_routing_scope(hot_scope)
        cutoff_epoch = time.time() - float(max_age_seconds)
        inflight_lock = self._lazy("_inflight_lock", threading.Lock)
        checked_keys: set[str] = set()
        cursor: Optional[str] = getattr(self, "_cold_demote_cursor", None)
        total_demoted = 0
        repaired_out: list[bool] = []
        write_batches = 0
        inspected = 0
        max_inspected = max(batch_size * max_batches * 4, 256)
        more_unchecked = False

        while write_batches < max_batches and inspected < max_inspected:
            with inflight_lock:
                inflight = set(self._lazy("_inflight_sessions", dict).keys())
            candidates, next_cursor, more_unchecked, aborted = self._collect_cold_demotion_candidates(
                cursor, checked_keys, inflight, cutoff_epoch, batch_size,
            )
            if aborted:
                more_unchecked = False
                break
            cursor = next_cursor
            if not candidates:
                if not more_unchecked:
                    cursor = None
                break
            inspected += len(candidates)

            eligible = self._filter_cold_demotion_eligible(
                candidates,
                cutoff_epoch,
                sources,
                inflight_lock,
                routing_store=routing_store,
                hot_scope=hot_scope,
                repaired_out=repaired_out,
            )
            if not eligible:
                if not more_unchecked:
                    cursor = None
                    break
                continue

            demoted = self._commit_cold_demotion_batch(routing_store, eligible, hot_scope, cold_scope)
            if demoted:
                total_demoted += self._finalize_cold_demotion_batch(eligible, demoted, inflight_lock)
            write_batches += 1
            if not more_unchecked:
                cursor = None
                break

        self._cold_demote_cursor = cursor if more_unchecked else None
        if (total_demoted > 0 or repaired_out) and getattr(self, "_write_sessions_json", True):
            self._save_entries()
        if total_demoted > 0:
            logger.info(
                "SessionStore demoted %d inactive local routing entr%s to cold scope",
                total_demoted, "y" if total_demoted == 1 else "ies",
            )
        self._cold_demote_has_backlog = bool(more_unchecked)
        return total_demoted
