"""Dedicated standalone SQLite store for ``delivery_ledger.db``.

Lives inside ``persistence/sqlite/gateway/`` so application code (``gateway/delivery_ledger.py``)
reaches it strictly through ``persistence_assembly`` (satisfying ``check_backend_imports.py``)
and profile housekeeping (``persistence/sqlite/housekeeping/profile_identity.py``) can rekey/purge
``delivery_ledger.db`` intra-layer without importing ``gateway``.
"""

from __future__ import annotations

import contextlib
import logging
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional, TypeVar

from ._delivery_ledger import (
    LEDGER_PATIENCE_S,
    DeliveryObligationVerbs,
    _ensure_obligations_table,
)

logger = logging.getLogger(__name__)
_T = TypeVar("_T")

LEDGER_DB_FILENAME = "delivery_ledger.db"
_LEGACY_DRAIN_META_KEY = "legacy_state_db_drained"

_LEDGER_STORES_LOCK = threading.Lock()
_LEDGER_STORES: dict[Path, _DedicatedLedgerStore] = {}

_MIGRATE_COLUMNS = (
    "obligation_id",
    "session_key",
    "platform",
    "chat_id",
    "thread_id",
    "content",
    "state",
    "attempts",
    "created_at",
    "updated_at",
    "owner_pid",
    "owner_started_at",
    "last_error",
    "adapter_profile",
)


def ledger_db_path(home: Path) -> Path:
    return Path(home) / LEDGER_DB_FILENAME


class _DedicatedLedgerStore:
    """Tiny, self-contained SQLite store for ``delivery_ledger.db`` that implements the
    ``_ledger_setup`` / ``_ledger_write`` / ``_ledger_read`` surface expected by
    :class:`DeliveryObligationVerbs`, completely decoupled from ``state.db``."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._lock = threading.RLock()
        self._conn: Optional[sqlite3.Connection] = None
        self._file_inode: Optional[tuple[int, int]] = None
        self._setup_done: set[int] = set()
        self.coordination = _LedgerCoordinationFacade(self)

    def _current_inode(self) -> Optional[tuple[int, int]]:
        try:
            st = os.stat(self.db_path)
            return (st.st_dev, st.st_ino)
        except OSError:
            return None

    def _ensure_conn(self) -> sqlite3.Connection:
        if self._conn is not None:
            cur_inode = self._current_inode()
            if cur_inode is None or (self._file_inode is not None and cur_inode != self._file_inode):
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None
                self._setup_done.clear()
        if self._conn is None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            if self.db_path.is_symlink():
                raise PermissionError(f"Refusing to open symlinked delivery ledger {self.db_path}")
            if not self.db_path.exists():
                flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
                fd = os.open(str(self.db_path), flags, 0o600)
                os.close(fd)
            try:
                os.chmod(self.db_path, 0o600)
            except OSError:
                pass
            conn = sqlite3.connect(
                str(self.db_path),
                timeout=LEDGER_PATIENCE_S,
                check_same_thread=False,
                isolation_level=None,
            )
            conn.row_factory = sqlite3.Row
            conn.execute(f"PRAGMA busy_timeout = {int(LEDGER_PATIENCE_S * 1000)}")
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
            conn.execute("PRAGMA temp_store = MEMORY")
            for sidecar in (f"{self.db_path}-wal", f"{self.db_path}-shm"):
                if os.path.exists(sidecar) and not os.path.islink(sidecar):
                    try:
                        os.chmod(sidecar, 0o600)
                    except OSError:
                        pass
            conn.execute(
                "CREATE TABLE IF NOT EXISTS ledger_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS migrated_legacy_ids (obligation_id TEXT PRIMARY KEY, migrated_at REAL NOT NULL)"
            )
            self._conn = conn
            self._file_inode = self._current_inode()
            self._setup_done.clear()
        return self._conn

    def _ledger_setup(self, fn: Callable[[sqlite3.Connection], Any]) -> None:
        key = id(fn)
        with self._lock:
            conn = self._ensure_conn()
            if key in self._setup_done:
                return
            conn.execute("BEGIN IMMEDIATE")
            try:
                fn(conn)
                conn.execute("COMMIT")
            except BaseException:
                try:
                    conn.execute("ROLLBACK")
                except Exception:
                    pass
                raise
            self._setup_done.add(key)

    def _ledger_write(self, fn: Callable[[sqlite3.Connection], _T]) -> _T:
        with self._lock:
            conn = self._ensure_conn()
            conn.execute("BEGIN IMMEDIATE")
            try:
                result = fn(conn)
                conn.execute("COMMIT")
                return result
            except BaseException:
                try:
                    conn.execute("ROLLBACK")
                except Exception:
                    pass
                raise

    def _ledger_read(self, fn: Callable[[sqlite3.Connection], _T]) -> _T:
        with self._lock:
            conn = self._ensure_conn()
            return fn(conn)

    # Helpers preserved for tests that inspect the ledger directly.
    def _execute_write(self, fn: Callable[[sqlite3.Connection], _T]) -> _T:
        return self._ledger_write(fn)

    @contextlib.contextmanager
    def _read_ctx(self):
        with self._lock:
            yield self._ensure_conn()

    def _read_one(self, sql: str, params: tuple[Any, ...] = ()) -> Any:
        return self._ledger_read(lambda c: c.execute(sql, params).fetchone())

    def _read_all(self, sql: str, params: tuple[Any, ...] = ()) -> list[Any]:
        return self._ledger_read(lambda c: c.execute(sql, params).fetchall())

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None
                self._setup_done.clear()

    def __enter__(self) -> _DedicatedLedgerStore:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None


class _LedgerCoordinationFacade(DeliveryObligationVerbs):
    """Wraps :class:`_DedicatedLedgerStore` with the exact :class:`DeliveryObligationVerbs` API."""

    def __init__(self, store: _DedicatedLedgerStore) -> None:
        self._store = store

    def _ledger_setup(self, fn):
        return self._store._ledger_setup(fn)

    def _ledger_write(self, fn):
        return self._store._ledger_write(fn)

    def _ledger_read(self, fn):
        return self._store._ledger_read(fn)


def get_dedicated_ledger_store(home: Path) -> _DedicatedLedgerStore:
    target = ledger_db_path(home).resolve()
    with _LEDGER_STORES_LOCK:
        store = _LEDGER_STORES.get(target)
        if store is None:
            store = _DedicatedLedgerStore(target)
            _LEDGER_STORES[target] = store
        return store


def close_dedicated_ledger_stores() -> None:
    """Close and clear all cached standalone delivery_ledger.db connections."""
    with _LEDGER_STORES_LOCK:
        stores = list(_LEDGER_STORES.values())
        _LEDGER_STORES.clear()
    for store in stores:
        store.close()


def drain_legacy_state_db(home: Path) -> int:
    """One-time boot drain: move any pending/attempting/failed ``delivery_obligations`` rows
    from legacy ``<home>/state.db`` into standalone ``<home>/delivery_ledger.db``.

    Idempotent & crash-safe:
    - Skips immediately once ``ledger_meta['legacy_state_db_drained']`` is recorded.
    - Deduplicates both by ``migrated_legacy_ids`` tombstones AND by ``(session_key, platform,
      chat_id, content)`` so even if a transient lock caused crash-marker adoption to insert a
      fresh obligation before this drain succeeded, the same reply is never delivered twice.
    """
    store = get_dedicated_ledger_store(home)
    store._ledger_setup(_ensure_obligations_table)
    already = store._ledger_read(
        lambda c: c.execute(
            "SELECT value FROM ledger_meta WHERE key = ?", (_LEGACY_DRAIN_META_KEY,)
        ).fetchone()
    )
    if already is not None:
        return 0

    legacy_path = Path(home) / "state.db"
    if not legacy_path.exists():
        store._ledger_write(
            lambda c: c.execute(
                "INSERT OR REPLACE INTO ledger_meta (key, value) VALUES (?, ?)",
                (_LEGACY_DRAIN_META_KEY, f"no-legacy-db:{time.time():.0f}"),
            )
        )
        return 0

    drained = 0
    legacy_conn: Optional[sqlite3.Connection] = None
    try:
        legacy_conn = sqlite3.connect(str(legacy_path), timeout=LEDGER_PATIENCE_S)
        legacy_conn.row_factory = sqlite3.Row
        legacy_conn.execute(f"PRAGMA busy_timeout = {int(LEDGER_PATIENCE_S * 1000)}")
        has_table = legacy_conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='delivery_obligations'"
        ).fetchone()
        if not has_table:
            store._ledger_write(
                lambda c: c.execute(
                    "INSERT OR REPLACE INTO ledger_meta (key, value) VALUES (?, ?)",
                    (_LEGACY_DRAIN_META_KEY, f"no-legacy-table:{time.time():.0f}"),
                )
            )
            return 0

        existing_cols = {
            row[1] for row in legacy_conn.execute("PRAGMA table_info(delivery_obligations)").fetchall()
        }
        select_exprs = [col if col in existing_cols else f"NULL AS {col}" for col in _MIGRATE_COLUMNS]
        rows = legacy_conn.execute(
            f"SELECT {', '.join(select_exprs)} FROM delivery_obligations "
            "WHERE state IN ('pending', 'attempting', 'failed')"
        ).fetchall()
        if rows:
            already_migrated = {
                r[0] for r in store._ledger_read(
                    lambda c: c.execute("SELECT obligation_id FROM migrated_legacy_ids").fetchall()
                )
            }
            fresh_rows = [row for row in rows if row["obligation_id"] not in already_migrated]
            if fresh_rows:
                placeholders = ", ".join("?" for _ in _MIGRATE_COLUMNS)
                cols_sql = ", ".join(_MIGRATE_COLUMNS)
                migrated_at = time.time()

                def _insert_migrated(conn: sqlite3.Connection) -> int:
                    inserted = 0
                    for row in fresh_rows:
                        # Skip if an identical reply was already recorded (e.g. crash-marker adoption
                        # during a transient state.db lock) so we never deliver the same reply twice.
                        dup = conn.execute(
                            "SELECT 1 FROM delivery_obligations "
                            "WHERE session_key = ? AND platform = ? AND chat_id = ? AND content = ? "
                            "AND state IN ('pending', 'attempting', 'failed', 'delivered') LIMIT 1",
                            (row["session_key"], row["platform"], row["chat_id"], row["content"]),
                        ).fetchone()
                        if dup is None:
                            before = conn.total_changes
                            conn.execute(
                                f"INSERT OR IGNORE INTO delivery_obligations ({cols_sql}) VALUES ({placeholders})",
                                tuple(row[col] for col in _MIGRATE_COLUMNS),
                            )
                            inserted += conn.total_changes - before
                        conn.execute(
                            "INSERT OR IGNORE INTO migrated_legacy_ids (obligation_id, migrated_at) VALUES (?, ?)",
                            (row["obligation_id"], migrated_at),
                        )
                    return inserted

                drained = store._ledger_write(_insert_migrated)
            ids = [(row["obligation_id"],) for row in rows]
            try:
                with legacy_conn:
                    legacy_conn.executemany(
                        "DELETE FROM delivery_obligations WHERE obligation_id = ?", ids
                    )
            except Exception:
                logger.warning(
                    "Drained %d legacy delivery_obligations from %s into %s, "
                    "but deleting migrated rows from state.db failed; tombstones prevent double-delivery",
                    len(rows), legacy_path, store.db_path, exc_info=True,
                )
                return drained

        store._ledger_write(
            lambda c: c.execute(
                "INSERT OR REPLACE INTO ledger_meta (key, value) VALUES (?, ?)",
                (_LEGACY_DRAIN_META_KEY, f"drained:{drained}:{time.time():.0f}"),
            )
        )
        if drained:
            logger.info(
                "Drained %d legacy delivery obligation(s) from %s into standalone %s",
                drained, legacy_path, store.db_path,
            )
        return drained
    except Exception:
        logger.warning(
            "One-time drain of legacy delivery_obligations from %s failed (best effort)",
            legacy_path, exc_info=True,
        )
        return drained
    finally:
        if legacy_conn is not None:
            try:
                legacy_conn.close()
            except Exception:
                pass


def rekey_delivery_ledger_profile(home: Path, old_profile: str, new_profile: str) -> Optional[tuple[int, int]]:
    """Update ``adapter_profile`` and ``session_key`` namespace in ``<home>/delivery_ledger.db``
    when a profile is renamed. Returns ``None`` when ``delivery_ledger.db`` does not exist."""
    db_path = ledger_db_path(home)
    if not db_path.exists():
        return None
    old_ns, new_ns = f"agent:{old_profile}:", f"agent:{new_profile}:"
    ns_len = len(old_ns)
    store = get_dedicated_ledger_store(home)
    store._ledger_setup(_ensure_obligations_table)

    def _do(conn: sqlite3.Connection) -> tuple[int, int]:
        ap = conn.execute(
            "UPDATE delivery_obligations SET adapter_profile = ? WHERE adapter_profile = ?",
            (new_profile, old_profile),
        ).rowcount
        sk = conn.execute(
            "UPDATE delivery_obligations SET session_key = ? || substr(session_key, ?) "
            "WHERE substr(session_key, 1, ?) = ?",
            (new_ns, ns_len + 1, ns_len, old_ns),
        ).rowcount
        return ap, sk

    return store._ledger_write(_do)


def purge_delivery_ledger_profile(home: Path, profile: str) -> Optional[int]:
    """Abandon any non-terminal delivery obligations owned by *profile* in ``<home>/delivery_ledger.db``.
    Returns ``None`` when ``delivery_ledger.db`` does not exist."""
    db_path = ledger_db_path(home)
    if not db_path.exists():
        return None
    ns, ns_len = f"agent:{profile}:", len(f"agent:{profile}:")
    store = get_dedicated_ledger_store(home)
    store._ledger_setup(_ensure_obligations_table)

    def _do(conn: sqlite3.Connection) -> int:
        return conn.execute(
            "UPDATE delivery_obligations SET state='abandoned', updated_at=? "
            "WHERE (adapter_profile = ? OR substr(session_key, 1, ?) = ?) "
            "AND state NOT IN ('delivered', 'abandoned')",
            (time.time(), profile, ns_len, ns),
        ).rowcount

    return store._ledger_write(_do)
