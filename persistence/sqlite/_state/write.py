"""SessionDB write phases: local mutex patience and post-commit maintenance."""
from contextlib import contextmanager
import logging
import sqlite3
import sys
import threading
import time

logger = logging.getLogger("hermes_state")

# One holder line per database per window: under a real stall every queued writer times out at
# once, and N identical lines would bury the one that names the holder.
_OWNER_LOG_INTERVAL_S = 30.0
_owner_log_lock = threading.Lock()
_owner_logged_at: dict[str, float] = {}

# A waiter woken this long after its deadline did not wait: the whole machine stood still (memory
# exhausted, laptop asleep) and the holder could not finish either.
_STALL_S = 1.0


class WriterMutexTimeout(sqlite3.OperationalError):
    """The local writer is busy, not a damaged database or a provider failure.

    Carries SQLITE_BUSY so every caller that retries or defers on lock contention
    (``is_sqlite_lock_error``, ``classify_persistence_error`` -> ``"locked"``) treats it the same
    way; the type and the ``in-process`` wording tell it apart from a foreign SQLite writer, which
    surfaces as the ``another Hermes process held the state.db write lock`` error instead."""

    def __init__(self, message: str):
        super().__init__(message)
        self.sqlite_errorcode = sqlite3.SQLITE_BUSY
        self.sqlite_errorname = "SQLITE_BUSY"


_WRAPPER_NAMES = frozenset({"_write_sql", "_write_rowcount"})


def write_site(fn):
    """Where this write comes from, as code objects (no frame: locals are never retained): the
    caller of ``_execute_write`` (or of the generic ``_write_sql``/``_write_rowcount`` wrappers)
    and the write callback. Formatted only when a waiter has to name the holder."""
    caller = None
    try:
        frame = sys._getframe(2)  # 0: here, 1: _execute_write, 2: its caller
        if frame.f_code.co_name in _WRAPPER_NAMES and frame.f_back is not None:
            frame = frame.f_back
        caller = frame.f_code
    except ValueError:  # call stack shallower than expected: the callback alone names the write
        frame = None
    finally:
        frame = None
    return caller, getattr(fn, "__code__", None)


_READ_WRAPPER_NAMES = frozenset({"_read_ctx", "_read_ctx_gen", "_read_ctx_with_timeout", "__enter__", "_query_one", "_query_all", "_read_sql", "_read_one", "_read_all", "_read_retrying_ioerr"})


def read_site():
    """Where a writer-lock fallback read comes from, as a ``(caller, None)`` code-object tuple
    (same shape as ``write_site``; no frames retained)."""
    caller = None
    frame = None
    try:
        frame = sys._getframe(1)
        while frame is not None and frame.f_code.co_name in _READ_WRAPPER_NAMES:
            frame = frame.f_back
        if frame is not None:
            caller = frame.f_code
    except ValueError:
        caller = None
    finally:
        frame = None
    return caller, None


def _describe_code(code) -> str:
    module = (getattr(code, "co_filename", "") or "?").rsplit("/", 1)[-1].removesuffix(".py")
    return f"{module}:{getattr(code, 'co_qualname', None) or getattr(code, 'co_name', '?')}"


def describe_site(site) -> str:
    """``module:qualname`` of the recorded caller (and callback), or an explicit operation label:
    code locations only, never arguments."""
    if isinstance(site, str):
        return site or "?"
    if not isinstance(site, tuple):
        return "?"
    caller, callback = site
    parts = [_describe_code(code) for code in (caller, callback) if code is not None]
    return " -> ".join(parts) or "?"


def _acquire_by(lock, deadline) -> bool:
    """Take *lock* by *deadline*; time the machine stood still does not use up the patience.

    One more wait, as long as the wake was late and never longer than the first."""
    patience = max(0.0, deadline - time.monotonic())
    if lock.acquire(timeout=patience):
        return True
    late = time.monotonic() - deadline
    return late >= _STALL_S and lock.acquire(timeout=min(late, patience))


@contextmanager
def track_writer_mutex(lock, *, db=None, label=None, site=None):
    """Acquire ``lock`` and attribute the hold on ``db._writer_owner`` / ``db._last_writer_owner``
    so a waiter timing out on the writer mutex can name non-``_execute_write`` holders
    (checkpoints, FTS maintenance, VACUUM, close, meta reads) with their hold duration."""
    owner_site = label if label is not None else site
    with lock:
        acquired_at = time.monotonic()
        thread_name = threading.current_thread().name
        if db is not None:
            db._writer_owner = (thread_name, owner_site, acquired_at)
        try:
            yield
        finally:
            if db is not None:
                db._last_writer_owner = (thread_name, owner_site, acquired_at, time.monotonic())
                db._writer_owner = None


@contextmanager
def writer_mutex_until(lock, deadline, *, db=None, site=None):
    """Do not let an observation or lease renewal queue forever behind another writer.

    With ``db``, the holder (thread name, write callback, acquire time) is recorded on
    ``db._writer_owner`` while held, so a refused waiter can name it. Only code locations are
    recorded: no SQL, parameters or frame locals."""
    wait_started = time.monotonic()
    if not _acquire_by(lock, deadline):
        if db is not None:
            _log_writer_owner(db, site, waited_s=time.monotonic() - wait_started, wait_started=wait_started)
        raise WriterMutexTimeout(
            "database is locked (in-process state.db writer mutex exceeded write patience)"
        )
    acquired_at = time.monotonic()
    thread_name = threading.current_thread().name
    if db is not None:
        db._writer_owner = (thread_name, site, acquired_at)
    try:
        yield
    finally:
        if db is not None:
            db._last_writer_owner = (thread_name, site, acquired_at, time.monotonic())
            db._writer_owner = None
        lock.release()


def _log_writer_owner(db, waiter_site, *, waited_s=None, wait_started=None) -> None:
    """One rate-limited WARNING naming who holds the writer mutex a waiter just gave up on."""
    key = str(getattr(db, "db_path", "?"))
    now = time.monotonic()
    with _owner_log_lock:
        if now - _owner_logged_at.get(key, -_OWNER_LOG_INTERVAL_S) < _OWNER_LOG_INTERVAL_S:
            return
        _owner_logged_at[key] = now
    owner = getattr(db, "_writer_owner", None)
    if owner is not None:
        name, site, since = owner
        holder = f"thread {name!r} in {describe_site(site)} (held for {max(0.0, now - since):.2f}s)"
    else:
        last = getattr(db, "_last_writer_owner", None)
        if isinstance(last, tuple) and len(last) == 4:
            name, site, since, released_at = last
            overlapped = (
                released_at >= wait_started
                if wait_started is not None
                else (now - released_at) <= 2.0
            )
            if overlapped:
                holder = (
                    f"thread {name!r} in {describe_site(site)} "
                    f"(held for {max(0.0, released_at - since):.2f}s, released {max(0.0, now - released_at):.2f}s ago)"
                )
            else:
                if wait_started is not None:
                    delta_note = f"released {max(0.0, wait_started - released_at):.2f}s before wait started"
                else:
                    delta_note = f"released {max(0.0, now - released_at):.2f}s ago"
                holder = (
                    "an untracked holder (a read served on the writer connection, a checkpoint or maintenance; "
                    f"last tracked holder was thread {name!r} in {describe_site(site)}, {delta_note})"
                )
        else:
            holder = "an untracked holder (a read served on the writer connection, a checkpoint or maintenance)"
    wait_note = f" (waited {max(0.0, waited_s):.2f}s)" if waited_s is not None else ""
    logger.warning(
        "%s: in-process writer mutex unavailable within write patience%s for %s on thread %r; held by %s. "
        "Not a foreign SQLite writer; the refused write is retried or deferred by its caller. "
        "Logged at most once per %.0fs per database.",
        getattr(getattr(db, "db_path", None), "name", key), wait_note, describe_site(waiter_site),
        threading.current_thread().name, holder, _OWNER_LOG_INTERVAL_S,
    )


def maintain_after_commit(db):
    """Count committed writes and run due maintenance after releasing the writer mutex."""
    db._write_count += 1
    if db._write_count % db._CHECKPOINT_EVERY_N_WRITES == 0:
        db._try_wal_checkpoint()
    if db._write_count % db._FTS_MERGE_EVERY_N_WRITES == 0:
        db._try_incremental_merge_fts()
