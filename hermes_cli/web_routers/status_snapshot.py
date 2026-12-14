"""Stale-while-revalidate holder for the unscoped ``/api/status`` body.

The Desktop polls ``/api/status`` about once a second (with 2 s and 8 s client timeouts), and one
computed body costs ~10 worker-thread hops (liveness ladder, gateway config, topology, a session
listing, storage and pressure probes). With other threads holding the GIL that compute stretched to
seconds, so the poll timed out ("Timed out connecting to Hermes backend") while the process was
healthy. The serving process therefore answers from the last body:

- younger than ``fresh_s``: returned as is, no compute;
- older (up to ``max_stale_s``): returned at once AND one background refresh starts;
- none yet, or older than ``max_stale_s``: the caller waits for the refresh (one compute however
  many callers are waiting); while a refresh is already running, the last body answers instead, up
  to ``max_stale_s + compute_timeout_s`` old.

Both the standalone server and gateway Webapp arm it for their serving lifetime; unarmed callers
compute every time. ``?fresh=1`` joins or starts a refresh, never answering from a prior body.
Each caller gets its own deep copy, so per-caller redaction never touches the shared body.

The refresh runs in a fresh ``contextvars.Context``: the body describes the launch profile whichever
request happened to start it (``get_status`` keeps requests scoped to another home off the snapshot).
A refresh that has not answered within ``compute_timeout_s`` fails like any other compute error, so
one wedged probe cannot hold every later caller on the same pending task.

A write through this server that the body reports (settings, .env, gateway control, messaging
platforms, profiles, provider sign-in, the auth gate: ``StatusWriteInvalidation`` ->
``invalidate_status``) retires the body and any refresh started before it: the next caller waits for
a compute that starts after the write, at most ``invalidate_wait_s`` (past it, or if that compute
fails, the last body answers while the refresh finishes). The WS ``config.set`` keys (model, reasoning,
display, cwd...) are not in the body. Writes by other processes still show within ``fresh_s``.
"""

from __future__ import annotations

import asyncio
import contextvars
import copy
import logging
import sys
import threading
import time
from collections.abc import Awaitable, Callable
from concurrent.futures import Future
from typing import Any, Optional

from hermes_cli.dashboard_auth.public_paths import PUBLIC_API_PATHS

_log = logging.getLogger("hermes_cli.web_server")


class StatusSnapshot:
    def __init__(self, fresh_s: float = 3.0, max_stale_s: float = 30.0, compute_timeout_s: float = 20.0,
                 clock: Callable[[], float] = time.monotonic, invalidate_wait_s: float = 1.5) -> None:
        self.fresh_s, self.max_stale_s, self.compute_timeout_s = fresh_s, max_stale_s, compute_timeout_s
        self.invalidate_wait_s = invalidate_wait_s
        self._clock = clock
        self.armed = False
        self._body: Optional[dict[str, Any]] = None
        self._at = 0.0
        self._refresh: Optional[Future[dict[str, Any]]] = None
        # One slot, shared by polling loops and invalidating worker threads. Never hold the
        # lock across an await, a probe, or copying a response for per-caller redaction.
        self._lock = threading.Lock()
        self._generation = 0
        self._body_generation = 0
        self._refresh_generation = 0

    def arm(self) -> None:
        with self._lock:
            self.armed = True

    def disarm(self) -> None:
        """Back to compute-every-call; a refresh still in flight can no longer store its body."""
        with self._lock:
            self._generation += 1
            self.armed, self._body, self._at, self._refresh = False, None, 0.0, None

    def invalidate(self) -> None:
        """Retire both the body and any in-flight read that may predate a write."""
        with self._lock:
            self._generation += 1

    async def get(self, compute: Callable[[], Awaitable[dict[str, Any]]], *, fresh: bool = False) -> dict[str, Any]:
        with self._lock:
            armed = self.armed
            body, age = self._body, self._clock() - self._at
            written = body is not None and self._body_generation != self._generation
            limit = self.max_stale_s + self.compute_timeout_s
            flight = self._refresh
            if flight is not None and (flight.done() or self._refresh_generation != self._generation):
                flight = None
            # Beyond max_stale_s only an already running refresh may buy one more timeout
            # of grace. A probe that keeps wedging must surface, not freeze a healthy body.
            serve = not fresh and body is not None and not written and (
                age < self.max_stale_s or (flight is not None and age < limit))
            if armed and flight is None and (not serve or age >= self.fresh_s):
                # A concurrent Future can be wrapped independently on each caller's loop;
                # never await another thread's asyncio.Task. Schedule in the launch context.
                self._refresh_generation = self._generation
                flight = self._refresh = contextvars.Context().run(
                    asyncio.run_coroutine_threadsafe, self._run(compute, self._generation), asyncio.get_running_loop())
                flight.add_done_callback(_log_refresh_failure)

        if not armed:
            return await compute()
        if serve and body is not None:
            return copy.deepcopy(body)
        # Shielded: a caller that disconnects must not cancel the refresh other callers await.
        assert flight is not None
        task = asyncio.shield(asyncio.wrap_future(flight))
        if fresh or body is None or not written or age >= limit:
            return copy.deepcopy(await task)
        # Written since the body: read-your-writes, but never held past invalidate_wait_s (the Desktop's short
        # status timeout is 2 s), and a failed compute answers with the last body as a background one would.
        try:
            return copy.deepcopy(await asyncio.wait_for(task, self.invalidate_wait_s))
        except asyncio.CancelledError:
            raise
        except Exception:  # health: allow BLE001 -- timeout or a failed compute: the last body answers, the refresh logs its own failure
            return copy.deepcopy(body)

    async def _run(self, compute: Callable[[], Awaitable[dict[str, Any]]], generation: int) -> dict[str, Any]:
        body = await asyncio.wait_for(compute(), self.compute_timeout_s)
        with self._lock:
            if generation == self._generation:
                self._body, self._at, self._body_generation = body, self._clock(), generation
        return body


def _log_refresh_failure(task: Future) -> None:
    # A failed background refresh keeps serving the last body until it is max_stale_s old; a
    # caller awaiting a cold refresh gets the exception itself (the route's 500, as before).
    if not task.cancelled() and task.exception() is not None:
        _log.warning("/api/status refresh failed: %s", task.exception())


STATUS_SNAPSHOT = StatusSnapshot()


def invalidate_status() -> None:
    """A write this process made may change ``/api/status``: retire the snapshot and the gateway topology's TTL
    cache (else a gateway or profile toggle would still read the old topology for up to 10 s). Any thread; a
    process that never loaded the dashboard modules has nothing to retire."""
    STATUS_SNAPSHOT.invalidate()
    gateway = sys.modules.get("hermes_cli.web_server_gateway")
    if gateway is not None:
        try:
            gateway.invalidate_topology_cache()
        except Exception:  # health: allow BLE001 -- the snapshot is retired either way; the TTL still bounds the cache
            _log.debug("topology cache invalidate failed", exc_info=True)


# Mutating requests under these paths change what /api/status reports (config + its version, .env, gateway
# lifecycle, messaging platforms, profiles, provider sign-in, the webapp auth gate, an update). Not every
# write: uploads, transcripts, logs and the like are frequent and change nothing here, and each retired body
# costs a full compute.
STATUS_WRITE_PATH_PREFIXES: tuple[str, ...] = (
    "/api/config", "/api/env", "/api/gateway/", "/api/messaging/", "/api/profiles", "/api/providers/",
    "/api/webapp-access/", "/api/hermes/update", "/api/ops/config-migrate", "/api/ops/import",
    "/api/ops/transfer/restore",
)
_WRITE_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})


def is_status_write(method: str, path: str) -> bool:
    return method.upper() in _WRITE_METHODS and path.startswith(STATUS_WRITE_PATH_PREFIXES)


class StatusWriteInvalidation:
    """ASGI middleware: after a status-relevant write (``is_status_write``) the snapshot is retired when the response
    starts (the handler's write is done, and the client's next poll cannot overtake it), or when the request ends if
    it failed before answering (it may still have written). A refused request (any 4xx: auth, validation, unknown
    route or method) wrote nothing and retires nothing, and neither does a public path (``PUBLIC_API_PATHS``), so an
    anonymous caller cannot keep the shared snapshot cold."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send):
        path = scope.get("path", "")
        if (scope.get("type") != "http" or path in PUBLIC_API_PATHS
                or not is_status_write(scope.get("method", ""), path)):
            return await self.app(scope, receive, send)
        started = False

        async def send_and_retire(message):
            nonlocal started
            if message.get("type") == "http.response.start" and not started:
                started = True
                if not 400 <= int(message.get("status") or 500) < 500:
                    invalidate_status()
            await send(message)

        try:
            return await self.app(scope, receive, send_and_retire)
        finally:
            if not started:
                invalidate_status()
