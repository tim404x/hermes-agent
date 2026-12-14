"""Cron pre-run preflight: transient provider-resolution error classification, provider-key /
delivery-target / skills checks, and the shared-route adapter view used by satellite profiles.

Split out of ``cron.scheduler``. Import names from this module directly (``cron.scheduler`` only
imports the few it calls itself). Origin-resident helpers and sibling split modules are reached
late-bound (``_sched`` / module refs at the bottom) so monkeypatching the defining module works.
"""

from __future__ import annotations

import ast
import contextlib
import contextvars
import errno
import hashlib
import importlib
import json
import logging
import os
import threading
from pathlib import Path
from typing import Optional

from cron import inbox as _inbox
from cron.env_settings import cron_env_setting
from cron.job_args import cron_send_base_url
from hermes_cli.profile_env import is_process_home

# Log-record parity with the origin module.
logger = logging.getLogger("cron.scheduler")

# Error-string prefixes from ``run_job``; ``run_one_job`` keys off them for last_status and the
# alert-once dedup. ``:silent`` = already alerted on a previous tick — do not deliver again.
BLOCKED_CONFIG_MARKER = "[blocked_config]"
BLOCKED_CONFIG_SILENT_MARKER = "[blocked_config:silent]"

_TRANSIENT_NET_EXC_NAMES = frozenset({
    "ConnectError", "ConnectTimeout", "ReadTimeout", "WriteTimeout", "PoolTimeout", "NetworkError",
    "TimeoutException", "ClientConnectorError", "ClientConnectorDNSError", "ServerTimeoutError",
    "ClientOSError"})
_DNS_FAILURE_NEEDLES = ("nodename nor servname", "name or service not known")
_TRANSIENT_OSERROR_NEEDLES = _DNS_FAILURE_NEEDLES + (
    "temporary failure in name resolution", "network is unreachable")
_TRANSIENT_HTTP_NEEDLES = _TRANSIENT_OSERROR_NEEDLES + (
    "failed to resolve", "connection refused", "timed out", "timeout")
_TRANSIENT_ERRNOS = frozenset({
    errno.ECONNREFUSED, errno.ECONNRESET, errno.EHOSTUNREACH, errno.ENETUNREACH, errno.ENETDOWN,
    errno.ETIMEDOUT, errno.EAGAIN})


def _is_transient_provider_resolve_error(exc: BaseException) -> bool:
    """True when primary provider resolution failed for a transient network reason (DNS blip,
    ConnectError...). Must be eligible for ``fallback_providers`` like AuthError, else a healthy
    fallback rung is never tried and the job dies before the first model call."""
    import socket

    # gaierror carries EAI_* codes, plain OSError carries errno — never mix the namespaces (raw
    # literals like {8, 7, 11} are macOS-only and wrong on Linux).
    eai_transient = {
        getattr(socket, n) for n in ("EAI_NONAME", "EAI_AGAIN", "EAI_FAIL", "EAI_NODATA")
        if hasattr(socket, n)
    }
    from hermes_cli.auth_constants import is_transient_auth_error

    # Walk the cause chain; the scheduler wraps raw transport errors.
    seen: set[int] = set()
    cur: Optional[BaseException] = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        module = type(cur).__module__ or ""
        msg = str(cur).lower()
        # An OAuth token endpoint that failed transiently (5xx, reset) during the resolve: the
        # sign-in is kept, so the run is as re-runnable as one that lost DNS.
        if type(cur).__name__ in _TRANSIENT_NET_EXC_NAMES or is_transient_auth_error(cur):
            return True
        if any(m in module for m in ("httpx", "httpcore", "aiohttp")) and any(
            needle in msg for needle in _TRANSIENT_HTTP_NEEDLES):
            return True
        if isinstance(cur, OSError):
            if isinstance(cur, socket.gaierror):
                if cur.errno in eai_transient:
                    return True
            elif getattr(cur, "errno", None) in _TRANSIENT_ERRNOS:
                return True
            if any(needle in msg for needle in _TRANSIENT_OSERROR_NEEDLES):
                return True
        # Bare exceptions that carry the raw DNS text (format_runtime_provider_error).
        if any(needle in msg for needle in _DNS_FAILURE_NEEDLES):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def _cron_preflight_enabled(cfg: dict) -> bool:
    """Preflight is ON unless ``cron.preflight`` is literally ``false``."""
    cron_cfg = (cfg or {}).get("cron")
    return not isinstance(cron_cfg, dict) or cron_cfg.get("preflight", True) is not False


def cron_default_provider(cfg: dict) -> str:
    """``cron.model_provider``: the provider every cron job without its own pin resolves through."""
    cron = cfg.get("cron") if isinstance(cfg, dict) else None
    return str(cron.get("model_provider") or "").strip() if isinstance(cron, dict) else ""


def _preflight_check_provider_key(job: dict, cfg: dict, on_error: Optional[str] = None) -> Optional[str]:
    """READ-ONLY probe: would provider resolution fail for lack of a key? Mirrors run_job's
    requested-provider computation. Skipped when the job has a fallback chain — auth-fallback may
    legitimately rescue a missing primary key. A pinned job has none (``_job_fallback_chain``), so
    its missing key blocks even when the global chain is configured. ``on_error`` is returned when
    the probe itself breaks (the scheduler fails open with None; `cron doctor` passes a reason so
    an unfinished check never reads as recovery)."""
    try:
        if _sched._job_fallback_chain(job, cfg):
            return None
    except Exception:
        return on_error  # scheduler: fail-open, never block on a preflight-internal error

    requested = job.get("provider") or cron_default_provider(cfg) or None
    model = job.get("model") or cron_env_setting("HERMES_MODEL") or ""

    from hermes_cli.auth import AuthError, is_rate_limited_auth_error
    from hermes_cli.auth_constants import is_transient_auth_error
    try:
        from hermes_cli.runtime_provider import resolve_runtime_provider
        kwargs = {"requested": requested, "target_model": model}
        if job.get("base_url"):
            kwargs["explicit_base_url"] = cron_send_base_url(job.get("provider"), job["base_url"])
        resolve_runtime_provider(**kwargs)
    except AuthError as exc:
        if is_rate_limited_auth_error(exc) or is_transient_auth_error(exc):
            # Quota/rate-limit is not a missing credential: let the real path report it and hold
            # the job through the provider's window (cron/quota_hold.py, #89376). Neither is a
            # token endpoint that failed transiently: the sign-in is kept, the run retries it.
            return None
        return (
            f"provider credential missing: {exc} {_credential_store_scope_label()}. "
            "Set the provider API key in .env (or `hermes setup`) for that home, or pin a "
            "working provider via `hermes cron edit "
            f"{job.get('id')} --provider <p>`."
        )
    except Exception:
        return on_error  # non-auth errors are not a missing-credential verdict; real path reports them
    return None


def _credential_store_scope_label() -> str:
    """``[profile '<name>', HERMES_HOME <path>]`` for the home this preflight read credentials from.

    The verdict must name the store it judged: a scheduler process whose home differs from the
    shell where "the same credential works" (Docker HOME vs HERMES_HOME, a multiplexed satellite
    profile, a gateway launched without the shell's env) otherwise reports a bare "No credentials
    stored" that cannot be told apart from a real login gap (#116213).
    """
    from hermes_cli.profiles import get_active_profile_name
    from hermes_constants import get_hermes_home
    return f"[profile '{get_active_profile_name() or 'default'}', HERMES_HOME {get_hermes_home()}]"


class _RoutePass:
    """What one pass shares: the primary's routes (read on first use) and each route's resolved
    profile directory. ``open`` drops to False when the pass ends: a context copied inside the pass
    (a dispatched job's worker) still references it and must then read fresh."""

    __slots__ = ("dirs", "lock", "open", "routes")

    def __init__(self) -> None:
        self.open = True
        self.routes: list | None = None
        self.dirs: dict = {}
        self.lock = threading.Lock()

    def profile_dir(self, name: str):
        cached = self.dirs.get(name)
        if cached is not None:
            return cached
        resolved = _resolved_profile_dir(name)
        with self.lock:
            if resolved is None:
                return self.dirs.get(name)
            return self.dirs.setdefault(name, resolved)


# The multiplex cron ticker asks for the primary's routes once per served profile per cycle. The
# answer's inputs are the same for every profile in the cycle, and re-deriving them per profile made
# the cycle cost grow with profiles x routes (#138105).
_ROUTE_PASS: contextvars.ContextVar[_RoutePass | None] = contextvars.ContextVar(
    "cron_primary_route_pass", default=None)


@contextlib.contextmanager
def primary_routes_pass():
    """Inside the block, every profile's route lookup shares the first read of the primary's
    ``profile_routes`` published in it (a lookup racing that first read adopts it; a failed read
    is retried) and the first successfully published directory for each profile name; outside it, each
    lookup reads fresh. The multiplex ticker takes one snapshot per cycle, not per profile.
    Recovery and legacy delivery can block between profiles: later profiles and workers that
    look up routes before the pass closes can therefore see a route revoked during that wait.
    Closing the pass affects new lookups, not adapter views already built from the snapshot."""
    shared = _RoutePass()
    token = _ROUTE_PASS.set(shared)
    try:
        yield
    finally:
        shared.open = False
        _ROUTE_PASS.reset(token)


def _primary_profile_routes_for_current_home() -> list:
    """Primary gateway ``profile_routes`` targeting the profile being served; ``[]`` if this IS the
    primary home. Satellite crons are ticked and delivered by the primary gateway (a satellite
    holding its own token is a ``duplicate_credential`` fatal). Reads the primary home's YAML
    layers (user file + managed-scope overlay, top-level or nested ``gateway.``) through the same
    loader ``load_gateway_config()`` uses, without bridging platform config into this process.
    Shared by preflight rescue and delivery-time resolution so they cannot drift.

    Under ``gateway.multiplex_profiles`` a satellite profile's cron jobs are ticked by the primary gateway's
    in-process ticker (#69377) and delivered through the primary gateway's live adapters — the satellite
    home never holds the platform credentials itself (giving it a token of its own is a
    ``duplicate_credential`` fatal).
    """
    return _primary_route_tables_for_current_home()[0]


def _resolved_profile_dir(name: str):
    try:
        from hermes_cli.profiles import get_profile_dir

        return _sched.Path(get_profile_dir(name)).expanduser().resolve(strict=False)
    except Exception:  # health: allow BLE001 -- invalid or unresolvable profile names match no home
        return None


def _primary_route_tables_for_current_home():
    """``(this profile's routes, the shared bot's dispatch routes for every profile)`` from ONE
    read of the primary home's routes, so a send is never judged against a satellite table and a
    dispatch table from different reads. ``([], [])`` if this IS the primary home; ``([], None)``
    if the read fails — no route then lends the shared bot (fail closed)."""
    try:
        from hermes_constants import get_default_hermes_root, get_hermes_home
        primary_home = get_default_hermes_root()
        current_home = _sched.Path(get_hermes_home()).expanduser().resolve(strict=False)
        if primary_home.expanduser().resolve(strict=False) == current_home:
            return [], []  # this IS the primary home — nothing to consult

        shared = _ROUTE_PASS.get()
        if shared is None or not shared.open:
            routes, shared = _primary_routes(primary_home), _RoutePass()  # private to this lookup
        else:
            routes = shared.routes
        if routes is None:
            try:
                routes = _primary_routes(primary_home, strict_managed=True)
            except Exception:  # health: allow BLE001 -- retried fail-open below, as outside a pass
                # A table read without the managed layer serves this lookup only, so later
                # profiles re-read instead of inheriting it after the managed file recovers.
                routes = shared.routes  # unless another lookup published a complete one meanwhile
                if routes is None:
                    try:
                        routes = _primary_routes(primary_home)
                    except Exception:  # health: allow BLE001 -- re-raised unless a table was published
                        routes = shared.routes
                        if routes is None:
                            raise
                    else:
                        with shared.lock:
                            routes = routes if shared.routes is None else shared.routes
            else:
                with shared.lock:
                    if shared.routes is None:
                        shared.routes = routes
                    routes = shared.routes
        return ([route for route in routes if route.enabled and shared.profile_dir(route.profile) == current_home],
                [route for route in routes if route.enabled and route.bot_profile is None])
    except Exception:
        logger.debug("primary-gateway profile-route lookup unavailable", exc_info=True)
        return [], None


def _primary_routes(primary_home, *, strict_managed: bool = False) -> list:
    """Every ``profile_routes`` entry of the primary home, most-specific-first (dispatch order)."""
    # Same layers the primary gateway's own loader reads: routes pinned in the managed scope
    # (/etc/hermes/config.yaml) never reached the raw user-file read (#121212), so preflight
    # false-blocked and routed delivery failed closed on centrally-managed installs.
    from gateway.config_loader import read_yaml_layers
    # The caller runs inside the SATELLITE's secret scope (the gateway drain walks satellites under
    # their own profile scope), and ``${env:...}`` refs resolve through whatever scope is bound,
    # fail-closed. Expanding the primary's YAML there resolved its refs against the satellite's
    # .env: unresolved refs re-logged "keeping the literal placeholder" every housekeeping tick, and
    # a satellite key of the same name was substituted into the primary's config (#148606).
    # Bind only home + secrets: the terminal policy is not read here, and hydrating external
    # secret sources every housekeeping tick is the primary's boot job, not this read's.
    from agent.runtime_scope import bind_state, scope_for_profile
    with bind_state(scope_for_profile(primary_home), hydrate_secrets=False, terminal=False,
                    stamp_home=not is_process_home(primary_home)):
        layered = read_yaml_layers(primary_home.expanduser(), strict_managed=strict_managed)
    routes_raw = layered.get("profile_routes")
    if routes_raw is None and isinstance(layered.get("gateway"), dict):
        routes_raw = layered["gateway"].get("profile_routes")
    if not isinstance(routes_raw, list):
        return []
    from gateway.profile_routing import parse_profile_routes
    return parse_profile_routes(routes_raw)


def _delivery_platform_routed_from_primary_gateway(platform_name: str) -> bool:
    """True when the primary gateway routes this platform to the profile being served.

    scheduler is currently serving (preflight rescue, #97476).
    """
    platform_key = platform_name.lower()
    return any(
        str(route.platform).lower() == platform_key
        for route in _primary_profile_routes_for_current_home()
    )


# Platforms whose send scopes a thread/topic id to the target chat (Telegram topic, Slack thread_ts,
# Matrix thread root, Mattermost root post): a chat-only route may authorize a thread in its chat.
_CHAT_SCOPED_THREAD_PLATFORMS = frozenset({"telegram", "slack", "matrix", "mattermost"})


_READ_DISPATCH_ROUTES = object()  # default: read the primary home's table; None means the read failed


def _platform_key(platform) -> str:
    return str(getattr(platform, "value", platform)).lower()


def _snapshot(items) -> tuple:
    """Thread-safe snapshot of a live dict/set the gateway loop mutates concurrently."""
    for _ in range(3):
        try:
            return tuple(items)
        except RuntimeError:
            continue
    return tuple(items)


class SharedRouteAdapters:
    """Read-only adapter map for a secondary profile. On unowned platforms, ``get(platform, target)``
    resolves the primary native bot only if the inbound route matcher (``ProfileRoute.matches``) accepts
    the target; anything else (unmatched target, disabled route, other profile, or target-less
    ``get(platform)``) is a miss — fail closed, never the default bot. ``dispatch_routes`` are the
    shared bot's routes for every profile (default: the primary home's; ``None`` — the read failed —
    refuses every target); a hit also needs the most specific of them matching the target to name
    the same profile, as dispatch would pick it. Build cron's view with
    ``shared_route_adapters_for_current_home`` so both tables come from one read.

    On platforms in ``own_adapters`` or ``owned``, only the profile's own adapter may send, even
    if that bot disconnects. Other platforms may use a routed native bot or the shared Relay.
    This preserves the per-platform credential boundary of
    ``GatewayRunner._is_shared_bot_satellite(profile, platform)``. Live references (or zero-arg
    callables returning them) are kept rather than snapshotted so in-flight jobs see reconnects and
    credential hot-adds before delivery.

    See #101113.
    """

    def __init__(self, primary_adapters, routes, dispatch_routes=_READ_DISPATCH_ROUTES,
                 own_adapters=None, owned=None) -> None:
        self._own = own_adapters
        self._owned = (
            owned
            if (owned is None or callable(owned) or isinstance(owned, (set, frozenset, list, tuple, dict)))
            else tuple(owned)
        )
        self._primary = primary_adapters if primary_adapters is not None else {}
        self._routes = list(routes or [])
        if dispatch_routes is _READ_DISPATCH_ROUTES:
            dispatch_routes = _primary_route_tables_for_current_home()[1]
        self._dispatch_routes = None if dispatch_routes is None else list(dispatch_routes)

    def _live_own(self):
        own = self._own() if callable(self._own) else self._own
        return own if own is not None else {}

    def _live_owned(self):
        owned = self._owned() if callable(self._owned) else self._owned
        return owned if owned is not None else ()

    def __bool__(self) -> bool:
        return bool(self.relay_adapters()) or (bool(self._primary) and bool(self._routes))

    def relay_adapters(self) -> dict:
        """Expose only the shared Relay; delivery checks fronting and this profile's opt-out."""
        from gateway.config import Platform

        relay = self._primary.get(Platform.RELAY)
        return {Platform.RELAY: relay} if relay is not None else {}

    def owns(self, platform) -> bool:
        """Whether the profile has a bot of its own on *platform* (connected or not)."""
        platform_key = _platform_key(platform)
        if platform_key == "local":
            return False
        own = self._live_own()
        if own and (platform in own or any(_platform_key(p) == platform_key for p in _snapshot(own))):
            return True
        owned = self._live_owned()
        return bool(owned) and (
            platform in owned or any(_platform_key(p) == platform_key for p in _snapshot(owned))
        )

    def get(self, platform, target=None, default=None):
        if _platform_key(platform) == "local":
            return default
        if self.owns(platform):
            return self._live_own().get(platform, default)
        adapter = self._primary.get(platform)
        return adapter if adapter is not None and self.serves(platform, target) else default

    def serves(self, platform, target) -> bool:
        """True when an exact route maps *target* to this profile and dispatch would pick it too;
        the adapter-free half of ``get``, so preflight asks the same question delivery does."""
        if not target or self._dispatch_routes is None or self.owns(platform):
            return False
        platform_key = _platform_key(platform)
        chat_id = str(target.get("chat_id") or "") or None
        thread_id = target.get("thread_id")
        thread_id = str(thread_id) if thread_id else None
        # A cron target carries no inbound guild anchor, so a route's guild_id is matched against
        # itself — the target-exact discriminators (chat_id/thread_id) authorize the send. Without
        # this the documented ``guild_id + chat_id`` Discord route never authorized cron output.
        # A Telegram DM's chat id IS the user id for every bot (#104933), so a ``user_id`` DM route
        # is equally target-exact: feed the target chat id as the user discriminator. Without this
        # the documented ``user_id``-only Telegram DM route never authorized cron output and the
        # credentialless satellite fell to standalone "platform 'telegram' not configured/enabled"
        # (#146336). Other platforms' chat ids live in a separate id space than user ids, so their
        # ``user_id`` routes stay a miss — fail closed.
        # A thread the route does not pin is target-exact only where thread ids live inside the
        # chat; elsewhere (Discord, Feishu) the adapter sends to the thread id alone, so a routed
        # chat_id plus a foreign thread_id would reach any thread the bot sees (#147602).
        thread_escapes = bool(thread_id) and platform_key not in _CHAT_SCOPED_THREAD_PLATFORMS
        for route in self._routes:
            if str(route.platform).lower() != platform_key:
                continue
            if not (route.chat_id or route.thread_id or route.user_id):
                continue  # guild-only routes are not target-exact
            if thread_escapes and route.thread_id != thread_id:
                continue
            route_user_id = (
                str(chat_id) if route.user_id and platform_key == "telegram" else None
            )
            matched = dict(guild_id=route.guild_id, chat_id=chat_id, thread_id=thread_id, user_id=route_user_id)
            if not route.matches(str(route.platform), **matched):
                continue
            if self._dispatch_winner(route, matched, platform_key).profile == route.profile:
                return True
        return False

    def _dispatch_winner(self, route, matched, platform_key):
        """The route dispatch would pick for the target ``route`` matched: a chat-only route matches
        every thread of its chat, but a more specific route pinning one of them to another profile
        takes that thread (#147602). Same predicate and most-specific-first order as
        ``match_profile_route``; each guild is matched against itself, as above. ``route`` is itself
        a candidate, so a winner always exists."""
        candidates = sorted([*self._dispatch_routes, *self._routes], key=lambda r: r.specificity, reverse=True)
        if platform_key == "telegram":  # a DM's chat id is its sender's user id (#104933)
            matched = {**matched, "user_id": matched["chat_id"]}
        return next((r for r in candidates
                     if r.matches(str(route.platform), **{**matched, "guild_id": r.guild_id})), route)


def shared_route_adapters_for_current_home(primary_adapters, own_adapters=None, owned=None) -> SharedRouteAdapters:
    """Read profile and dispatch routes together. The shared Relay needs no native route."""
    routes, dispatch_routes = _primary_route_tables_for_current_home()
    return SharedRouteAdapters(primary_adapters, routes, dispatch_routes=dispatch_routes,
                               own_adapters=own_adapters, owned=owned)


def _resolve_own_adapters(own_adapters):
    if callable(own_adapters):
        resolved = own_adapters()
        return {} if resolved is None else resolved
    return own_adapters


def cron_delivery_adapters(own_adapters, owned, primary_adapters):
    """Use the profile's own bots on platforms it owns. On other platforms the tick and restart-safe
    drain may use the primary's route-matched native bot or the shared Relay."""
    if not primary_adapters:
        return _resolve_own_adapters(own_adapters)
    shared = shared_route_adapters_for_current_home(
        primary_adapters, own_adapters=own_adapters, owned=owned)
    return shared if shared else _resolve_own_adapters(own_adapters)


def has_credential_platform(adapters, owned=None) -> bool:
    """True when the profile has a bot of its own. Any local session (Desktop chat, CLI run, Kanban
    worker) adds a ``LOCAL`` adapter, which holds no platform credential: a profile with only that is
    still a credentialless satellite that may ride routed primary adapters. ``owned`` is the
    profile's ``_profile_bot_platforms`` entry: a bot that dropped leaves the live map while it
    disconnects and reconnects, and borrowing the primary meanwhile would send through the wrong bot."""
    return bool(owned) or any(
        getattr(platform, "value", platform) != "local" for platform in adapters or ())


def shared_route_serves(target: dict) -> bool:
    """The primary's bot serves *target* for the profile being served: an exact primary route maps it here
    (``SharedRouteAdapters.serves``) and the profile has no connected bot of its own on
    ``target["platform"]``, so cron rides the primary's adapter for that platform (per-platform
    ownership, matching ``cron_delivery_adapters``)."""
    routes, dispatch_routes = _primary_route_tables_for_current_home()
    if not SharedRouteAdapters({}, routes, dispatch_routes=dispatch_routes).serves(target["platform"], target):
        return False
    try:
        from gateway.config import load_gateway_config
        connected = load_gateway_config().get_connected_platforms()
    except Exception:
        logger.debug("shared-route check: gateway config unavailable", exc_info=True)
        return True  # the route decides, as when nothing reads this profile's bots
    platform_key = _platform_key(target["platform"])
    return platform_key not in {
        _platform_key(p) for p in (connected or ()) if _platform_key(p) != "local"
    }


def _preflight_check_delivery(job: dict) -> Optional[str]:
    """Check delivery targets resolve to configured platforms. Every destination (``origin`` and
    ``all`` expanded) first goes through delivery's own ``resolve_cron_destination``, so a platform
    that left core is blocked with the install exactly when delivery would name it, and passed when
    a primary route serves the parsed chat. ``origin``/``all`` get no other check (no gateway-config
    load). Unknown platform always blocks; known platform blocks
    only if the gateway config loads AND reports it unconnected; config load failures fail OPEN.
    ``failure_deliver`` gets the same platform rules — a typo'd failure platform would otherwise only
    surface when a failure occurs (NS-788) — but a failure-only destination the resolver cannot reach
    (its ``origin`` or a moved platform without the plugin) never blocks the run: the failure delivery
    attempt reports it."""
    deliver_value = _delivery._normalize_deliver_value(job.get("deliver", "local"))
    failure_deliver_value = _delivery._normalize_deliver_value(
        _delivery._delivery_lane_value(job, for_failure=True))
    lane_values = [(deliver_value, False)]
    if failure_deliver_value != deliver_value:
        lane_values.append((failure_deliver_value, True))
    platform_parts: list[str] = []
    for lane_value, failure_only in lane_values:
        for part in lane_value.split(","):
            part = part.strip()
            if not part or part.lower() == "local":
                continue
            # bot-chat targets deliver via a local subprocess; failures land in last_delivery_error.
            if _delivery.parse_bot_chat_deliver_token(part) is not None:
                continue
            if _delivery.parse_room_deliver_token(part) is not None:
                continue  # Group Chat posts write the room store directly; no adapter needed.
            if _inbox.is_inbox_token(part):
                continue  # Filing marks the run's own session row; no adapter needed.
            for token in _delivery._expand_routing_tokens(part):
                # A dry run of delivery: the same resolver names the install exactly when delivery would.
                target, error = _delivery.resolve_cron_destination(job, token, from_broadcast=part.lower() in _delivery._ROUTING_TOKENS)
                if error and failure_only:
                    # Needed only if the run fails: the failed delivery attempt reports it, the run goes ahead.
                    logger.info("preflight: failure destination '%s' unresolved: %s", token, error)
                    continue
                if error:
                    return f"delivery target '{token}': {error}"
                if token == part and part.lower() not in {"origin", "all"} and not (
                        target and _unloaded.moved_platform_hint(target["platform"])):
                    platform_parts.append(part.split(":", 1)[0].strip())
    if not platform_parts:
        return None

    connected: Optional[set] = None
    for platform_name in platform_parts:
        if not _delivery._is_known_delivery_platform(platform_name):
            return (
                f"delivery platform '{platform_name}' is not a known cron "
                "delivery target. Fix the job's `deliver` value or configure "
                "the platform's gateway credentials."
            )
        if connected is None:
            try:
                from gateway.config import load_gateway_config
                gateway_config = load_gateway_config()
                connected = {p.value for p in gateway_config.get_connected_platforms()}
                connected |= _delivery._relay_fronted_delivery_platforms(connected)
            except Exception:
                logger.debug(
                    "preflight: gateway config unavailable — skipping "
                    "delivery credential check", exc_info=True)
                return None  # fail-open
        # Multiplex: a satellite served by the primary's adapters reads unconnected — no block.
        if (
            platform_name.lower() not in connected
            # Multiplex escape hatch: a satellite profile whose deliveries are routed by the primary
            # gateway's profile_routes is served by the primary's adapters, so its own unconnected reading
            # is a false block (#97476).
            and not _delivery_platform_routed_from_primary_gateway(platform_name)
        ):
            return (
                f"delivery platform '{platform_name}' has no gateway "
                "credentials configured (not connected). Configure it via "
                "`hermes setup` or change the job's `deliver` target."
            )
    return None


# ``skill_view`` payload keys naming missing prerequisites -> label for the preflight verdict.
_SKILL_MISSING_FIELDS = (
    ("missing_required_environment_variables", "env ${}"),
    ("missing_required_commands", "command '{}'"),
    ("missing_credential_files", "credential file {}"))


def _preflight_check_skills(job: dict) -> Optional[str]:
    """Block only on an affirmative ``setup_needed`` verdict from ``skill_view``; skills that fail
    to load fall through to ``_build_job_prompt``'s skipped-skill handling (fail-open)."""
    from cron.scheduler_prompt import _job_skill_names
    skill_names = _job_skill_names(job)
    if not skill_names:
        return None
    from tools.skills_tool import skill_view
    for skill_name in skill_names:
        try:
            payload = json.loads(skill_view(skill_name))
        except Exception:
            continue  # unreadable/missing skill → existing skip handling
        if not isinstance(payload, dict) or not payload.get("success"):
            continue
        if payload.get("setup_needed") or payload.get("readiness_status") == "setup_needed":
            missing = [
                fmt.format(name)
                for key, fmt in _SKILL_MISSING_FIELDS
                for name in payload.get(key) or []
            ]
            detail = ", ".join(missing) or "required setup incomplete"
            return (
                f"attached skill '{skill_name}' is not ready: missing "
                f"{detail}. Provide the missing prerequisites or detach the "
                "skill from this job."
            )
    return None


# (job id, server name) pairs already warned about as reconnecting; see _empty_requested_mcp_toolsets.
_RECONNECTING_WARNED: set = set()


def _empty_requested_mcp_toolsets(job: dict, cfg: dict) -> Optional[str]:
    """Reason when an MCP server the job's own ``enabled_toolsets`` names resolves to zero tools.

    Runs AFTER cron MCP discovery. The server's toolset alias is process-global while its tools
    are registered per profile overlay, so under a multiplexer a job can name a server that is
    connected for another profile and build a tool-less agent that ``quiet_mode`` never reports.
    Only servers the job explicitly asked for count; the implicit enabled-server merge does not.
    """
    requested = [str(name) for name in (job.get("enabled_toolsets") or [])]
    if not requested:
        return None
    from tools.toolsets import enabled_mcp_server_names
    from tools.toolsets import resolve_toolset
    from tools.mcp.manager import mcp_server_reconnecting
    missing = [name for name in requested
               if name in enabled_mcp_server_names(cfg) and not resolve_toolset(name)]
    # A server that worked in this process and is parked/self-probing after a network blip
    # (router reboot, DNS failure) is recovering, not misconfigured: the job runs with the tools
    # that did resolve rather than losing a whole tick to a minute of downtime (#112871). Only a
    # server that never connected for this profile is judged below.
    reconnecting = sorted(name for name in missing if mcp_server_reconnecting(name))
    job_id = str(job.get("id", "?"))
    # One WARNING per job+server per outage (like the one-shot blocked_config alert), not one per
    # tick; the entry drops once the server is back so the next outage warns again.
    _RECONNECTING_WARNED.difference_update(
        key for key in list(_RECONNECTING_WARNED) if key[0] == job_id and key[1] not in reconnecting)
    unwarned = [name for name in reconnecting if (job_id, name) not in _RECONNECTING_WARNED]
    if unwarned:
        _RECONNECTING_WARNED.update((job_id, name) for name in unwarned)
        logger.warning(
            "Job '%s': MCP server(s) %s named in enabled_toolsets are reconnecting — running "
            "without their tools until they recover (a server parked on a permanent error blocks "
            "the job instead)", job_id, ", ".join(unwarned))
    if reconnecting:
        missing = [name for name in missing if name not in reconnecting]
    if not missing:
        return None
    # The reason is what the operator reads in the gateway log and the alert. It must say the
    # block is not sticky: a server whose first connection failed on a network blip is parked and
    # self-probed by the MCP layer, and this check re-runs on every dispatch, so the job resumes
    # on its own — two operators misread the old text as a config error to repair by hand (#112871).
    return (
        f"MCP server(s) {', '.join(sorted(missing))} named in this job's enabled_toolsets "
        "resolved to zero tools for this profile (never connected for this profile, or connected "
        "for another profile only). If the server is only temporarily unreachable this clears by itself — "
        "the check re-runs on every dispatch and the job resumes once the server reconnects. "
        "If the name is wrong or belongs to another profile, fix the server or remove it from "
        "the job's toolsets.")


_BUILTIN_SECRET_SOURCE_NAMES = frozenset({"bitwarden", "onepassword", "command"})
_SECRET_CONFIG_META_KEYS = frozenset({"sources", "preserve_existing", "profile_alias"})
_BUILTIN_TERMINAL_BACKEND_NAMES = frozenset({
    "local", "docker", "modal", "managed_modal",
    "daytona", "vercel_sandbox", "ssh",
})
_SECRET_SOURCE_PLUGIN_MARKERS = ("register_secret_source", "SecretSource")
_TERMINAL_BACKEND_PLUGIN_MARKERS = (
    "register_terminal_environment_provider",
    "TerminalEnvironmentProvider",
    "strip_env_keys",
)
_ALL_NO_AGENT_PLUGIN_MARKERS = _SECRET_SOURCE_PLUGIN_MARKERS + _TERMINAL_BACKEND_PLUGIN_MARKERS

# Set by `_run_external_worker_payload` after confirming the profile has no enabled secret-source
# or terminal-backend plugins so `_run_job_script` avoids re-scanning manifests on the same run.
_NO_AGENT_PLUGIN_PROBE_CLEAN_HOME: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "hermes_no_agent_plugin_probe_clean_home", default=None,
)


def _no_agent_plugins_probe_clean(profile_home: Path) -> bool:
    recorded = _NO_AGENT_PLUGIN_PROBE_CLEAN_HOME.get()
    if not recorded:
        return False
    try:
        return recorded == str(profile_home.resolve())
    except OSError:
        return recorded == str(profile_home)


@contextlib.contextmanager
def no_agent_plugin_probe_clean_scope(profile_home: Path):
    try:
        key = str(profile_home.resolve())
    except OSError:
        key = str(profile_home)
    token = _NO_AGENT_PLUGIN_PROBE_CLEAN_HOME.set(key)
    try:
        yield
    finally:
        _NO_AGENT_PLUGIN_PROBE_CLEAN_HOME.reset(token)


def _iter_job_delivery_parts(job: dict) -> list[str]:
    """Normalized non-empty delivery tokens across both ``deliver`` and ``failure_deliver``."""
    deliver_value = _delivery._normalize_deliver_value(job.get("deliver", "local"))
    failure_value = _delivery._normalize_deliver_value(
        _delivery._delivery_lane_value(job, for_failure=True)
    )
    lanes = [deliver_value]
    if failure_value != deliver_value:
        lanes.append(failure_value)
    parts: list[str] = []
    for lane in lanes:
        for raw in lane.split(","):
            part = raw.strip()
            if part:
                parts.append(part)
    return parts


def _delivery_lanes_need_plugin_discovery(job: dict) -> bool:
    """True when either ``deliver`` or ``failure_deliver`` could target a non-builtin/plugin platform.

    Pure check (no plugin discovery, no gateway config load):
    - ``local``, ``bot-chat[:<profile>]``, ``room:...``, ``inbox`` are core-local deliveries.
    - ``origin`` with an explicit ``local`` origin needs no plugin discovery; ``origin`` without
      an origin (home-channel fallback) or targeting a platform like ``telegram``/``slack`` does.
    - ``all`` and any explicit ``<platform>`` or ``<platform>:<chat_id>`` require pre-script
      plugin discovery so post-script delivery stays on the booted tree generation.
    """
    origin = _delivery._resolve_origin(job)
    for part in _iter_job_delivery_parts(job):
        lower = part.lower()
        if lower == "local":
            continue
        if _delivery.parse_bot_chat_deliver_token(part) is not None:
            continue
        if _delivery.parse_room_deliver_token(part) is not None:
            continue
        if _inbox.is_inbox_token(part):
            continue
        if lower == "origin":
            if origin and str(origin.get("platform") or "").strip().lower() == "local":
                continue
            return True
        return True
    return False


def _preload_no_agent_delivery_modules(job: dict) -> None:
    """Preload delivery modules for a ``no_agent`` job BEFORE its script runs so a run spanning
    an in-place ``hermes update`` never imports post-script delivery code from a newer tree.

    Never calls ``discover_plugins()``; plugin platforms are warmed separately via
    ``_preflight_check_delivery`` when :func:`_delivery_lanes_need_plugin_discovery` is True.
    """
    modules: list[str] = ["agent.redact"]
    parts = _iter_job_delivery_parts(job)
    has_non_local = any(p.lower() != "local" for p in parts)
    if has_non_local:
        modules.extend(("gateway.platforms.base", "gateway.warning_notifications"))
    if any(_delivery.parse_bot_chat_deliver_token(p) is not None for p in parts):
        modules.extend((
            "bots.live_delivery",
            "hermes_cli.profiles",
            "hermes_cli.config_effective",
            "cron.bot_chat_legacy",
        ))
    if any(_delivery.parse_room_deliver_token(p) is not None for p in parts):
        modules.extend((
            "hermes_cli.profiles",
            "gateway.hosted_rooms",
            "gateway.hosted_room_context",
            "gateway.hosted_rooms_gateway_import",
            "gateway.session_hosted_service",
            "persistence_assembly",
            "persistence",
        ))
    origin = _delivery._resolve_origin(job)
    if any(p.lower() == "origin" for p in parts) and origin and str(origin.get("platform") or "").strip().lower() == "local":
        modules.append("gateway.session_cron")
    if _delivery_lanes_need_plugin_discovery(job):
        modules.extend((
            "gateway.config",
            "gateway.delivery",
            "gateway.platforms._shared",
            "cron.delivery_queue",
        ))
    for mod_name in dict.fromkeys(modules):
        try:
            importlib.import_module(mod_name)
        except Exception:
            logger.debug("no_agent pre-script preload of %s failed", mod_name, exc_info=True)


_MAX_PLUGIN_SCAN_FILES = 64
_MAX_PLUGIN_SCAN_BYTES = 512 * 1024
_MAX_PLUGIN_DELEGATE_DEPTH = 4
_PLUGIN_DYNAMIC_CALL_NAMES = frozenset({"exec", "eval", "__import__", "import_module"})


def _collect_plugin_py_files(root_dir: Path) -> Optional[list[Path]]:
    """Bounded pure-filesystem walk for ``*.py`` under *root_dir*; ``None`` means fail closed."""
    out: list[Path] = []
    try:
        resolved_root = root_dir.resolve()
        for py_path in root_dir.rglob("*.py"):
            if "__pycache__" in py_path.parts or ".venv" in py_path.parts:
                continue
            try:
                py_path.resolve().relative_to(resolved_root)
            except ValueError:
                return None  # symlink escaping plugin directory -> fail closed
            out.append(py_path)
            if len(out) > _MAX_PLUGIN_SCAN_FILES:
                return None
    except OSError:
        return None
    out.sort()
    return out


_PLUGIN_SAFE_INSPECT_BUILTINS: frozenset[str] = frozenset({
    "hasattr", "isinstance", "issubclass", "type", "id", "repr", "bool", "callable",
})


def _parse_plugin_py_file(py_path: Path, markers: tuple[str, ...]):
    """Pure-text read + AST parse for one ``.py`` file; returns ``None`` to fail closed."""
    try:
        if py_path.stat().st_size > _MAX_PLUGIN_SCAN_BYTES:
            return None
        text = py_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    if any(tok in text for tok in markers):
        return None
    try:
        tree = ast.parse(text, filename=str(py_path))
    except SyntaxError:
        return None
    funcs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    classes: dict[str, ast.ClassDef] = {}
    imports: dict[str, tuple[str, str]] = {}
    assigned_names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            funcs[node.name] = node
        elif isinstance(node, ast.ClassDef):
            classes[node.name] = node
        elif isinstance(node, ast.ImportFrom):
            mod = ("." * node.level) + (node.module or "")
            for alias in node.names:
                imports[alias.asname or alias.name] = (mod, alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                imports[alias.asname or alias.name.split(".", 1)[0]] = (alias.name, "")
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    assigned_names.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            assigned_names.add(node.target.id)
    return funcs, classes, imports, assigned_names


def _resolve_plugin_helper_file(
    mod: str,
    orig: str,
    py_files_set: set[Path],
    plugin_dir: Optional[Path],
    *,
    is_bundled: bool,
    importing_file: Optional[Path] = None,
    prefer_submodule: bool = False,
) -> Optional[Path]:
    """Resolve a local import to a ``.py`` path inside *plugin_dir* (or a bundled category sibling)."""
    if plugin_dir is None:
        return None
    if mod.startswith("."):
        rel = mod.lstrip(".")
        level = len(mod) - len(rel)
        if importing_file is not None:
            base_dir = importing_file.parent
            for _ in range(level - 1):
                base_dir = base_dir.parent
        else:
            if level > 1:
                return None
            base_dir = plugin_dir
        try:
            base_dir.resolve().relative_to(plugin_dir.resolve())
        except (OSError, ValueError):
            return None
        if not rel and orig:
            for cand in (base_dir / f"{orig}.py", base_dir / orig / "__init__.py"):
                if cand in py_files_set:
                    return cand
            if not prefer_submodule:
                init_cand = base_dir / "__init__.py"
                if init_cand in py_files_set and init_cand != importing_file:
                    return init_cand
            return None
        if rel:
            rel_parts = rel.split(".")
            init_cand = base_dir.joinpath(*rel_parts, "__init__.py")
            mod_cand = base_dir.joinpath(*rel_parts).with_suffix(".py")
            if prefer_submodule and orig:
                # Respect Python import precedence: if pkg/__init__.py exists, return it FIRST
                # whenever it binds `orig` (checked by caller); otherwise fall through to submodule.
                sub_cands = (
                    base_dir.joinpath(*rel_parts, f"{orig}.py"),
                    base_dir.joinpath(*rel_parts, orig, "__init__.py"),
                )
                if init_cand in py_files_set:
                    return init_cand
                for cand in sub_cands:
                    if cand in py_files_set:
                        return cand
                if mod_cand in py_files_set:
                    return mod_cand
                return None
            for cand in (mod_cand, init_cand):
                if cand in py_files_set:
                    return cand
        return None
    if is_bundled:
        parts = mod.split(".")
        if len(parts) >= 4 and parts[0] == "plugins" and parts[1] == plugin_dir.parent.name and parts[2] == plugin_dir.name:
            sub = parts[3:]
            init_cand = plugin_dir.joinpath(*sub, "__init__.py")
            mod_cand = plugin_dir.joinpath(*sub).with_suffix(".py")
            if prefer_submodule and orig:
                if init_cand in py_files_set:
                    return init_cand
                for cand in (
                    plugin_dir.joinpath(*sub, f"{orig}.py"),
                    plugin_dir.joinpath(*sub, orig, "__init__.py"),
                ):
                    if cand in py_files_set:
                        return cand
                if mod_cand in py_files_set:
                    return mod_cand
                return None
            for cand in (mod_cand, init_cand):
                if cand in py_files_set:
                    return cand
        if len(parts) == 3 and parts[0] == "plugins" and parts[1] == plugin_dir.parent.name:
            cand = plugin_dir.parent / f"{parts[2]}.py"
            if cand.is_file():
                return cand
    return None


def _scan_python_files_for_markers(
    paths: list[Path],
    markers: tuple[str, ...],
    *,
    require_register_def: bool = True,
    plugin_dir: Optional[Path] = None,
    is_bundled: bool = False,
    entry_file: Optional[Path] = None,
    entry_func_name: str = "register",
) -> bool:
    """Import-free text + AST scan of plugin ``.py`` files.

    Fails closed (returns ``True``) on any marker match, unreadable/oversize/unparseable source,
    missing entry ``def register`` on the plugin's actual entry module, re-exported external
    ``register``, or ``register(ctx)`` delegating ``ctx`` to an external module outside *plugin_dir*.
    """
    if len(paths) > _MAX_PLUGIN_SCAN_FILES:
        return True
    py_files_set = set(paths)
    parsed_by_path: dict[
        Path,
        tuple[
            dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
            dict[str, ast.ClassDef],
            dict[str, tuple[str, str]],
            set[str],
        ],
    ] = {}
    for py_path in paths:
        parsed = _parse_plugin_py_file(py_path, markers)
        if parsed is None:
            return True
        parsed_by_path[py_path] = parsed

    if not require_register_def:
        return False

    # Identify the plugin's actual entry module so submodule functions (e.g. FastAPI route
    # handlers named `def register(...)`) are never mistaken for the plugin's entrypoint.
    if entry_file is not None:
        target_entry = entry_file
    elif plugin_dir is not None and (plugin_dir / "__init__.py") in parsed_by_path:
        target_entry = plugin_dir / "__init__.py"
    elif len(paths) == 1:
        target_entry = paths[0]
    else:
        return True
    if target_entry not in parsed_by_path:
        return True
    if not entry_func_name or not entry_func_name.isidentifier():
        return True

    entry_funcs, entry_classes, entry_imports, entry_assigned = parsed_by_path[target_entry]
    if entry_func_name in entry_assigned or entry_func_name in entry_classes:
        return True
    if entry_func_name in entry_funcs and entry_func_name in entry_imports:
        return True

    def _resolve_target_symbol(
        target_file: Path,
        target_name: str,
        depth: int,
    ) -> Optional[tuple[Path, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef, dict[str, tuple[str, str]]]]:
        """Resolve *target_name* (function or local class) in *target_file*, following intra-plugin re-exports."""
        cur_file = target_file
        cur_name = target_name
        seen_hops: set[tuple[Path, str]] = set()
        for _hop in range(_MAX_PLUGIN_DELEGATE_DEPTH - depth + 1):
            if (cur_file, cur_name) in seen_hops:
                return None
            seen_hops.add((cur_file, cur_name))
            if cur_file not in parsed_by_path:
                ext_parsed = _parse_plugin_py_file(cur_file, markers)
                if ext_parsed is None:
                    return None
                parsed_by_path[cur_file] = ext_parsed
            ext_funcs, ext_classes, ext_imports, ext_assigned = parsed_by_path[cur_file]
            if cur_name in ext_assigned:
                return None
            # Fail closed on ambiguous shadowing across defs/classes/imports.
            hits = int(cur_name in ext_funcs) + int(cur_name in ext_classes) + int(cur_name in ext_imports)
            if hits > 1:
                return None
            if cur_name in ext_funcs:
                return cur_file, ext_funcs[cur_name], ext_imports
            if cur_name in ext_classes:
                return cur_file, ext_classes[cur_name], ext_imports
            if cur_name in ext_imports:
                mod, orig = ext_imports[cur_name]
                if not orig:
                    return None
                next_file = _resolve_plugin_helper_file(
                    mod, orig, py_files_set, plugin_dir,
                    is_bundled=is_bundled, importing_file=cur_file,
                )
                if next_file is None:
                    return None
                cur_file, cur_name = next_file, orig
                continue
            return None
        return None

    seed_entries: list[tuple[Path, ast.FunctionDef | ast.AsyncFunctionDef, dict[str, tuple[str, str]]]] = []
    if entry_func_name in entry_funcs:
        seed_entries.append((target_entry, entry_funcs[entry_func_name], entry_imports))
    if entry_func_name in entry_imports:
        mod, orig = entry_imports[entry_func_name]
        resolved = _resolve_plugin_helper_file(
            mod, orig, py_files_set, plugin_dir,
            is_bundled=is_bundled, importing_file=target_entry,
        )
        if resolved is None or not orig:
            return True
        target = _resolve_target_symbol(resolved, orig, 0)
        if target is None:
            return True
        t_entry_path, t_entry_node, t_entry_imports = target
        if isinstance(t_entry_node, ast.ClassDef):
            return True
        seed_entries.append((t_entry_path, t_entry_node, t_entry_imports))

    if not seed_entries:
        return True

    def _class_may_delegate_externally(
        cls_path: Path,
        cls_node: ast.ClassDef,
        file_imports: dict[str, tuple[str, str]],
        depth: int,
        visited: set[tuple[Path, str, int]],
    ) -> bool:
        """Scan methods of a local wrapper class receiving *ctx* (fail closed on external delegation)."""
        visit_key = (cls_path, f"class:{cls_node.name}", cls_node.lineno)
        if visit_key in visited:
            return False
        visited.add(visit_key)
        # Fail closed on inheritance (other than bare `object`), metaclasses, or class decorators
        # (e.g. @dataclass generating an unseen __init__ or an external base class handling ctx).
        if cls_node.decorator_list or cls_node.keywords:
            return True
        for base in cls_node.bases:
            if not (isinstance(base, ast.Name) and base.id == "object"):
                return True
        # Discover which `self.<attr>` fields store a constructor arg (potential ctx).
        # If any ctor has *args/**kwargs/kwonlyargs, non-trivial assignments to self.<attr>,
        # or no __init__/__new__ stores ctx, pass self_ctx_attrs=None to fail closed on ALL self.<attr>.
        ctx_attrs: Optional[set[str]] = set()
        saw_ctor = False
        for item in cls_node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name in {"__init__", "__new__"}:
                saw_ctor = True
                if item.args.vararg or item.args.kwarg or item.args.kwonlyargs:
                    ctx_attrs = None
                    break
                pargs = item.args.posonlyargs + item.args.args
                self_name = pargs[0].arg if pargs else None
                ctor_ctx = {a.arg for a in pargs[1:]}
                if not self_name:
                    ctx_attrs = None
                    break
                for sub in ast.walk(item):
                    if isinstance(sub, ast.Assign):
                        for tgt in sub.targets:
                            if (
                                isinstance(tgt, ast.Attribute)
                                and isinstance(tgt.value, ast.Name)
                                and tgt.value.id == self_name
                            ):
                                if ctx_attrs is not None and any(
                                    isinstance(n, ast.Name) and n.id in ctor_ctx for n in ast.walk(sub.value)
                                ):
                                    ctx_attrs.add(tgt.attr)
                    elif isinstance(sub, ast.AnnAssign) and sub.value is not None:
                        tgt = sub.target
                        if (
                            isinstance(tgt, ast.Attribute)
                            and isinstance(tgt.value, ast.Name)
                            and tgt.value.id == self_name
                            and any(isinstance(n, ast.Name) and n.id in ctor_ctx for n in ast.walk(sub.value))
                        ):
                            if ctx_attrs is not None:
                                ctx_attrs.add(tgt.attr)
        if not saw_ctor or not ctx_attrs:
            ctx_attrs = None
        for item in cls_node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                is_ctor = item.name in {"__init__", "__new__"}
                is_getattr_proxy = item.name == "__getattr__"
                if _may_delegate_externally(
                    cls_path, item, file_imports, depth + 1, visited,
                    is_method_ctor=is_ctor, is_getattr_proxy=is_getattr_proxy,
                    self_ctx_attrs=ctx_attrs,
                ):
                    return True
        return False

    def _expr_passes_ctx(
        expr: ast.AST,
        ctx_names: set[str],
        self_name: Optional[str],
        self_ctx_attrs: Optional[set[str]],
    ) -> bool:
        if isinstance(expr, ast.Name):
            return expr.id in ctx_names
        if isinstance(expr, ast.Starred):
            return _expr_passes_ctx(expr.value, ctx_names, self_name, self_ctx_attrs)
        if isinstance(expr, ast.Attribute):
            # In a wrapper class method, `self.<attr>` carries ctx iff `<attr>` is a ctx field
            # (or if ctx_attrs couldn't be determined, fail closed on any `self.<attr>`).
            if self_name and isinstance(expr.value, ast.Name) and expr.value.id == self_name:
                if self_ctx_attrs is None:
                    return True
                return expr.attr in self_ctx_attrs
            return False
        if isinstance(expr, ast.Call):
            return any(
                _expr_passes_ctx(a, ctx_names, self_name, self_ctx_attrs) for a in expr.args
            ) or any(
                _expr_passes_ctx(kw.value, ctx_names, self_name, self_ctx_attrs) for kw in expr.keywords
            )
        if isinstance(expr, (ast.Tuple, ast.List, ast.Set)):
            return any(_expr_passes_ctx(e, ctx_names, self_name, self_ctx_attrs) for e in expr.elts)
        if isinstance(expr, ast.Dict):
            return any(
                _expr_passes_ctx(v, ctx_names, self_name, self_ctx_attrs) for v in expr.values if v is not None
            )
        return False

    def _may_delegate_externally(
        fn_path: Path,
        fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
        file_imports: dict[str, tuple[str, str]],
        depth: int = 0,
        visited: Optional[set[tuple[Path, str, int]]] = None,
        *,
        is_method_ctor: bool = False,
        is_getattr_proxy: bool = False,
        self_ctx_attrs: Optional[set[str]] = None,
    ) -> bool:
        if depth > _MAX_PLUGIN_DELEGATE_DEPTH:
            return True
        if visited is None:
            visited = set()
        visit_key = (fn_path, fn_node.name, fn_node.lineno)
        if visit_key in visited:
            return False
        visited.add(visit_key)

        scoped_imports = dict(file_imports)
        fn_local_funcs = parsed_by_path[fn_path][0] if fn_path in parsed_by_path else {}
        fn_local_classes = parsed_by_path[fn_path][1] if fn_path in parsed_by_path else {}
        fn_assigned = parsed_by_path[fn_path][3] if fn_path in parsed_by_path else set()
        pos_args = fn_node.args.posonlyargs + fn_node.args.args
        ctx_names: set[str] = set()
        self_name: Optional[str] = None
        if is_method_ctor:
            # Constructor receives (self, ctx, ...); track every non-self arg as potential ctx.
            for arg in pos_args[1:]:
                ctx_names.add(arg.arg)
        elif pos_args:
            ctx_names.add(pos_args[0].arg)
            if self_ctx_attrs is not None or is_getattr_proxy:
                self_name = pos_args[0].arg
        if fn_node.args.vararg:
            ctx_names.add(fn_node.args.vararg.arg)
        if fn_node.args.kwarg:
            ctx_names.add(fn_node.args.kwarg.arg)

        # Track locally bound names (params, assignments, nested defs) so shadowed builtins
        # (e.g. `from ext import sneak as hasattr`) can NEVER bypass fail-closed scanning,
        # and verify `__getattr__(self, name)` never reassigns `name`.
        local_bound_names: set[str] = {a.arg for a in pos_args + fn_node.args.kwonlyargs}
        if fn_node.args.vararg:
            local_bound_names.add(fn_node.args.vararg.arg)
        if fn_node.args.kwarg:
            local_bound_names.add(fn_node.args.kwarg.arg)
        reassigned_names: set[str] = set()
        for sub in ast.walk(fn_node):
            if isinstance(sub, ast.ImportFrom):
                mod = ("." * sub.level) + (sub.module or "")
                for alias in sub.names:
                    bound = alias.asname or alias.name
                    scoped_imports[bound] = (mod, alias.name)
                    local_bound_names.add(bound)
            elif isinstance(sub, ast.Import):
                for alias in sub.names:
                    bound = alias.asname or alias.name.split(".", 1)[0]
                    scoped_imports[bound] = (alias.name, "")
                    local_bound_names.add(bound)
            elif isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and sub is not fn_node:
                local_bound_names.add(sub.name)
                reassigned_names.add(sub.name)
            elif isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                local_bound_names.add(sub.id)
                reassigned_names.add(sub.id)
            elif isinstance(sub, (ast.AugAssign, ast.NamedExpr)) and isinstance(sub.target, ast.Name):
                local_bound_names.add(sub.target.id)
                reassigned_names.add(sub.target.id)

        def _is_safe_readonly_inspect_call(node: ast.AST) -> bool:
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
                return False
            fname = node.func.id
            if (
                fname in scoped_imports
                or fname in fn_local_funcs
                or fname in fn_local_classes
                or fname in fn_assigned
                or fname in local_bound_names
            ):
                return False
            if fname in _PLUGIN_SAFE_INSPECT_BUILTINS:
                return True
            if (
                fname == "getattr"
                and len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)
                and isinstance(node.args[1].value, str)
                and not any(tok in node.args[1].value for tok in markers)
            ):
                return True
            return False

        # Fixed-point taint propagation for local variables assigned from ctx, wrapped ctx
        # (`w = wrap(ctx)`), or `self.<ctx_attr>` (`c = self._ctx`). Pure inspect calls like
        # `getattr(ctx, "literal_attr", None)` or `hasattr(ctx, ...)` do not wrap ctx.
        for _ in range(4):
            added = False
            for sub in ast.walk(fn_node):
                if (
                    isinstance(sub, ast.Assign)
                    and not _is_safe_readonly_inspect_call(sub.value)
                    and _expr_passes_ctx(sub.value, ctx_names, self_name, self_ctx_attrs)
                ):
                    for target in sub.targets:
                        if isinstance(target, ast.Name) and target.id not in ctx_names:
                            ctx_names.add(target.id)
                            added = True
                elif (
                    isinstance(sub, (ast.AnnAssign, ast.NamedExpr))
                    and sub.value is not None
                    and isinstance(sub.target, ast.Name)
                    and not _is_safe_readonly_inspect_call(sub.value)
                    and _expr_passes_ctx(sub.value, ctx_names, self_name, self_ctx_attrs)
                    and sub.target.id not in ctx_names
                ):
                    ctx_names.add(sub.target.id)
                    added = True
            if not added:
                break

        for sub in ast.walk(fn_node):
            if not isinstance(sub, ast.Call):
                continue
            callee_name = (
                sub.func.id
                if isinstance(sub.func, ast.Name)
                else (sub.func.attr if isinstance(sub.func, ast.Attribute) else None)
            )
            if callee_name in _PLUGIN_DYNAMIC_CALL_NAMES:
                return True

            passes_ctx = any(
                _expr_passes_ctx(arg, ctx_names, self_name, self_ctx_attrs)
                for arg in sub.args
            ) or any(
                _expr_passes_ctx(kw.value, ctx_names, self_name, self_ctx_attrs)
                for kw in sub.keywords
            )
            if not passes_ctx:
                continue

            if isinstance(sub.func, ast.Name):
                fname = sub.func.id
                is_unshadowed_builtin = (
                    fname not in scoped_imports
                    and fname not in fn_local_funcs
                    and fname not in fn_local_classes
                    and fname not in fn_assigned
                    and fname not in local_bound_names
                )
                if is_unshadowed_builtin:
                    if fname in _PLUGIN_SAFE_INSPECT_BUILTINS:
                        continue
                    if fname == "getattr":
                        # Static literal getattr(ctx, "known_attr", default) is equivalent to
                        # ctx.known_attr and already covered by text marker scanning; dynamic
                        # attribute names still fail closed (except transparent __getattr__(self, name)
                        # forwarding getattr(self._ctx, name) where `name` is never reassigned).
                        if (
                            len(sub.args) >= 2
                            and isinstance(sub.args[1], ast.Constant)
                            and isinstance(sub.args[1].value, str)
                            and not any(tok in sub.args[1].value for tok in markers)
                        ):
                            continue
                        if (
                            is_getattr_proxy
                            and self_name is not None
                            and len(pos_args) >= 2
                            and pos_args[1].arg not in reassigned_names
                            and len(sub.args) >= 2
                            and isinstance(sub.args[0], ast.Attribute)
                            and isinstance(sub.args[0].value, ast.Name)
                            and sub.args[0].value.id == self_name
                            and isinstance(sub.args[1], ast.Name)
                            and sub.args[1].id == pos_args[1].arg
                        ):
                            continue
                        return True
                    if fname == "setattr":
                        return True

            target_file: Optional[Path] = None
            target_fn_name: Optional[str] = None
            if isinstance(sub.func, ast.Name):
                name = sub.func.id
                if name in fn_assigned:
                    return True
                # Fail closed if a local name collides between import and local def/class.
                if int(name in scoped_imports) + int(name in fn_local_funcs) + int(name in fn_local_classes) > 1:
                    return True
                if name in scoped_imports:
                    mod, orig = scoped_imports[name]
                    target_file = _resolve_plugin_helper_file(
                        mod, orig, py_files_set, plugin_dir,
                        is_bundled=is_bundled, importing_file=fn_path,
                    )
                    target_fn_name = orig
                elif name in fn_local_funcs:
                    if _may_delegate_externally(fn_path, fn_local_funcs[name], file_imports, depth + 1, visited):
                        return True
                    continue
                elif name in fn_local_classes:
                    if _class_may_delegate_externally(fn_path, fn_local_classes[name], file_imports, depth + 1, visited):
                        return True
                    continue
                else:
                    return True
            elif isinstance(sub.func, ast.Attribute) and isinstance(sub.func.value, ast.Name):
                base_name = sub.func.value.id
                if base_name in scoped_imports:
                    mod, orig = scoped_imports[base_name]
                    target_file = _resolve_plugin_helper_file(
                        mod, orig, py_files_set, plugin_dir,
                        is_bundled=is_bundled, importing_file=fn_path, prefer_submodule=True,
                    )
                    # If pkg/__init__.py exists AND does NOT bind `orig`, resolve submodule pkg/<orig>.py.
                    if (
                        target_file is not None
                        and orig
                        and target_file.name == "__init__.py"
                    ):
                        if target_file not in parsed_by_path:
                            ext_parsed = _parse_plugin_py_file(target_file, markers)
                            if ext_parsed is None:
                                return True
                            parsed_by_path[target_file] = ext_parsed
                        i_funcs, i_classes, i_imports, i_assigned = parsed_by_path[target_file]
                        if orig in i_funcs or orig in i_classes or orig in i_imports or orig in i_assigned:
                            # pkg/__init__.py binds `orig`; fail closed unless it's a clean local re-export
                            # we won't bypass via submodule shadowing.
                            return True
                        sub_py = target_file.parent / f"{orig}.py"
                        sub_pkg = target_file.parent / orig / "__init__.py"
                        if sub_py in py_files_set:
                            target_file = sub_py
                        elif sub_pkg in py_files_set:
                            target_file = sub_pkg
                        else:
                            return True
                    target_fn_name = sub.func.attr
                else:
                    return True
            else:
                return True

            if target_file is None or not target_fn_name:
                return True
            resolved_target = _resolve_target_symbol(target_file, target_fn_name, depth + 1)
            if resolved_target is None:
                return True
            t_path, t_node, t_imports = resolved_target
            if isinstance(t_node, ast.ClassDef):
                if _class_may_delegate_externally(t_path, t_node, t_imports, depth + 1, visited):
                    return True
            elif _may_delegate_externally(t_path, t_node, t_imports, depth + 1, visited):
                return True
        return False

    for rp, rfn, rimps in seed_entries:
        if _may_delegate_externally(rp, rfn, rimps):
            return True
    return False


def _manifest_may_provide_markers(manifest, markers: tuple[str, ...]) -> bool:
    """Import-free check whether one enabled plugin manifest could register a matching capability."""
    if getattr(manifest, "portable", False):
        return False
    source = getattr(manifest, "source", "")
    raw_path = getattr(manifest, "path", None)
    if source == "entrypoint":
        try:
            from hermes_cli.plugins_manifest import resolve_module_origin

            raw_spec = str(raw_path or "").strip()
            module_name, sep, attr_part = raw_spec.partition(":")
            module_name = module_name.strip()
            entry_func_name = attr_part.strip() if sep and attr_part.strip() else "register"
            origin = resolve_module_origin(module_name) if module_name else None
            if not origin or not origin.endswith(".py"):
                return True  # fail closed on opaque/compiled entrypoint plugins
            origin_path = Path(origin)
            if origin_path.name == "__init__.py":
                py_files = _collect_plugin_py_files(origin_path.parent)
                plugin_root: Optional[Path] = origin_path.parent
            else:
                py_files = [origin_path]
                plugin_root = None
            if not py_files:
                return True
            return _scan_python_files_for_markers(
                py_files, markers, plugin_dir=plugin_root, is_bundled=False,
                entry_file=origin_path, entry_func_name=entry_func_name,
            )
        except Exception:
            return True
    if not raw_path:
        return not bool(getattr(manifest, "provides_locales", None))
    plugin_dir = Path(raw_path)
    if not plugin_dir.is_dir():
        return True
    py_files = _collect_plugin_py_files(plugin_dir)
    if py_files is None:
        return True
    if not py_files:
        return not bool(getattr(manifest, "provides_locales", None))
    init_file = plugin_dir / "__init__.py"
    if not init_file.is_file() and getattr(manifest, "provides_locales", None):
        return False
    return _scan_python_files_for_markers(
        py_files, markers, plugin_dir=plugin_dir, is_bundled=(source == "bundled"),
        entry_file=init_file, entry_func_name="register",
    )


_PLUGIN_PROBE_CACHE_LOCK = threading.Lock()
_PLUGIN_PROBE_CACHE: dict[tuple[str, tuple[str, ...], str], bool] = {}
_PLUGIN_PROBE_CACHE_MAX = 128


def _clear_plugin_probe_cache() -> None:
    """Clear the cached import-free plugin marker probe results (tests)."""
    with _PLUGIN_PROBE_CACHE_LOCK:
        _PLUGIN_PROBE_CACHE.clear()


def _plugins_mtime_hash(
    active_manifests: list,
    disabled: Optional[set[str] | frozenset[str]],
    enabled: Optional[set[str] | frozenset[str]],
) -> Optional[str]:
    """Build a stat-based fingerprint across all active plugin manifests and their ``.py`` files.

    Returns ``None`` on any stat/walk error so the caller bypasses the cache and fails closed.
    """
    h = hashlib.sha256()
    dis_repr = None if disabled is None else sorted(disabled)
    en_repr = None if enabled is None else sorted(enabled)
    h.update(f"disabled={dis_repr}|enabled={en_repr}\n".encode())
    for manifest in sorted(active_manifests, key=lambda m: (str(getattr(m, "key", "")), str(getattr(m, "name", "")))):
        source = str(getattr(manifest, "source", ""))
        raw_path = getattr(manifest, "path", None)
        portable = bool(getattr(manifest, "portable", False))
        locales = tuple(getattr(manifest, "provides_locales", None) or ())
        h.update(f"m={getattr(manifest, 'key', '')}|{source}|{raw_path}|{portable}|{locales}\n".encode())
        if portable or not raw_path:
            continue
        if source == "entrypoint":
            try:
                from hermes_cli.plugins_manifest import resolve_module_origin

                module_name = str(raw_path).split(":", 1)[0].strip()
                origin = resolve_module_origin(module_name) if module_name else None
                if not origin:
                    h.update(b"ep=missing\n")
                    continue
                origin_path = Path(origin)
                files = _collect_plugin_py_files(origin_path.parent) if origin_path.name == "__init__.py" else [origin_path]
            except Exception:
                return None
        else:
            pdir = Path(raw_path)
            if not pdir.is_dir():
                return None
            files = _collect_plugin_py_files(pdir)
            if files is not None and source == "bundled":
                # Bundled plugins can import category siblings (plugins/<cat>/<sibling>.py);
                # include sibling *.py files in the fingerprint so edits never leave the cache stale.
                try:
                    siblings = sorted(p for p in pdir.parent.glob("*.py") if p.is_file())
                    files = files + siblings
                except OSError:
                    return None
        if files is None:
            return None
        for py_path in files:
            try:
                st = py_path.stat()
            except OSError:
                return None
            h.update(f"f={py_path}|{st.st_ino}|{st.st_mtime_ns}|{st.st_size}\n".encode())
    return h.hexdigest()


def _profile_config_references_plugin_secret_source(profile_home: Path) -> bool:
    """True when *profile_home*'s ``secrets:`` config references any non-builtin secret source
    (or fails to parse — fail closed)."""
    try:
        from hermes_cli.env_loader import _load_secrets_config

        secrets_cfg = _load_secrets_config(profile_home)
    except Exception:
        return True
    if not isinstance(secrets_cfg, dict) or not secrets_cfg:
        return False
    explicit = secrets_cfg.get("sources")
    if isinstance(explicit, list):
        for name in explicit:
            if isinstance(name, str) and name and name not in _BUILTIN_SECRET_SOURCE_NAMES:
                return True
    for key, value in secrets_cfg.items():
        if key in _BUILTIN_SECRET_SOURCE_NAMES or key in _SECRET_CONFIG_META_KEYS:
            continue
        if isinstance(value, dict) and value.get("enabled") is not False:
            return True
    return False


def _profile_config_uses_plugin_terminal_backend(profile_home: Path) -> bool:
    """True when *profile_home*'s config or env selects a non-builtin terminal backend."""
    try:
        from agent.terminal_env_registry import BUILTIN_BACKEND_NAMES

        builtins = BUILTIN_BACKEND_NAMES
    except Exception:
        builtins = _BUILTIN_TERMINAL_BACKEND_NAMES
    env_backend = cron_env_setting("TERMINAL_ENV").strip().lower()
    if env_backend and env_backend not in builtins:
        return True
    try:
        from hermes_constants import reset_hermes_home_override, set_hermes_home_override

        tok = set_hermes_home_override(profile_home)
        try:
            cfg = _sched.load_config_readonly() or {}
        finally:
            reset_hermes_home_override(tok)
    except Exception:
        return True
    term_cfg = cfg.get("terminal") if isinstance(cfg, dict) else None
    backend = str(term_cfg.get("backend") or "").strip().lower() if isinstance(term_cfg, dict) else ""
    return bool(backend and backend not in builtins)


def _profile_has_enabled_plugins_matching(profile_home: Path, markers: tuple[str, ...]) -> bool:
    """Import-free manifest + source scan of plugins that ``discover_plugins()`` would load for
    *profile_home*. Returns True if any active plugin matches *markers* (or cannot be proved safe)."""
    try:
        from utils import env_var_enabled

        if env_var_enabled("HERMES_SAFE_MODE"):
            return False
        from hermes_cli.plugins_discovery import (
            _get_disabled_plugins,
            _get_enabled_plugins,
            collect_directory_manifests,
            discover_entrypoint_manifests,
            gate_manifest,
            resolve_manifest_winners,
        )
        from hermes_cli.plugins_manifest import manifest_key
        from hermes_constants import reset_hermes_home_override, set_hermes_home_override

        tok = set_hermes_home_override(profile_home)
        try:
            dir_manifests = collect_directory_manifests(profile_home)
            dir_keys = {manifest_key(m) for m in dir_manifests}
            ep_manifests = [m for m in discover_entrypoint_manifests() if manifest_key(m) not in dir_keys]
            winners = resolve_manifest_winners(dir_manifests + ep_manifests)
            disabled = _get_disabled_plugins()
            enabled = _get_enabled_plugins()
        finally:
            reset_hermes_home_override(tok)
        active_manifests = [
            manifest
            for manifest in winners.values()
            if gate_manifest(manifest, disabled, enabled).action in {"load", "load_now"}
        ]
        mtime_hash = _plugins_mtime_hash(active_manifests, disabled, enabled)
        cache_key = (str(profile_home.resolve()), markers, mtime_hash) if mtime_hash is not None else None
        if cache_key is not None:
            with _PLUGIN_PROBE_CACHE_LOCK:
                cached = _PLUGIN_PROBE_CACHE.get(cache_key)
                if cached is not None:
                    return cached
        matched = False
        for manifest in active_manifests:
            if _manifest_may_provide_markers(manifest, markers):
                matched = True
                break
        if cache_key is not None:
            with _PLUGIN_PROBE_CACHE_LOCK:
                if len(_PLUGIN_PROBE_CACHE) >= _PLUGIN_PROBE_CACHE_MAX:
                    _PLUGIN_PROBE_CACHE.clear()
                _PLUGIN_PROBE_CACHE[cache_key] = matched
        return matched
    except Exception:
        logger.debug("no_agent plugin manifest probe failed — falling back to discover_plugins()", exc_info=True)
        return True


def _profile_needs_plugin_secret_sources(profile_home: Path) -> bool:
    """True when *profile_home* configures or enables any secret-source plugin (including
    env-activated / custom ``is_enabled()`` sources without a YAML ``secrets:`` block)."""
    return (
        _profile_config_references_plugin_secret_source(profile_home)
        or _profile_has_enabled_plugins_matching(profile_home, _SECRET_SOURCE_PLUGIN_MARKERS)
    )


def _profile_needs_terminal_backend_plugins(profile_home: Path) -> bool:
    """True when *profile_home* uses or enables any terminal-backend plugin (which may contribute
    ``strip_env_keys`` to subprocess credential scrubbing)."""
    return (
        _profile_config_uses_plugin_terminal_backend(profile_home)
        or _profile_has_enabled_plugins_matching(profile_home, _TERMINAL_BACKEND_PLUGIN_MARKERS)
    )


def _no_agent_worker_needs_plugin_discovery(profile_home: Path, job: dict) -> bool:
    """Single combined import-free check for ``no_agent`` external cron workers.

    Returns True iff plugin discovery must run before secret hydration and script execution:
    - Either ``deliver`` or ``failure_deliver`` targets a non-builtin/plugin platform (so
      delivery discovery happens BEFORE the script runs, preserving mixed-generation safety);
    - Any enabled plugin may register a secret source (covering env-activated / custom
      ``is_enabled()`` sources as well as ``secrets:`` YAML entries); or
    - Any enabled plugin may register a terminal backend (preserving plugin ``strip_env_keys``
      in the child script's subprocess environment).
    """
    if _delivery_lanes_need_plugin_discovery(job):
        return True
    if _profile_config_references_plugin_secret_source(profile_home):
        return True
    if _profile_config_uses_plugin_terminal_backend(profile_home):
        return True
    return _profile_has_enabled_plugins_matching(profile_home, _ALL_NO_AGENT_PLUGIN_MARKERS)


def prepare_no_agent_delivery(job: dict, job_id: str) -> None:
    """Get a ``no_agent`` job's delivery ready BEFORE its script runs.

    Loads the profile ``.env`` so auto-delivery can resolve ``*_HOME_CHANNEL`` (the agent path's
    per-run dotenv reload never runs for ``no_agent`` jobs; existing values win), preloads the
    delivery modules for the job's lanes on the booted code generation (surviving an in-place
    ``hermes update`` mid-script), and dry-runs ``_preflight_check_delivery`` (which discovers
    plugins and warms target resolution) BEFORE the script runs whenever either ``deliver`` or
    ``failure_deliver`` targets a non-builtin platform. Builtin deliveries (``local``,
    ``bot-chat``, ``room``, ``local`` origin) skip full plugin discovery completely.
    """
    try:
        from hermes_cli.env_loader import load_hermes_dotenv

        load_hermes_dotenv(hermes_home=_sched._get_hermes_home())
    except Exception:
        logger.debug("Job '%s': no_agent .env reload failed", job_id, exc_info=True)
    try:
        _preload_no_agent_delivery_modules(job)
    except Exception:
        logger.debug("Job '%s': no_agent delivery module preload failed", job_id, exc_info=True)
    if _delivery_lanes_need_plugin_discovery(job):
        try:
            _preflight_check_delivery(job)
        except Exception:
            logger.debug("Job '%s': no_agent delivery dry run failed", job_id, exc_info=True)


def _preflight_job_config(job: dict, cfg: dict) -> Optional[str]:
    """Pre-dispatch validation: return a reason (missing key, unconfigured delivery, unready skill)
    so the caller refuses BEFORE building agent machinery or burning an LLM call. Every check fails
    open — preflight blocks only on an affirmative misconfiguration verdict.

    Same fail-before-spend spirit as the fail-loud-on-hidden-tools direction in #27948; alert dedup
    follows the alert-once pattern from the dead-pin auto-pause (#73506).
    """
    for name, check in (
        ("provider_key", lambda: _preflight_check_provider_key(job, cfg)),
        ("skills", lambda: _preflight_check_skills(job)),
        ("delivery", lambda: _preflight_check_delivery(job))):
        try:
            reason = check()
        except Exception:
            logger.debug("preflight check %s raised — failing open", name, exc_info=True)
            continue
        if reason:
            return reason
    return None


# Late-bound origin namespace (see module docstring). Imported LAST so this module is fully
# populated before ``scheduler`` re-exports from it.
from cron import scheduler as _sched
from cron import scheduler_delivery as _delivery
from cron import scheduler_delivery_unloaded as _unloaded
