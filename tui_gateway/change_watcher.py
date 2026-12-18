"""Skin + config-change watcher: on-disk signatures for skin/pet/cron/sessions/platforms/
pairing/bot-relay state and the broadcast loop that pushes *.changed events. Bodies are
rebound onto server.py's globals at install time (method_ctx.bind_module)."""

from __future__ import annotations

import contextlib
import hashlib
import itertools
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .change_notice_log import ChangeNoticeLog
from .method_ctx import HandlerRegistry, bind_module
from .transport import post_frame

if TYPE_CHECKING:
    _served_profile_homes: set[Path]
    _live_transports: set[Any]
    _live_transports_lock: threading.Lock
    _stdio_is_rpc_channel: bool

    def _active_config_path() -> Path: ...
    def profile_name_for_home(home: Path) -> str | None: ...
    def _launch_home() -> Path: ...
    def _event_frame(event_type: str, session_id: str, payload: dict) -> dict: ...
    def _broadcast_global_event(event_type: str, payload: dict, *, skip: set | None = None) -> None: ...

_registry = HandlerRegistry()
_change_notice_log = ChangeNoticeLog()
_sessions_broadcast_count = itertools.count(1)
_projects_broadcast_count = itertools.count(1)


def resolve_skin() -> dict:
    return skin_payload(_load_cfg())


def skin_payload(config: dict) -> dict:
    """The ``skin.changed`` / ``gateway.ready`` skin for ``config``'s ``display.skin`` (``{}`` when the
    skin engine fails). Pure of server state: the shared owner calls it under the profile's scope."""
    try:
        from hermes_cli.skin_engine import init_skin_from_config, get_active_skin
        init_skin_from_config(config)
        skin = get_active_skin()
        # light/dark are paired palettes: the TUI prefers the block matching terminal polarity.
        return {
            "name": skin.name, "colors": skin.colors,
            "light_colors": skin.light_colors, "dark_colors": skin.dark_colors,
            "branding": skin.branding, "banner_logo": skin.banner_logo,
            "banner_hero": skin.banner_hero, "tool_prefix": skin.tool_prefix,
            "help_header": (skin.branding or {}).get("help_header", ""),
            # Raw user CSS for the desktop GUI's <style> tag (32 KiB cap in the skin engine).
            "customCSS": skin.custom_css}
    except Exception:  # health: allow BLE001 -- moved unchanged from resolve_skin (main keeps the same handler): a broken skin file boots the default theme
        return {}


def skin_etag(payload: dict) -> str:
    """Content etag of a resolved skin payload (``""`` for an empty/failed resolution).

    ``gateway.ready.skin_etag`` and the folded handshake's ``skin_etag`` carry it, so a client that
    already holds this skin can tell it is unchanged without comparing the body.
    """
    if not payload:
        return ""
    try:
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    except (TypeError, ValueError):
        return ""
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


#: ``(home, skin signature, resolver)`` → ``(payload, etag)`` of one resolution. ``resolve_skin()`` is
#: config I/O plus the skin engine's parse, and EVERY connect asked for it; the signature is the same
#: one the watcher broadcasts on, so a name switch or a live colour edit still resolves, and a swapped
#: resolver never serves another's answer. Bounded: the key space is (homes × skin states), and a
#: stale entry is never served (the key includes the signature). The payload is shared and read-only
#: by convention — consumers serialise it.
_skin_resolution: dict[tuple, tuple[dict, str]] = {}
_skin_resolution_lock = threading.Lock()
_SKIN_RESOLUTION_MAX = 64


# The signature of a snapshot whose skin kept moving under every read: real ones carry a name and a
# non-negative mtime or None, so a watcher baseline seeded from it never matches one.
_UNSETTLED_SKIN_SIG = ("", -1.0)


def resolve_skin_snapshot() -> tuple[dict, str, tuple]:
    """``(skin, etag, signature)`` for the active skin, resolved at most once per skin signature. The
    signature is the one the skin was resolved under: a watcher baseline seeded from it matches
    exactly what the caller sent. A skin that moves between the signature and the read is read again."""
    resolver = resolve_skin
    home = str(_watcher_home())
    for _attempt in range(3):
        sig = _skin_sig()
        key = (home, sig, resolver)
        with _skin_resolution_lock:
            resolved = _skin_resolution.get(key)
            if resolved is None:
                payload = resolver()
                resolved = (payload, skin_etag(payload) if isinstance(payload, dict) else "")
                if _skin_sig() != sig:
                    continue  # the body may be newer than ``sig``: neither cache nor return the pair
                if len(_skin_resolution) >= _SKIN_RESOLUTION_MAX:
                    _skin_resolution.clear()  # homes/skins that moved away never come back to this exact sig
                _skin_resolution[key] = resolved
        return (*resolved, sig)
    # Still moving after every read: no signature matches this body. One that matches nothing makes
    # the next tick send whatever skin is current then (at worst again), even one that moved back.
    return (*resolved, _UNSETTLED_SKIN_SIG)


def resolve_skin_with_etag() -> tuple[dict, str]:
    """``(skin, etag)`` for the active skin, resolved at most once per skin signature."""
    payload, etag, _sig = resolve_skin_snapshot()
    return payload, etag


# (name, user-file mtime) of the last skin broadcast: ``skin.changed`` fires on a name
# switch OR a live color edit of the active skin, and nothing else.
_last_skin_sig: tuple[str, float | None] | None = None


def _watcher_home() -> Path:
    """Active profile home for the change watcher's signature probes."""
    override = get_hermes_home_override()
    return Path(override if isinstance(override, str) and override else _hermes_home)


def _watcher_mtime_ns(path: Path):
    """``st_mtime_ns`` of ``path``, or None when it cannot be stat'ed."""
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return None


def _home_mtime_ns(*parts: str):
    return _watcher_mtime_ns(_watcher_home().joinpath(*parts))


def _newest_mtime_ns(paths) -> int | None:
    """Max ``st_mtime_ns`` across ``paths`` (unstat-able ignored); None when none stat'ed."""
    return max((m for m in map(_watcher_mtime_ns, paths) if m is not None), default=None)


def _files_sig(paths) -> tuple:
    """Sorted ``(path, mtime_ns, size)`` per stat-able file in ``paths``.

    For multi-file signatures, unlike a newest-mtime max: a file added, removed or rewritten in
    the same timestamp tick as the current newest one (coarse-mtime filesystems) still moves it.
    """
    entries = []
    for path in paths:
        with contextlib.suppress(OSError):
            st = path.stat()
            entries.append((str(path), st.st_mtime_ns, st.st_size))
    return tuple(sorted(entries))


_skin_name_cache: dict[str, tuple[object, object, str | None, str]] = {}
_SKIN_NAME_CACHE_MAX = 64


def _skin_sig() -> tuple[str, float | None]:
    """(active skin name, its user-file mtime). Built-ins have no file, so only
    their name moves; a user skin's mtime lets an in-place color edit repaint too.

    Stat-caches the resolved skin name behind ``config.yaml`` (and managed config)
    file versions when using the file config backend and ``display.skin`` has no
    ``${VAR}`` reference, avoiding re-parsing every profile's ``.env`` file twice
    per second on the watcher loop."""
    from hermes_cli.config import read_user_config_raw
    from hermes_cli.config_backend import config_cache_version_or_none, supports_file_tooling
    from hermes_cli.config_effective import load_user_config_effective
    from hermes_cli.managed_scope import get_managed_dir
    from hermes_cli.skin_engine import configured_skin_name

    home = _watcher_home()
    name: str | None = None
    stock_loader = (
        getattr(_load_cfg, "__module__", "") == "tui_gateway.server"
        and getattr(_load_cfg, "__name__", "") == "_load_cfg"
    )
    can_cache = supports_file_tooling() and stock_loader
    user_cfg = _active_config_path()
    managed_dir = get_managed_dir()
    managed_cfg = (managed_dir / "config.yaml") if managed_dir is not None else None
    cache_key: str | None = None
    ver_tuple: tuple[object, object, str | None] | None = None

    if can_cache:
        # FileBackend.cache_version already embeds a content digest in element 4 whenever
        # mtime or ctime is inside the 2s racy window, so comparing the full tuple is exact.
        user_ver = config_cache_version_or_none(user_cfg)
        managed_ver = config_cache_version_or_none(managed_cfg) if managed_cfg is not None else None
        cache_key = str(_resolve_path_cached(home))
        env_skin = os.environ.get("HERMES_SKIN")
        ver_tuple = (user_ver, managed_ver, env_skin)
        cached = _skin_name_cache.get(cache_key)
        if cached is not None and cached[:3] == ver_tuple:
            name = cached[3]

    if name is None:
        if stock_loader:
            config: dict = {}
            with contextlib.suppress(Exception):  # as _load_cfg, without copying every served home's config
                config = load_user_config_effective(user_cfg, want_deepcopy=False)
            name = configured_skin_name(config)
        else:
            name = configured_skin_name(_load_cfg())
        if cache_key is not None and ver_tuple is not None:
            has_env = False
            for cfg_path in (user_cfg, managed_cfg):
                if cfg_path is None:
                    continue
                try:
                    raw = read_user_config_raw(cfg_path)
                except Exception:
                    has_env = True
                    break
                raw_display = raw.get("display") if isinstance(raw, dict) else None
                raw_skin = raw_display.get("skin") if isinstance(raw_display, dict) else None
                if isinstance(raw_skin, str) and "${" in raw_skin:
                    has_env = True
                    break
            if not has_env:
                if len(_skin_name_cache) >= _SKIN_NAME_CACHE_MAX:
                    _skin_name_cache.clear()
                _skin_name_cache[cache_key] = (*ver_tuple, name)

    try:
        return name, (home / "skins" / f"{name}.yaml").stat().st_mtime
    except OSError:
        return name, None


# A multiplexed gateway serves other profiles' TUIs from this one watcher thread (no profile
# override): their baselines live here, keyed by home, and their repaints go to their own peers only
# (main ran one gateway per profile, so a work TUI never saw the launch home's skin).
_skin_sig_by_home: dict[str, tuple[str, float | None]] = {}
# The watcher tick and a connect's ready both take first sight of a newly served home: exactly one
# of them seeds its baseline, and that one announces it to the host tabs already open.
_skin_seed_lock = threading.Lock()


def _skin_sig_key(home: str | Path) -> str:
    """Canonical key for ``_skin_sig_by_home`` so symlinked and resolved spellings share one baseline."""
    return str(_resolve_path_cached(Path(home)))


def _seed_skin_baseline(home_str: str, sig: tuple | None = None) -> bool:
    """Record *home_str*'s skin signature (*sig*, else read now) unless one is already kept; True when
    this call seeded it."""
    if sig is None:
        sig = _under_home(home_str, _skin_sig)
    key = _skin_sig_key(home_str)
    with _skin_seed_lock:
        if key in _skin_sig_by_home:
            return False
        _skin_sig_by_home[key] = sig
        return True


def _skin_home_for(profile_id) -> str | None:
    """The profile home a peer's skin follows, or None for the launch home (the ambient scope)."""
    with contextlib.suppress(Exception):
        home = Path(str(profile_id))
        if home.is_absolute() and home.is_dir() and home.resolve() != Path(_hermes_home).resolve():
            return str(home)
    return None


def _under_home(home: str, fn):
    token = set_hermes_home_override(home)
    try:
        return fn()
    finally:
        reset_hermes_home_override(token)


def _note_skin_broadcast() -> None:
    """Sync the baseline after the /skin RPC emits so the watcher doesn't re-broadcast it."""
    global _last_skin_sig
    with contextlib.suppress(Exception):
        if home := _skin_home_for(get_hermes_home_override()):
            sig = _skin_sig()
            key = _skin_sig_key(home)
            with _skin_seed_lock:
                _skin_sig_by_home[key] = sig
        else:
            _last_skin_sig = _skin_sig()


def _skin_payload_for_profile(payload: dict, profile: str) -> dict:
    """Shallow copy of *payload* tagged with its owning *profile* (never mutates cached skins)."""
    if not isinstance(payload, dict) or not payload:
        return {}
    return {**payload, "profile": profile}


def _skin_transports() -> tuple[dict[str, list], list]:
    """Live transports for skin fan-out: the host-scoped Desktop/Webapp peers, and profile-bound peers
    by ``transport.skin_home``. Every other peer follows the launch home. Host scope wins: a Webapp
    tab whose ticket names a secondary has both, and it follows every profile."""
    with _live_transports_lock:
        targets = list(_live_transports)
    by_home: dict[str, list] = {}
    host_scoped: list = []
    for transport in targets:
        if getattr(transport, "host_scoped", False):
            host_scoped.append(transport)
        elif home := getattr(transport, "skin_home", None):
            by_home.setdefault(str(home), []).append(transport)
    return by_home, host_scoped


def _write_skin_frame(peers: list, payload: dict) -> None:
    if peers:
        frame = _event_frame("skin.changed", "", payload)
        for peer in peers:
            with contextlib.suppress(Exception):
                post_frame(peer, frame)


def _deliver_skin(home: Path, payload: dict, transports: tuple[dict[str, list], list], launch: Path) -> None:
    """The one ``skin.changed`` fan-out for *home*'s skin, shared by ``config.set skin`` and the watcher:
    untagged to the peers that follow *home* (for the launch home, every unbound peer through the
    stdio-aware global broadcast), and tagged with its profile to host-scoped sockets."""
    by_home, host_scoped = transports
    launch_resolved = _resolve_path_cached(launch)
    target = _resolve_path_cached(home)
    if target == launch_resolved:
        skip = {peer for peers in by_home.values() for peer in peers} | set(host_scoped)
        _broadcast_global_event("skin.changed", payload, skip=skip)
    else:
        _write_skin_frame([peer for bound, peers in by_home.items()
                           if _resolve_path_cached(Path(bound)) == target for peer in peers], payload)
    if host_scoped:
        profile = _profile_name_for_watched_home(home, launch, launch_resolved)
        _write_skin_frame(host_scoped, _skin_payload_for_profile(payload, profile))


def _served_skin_roots() -> list[Path]:
    """Every home this process serves, launch home first: the gateway runner's served profiles (a
    multiplexed gateway knows them from startup, before any RPC names one) and the homes a legacy RPC
    reached (``_served_profile_homes`` fills lazily, in ``_profile_home``). Paths only, deduplicated by
    cached resolution: the watcher calls this every tick, and a profile name costs a ``Path.resolve()``."""
    runner = getattr(sys.modules.get("gateway.run_api"), "_ACTIVE_RUNNER", None)
    candidates = [_launch_home(), *dict(getattr(runner, "_served_profile_homes", None) or {}).values(),
                  *list(_served_profile_homes)]
    roots: list[Path] = []
    seen: set[Path] = set()
    for root in map(Path, candidates):
        if (resolved := _resolve_path_cached(root)) not in seen:
            seen.add(resolved)
            roots.append(root)
    return roots


def _off_stock(payload: dict) -> bool:
    return bool(payload) and (payload.get("name", "default") != "default"
                              or bool(str(payload.get("customCSS") or "").strip()))


def resolve_served_profile_skins(own_sig: tuple | None = None) -> dict[str, dict]:
    """Off-stock skins of every served home but the caller's own (the home this socket's
    ``gateway.ready.skin`` already carries: the launch home, or a Webapp tab's ticket profile).

    Seeds ``_skin_sig_by_home`` for every secondary home, stock ones and the caller's own included,
    so the next tick neither swallows a change landing right after ``gateway.ready`` as a first-sight
    seed nor repeats a skin this ready already carried. The caller's own home takes *own_sig*, the
    signature its ``skin`` was resolved under, and every other home the signature of the snapshot its
    listed skin came from (``resolve_skin_snapshot``). An off-stock home this call
    took first sight of (served after the open host tabs connected) goes to those tabs here: the tick
    will see no change.
    """
    global _last_skin_sig
    own = _resolve_path_cached(_watcher_home())
    launch = _launch_home()
    launch_resolved = _resolve_path_cached(launch)
    open_tabs = _skin_transports()[1]  # this socket registers after its ready
    served: dict[str, dict] = {}
    for root in _served_skin_roots():
        resolved = _resolve_path_cached(root)
        with contextlib.suppress(Exception):
            # The launch home's baseline is _last_skin_sig.
            if resolved == own:
                first_sight = resolved != launch_resolved and _seed_skin_baseline(str(root), own_sig)
                if not first_sight:
                    continue
                payload, _etag = _under_home(str(root), resolve_skin_with_etag)
                if _off_stock(payload):
                    _deliver_skin(root, payload, ({}, open_tabs), launch)
                continue
            payload, _etag, sig = _under_home(str(root), resolve_skin_snapshot)
            first_sight = resolved != launch_resolved and _seed_skin_baseline(str(root), sig)
            if resolved == launch_resolved and _last_skin_sig is None:
                _last_skin_sig = sig
            if not _off_stock(payload):
                continue
            if first_sight:
                _deliver_skin(root, payload, ({}, open_tabs), launch)
            profile_name = _profile_name_for_watched_home(root, launch, launch_resolved)
            served[profile_name] = _skin_payload_for_profile(payload, profile_name)
    return served


def _broadcast_profile_skin(home: Path, payload: dict) -> None:
    """Push *payload* for *home* to live transports watching that profile (used after ``config.set skin``
    so session-less host-scoped Desktop/Webapp tabs and profile-bound TUIs repaint immediately).
    Runs inside the writing owner's scope, where ``_watcher_home()`` is that profile's home."""
    if isinstance(payload, dict) and payload:
        _deliver_skin(home, payload, _skin_transports(), _launch_home())


def _broadcast_skin_if_changed() -> None:
    """Emit ``skin.changed`` when the active skin moved, via the SAME live path as
    ``/skin`` so every surface repaints. The check is a dict lookup + one stat per home.

    Profile-bound TUIs stay isolated to their own home; host-scoped multiplexed Desktop/Webapp
    sockets receive profile-tagged ``skin.changed`` events for both the launch home and every
    served sibling profile home.
    """
    global _last_skin_sig
    transports = by_home, host_scoped = _skin_transports()
    launch = _watcher_home()
    launch_resolved = _resolve_path_cached(launch)

    with contextlib.suppress(Exception):
        sig = _skin_sig()
        if sig != _last_skin_sig:
            _last_skin_sig = sig
            _deliver_skin(launch, resolve_skin(), transports, launch)

    # Secondary homes: each profile-bound peer's, plus every served sibling for host-scoped peers.
    roots = _served_skin_roots()
    homes = [Path(home) for home in by_home] + (roots if host_scoped else [])
    secondary: dict[Path, str] = {}
    for home in homes:
        if (resolved := _resolve_path_cached(home)) != launch_resolved:
            secondary.setdefault(resolved, str(home))

    for resolved, home_str in secondary.items():
        with contextlib.suppress(Exception):
            sig = _under_home(home_str, _skin_sig)
            key = str(resolved)
            with _skin_seed_lock:
                seen = _skin_sig_by_home.get(key)
                _skin_sig_by_home[key] = sig
            if sig == seen or (seen is None and not host_scoped):
                continue  # first sight seeds: the attach's ready/describe already carried this skin
            payload = _under_home(home_str, resolve_skin)
            if seen is not None:
                _deliver_skin(Path(home_str), payload, transports, launch)
            elif _off_stock(payload):
                # First sight of a home no host tab's ready listed (served after it connected): only
                # the profile-bound peers got this skin on attach.
                _deliver_skin(Path(home_str), payload, ({}, host_scoped), launch)

    # Snapshots: connect and config.set workers seed baselines (and profiles come and go) while
    # this thread prunes, and a live walk raises on a concurrent insert.
    live_secondary_keys = {str(r) for r in secondary} | {str(_resolve_path_cached(h)) for h in roots}
    for stale in [h for h in list(_skin_sig_by_home) if h not in live_secondary_keys]:
        _skin_sig_by_home.pop(stale, None)


def _active_pet():
    """(pet, scale) when an enabled pet with an existing sheet is selected, else None."""
    enabled, pet, scale = _pet_active_selection()
    return (pet, scale) if enabled and pet is not None and pet.exists else None


def _pet_sig() -> tuple:
    """(slug, spritesheet revision, scale) of the active pet — ("off",) when none."""
    display = _load_cfg().get("display") or {}
    pet_cfg = display.get("pet") if isinstance(display.get("pet"), dict) else {}
    if not pet_cfg or not is_truthy_value(pet_cfg.get("enabled"), default=False):
        return ("off",)
    try:
        if active := _active_pet():
            pet, scale = active
            return (pet.slug, _pet_sheet_revision(pet.spritesheet), scale)
    except Exception:
        pass
    return ("off",)


def _pet_changed_payload() -> dict:
    """``pet.info.meta``-shaped payload so the renderer can decide whether to refetch sprites."""
    try:
        if active := _active_pet():
            pet, scale = active
            return {"enabled": True, "slug": pet.slug, "displayName": pet.display_name,
                    "scale": scale, "spritesheetRevision": _pet_sheet_revision(pet.spritesheet)}
    except Exception:
        pass
    return {"enabled": False}


# path -> ((file identity, database/WAL mtime), signature, whether that is a fallback). The
# mtime guard keeps the normal 0.5 s watch pass stat-only; the store is read only after another process
# actually commits (and for ``utils.RACY_MTIME_WINDOW_NS`` after it, see _settled_mtime).
_sessions_db_sig_cache: dict[str, tuple[object, tuple | None, bool]] = {}

# Per-cache, per-path version tracking: (identity, (conn_gen, data_version), rev_cookie, salt).
# Actual tracked sqlite3 connections live in persistence_assembly (sqlite_safe_read.connect_tracked)
# so POSIX lock tracking and backend-import boundaries remain intact.
_watcher_dv_cache: dict[tuple[int, str], tuple[tuple[int, int], tuple[int, int] | None, object, object]] = {}


_MTIME_FALLBACK = "mtime-fallback"
# All profiles share one watcher thread. Opening the reader can hit a lock before the first query.
_WATCH_READ_TIMEOUT_S = 0.05

# watched home -> (its ``(st_dev, st_ino)``, the store scope built then)
_watched_scopes: dict[str, tuple[tuple[int, int], Any]] = {}


def _watched_store(root: Path) -> Path | None:
    """The file holding ``root``'s session store, or None for a provider without one. Building the scope walks every
    component of the path for links, and two watches ask for every served home twice a second: the scope is reused
    while ``root`` still leads to the folder it was built for and the folder it names is still that one."""
    from persistence_assembly import profile_scope, store_location
    key = str(root)
    try:
        st = os.stat(root)
    except OSError:
        _watched_scopes.pop(key, None)
        return store_location(profile_scope(home=root))
    identity = (st.st_dev, st.st_ino)
    known = _watched_scopes.get(key)
    if known is not None and known[0] == identity:
        folder = known[1].profile_dir
        with contextlib.suppress(OSError):
            if str(folder) == key or os.path.samestat(os.stat(folder), st):
                return store_location(known[1])
    scope = profile_scope(home=root)
    if st.st_ino:  # 0: the filesystem reports no file id
        if len(_watched_scopes) >= _RESOLVED_PATHS_MAX:
            _watched_scopes.clear()
        _watched_scopes[key] = (identity, scope)
    return store_location(scope)


def _db_identity(db_path: Path):
    """The database file's ``(st_dev, st_ino)``, None when it is gone: a store swapped in by rename is a
    different cache key even when its mtime matches."""
    try:
        info = db_path.stat()
    except OSError:
        return None
    return info.st_dev, info.st_ino


def _db_stat_sig(db_path: Path) -> tuple[int | None, tuple]:
    """``(newest_mtime_ns, ((db_mtime, db_size), (wal_mtime, wal_size)))`` for db and WAL."""
    wal_path = db_path.with_name(f"{db_path.name}-wal")
    mtimes: list[int] = []
    parts = []
    for p in (db_path, wal_path):
        try:
            st = p.stat()
            mtimes.append(st.st_mtime_ns)
            parts.append((st.st_mtime_ns, st.st_size))
        except OSError:
            parts.append(None)
    return (max(mtimes) if mtimes else None), tuple(parts)


def _db_content_sig(db_path: Path, cache: dict, read, *, fallback=lambda mtime: None, salt=None):
    """``read(db_path, mtime)``, cached behind DB/WAL mtime+size and ``(conn_gen, PRAGMA data_version)``
    so a watch pass stays stat-only when settled and ~0.06 ms during the racy mtime window when no
    commit occurred. ``read`` returns ``(signature, is_fallback)``."""
    from persistence_assembly import close_watcher_reader, watcher_probe_data_version

    identity = _db_identity(db_path)
    real = Path(os.path.realpath(db_path)) if os.path.islink(db_path) else db_path  # SQLite keeps the WAL beside it
    mtime, file_sig = _db_stat_sig(real)
    cache_key = str(db_path)
    dv_key = (id(cache), cache_key)
    cached = cache.get(cache_key)
    key = (identity, file_sig) if salt is None else (identity, file_sig, salt)
    if cached is not None and cached[0] == key:
        return cached[1]
    if identity is None:
        close_watcher_reader(db_path)
        _watcher_dv_cache.pop(dv_key, None)
        cache[cache_key] = (key, None, True)
        return None
    settled_mtime = _settled_mtime(mtime)
    settled_sig = _RACY_MTIME if settled_mtime is _RACY_MTIME else file_sig
    settled_key = (identity, settled_sig) if salt is None else (identity, settled_sig, salt)
    # Fast path: check (conn_gen, PRAGMA data_version) on the tracked read-only connection before
    # running a full digest. A reopened connection gets a new conn_gen and never matches an old dv.
    dv_before = watcher_probe_data_version(db_path, identity)
    prev_dv = _watcher_dv_cache.get(dv_key)
    if (
        dv_before is not None
        and cached is not None
        and not cached[2]
        and prev_dv is not None
        and prev_dv[0] == identity
        and prev_dv[1] == dv_before
        and prev_dv[3] == salt
    ):
        cache[cache_key] = (settled_key, cached[1], False)
        return cached[1]
    try:
        signature, is_fallback = read(db_path, mtime)
    except Exception:  # health: allow BLE001 -- any failed read (busy, locked, foreign schema) falls back like a busy one
        _watcher_dv_cache.pop(dv_key, None)
        if cached is not None and not cached[2]:
            return cached[1]
        signature, is_fallback = fallback(mtime), True
    recorded = _watcher_dv_cache.get(dv_key)
    deferred = not is_fallback and recorded is not None and recorded[1] is None
    cache_entry_key = (
        ((identity, _RACY_MTIME) if salt is None else (identity, _RACY_MTIME, salt))
        if deferred
        else settled_key
    )
    cache[cache_key] = (cache_entry_key, signature, is_fallback)
    if not is_fallback:
        if recorded is prev_dv:
            # Non-session readers (e.g. rooms): record dv_before only if it did not advance during read().
            dv_after = watcher_probe_data_version(db_path, identity) if dv_before is not None else None
            if dv_before is not None and dv_after == dv_before:
                _watcher_dv_cache[dv_key] = (identity, dv_before, None, salt)
            else:
                _watcher_dv_cache.pop(dv_key, None)
    else:
        _watcher_dv_cache.pop(dv_key, None)
    return signature


def _running_session_ids() -> frozenset:
    """Stored ids of the sessions whose turn runs in THIS process right now. Their appends reach every window
    attached to them over the turn's own stream, so their counter moves need no list refresh (``sessions.activity``);
    a turn starting or ending moves the row between the two counter digests, which ``sessions.changed`` signs."""
    with _sessions_lock:
        live = list(_sessions.items())
    ids = set()
    for sid, session in live:
        with contextlib.suppress(Exception):  # health: allow BLE001 -- a half-built session must not stop the watcher
            if session.get("running") and (key := _session_lookup_key(session, fallback=sid)):
                ids.add(str(key))
    return frozenset(ids)


def _running_session_ids_by_home() -> dict[str, frozenset[str]]:
    """Running session ids grouped by resolved profile home so a turn starting or ending on one
    profile never invalidates the revision-cookie cache of sibling profiles."""
    with _sessions_lock:
        live = list(_sessions.items())
    if not live:
        return {}
    launch_key = str(_resolve_path_cached(_watcher_home()))
    grouped: dict[str, set[str]] = {}
    for sid, session in live:
        with contextlib.suppress(Exception):  # health: allow BLE001 -- a half-built session must not stop the watcher
            if not session.get("running"):
                continue
            key = _session_lookup_key(session, fallback=sid)
            if not key:
                continue
            raw_home = session.get("profile_home")
            home_key = str(_resolve_path_cached(Path(raw_home))) if raw_home else launch_key
            grouped.setdefault(home_key, set()).add(str(key))
    return {home_key: frozenset(ids) for home_key, ids in grouped.items()}


_SESSION_INTERNAL_CHURN_COOLDOWN_S = 8.0


def _session_rows_sig(db_path: Path, mtime, *, include_subagents=False, running_ids=frozenset()):
    """``session_change_digests`` of one store: uses a single-snapshot tracked read-only connection
    through ``persistence_assembly`` to verify ``(conn_gen, PRAGMA data_version)``,
    ``sessions_list_revision`` (including ``model_config`` trigger), and ``visible_list_revision``
    before running the full digest."""
    from persistence_assembly import open_persistence_reader, watcher_session_change_digests

    identity = _db_identity(db_path)
    cache_key = str(db_path)
    dv_key = (id(_sessions_db_sig_cache), cache_key)
    salt = (running_ids, include_subagents)
    cached = _sessions_db_sig_cache.get(cache_key)
    prev_dv = _watcher_dv_cache.get(dv_key)
    cached_rev = prev_dv[2] if (prev_dv is not None and prev_dv[0] == identity and prev_dv[3] == salt) else None
    cached_digests = cached[1] if (cached is not None and not cached[2]) else None

    # One-shot reads without a cache timestamp must not pin an idle WAL reader.
    # Only the polling path can reuse a tracked connection and its data_version.
    if identity is not None and mtime is not None:
        try:
            digests, dv_token, rev_cookie = watcher_session_change_digests(
                db_path,
                identity,
                include_subagents=include_subagents,
                running_ids=sorted(running_ids),
                cached_rev_cookie=cached_rev,
                cached_digests=cached_digests,
                internal_churn_cooldown_s=_SESSION_INTERNAL_CHURN_COOLDOWN_S,
                now_monotonic=_watch_pass_now[0],
            )
            if digests is None:
                return (_MTIME_FALLBACK, mtime), True
            if dv_token is None:
                # Deferred by internal-churn cooldown: keep rev_cookie for next check, set
                # dv_token=None so _db_content_sig stores _RACY_MTIME and guarantees a
                # trailing-edge full scan once the cooldown expires even with no new writes.
                _watcher_dv_cache[dv_key] = (identity, None, rev_cookie, salt)
            else:
                _watcher_dv_cache[dv_key] = (identity, dv_token, rev_cookie, salt)
            return digests, False
        except Exception:
            pass

    with open_persistence_reader(db_path, patience_s=_WATCH_READ_TIMEOUT_S, record_init_error=False) as persistence:
        digests = persistence.maintenance.session_change_digests(
            include_subagents=include_subagents, running_ids=sorted(running_ids), busy_timeout_s=_WATCH_READ_TIMEOUT_S)
    if digests is None:
        # A state.db without a readable sessions table (foreign schema, legacy or transient file): keep
        # the old mtime contract so any move still wakes the sidebar instead of silently never broadcasting.
        return (_MTIME_FALLBACK, mtime), True
    return digests, False


def _session_db_content_sig(db_path: Path, include_subagents=False, running_ids=frozenset()):
    """Digest list/transcript-relevant session rows, excluding unrelated tables.

    ``gateway_heartbeats`` shares state.db and writes every minute. Using the
    database mtime directly therefore emits sessions.changed while no session
    changed (#98005). Cache behind the DB/WAL mtime (and what the split depends on), then
    inspect only the sessions columns that drive Desktop projections. Legacy
    stores safely use the subset of columns they have. A failed read after a
    good digest keeps it: digest -> mtime -> digest would broadcast twice.
    The answer is a ``SessionChangeDigests``, or ``(_MTIME_FALLBACK, mtime)``.
    """
    from functools import partial

    return _db_content_sig(
        db_path, _sessions_db_sig_cache,
        partial(_session_rows_sig, include_subagents=include_subagents, running_ids=running_ids),
        fallback=lambda mtime: (_MTIME_FALLBACK, mtime), salt=(running_ids, include_subagents))


# Filesystem timestamps come from a coarse clock (~4 ms ticks; whole seconds on some filesystems) and
# SQLite commits in place, so a commit landing in the tick of a read leaves the DB/WAL mtime unchanged.
# A digest read while the mtime is that fresh must not become a cache hit ("racily clean", as in git's
# index): it is cached under a key no mtime equals, so the next tick re-reads the rows.
_RACY_MTIME = object()


def _settled_mtime(mtime):
    """``mtime`` when it is old enough to trust as a cache key, else a never-matching sentinel."""
    from utils import mtime_is_racy  # function-local: bodies are rebound onto server.py's globals
    if mtime is None or mtime_is_racy(mtime):
        return _RACY_MTIME
    return mtime


def _watched_homes() -> tuple[Path, ...]:
    """The watcher home and every sibling profile home this gateway serves."""
    return (_watcher_home(), *_served_profile_homes)


_RESOLVED_PATHS_MAX = 256
_resolved_paths_cache: dict[str, Path] = {}
_watched_homes_cache: tuple[tuple, dict[str, Path]] | None = None


def _resolve_path_cached(path: Path) -> Path:
    """Resolve *path* once per raw path string (bounded cache). Profile homes and SQLite store
    paths are stable across 0.5 s watcher ticks; uncached ``Path.resolve()`` accounted for ~14%
    of active gateway CPU on multi-profile hosts (#165013)."""
    key = str(path)
    cached = _resolved_paths_cache.get(key)
    if cached is not None:
        return cached
    resolved = path.resolve()
    if len(_resolved_paths_cache) >= _RESOLVED_PATHS_MAX:
        _resolved_paths_cache.clear()
    _resolved_paths_cache[key] = resolved
    return resolved


def _profile_name_for_watched_home(home: Path, launch_home: Path, launch_resolved: Path | None = None) -> str:
    """Canonical profile id for one watched home (``'default'`` for the launch home unless
    it is itself a named profile directory under ``profiles/<name>``)."""
    name = profile_name_for_home(home)
    if name:
        return name
    with contextlib.suppress(OSError):
        target = _resolve_path_cached(launch_home) if launch_resolved is None else launch_resolved
        if _resolve_path_cached(home) == target:
            return "default"
    return home.name or "default"


def _watched_profile_homes() -> dict[str, Path]:
    """``{profile_name: home_path}`` across the launch home and served sibling homes, cached
    while the launch home and served-profile set are unchanged."""
    global _watched_homes_cache
    launch = _watcher_home()
    served_snapshot = tuple(sorted(_served_profile_homes, key=str))
    cache_key = (str(launch), tuple(map(str, served_snapshot)), profile_name_for_home)
    cached = _watched_homes_cache
    if cached is not None and cached[0] == cache_key:
        return dict(cached[1])
    launch_resolved = _resolve_path_cached(launch)
    homes: dict[str, Path] = {_profile_name_for_watched_home(launch, launch, launch_resolved): launch}
    seen_resolved = {launch_resolved}
    for root in served_snapshot:
        resolved = _resolve_path_cached(root)
        if resolved in seen_resolved:
            continue
        seen_resolved.add(resolved)
        name = _profile_name_for_watched_home(root, launch, launch_resolved)
        homes.setdefault(name, root)
    _watched_homes_cache = (cache_key, homes)
    return dict(homes)


_watched_store_locations: dict[tuple[int, str], Path | None] = {}


def _watched_store_location(root: Path) -> Path | None:
    """Cached ``store_location(profile_scope(home=root))`` keyed by ``(id(store_location), resolved_home)``."""
    from persistence_assembly import profile_scope, store_location
    key = (id(store_location), str(_resolve_path_cached(root)))
    if key in _watched_store_locations:
        return _watched_store_locations[key]
    loc = store_location(profile_scope(home=root))
    if len(_watched_store_locations) >= _RESOLVED_PATHS_MAX:
        _watched_store_locations.clear()
    _watched_store_locations[key] = loc
    return loc


def _reset_change_notice_state() -> None:
    """Reset per-profile change-notice sequence counters and watcher caches (test isolation)."""
    global _watched_homes_cache
    _change_notice_log.reset()
    _change_backoff.clear()
    _resolved_paths_cache.clear()
    _watched_scopes.clear()
    _watched_store_locations.clear()
    _skin_name_cache.clear()
    _bot_chat_refresh_sigs.clear()
    _bot_chat_activity_sigs.clear()
    _watched_homes_cache = None


# The watch pass in progress (``_broadcast_watched_changes``) and the store digests it already read: the three session
# events sign the same per-store read, so a pass reads each store at most once (a store that committed in the last
# 2 s is re-read every pass: utils.RACY_MTIME_WINDOW_NS).
_watch_pass_id: list = [None]
_watch_pass_now: list[float | None] = [None]
_watch_pass_live: list[bool] = [True]
_watch_pass_seq = itertools.count(1)
_session_store_sigs_memo: dict = {}


def _session_store_sigs() -> dict[str, tuple[Path | None, tuple[int, int] | None, Any]]:
    """One ``(location, db_identity, _session_db_content_sig)`` per watched profile store, once per watch pass."""
    pass_id = _watch_pass_id[0]
    if pass_id is not None and _session_store_sigs_memo.get("pass") == pass_id:
        _session_store_sigs_memo["used_by_current"] = True
        return _session_store_sigs_memo["sigs"]
    from hermes_cli.session_listing import show_subagent_sessions
    read_started = time.monotonic() if _watch_pass_live[0] else 0.0
    running_by_home = _running_session_ids_by_home()
    sigs: dict[str, tuple[Path | None, tuple[int, int] | None, Any]] = {}
    for profile, root in _watched_profile_homes().items():
        location = _watched_store(root)
        db_identity = None if location is None else _db_identity(location)
        home_key = str(_resolve_path_cached(root))
        running = running_by_home.get(home_key, frozenset())
        content_sig = (
            None if location is None
            else _session_db_content_sig(location, show_subagent_sessions(root), running)
        )
        sigs[profile] = (location, db_identity, content_sig)
    read_elapsed = max(0.0, time.monotonic() - read_started) if _watch_pass_live[0] else 0.0
    if pass_id is not None:
        _session_store_sigs_memo.update({
            "pass": pass_id,
            "sigs": sigs,
            "elapsed": read_elapsed,
            "used_by_current": True,
        })
    return sigs


def _session_sig_part(signature, part: str):
    """``part`` of one store's digests; a fallback (mtime) signature is the ``listed`` part only."""
    from persistence.housekeeping.maintenance import SessionChangeDigests
    if isinstance(signature, SessionChangeDigests):
        if part == "listed":
            return signature.fields, signature.listed, signature.counts, signature.running_counts
        return getattr(signature, part)
    return signature if part == "listed" else None


_bot_chat_refresh_sigs: dict[str, Any] = {}
_bot_chat_activity_sigs: dict[str, Any] = {}


def _maybe_schedule_bot_chat_refresh(store: dict[str, Any], profile: str, sig: Any) -> None:
    if sig is None:
        return
    prev = store.get(profile)
    store[profile] = sig
    if prev is None or prev == sig:
        return
    with contextlib.suppress(Exception):
        from hermes_cli.web_routers.sessions import schedule_bot_chat_refresh
        schedule_bot_chat_refresh(profile)


def _sessions_sig():
    """``sessions.changed``: per-profile signatures for what a human session list shows, across the active and served profile stores.

    Messaging-gateway turns and cron runs are written by other processes that
    never touch this gateway's transports, so their session rows are the shared
    change signal. Hashing only those rows avoids false Desktop refreshes from
    unrelated state.db writes such as gateway heartbeats. Rows only workers write (one-shot
    runs, kanban and tool workers and their delegate runs: ~80% of row moves on a busy host)
    sign ``jobs.changed`` instead. Floors (``_sessions_changed_floor``): a structural move
    2 s; counter moves from any other writer (a Telegram turn, a phone call, a cron delivery
    into a tab: how a window learns about them), a chat's hidden delegate runs and a turn
    here starting or ending 10 s; the counters of a turn running here (its attached windows
    get the stream; ``sessions.activity`` carries them at 2 s) 30 s, for every other window.
    """
    from tui_gateway.change_notice_log import ProfileSessionSig

    sigs: dict[str, ProfileSessionSig] = {}
    for profile, (location, db_identity, content_sig) in _session_store_sigs().items():
        listed_sig = _session_sig_part(content_sig, "listed")
        sigs[profile] = ProfileSessionSig(
            db_path=location,
            db_identity=db_identity,
            sig=listed_sig,
        )
        _maybe_schedule_bot_chat_refresh(_bot_chat_refresh_sigs, profile, listed_sig)
    return sigs


def _seed_sessions_fingerprints(sigs: dict) -> None:
    """Populate initial row fingerprints once at watcher seed so the first post-boot write
    attributes exact changed ``session_id``s without scanning on idle or heartbeat ticks."""
    from tui_gateway.change_notice_log import seed_session_baseline

    for entry in sigs.values():
        seed_session_baseline(entry)


def _sessions_changed_payload(before: dict, after: dict) -> dict | None:
    """Profile- and chat-scoped ``sessions.changed`` payload: names only the profile(s) whose
    signature moved, assigns monotonic per-profile ``seq`` numbers, and carries changed/deleted
    ``session_id``s (or ``full_refresh: true`` when rows cannot be attributed individually)."""
    from tui_gateway.change_notice_log import diff_profile_sessions
    from tui_gateway.event_replay import replay_epoch

    changes: list[dict] = []
    for profile in sorted(before.keys() | after.keys()):
        prev = before.get(profile)
        curr = after.get(profile)
        if prev == curr:
            if prev is not None and curr is not None:
                curr.inherit_baseline(prev)
            continue
        if prev is None and curr is not None and curr.sig is None:
            curr.fingerprints = {}
            continue
        delta = diff_profile_sessions(profile, prev, curr, _change_notice_log)
        if delta is None and (
            prev is not None and curr is not None
            and isinstance(prev.sig, tuple) and len(prev.sig) == 4
            and isinstance(curr.sig, tuple) and len(curr.sig) == 4
            and prev.sig[2:] != curr.sig[2:]
        ):
            # A turn starting or ending in this process shifts a row between ``counts`` and
            # ``running_counts`` without changing any SQLite column; still broadcast a light delta.
            delta = {
                "profile": profile,
                "seq": _change_notice_log.next_sessions_seq(profile),
                "full_refresh": False,
                "tree_changed": False,
            }
        if delta is not None:
            changes.append(delta)
    if not changes:
        return None
    payload: dict = {
        "profiles": [entry["profile"] for entry in changes],
        "changes": changes,
        "broadcast_id": f"{replay_epoch()}:{next(_sessions_broadcast_count)}",
    }
    if all(entry["full_refresh"] for entry in changes):
        payload["full_refresh"] = True
    return payload


def _sessions_activity_sig():
    """``sessions.activity``: message/tool counters of listed rows whose turn runs in this process.

    Reuses the pass memo when ``sessions.changed`` already read the stores on this pass;
    otherwise evaluates ONLY the running session ids via primary-key lookup (0 ms when idle,
    ~0.05 ms when a turn is active) so ``sessions.activity`` never triggers a full table scan."""
    pass_id = _watch_pass_id[0]
    if pass_id is not None and _session_store_sigs_memo.get("pass") == pass_id:
        return tuple(_session_sig_part(sig, "running_counts") for _, _, sig in _session_store_sigs_memo["sigs"].values())
    from hermes_cli.session_listing import show_subagent_sessions
    from persistence_assembly import watcher_running_counts_digest

    running_by_home = _running_session_ids_by_home()
    out = []
    for _profile, root in _watched_profile_homes().items():
        location = _watched_store(root)
        if location is None:
            out.append(None)
            continue
        db_identity = _db_identity(location)
        if db_identity is None:
            out.append(None)
            continue
        home_key = str(_resolve_path_cached(root))
        running = running_by_home.get(home_key, frozenset())
        try:
            digest = watcher_running_counts_digest(
                location,
                db_identity,
                include_subagents=show_subagent_sessions(root),
                running_ids=sorted(running),
            )
            out.append(digest)
            if running or _profile in _bot_chat_activity_sigs:
                _maybe_schedule_bot_chat_refresh(_bot_chat_activity_sigs, _profile, digest)
        except Exception:
            out.append(None)
    return tuple(out)


def _jobs_sig():
    """``jobs.changed``: rows no human session list shows (workers, one-shot runs, hidden delegate runs)."""
    return tuple(_session_sig_part(sig, "internal") for _, _, sig in _session_store_sigs().values())


def _projects_sig():
    """Per-profile signature of every projects store the watcher cares about.

    Profiles on one host share ``<host_root>/projects.db`` (the CLI and other windows write it
    directly), so a change there names every profile of that host. Each sibling profile's legacy
    pre-shared ``projects.db`` is still watched when present, so an old writer keeps refreshing
    the one profile it belongs to until its data is migrated.

    An empty WAL is skipped: every WAL-mode reader creates one and the last close deletes it, so
    counting it turned each projects.tree read into a projects.changed that triggered more reads.
    A commit still moves the signature, as WAL frames and then as the checkpointed DB file."""
    from hermes_constants import profile_layout_root

    homes = _watched_profile_homes()
    shared: dict[Path, list[str]] = {}
    for profile, home in homes.items():
        shared.setdefault(profile_layout_root(home), []).append(profile)

    def _store_sig(root: Path) -> tuple:
        paths = [root / "projects.db"]
        wal = root / "projects.db-wal"
        with contextlib.suppress(OSError):
            if wal.stat().st_size:
                paths.append(wal)
        return _files_sig(paths)

    shared_sigs = {root: _store_sig(root) for root in shared}
    sigs: dict[str, tuple] = {}
    for profile, home in homes.items():
        root = profile_layout_root(home)
        legacy_sig = _store_sig(home) if home != root else ()
        combined = (shared_sigs[root], legacy_sig)
        if any(combined):
            sigs[profile] = combined
    return sigs


def _projects_changed_payload(before: dict, after: dict) -> dict | None:
    """Profile-scoped ``projects.changed`` payload naming only the profile(s) whose ``projects.db`` moved."""
    from tui_gateway.event_replay import replay_epoch

    moved = sorted(profile for profile in (before.keys() | after.keys()) if before.get(profile) != after.get(profile))
    if not moved:
        return None
    return {
        "profiles": moved,
        "profile_seqs": {profile: _change_notice_log.next_projects_seq(profile) for profile in moved},
        "full_refresh": True,
        "broadcast_id": f"{replay_epoch()}:{next(_projects_broadcast_count)}",
    }


def _model_catalog_sig() -> tuple:
    """mtimes of each watched profile's cached model catalog manifest and of the OpenRouter list
    filtered from it. The manifest moves only when a fetch replaces it (a 304 renews a sidecar and
    leaves the file alone); the OpenRouter list is rebuilt in the background after that, so an open
    picker re-reads twice."""
    return tuple(sorted((profile, *(_watcher_mtime_ns(root / "cache" / name)
                                    for name in ("model_catalog.json", "openrouter_curated_catalog.json")))
                        for profile, root in _watched_profile_homes().items()))


def _pairing_sig():
    """Per-file stat signature of every profile's pairing ledgers (legacy ``pairing/`` and
    ``platforms/pairing/``): the gateway process writes pending codes, so the files are the only
    shared signal (a pairing request moves nothing in gateway_state.json)."""
    entries = []
    for root in _pairing_roots(_watcher_home()):
        with contextlib.suppress(OSError):
            # Only the ledgers: _rate_limits.json moves on every unauthorized DM.
            entries += [
                e for e in root.iterdir() if e.name.endswith(("-pending.json", "-approved.json"))]
    return _files_sig(entries)


# Live-profile pairing roots, cached on (home, ``profiles/`` dir mtime) with a TTL. The liveness
# probe costs ~14 stats per profile; on the 2 s tick that was the watcher's share of the idle
# profile-tree burn (#114041 §2/§3). The profile SET only moves when a dir is added or removed —
# which bumps the parent's mtime — while a marker/tombstone landing inside one is caught by the TTL.
_PAIRING_ROOTS_TTL_S = 30.0
_pairing_roots_cache: tuple[Path, int | None, float, list] | None = None


def _pairing_roots(home: Path) -> list:
    global _pairing_roots_cache
    profiles_dir = home / "profiles"
    dir_mtime, now = _watcher_mtime_ns(profiles_dir), time.monotonic()
    cached = _pairing_roots_cache
    if cached is not None and cached[0] == home and cached[1] == dir_mtime and now - cached[2] < _PAIRING_ROOTS_TTL_S:
        return cached[3]
    from hermes_constants import named_profile_is_live
    roots = [home / "pairing", home / "platforms" / "pairing"]
    with contextlib.suppress(OSError):
        for profile_dir in profiles_dir.iterdir():
            if named_profile_is_live(profile_dir):
                roots += [profile_dir / "pairing", profile_dir / "platforms" / "pairing"]
    _pairing_roots_cache = (home, dir_mtime, now, roots)
    return roots


# Newest outbox-envelope mtime EVER seen per served home (monotone): a drain empties the outbox,
# and falling back to None would fire a spurious pending event after every drain.
_bot_relay_outbox_seen: dict[Path, int] = {}


def _bot_relay_outbox_sig():
    """Newest mtime across pending bot-relay outbox envelopes (monotone), per served home. Written by the
    AGENT process, so the files are the only shared signal; the Desktop reacts with a debounced drain.
    Every served home counts: a Desktop reaches all of a machine's profiles over one connection.

    Envelopes are written by the AGENT process (``message_agent`` → ``bots.relay.enqueue_envelope``) —
    a different process that never touches this gateway's transports — so the files are the only shared
    signal, exactly like the pairing store. See #92760, #93091.
    """
    # Local on purpose: bots.relay pulls ~55 modules (~24 ms) that importing change_watcher does not
    # load today; after the first poll this is a sys.modules lookup.
    from bots.relay import OUTBOX_DIR, relay_root
    homes = {_resolve_path_cached(home): home for home in (*_served_skin_roots(), _watcher_home())}
    for resolved, home in homes.items():
        with contextlib.suppress(OSError):
            for entry in (relay_root(home) / OUTBOX_DIR).iterdir():
                if entry.name.endswith(".json") and (mtime := _watcher_mtime_ns(entry)):
                    _bot_relay_outbox_seen[resolved] = max(_bot_relay_outbox_seen.get(resolved, 0), mtime)
    return dict(_bot_relay_outbox_seen) or None


def _room_rows_sig(target, placement, _path, _mtime) -> tuple[dict, bool]:
    """Per live room in one store: what ``groups.log`` and ``groups.state`` read from it. ``target`` is a live
    store handle, or the ``state.db`` a read-only handle opens. ``_path`` is always the exact file being
    watched (which for ``placement == "shared"`` is the shared room DB, NOT the profile ``state.db``)."""
    from gateway.hosted_room_driver import room_change_rows
    if not isinstance(target, Path):
        return room_change_rows(target, placement=placement), False
    from persistence_assembly import open_persistence_reader, watcher_room_change_rows

    watched_db = _path if isinstance(_path, Path) else target
    identity = _db_identity(watched_db)
    if identity is not None:
        try:
            rows = watcher_room_change_rows(watched_db, identity)
            if rows is not None:
                return rows, False
        except Exception:
            pass
    with open_persistence_reader(target, patience_s=_WATCH_READ_TIMEOUT_S, record_init_error=False) as persistence:
        return room_change_rows(persistence, placement=placement), False


_room_store_sig_cache: dict[str, tuple[object, dict | None, bool]] = {}


def _groups_sig() -> dict:
    """``{room_id: signature}`` across every room store this process serves (each room service's store,
    each served home's session store, the install's shared room store) plus the status only this
    process holds: each service's ``live_status_sig`` (approvals, route states, stalls, blocked rooms) and
    member progress (``live_progress``: tool, live confirmation, progress), signed once. Key ``""`` is
    process-wide (a worker started or stopped). Cron, the CLI and other gateways append to
    these stores from their own processes, so the files are the shared signal."""
    from functools import partial

    from gateway.hosted_rooms import default_db_path
    from hermes_constants import get_hermes_home
    from tui_gateway.hosted_room_service import live_room_services
    services = live_room_services()
    # Each file with how it is read: a served home's own store, the install's shared room store through the
    # active home, and each room service's store through its own handle; a store with no file is skipped.
    stores = {_resolve_path_cached(Path(path)): reader for path, reader in (
        *((location, (location, "profile"))
          for location in map(_watched_store, _watched_homes())),
        (default_db_path(), (_watched_store(get_hermes_home()), "shared")),
        *((service.db_path, (service.store, service.placement)) for service in services)) if reader[0] is not None}
    rooms: dict[str, list] = {}
    for store, (target, placement) in stores.items():
        read = partial(_room_rows_sig, target, placement)
        for room_id, part in (_db_content_sig(store, _room_store_sig_cache, read) or {}).items():
            rooms.setdefault(room_id, []).append((str(store), part))
    for service in services:
        with contextlib.suppress(Exception):  # health: allow BLE001 -- one broken service must not blind the rest
            for room_id, part in service.live_status_sig().items():
                rooms.setdefault(room_id, []).append(("live", part))
    # Member progress is one process-wide map that every service's status reads: signed once.
    from tui_gateway.hosted_room_member_activity import live_progress
    for room_id, *progress in live_progress():
        rooms.setdefault(room_id, []).append(("progress", *progress))
    # Each part starts with its kind and a key unique within the room (store path, "live", "progress" + task):
    # plain tuple order, no repr per part per tick.
    return {room_id: tuple(sorted(parts)) for room_id, parts in rooms.items()}


_groups_woken_heads: dict[str, dict] = {}


def _wake_room_drivers() -> None:
    """Wake the room service whose store holds a room whose log grew, so a post another process appended
    (a cron job, the CLI) is answered now instead of at the driver's 5 s idle poll. Only ``next_seq``
    counts: task and status moves are the driver's own. Its own appends wake it once more (one empty
    pass, at most one per watch tick); ``wakeup`` only sets an event. Reads the store signatures the
    groups watch already cached: no store access of its own."""
    from tui_gateway.hosted_room_service import live_room_services
    # An empty store is kept as {}: the first room another process creates there is a move, which an
    # idle driver (backed off toward a minute) must see now. A store first seen is the baseline.
    heads = {store: {room_id: part.next_seq for room_id, part in (rows or {}).items()}
             for store, (_mtime, rows, _fallback) in _room_store_sig_cache.items()}
    moved = {store for store, rooms in heads.items() if _groups_woken_heads.get(store, rooms) != rooms}
    _groups_woken_heads.clear()
    _groups_woken_heads.update(heads)
    for service in live_room_services():
        with contextlib.suppress(Exception):  # health: allow BLE001 -- a stopped service must not stop the watcher
            if str(_resolve_path_cached(Path(service.db_path))) in moved:
                service.wakeup()


# One ``groups.changed`` frame goes to every socket a window holds open to this process; its id (this process's
# replay epoch, the token gateway.ready already carries, + a counter) tells a view that a copy is one it already
# read for, and nothing else.
_groups_broadcast_count = itertools.count(1)


def _groups_changed_payload(before: dict, after: dict) -> dict:
    """``{"room_ids": [...]}``: the rooms whose log or status moved since the last broadcast, so an open
    view of another room does not re-read. No ``room_ids`` (every view refreshes) when process-wide state
    moved. ``broadcast_id`` names this one broadcast, unique per process lifetime."""
    moved = {room_id for room_id in before.keys() | after.keys() if before.get(room_id) != after.get(room_id)}
    scope = {} if "" in moved else {"room_ids": sorted(moved)}
    from tui_gateway.event_replay import replay_epoch
    return {**scope, "broadcast_id": f"{replay_epoch()}:{next(_groups_broadcast_count)}"}


def _platforms_sig():
    """What the Messaging page lists moved (:func:`hermes_cli.catalog_platform_listing.platform_list_signature`;
    the dashboard polls the same digest)."""
    from hermes_cli.catalog_platform_listing import platform_list_signature
    return platform_list_signature(_watcher_home())


def _skills_sig():
    """The skill roots' stat signature for every scope a session resolved commands in (each profile
    home and session repo, not only the launch one: ``agent.skill_commands.published_scopes_signature``):
    a skill installed or removed from another terminal (``hermes skills install``, a dropped SKILL.md,
    nested under a category) moves it, and attached clients refetch ``commands.catalog`` from this
    gateway instead of rescanning disk."""
    from agent.skill_commands import published_scopes_signature
    return published_scopes_signature()


def _skills_changed_payload(before, after) -> dict | None:
    """Emit ``{}`` only when a scope's skill signature moved: an already-observed scope against the
    previous poll, a newly watched scope against the baseline its command map was published at.

    Opening a session in a new profile or repo publishes a new scope row (and LRU eviction drops
    an old one) without any skill changing on disk; treating scope-set churn as a change made
    every conversation switch broadcast ``skills.changed`` to every connected client.
    """
    if not isinstance(before, tuple) or not isinstance(after, tuple):
        return {}
    try:
        before_map = {(home, project): sig for home, project, sig in before}
        after_map = {(home, project): sig for home, project, sig in after}
    except (TypeError, ValueError):
        return {}
    for scope, sig in after_map.items():
        if scope in before_map:
            if before_map[scope] != sig:
                return {}
        elif scope[0] and _new_scope_moved_since_publish(scope, sig):
            return {}
    return None


def _new_scope_moved_since_publish(scope, sig) -> bool:
    """A scope new to the watcher compares against the baseline its command map was published at:
    a skill installed between a client's catalog fetch and the watcher's first sighting of that
    scope would otherwise be absorbed into the seed signature and never reach the client."""
    try:
        from agent.skill_commands import published_scope_baseline_differs
        return published_scope_baseline_differs(scope[0], scope[1], sig)
    except Exception:  # health: allow BLE001 -- a failed baseline lookup degrades to the old seed-silently behavior
        return False


# event → (check interval, signature fn, payload fn). Signatures are stat-cheap; the interval
# keeps pricier probes (pet resolves the sheet off disk) off the 0.5s tick. cron/jobs.json
# moves on edits AND scheduler ticks; gateway_state.json is where the messaging gateway
# persists platform connect/disconnect/health (the Messaging page's status signal).
_CHANGE_WATCHES: dict[str, tuple[float, Any, Any] | tuple[float, Any, Any, Any]] = {
    "pet.changed": (2.0, _pet_sig, _pet_changed_payload),
    "cron.changed": (1.0, lambda: _home_mtime_ns("cron", "jobs.json"), dict),
    # Checked once a second: the split digests cost ~2-3x the old single digest in SQLite (GIL released), and a
    # store that committed in the last 2 s is re-read every check; the 2 s floor bounds latency anyway.
    "sessions.changed": (1.0, _sessions_sig, dict, _sessions_changed_payload),
    # The same store reads (one per pass, cached behind each store's mtime), split: counter moves of turns running
    # here, and the rows only workers write. Neither makes a window re-pull its lists.
    "sessions.activity": (1.0, _sessions_activity_sig, dict),
    "jobs.changed": (5.0, _jobs_sig, dict),
    # Projects created/switched by CLI or agent tooling write projects.db without any
    # state.db movement, so sessions.changed never fires and the desktop Projects
    # sidebar goes stale until a manual refresh (#56757).
    "platforms.changed": (2.0, _platforms_sig, dict),
    "projects.changed": (2.0, _projects_sig, dict, _projects_changed_payload),
    "pairing.changed": (2.0, _pairing_sig, dict),
    "skills.changed": (5.0, _skills_sig, dict, _skills_changed_payload),
    # A stale /model open revalidates the manifest off-thread; an open picker re-reads model.options on this.
    "model_catalog.changed": (2.0, _model_catalog_sig, dict),
    # 1s so a queued DM envelope reaches the Desktop's push-triggered drain fast.
    "bot_relay.outbox.pending": (1.0, _bot_relay_outbox_sig, dict),
    # An open room view re-reads its log delta + status on this; its slow poll is only the backstop.
    # Its payload names what moved: an optional 4th slot, ``fn(previous broadcast signature, current one)``.
    "groups.changed": (0.5, _groups_sig, dict, _groups_changed_payload)}

# state.db moves on every append of a streaming turn and gateway_state.json on
# in-flight bookkeeping; the floor coalesces bursts to one broadcast per window,
# trailing edge included (a floored change keeps its old signature, re-fires later).
_CHANGE_BROADCAST_FLOOR_S = {"sessions.changed": 2.0, "sessions.activity": 2.0, "jobs.changed": 15.0,
                             "platforms.changed": 5.0, "groups.changed": 1.0}

# sessions.changed when ONLY counters moved (another process appending to a listed row: a Telegram or CLI turn,
# a cron delivery into a tab), a chat's hidden delegate run moved or a turn here started/ended: coalesced to one per
# window, the cadence the Desktop re-pulls its lists at anyway (use-background-sync.ts SESSIONS_LIST_TICK_GAP_MS).
# Only the counters of turns running here (their attached windows get the stream): one per 30 s, so a window NOT
# attached (a second window, the webapp, the phone) still sees a long turn's count and order move. A structural move
# (a row added, removed, renamed, ended, pinned, archived, read, its first message) keeps the 2 s floor.
_SESSIONS_COUNTERS_FLOOR_S = 10.0
_SESSIONS_RUNNING_COUNTERS_FLOOR_S = 30.0


def _sessions_changed_floor(before, after) -> float:
    """The floor for a ``sessions.changed`` move from ``before`` to ``after`` (per-profile
    ``ProfileSessionSig`` dicts whose ``.sig`` is ``(fields, listed, counts, running_counts)``
    or a fallback signature, which is structural; tuples also accepted)."""
    if isinstance(before, dict) and isinstance(after, dict):
        if before.keys() != after.keys():
            return _CHANGE_BROADCAST_FLOOR_S.get("sessions.changed", 0.0)
        b_sigs = tuple(before[k].sig for k in sorted(before))
        a_sigs = tuple(after[k].sig for k in sorted(after))
    else:
        b_sigs = before or ()
        a_sigs = after or ()
    def part(signature, index):
        return tuple(store[index] if isinstance(store, tuple) and len(store) == 4 else store
                     for store in signature)
    if len(b_sigs) != len(a_sigs) or part(b_sigs, 1) != part(a_sigs, 1):
        return _CHANGE_BROADCAST_FLOOR_S.get("sessions.changed", 0.0)
    if part(b_sigs, 2) != part(a_sigs, 2):
        return _SESSIONS_COUNTERS_FLOOR_S
    return _SESSIONS_RUNNING_COUNTERS_FLOOR_S


# event -> fn(signature at the last broadcast, current signature) -> floor, where the floor depends on what moved.
_CHANGE_BROADCAST_FLOOR_FN = {"sessions.changed": _sessions_changed_floor}

# Duty-cycle guard + idle backoff for live monotonic polls (#163930, #165447). A slow signature
# probe (e.g. walking many profile skill trees) must rest at least ``elapsed * factor`` (capped at
# ``_MAX_PROBE_BACKOFF_S``) after completion instead of spinning back-to-back on every 0.5 s tick.
_PROBE_COST_BACKOFF_FACTOR = 20.0
_MAX_PROBE_BACKOFF_S = 60.0
_IDLE_BACKOFF_MAX_S: dict[str, float] = {"skills.changed": 30.0}

# Watches that act beyond the broadcast, so they run with nobody connected: ``skills.changed`` retires this process's
# command catalogs, and ``groups.changed`` reads the stores ``_wake_room_drivers`` wakes a room's driver from.
_UNATTENDED_WATCHES = frozenset({"skills.changed", "groups.changed"})

_change_sigs: dict[str, Any] = {}
_change_checked_at: dict[str, float] = {}
_change_broadcast_at: dict[str, float] = {}
_change_backoff: dict[str, float] = {}


_consecutive_slow_probes: dict[str, int] = {}


def _update_probe_backoff(event: str, base_interval: float, elapsed: float, *, changed: bool) -> None:
    """Compute the next live-poll delay after a probe finishes: cost-aware duty-cycle cap plus
    gentle exponential idle backoff for directory-walking watches.

    Tree/idle-capped watches engage ``cost_floor`` immediately; fast interactive watches (where
    ``idle_cap is None``) require 2 consecutive slow probes before engaging the 20x duty-cycle
    floor so a single transient GIL/IO stall cannot mute live UI updates for 60s (#165447) while
    sustained slow probes on any of the 12 watches are still capped at <=5% GIL duty cycle."""
    cost_floor = min(max(0.0, elapsed) * _PROBE_COST_BACKOFF_FACTOR, _MAX_PROBE_BACKOFF_S)
    idle_cap = _IDLE_BACKOFF_MAX_S.get(event)
    if idle_cap is None:
        if cost_floor > base_interval:
            streak = _consecutive_slow_probes.get(event, 0) + 1
            _consecutive_slow_probes[event] = streak
            _change_backoff[event] = max(base_interval, cost_floor) if streak >= 2 else base_interval
        else:
            _consecutive_slow_probes.pop(event, None)
            _change_backoff[event] = base_interval
        return
    if not changed:
        prev = _change_backoff.get(event, base_interval)
        idle_next = min(max(base_interval, prev) * 2.0, idle_cap)
    else:
        idle_next = base_interval
    _change_backoff[event] = max(base_interval, cost_floor, idle_next)


def _due_watch_interval(event: str, interval: float) -> float:
    if event not in _change_checked_at:
        return interval
    return max(interval, _change_backoff.get(event, interval))


def _process_watch_event(event: str, interval: float, sig_fn, payload_fn, diff_fn, *, clock) -> None:
    """Evaluate one due change watch, update backoff/timestamps, and broadcast if changed.
    *clock* returns the current monotonic time (the probe's cost is ``finish - start``)."""
    _session_store_sigs_memo["used_by_current"] = False
    started = clock()
    try:
        sig = sig_fn()
    except Exception:  # health: allow BLE001 -- a failing signature probe must never kill the shared change-watcher thread or skip sibling watches
        finished = clock()
        _change_checked_at[event] = finished
        _update_probe_backoff(event, interval, finished - started, changed=False)
        return
    finished = clock()
    elapsed = max(0.0, finished - started)
    if _session_store_sigs_memo.get("used_by_current"):
        elapsed = max(elapsed, float(_session_store_sigs_memo.get("elapsed", 0.0)))
    _change_checked_at[event] = finished

    def _finish(changed: bool) -> None:
        _update_probe_backoff(event, interval, elapsed, changed=changed)

    if event not in _change_sigs:
        if event == "sessions.changed" and isinstance(sig, dict):
            with contextlib.suppress(Exception):  # health: allow BLE001 -- seeding is best-effort; a failed seed falls back to full_refresh on the next move
                _seed_sessions_fingerprints(sig)
        _change_sigs[event] = sig
        _finish(changed=True)
        return
    if sig == _change_sigs[event]:
        _finish(changed=False)
        return
    floor_fn = _CHANGE_BROADCAST_FLOOR_FN.get(event)
    floor = floor_fn(_change_sigs[event], sig) if floor_fn else _CHANGE_BROADCAST_FLOOR_S.get(event, 0.0)
    if floor and finished - _change_broadcast_at.get(event, -floor) < floor:
        _finish(changed=True)
        return  # floored: old signature stays so it re-fires when the window opens
    before = _change_sigs[event]
    try:
        payload = diff_fn(before, sig) if diff_fn is not None else payload_fn()
    except Exception:  # health: allow BLE001 -- a failing payload builder must never kill the shared change-watcher thread; leave sig unconsumed so the next tick retries
        _finish(changed=True)
        return
    _change_sigs[event] = sig
    if payload is None:
        _finish(changed=False)
        return
    _finish(changed=True)
    _change_broadcast_at[event] = finished
    if event == "skills.changed":
        from tui_gateway.command_discovery import note_skills_changed
        note_skills_changed()
    with contextlib.suppress(Exception):
        _broadcast_global_event(event, payload)


def _broadcast_watched_changes(now: float | None = None, *, attended: bool = True) -> None:
    """One pass: recompute due signatures, broadcast events whose signature moved.
    First sighting seeds silently so a gateway boot never fires a refresh storm. *now* pins the
    clock for the whole pass (same due/backoff rules as the live ``time.monotonic()`` loop).

    Not *attended* (no client to send to): a seeded broadcast-only watch rests. It keeps its last signature, so the
    first pass after a client connects reports whatever moved meanwhile."""
    clock = time.monotonic if now is None else (lambda: now)
    _watch_pass_id[0] = next(_watch_pass_seq)
    _watch_pass_now[0] = clock()
    _watch_pass_live[0] = now is None
    try:
        for event, (interval, sig_fn, payload_fn, *diff_slot) in _CHANGE_WATCHES.items():
            if not attended and event in _change_sigs and event not in _UNATTENDED_WATCHES:
                continue
            check_now = clock()
            due_interval = _due_watch_interval(event, interval)
            if check_now - _change_checked_at.get(event, -due_interval) < due_interval:
                continue
            # Once seeded, no watch can emit again while inside its minimum broadcast floor
            # (every dynamic floor fn in _CHANGE_BROADCAST_FLOOR_FN returns >= its base floor);
            # skipping the probe during that window avoids wasted full-table DB/FS scans.
            if event in _change_sigs and event in _change_broadcast_at:
                min_floor = _CHANGE_BROADCAST_FLOOR_S.get(event, 0.0)
                if min_floor and (check_now - _change_broadcast_at[event]) < min_floor:
                    continue
            _process_watch_event(
                event, interval, sig_fn, payload_fn, diff_slot[0] if diff_slot else None, clock=clock,
            )
    finally:
        _watch_pass_id[0] = None
        _watch_pass_now[0] = None
        _watch_pass_live[0] = True
        _session_store_sigs_memo.clear()
    with contextlib.suppress(Exception):  # health: allow BLE001 -- a failed poll must never end the watcher thread
        _push_approval_mode_changes()


def _push_approval_mode_changes() -> None:
    """A served profile's ``approvals.mode`` moved (a settings save, ``hermes config set``, a hand edit:
    any writer): the gateway owner in this process re-publishes ``session.info`` to that profile's open
    chats. One config signature read per served profile; nothing in a process that runs no owner."""
    import sys
    runner = getattr(sys.modules.get("gateway.run_api"), "_ACTIVE_RUNNER", None)
    if runner is None:
        return
    from gateway.session_approval_mode import poll_approval_modes
    poll_approval_modes(runner)


_skin_watcher_started = False


def _has_broadcast_client() -> bool:
    """Whether ``_broadcast_global_event`` would reach anyone."""
    with _live_transports_lock:
        return bool(_live_transports) or _stdio_is_rpc_channel


def _watch_pass() -> None:
    """One tick of the change watcher. A failed skin pass or wake must never end its thread: every push (skin,
    sessions, groups...) runs on it."""
    with contextlib.suppress(Exception):  # health: allow BLE001 -- the next pass re-reads every skin signature
        _broadcast_skin_if_changed()
    _broadcast_watched_changes(attended=_has_broadcast_client())
    with contextlib.suppress(Exception):  # health: allow BLE001 -- the driver's own idle poll still runs
        _wake_room_drivers()


def _ensure_skin_watcher() -> None:
    """Start the process's one change watcher (named for its original skin-only duty): cheap
    on-disk signatures → broadcast events, so changes go live without client polling. Idempotent."""
    global _skin_watcher_started
    if _skin_watcher_started:
        return
    _skin_watcher_started = True
    # Startup can warm the catalog before the first tick, which otherwise seeds silently.
    with contextlib.suppress(OSError, RuntimeError):
        _change_sigs["model_catalog.changed"] = _model_catalog_sig()
    # Seed the launch home's baseline so only a real change repaints. This runs in the first socket's
    # profile scope: a sibling's would leave it unset, and the first tick would announce the launch skin.
    if _last_skin_sig is None:
        _under_home(str(_launch_home()), _note_skin_broadcast)
    _note_skin_broadcast()

    def _loop() -> None:
        while True:
            time.sleep(0.5)
            _watch_pass()
    threading.Thread(target=_loop, name="hermes-change-watcher", daemon=True).start()


def register(server) -> None:
    """Publish this module's helpers + handlers onto ``server``, rebound to its globals."""
    bind_module(globals(), server, skip=("_",))
