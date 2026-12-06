"""Vertex AI (Google Cloud) auth + base-URL resolution for its OpenAI-compatible endpoint.

Requires ``google-auth`` (lazy-installed). Secrets: GOOGLE_APPLICATION_CREDENTIALS /
VERTEX_CREDENTIALS_PATH (SA JSON path; the latter wins), VERTEX_PROJECT_ID,
VERTEX_REGION. project_id/region may also live in config.yaml ``vertex:``;
env wins over config.
"""

import hashlib
import json
import logging
import os
import re
import threading
import time
from concurrent.futures import Future
from datetime import UTC
from typing import Any, Optional, Tuple
from urllib.parse import urlparse

from agent.credential_source import (
    VERTEX_OAUTH,
    get_credential_source,
    tag_credential_source,
    tag_credential_str,
)
from agent.secret_scope import get_secret as _get_secret, is_multiplex_active

try:
    import google.auth
    import google.auth.transport.requests
    from google.oauth2 import service_account
except ImportError:
    google = None  # type: ignore[assignment]


def _ensure_google_auth() -> bool:
    """Bind ``google.auth`` on first use, installing the [vertex] extra through PM if needed.

    The extra left [all] under the lazy-install policy (2026-05-12) so a plain ``hermes-agent``
    install still reaches Vertex after selecting a Gemini model. This runs at the first
    credential request, never at import: an import-time sync would rebuild the dependency
    environment of whatever process happens to import this module.
    """
    global google, service_account
    if google is not None:
        return True
    try:
        from pm import ensure_import
        ensure_import("vertex")
        import google.auth as _auth
        import google.auth.transport.requests
        from google.oauth2 import service_account as _service_account
    except Exception as exc:
        logger.warning("google-auth package not installed (%s). Cannot use Vertex AI.", exc)
        return False
    import google as _google
    google, service_account = _google, _service_account
    return True

logger = logging.getLogger(__name__)

DEFAULT_REGION = "global"
_CLOUD_PLATFORM_SCOPES = ["https://www.googleapis.com/auth/cloud-platform"]
_VERTEX_REGIONAL_HOST_RE = re.compile(r"^[a-z0-9-]+-aiplatform\.googleapis\.com$")
_VERTEX_ROUTE_PATH_RE = re.compile(
    r"^/v1(?:beta1)?/projects/(?P<project>[^/]+)/locations/(?P<location>[^/]+)(?:/|$)"
)

_creds_cache: dict = {}
# Cache key -> the exchange now running for it. Callers that arrive meanwhile share its result, good or bad.
_exchanges: dict[tuple[Any, ...], Future] = {}
_exchanges_lock = threading.Lock()
_creds_lock = threading.RLock()
_creds_refresh_locks: dict[str, threading.Lock] = {}


def _adc_refused_in_multiplex() -> bool:
    """True when ADC must be refused because multiplex mode is active and raw ``os.environ``
    carries another profile's ``GOOGLE_APPLICATION_CREDENTIALS``."""
    return bool(is_multiplex_active() and os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"))


def _log_multiplex_adc_refused() -> None:
    logger.warning(
        "Vertex ADC skipped for this profile: GOOGLE_APPLICATION_CREDENTIALS is set in the process environment "
        "(from another profile's .env) but not in this profile's own config. Set VERTEX_CREDENTIALS_PATH in this "
        "profile's .env instead of relying on ADC."
    )


def _slot_refresh_lock(slot: str) -> threading.Lock:
    """Per-credential-slot lock serializing OAuth refresh without blocking unrelated profiles."""
    with _creds_lock:
        lock = _creds_refresh_locks.get(slot)
        if lock is None:
            lock = threading.Lock()
            _creds_refresh_locks[slot] = lock
        return lock


def is_vertex_base_url(base_url: Any) -> bool:
    """True when *base_url* targets an official Google Vertex AI HTTPS endpoint
    (``aiplatform.googleapis.com`` or ``<region>-aiplatform.googleapis.com``)."""
    raw = str(base_url or "").strip()
    if not raw:
        return False
    if "://" in raw and urlparse(raw).scheme.lower() != "https":
        return False
    from utils import base_url_hostname

    host = base_url_hostname(raw)
    return host == "aiplatform.googleapis.com" or bool(_VERTEX_REGIONAL_HOST_RE.fullmatch(host))


def vertex_route_identity(base_url: Any) -> Optional[tuple[str, str, str]]:
    """Canonical ``(origin, project, location)`` for an official Vertex AI HTTPS URL, or ``None``.

    Origin is ``https://<host>`` (lowercased, default port 443 normalized away); ``project`` and
    ``location`` come from ``/v1[beta1]/projects/<project>/locations/<location>/...``.
    Returns ``None`` if *base_url* is not an official Vertex HTTPS endpoint or lacks a valid
    project/location prefix.
    """
    raw = str(base_url or "").strip()
    if not raw or not is_vertex_base_url(raw):
        return None
    try:
        parsed = urlparse(raw)
        port = parsed.port
    except ValueError:
        return None
    if parsed.scheme.lower() != "https":
        return None
    if "@" in (parsed.netloc or "") or "\\" in raw:
        return None
    host = (parsed.hostname or "").lower()
    if not host or (port is not None and port != 443):
        return None
    match = _VERTEX_ROUTE_PATH_RE.match(parsed.path or "")
    if not match:
        return None
    project = match.group("project").strip()
    location = match.group("location").strip()
    if not project or not location:
        return None
    return (f"https://{host}", project, location)


def vertex_credential_identity(credentials_path: Optional[str] = None) -> Optional[str]:
    """Non-secret owner identity for the active profile's Vertex credential, or ``None`` if unproven.

    - Service-account JSON file: ``"sa:<content_sha256>"`` — two different SAs (or a replaced
      same-path SA file) produce distinct identities, while hourly bearer rotations for the same
      SA file keep an identical identity.
    - Application Default Credentials: ``"adc"`` (refused -> ``None`` under multiplex foreign env).
    - Unreadable SA file or refused ADC: ``None`` (callers fail closed).
    """
    resolved_path = _resolve_credentials_path(credentials_path)
    if not resolved_path:
        if _adc_refused_in_multiplex():
            return None
        return "adc"
    sa_raw, cache_key = _sa_snapshot(resolved_path)
    if sa_raw is None or len(cache_key) < 2:
        return None
    return f"sa:{cache_key[1]}"


def peek_cached_vertex_token(credentials_path: Optional[str] = None) -> Optional[str]:
    """Return the cached, non-expiring Vertex access token for the current profile, or ``None``.

    Zero network calls on the hot path: enforces multiplex ADC refusal BEFORE touching
    ``_creds_cache``, validates SA file content fingerprint so same-path SA replacements never
    hit a stale cached token, and returns ``creds.token`` only outside the 5-minute pre-expiry
    refresh window.
    """
    resolved_path = _resolve_credentials_path(credentials_path)
    if not resolved_path:
        if _adc_refused_in_multiplex():
            return None
        cache_key: tuple[Any, ...] = ("__adc__",)
    else:
        _sa_raw, cache_key = _sa_snapshot(resolved_path)
    with _creds_lock:
        cached = _creds_cache.get(cache_key)
        if cached is None:
            return None
        creds = cached[0]
        return creds.token if not _needs_refresh(creds) else None


def is_managed_vertex_credential(
    key: Any,
    *,
    allow_empty: bool = False,
    vertex_managed: bool = False,
) -> bool:
    """True iff *key* is provably a Hermes-managed Vertex OAuth credential (never an arbitrary
    opaque explicit string key supplied on an official Vertex URL).

    Accepts:
    - Empty/None when ``allow_empty=True`` (caller left auth resolution to Vertex).
    - Explicit ``vertex_managed=True`` marker (e.g. already-verified managed Vertex state).
    - Callable or string tagged ``VERTEX_OAUTH`` (e.g. ``vertex_access_token`` or a bearer
      minted by ``get_vertex_credentials`` / ``get_vertex_config``).
    - A string matching the profile's currently cached Vertex token (``peek_cached_vertex_token``).
    """
    if key is None or (isinstance(key, str) and not key.strip()):
        return bool(allow_empty)
    if vertex_managed:
        return True
    if get_credential_source(key) == VERTEX_OAUTH:
        return True
    if isinstance(key, str):
        cached = peek_cached_vertex_token()
        if cached and cached == key.strip():
            return True
    return False


def _vertex_config() -> dict:
    """Return the ``vertex:`` section of config.yaml, or {} on any failure."""
    try:
        from hermes_cli.config import load_config

        section = load_config().get("vertex")
        return section if isinstance(section, dict) else {}
    except Exception:
        return {}


def _env_or_config(env_var: str, config_key: str) -> str:
    """Setting precedence: env/secret > config.yaml; "" when neither is set."""
    return (_get_secret(env_var) or "").strip() or str(_vertex_config().get(config_key) or "").strip()


def _resolve_region(explicit: Optional[str] = None) -> str:
    """Region precedence: explicit arg > VERTEX_REGION env > config.yaml > default."""
    return explicit or _env_or_config("VERTEX_REGION", "region") or DEFAULT_REGION


def _resolve_project_override() -> Optional[str]:
    """Project-ID override (VERTEX_PROJECT_ID env > config.yaml), or None to use the creds' embedded project_id."""
    return _env_or_config("VERTEX_PROJECT_ID", "project_id") or None


def _resolve_credentials_path(explicit: Optional[str]) -> Optional[str]:
    if explicit and os.path.exists(explicit):
        return explicit
    # get_secret, not os.environ: under a multiplex gateway os.environ reflects whichever
    # .env loaded at boot, and a raw read could mint (and bill) another profile's SA tokens.
    for env_var in ("VERTEX_CREDENTIALS_PATH", "GOOGLE_APPLICATION_CREDENTIALS"):
        path = _get_secret(env_var)
        if path and os.path.exists(path):
            return path
    return None


def _sa_snapshot(resolved_path: Optional[str]) -> tuple[Optional[bytes], tuple[Any, ...]]:
    """Resolve (bytes-or-None, cache key) for one credential attempt.

    - No path (ADC): (None, ("__adc__",)) sentinel key.
    - Readable file: (bytes, (path, sha256)).
    - Unreadable file: (None, (path,)) — the caller falls back to the SDK's own file read.

    The key fingerprints file CONTENT, not stat metadata (a metadata-preserving
    atomic replacement can swap the private key under an identical stat signature,
    and this cache guards an identity). Returning the bytes lets the caller build
    credentials from the SAME snapshot the key was computed from (no stat->read TOCTOU).
    """
    if not resolved_path:
        return None, ("__adc__",)
    try:
        with open(resolved_path, "rb") as fh:
            raw = fh.read()
    except OSError:
        return None, (resolved_path,)
    return raw, (resolved_path, hashlib.sha256(raw).hexdigest())


def _load_credentials(resolved_path: Optional[str], sa_raw: Optional[bytes]) -> Optional[tuple[Any, Optional[str]]]:
    """Build (credentials, project_id) for a cache miss; None when ADC must be refused."""
    if resolved_path:
        if sa_raw is not None:
            creds = service_account.Credentials.from_service_account_info(json.loads(sa_raw), scopes=_CLOUD_PLATFORM_SCOPES)
        else:
            # Unreadable at key time: let the SDK try the file directly.
            creds = service_account.Credentials.from_service_account_file(resolved_path, scopes=_CLOUD_PLATFORM_SCOPES)
        return creds, creds.project_id
    # google.auth.default() reads GOOGLE_APPLICATION_CREDENTIALS from os.environ (set by whichever
    # profile loaded first); this profile doesn't define it, so refuse a stranger's identity.
    if _adc_refused_in_multiplex():
        _log_multiplex_adc_refused()
        return None
    return google.auth.default(scopes=_CLOUD_PLATFORM_SCOPES)


def _needs_refresh(creds) -> bool:
    """No token, expired, or within 5 minutes of expiry (google-auth's expiry is UTC without a tzinfo)."""
    expiry = getattr(creds, "expiry", None)
    if expiry is not None and expiry.tzinfo is None:
        expiry = expiry.replace(tzinfo=UTC)
    return (
        not getattr(creds, "token", None)
        or getattr(creds, "expired", False)
        or (expiry is not None and (expiry.timestamp() - time.time()) < 300)
    )


def _cached_credentials(resolved_path: Optional[str], sa_raw: Optional[bytes], cache_key: tuple[Any, ...]):
    """(credentials, project_id) from the per-content cache, loading on a miss; None when refused."""
    if not resolved_path and _adc_refused_in_multiplex():
        _log_multiplex_adc_refused()
        return None
    with _creds_lock:
        cached = _creds_cache.get(cache_key)
    if cached is None:
        loaded = _load_credentials(resolved_path, sa_raw)
        if loaded is None:
            return None
        with _creds_lock:
            existing = _creds_cache.get(cache_key)
            if existing is not None:
                return existing
            _creds_cache[cache_key] = loaded
            # A rotation leaves the old signature's entry behind; keep at most
            # one Credentials per file so stale identities can't be reused.
            for k in [k for k in list(_creds_cache) if k != cache_key and k[0] == cache_key[0]]:
                _creds_cache.pop(k, None)
            return loaded
    return cached


def _exchange_token(
    resolved_path: Optional[str],
    sa_raw: Optional[bytes],
    cache_key: tuple[Any, ...],
    *,
    force_refresh: bool = False,
) -> Optional[tuple[str, Optional[str]]]:
    """(token, project_id), refreshed when due; None when ADC is refused. Raises when Google can't be reached."""
    cached = _cached_credentials(resolved_path, sa_raw, cache_key)
    if cached is None:
        return None
    creds, project_id = cached
    try:
        if force_refresh or _needs_refresh(creds):
            creds.refresh(google.auth.transport.requests.Request())
            with _creds_lock:
                if _creds_cache.get(cache_key) is cached:
                    _creds_cache[cache_key] = (creds, project_id)
    except Exception:
        with _creds_lock:
            _creds_cache.pop(cache_key, None)  # load them again next time: the login may be repaired by then
        raise
    token = creds.token
    if isinstance(token, str) and token:
        token = tag_credential_str(token, VERTEX_OAUTH)
    return token, project_id


def _share_exchange(
    resolved_path: Optional[str],
    sa_raw: Optional[bytes],
    cache_key: tuple[Any, ...],
    *,
    force_refresh: bool = False,
) -> Optional[tuple[str, Optional[str]]]:
    """``_exchange_token``, run once for callers that overlap; a failure is raised in each of them."""
    exchange_key = (cache_key, True) if force_refresh else cache_key
    with _exchanges_lock:
        exchange = _exchanges.get(exchange_key)
        ours = exchange is None
        if exchange is None:
            exchange = _exchanges[exchange_key] = Future()
    if ours:
        try:
            try:
                exchanged = _exchange_token(resolved_path, sa_raw, cache_key, force_refresh=force_refresh)
            finally:  # before the result is out: whoever comes after it starts their own
                with _exchanges_lock:
                    del _exchanges[exchange_key]
            exchange.set_result(exchanged)
        except Exception as exc:  # health: allow BLE001 -- not swallowed: result() below raises it in every caller
            exchange.set_exception(exc)
        except BaseException:  # an interrupt is meant for this thread; the others see a failed exchange
            exchange.cancel()
            raise
    return exchange.result()


def get_vertex_credentials(
    credentials_path: Optional[str] = None,
    *,
    force_refresh: bool = False,
) -> tuple[Optional[str], Optional[str]]:
    """Return (fresh access_token, project_id) or (None, None); Credentials cached per file content."""
    if not _ensure_google_auth():
        return None, None

    resolved_path = _resolve_credentials_path(credentials_path)
    if not resolved_path and _adc_refused_in_multiplex():
        _log_multiplex_adc_refused()
        return None, None

    # One read serves both the cache key and credential construction (creds always match the fingerprint).
    sa_raw, cache_key = _sa_snapshot(resolved_path)
    try:
        exchanged = _share_exchange(resolved_path, sa_raw, cache_key, force_refresh=force_refresh)
        if exchanged is None:
            return None, None
        token, project_id = exchanged
        return token, _resolve_project_override() or project_id
    except Exception as e:
        logger.error(f"Failed to resolve Vertex AI credentials: {e}")

    # If ADC failed (e.g. expired refresh token), try the SA file before giving
    # up — it may have been added after startup. Keyed on this attempt being ADC.
    sa_path = None if resolved_path else _resolve_credentials_path(credentials_path)
    if sa_path:
        logger.info("ADC failed, retrying with service account: %s", sa_path)
        return get_vertex_credentials(sa_path, force_refresh=force_refresh)
    return None, None


def build_vertex_base_url(project_id: str, region: str = DEFAULT_REGION) -> str:
    """OpenAI-compatible Vertex base URL; ``global`` uses the bare host (Gemini 3.x preview is global-only)."""
    host = "aiplatform.googleapis.com" if region == "global" else f"{region}-aiplatform.googleapis.com"
    return f"https://{host}/v1beta1/projects/{project_id}/locations/{region}/endpoints/openapi"


def get_vertex_config(
    credentials_path: Optional[str] = None,
    region: Optional[str] = None,
    *,
    force_refresh: bool = False,
) -> tuple[Optional[str], Optional[str]]:
    """Resolve (access_token, base_url) for Vertex AI, or (None, None) on failure."""
    token, project_id = get_vertex_credentials(credentials_path, force_refresh=force_refresh)
    if not token or not project_id:
        return None, None
    if isinstance(token, str) and get_credential_source(token) != VERTEX_OAUTH:
        token = tag_credential_str(token, VERTEX_OAUTH)
    return token, build_vertex_base_url(project_id, _resolve_region(region))


def get_vertex_base_url(credentials_path: Optional[str] = None, region: Optional[str] = None) -> Optional[str]:
    """The Vertex base_url WITHOUT minting a token (no OAuth exchange), or None when the credentials
    cannot be loaded or no project resolves. For processes that route but never send — the
    gateway-backed CLI, whose gateway session mints its own token for the turn."""
    if not _ensure_google_auth():
        return None
    resolved_path = _resolve_credentials_path(credentials_path)
    if not resolved_path and _adc_refused_in_multiplex():
        _log_multiplex_adc_refused()
        return None
    sa_raw, cache_key = _sa_snapshot(resolved_path)
    try:
        cached = _cached_credentials(resolved_path, sa_raw, cache_key)
    except Exception:  # health: allow BLE001 -- same boundary as get_vertex_credentials: unloadable credentials are main's AuthError copy
        logger.debug("Vertex AI credentials could not be loaded", exc_info=True)
        with _creds_lock:
            _creds_cache.pop(cache_key, None)
        return None
    project_id = _resolve_project_override() or (cached[1] if cached else None)
    return build_vertex_base_url(project_id, _resolve_region(region)) if cached and project_id else None


def vertex_access_token() -> str:
    """Callable API key: a fresh Vertex token, minted on first use and reused until near expiry.
    One stable object, so a credential re-resolution never reads as a key change."""
    token, _project_id = get_vertex_credentials()
    if not token:
        raise RuntimeError("Vertex AI OAuth token could not be minted (see the Vertex credential settings)")
    return token


tag_credential_source(vertex_access_token, VERTEX_OAUTH)


def has_vertex_credentials() -> bool:
    """Fast check (no network): a resolvable SA JSON path, or an explicit project ID (implies ADC)."""
    return bool(_resolve_credentials_path(None) or _resolve_project_override())


def has_explicit_vertex_config() -> bool:
    """True only when the user deliberately pointed Hermes at Vertex.

    Stricter than :func:`has_vertex_credentials`: an ambient ``GOOGLE_APPLICATION_CREDENTIALS``
    must NOT gate the model picker open (unknowing spend). Only Hermes-scoped signals count.
    """
    if _resolve_project_override():
        return True
    sa_path = _get_secret("VERTEX_CREDENTIALS_PATH")
    return bool(sa_path and os.path.isfile(sa_path) and os.access(sa_path, os.R_OK))
