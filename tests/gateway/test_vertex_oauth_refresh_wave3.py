"""Wave 3 tests for the live Vertex 401 ACCESS_TOKEN_EXPIRED root fix:

1. ``gateway/run_turn_prepare.py``: ``vertex`` in ``_session_override_uses_managed_oauth`` with
   official host validation (global + regional) and rejection of non-official / proxy / HTTP hosts.
2. ``agent/client_lifecycle.py`` + ``agent/chat_completion_helpers.py``: proactive pre-flight
   Vertex OAuth refresh before opening chat requests, with a zero-I/O fast path when fresh.
3. ``gateway/run_agent_cache.py`` + ``gateway/session_execution.py``: stable
   ``_agent_config_signature`` across managed OAuth rotations + in-place token adoption on cache hit.
"""
from __future__ import annotations

import base64
import datetime
import json
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent import vertex_adapter as va
from agent.client_lifecycle import ClientLifecycleMixin
from agent.credential_source import VERTEX_OAUTH, get_credential_source, tag_credential_str
from gateway.run import GatewayRunner
from gateway.run_agent_cache import adopt_refreshed_runtime_credentials
from gateway.run_turn_prepare import _session_override_uses_managed_oauth


VERTEX_GLOBAL = "https://aiplatform.googleapis.com/v1beta1/projects/my-proj/locations/global/endpoints/openapi"
VERTEX_REGIONAL = "https://us-central1-aiplatform.googleapis.com/v1beta1/projects/my-proj/locations/us-central1/endpoints/openapi"


def _make_jwt(payload: dict) -> str:
    def _b64(obj: dict) -> str:
        raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")

    return f"{_b64({'alg': 'RS256', 'typ': 'JWT'})}.{_b64(payload)}.sig"


def _fake_creds(token: str, *, seconds_left: float = 3600.0, expired: bool = False):
    expiry = datetime.datetime.now(datetime.UTC) + datetime.timedelta(seconds=seconds_left)
    return SimpleNamespace(token=token, expired=expired, expiry=expiry)


# --------------------------------------------------------------------------- Part 1: managed oauth override


@pytest.mark.parametrize(
    "url,expected",
    [
        (VERTEX_GLOBAL, True),
        (VERTEX_REGIONAL, True),
        ("https://europe-west4-aiplatform.googleapis.com/v1beta1/projects/p/locations/europe-west4/endpoints/openapi", True),
        ("https://evil-aiplatform.googleapis.com.example/v1", False),
        ("https://proxy.example/aiplatform.googleapis.com/v1", False),
        ("https://custom.vertex.local/v1", False),
        ("http://aiplatform.googleapis.com/v1beta1/projects/p/locations/global/endpoints/openapi", False),
        ("", False),
    ],
)
def test_is_vertex_base_url_and_managed_oauth_override_detection(url, expected):
    assert va.is_vertex_base_url(url) is expected
    override = {"provider": "vertex", "base_url": url, "api_key": "ya29.old", "owns_credentials": False}
    assert _session_override_uses_managed_oauth(override) is expected


def test_vertex_override_with_owns_credentials_is_not_managed_oauth():
    override = {"provider": "vertex", "base_url": VERTEX_GLOBAL, "api_key": "explicit", "owns_credentials": True}
    assert _session_override_uses_managed_oauth(override) is False


def test_vertex_session_override_reresolves_each_turn_and_keeps_route_on_auth_loss(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("gateway.run._resolve_gateway_model", lambda *_: "default-model")
    monkeypatch.setattr("gateway.run._resolve_runtime_agent_kwargs", lambda: {
        "provider": "openrouter", "api_key": "default-key", "base_url": "https://openrouter.ai/api/v1",
    })
    runner = object.__new__(GatewayRunner)
    runner.config = None
    runner.session_store = None
    runner._session_model_overrides = {
        "session": {
            "model": "google/gemini-4-neon",
            "provider": "vertex",
            "api_key": "ya29.stale",
            "base_url": VERTEX_GLOBAL + "/",
            "api_mode": "chat_completions",
            "request_overrides": {},
            "capabilities": {},
            "credential_pool": None,
        }
    }

    tokens = iter(["ya29.fresh-1", "ya29.fresh-2"])
    monkeypatch.setattr(
        "gateway.run._resolve_runtime_agent_kwargs_for_provider",
        lambda provider, target_model=None: {
            "provider": "vertex",
            "api_key": next(tokens),
            "base_url": VERTEX_GLOBAL,
            "api_mode": "chat_completions",
            "credential_pool": None,
        },
    )

    sigs = set()
    for expected in ("ya29.fresh-1", "ya29.fresh-2"):
        model, runtime = runner._resolve_session_agent_runtime(session_key="session")
        assert model == "google/gemini-4-neon"
        assert runtime["api_key"] == expected
        assert runtime["provider"] == "vertex"
        sigs.add(runner._agent_config_signature(model, runtime, [], ""))
    assert len(sigs) == 1, "Vertex hourly token rotation must keep the agent cache signature stable"

    # Transient auth failure keeps the Vertex route and last-known token instead of falling back to openrouter.
    def fail_resolve(*_a, **_k):
        raise RuntimeError("GCP metadata timeout")

    monkeypatch.setattr("gateway.run._resolve_runtime_agent_kwargs_for_provider", fail_resolve)
    monkeypatch.setattr("gateway.run._credential_pool_for_provider", lambda *_: None)
    model, runtime = runner._resolve_session_agent_runtime(session_key="session")
    assert (model, runtime["provider"], runtime["api_key"]) == ("google/gemini-4-neon", "vertex", "ya29.fresh-2")


# --------------------------------------------------------------------------- Part 2: proactive pre-flight refresh


class _VertexLifecycleAgent(ClientLifecycleMixin):
    def __init__(self, *, api_key="ya29.initial", base_url=VERTEX_GLOBAL, provider="vertex", api_mode="chat_completions"):
        self.provider = provider
        self.api_mode = api_mode
        self.model = "google/gemini-4-neon"
        self.api_key = api_key
        self.base_url = base_url
        self._client_kwargs = {"api_key": api_key, "base_url": base_url}
        self._client_lock = threading.RLock()
        self.client = SimpleNamespace(is_closed=lambda: False)
        self.rebuilt_keys: list[str] = []
        self.created_request_keys: list[str] = []
        self.context_compressor = SimpleNamespace(api_key=api_key, adopt_main_credential=self._adopt_cc)
        self._primary_runtime = {"api_key": api_key, "compressor_api_key": api_key}

    def _adopt_cc(self, agent):
        self.context_compressor.api_key = agent.api_key

    def _replace_primary_openai_client(self, *, reason: str) -> bool:
        self.rebuilt_keys.append(self._client_kwargs["api_key"])
        self.client = SimpleNamespace(is_closed=lambda: False, api_key=self._client_kwargs["api_key"])
        return True

    def _create_openai_client(self, client_kwargs: dict, *, reason: str, shared: bool):
        self.created_request_keys.append(client_kwargs["api_key"])
        return SimpleNamespace(is_closed=lambda: False, api_key=client_kwargs["api_key"], close=lambda: None)

    def _close_openai_client(self, client, *, reason: str, shared: bool) -> None:
        pass


def test_preflight_vertex_refresh_hot_path_does_zero_network_when_fresh(monkeypatch):
    """When cached Vertex token is fresh (>5m left) and matches agent.api_key, zero refresh occurs."""
    monkeypatch.setattr(va, "_creds_cache", {("__adc__",): (_fake_creds("ya29.fresh", seconds_left=3000), "my-proj")})
    monkeypatch.setattr(va, "_resolve_credentials_path", lambda _p: None)
    refresh_calls = []
    monkeypatch.setattr(va, "get_vertex_config", lambda: refresh_calls.append(1) or ("ya29.never", VERTEX_GLOBAL))

    agent = _VertexLifecycleAgent(api_key="ya29.fresh")
    assert agent._ensure_fresh_vertex_credentials() is False
    client = agent._create_request_openai_client(reason="test")
    assert client.api_key == "ya29.fresh"
    assert refresh_calls == []
    assert agent.rebuilt_keys == []


@pytest.mark.parametrize(
    "cache_state",
    ["empty", "expired", "within_5min", "sibling_rotated"],
)
def test_preflight_vertex_refresh_fires_before_request_when_stale_or_rotated(monkeypatch, cache_state):
    """Missing, expired, within-5m-of-expiry, or sibling-rotated token refreshes BEFORE request."""
    monkeypatch.setattr(va, "_resolve_credentials_path", lambda _p: None)
    if cache_state == "empty":
        cache = {}
    elif cache_state == "expired":
        cache = {("__adc__",): (_fake_creds("ya29.old", seconds_left=-10, expired=True), "my-proj")}
    elif cache_state == "within_5min":
        cache = {("__adc__",): (_fake_creds("ya29.old", seconds_left=120), "my-proj")}
    else:
        cache = {("__adc__",): (_fake_creds("ya29.new-from-sibling", seconds_left=3500), "my-proj")}
    monkeypatch.setattr(va, "_creds_cache", cache)

    expected_token = "ya29.new-from-sibling" if cache_state == "sibling_rotated" else "ya29.minted-fresh"
    get_calls = []

    def fake_get_vertex_config():
        get_calls.append(1)
        return expected_token, VERTEX_GLOBAL

    monkeypatch.setattr(va, "get_vertex_config", fake_get_vertex_config)

    agent = _VertexLifecycleAgent(api_key="ya29.old")
    req_client = agent._create_request_openai_client(reason="test")

    assert len(get_calls) == 1
    assert agent.api_key == expected_token
    assert agent._client_kwargs["api_key"] == expected_token
    assert req_client.api_key == expected_token
    assert agent.context_compressor.api_key == expected_token
    assert agent._primary_runtime["api_key"] == expected_token


def test_preflight_vertex_refresh_skips_custom_non_vertex_host(monkeypatch):
    """A custom non-Vertex proxy URL with provider='vertex' must never call GCP ADC."""
    monkeypatch.setattr(va, "_creds_cache", {})
    monkeypatch.setattr(va, "_resolve_credentials_path", lambda _p: None)
    get_calls = []
    monkeypatch.setattr(va, "get_vertex_config", lambda: get_calls.append(1) or ("ya29.gcp", VERTEX_GLOBAL))

    agent = _VertexLifecycleAgent(api_key="sk-custom", base_url="https://proxy.example/v1")
    assert agent._ensure_fresh_vertex_credentials() is False
    assert get_calls == []
    assert agent.api_key == "sk-custom"


def test_open_chat_stream_triggers_proactive_vertex_refresh_once_at_checkout_boundary(monkeypatch):
    """_open_chat_stream relies on the single clean checkout boundary in _create_request_openai_client."""
    from agent.chat_completion_helpers import _StreamingCall

    monkeypatch.setattr(va, "_resolve_credentials_path", lambda _p: None)
    monkeypatch.setattr(va, "_creds_cache", {("__adc__",): (_fake_creds("ya29.fresh", seconds_left=3600), "my-proj")})
    peek_calls = []
    real_peek = va.peek_cached_vertex_token

    def spy_peek(*a, **k):
        peek_calls.append(1)
        return real_peek(*a, **k)

    monkeypatch.setattr(va, "peek_cached_vertex_token", spy_peek)

    order: list[str] = []
    fake_stream = object()
    agent = _VertexLifecycleAgent(api_key="ya29.fresh")
    real_create = agent._create_openai_client

    def create_with_completions(client_kwargs: dict, *, reason: str, shared: bool):
        c = real_create(client_kwargs, reason=reason, shared=shared)
        c.chat = SimpleNamespace(
            completions=SimpleNamespace(create=lambda **kw: (order.append("create"), fake_stream)[1])
        )
        return c

    agent._create_openai_client = create_with_completions
    agent._touch_activity = lambda *_a: None

    attempt = object.__new__(_StreamingCall)
    attempt.agent = agent
    attempt.clients = SimpleNamespace(set_client=lambda c: c)
    attempt.last_chunk_time = {"t": 0.0}

    monkeypatch.setattr("agent.chat_completion_helpers.apply_stream_policy", lambda *_a: None)
    monkeypatch.setattr("agent.chat_completion_helpers.bypass_chat_sdk_request_transform", lambda kw, _c: kw)

    res = attempt._open_chat_stream({"model": "google/gemini-4-neon", "messages": []})
    assert res is fake_stream
    assert order == ["create"]
    assert len(peek_calls) == 1, "proactive Vertex check must run ONCE per stream open (no duplicate pre-flight)"


# --------------------------------------------------------------------------- Part 3: cache signature & cache-hit adoption


def test_agent_config_signature_stable_across_vertex_and_same_account_jwt_rotations(monkeypatch):
    monkeypatch.setattr(va, "_resolve_credentials_path", lambda _p=None: None)
    monkeypatch.setattr(va, "_adc_refused_in_multiplex", lambda: False)
    # Official Vertex (ADC): rotating managed ya29.* tokens and callable vertex_access_token share one signature.
    rt_v1 = {
        "provider": "vertex",
        "base_url": VERTEX_GLOBAL,
        "api_key": tag_credential_str("ya29.hour-1", VERTEX_OAUTH),
        "api_mode": "chat_completions",
    }
    rt_v2 = {
        "provider": "vertex",
        "base_url": VERTEX_GLOBAL,
        "api_key": tag_credential_str("ya29.hour-2", VERTEX_OAUTH),
        "api_mode": "chat_completions",
    }
    rt_v_fn = {"provider": "vertex", "base_url": VERTEX_GLOBAL, "api_key": va.vertex_access_token, "api_mode": "chat_completions"}
    s1 = GatewayRunner._agent_config_signature("google/gemini-4-neon", rt_v1, ["terminal"], "")
    s2 = GatewayRunner._agent_config_signature("google/gemini-4-neon", rt_v2, ["terminal"], "")
    s3 = GatewayRunner._agent_config_signature("google/gemini-4-neon", rt_v_fn, ["terminal"], "")
    assert s1 == s2 == s3

    # Untagged arbitrary opaque string bearers on official Vertex URLs MUST NOT share a signature.
    rt_opaque_1 = {"provider": "vertex", "base_url": VERTEX_GLOBAL, "api_key": "ya29.opaque-1", "api_mode": "chat_completions"}
    rt_opaque_2 = {"provider": "vertex", "base_url": VERTEX_GLOBAL, "api_key": "ya29.opaque-2", "api_mode": "chat_completions"}
    s_opaque_1 = GatewayRunner._agent_config_signature("google/gemini-4-neon", rt_opaque_1, ["terminal"], "")
    s_opaque_2 = GatewayRunner._agent_config_signature("google/gemini-4-neon", rt_opaque_2, ["terminal"], "")
    assert s_opaque_1 != s_opaque_2
    assert s_opaque_1 != s1

    # Custom non-Vertex proxy host with provider='vertex' still fingerprints the full key.
    rt_p1 = {"provider": "vertex", "base_url": "https://proxy.example/v1", "api_key": "key-1", "api_mode": "chat_completions"}
    rt_p2 = {"provider": "vertex", "base_url": "https://proxy.example/v1", "api_key": "key-2", "api_mode": "chat_completions"}
    assert GatewayRunner._agent_config_signature("google/gemini-4-neon", rt_p1, ["terminal"], "") != (
        GatewayRunner._agent_config_signature("google/gemini-4-neon", rt_p2, ["terminal"], "")
    )

    # Codex OAuth JWT: same workspace (chatgpt_account_id) + principal -> stable across hourly refresh;
    # different workspace OR different principal OR missing workspace -> rebuilds.
    codex_url = "https://chatgpt.com/backend-api/codex"
    jwt_a1 = _make_jwt({"sub": "acct-alpha", "https://api.openai.com/auth": {"chatgpt_account_id": "ws-1", "chatgpt_user_id": "u-1"}, "exp": 1000})
    jwt_a2 = _make_jwt({"sub": "acct-alpha", "https://api.openai.com/auth": {"chatgpt_account_id": "ws-1", "chatgpt_user_id": "u-1"}, "exp": 4600})
    jwt_ws2 = _make_jwt({"sub": "acct-alpha", "https://api.openai.com/auth": {"chatgpt_account_id": "ws-2", "chatgpt_user_id": "u-1"}, "exp": 4600})
    jwt_b = _make_jwt({"sub": "acct-beta", "https://api.openai.com/auth": {"chatgpt_account_id": "ws-1", "chatgpt_user_id": "u-2"}, "exp": 4600})
    jwt_no_ws_1 = _make_jwt({"sub": "acct-alpha", "exp": 1000})
    jwt_no_ws_2 = _make_jwt({"sub": "acct-alpha", "exp": 4600})
    sa1 = GatewayRunner._agent_config_signature(
        "gpt-5.4", {"provider": "openai-codex", "base_url": codex_url, "api_key": jwt_a1, "api_mode": "codex_responses"}, [], "",
    )
    sa2 = GatewayRunner._agent_config_signature(
        "gpt-5.4", {"provider": "openai-codex", "base_url": codex_url, "api_key": jwt_a2, "api_mode": "codex_responses"}, [], "",
    )
    sws2 = GatewayRunner._agent_config_signature(
        "gpt-5.4", {"provider": "openai-codex", "base_url": codex_url, "api_key": jwt_ws2, "api_mode": "codex_responses"}, [], "",
    )
    sb = GatewayRunner._agent_config_signature(
        "gpt-5.4", {"provider": "openai-codex", "base_url": codex_url, "api_key": jwt_b, "api_mode": "codex_responses"}, [], "",
    )
    snw1 = GatewayRunner._agent_config_signature(
        "gpt-5.4", {"provider": "openai-codex", "base_url": codex_url, "api_key": jwt_no_ws_1, "api_mode": "codex_responses"}, [], "",
    )
    snw2 = GatewayRunner._agent_config_signature(
        "gpt-5.4", {"provider": "openai-codex", "base_url": codex_url, "api_key": jwt_no_ws_2, "api_mode": "codex_responses"}, [], "",
    )
    assert sa1 == sa2
    assert sa1 != sws2
    assert sa1 != sb
    assert snw1 != snw2, "Codex JWT without chatgpt_account_id must fail closed (full hash)"


def test_cache_hit_adopts_refreshed_oauth_token_onto_reused_agent(monkeypatch):
    """On cache hit, adopt_refreshed_runtime_credentials updates agent + client_kwargs + _primary_runtime + compressor."""
    monkeypatch.setattr(va, "_resolve_credentials_path", lambda _p=None: None)
    monkeypatch.setattr(va, "_adc_refused_in_multiplex", lambda: False)
    old_tok = tag_credential_str("ya29.expired-hour-1", VERTEX_OAUTH)
    fresh_tok = tag_credential_str("ya29.fresh-hour-2", VERTEX_OAUTH)
    agent = _VertexLifecycleAgent(api_key=old_tok)
    agent._vertex_managed_oauth = True
    agent._primary_runtime["client_kwargs"] = {"api_key": old_tok, "base_url": VERTEX_GLOBAL}
    runtime_fresh = {
        "provider": "vertex",
        "base_url": VERTEX_GLOBAL,
        "api_key": fresh_tok,
        "api_mode": "chat_completions",
    }

    changed = adopt_refreshed_runtime_credentials(agent, runtime_fresh)
    assert changed is True
    assert agent.api_key == "ya29.fresh-hour-2"
    assert get_credential_source(agent.api_key) == VERTEX_OAUTH
    assert agent._client_kwargs["api_key"] == "ya29.fresh-hour-2"
    assert agent.rebuilt_keys == ["ya29.fresh-hour-2"]
    assert agent.context_compressor.api_key == "ya29.fresh-hour-2"
    assert agent._primary_runtime["api_key"] == "ya29.fresh-hour-2"
    assert agent._primary_runtime["client_kwargs"]["api_key"] == "ya29.fresh-hour-2"

    # Calling again with the same token is a no-op (no client rebuild).
    assert adopt_refreshed_runtime_credentials(agent, runtime_fresh) is False
    assert agent.rebuilt_keys == ["ya29.fresh-hour-2"]


def test_resolve_turn_agent_reuses_cached_vertex_agent_and_adopts_rotated_token(monkeypatch):
    """End-to-end _resolve_turn_agent cache hit across hourly Vertex token rotation."""
    from gateway.session_execution import GatewaySessionAgentMixin

    monkeypatch.setattr(va, "_resolve_credentials_path", lambda _p=None: None)
    monkeypatch.setattr(va, "_adc_refused_in_multiplex", lambda: False)

    tok1 = tag_credential_str("ya29.hour-1", VERTEX_OAUTH)
    tok2 = tag_credential_str("ya29.hour-2", VERTEX_OAUTH)
    cached_agent = _VertexLifecycleAgent(api_key=tok1)
    cached_agent._vertex_managed_oauth = True
    cached_agent.max_iterations = 50
    rt1 = {"provider": "vertex", "base_url": VERTEX_GLOBAL, "api_key": tok1, "api_mode": "chat_completions"}
    rt2 = {"provider": "vertex", "base_url": VERTEX_GLOBAL, "api_key": tok2, "api_mode": "chat_completions"}

    sig1 = GatewayRunner._agent_config_signature("google/gemini-4-neon", rt1, ["terminal"], "", cache_keys={"delegation.gateway_inline": False})

    runner = SimpleNamespace(
        _agent_cache={"skey": (cached_agent, sig1, 4, "sid-1")},
        _agent_cache_lock=threading.Lock(),
        _extract_cache_busting_config=lambda _cfg: {},
        _agent_config_signature=GatewayRunner._agent_config_signature,
        _init_cached_agent_for_turn=lambda _a, _d: None,
        _apply_fallback_chain_to_agent=lambda _a, _fb: None,
        _refresh_fallback_model=lambda: None,
        _idle_compact_after_for_source=lambda _s, _c: None,
        persistence=None,
        session_store=SimpleNamespace(_is_session_ended_in_db=lambda *a, **k: False),
    )
    turn = object.__new__(GatewaySessionAgentMixin)
    turn._runner = runner
    turn._ctx = SimpleNamespace(
        session_key="skey",
        session_id="sid-1",
        source=SimpleNamespace(user_id="", user_id_alt="", platform=None),
        user_config={},
        enabled_toolsets=["terminal"],
        interim_assistant_messages_enabled=False,
        _interrupt_depth=0,
    )
    monkeypatch.setattr(turn, "_skip_context_files", lambda _pk: False)
    monkeypatch.setattr(turn, "_current_message_count", lambda: 4)
    monkeypatch.setattr("gateway.session_execution.api_runtime_locked", lambda: None)
    monkeypatch.setattr("gateway.session_api_turn.api_turn_narrowed", lambda: False)
    monkeypatch.setattr("agent.subagents.config.gateway_delegation_inline", lambda *a, **k: False)
    build_fresh = MagicMock(side_effect=AssertionError("cached Vertex agent should not be rebuilt on token rotation"))
    monkeypatch.setattr(turn, "_build_fresh_agent", build_fresh)

    agent, reused = turn._resolve_turn_agent(
        {"model": "google/gemini-4-neon", "runtime": rt2}, "local", "", 90, None, {},
    )
    assert reused is True
    assert agent is cached_agent
    assert agent.api_key == "ya29.hour-2"
    assert agent._client_kwargs["api_key"] == "ya29.hour-2"
    assert agent.rebuilt_keys == ["ya29.hour-2"]
    build_fresh.assert_not_called()


# --------------------------------------------------------------------------- Blocker 1: owns_credentials & pinned Vertex route


def test_vertex_owns_credentials_never_refreshes_and_propagates_through_turn_prep(monkeypatch):
    """Explicit owns_credentials=True carries from turn prep onto the agent and blocks all Vertex refreshes."""
    from gateway.run_turn_prepare import _session_override_snapshot
    from gateway.session_execution import GatewaySessionAgentMixin

    override = {
        "provider": "vertex",
        "base_url": VERTEX_GLOBAL,
        "api_key": "explicit-static-key",
        "api_mode": "chat_completions",
        "owns_credentials": True,
    }
    snap = _session_override_snapshot(override)
    assert snap.get("owns_credentials") is True

    runner_stub = SimpleNamespace(_service_tier=None)
    route = GatewayRunner._resolve_turn_agent_config(runner_stub, "hi", "google/gemini-4-neon", snap)
    assert route["runtime"].get("owns_credentials") is True

    # Build fresh agent with a realistic AIAgent stub that doesn't accept owns_credentials kwarg:
    # _build_fresh_agent still stamps _owns_credentials = True.
    built_kwargs = {}

    class _FakeAgent(_VertexLifecycleAgent):
        def __init__(self, **kw):
            built_kwargs.update(kw)
            super().__init__(api_key=kw["api_key"], base_url=kw["base_url"], provider=kw["provider"], api_mode=kw["api_mode"])

    turn = object.__new__(GatewaySessionAgentMixin)
    turn._runner = SimpleNamespace(
        _prefill_messages=None,
        _refresh_fallback_model=lambda: None,
        persistence=None,
    )
    turn._ctx = SimpleNamespace(
        AIAgent=_FakeAgent,
        user_config={},
        enabled_toolsets=[],
        disabled_toolsets=[],
        session_id="s-own",
        session_key="k-own",
        source=SimpleNamespace(user_id="", user_id_alt="", user_name="", chat_id="", chat_name="", chat_type="", thread_id="", platform=None),
    )
    monkeypatch.setattr("gateway.session_policy.policy_for_source", lambda *_a: None)
    monkeypatch.setattr("gateway.session_api_turn.api_turn_narrowed", lambda: False)
    monkeypatch.setattr("gateway.session_execution.api_runtime_locked", lambda: None)

    agent = turn._build_fresh_agent(route, "local", "", 10, None, {}, False)
    assert agent._owns_credentials is True

    # Neither proactive refresh nor forced 401 refresh may touch an agent with _owns_credentials=True.
    get_calls = []
    monkeypatch.setattr(va, "_creds_cache", {})
    monkeypatch.setattr(va, "_resolve_credentials_path", lambda _p=None: None)
    monkeypatch.setattr(va, "get_vertex_config", lambda **_kw: get_calls.append(1) or ("ya29.ambient", VERTEX_GLOBAL))

    assert agent._ensure_fresh_vertex_credentials() is False
    assert agent._try_refresh_vertex_client_credentials(force_refresh=True) is False
    assert get_calls == []
    assert agent.api_key == "explicit-static-key"
    assert agent.rebuilt_keys == []


@pytest.mark.parametrize(
    "bad_returned_url",
    [
        "https://aiplatform.googleapis.com/v1beta1/projects/other-proj/locations/global/endpoints/openapi",
        "https://us-central1-aiplatform.googleapis.com/v1beta1/projects/my-proj/locations/us-central1/endpoints/openapi",
        "https://proxy.example/v1beta1/projects/my-proj/locations/global/endpoints/openapi",
        "http://aiplatform.googleapis.com/v1beta1/projects/my-proj/locations/global/endpoints/openapi",
    ],
)
def test_vertex_refresh_refuses_mismatched_project_region_or_origin(monkeypatch, bad_returned_url):
    """Returned base_url with different project, region, or origin is refused rather than silently moving the agent."""
    monkeypatch.setattr(va, "_creds_cache", {})
    monkeypatch.setattr(va, "_resolve_credentials_path", lambda _p=None: None)
    monkeypatch.setattr(va, "get_vertex_config", lambda **_kw: ("ya29.new-token", bad_returned_url))

    agent = _VertexLifecycleAgent(api_key="ya29.old", base_url=VERTEX_GLOBAL)
    assert agent._try_refresh_vertex_client_credentials(force_refresh=False) is False
    assert agent._try_refresh_vertex_client_credentials(force_refresh=True) is False
    assert agent.api_key == "ya29.old"
    assert agent.base_url == VERTEX_GLOBAL
    assert agent._client_kwargs["api_key"] == "ya29.old"
    assert agent.rebuilt_keys == []


# --------------------------------------------------------------------------- Blocker 2: cache-hit adoption safety


def test_cache_hit_refuses_mismatched_live_base_url_and_rebuilds_cleanly(monkeypatch):
    """Messages credential-pool rotation moving live client A -> B without _fallback_activated
    must NOT install A's key on B's URL — refuses in-place adoption and triggers clean rebuild."""
    from gateway.session_execution import GatewaySessionAgentMixin

    # Cached agent originally built on route A, then pool-rotated live client to endpoint B!
    cached_agent = SimpleNamespace(
        provider="anthropic",
        api_mode="anthropic_messages",
        api_key="key-B",
        base_url="https://endpoint-b.example/v1",
        _anthropic_api_key="key-B",
        _anthropic_base_url="https://endpoint-b.example/v1",
        _fallback_activated=False,
        max_iterations=50,
        _adopt_anthropic_token=MagicMock(side_effect=AssertionError("must NEVER install A's key onto B's URL")),
    )
    rt_a = {
        "provider": "anthropic",
        "api_mode": "anthropic_messages",
        "base_url": "https://endpoint-a.example/v1",
        "api_key": "key-A",
    }
    assert adopt_refreshed_runtime_credentials(cached_agent, rt_a) is False
    assert cached_agent._anthropic_api_key == "key-B"
    assert cached_agent._anthropic_base_url == "https://endpoint-b.example/v1"

    sig_a = GatewayRunner._agent_config_signature("claude-opus-4-6", rt_a, [], "", cache_keys={"delegation.gateway_inline": False})
    rebuilt_agent = SimpleNamespace(provider="anthropic", api_mode="anthropic_messages", api_key="key-A", base_url="https://endpoint-a.example/v1")
    evicted_list = []

    runner = SimpleNamespace(
        _agent_cache={"skey": (cached_agent, sig_a, 2, "sid-1")},
        _agent_cache_lock=threading.Lock(),
        _extract_cache_busting_config=lambda _cfg: {},
        _agent_config_signature=GatewayRunner._agent_config_signature,
        _init_cached_agent_for_turn=lambda _a, _d: None,
        _apply_fallback_chain_to_agent=lambda _a, _fb: None,
        _refresh_fallback_model=lambda: None,
        _idle_compact_after_for_source=lambda _s, _c: None,
        _enforce_agent_cache_cap=lambda: None,
        persistence=None,
        session_store=SimpleNamespace(_is_session_ended_in_db=lambda *a, **k: False),
    )
    turn = object.__new__(GatewaySessionAgentMixin)
    turn._runner = runner
    turn._ctx = SimpleNamespace(
        session_key="skey",
        session_id="sid-1",
        source=SimpleNamespace(user_id="", user_id_alt="", platform=None),
        user_config={},
        enabled_toolsets=[],
        interim_assistant_messages_enabled=False,
        _interrupt_depth=0,
    )
    monkeypatch.setattr(turn, "_skip_context_files", lambda _pk: False)
    monkeypatch.setattr(turn, "_current_message_count", lambda: 2)
    monkeypatch.setattr(turn, "_release_evicted_agent", lambda a: evicted_list.append(a))
    monkeypatch.setattr("gateway.session_execution.api_runtime_locked", lambda: None)
    monkeypatch.setattr("gateway.session_api_turn.api_turn_narrowed", lambda: False)
    monkeypatch.setattr("agent.subagents.config.gateway_delegation_inline", lambda *a, **k: False)
    build_fresh = MagicMock(return_value=rebuilt_agent)
    monkeypatch.setattr(turn, "_build_fresh_agent", build_fresh)

    agent, reused = turn._resolve_turn_agent(
        {"model": "claude-opus-4-6", "runtime": rt_a}, "local", "", 50, None, {},
    )
    assert reused is False
    assert agent is rebuilt_agent
    assert evicted_list == [cached_agent]
    build_fresh.assert_called_once()


def test_cache_hit_refuses_non_managed_oauth_same_url_pool_rotation_and_rebuilds(monkeypatch):
    """Non-managed-OAuth pool rotation (same URL, key A -> B) refuses in-place adoption and triggers rebuild."""
    from gateway.session_execution import GatewaySessionAgentMixin

    cached_agent = _VertexLifecycleAgent(
        api_key="sk-or-key-B", base_url="https://openrouter.ai/api/v1", provider="openrouter", api_mode="chat_completions",
    )
    rt_a = {
        "provider": "openrouter",
        "api_mode": "chat_completions",
        "base_url": "https://openrouter.ai/api/v1",
        "api_key": "sk-or-key-A",
    }
    assert adopt_refreshed_runtime_credentials(cached_agent, rt_a) is False
    assert cached_agent.api_key == "sk-or-key-B"

    # Also test Codex different-workspace live drift refuses in-place adoption.
    codex_url = "https://chatgpt.com/backend-api/codex"
    jwt_ws1 = _make_jwt({"sub": "u", "https://api.openai.com/auth": {"chatgpt_account_id": "ws-1", "chatgpt_user_id": "u-1"}})
    jwt_ws2 = _make_jwt({"sub": "u", "https://api.openai.com/auth": {"chatgpt_account_id": "ws-2", "chatgpt_user_id": "u-1"}})
    codex_agent = _VertexLifecycleAgent(api_key=jwt_ws2, base_url=codex_url, provider="openai-codex", api_mode="codex_responses")
    rt_codex_ws1 = {"provider": "openai-codex", "api_mode": "codex_responses", "base_url": codex_url, "api_key": jwt_ws1}
    assert adopt_refreshed_runtime_credentials(codex_agent, rt_codex_ws1) is False
    assert codex_agent.api_key == jwt_ws2

    # End-to-end _resolve_turn_agent triggers rebuild when openrouter key drifted.
    sig = GatewayRunner._agent_config_signature("anthropic/claude-sonnet-4", rt_a, [], "", cache_keys={"delegation.gateway_inline": False})
    rebuilt_agent = SimpleNamespace(provider="openrouter", api_key="sk-or-key-A")
    runner = SimpleNamespace(
        _agent_cache={"skey": (cached_agent, sig, 1, "sid-1")},
        _agent_cache_lock=threading.Lock(),
        _extract_cache_busting_config=lambda _cfg: {},
        _agent_config_signature=GatewayRunner._agent_config_signature,
        _init_cached_agent_for_turn=lambda _a, _d: None,
        _apply_fallback_chain_to_agent=lambda _a, _fb: None,
        _refresh_fallback_model=lambda: None,
        _idle_compact_after_for_source=lambda _s, _c: None,
        _enforce_agent_cache_cap=lambda: None,
        persistence=None,
        session_store=SimpleNamespace(_is_session_ended_in_db=lambda *a, **k: False),
    )
    turn = object.__new__(GatewaySessionAgentMixin)
    turn._runner = runner
    turn._ctx = SimpleNamespace(
        session_key="skey",
        session_id="sid-1",
        source=SimpleNamespace(user_id="", user_id_alt="", platform=None),
        user_config={},
        enabled_toolsets=[],
        interim_assistant_messages_enabled=False,
        _interrupt_depth=0,
    )
    monkeypatch.setattr(turn, "_skip_context_files", lambda _pk: False)
    monkeypatch.setattr(turn, "_current_message_count", lambda: 1)
    monkeypatch.setattr(turn, "_release_evicted_agent", lambda _a: None)
    monkeypatch.setattr("gateway.session_execution.api_runtime_locked", lambda: None)
    monkeypatch.setattr("gateway.session_api_turn.api_turn_narrowed", lambda: False)
    monkeypatch.setattr("agent.subagents.config.gateway_delegation_inline", lambda *a, **k: False)
    build_fresh = MagicMock(return_value=rebuilt_agent)
    monkeypatch.setattr(turn, "_build_fresh_agent", build_fresh)

    agent, reused = turn._resolve_turn_agent({"model": "anthropic/claude-sonnet-4", "runtime": rt_a}, "local", "", 50, None, {})
    assert reused is False
    assert agent is rebuilt_agent
    build_fresh.assert_called_once()


# --------------------------------------------------------------------------- Major 4: principal-distinct fingerprints


def test_vertex_different_sas_produce_distinct_signatures_while_same_sa_rotation_shares(tmp_path, monkeypatch):
    """Two different Vertex SAs targeting the same project/region NEVER share a signature; same SA rotating bearer DOES."""
    sa_a = tmp_path / "sa_a.json"
    sa_b = tmp_path / "sa_b.json"
    sa_a.write_text('{"client_email": "sa-a@my-proj.iam.gserviceaccount.com", "project_id": "my-proj"}')
    sa_b.write_text('{"client_email": "sa-b@my-proj.iam.gserviceaccount.com", "project_id": "my-proj"}')

    active_sa = [str(sa_a)]
    monkeypatch.setattr(va, "_resolve_credentials_path", lambda _p=None: active_sa[0])

    rt_a1 = {"provider": "vertex", "base_url": VERTEX_GLOBAL, "api_key": tag_credential_str("ya29.sa-a-hour-1", VERTEX_OAUTH), "api_mode": "chat_completions"}
    rt_a2 = {"provider": "vertex", "base_url": VERTEX_GLOBAL, "api_key": tag_credential_str("ya29.sa-a-hour-2", VERTEX_OAUTH), "api_mode": "chat_completions"}
    sig_a1 = GatewayRunner._agent_config_signature("google/gemini-4-neon", rt_a1, [], "")
    sig_a2 = GatewayRunner._agent_config_signature("google/gemini-4-neon", rt_a2, [], "")
    assert sig_a1 == sig_a2, "same SA rotating hourly bearer must share signature"

    # Switch to SA B on the exact same project/region URL.
    active_sa[0] = str(sa_b)
    rt_b1 = {"provider": "vertex", "base_url": VERTEX_GLOBAL, "api_key": tag_credential_str("ya29.sa-b-hour-1", VERTEX_OAUTH), "api_mode": "chat_completions"}
    sig_b1 = GatewayRunner._agent_config_signature("google/gemini-4-neon", rt_b1, [], "")
    assert sig_b1 != sig_a1, "two different Vertex SAs targeting the same project/region must NEVER share a signature"


def test_key_cmd_and_tagged_callable_fingerprints_distinguish_changed_callables():
    """CommandTokenSource uses cache_identity (changed command -> different signature); unknown tagged callables fail closed."""
    from agent.command_token_source import CommandTokenSource
    from agent.credential_source import ENTRA_ID, KEY_CMD, tag_credential_source

    cmd_a1 = CommandTokenSource("vault-helper --env prod", "custom")
    cmd_a2 = CommandTokenSource("vault-helper --env prod", "custom")
    cmd_b = CommandTokenSource("vault-helper --env staging", "custom")

    rt_a1 = {"provider": "custom", "base_url": "https://gw.example/v1", "api_key": cmd_a1, "api_mode": "chat_completions"}
    rt_a2 = {"provider": "custom", "base_url": "https://gw.example/v1", "api_key": cmd_a2, "api_mode": "chat_completions"}
    rt_b = {"provider": "custom", "base_url": "https://gw.example/v1", "api_key": cmd_b, "api_mode": "chat_completions"}

    s_a1 = GatewayRunner._agent_config_signature("m", rt_a1, [], "")
    s_a2 = GatewayRunner._agent_config_signature("m", rt_a2, [], "")
    s_b = GatewayRunner._agent_config_signature("m", rt_b, [], "")
    assert s_a1 == s_a2, "identical key_cmd commands share signature"
    assert s_a1 != s_b, "changed key_cmd command MUST produce a different signature"

    # Replacement tagged callables without cache_identity must NOT collapse onto a bare type tag.
    fn_1 = tag_credential_source(lambda: "tok-1", KEY_CMD)
    fn_2 = tag_credential_source(lambda: "tok-2", KEY_CMD)
    entra_1 = tag_credential_source(lambda: "e-1", ENTRA_ID)
    entra_2 = tag_credential_source(lambda: "e-2", ENTRA_ID)
    assert GatewayRunner._agent_config_signature("m", {**rt_a1, "api_key": fn_1}, [], "") != (
        GatewayRunner._agent_config_signature("m", {**rt_a1, "api_key": fn_2}, [], "")
    )
    assert GatewayRunner._agent_config_signature("m", {**rt_a1, "api_key": entra_1}, [], "") != (
        GatewayRunner._agent_config_signature("m", {**rt_a1, "api_key": entra_2}, [], "")
    )


# --------------------------------------------------------------------------- Major 6: atomic update, rollback, 401 force-refresh, aux freshness


def test_atomic_credential_update_keeps_primary_runtime_client_kwargs_fresh_and_rolls_back_on_failure(monkeypatch):
    """Successful rotation updates _primary_runtime['client_kwargs']['api_key'] + pool entry id;
    failed SDK rebuild rolls back ALL fields cleanly."""
    from agent.agent_runtime_helpers import _apply_primary_runtime_fields

    monkeypatch.setattr(va, "_creds_cache", {})
    monkeypatch.setattr(va, "_resolve_credentials_path", lambda _p=None: None)
    monkeypatch.setattr(va, "get_vertex_config", lambda **_kw: ("ya29.fresh-2", VERTEX_GLOBAL))

    agent = _VertexLifecycleAgent(api_key="ya29.old-1")
    agent._primary_runtime = {
        "model": "google/gemini-4-neon",
        "provider": "vertex",
        "requested_provider": "vertex",
        "base_url": VERTEX_GLOBAL,
        "api_mode": "chat_completions",
        "api_key": "ya29.old-1",
        "compressor_api_key": "ya29.old-1",
        "client_kwargs": {"api_key": "ya29.old-1", "base_url": VERTEX_GLOBAL},
        "reasoning_echo_flag": False,
        "request_overrides": {},
    }
    agent._credential_pool = SimpleNamespace(entry_id_for_api_key=lambda k: f"row:{k}")
    agent._credential_pool_entry_id = "row:ya29.old-1"

    # Case 1: failed SDK rebuild rolls EVERYTHING back.
    agent._replace_primary_openai_client = lambda *, reason: False
    assert agent._try_refresh_vertex_client_credentials() is False
    assert agent.api_key == "ya29.old-1"
    assert agent.base_url == VERTEX_GLOBAL
    assert agent._client_kwargs["api_key"] == "ya29.old-1"
    assert agent._primary_runtime["api_key"] == "ya29.old-1"
    assert agent._primary_runtime["client_kwargs"]["api_key"] == "ya29.old-1"
    assert agent.context_compressor.api_key == "ya29.old-1"
    assert agent._credential_pool_entry_id == "row:ya29.old-1"

    # Case 2: successful SDK rebuild advances ALL holders atomically; restoring _primary_runtime stays fresh.
    agent._replace_primary_openai_client = _VertexLifecycleAgent._replace_primary_openai_client.__get__(agent)
    assert agent._try_refresh_vertex_client_credentials() is True
    assert agent.api_key == "ya29.fresh-2"
    assert agent._client_kwargs["api_key"] == "ya29.fresh-2"
    assert agent._primary_runtime["api_key"] == "ya29.fresh-2"
    assert agent._primary_runtime["compressor_api_key"] == "ya29.fresh-2"
    assert agent._primary_runtime["client_kwargs"]["api_key"] == "ya29.fresh-2"
    assert agent.context_compressor.api_key == "ya29.fresh-2"
    assert agent._credential_pool_entry_id == "row:ya29.fresh-2"

    # Simulate transport recovery / fallback restore reading _primary_runtime: wire key MUST stay fresh!
    _apply_primary_runtime_fields(agent, agent._primary_runtime)
    assert agent.api_key == "ya29.fresh-2"
    assert agent._client_kwargs["api_key"] == "ya29.fresh-2"


def test_vertex_401_recovery_forces_remint_even_on_locally_unexpired_token(monkeypatch):
    """401 on a revoked-but-locally-unexpired Vertex bearer passes force_refresh=True to get_vertex_config."""
    from agent.credential_auth_recovery import refresh_after_401

    seen_force: list[bool] = []

    def fake_get_vertex_config(*, force_refresh: bool = False):
        seen_force.append(force_refresh)
        if not force_refresh:
            return "ya29.revoked-but-unexpired", VERTEX_GLOBAL
        return "ya29.reminted-after-401", VERTEX_GLOBAL

    monkeypatch.setattr(va, "get_vertex_config", fake_get_vertex_config)
    monkeypatch.setattr("agent.conversation_loop._credential_refresh_profile", lambda _a: None)

    agent = _VertexLifecycleAgent(api_key="ya29.revoked-but-unexpired")
    retry = SimpleNamespace(
        codex_auth_retry_attempted=False,
        vertex_auth_retry_attempted=False,
        nous_auth_retry_attempted=False,
        provider_auth_retry_attempted=False,
        provider_auth_refresh_attempted=False,
        anthropic_auth_retry_attempted=False,
    )

    res = refresh_after_401(agent, RuntimeError("401 unauthorized"), retry, status_code=401)
    assert res.refreshed is True
    assert seen_force == [True]
    assert agent.api_key == "ya29.reminted-after-401"
    assert agent._client_kwargs["api_key"] == "ya29.reminted-after-401"


def test_aux_vertex_client_refreshes_expired_bearer_on_cache_hit(monkeypatch):
    """Cached aux Vertex client returns immediately when fresh and rebuilds when bearer expires or rotates."""
    from agent import auxiliary_client as aux

    monkeypatch.setattr(aux, "_client_cache", {})
    monkeypatch.setattr(va, "_resolve_credentials_path", lambda _p=None: None)
    monkeypatch.setattr(va, "_adc_refused_in_multiplex", lambda: False)
    monkeypatch.setattr(va, "_creds_cache", {("__adc__",): (_fake_creds("ya29.aux-1", seconds_left=3600), "my-proj")})

    built_tokens = iter(["ya29.aux-1", "ya29.aux-2"])
    build_calls = []

    def fake_resolve(provider, model, async_mode, **kwargs):
        tok = next(built_tokens)
        build_calls.append(tok)
        client = SimpleNamespace(
            api_key=tok,
            base_url=VERTEX_GLOBAL,
            _hermes_aux_effective_provider="vertex",
            close=lambda: None,
        )
        return client, model or "google/gemini-3-flash-preview"

    monkeypatch.setattr(aux, "resolve_provider_client", fake_resolve)

    # First call builds & caches client with ya29.aux-1.
    c1, _ = aux._get_cached_client("vertex", model="google/gemini-3-flash-preview")
    assert c1.api_key == "ya29.aux-1"
    assert build_calls == ["ya29.aux-1"]

    # Second call while token is still fresh hits cache (no rebuild).
    c1_again, _ = aux._get_cached_client("vertex", model="google/gemini-3-flash-preview")
    assert c1_again is c1
    assert build_calls == ["ya29.aux-1"]

    # Token enters expiry window -> cached aux Vertex client MUST be evicted and rebuilt fresh!
    monkeypatch.setattr(va, "_creds_cache", {("__adc__",): (_fake_creds("ya29.aux-1", seconds_left=60), "my-proj")})
    c2, _ = aux._get_cached_client("vertex", model="google/gemini-3-flash-preview")
    assert c2 is not c1
    assert c2.api_key == "ya29.aux-2"
    assert build_calls == ["ya29.aux-1", "ya29.aux-2"]


# --------------------------------------------------------------------------- Sign-off regression tests (Blockers 1 & 2)


def test_explicit_vertex_string_key_never_classified_managed_or_replaced_by_adc(tmp_path, monkeypatch):
    """An arbitrary explicit string key on an official Vertex URL (even with matching project/region
    and owns_credentials=False) MUST NOT be auto-classified as _vertex_managed_oauth=True and MUST
    NEVER be replaced by the profile's ADC/SA bearer."""
    from run_agent import AIAgent

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(va, "_resolve_credentials_path", lambda _p=None: None)
    monkeypatch.setattr(va, "_adc_refused_in_multiplex", lambda: False)
    monkeypatch.setattr(va, "_creds_cache", {("__adc__",): (_fake_creds("ya29.profile-adc", seconds_left=3600), "my-proj")})
    refresh_calls = []
    monkeypatch.setattr(va, "get_vertex_config", lambda **_kw: refresh_calls.append(1) or (tag_credential_str("ya29.profile-adc", VERTEX_OAUTH), VERTEX_GLOBAL))

    explicit_agent = AIAgent(
        model="google/gemini-4-neon",
        provider="vertex",
        base_url=VERTEX_GLOBAL,
        api_key="ya29.explicit-caller-bearer",
        api_mode="chat_completions",
        quiet_mode=True,
        skip_memory=True,
        skip_context_files=True,
        enabled_toolsets=[],
    )
    assert explicit_agent._vertex_managed_oauth is False
    assert explicit_agent._vertex_owns_credentials() is True
    assert explicit_agent._ensure_fresh_vertex_credentials() is False
    assert explicit_agent._try_refresh_vertex_client_credentials(force_refresh=True) is False
    assert explicit_agent.api_key == "ya29.explicit-caller-bearer"
    assert refresh_calls == []

    # Meanwhile, a normal Vertex runtime-resolved credential (tagged VERTEX_OAUTH) IS managed.
    managed_agent = AIAgent(
        model="google/gemini-4-neon",
        provider="vertex",
        base_url=VERTEX_GLOBAL,
        api_key=tag_credential_str("ya29.managed-initial", VERTEX_OAUTH),
        api_mode="chat_completions",
        quiet_mode=True,
        skip_memory=True,
        skip_context_files=True,
        enabled_toolsets=[],
    )
    assert managed_agent._vertex_managed_oauth is True
    assert managed_agent._vertex_owns_credentials() is False


def test_api_server_propagates_owns_credentials_for_overrides_and_routes():
    """api_server._apply_runtime_agent_overrides and _select_agent_runtime preserve owns_credentials
    and stamp owns_credentials=True when a route sets an explicit api_key."""
    from gateway.platforms.api_server import APIServerAdapter, _apply_runtime_agent_overrides

    # 1. _apply_runtime_agent_overrides propagates owns_credentials=True and clears on False.
    rt: dict = {"provider": "vertex", "base_url": VERTEX_GLOBAL, "api_key": "k"}
    _apply_runtime_agent_overrides(rt, {"owns_credentials": True, "api_key": "explicit-key"})
    assert rt["owns_credentials"] is True
    assert rt["api_key"] == "explicit-key"
    _apply_runtime_agent_overrides(rt, {"owns_credentials": False})
    assert "owns_credentials" not in rt

    # 2. _select_agent_runtime stamps owns_credentials=True when route_cfg carries an explicit api_key.
    adapter = object.__new__(APIServerAdapter)
    adapter._session_model_override_for = lambda _key: None
    adapter._apply_provider_runtime = lambda *_a, **_k: False
    adapter._recover_or_record_model = lambda model, *_a, **_k: model
    rt2: dict = {"provider": "vertex", "base_url": VERTEX_GLOBAL}
    adapter._select_agent_runtime(
        rt2,
        "google/gemini-4-neon",
        requested_model=None,
        requested_provider=None,
        route={"model": "google/gemini-4-neon", "provider": "vertex", "api_key": "route-secret", "base_url": VERTEX_GLOBAL},
        session_model=None,
        confirmed_runtime_lock=False,
        gateway_session_key="s-route",
        session_id="s-route",
    )
    assert rt2["api_key"] == "route-secret"
    assert rt2["base_url"] == VERTEX_GLOBAL
    assert rt2.get("owns_credentials") is True


def test_two_unrelated_opaque_vertex_bearers_have_distinct_owners_and_refuse_adoption(monkeypatch):
    """Untagged opaque Vertex string bearers fall back to full-bearer hashing (distinct signatures)
    and refuse in-place adoption even when the profile's SA/ADC is readable."""
    from gateway.run_agent_cache import _managed_oauth_owner_identity

    monkeypatch.setattr(va, "_resolve_credentials_path", lambda _p=None: None)
    monkeypatch.setattr(va, "_adc_refused_in_multiplex", lambda: False)
    monkeypatch.setattr(va, "_creds_cache", {})

    assert _managed_oauth_owner_identity("vertex", "opaque-bearer-A", VERTEX_GLOBAL) is None
    assert _managed_oauth_owner_identity("vertex", "opaque-bearer-B", VERTEX_GLOBAL) is None

    rt_a = {"provider": "vertex", "base_url": VERTEX_GLOBAL, "api_key": "opaque-bearer-A", "api_mode": "chat_completions"}
    rt_b = {"provider": "vertex", "base_url": VERTEX_GLOBAL, "api_key": "opaque-bearer-B", "api_mode": "chat_completions"}
    assert GatewayRunner._agent_config_signature("google/gemini-4-neon", rt_a, [], "") != (
        GatewayRunner._agent_config_signature("google/gemini-4-neon", rt_b, [], "")
    )

    agent = _VertexLifecycleAgent(api_key="opaque-bearer-A")
    assert adopt_refreshed_runtime_credentials(agent, rt_b) is False
    assert agent.api_key == "opaque-bearer-A"
    assert agent.rebuilt_keys == []


@pytest.mark.parametrize(
    ("provider", "api_mode", "base_url", "jwt_old", "jwt_new"),
    [
        (
            "openai-codex",
            "codex_responses",
            "https://chatgpt.com/backend-api/codex",
            _make_jwt({"sub": "acct-alpha", "https://api.openai.com/auth": {"chatgpt_account_id": "ws-1", "chatgpt_user_id": "u-1"}, "exp": 1000}),
            _make_jwt({"sub": "acct-alpha", "https://api.openai.com/auth": {"chatgpt_account_id": "ws-1", "chatgpt_user_id": "u-1"}, "exp": 4600}),
        ),
        (
            "xai-oauth",
            "chat_completions",
            "https://cli-chat-proxy.grok.com/v1",
            _make_jwt({"sub": "xai-user-1", "team_id": "team-9", "exp": 1000}),
            _make_jwt({"sub": "xai-user-1", "team_id": "team-9", "exp": 4600}),
        ),
    ],
)
def test_codex_and_xai_same_owner_jwt_rotation_adopts_in_place_when_vertex_managed_false(
    monkeypatch, provider, api_mode, base_url, jwt_old, jwt_new
):
    """Codex/xAI same-owner JWT rotation adopts in place on a real-shaped agent where
    _vertex_managed_oauth is False (as set by agent_init for all non-Vertex providers)."""
    monkeypatch.setattr("gateway.run_turn_prepare._managed_oauth_env_host", lambda _p: "")
    agent = _VertexLifecycleAgent(api_key=jwt_old, base_url=base_url, provider=provider, api_mode=api_mode)
    agent._owns_credentials = False
    agent._vertex_managed_oauth = False  # exact attribute set by agent_init.py on non-Vertex agents
    agent._primary_runtime["client_kwargs"] = {"api_key": jwt_old, "base_url": base_url}

    rt_old = {"provider": provider, "api_mode": api_mode, "base_url": base_url, "api_key": jwt_old}
    rt_new = {"provider": provider, "api_mode": api_mode, "base_url": base_url, "api_key": jwt_new}
    assert GatewayRunner._agent_config_signature("model-x", rt_old, [], "") == (
        GatewayRunner._agent_config_signature("model-x", rt_new, [], "")
    )
    assert adopt_refreshed_runtime_credentials(agent, rt_new) is True
    assert agent.api_key == jwt_new
    assert agent._client_kwargs["api_key"] == jwt_new
    assert agent.rebuilt_keys == [jwt_new]
    assert agent._primary_runtime["api_key"] == jwt_new
    assert agent.context_compressor.api_key == jwt_new
