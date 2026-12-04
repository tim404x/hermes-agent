"""Offline: exercise both Vertex credential resolution and request-time HTTP 401 recovery."""
import json

import httpx
import openai
import pytest

from gateway.session_policy import LocalSessionPolicy, policy_scope
from gateway.session_worker_construct import route_runtime
from hermes_cli.auth import AuthError

NEON = "google/gemini-4-neon"
STUDIO = {"provider": "gemini", "model": "gemini-4-neon"}
OPENAI = {"provider": "openai-api", "model": "gpt-6.2-astra"}


def policy(tmp_path, source, config):
    return LocalSessionPolicy(source=source, platform="cli", cwd=str(tmp_path), model=NEON,
                              toolsets=(), config_json=json.dumps(config), request_json="{}", terminal_json="{}")


@pytest.mark.parametrize("source,expected", [("kanban", "openai-api"), ("cli", "gemini")])
def test_vertex_credential_failure_walks_only_permitted_routes(monkeypatch, tmp_path, source, expected):
    calls = []

    def resolve(*, requested, **kw):
        calls.append(requested)
        if requested == "vertex":
            raise AuthError("HTTP 401 Unauthorized", provider=requested)
        return {"provider": requested, "api_key": "test-key", "base_url": "https://example.test/v1"}

    monkeypatch.setattr("hermes_cli.runtime_provider.resolve_runtime_provider", resolve)
    cfg = {"model": {"provider": "vertex", "default": NEON},
           "fallback_providers": [STUDIO], "fallback_model": OPENAI}
    runtime, entry = route_runtime(policy(tmp_path, source, cfg), cfg, NEON, None)
    assert calls == ["vertex", expected]
    assert entry is not None and runtime["provider"] == entry["provider"] == expected


def test_only_studio_fallback_preserves_vertex_auth_error(monkeypatch, tmp_path):
    calls = []

    def unauthorized(*, requested, **kw):
        calls.append(requested)
        raise AuthError("HTTP 401 Unauthorized", provider=requested)

    monkeypatch.setattr("hermes_cli.runtime_provider.resolve_runtime_provider", unauthorized)
    cfg = {"model": {"provider": "vertex", "default": NEON}, "fallback_model": STUDIO}
    with pytest.raises(AuthError, match="401"):
        route_runtime(policy(tmp_path, "kanban", cfg), cfg, NEON, None)
    assert calls == ["vertex"]


@pytest.mark.parametrize("has_openai", [True, False])
def test_request_time_vertex_401_never_attempts_studio(monkeypatch, tmp_path, has_openai):
    from run_agent import AIAgent
    from agent.error_classifier import classify_api_error
    from agent.turn_recovery import TurnRetryState, route_classified_error
    from agent import route_binding

    calls = []
    bind = route_binding.resolve_route_entry_client

    def checked(entry, provider, model):
        calls.append(provider)
        assert provider == "openai-api"
        return bind(entry, provider, model)

    def no_network(*args, **kwargs):
        pytest.fail("the 401 simulation must not make a network request")

    monkeypatch.setattr(route_binding, "resolve_route_entry_client", checked)
    monkeypatch.setattr(httpx.Client, "send", no_network)
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    monkeypatch.setenv("GEMINI_API_KEY", "test-google-key")
    cfg = {"model": {"provider": "vertex", "default": NEON}}
    chain = [STUDIO, OPENAI] if has_openai else [STUDIO]
    with policy_scope(policy(tmp_path, "kanban", cfg), home=str(tmp_path)):
        agent = AIAgent(model=NEON, provider="vertex", api_key="test-vertex-token", platform="kanban",
                        base_url="https://us-central1-aiplatform.googleapis.com/v1", quiet_mode=True,
                        skip_memory=True, skip_context_files=True, load_soul_identity=False, fallback_model=chain)
        assert agent._fallback_chain == ([OPENAI] if has_openai else [])
        agent._fallback_chain = chain  # a profile refresh reintroduced an old entry
        err = openai.AuthenticationError("401 Unauthorized", response=httpx.Response(
            401, request=httpx.Request("POST", agent.base_url)), body=None)
        classified = classify_api_error(err)
        assert classified.is_auth and classified.should_fallback
        route_classified_error(agent, err, classified, TurnRetryState(), error_msg=str(err), error_context={},
                               recovered_with_pool=False, base_url=agent.base_url, model=agent.model, messages=[],
                               api_messages=[], system_message="", active_system_prompt="", conversation_history=[],
                               retry_count=0, max_retries=3, compression_attempts=0, max_compression_attempts=1,
                               api_call_count=1, effective_task_id="test-401")
    assert calls == (["openai-api"] if has_openai else [])
    assert agent.provider == ("openai-api" if has_openai else "vertex")


def test_auto_discovery_skips_only_the_studio_route(tmp_path, monkeypatch):
    from hermes_cli.auth import _env_key_auto_detected

    keys = {"GEMINI_API_KEY": "test-studio-key", "ANTHROPIC_API_KEY": "test-anthropic-key"}
    with policy_scope(policy(tmp_path, "kanban", {}), home=str(tmp_path)):
        assert _env_key_auto_detected(lambda k: keys.get(k, ""), None) == "anthropic"
    assert _env_key_auto_detected(lambda k: keys.get(k, ""), None) == "gemini"
