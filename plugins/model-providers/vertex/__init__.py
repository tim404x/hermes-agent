"""Google Vertex AI provider profile: Gemini via Google Cloud's OpenAI-compatible endpoint.

Auth is OAuth2 (service-account JSON or ADC), not a static key: ``agent/vertex_adapter.py``
mints ``(token, base_url)`` and the token is passed as ``api_key``. ``auth_type="vertex"``
keeps it out of the api_key provider path so a credentials-file path is never mistaken for a key.
"""

from typing import Any

from providers import register_provider
from providers.base import ProviderProfile


class VertexProfile(ProviderProfile):
    """Vertex AI — reuse Gemini's thinking_config translation for extra_body."""

    def build_extra_body(self, *, session_id: str | None = None, **context: Any) -> dict[str, Any]:
        """Emit ``extra_body.google.thinking_config`` and (on streaming Gemini 3+ calls)
        ``extra_body.google.stream_function_call_arguments`` on Vertex OpenAI-compat."""
        from agent.gemini_model_family import (
            build_gemini_thinking_config,
            snake_case_gemini_thinking_config,
            vertex_supports_stream_function_call_arguments,
        )
        from agent.reasoning_effort import gemini_top_thinking_level

        model = context.get("model") or ""
        raw = build_gemini_thinking_config(model, context.get("reasoning_config"))
        raw = gemini_top_thinking_level(model, context.get("reasoning_config"), raw) if raw else raw
        thinking_config = snake_case_gemini_thinking_config(raw) if raw else None
        google_extra: dict[str, Any] = {}
        if thinking_config:
            google_extra["thinking_config"] = thinking_config
        # Vertex unary (stream=False) rejects stream_function_call_arguments with HTTP 400
        # ("streaming function call is not supported in unary API"); emit only on streaming calls.
        if context.get("stream") is True and vertex_supports_stream_function_call_arguments(model):
            google_extra["stream_function_call_arguments"] = True
        return {"extra_body": {"google": google_extra}} if google_extra else {}


vertex = VertexProfile(
    name="vertex", aliases=("google-vertex", "vertex-ai", "gcp-vertex", "vertexai"), api_mode="chat_completions",
    env_vars=(),  # OAuth2 via service account / ADC — not a static key env var
    base_url="https://aiplatform.googleapis.com",  # real base_url computed at runtime
    auth_type="vertex", default_aux_model="google/gemini-3.6-flash",
    models_dev_id="google-vertex",
    supports_model_listing=False,  # no /models route on the OpenAI-compat endpoint; setup ships a curated list
)

register_provider(vertex)
