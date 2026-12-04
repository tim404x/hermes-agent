"""Kanban routing policy. Match provider identities, never model or delegation option names."""
from contextlib import contextmanager
from contextvars import ContextVar


# Built-in aliases from the Google API-key provider; no plugin or credential I/O at admission.
_AI_STUDIO = frozenset({"gemini", "google", "google-gemini", "google-ai-studio"})
REFUSAL = "Google AI Studio is blocked for Kanban; select Vertex or another provider."
_runtime_guard = ContextVar("kanban_provider_guard", default=False)


def is_ai_studio_provider(provider):
    return isinstance(provider, str) and provider.strip().casefold() in _AI_STUDIO


@contextmanager
def guard_runtime(policy):
    """Bind the billing boundary to this turn only (the gateway serves other turns concurrently)."""
    if getattr(policy, "source", None) != "kanban":
        yield
        return
    token = _runtime_guard.set(True)
    try:
        yield
    finally:
        _runtime_guard.reset(token)


def denied_at_runtime(provider):
    return _runtime_guard.get() and is_ai_studio_provider(provider)
