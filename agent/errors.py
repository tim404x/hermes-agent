class EmptyStreamError(RuntimeError):
    """Raised when a provider closes a stream without yielding a response."""


class RedirectRefusedError(Exception):
    """The endpoint redirected the request to another origin and the client refused to follow. Deterministic for the
    configured endpoint: every resend meets the same redirect, so it is not a transport failure to retry."""


class StaleStreamError(TimeoutError):
    """Raised when a streaming provider goes silent past the stale-stream threshold."""

    def __init__(
        self,
        message: str,
        *,
        elapsed: float = 0.0,
        threshold: float = 0.0,
        stale_attempts: int = 0,
        partial_tool_in_flight: bool = False,
    ) -> None:
        super().__init__(message)
        self.elapsed = elapsed
        self.threshold = threshold
        self.stale_attempts = stale_attempts
        self.partial_tool_in_flight = partial_tool_in_flight


class StaleAttemptBudget:
    """Single logical stale-attempt budget spanning inner stream retries and outer API retries.

    Prevents multiplicative inner x outer stale-stream replays (e.g. 3 inner x 2 outer = 6x 240s)
    on one route: once ``attempts >= max_attempts`` or ``partial_tool_stalled`` is set, both the
    inner stream loop and outer retry loop stop retrying and fail over immediately.
    """

    def __init__(self, max_attempts: int = 2) -> None:
        self.max_attempts: int = max(1, int(max_attempts))
        self.attempts: int = 0
        self.partial_tool_stalled: bool = False

    def record_stale_attempt(self) -> int:
        self.attempts += 1
        return self.attempts

    def mark_partial_tool_stalled(self) -> None:
        self.partial_tool_stalled = True

    @property
    def exhausted(self) -> bool:
        return self.attempts >= self.max_attempts or self.partial_tool_stalled


class MoAPresetNotFoundError(ValueError):
    """Raised when a persisted MoA preset no longer exists in config."""


class InvalidProviderResponseError(RuntimeError):
    """An HTTP-200 answer with no usable ``choices[0].message``: the route cannot answer this request.
    The provider's own ``error`` object, when the body carried one, rides ``provider_error``."""
