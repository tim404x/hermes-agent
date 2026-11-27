"""Gateway response filtering helpers.

These decide whether a completed agent turn should be delivered to the chat,
not what should be persisted in conversation history. The silence-marker rule
itself (marker recognition, the machinery turn kinds) lives in
:mod:`session_rules.silence`, shared with storage and the history projections.
"""

from __future__ import annotations

from typing import Any, Optional

from agent.i18n import t
from agent.turn_explainers import TurnExplainersMixin
from session_rules.display_kinds import (
    INTERNAL_NOTIFICATION_DISPLAY_KIND,
    MACHINERY_DISPLAY_KINDS,
    NOTICE_PRESENTATION,
    NOTICE_PRODUCERS,
    PRESENTATION_KEY,
    PRODUCER_NOTICE_DISPLAY_KINDS,
    USER_PRESENTATION,
    identity_producer,
)
from session_rules.silence import (
    LIVE_GATEWAY_SILENT_MARKERS,
    SilenceMarkerStreamHold,
    ends_with_partial_silence_marker,
    is_autonomous_silence_response,
    is_intentional_silence_response,
    is_machinery_display_kind,
    is_partial_silence_marker,
    strip_trailing_silence_marker,
)

__all__ = [
    "INTERNAL_NOTIFICATION_DISPLAY_KIND", "LIVE_GATEWAY_SILENT_MARKERS", "MACHINERY_DISPLAY_KINDS",
    "NOTIFICATION_NO_REPLY_EXIT", "PRODUCER_CARD_KINDS", "PRODUCER_NOTICE_DISPLAY_KINDS", "SilenceMarkerStreamHold",
    "display_kind_for_event", "display_metadata_for_event", "ends_with_partial_silence_marker",
    "is_autonomous_silence_response", "is_intentional_silence_agent_result", "is_intentional_silence_response",
    "is_machinery_display_kind", "is_partial_silence_marker", "is_suppressed_machinery_empty_result",
    "persisted_user_metadata_for_event",
    "reply_expected_metadata", "silence_allowed", "storage_failure_reply", "strip_trailing_silence_marker",
]
# Loop exit the agent stamps when a machinery turn ends with the model adding nothing
# (agent/turn_empty_response.py NOTIFICATION_NO_REPLY_EXIT mirrors this; agent/ cannot import gateway/).
NOTIFICATION_NO_REPLY_EXIT = "notification_no_reply"
# What a gateway producer's card may name (a liveness tick names internal_notification for its CLI
# receipt). Closed, and kept apart from MACHINERY_DISPLAY_KINDS so a kind added there never becomes
# nameable; never a client-chosen presentation such as ``hidden``.
PRODUCER_CARD_KINDS = frozenset({INTERNAL_NOTIFICATION_DISPLAY_KIND, *PRODUCER_NOTICE_DISPLAY_KINDS, "plugin_card"})


def storage_failure_reply(result: dict, reason: str, error: str) -> str:
    """Chat copy for a turn whose session storage failed. Once a tool may have run (the agent's structured
    ``tools_may_have_run``, never parsed from ``error``) the copy asks the user to check before repeating
    anything instead of the plain resend advice."""
    if result.get("tools_may_have_run") is True:
        return TurnExplainersMixin._format_turn_completion_explanation(
            "session_persistence_failed", reason.partition(":")[2] or None, tools_may_have_run=True)
    if reason.endswith(":disk") or "disk" in error:
        return t("gateway.errors.session_storage_unavailable_disk")
    return t("gateway.errors.session_storage_unavailable")


def is_intentional_silence_agent_result(agent_result: dict | None, response: Any) -> bool:
    """Silence markers suppress delivery only for successful agent turns.

    The loop's quiet exit on a runtime-notification turn (``notification_no_reply``:
    the model was handed a completion/delegation notice and added nothing) counts as
    intentional silence too, and only ever with no text to deliver;
    ``silence_allowed`` still gates it by turn kind at the delivery seam, so a human
    turn that somehow carried the reason gets a visible fallback instead of a drop.
    """
    if not (isinstance(agent_result, dict) and not agent_result.get("failed")):
        return False
    if is_intentional_silence_response(response):
        return True
    return agent_result.get("turn_exit_reason") == NOTIFICATION_NO_REPLY_EXIT and not (
        isinstance(response, str) and response.strip()
    )


def is_suppressed_machinery_empty_result(
    agent_result: dict | None,
    display_kind: str | None,
    reply_expected: bool | None = False,
) -> bool:
    """True when an unaddressed machinery wake exhausted empty replies without a delivered user steer.

    Suppresses chat-facing 'No reply / Send continue' banners while preserving real errors
    (failed=True), human turns, addressed wakes, and turns where a user steer was already
    delivered into the conversation.
    """
    if not isinstance(agent_result, dict) or agent_result.get("failed") or agent_result.get("interrupted"):
        return False
    if not is_machinery_display_kind(display_kind) or reply_expected:
        return False
    if agent_result.get("steer_delivered"):
        return False
    if agent_result.get("user_intervened") and not (
        agent_result.get("pending_steer") or agent_result.get("has_pending_steer")
    ):
        return False
    return agent_result.get("turn_exit_reason") == "empty_response_exhausted"


def display_kind_for_event(event: Any) -> str | None:
    """The persisted user-row kind for a gateway turn: only self-injected events are machinery.

    A scheduled heartbeat prompt is self-injected too (``_heartbeat_session_id`` is stamped only
    by the gateway poller, never inferred from inbound text), but it deliberately stays
    non-internal so authorization and the emergency stop still apply to it.
    """
    from gateway.session_display import admission_display
    if kind := admission_display(event).get("kind"):
        # A canonical admission committed hidden (Desktop widget intent): never a user bubble.
        return kind
    if getattr(event, "internal", False) and _producer_card(event):
        return event.metadata["display_kind"]
    if getattr(event, "internal", False) or getattr(event, "_heartbeat_session_id", None):
        return INTERNAL_NOTIFICATION_DISPLAY_KIND
    return None


def _producer_card(event: Any) -> dict:
    metadata = getattr(event, "metadata", None) or {}
    text = metadata.get("display_text")
    if (getattr(event, "internal", False) and metadata.get("display_kind") in PRODUCER_NOTICE_DISPLAY_KINDS
            and isinstance(text, str) and text.strip()):
        return {"display_text": text}
    return {}


def _presentation(event: Any) -> dict:
    """The presentation of a generic ``internal_notification`` row: ``notice`` only when its producer
    declared a background result, through what survives the admission rebuild: the turn origin it
    named (``TURN_ORIGINS``), its admission identity (``NOTICE_PRODUCERS``), or a Bot Chat delivery's
    stored ``presentation`` (cron). Every other internal event (API ingress, a peer DM, a plugin's
    message, a goal, a webhook) runs a person's words: ``user``, so a missed producer never hides them."""
    if display_kind_for_event(event) != INTERNAL_NOTIFICATION_DISPLAY_KIND:
        return {}
    declared = (getattr(event, "metadata", None) or {}).get(PRESENTATION_KEY)
    turn_origin = getattr(event, "turn_origin", None)
    origin = turn_origin() if callable(turn_origin) else None
    if declared is None and ((isinstance(origin, str) and origin)
                             or identity_producer(getattr(event, "message_id", None)) in NOTICE_PRODUCERS):
        declared = NOTICE_PRESENTATION
    return {PRESENTATION_KEY: NOTICE_PRESENTATION if declared == NOTICE_PRESENTATION else USER_PRESENTATION}


def display_metadata_for_event(event: Any) -> dict:
    """``{"display_text": ...}`` for an internal event whose producer named an async-result card, plus the
    ``title_preview`` (titler-only) a canonical admission committed for this exact event."""
    from gateway.session_display import admission_display
    display = admission_display(event)
    preview = display.get("title_preview")
    return {**_producer_card(event), **_presentation(event), **({"title_preview": preview} if preview else {}),
            **({"reply_to": display["reply_to"]} if display.get("reply_to") else {})}


def persisted_user_metadata_for_event(event: Any) -> dict:
    """The user row's display metadata: ``display_metadata_for_event`` plus the canonical admission's
    ``submission_id``, which lets a client match a send whose ack it never received to its stored row."""
    from gateway.session_display import admission_submission
    return {**display_metadata_for_event(event), **admission_submission(event)}


def silence_allowed(
    display_kind: Any, reply_expected: Optional[bool] = None, *,
    allow_silence: Optional[bool] = None, agent_result: Optional[dict] = None,
) -> bool:
    """Keep existing exemptions; room opt-in additionally requires a healthy completed result.

    Marker recognition stays with the caller. Extra health restrictions apply only to the new
    room permission, preserving the established internal/unaddressed semantics.
    """
    if is_machinery_display_kind(display_kind) or reply_expected is False:
        return True
    return (allow_silence is True and isinstance(agent_result, dict)
            and not any(agent_result.get(k) for k in ("failed", "partial", "interrupted", "error"))
            and agent_result.get("completed") is not False)


def reply_expected_metadata(reply_expected: Optional[bool]) -> dict:
    """The persisted user row's ``reply_expected`` key, only when the adapter knew; crash recovery
    reads it back to judge a silence marker as the live turn did."""
    return {} if reply_expected is None else {"reply_expected": reply_expected}
