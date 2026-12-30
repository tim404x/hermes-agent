"""A viewer of a Slack thread must never join its native delivery or transcript."""
from __future__ import annotations

import asyncio

import pytest

from gateway.platforms.event import MessageEvent

from tests.waiting import async_wait_until


async def _slack_gateway(monkeypatch):
    from gateway.config import GatewayConfig, Platform, PlatformConfig
    from gateway.platforms.base import SendResult
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from gateway.session_context import bound_session_env
    from gateway.session_results import execution_result
    from plugins.platforms.slack.adapter import SlackAdapter

    monkeypatch.setenv("SLACK_ALLOWED_USERS", "U_TEAMMATE,U_OWNER")
    runner = GatewayRunner(GatewayConfig())
    adapter = SlackAdapter(PlatformConfig(enabled=True, token="xoxb-fixture", typing_indicator=False))
    sent: list[dict] = []

    async def fake_send(chat_id, content, reply_to=None, metadata=None, **kwargs):
        sent.append({"chat_id": chat_id, "content": content, "reply_to": reply_to, "metadata": metadata})
        return SendResult(success=True, message_id=f"slack-{len(sent)}")

    monkeypatch.setattr(adapter, "send", fake_send)
    monkeypatch.setattr(adapter, "_send_with_retry", fake_send)
    runner.adapters = {Platform.SLACK: adapter}
    monkeypatch.setattr(runner, "_read_user_config", lambda: {"approvals": {"destructive_slash_confirm": False}})
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="owner")
    runner._wire_adapter_handlers(adapter)

    observed_turns: list[dict] = []

    async def fake_prepare_turn(event, source, session_entry, session_key, *args, **kwargs):
        from gateway.session import build_session_context
        context = build_session_context(source, runner.config, session_entry, event)
        tokens = runner._set_session_env(context)
        try:
            history = await runner.async_session_store.load_transcript(session_entry.session_id)
            prefixed = runner._prefix_inbound_sender_context(event, source, event.text or "")
            delivery_adapter = runner._delivery_adapter_for(source)
            if source.platform == Platform.LOCAL:
                await delivery_adapter.send_typing(source.chat_id)
                await delivery_adapter.send(source.chat_id, "private progress")
            reply = f"reply:{event.text}"
            ts = 1700000000.0 + len(observed_turns)
            user_row = {"role": "user", "content": event.text, "timestamp": ts}
            asst_row = {"role": "assistant", "content": reply, "timestamp": ts + 0.1}
            await runner.async_session_store.append_to_transcript(session_entry.session_id, user_row)
            await runner.async_session_store.append_to_transcript(session_entry.session_id, asst_row)
            observed_turns.append({
                "prefixed": prefixed,
                "history_contents": [m.get("content") for m in history],
                "platform": bound_session_env("HERMES_SESSION_PLATFORM"),
                "actor_id": bound_session_env("HERMES_SESSION_ACTOR_ID"),
                "session_key": bound_session_env("HERMES_SESSION_KEY"),
                "reference": getattr(event, "_private_slack_reference", None),
                "delivery_adapter_platform": getattr(delivery_adapter, "platform", None),
            })
            execution_result.get()["result"] = {"final_response": reply, "messages": []}
            return reply, tokens
        except Exception:
            runner._clear_session_env(tokens)
            raise

    monkeypatch.setattr(runner, "_hmwa_prepare_turn", fake_prepare_turn)

    teammate_source = adapter.build_source(
        chat_id="C_GROUP_DM",
        chat_type="dm",  # Slack mpims carry chat_type='dm' with shared_session=True
        user_id="U_TEAMMATE",
        user_name="Teammate",
        thread_id="1700000000.000001",
    )
    teammate_source.shared_session = True
    teammate_source.scope_id = "T_WORKSPACE"
    return runner, adapter, authority, teammate_source, sent, observed_turns


async def _submit_and_settle(authority, conn, ref, request_id):
    conn.transport.client_identity = {"kind": request_id, "name": "app", "version": "1.0"}
    receipt = await conn.submit(ref, {"submission_id": request_id, "text": "private-" + request_id})

    def settled():
        rows = [
            row for row in authority.persistence.admissions.list(session_id=ref.session_id, pending_only=False)
            if row.admission_id == receipt["admission_id"] and row.status == "terminal"
        ]
        return rows and rows[0]

    row = await async_wait_until(settled, timeout=10, what=f"admission {request_id}")
    task = authority.sessions[ref.session_id].task
    if task is not None:
        await asyncio.wait_for(task, 10)
    return row


def viewer(authority, operator=True):
    from gateway.session_controls import AuthorityConnection
    from tests.gateway.test_local_desktop_identity import _Transport
    identity = {"provider": "session-token", "user_id": "owner"}
    return AuthorityConnection(authority, _Transport(identity), identity, operator=operator)


@pytest.mark.usefixtures("authority_cwd_in_tmp")
@pytest.mark.asyncio
async def test_mobile_desktop_and_native_slack_have_disjoint_routes(monkeypatch):
    from gateway.config import Platform
    from gateway.owner_identity import host_owner_subject
    from gateway.session_contract import SessionRef, Submission
    from gateway.session_busy_controls import correct
    from persistence.core.errors import AuthorityRefusal

    runner, adapter, authority, source, sent, observed = await _slack_gateway(monkeypatch)
    await adapter.handle_message(MessageEvent(text="native", source=source, message_id="m1"))
    await async_wait_until(lambda: len(sent) == 1, timeout=10)
    parent = authority.register(source)
    mobile = viewer(authority)
    from dataclasses import replace
    other = viewer(authority)
    other.actor = replace(other.actor, subject="another-user")
    assert (await other.resume(parent, {}))["session_id"] == parent.session_id
    opened = await mobile.resume(parent, {})
    private = SessionRef(parent.profile_id, opened["session_id"])
    assert private != parent
    from gateway.session_ingress import _execute_claimed
    legacy = {"admission_id": "legacy", "request_id": "legacy", "principal_id": mobile.actor.subject,
              "payload": {"text": "private-old", "local_operator_v1": {"profile_id": parent.profile_id,
                  "session_id": parent.session_id, "principal_id": mobile.actor.subject}}}
    await _execute_claimed(authority, parent, legacy)
    assert authority.pending_results.pop("legacy")["result"]["failed"]
    assert "legacy" not in authority.pending_deliveries and len(observed) == len(sent) == 1
    assert authority.sessions[private.session_id].source.platform == Platform.LOCAL
    assert authority.sessions[parent.session_id].source.platform == Platform.SLACK
    assert mobile.actor.subject == host_owner_subject()
    with pytest.raises(AuthorityRefusal, match="permission_denied"):
        await other.resume(private, {})
    for client in (mobile, viewer(authority, operator=False)):
        with pytest.raises(AuthorityRefusal, match="permission_denied"):
            await authority.submit(client.actor, Submission("stale", parent, {"text": "private", "client": {"kind": "mobile", "name": "app", "version": "1.0"}}, "queue"))
        for verb in ("steer", "redirect"):
            result = await correct(client, parent, {"text": "private", "execution_generation": 0}, verb=verb)
            assert result["delivered"] is False
    with pytest.raises(AuthorityRefusal, match="permission_denied"):
        await authority.submit(viewer(authority, False).actor, Submission("forged", private, {"text": "not operator"}, "queue"))
    for kind in ("mobile", "desktop"):
        conn = viewer(authority)
        assert (await conn.resume(parent, {}))["session_id"] == private.session_id
        row = await _submit_and_settle(authority, conn, private, kind)
        assert row.outcome == "completed"
        turn = observed[-1]
        assert turn["platform"] == "local" and turn["actor_id"] == conn.actor.subject
        assert turn["delivery_adapter_platform"] == Platform.LOCAL
        assert turn["reference"] == (source.chat_id, source.thread_id)
        assert "U_TEAMMATE" not in turn["prefixed"] and "Teammate" not in turn["prefixed"]
        assert turn["session_key"] != observed[0]["session_key"]
        assert len(sent) == 1
    assert "private-mobile" in observed[-1]["history_contents"]
    await adapter.handle_message(MessageEvent(text="again", source=source, message_id="m2"))
    await async_wait_until(lambda: len(sent) == 2, timeout=10)
    assert [x["content"] for x in sent] == ["reply:native", "reply:again"]
    assert observed[-1]["actor_id"] == "U_TEAMMATE" and observed[-1]["reference"] is None
    assert observed[-1]["history_contents"] == ["native", "reply:native"]
    assert not any("private-" in str(m) for m in await runner.async_session_store.load_transcript(parent.session_id))