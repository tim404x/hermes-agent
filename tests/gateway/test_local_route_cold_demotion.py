"""End-to-end and unit contracts for hot/cold local gateway route tiering (#140642).

Verifies every invariant of `SessionColdRoutesMixin` + persistence hot/cold scopes:
- Eligibility & exclusions (source allowlist, ended age, active turn/process/authority/lease/
  admission/viewer-close/automation exclusions, config toggle).
- Lossless restart & first-touch promotion with full mutable field parity (`yolo`,
  `model_override`, `prompt_pin`, `metadata`, `transport_profile`, `display_name`, counters).
- Read-only queries (`lookup_by_session_key`, `peek_session_id`, `get_model_override`,
  `get_session_metadata`, `get_prompt_pin`, `resolve_session_id_for_key`) do not promote.
- Cross-profile secondary ownership, `_owner_key_for_session_id`, `rekey_profile`,
  `purge_profile`, secondary retirement without launch fence, and `restore_completion_route`.
- Fail-closed `AuthorityRefusal` on retired / refused / corrupt / orphaned / unavailable DB
  and `force_new=True` against receipt-bound local routes.
- Concurrency & race defenses: hot->cold race during `get_or_create_session`, CAS abort on
  concurrent mutation, stale `sessions.json` mirror non-resurrection, in-flight full-save vs
  demotion/promotion transition guards.
- `prune_old_entries` receipt safety (#140642), `routing_entry_for_session` cold exclusion,
  `remove_by_session_id` & `release_route` on cold routes, and housekeeping backlog draining.
"""

from __future__ import annotations

import json
import sqlite3
import time
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from gateway.config import GatewayConfig, Platform, load_gateway_config
from gateway.session import AsyncSessionStore, SessionEntry, SessionSource, SessionStore
from gateway.session_lifecycle import _now
from persistence import SessionId
from persistence.authority.bindings import NewSessionBinding, local_session_id
from persistence.core.errors import AuthorityRefusal
from persistence.gateway.routing import cold_routing_scope
from persistence_assembly import close_stores_under
from tests.fixtures.storage_holder import policy_key, raw_holder
from tests.gateway.fixtures.storage_handles import storage_handle

_SAMPLE_PIN = {
    "version": 1,
    "context_key": "ctx-1",
    "context_prompt": "pinned-prompt-bytes",
    "redact_pii": False,
    "channel_prompt": None,
    "parent_chat_id": None,
}


def _ago(seconds: float) -> datetime:
    return _now() - timedelta(seconds=seconds)


def _ensure_epoch(db) -> int:
    epoch = getattr(db, "_test_authority_epoch", None)
    if epoch is None:
        epoch = db.runtime.begin_epoch(instance_id="test-cold-demote")
        db._test_authority_epoch = epoch
    return epoch


def _seed_local_automation_route(
    store: SessionStore,
    db,
    *,
    owner_sid: str,
    source_kind: str = "cron",
    profile: str | None = None,
    ended_ago_s: float | None = 172800.0,
    end_reason: str = "cron_complete",
    profile_id: str | None = None,
    yolo: bool | None = None,
    model_override: dict | None = None,
    prompt_pin: dict | None = None,
    metadata: dict | None = None,
    transport_profile: str | None = None,
    display_name: str | None = None,
    last_prompt_tokens: int = 0,
    suspended: bool = False,
    resume_pending: bool = False,
    active_turn_token: str | None = None,
) -> tuple[str, SessionSource, SessionEntry, int]:
    """Create a real local session row, creation receipt, scope='' binding and hot route."""
    epoch = _ensure_epoch(db)
    pid = profile_id or "default"
    req_id = f"req:{owner_sid}"
    derived_sid = str(local_session_id(pid, "owner", req_id))
    origin = SessionSource(
        platform=Platform.LOCAL,
        chat_id=derived_sid,
        chat_name=display_name or f"{source_kind}-{owner_sid}",
        chat_type="dm",
        user_id="owner",
        profile=profile,
    )
    route = store._generate_session_key(origin)
    ts = _ago(ended_ago_s if ended_ago_s is not None else 60.0)
    entry = SessionEntry(
        session_key=route,
        session_id=derived_sid,
        created_at=ts,
        updated_at=ts,
        origin=origin,
        display_name=display_name or origin.chat_name,
        platform=Platform.LOCAL,
        chat_type="dm",
        yolo=yolo,
        model_override=dict(model_override) if model_override else None,
        prompt_pin=dict(prompt_pin) if prompt_pin else None,
        metadata=dict(metadata) if metadata else {},
        transport_profile=transport_profile,
        last_prompt_tokens=last_prompt_tokens,
        suspended=suspended,
        resume_pending=resume_pending,
        active_turn_token=active_turn_token,
    )
    entry_dict = entry.to_dict()
    binding = NewSessionBinding(
        profile_id=pid,
        principal_id="owner",
        request_id=req_id,
        session_id=SessionId(derived_sid),
        route=route,
        entry=entry_dict,
        policy={
            "version": 1,
            "source": source_kind,
            "cwd": "/tmp",
            "model": "test-model",
            "toolsets": [],
            "request_json": json.dumps({"source": source_kind, "id": owner_sid}),
        },
        created_source=source_kind,
    )
    db.bindings.reserve(epoch=epoch, binding=binding, owner=None)
    if ended_ago_s is not None:
        db.sessions.end(derived_sid, end_reason)
        raw_holder(db)._write_sql(
            "UPDATE sessions SET ended_at=? WHERE id=?",
            (time.time() - ended_ago_s, derived_sid),
        )
    with store._lock:
        store._ensure_loaded_locked()
        store._entries[route] = entry
        store._bump_route_epoch_locked(route)
    store._save_entries()
    return route, origin, entry, epoch


def _make_store(
    tmp_path: Path,
    monkeypatch,
    *,
    config: GatewayConfig | None = None,
    has_active_processes_fn=None,
    is_route_pinned_fn=None,
) -> tuple[SessionStore, Path]:
    home = tmp_path / ".hermes"
    home.mkdir(mode=0o700, exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    cfg = config or GatewayConfig()
    store = SessionStore(
        home / "sessions",
        cfg,
        has_active_processes_fn=has_active_processes_fn,
        is_route_pinned_fn=is_route_pinned_fn,
    )
    return store, home


def _cold_keys(store: SessionStore) -> dict[str, str]:
    db = store._routing_persistence
    assert db is not None
    return db.routing.load_routing_entries(routing_scope=cold_routing_scope(store._routing_scope()))


def _hot_keys(store: SessionStore) -> dict[str, str]:
    db = store._routing_persistence
    assert db is not None
    return db.routing.load_routing_entries(routing_scope=store._routing_scope())


# ── 1. Eligibility & Exclusions ───────────────────────────────────────────────────────────────────


def test_cold_demotion_eligibility_and_exclusions(tmp_path, monkeypatch):
    active_proc_keys: set[str] = set()
    pinned_owners: set[str] = set()
    store, home = _make_store(
        tmp_path,
        monkeypatch,
        has_active_processes_fn=lambda k: k in active_proc_keys,
        is_route_pinned_fn=lambda _k, sid: sid in pinned_owners,
    )
    try:
        db = store.persistence
        assert db is not None

        # Eligible automation routes: cron, oneshot, kanban (ended 2 days ago)
        r_cron, _, e_cron, _ = _seed_local_automation_route(store, db, owner_sid="loc-cron", source_kind="cron")
        r_oneshot, _, e_oneshot, _ = _seed_local_automation_route(store, db, owner_sid="loc-oneshot", source_kind="oneshot")
        r_kanban, _, e_kanban, _ = _seed_local_automation_route(store, db, owner_sid="loc-kanban", source_kind="kanban")

        # Excluded by source (interactive)
        r_cli, _, _, _ = _seed_local_automation_route(store, db, owner_sid="loc-cli", source_kind="cli")
        r_tui, _, _, _ = _seed_local_automation_route(store, db, owner_sid="loc-tui", source_kind="tui")

        # Excluded by open / recent / compression end_reason
        r_open, _, _, _ = _seed_local_automation_route(store, db, owner_sid="loc-open", ended_ago_s=None)
        r_recent, _, _, _ = _seed_local_automation_route(store, db, owner_sid="loc-recent", ended_ago_s=300.0)
        r_comp, _, _, _ = _seed_local_automation_route(
            store, db, owner_sid="loc-comp", end_reason="compression",
        )

        # Excluded by in-memory flags / callbacks
        r_turn, _, _, _ = _seed_local_automation_route(
            store, db, owner_sid="loc-turn", active_turn_token="tok-1",
        )
        r_susp, _, _, _ = _seed_local_automation_route(store, db, owner_sid="loc-susp", suspended=True)
        r_res, _, _, _ = _seed_local_automation_route(store, db, owner_sid="loc-res", resume_pending=True)
        r_proc, _, _, _ = _seed_local_automation_route(store, db, owner_sid="loc-proc")
        active_proc_keys.add(r_proc)
        r_pin, _, e_pin, _ = _seed_local_automation_route(store, db, owner_sid="loc-pin")
        pinned_owners.add(e_pin.session_id)

        # Excluded by DB guards: viewer close, active heartbeat metadata, turn lease, compression lock, admission
        r_vclose, _, e_vclose, epoch = _seed_local_automation_route(store, db, owner_sid="loc-vclose")
        r_hb, _, e_hb, _ = _seed_local_automation_route(store, db, owner_sid="loc-hb")
        r_lease, _, e_lease, _ = _seed_local_automation_route(store, db, owner_sid="loc-lease")
        r_clock, _, e_clock, _ = _seed_local_automation_route(store, db, owner_sid="loc-clock")
        r_admit, _, e_admit, _ = _seed_local_automation_route(store, db, owner_sid="loc-admit")

        db.runtime.store_viewer_close(epoch, session_id=e_vclose.session_id, record="{}")
        db.state_meta.set(f"heartbeat:{e_hb.session_id}", json.dumps({"active": True}))
        assert db.coordination.try_acquire_turn_lease(session_id=e_lease.session_id, holder="h1", ttl_seconds=300.0)
        assert db.coordination.try_acquire_compression_lock(session_id=e_clock.session_id, holder="c1", ttl_seconds=300.0)
        db.admissions.admit(
            epoch=epoch,
            principal_id="owner",
            session_id=e_admit.session_id,
            request_id="req-adm-1",
            payload={"text": "queued"},
        )

        # Non-local Telegram route is never demoted
        tg_source = SessionSource(
            platform=Platform.TELEGRAM, chat_id="tg-99", chat_type="dm", user_id="u1",
        )
        tg_entry = store.get_or_create_session(tg_source)
        with store._lock:
            store._entries[tg_entry.session_key].updated_at = _ago(172800.0)
        store._save_entries()

        # Disabled when <= 0
        assert store.demote_cold_local_routes(0) == 0

        # Snapshot receipts, sessions & scope='' rows before demotion to prove zero mutation
        holder = raw_holder(db)

        def _snapshot_protected():
            with holder._read_ctx() as conn:
                s_rows = conn.execute(
                    "SELECT id, ended_at, end_reason FROM sessions "
                    "WHERE id IN (?, ?, ?) ORDER BY id",
                    (e_cron.session_id, e_oneshot.session_id, e_kanban.session_id),
                ).fetchall()
                r_rows = conn.execute(
                    "SELECT key, value FROM state_meta WHERE key IN (?, ?, ?) ORDER BY key",
                    (
                        policy_key(e_cron.session_id),
                        policy_key(e_oneshot.session_id),
                        policy_key(e_kanban.session_id),
                    ),
                ).fetchall()
                a_rows = conn.execute(
                    "SELECT session_key, entry_json FROM gateway_routing "
                    "WHERE scope='' AND session_key IN (?, ?, ?) ORDER BY session_key",
                    (r_cron, r_oneshot, r_kanban),
                ).fetchall()
            return s_rows, r_rows, a_rows

        before_protected = _snapshot_protected()

        moved = store.demote_cold_local_routes(86400)
        assert moved == 3

        assert _snapshot_protected() == before_protected

        hot = _hot_keys(store)
        cold = _cold_keys(store)
        mirror = json.loads((home / "sessions" / "sessions.json").read_text())

        for key in (r_cron, r_oneshot, r_kanban):
            assert key not in store._entries
            assert key not in hot
            assert key not in mirror
            assert key in cold

        for key in (
            r_cli, r_tui, r_open, r_recent, r_comp, r_turn, r_susp, r_res,
            r_proc, r_pin, r_vclose, r_hb, r_lease, r_clock, r_admit, tg_entry.session_key,
        ):
            assert key in store._entries, f"{key} should stay hot"
            assert key in hot, f"{key} should stay in hot scope"
            assert key not in cold, f"{key} must not be demoted"
    finally:
        close_stores_under(home)


def test_config_roundtrip_and_yaml_bridge_for_local_route_cold_after_seconds(tmp_path, monkeypatch):
    cfg = GatewayConfig.from_dict({"local_route_cold_after_seconds": 43200})
    assert cfg.local_route_cold_after_seconds == 43200
    assert cfg.to_dict()["local_route_cold_after_seconds"] == 43200

    assert GatewayConfig.from_dict({}).local_route_cold_after_seconds == 86400
    assert GatewayConfig.from_dict({"local_route_cold_after_seconds": -5}).local_route_cold_after_seconds == 0
    assert GatewayConfig.from_dict({"local_route_cold_after_seconds": "bad"}).local_route_cold_after_seconds == 86400

    home = tmp_path / ".hermes"
    home.mkdir(mode=0o700)
    (home / "config.yaml").write_text("local_route_cold_after_seconds: 12345\n")
    monkeypatch.setenv("HERMES_HOME", str(home))
    loaded = load_gateway_config()
    assert loaded.local_route_cold_after_seconds == 12345


# ── 2. Lossless Restart, Read-Only Queries & First-Touch Promotion ───────────────────────────────


def test_lossless_restart_readonly_lookups_and_first_touch_promotion(tmp_path, monkeypatch):
    store, home = _make_store(tmp_path, monkeypatch)
    try:
        db = store.persistence
        assert db is not None

        route, origin, seeded, _ = _seed_local_automation_route(
            store,
            db,
            owner_sid="loc-full",
            source_kind="cron",
            yolo=False,
            model_override={"model": "gpt-test", "provider": "openai"},
            prompt_pin=_SAMPLE_PIN,
            metadata={"terminal_cwd": "/work/project", "custom": {"n": 7}},
            transport_profile="local-custom",
            display_name="Nightly Summary",
            last_prompt_tokens=4321,
        )
        sid = seeded.session_id
        assert store.demote_cold_local_routes(86400) == 1
        assert route not in store._entries
        assert route in _cold_keys(store)

        # Simulate gateway restart with a brand new SessionStore over the same home
        restarted = SessionStore(home / "sessions", GatewayConfig())
        with restarted._lock:
            restarted._ensure_loaded_locked()
            assert route not in restarted._entries

        # Read-only lookups must read cold WITHOUT promoting
        looked = restarted.lookup_by_session_key(route)
        assert looked is not None
        assert looked.session_id == sid
        assert looked.yolo is False
        assert looked.model_override == {"model": "gpt-test", "provider": "openai"}
        assert looked.prompt_pin == _SAMPLE_PIN
        assert looked.metadata == {"terminal_cwd": "/work/project", "custom": {"n": 7}}
        assert looked.transport_profile == "local-custom"
        assert looked.display_name == "Nightly Summary"
        assert looked.last_prompt_tokens == 4321
        assert restarted.peek_session_id(route) == sid
        assert restarted.get_model_override(route) == {"model": "gpt-test", "provider": "openai"}
        assert restarted.get_session_metadata(route, "terminal_cwd") == "/work/project"
        assert restarted.get_prompt_pin(route, expected_session_id=sid) == _SAMPLE_PIN
        resolved_sid, resolved_db = restarted.resolve_session_id_for_key(route)
        assert resolved_sid == sid
        assert resolved_db is not None
        # Still cold!
        assert route not in restarted._entries
        assert route in _cold_keys(restarted)

        # First-touch get_or_create_session promotes losslessly and mints 0 stray rows
        resumed = restarted.get_or_create_session(origin)
        assert resumed.session_id == sid
        assert resumed.yolo is False
        assert resumed.model_override == {"model": "gpt-test", "provider": "openai"}
        assert resumed.prompt_pin == _SAMPLE_PIN
        assert resumed.metadata == {"terminal_cwd": "/work/project", "custom": {"n": 7}}
        assert resumed.transport_profile == "local-custom"
        assert resumed.display_name == "Nightly Summary"
        assert resumed.last_prompt_tokens == 4321

        assert route in restarted._entries
        assert route in _hot_keys(restarted)
        assert route not in _cold_keys(restarted)

        with raw_holder(db)._read_ctx() as conn:
            sids = [r[0] for r in conn.execute("SELECT id FROM sessions").fetchall()]
        assert sids == [sid]
    finally:
        close_stores_under(home)


def test_mutators_promote_cold_route_and_preserve_changes(tmp_path, monkeypatch):
    store, home = _make_store(tmp_path, monkeypatch)
    try:
        db = store.persistence
        assert db is not None
        r1, _, _, _ = _seed_local_automation_route(store, db, owner_sid="loc-m1", source_kind="oneshot")
        r2, _, _, _ = _seed_local_automation_route(store, db, owner_sid="loc-m2", source_kind="oneshot")
        r3, _, e3, _ = _seed_local_automation_route(store, db, owner_sid="loc-m3", source_kind="oneshot")
        assert store.demote_cold_local_routes(86400) == 3

        store.set_model_override(r1, {"model": "new-m", "provider": "openai"})
        assert r1 in store._entries
        assert r1 not in _cold_keys(store)
        assert store.get_model_override(r1) == {"model": "new-m", "provider": "openai"}

        assert store.set_session_yolo(r2, True) is True
        assert r2 in store._entries
        assert r2 not in _cold_keys(store)
        entry2 = store.lookup_by_session_key(r2)
        assert entry2 is not None and entry2.yolo is True

        assert store.set_prompt_pin(r3, _SAMPLE_PIN, expected_session_id=e3.session_id) is True
        assert r3 in store._entries
        assert r3 not in _cold_keys(store)
        assert store.get_prompt_pin(r3, expected_session_id=e3.session_id) == _SAMPLE_PIN
    finally:
        close_stores_under(home)


@pytest.mark.asyncio
async def test_prepare_and_restore_local_session_hydrates_cold_mutable_fields(tmp_path, monkeypatch):
    from gateway import run
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import SessionActor
    from gateway.session_local import create_local_session
    from gateway.session_local_recovery import restore_local_session

    home = tmp_path / ".hermes"
    home.mkdir(mode=0o700)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(run, "_load_gateway_config", lambda: {"platform_toolsets": {"cli": []}})

    store = SessionStore(home / "sessions", GatewayConfig())
    runner = SimpleNamespace(
        session_store=store,
        _session_db=store.persistence,
        adapters={},
        _draining=False,
        _cached_agent_for=lambda _r: None,
        _adapter_for_source=lambda _s: None,
    )
    authority = await initialize_session_authority(runner, profile_id=str(home), instance_id="warm")
    try:
        actor = SessionActor("owner", authority.profile_id, frozenset({"session:create", "session:read"}), "socket")
        ref = create_local_session(
            authority,
            actor,
            {"request_id": "r1", "source": "oneshot", "cwd": str(tmp_path), "model": "m", "toolsets": []},
        )
        route = authority.sessions[ref.session_id].route
        store.set_session_yolo(route, False)
        store.set_model_override(route, {"model": "override-m", "provider": "openai"})
        assert store.set_prompt_pin(route, _SAMPLE_PIN, expected_session_id=ref.session_id) is True
        store.set_session_metadata(route, "terminal_cwd", "/tmp/hydrated")
        store._save_entries()

        authority.persistence.sessions.end(ref.session_id, "cli_close")
        raw_holder(authority.persistence)._write_sql(
            "UPDATE sessions SET ended_at=? WHERE id=?",
            (time.time() - 172800.0, ref.session_id),
        )
        with store._lock:
            store._entries[route].updated_at = _ago(172800.0)
        store._save_entries()

        # Simulate cold authority (route no longer pinned in live authority)
        authority.sessions.pop(ref.session_id, None)
        assert store.demote_cold_local_routes(86400) == 1
        assert route not in store._entries
        assert route in _cold_keys(store)

        # Fresh restart authority + store
        store2 = SessionStore(home / "sessions", GatewayConfig())
        runner2 = SimpleNamespace(
            session_store=store2,
            _session_db=store2.persistence,
            adapters={},
            _draining=False,
            _cached_agent_for=lambda _r: None,
            _adapter_for_source=lambda _s: None,
        )
        authority2 = await initialize_session_authority(runner2, profile_id=str(home), instance_id="cold")
        restored_ref = restore_local_session(authority2, ref.session_id)
        assert restored_ref.session_id == ref.session_id
        restored_entry = store2._entries[route]
        assert restored_entry.yolo is False
        assert restored_entry.model_override == {"model": "override-m", "provider": "openai"}
        assert restored_entry.prompt_pin == _SAMPLE_PIN
        assert restored_entry.metadata.get("terminal_cwd") == "/tmp/hydrated"
    finally:
        close_stores_under(home)


# ── 3. Cross-Profile Secondary Ownership, Rekey, Purge, Secondary Retirement & Completion Route ──


@pytest.mark.asyncio
async def test_secondary_profile_cold_ownership_rekey_purge_and_retirement(tmp_path, monkeypatch):
    from gateway import run
    from gateway.session_authorities import SessionAuthorities
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import SessionActor
    from gateway.session_local import create_local_session
    from gateway.session_local_recovery import restore_completion_route

    home = tmp_path / ".hermes"
    home.mkdir(mode=0o700)
    secondary_home = home / "profiles" / "secondary"
    secondary_home.mkdir(parents=True, mode=0o700)
    (secondary_home / "config.yaml").write_text("{}\n")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(run, "_load_gateway_config", lambda: {"platform_toolsets": {"cli": []}})

    store = SessionStore(home / "sessions", GatewayConfig(multiplex_profiles=True))
    registry = SessionAuthorities(home, multiplexed=True)
    runner = SimpleNamespace(
        session_store=store,
        _session_db=store.persistence,
        adapters={},
        _draining=False,
        session_authorities=registry,
        _cached_agent_for=lambda _r: None,
        _adapter_for_source=lambda _s: None,
    )
    launch_auth = await initialize_session_authority(runner, profile_id=str(home), instance_id="inst")
    registry.add(home, launch_auth, name="default")
    sec_db = storage_handle(secondary_home)
    registry.add(secondary_home, None, name="secondary")
    sec_auth = await initialize_session_authority(
        runner, profile_id=str(secondary_home), instance_id="inst", register=False, persistence=sec_db,
    )
    registry.replace(secondary_home, sec_auth)

    try:
        # 1. Create a real secondary-profile kanban session via sec_auth, end + age it, and demote it
        sec_actor = SessionActor(
            "owner", sec_auth.profile_id, frozenset({"session:create", "session:read"}), "socket",
        )
        sec_ref = create_local_session(
            sec_auth,
            sec_actor,
            {"request_id": "sec-k1", "source": "oneshot", "cwd": str(tmp_path), "model": "m", "toolsets": []},
        )
        sec_sid = sec_ref.session_id
        sec_route = sec_auth.sessions[sec_sid].route
        sec_origin = sec_auth.sessions[sec_sid].source
        assert sec_route.startswith("agent:secondary:local:dm:")

        store.set_model_override(sec_route, {"model": "sec-model", "provider": "openai"})
        sec_db.sessions.end(sec_sid, "cli_close")
        raw_holder(sec_db)._write_sql(
            "UPDATE sessions SET ended_at=? WHERE id=?",
            (time.time() - 172800.0, sec_sid),
        )
        with store._lock:
            store._entries[sec_route].updated_at = _ago(172800.0)
        store._save_entries()
        sec_auth.sessions.pop(sec_sid, None)

        assert store.demote_cold_local_routes(86400) == 1
        assert sec_route not in store._entries
        assert sec_route in _cold_keys(store)

        # _owner_key_for_session_id & _persistence_for_session_id resolve cold secondary route to sec_db
        assert store._owner_key_for_session_id(sec_sid) == sec_route
        assert store._persistence_for_session_id(sec_sid) is store._persistence_for_key(sec_route)

        # 2. restore_completion_route resolves secondary authority (not just launch active_authority)
        assert sec_sid not in launch_auth.sessions
        assert sec_sid not in sec_auth.sessions
        restore_completion_route(runner, sec_route)
        assert sec_sid in sec_auth.sessions
        assert sec_sid not in launch_auth.sessions
        assert store._entries[sec_route].model_override == {"model": "sec-model", "provider": "openai"}

        # Remove live pin and demote again for secondary-retirement test
        sec_auth.sessions.pop(sec_sid, None)
        with store._lock:
            store._entries[sec_route].updated_at = _ago(172800.0)
        store._save_entries()
        assert store.demote_cold_local_routes(86400) == 1

        # 3. Secondary retirement WITHOUT any launch DB fence fails closed with not_found
        routing_db = store._routing_persistence
        assert routing_db is not None
        sec_db.sessions.delete(sec_sid, media_root=secondary_home / "media")
        assert not routing_db.routing.route_retired(
            sec_route, json.dumps({"session_id": sec_sid}),
        )
        with pytest.raises(AuthorityRefusal) as exc_info:
            store.get_or_create_session(sec_origin)
        assert exc_info.value.reason == "not_found"
        assert sec_route not in store._entries

        # 4. Profile rekey & purge move/remove cold routes cleanly
        sec_ref2 = create_local_session(
            sec_auth,
            sec_actor,
            {"request_id": "sec-k2", "source": "oneshot", "cwd": str(tmp_path), "model": "m", "toolsets": []},
        )
        sec_sid2 = sec_ref2.session_id
        sec_route2 = sec_auth.sessions[sec_sid2].route
        store.set_session_yolo(sec_route2, True)
        sec_db.sessions.end(sec_sid2, "cli_close")
        raw_holder(sec_db)._write_sql(
            "UPDATE sessions SET ended_at=? WHERE id=?",
            (time.time() - 172800.0, sec_sid2),
        )
        with store._lock:
            store._entries[sec_route2].updated_at = _ago(172800.0)
        store._save_entries()
        sec_auth.sessions.pop(sec_sid2, None)

        assert store.demote_cold_local_routes(86400) == 1
        assert sec_route2 in _cold_keys(store)

        routing_db.profile_identity.rekey_profile("secondary", "renamed")
        sec_db.profile_identity.rekey_profile("secondary", "renamed")
        store.rekey_profile_routing("secondary", "renamed")

        renamed_route = f"agent:renamed:local:dm:{sec_sid2}"
        assert renamed_route in _cold_keys(store)
        assert sec_route2 not in _cold_keys(store)

        # Move profile dir on disk so store._persistence_for_key("agent:renamed:...") finds renamed DB
        sec_db.close()
        close_stores_under(secondary_home)
        renamed_home = home / "profiles" / "renamed"
        secondary_home.rename(renamed_home)
        renamed_origin = SessionSource(
            platform=Platform.LOCAL,
            chat_id=sec_sid2,
            chat_name="kanban-sec-k2",
            chat_type="dm",
            user_id="owner",
            profile="renamed",
        )
        promoted = store.get_or_create_session(renamed_origin)
        assert promoted.session_id == sec_sid2
        assert promoted.session_key == renamed_route
        assert promoted.yolo is True

        # Demote again and verify purge_profile deletes cold row too
        with store._lock:
            store._entries[renamed_route].updated_at = _ago(172800.0)
        store._save_entries()
        assert store.demote_cold_local_routes(86400) == 1
        assert renamed_route in _cold_keys(store)

        routing_db.profile_identity.purge_profile("renamed")
        store.purge_profile_routing("renamed")
        assert renamed_route not in _cold_keys(store)
    finally:
        close_stores_under(home)


# ── 4. Fail-Closed AuthorityRefusal & force_new Protection ───────────────────────────────────────


def test_fail_closed_on_retired_corrupt_orphaned_unavailable_and_force_new(tmp_path, monkeypatch):
    store, home = _make_store(tmp_path, monkeypatch)
    try:
        db = store.persistence
        assert db is not None
        holder = raw_holder(db)

        # (a) Retired receipt -> not_found, 0 new rows minted
        _r_ret, src_ret, e_ret, _ = _seed_local_automation_route(store, db, owner_sid="loc-ret")
        assert store.demote_cold_local_routes(86400) == 1
        db.sessions.delete(e_ret.session_id, media_root=home / "media")
        with pytest.raises(AuthorityRefusal) as exc_ret:
            store.get_or_create_session(src_ret)
        assert exc_ret.value.reason == "not_found"

        # (b) Corrupt receipt JSON -> storage_unavailable
        _r_bad, src_bad, e_bad, _ = _seed_local_automation_route(store, db, owner_sid="loc-bad")
        assert store.demote_cold_local_routes(86400) == 1
        holder._write_sql(
            "UPDATE state_meta SET value=? WHERE key=?",
            ("{not-json", policy_key(e_bad.session_id)),
        )
        with pytest.raises(AuthorityRefusal) as exc_bad:
            store.get_or_create_session(src_bad)
        assert exc_bad.value.reason == "storage_unavailable"

        # (c) Orphaned cold row with deleted receipt -> storage_unavailable
        r_orph, src_orph, e_orph, _ = _seed_local_automation_route(store, db, owner_sid="loc-orph")
        assert store.demote_cold_local_routes(86400) == 1
        holder._write_sql("DELETE FROM state_meta WHERE key=?", (policy_key(e_orph.session_id),))
        holder._write_sql("DELETE FROM gateway_routing WHERE scope='' AND session_key=?", (r_orph,))
        with pytest.raises(AuthorityRefusal) as exc_orph:
            store.get_or_create_session(src_orph)
        assert exc_orph.value.reason == "storage_unavailable"

        # (d) force_new=True on a cold receipt-bound route -> admission_conflict
        r_fn, src_fn, e_fn, _ = _seed_local_automation_route(store, db, owner_sid="loc-fn")
        assert store.demote_cold_local_routes(86400) == 1
        with pytest.raises(AuthorityRefusal) as exc_fn:
            store.get_or_create_session(src_fn, force_new=True)
        assert exc_fn.value.reason == "admission_conflict"
        assert r_fn not in store._entries
        assert r_fn in _cold_keys(store)

        # (e) Unreadable / unavailable owning DB -> storage_unavailable
        orig_pers = store._persistence_for_key
        monkeypatch.setattr(store, "_persistence_for_key", lambda _k: None)
        with pytest.raises(AuthorityRefusal) as exc_unavail:
            store.get_or_create_session(src_fn)
        assert exc_unavail.value.reason == "storage_unavailable"
        monkeypatch.setattr(store, "_persistence_for_key", orig_pers)

        # Verify ZERO stray sessions were minted across all refused attempts
        with holder._read_ctx() as conn:
            sids = {r[0] for r in conn.execute("SELECT id FROM sessions").fetchall()}
        assert sids == {e_bad.session_id, e_orph.session_id, e_fn.session_id}
    finally:
        close_stores_under(home)


# ── 5. Concurrency & Race Defenses ───────────────────────────────────────────────────────────────


def test_hot_to_cold_race_during_get_or_create_session_recovers_from_cold(tmp_path, monkeypatch):
    """If a local DM is hot in Phase 1 and moves to cold before Phase 2, retry promotes from cold."""
    store, home = _make_store(tmp_path, monkeypatch)
    try:
        db = store.persistence
        assert db is not None
        route, origin, e_race, _ = _seed_local_automation_route(
            store, db, owner_sid="loc-race", yolo=False, display_name="Race Route",
        )
        orig_check = store._route_reset_reason
        triggered = {"done": False}

        def _simulate_concurrent_demotion(entry):
            if not triggered["done"] and entry.session_key == route:
                triggered["done"] = True
                # Move hot -> cold in SQLite and pop from _entries right between Phase 1 and Phase 2
                hot_scope = store._routing_scope()
                cold_scope = cold_routing_scope(hot_scope)
                expected = {route: json.dumps(entry.to_dict())}
                demoted = db.routing.demote_routing_entries(
                    expected, hot_scope=hot_scope, cold_scope=cold_scope,
                )
                assert route in demoted
                with store._lock:
                    store._entries.pop(route, None)
            return orig_check(entry)

        monkeypatch.setattr(store, "_route_reset_reason", _simulate_concurrent_demotion)

        resumed = store.get_or_create_session(origin)
        assert triggered["done"] is True
        assert resumed.session_id == e_race.session_id
        assert resumed.yolo is False
        assert resumed.display_name == "Race Route"
        assert route in store._entries
        assert route in _hot_keys(store)
        assert route not in _cold_keys(store)

        with raw_holder(db)._read_ctx() as conn:
            assert [r[0] for r in conn.execute("SELECT id FROM sessions").fetchall()] == [e_race.session_id]
    finally:
        close_stores_under(home)


def test_concurrent_hot_edit_aborts_cas_and_preserves_mutation(tmp_path, monkeypatch):
    """Two races during demote_cold_local_routes:
    1) Hot DB row changes before Step 3 CAS -> CAS rejects demotion cleanly.
    2) In-memory mutation happens between Step 3 CAS and Step 4 pop -> Step 4 re-persists hot."""
    store, home = _make_store(tmp_path, monkeypatch)
    try:
        db = store.persistence
        assert db is not None
        r_cas, _, e_cas, _ = _seed_local_automation_route(store, db, owner_sid="loc-cas")
        r_step4, _, _, _ = _seed_local_automation_route(store, db, owner_sid="loc-step4")

        # Case 1: concurrent DB edit before Step 3 CAS
        orig_elig = db.bindings.local_demotion_eligible

        def _mutate_db_during_step2(owner_sid, **kwargs):
            ok = orig_elig(owner_sid, **kwargs)
            if ok and owner_sid == e_cas.session_id:
                with store._lock:
                    store._entries[r_cas].display_name = "Edited In Flight"
                    store._bump_route_epoch_locked(r_cas)
                store._save_entry(r_cas)
            return ok

        monkeypatch.setattr(db.bindings, "local_demotion_eligible", _mutate_db_during_step2)
        moved = store.demote_cold_local_routes(86400)
        monkeypatch.setattr(db.bindings, "local_demotion_eligible", orig_elig)

        # r_cas aborted CAS and stayed hot with edited display_name; r_step4 demoted normally
        assert moved == 1
        assert r_cas in store._entries
        assert store._entries[r_cas].display_name == "Edited In Flight"
        assert r_cas in _hot_keys(store)
        assert r_cas not in _cold_keys(store)
        assert r_step4 in _cold_keys(store)

        # Keep r_cas fresh so Case 2 exercises only r_step4
        with store._lock:
            store._entries[r_cas].updated_at = _now()
        store._save_entries()

        # Case 2: promote r_step4 back, then mutate in-memory right AFTER Step 3 CAS succeeds
        store.update_session(r_step4, last_prompt_tokens=10, touch_activity=False)
        with store._lock:
            store._entries[r_step4].updated_at = _ago(172800.0)
        store._save_entries()

        orig_demote = db.routing.demote_routing_entries
        step4_fired = {"done": False}

        def _mutate_mem_after_cas(expected, *, hot_scope, cold_scope):
            res = orig_demote(expected, hot_scope=hot_scope, cold_scope=cold_scope)
            if r_step4 in res and not step4_fired["done"]:
                step4_fired["done"] = True
                with store._lock:
                    store._entries[r_step4].display_name = "Post-CAS Edit"
                    store._bump_route_epoch_locked(r_step4)
            return res

        monkeypatch.setattr(db.routing, "demote_routing_entries", _mutate_mem_after_cas)
        moved2 = store.demote_cold_local_routes(86400)
        monkeypatch.setattr(db.routing, "demote_routing_entries", orig_demote)

        assert step4_fired["done"] is True
        assert moved2 == 0
        assert r_step4 in store._entries
        assert store._entries[r_step4].display_name == "Post-CAS Edit"
        assert r_step4 in _hot_keys(store)
        assert r_step4 not in _cold_keys(store)
    finally:
        close_stores_under(home)


def test_stale_mirror_does_not_resurrect_cold_demoted_key(tmp_path, monkeypatch):
    """A stale sessions.json mirror carrying an already-demoted route must not re-import it to hot."""
    store, home = _make_store(tmp_path, monkeypatch)
    try:
        db = store.persistence
        assert db is not None
        route, _, _, _ = _seed_local_automation_route(store, db, owner_sid="loc-mirror")
        mirror_path = home / "sessions" / "sessions.json"
        stale_mirror_bytes = mirror_path.read_text()
        assert route in json.loads(stale_mirror_bytes)

        assert store.demote_cold_local_routes(86400) == 1
        assert route not in _hot_keys(store)
        assert route in _cold_keys(store)

        # Roll back sessions.json to the stale pre-demotion snapshot and restart SessionStore
        mirror_path.write_text(stale_mirror_bytes)
        restarted = SessionStore(home / "sessions", GatewayConfig())
        with restarted._lock:
            restarted._ensure_loaded_locked()
            assert route not in restarted._entries
        assert route not in _hot_keys(restarted)
        assert route in _cold_keys(restarted)
    finally:
        close_stores_under(home)


def test_inflight_full_save_reconciles_concurrent_demotion_and_promotion(tmp_path, monkeypatch):
    """A pre-pop full snapshot must not re-insert a demoted key; a pre-publish full snapshot must not
    delete a just-promoted key."""
    store, home = _make_store(tmp_path, monkeypatch)
    try:
        db = store.persistence
        assert db is not None
        r_dem, _, _, _ = _seed_local_automation_route(store, db, owner_sid="loc-snap-dem")
        r_prom, _, _, _ = _seed_local_automation_route(store, db, owner_sid="loc-snap-prom")

        # 1. Take a full snapshot BEFORE r_dem is demoted, then demote r_dem, then flush stale snapshot
        with store._lock:
            stale_data, stale_gen = store._snapshot_routing_locked()
        assert r_dem in stale_data

        # Demote without flushing a full mirror save that would advance _persisted_routing_generation
        store._write_sessions_json = False
        assert store.demote_cold_local_routes(86400) == 2
        assert r_dem not in _hot_keys(store)
        assert r_dem in _cold_keys(store)

        store._persist_routing_data(stale_data, stale_gen)
        assert r_dem not in _hot_keys(store)
        assert r_dem in _cold_keys(store)

        # 2. Take a snapshot while r_prom is cold, promote r_prom, then flush stale snapshot
        with store._lock:
            pre_prom_data, pre_prom_gen = store._snapshot_routing_locked()
        assert r_prom not in pre_prom_data

        promoted = store._resolve_cold_local_route(r_prom, promote=True, fail_closed=True)
        assert promoted is not None
        assert r_prom in _hot_keys(store)
        assert r_prom not in _cold_keys(store)

        store._persist_routing_data(pre_prom_data, pre_prom_gen)
        assert r_prom in _hot_keys(store)
        assert r_prom not in _cold_keys(store)
    finally:
        close_stores_under(home)


# ── 6. Prune Receipt-Safety, Cold Reverse Lookup, Removal, Release & Housekeeping Backlog ────────


def test_prune_spares_receipt_backed_local_routes_while_pruning_ordinary_routes(tmp_path, monkeypatch):
    store, home = _make_store(tmp_path, monkeypatch)
    try:
        db = store.persistence
        assert db is not None
        # Local interactive route older than 10 days (has receipt -> MUST survive prune #140642)
        r_local, _, _, _ = _seed_local_automation_route(
            store, db, owner_sid="loc-old-cli", source_kind="cli", ended_ago_s=10 * 86400.0,
        )
        # Ordinary Telegram route older than 10 days (no local receipt -> MUST be pruned)
        tg_src = SessionSource(platform=Platform.TELEGRAM, chat_id="old-tg", chat_type="dm", user_id="u")
        tg_entry = store.get_or_create_session(tg_src)
        with store._lock:
            store._entries[tg_entry.session_key].updated_at = _ago(10 * 86400.0)
        store._save_entries()

        pruned = store.prune_old_entries(max_age_days=1)
        assert pruned == 1
        assert tg_entry.session_key not in store._entries
        assert r_local in store._entries
        assert r_local in _hot_keys(store)
    finally:
        close_stores_under(home)


def test_cold_reverse_lookup_exclusion_remove_by_session_id_and_release_route(tmp_path, monkeypatch):
    store, home = _make_store(tmp_path, monkeypatch)
    try:
        db = store.persistence
        assert db is not None
        r_del, _, e_del, _ = _seed_local_automation_route(store, db, owner_sid="loc-del")
        r_rel, _, e_rel, _ = _seed_local_automation_route(store, db, owner_sid="loc-rel")
        assert store.demote_cold_local_routes(86400) == 2

        # Generic routing_entry_for_session MUST exclude cold scopes (seed a cold-only entry to prove it)
        cold_scope = cold_routing_scope(store._routing_scope())
        cold_only_entry = SessionEntry(
            session_key="agent:main:local:dm:cold-only-sid",
            session_id="cold-only-sid",
            created_at=_ago(172800.0),
            updated_at=_ago(172800.0),
            origin=SessionSource(
                platform=Platform.LOCAL, chat_id="cold-only-sid", chat_type="dm", user_id="owner",
            ),
        )
        db.routing.save_routing_edits(
            {"agent:main:local:dm:cold-only-sid": json.dumps(cold_only_entry.to_dict())},
            set(),
            {"agent:main:local:dm:cold-only-sid": "cold-only-sid"},
            routing_scope=cold_scope,
            mirror=False,
        )
        assert db.routing.routing_entry_for_session("cold-only-sid") is None
        assert db.routing.routing_key_for_session(
            "cold-only-sid", routing_scope=cold_scope,
        ) == "agent:main:local:dm:cold-only-sid"
        assert db.routing.routing_key_for_session(
            e_del.session_id, routing_scope=cold_scope,
        ) == r_del

        # remove_by_session_id deletes cold-scope row
        assert store.remove_by_session_id(e_del.session_id) == 1
        assert r_del not in _cold_keys(store)
        assert store.remove_by_session_id(e_del.session_id) == 0

        # release_route MUST refuse a receipt-owned cold route (deleting cold alone would let receipt
        # rebuild the same ID minus mutable settings) while keeping the cold row intact.
        with raw_holder(db)._read_ctx():
            pass
        assert store.release_route(r_rel, "wrong-sid") is False
        assert store.release_route(r_rel, e_rel.session_id) is False
        assert r_rel in _cold_keys(store)

        # Unbound cold row (no receipt) CAN still be released when session_id matches.
        assert store.release_route("agent:main:local:dm:cold-only-sid", "wrong-sid") is False
        assert store.release_route("agent:main:local:dm:cold-only-sid", "cold-only-sid") is True
        assert "agent:main:local:dm:cold-only-sid" not in _cold_keys(store)
    finally:
        close_stores_under(home)


# ── 7. Codex-Review Hardening Regressions ────────────────────────────────────────────────────────


def test_delayed_full_save_after_fast_save_and_demote_preserves_cold_row(tmp_path, monkeypatch):
    """Exact interleaving: snapshot(old) -> fast_save(new) -> demote(new) -> flush(old) -> full save.
    The stale full snapshot must neither restore old to hot nor delete new from cold."""
    store, home = _make_store(tmp_path, monkeypatch)
    try:
        db = store.persistence
        assert db is not None
        route, origin, entry, _ = _seed_local_automation_route(
            store, db, owner_sid="loc-stale-fast", display_name="Old Name", yolo=True,
        )
        # 1. Capture pre-edit full snapshot (old)
        with store._lock:
            stale_data, stale_gen = store._snapshot_routing_locked()
        assert stale_data[route]["display_name"] == "Old Name"

        # 2. Fast-save a newer mutation (new)
        with store._lock:
            store._entries[route].display_name = "New Name"
            store._entries[route].yolo = False
            store._bump_route_epoch_locked(route)
        store._save_entry(route)

        # 3. Demote new to cold (without mirror full save)
        store._write_sessions_json = False
        assert store.demote_cold_local_routes(86400) == 1
        assert route not in store._entries
        assert route not in _hot_keys(store)
        assert route in _cold_keys(store)

        # 4. Delayed flush of stale_gen (old) must NOT restore old or drop cold new
        store._persist_routing_data(stale_data, stale_gen)
        assert route not in _hot_keys(store)
        assert route in _cold_keys(store)

        # 5. Subsequent full save must STILL preserve the cold row with New Name + yolo=False
        store._save_entries()
        assert route not in _hot_keys(store)
        assert route in _cold_keys(store)

        resumed = store.get_or_create_session(origin)
        assert resumed.session_id == entry.session_id
        assert resumed.display_name == "New Name"
        assert resumed.yolo is False
    finally:
        close_stores_under(home)


def test_retirement_race_between_probe_and_promote_never_publishes_in_memory(tmp_path, monkeypatch):
    """If a retirement fence commits right before promote_routing_entry, promotion must refuse
    with AuthorityRefusal('not_found') and never publish the retired entry into _entries."""
    store, home = _make_store(tmp_path, monkeypatch)
    try:
        db = store.persistence
        assert db is not None
        route, origin, entry, _ = _seed_local_automation_route(store, db, owner_sid="loc-ret-race")
        assert store.demote_cold_local_routes(86400) == 1
        assert route not in store._entries

        orig_promote = db.routing.promote_routing_entry
        raced = {"fired": False}

        def _fence_then_promote(session_key, *, hot_scope, cold_scope, fallback_entry_json=None):
            if not raced["fired"] and session_key == route:
                raced["fired"] = True
                # Real deletion retires the session + writes retirement marker right after
                # local_binding_status() already returned "valid".
                db.sessions.delete(SessionId(entry.session_id), media_root=home / "media")
            return orig_promote(
                session_key,
                hot_scope=hot_scope,
                cold_scope=cold_scope,
                fallback_entry_json=fallback_entry_json,
            )

        monkeypatch.setattr(db.routing, "promote_routing_entry", _fence_then_promote)
        with pytest.raises(AuthorityRefusal) as exc_info:
            store.get_or_create_session(origin)
        assert raced["fired"] is True
        assert exc_info.value.reason == "not_found"
        assert route not in store._entries
        assert route not in _hot_keys(store)
        assert route not in _cold_keys(store)
    finally:
        close_stores_under(home)


@pytest.mark.asyncio
async def test_prepare_local_session_cold_read_failure_fails_closed_then_retries_preserving_overrides(
    tmp_path, monkeypatch,
):
    """A transient cold-scope read error during prepare_local_session must fail closed
    (storage_unavailable) without overwriting the cold copy; retrying recovers /yolo OFF + overrides."""
    from gateway.session_authority import SessionActor, initialize_session_authority
    from gateway.session_local import create_local_session
    from gateway.session_local_recovery import prepare_local_session, restore_local_session

    store, home = _make_store(tmp_path, monkeypatch)
    runner = SimpleNamespace(
        session_store=store,
        _session_db=store.persistence,
        adapters={},
        _draining=False,
        _cached_agent_for=lambda _r: None,
        _adapter_for_source=lambda _s: None,
    )
    auth = await initialize_session_authority(runner, profile_id=str(home), instance_id="warm")
    try:
        actor = SessionActor("owner", auth.profile_id, frozenset({"session:create", "session:read"}), "socket")
        ref = create_local_session(
            auth,
            actor,
            {"request_id": "cold-err-1", "source": "oneshot", "cwd": str(tmp_path), "model": "m", "toolsets": []},
        )
        route = auth.sessions[ref.session_id].route
        store.set_session_yolo(route, False)
        store.set_model_override(route, {"model": "gpt-custom", "provider": "openai"})
        assert store.set_prompt_pin(route, _SAMPLE_PIN, expected_session_id=ref.session_id) is True
        store.set_session_metadata(route, "terminal_cwd", "/srv/keep")
        store._save_entries()

        auth.persistence.sessions.end(ref.session_id, "cli_close")
        raw_holder(auth.persistence)._write_sql(
            "UPDATE sessions SET ended_at=? WHERE id=?",
            (time.time() - 172800.0, ref.session_id),
        )
        with store._lock:
            store._entries[route].updated_at = _ago(172800.0)
        store._save_entries()
        auth.sessions.pop(ref.session_id, None)

        assert store.demote_cold_local_routes(86400) == 1
        assert route in _cold_keys(store)

        db = store.persistence
        assert db is not None
        orig_load = db.routing.load_routing_entry
        fail_once = {"armed": True}

        def _fail_cold_read(session_key, *, routing_scope=""):
            if fail_once["armed"] and routing_scope.startswith("cold:") and session_key == route:
                fail_once["armed"] = False
                raise sqlite3.OperationalError("simulated transient lock")
            return orig_load(session_key, routing_scope=routing_scope)

        monkeypatch.setattr(db.routing, "load_routing_entry", _fail_cold_read)
        with pytest.raises(AuthorityRefusal) as exc_info:
            prepare_local_session(auth, ref.session_id)
        assert exc_info.value.reason == "storage_unavailable"
        assert route not in store._entries
        assert route in _cold_keys(store)

        # Retry succeeds and preserves every persisted override
        monkeypatch.setattr(db.routing, "load_routing_entry", orig_load)
        restore_local_session(auth, ref.session_id)
        restored = store._entries[route]
        assert restored.session_id == ref.session_id
        assert restored.yolo is False
        assert restored.model_override == {"model": "gpt-custom", "provider": "openai"}
        assert restored.prompt_pin == _SAMPLE_PIN
        assert restored.metadata.get("terminal_cwd") == "/srv/keep"
    finally:
        close_stores_under(home)


def test_hot_force_new_and_post_promote_stale_check_fail_closed_on_owner_db_outage(
    tmp_path, monkeypatch,
):
    """(a) Hot force_new=True must fail closed (storage_unavailable) if owning DB is unavailable.
    (b) After cold promotion validates a binding, a transient second DB read failure in Phase 1b
    must not treat the promoted entry as stale."""
    store, home = _make_store(tmp_path, monkeypatch)
    try:
        db = store.persistence
        assert db is not None
        r_hot, src_hot, e_hot, _ = _seed_local_automation_route(store, db, owner_sid="loc-fn-outage")
        r_prom, src_prom, e_prom, _ = _seed_local_automation_route(
            store, db, owner_sid="loc-prom-outage", yolo=False,
        )
        assert store.demote_cold_local_routes(86400) == 2
        # Bring r_hot back hot while leaving r_prom cold
        store.get_or_create_session(src_hot)
        assert r_hot in store._entries
        assert r_prom not in store._entries

        # (a) Owner DB unavailable during hot force_new -> storage_unavailable (never mints replacement)
        orig_pers = store._persistence_for_key
        monkeypatch.setattr(store, "_persistence_for_key", lambda _k: None)
        with pytest.raises(AuthorityRefusal) as exc_fn:
            store.get_or_create_session(src_hot, force_new=True)
        assert exc_fn.value.reason == "storage_unavailable"
        assert store._entries[r_hot].session_id == e_hot.session_id
        monkeypatch.setattr(store, "_persistence_for_key", orig_pers)

        # (b) Transient owner-DB failure in Phase 1b right after cold promotion must NOT drop promoted route
        orig_ended = store._is_session_ended_in_db
        calls = {"n": 0}

        def _fail_after_promote(sid, session_key=None):
            if sid == e_prom.session_id:
                calls["n"] += 1
                monkeypatch.setattr(store, "_persistence_for_key", lambda _k: None)
                return True
            return orig_ended(sid, session_key)

        monkeypatch.setattr(store, "_is_session_ended_in_db", _fail_after_promote)
        resumed = store.get_or_create_session(src_prom)
        monkeypatch.setattr(store, "_persistence_for_key", orig_pers)
        assert resumed.session_id == e_prom.session_id
        assert resumed.yolo is False
        assert calls["n"] == 0  # skipped redundant stale check for just-validated cold promotion
    finally:
        close_stores_under(home)


def test_cold_reverse_lookup_failure_defers_instead_of_falling_back_to_launch_db(tmp_path, monkeypatch):
    """When cold reverse lookup fails for an uncached session ID, _persistence_for_session_id must
    return None (defer) instead of silently falling back to the launch root DB."""
    store, home = _make_store(tmp_path, monkeypatch)
    try:
        db = store.persistence
        assert db is not None
        assert store._persistence_for_session_id("unknown-sid-ok") is db

        def _broken_reverse(session_id, *, routing_scope):
            raise sqlite3.OperationalError("simulated read error")

        monkeypatch.setattr(db.routing, "routing_key_for_session", _broken_reverse)
        assert store._persistence_for_session_id("demoted-sec-sid") is None
    finally:
        close_stores_under(home)


def test_demoted_receipt_does_not_report_hot_heartbeat_ownership(tmp_path, monkeypatch):
    """A genuinely demoted receipt still owns its scope='' authority row; hot_only heartbeat
    ownership queries must return False while demoted and True once promoted hot."""
    store, home = _make_store(tmp_path, monkeypatch)
    try:
        db = store.persistence
        assert db is not None
        route, origin, entry, _ = _seed_local_automation_route(store, db, owner_sid="loc-hb")
        assert db.routing.routing_entry_for_session(entry.session_id, hot_only=True) is not None

        assert store.demote_cold_local_routes(86400) == 1
        assert route not in _hot_keys(store)
        assert route in _cold_keys(store)
        # Authority scope '' row still exists, but hot_only=True MUST NOT match it
        assert db.routing.load_routing_entry(route, routing_scope="") is not None
        assert db.routing.routing_entry_for_session(entry.session_id, hot_only=True) is None

        # Promoting back restores hot heartbeat ownership
        store.get_or_create_session(origin)
        assert db.routing.routing_entry_for_session(entry.session_id, hot_only=True) is not None
    finally:
        close_stores_under(home)


def test_cold_demotion_resumable_cursor_avoids_starvation_and_reclaims_epochs(tmp_path, monkeypatch):
    """256 old ineligible routes sorted ahead of 1 eligible route must not starve demotion when
    batch_size=1, max_batches=1, and _route_epochs must be reclaimed on demotion."""
    store, home = _make_store(tmp_path, monkeypatch)
    try:
        db = store.persistence
        assert db is not None
        # Seed 260 old ineligible cli routes with keys sorting BEFORE 'zzz-eligible'
        with store._lock:
            store._ensure_loaded_locked()
            for i in range(260):
                sid = f"aaa-inelig-{i:04d}"
                key = f"agent:main:local:dm:{sid}"
                src = SessionSource(platform=Platform.LOCAL, chat_id=sid, chat_type="dm", user_id="owner")
                ent = SessionEntry(
                    session_key=key,
                    session_id=sid,
                    created_at=_ago(172800.0),
                    updated_at=_ago(172800.0),
                    origin=src,
                )
                store._entries[key] = ent
                store._bump_route_epoch_locked(key)
        store._save_entries()

        elig_route, _, _, _ = _seed_local_automation_route(
            store, db, owner_sid="zzz-elig-0001", source_kind="cron",
        )
        assert elig_route in store._entries

        # Sweep 1 inspects the first 256 ineligible entries, moves 0, advances cursor & signals backlog
        store._write_sessions_json = False
        moved_1 = store.demote_cold_local_routes(86400, batch_size=1, max_batches=1)
        assert moved_1 == 0
        assert store._cold_demote_has_backlog is True
        assert store._cold_demote_cursor is not None

        # Sweep 2 resumes from the cursor, reaches zzz-elig-0001, demotes it, and clears cursor/backlog
        moved_2 = store.demote_cold_local_routes(86400, batch_size=1, max_batches=1)
        assert moved_2 == 1
        assert elig_route not in store._entries
        assert elig_route in _cold_keys(store)
        assert store._cold_demote_has_backlog is False
        assert store._cold_demote_cursor is None
        # _route_epochs reclaimed for demoted route
        assert elig_route not in getattr(store, "_route_epochs", {})
    finally:
        close_stores_under(home)


def test_restore_completion_route_uses_launch_authority_for_main_and_handles_colons(
    tmp_path, monkeypatch,
):
    """restore_completion_route must resolve agent:main:local:dm:<id:with:colon> to the launch
    authority explicitly (not ambient active_authority) against the real SessionAuthorities
    registry (where ``launch`` is a property, not a method) and enter its owner_scope."""
    from types import SimpleNamespace
    from gateway.session_authorities import SessionAuthorities
    from gateway.session_local_recovery import _authority_for_local_route, restore_completion_route
    from hermes_constants import get_hermes_home, reset_hermes_home_override, set_hermes_home_override

    class _FakeAuthority:
        def __init__(self, name, home_path, runner_ref):
            self.name = name
            self.home = home_path
            self.profile_id = str(home_path)
            self.runner = runner_ref
            self.sessions = {}

    launch_home = tmp_path / "launch"
    sec_home = tmp_path / "profiles" / "secondary"
    launch_home.mkdir(parents=True)
    sec_home.mkdir(parents=True)

    registry = SessionAuthorities(launch_home, multiplexed=True)

    class _FakeRunner:
        config = SimpleNamespace(multiplex_profiles=True)
        session_authorities = registry
        session_store = None

    runner = _FakeRunner()
    launch_auth = _FakeAuthority("launch", launch_home, runner)
    sec_auth = _FakeAuthority("secondary", sec_home, runner)
    registry.add(launch_home, launch_auth, name="default")
    registry.add(sec_home, sec_auth, name="secondary")

    colon_sid = "local-owner:part2:part3"
    key = f"agent:main:local:dm:{colon_sid}"
    sec_key = "agent:secondary:local:dm:local-sec:1"

    restored_calls: list[tuple[object, str, Path]] = []
    monkeypatch.setattr(
        "gateway.session_local_recovery.restore_local_session",
        lambda auth, sid: restored_calls.append((auth, sid, get_hermes_home().resolve())),
    )

    # Even while ambient HERMES_HOME points at secondary (so registry.active() is sec_auth),
    # agent:main and agent:default routes resolve to registry.launch (property, not callable)
    # and restore_local_session runs inside the owning authority's owner_scope.
    token = set_hermes_home_override(sec_home)
    try:
        assert registry.active() is sec_auth
        assert _authority_for_local_route(runner, key, None) is launch_auth
        assert _authority_for_local_route(runner, key, "main") is launch_auth
        assert _authority_for_local_route(runner, key, "default") is launch_auth
        assert _authority_for_local_route(runner, sec_key, "secondary") is sec_auth

        restore_completion_route(runner, key)
        restore_completion_route(runner, sec_key)
    finally:
        reset_hermes_home_override(token)

    assert restored_calls == [
        (launch_auth, colon_sid, launch_home.resolve()),
        (sec_auth, "local-sec:1", sec_home.resolve()),
    ]

    # An unpopulated SessionAuthorities registry returns None instead of raising KeyError.
    empty_runner = type("_EmptyRunner", (), {
        "session_authorities": SessionAuthorities(launch_home, multiplexed=True),
        "session_store": None,
    })()
    assert _authority_for_local_route(empty_runner, key, None) is None


def test_legacy_schema_db_row_demotes_via_routing_original_and_rehydrates(tmp_path, monkeypatch):
    """Older Hermes builds wrote fewer keys to gateway_routing than SessionEntry.to_dict() emits
    today (captured in _routing_original on load). Cold demotion must CAS against the exact
    original DB JSON so historical rows actually demote and rehydrate losslessly."""
    store1, home = _make_store(tmp_path, monkeypatch)
    try:
        db = store1.persistence
        assert db is not None
        route, source, entry, _ = _seed_local_automation_route(
            store1, db, owner_sid="legacy-schema", source_kind="oneshot",
            end_reason="cli_close", metadata={"terminal_cwd": "/tmp/legacy"},
        )
        assert entry.origin is not None
        legacy_payload = {
            "session_key": entry.session_key,
            "session_id": entry.session_id,
            "created_at": entry.created_at.isoformat(),
            "updated_at": entry.updated_at.isoformat(),
            "origin": entry.origin.to_dict(),
            "platform": "local",
            "chat_type": "dm",
            "display_name": entry.display_name,
            "metadata": {"terminal_cwd": "/tmp/legacy"},
        }
        hot_scope = store1._routing_scope()
        raw_holder(db)._write_sql(
            "UPDATE gateway_routing SET entry_json=? WHERE scope=? AND session_key=?",
            (json.dumps(legacy_payload), hot_scope, route),
        )
        store1.close_all_db_handles()

        store2 = SessionStore(store1.sessions_dir, GatewayConfig())
        try:
            store2._ensure_loaded()
            assert route in getattr(store2, "_routing_original", {})
            assert store2.demote_cold_local_routes(86400) == 1
            assert route not in store2._entries
            restored = store2.get_or_create_session(source)
            assert restored.session_id == entry.session_id
            assert restored.metadata.get("terminal_cwd") == "/tmp/legacy"
        finally:
            store2.close_all_db_handles()
    finally:
        close_stores_under(home)


@pytest.mark.asyncio
async def test_housekeeping_drains_cold_backlog_then_settles_hourly(tmp_path, monkeypatch):
    from gateway.run_watchers import GatewaySessionWatchersMixin

    store, home = _make_store(tmp_path, monkeypatch)
    try:
        db = store.persistence
        assert db is not None
        for i in range(5):
            _seed_local_automation_route(store, db, owner_sid=f"loc-bk-{i}", source_kind="cron")

        # Cap per-sweep batch to 2 so first housekeeping tick leaves backlog=True
        orig_demote = store.demote_cold_local_routes
        calls: list[int] = []

        def _capped(max_age, **kwargs):
            n = orig_demote(max_age, batch_size=2, max_batches=1)
            calls.append(n)
            return n

        monkeypatch.setattr(store, "demote_cold_local_routes", _capped)

        class _FakeRunner(GatewaySessionWatchersMixin):
            def __init__(self):
                self.config = GatewayConfig(session_store_max_age_days=0, local_route_cold_after_seconds=86400)
                self.session_store = store
                self.async_session_store = AsyncSessionStore(store)
                self._cached_agents = {}
                self._last_session_store_prune_ts = time.time()
                self._last_local_route_cold_demote_ts = 0.0
                self._local_route_cold_demote_backlog = False

            def _cache_expiry_due_keys(self, skip=()):
                return []

        runner = _FakeRunner()
        # Tick 1: demotes 2, sets backlog=True
        await runner._session_housekeeping()
        assert calls == [2]
        assert runner._local_route_cold_demote_backlog is True

        # Tick 2 (immediately, within the hour): runs because backlog=True, demotes 2 more
        await runner._session_housekeeping()
        assert calls == [2, 2]
        assert runner._local_route_cold_demote_backlog is True

        # Tick 3: demotes last 1, clears backlog
        await runner._session_housekeeping()
        assert calls == [2, 2, 1]
        assert runner._local_route_cold_demote_backlog is False

        # Tick 4 (within the hour, backlog=False): skipped until hourly interval elapses
        await runner._session_housekeeping()
        assert calls == [2, 2, 1]
    finally:
        close_stores_under(home)


@pytest.mark.asyncio
async def test_cron_session_retires_at_drain_idle_and_unpins_for_cold_demotion(tmp_path, monkeypatch):
    """Finished cron runs have no viewer close; they must retire from authority.sessions at
    drain idle, stay retired after terminal status/recover/conflicting-submit polls, demote
    directly from their RAM-only published route without an unrelated save, and re-demote
    after a post-demotion terminal recover."""
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from gateway.session_authority import AuthorityRefusal
    from gateway import session_cron
    from persistence_assembly import open_persistence, profile_scope
    from tests.waiting import async_wait_until

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_BASE_HOME", str(tmp_path))
    import gateway.run as gw
    monkeypatch.setattr(gw, "_hermes_home", tmp_path)

    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
    runner._init_session_store()
    db = open_persistence(profile_scope(home=tmp_path))
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="owner", persistence=db)

    fake_job = {
        "id": "job-retire-1",
        "name": "Retire Test Cron",
        "prompt": "ping",
        "model": "fixture-model",
        "enabled": True,
        "no_agent": False,
    }
    monkeypatch.setattr("cron.jobs.get_job", lambda jid: fake_job if jid == "job-retire-1" else None)

    def _fake_run_job(job, *, execution_id=None, extra_prompt=None, cancel_event=None):
        exec_ctx = session_cron.current_execution()
        assert exec_ctx is not None
        _, sid, _, _ = exec_ctx
        db.sessions.end(SessionId(sid), reason="cron_complete")
        return (True, "[SILENT]", "[SILENT]", None)

    monkeypatch.setattr("cron.scheduler.run_job", _fake_run_job)

    try:
        sub = await session_cron.operation(
            authority, "submit",
            {"job_id": "job-retire-1", "request_id": "exec-retire-1", "extra_prompt": None},
        )
        sid = sub["session_id"]
        aid = sub["admission_id"]
        route = f"agent:main:local:dm:{sid}"

        await async_wait_until(
            lambda: sid not in authority.sessions and sid in authority.retired_local,
            timeout=10,
            what="finished cron session to retire from authority.sessions",
        )
        assert route in runner.session_store._entries
        # Cron creation wrote only scope=''; hot scope has no row yet.
        assert db.routing.load_routing_entry(route, routing_scope=runner.session_store._routing_scope()) is None

        # Terminal status poll must answer cleanly and leave the cron session retired.
        st = await session_cron.operation(authority, "status", {"session_id": sid, "admission_id": aid})
        assert st["status"] == "terminal"
        assert sid not in authority.sessions

        # Conflicting retry submit restores the session before raising admission_conflict;
        # rollback must immediately re-retire it so it does not stay pinned.
        with pytest.raises(AuthorityRefusal) as exc_info:
            await session_cron.operation(
                authority, "submit",
                {"job_id": "job-retire-1", "request_id": "exec-retire-1", "extra_prompt": "different"},
            )
        assert exc_info.value.reason == "admission_conflict"
        assert sid not in authority.sessions

        # Terminal recover poll must also answer cleanly and leave the cron session retired.
        rec = await session_cron.operation(
            authority, "recover",
            {"job_id": "job-retire-1", "request_id": "exec-retire-1", "extra_prompt": None},
        )
        assert rec["status"] == "terminal"
        assert rec["session_id"] == sid
        assert sid not in authority.sessions

        # Age ended_at and RAM updated_at past 24h WITHOUT calling _save_entry:
        # demotion must handle the validated RAM-only cron route directly.
        old_ts = time.time() - 90000
        old_dt = datetime.fromtimestamp(old_ts)
        raw_holder(db)._write_sql("UPDATE sessions SET ended_at=? WHERE id=?", (old_ts, sid))
        with runner.session_store._lock:
            entry = runner.session_store._entries[route]
            entry.updated_at = old_dt
            source = entry.origin
        assert source is not None

        assert runner.session_store.demote_cold_local_routes(86400) == 1
        assert route not in runner.session_store._entries

        # Post-demotion terminal recover republishes a RAM-only entry and retires authority.sessions;
        # the next cold sweep must demote that rehydrated RAM-only entry back to cold cleanly.
        rec2 = await session_cron.operation(
            authority, "recover",
            {"job_id": "job-retire-1", "request_id": "exec-retire-1", "extra_prompt": None},
        )
        assert rec2["status"] == "terminal"
        assert sid not in authority.sessions
        with runner.session_store._lock:
            runner.session_store._entries[route].updated_at = old_dt
        assert runner.session_store.demote_cold_local_routes(86400) == 1
        assert route not in runner.session_store._entries

        # First-touch resume promotes the exact same session_id with zero admission_conflict.
        promoted = runner.session_store.get_or_create_session(source)
        assert promoted.session_id == sid
    finally:
        runner.session_store.close_all_db_handles()
        db.close()
        close_stores_under(tmp_path)


@pytest.mark.asyncio
async def test_cron_refused_first_admission_ends_session_and_retires(tmp_path, monkeypatch):
    """If the admission gate refuses a freshly created cron session after creation commits,
    rollback must end the unadmitted row (cron_suppressed) and retire authority.sessions so it
    can age into cold storage."""
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from gateway.session_authority import AuthorityRefusal
    from gateway import session_cron
    from persistence_assembly import open_persistence, profile_scope

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_BASE_HOME", str(tmp_path))
    import gateway.run as gw
    monkeypatch.setattr(gw, "_hermes_home", tmp_path)

    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
    runner._init_session_store()
    db = open_persistence(profile_scope(home=tmp_path))
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="owner", persistence=db)

    fake_job = {
        "id": "job-refuse-1",
        "name": "Refused Cron",
        "prompt": "ping",
        "model": "fixture-model",
        "enabled": True,
        "no_agent": False,
    }
    from gateway.session_authority import GateRefusal
    monkeypatch.setattr("cron.jobs.get_job", lambda jid: fake_job if jid == "job-refuse-1" else None)
    monkeypatch.setattr(authority, "gate_refusal", lambda: GateRefusal("runtime_draining"))

    try:
        with pytest.raises(AuthorityRefusal) as exc_info:
            await session_cron.operation(
                authority, "submit",
                {"job_id": "job-refuse-1", "request_id": "exec-refuse-1", "extra_prompt": None},
            )
        assert exc_info.value.reason == "runtime_draining"
        assert not authority.sessions

        # Exactly one local cron route was created; its session row must be ended cron_suppressed.
        assert len(runner.session_store._entries) == 1
        route, entry = next(iter(runner.session_store._entries.items()))
        row = db.sessions.get(entry.session_id)
        assert row is not None
        assert row.ended_at is not None
        assert row.end_reason == "cron_suppressed"

        old_ts = time.time() - 90000
        raw_holder(db)._write_sql("UPDATE sessions SET ended_at=? WHERE id=?", (old_ts, entry.session_id))
        with runner.session_store._lock:
            entry.updated_at = datetime.fromtimestamp(old_ts)
        assert runner.session_store.demote_cold_local_routes(86400) == 1
        assert route not in runner.session_store._entries
    finally:
        runner.session_store.close_all_db_handles()
        db.close()
        close_stores_under(tmp_path)


@pytest.mark.asyncio
async def test_cron_compression_live_sync_and_failed_sync_recovery(tmp_path, monkeypatch):
    """(a) When a cron job compresses mid-run, RAM, hot SQLite, and sessions.json mirror name
    the child immediately after drain retirement. (b) If the live sync fails transiently once,
    subsequent cron.status and viewer attach still succeed (no admission_conflict)."""
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import SessionActor, SessionRef
    from gateway import session_cron
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage
    from persistence_assembly import open_persistence, profile_scope
    from tests.waiting import async_wait_until

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_BASE_HOME", str(tmp_path))
    import gateway.run as gw
    monkeypatch.setattr(gw, "_hermes_home", tmp_path)

    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
    runner._init_session_store()
    db = open_persistence(profile_scope(home=tmp_path))
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="owner", persistence=db)

    fake_job = {
        "id": "job-comp-1",
        "name": "Compressing Cron",
        "prompt": "ping",
        "model": "fixture-model",
        "enabled": True,
        "no_agent": False,
    }
    monkeypatch.setattr("cron.jobs.get_job", lambda jid: fake_job if jid == "job-comp-1" else None)

    children: dict[str, str] = {}

    def _compressing_run_job(job, *, execution_id=None, extra_prompt=None, cancel_event=None):
        exec_ctx = session_cron.current_execution()
        assert exec_ctx is not None
        _, sid, _, _ = exec_ctx
        child_id = f"20261210_030000_c{len(children) + 1}"
        children[sid] = child_id
        assert db.coordination.try_acquire_compression_lock(session_id=sid, holder=f"h-{child_id}", ttl_seconds=60)
        db.lineage.publish_compression_child(
            SessionId(sid),
            CompressionChild(session_id=SessionId(child_id), source="cron", system_prompt="p"),
            [NewMessage.from_live({"role": "user", "content": "summary"})],
            compression_lock_holder=f"h-{child_id}",
        )
        db.sessions.end(SessionId(child_id), reason="cron_complete")
        return (True, "compressed-ok", "compressed-ok", None)

    monkeypatch.setattr("cron.scheduler.run_job", _compressing_run_job)

    try:
        # (a) Normal live sync: RAM + hot SQLite + sessions.json mirror name child immediately.
        sub1 = await session_cron.operation(
            authority, "submit",
            {"job_id": "job-comp-1", "request_id": "exec-comp-1", "extra_prompt": None},
        )
        sid1 = sub1["session_id"]
        route1 = f"agent:main:local:dm:{sid1}"
        await async_wait_until(
            lambda: sid1 not in authority.sessions and sid1 in authority.retired_local,
            timeout=10,
            what="compressed cron 1 to retire",
        )
        child1 = children[sid1]
        assert runner.session_store._entries[route1].session_id == child1
        raw1 = db.routing.load_routing_entry(route1, routing_scope=runner.session_store._routing_scope())
        assert raw1 is not None and json.loads(raw1)["session_id"] == child1
        mirror1 = json.loads((tmp_path / "sessions" / "sessions.json").read_text())
        assert mirror1[route1]["session_id"] == child1

        # (b) Transient sync failure: hot entry stays on parent when drain retires;
        # status and attach must reconcile the compression ancestor cleanly (0 admission_conflict).
        orig_repoint = runner.session_store.repoint_local_lineage_target
        failed_once = {"done": False}

        def _fail_once(*args, **kwargs):
            if not failed_once["done"]:
                failed_once["done"] = True
                raise RuntimeError("transient route sync failure")
            return orig_repoint(*args, **kwargs)

        monkeypatch.setattr(runner.session_store, "repoint_local_lineage_target", _fail_once)
        sub2 = await session_cron.operation(
            authority, "submit",
            {"job_id": "job-comp-1", "request_id": "exec-comp-2", "extra_prompt": None},
        )
        sid2, aid2 = sub2["session_id"], sub2["admission_id"]
        route2 = f"agent:main:local:dm:{sid2}"
        await async_wait_until(
            lambda: sid2 not in authority.sessions and sid2 in authority.retired_local,
            timeout=10,
            what="compressed cron 2 to retire after failed sync",
        )
        child2 = children[sid2]
        assert failed_once["done"] is True
        assert runner.session_store._entries[route2].session_id == sid2  # still stale parent!

        # Set a hot override before status/attach to prove restore preserves route overrides.
        with runner.session_store._lock:
            runner.session_store._entries[route2].yolo = True

        st2 = await session_cron.operation(authority, "status", {"session_id": sid2, "admission_id": aid2})
        assert st2["status"] == "terminal"
        assert sid2 not in authority.sessions
        assert runner.session_store._entries[route2].session_id == child2
        assert runner.session_store._entries[route2].yolo is True

        viewer = SessionActor("operator", "default", frozenset({"session:read", "session:operator"}), "viewer-comp")
        snap = await authority.attach(viewer, SessionRef("default", sid2))
        assert runner.session_store._entries[route2].session_id == child2
        await authority.detach(viewer, snap.subscription_id)
        assert sid2 not in authority.sessions
    finally:
        runner.session_store.close_all_db_handles()
        db.close()
        close_stores_under(tmp_path)


@pytest.mark.asyncio
@pytest.mark.parametrize("leave_mode", ["plain", "explicit_close", "dropped_socket"])
async def test_watched_cron_session_stays_until_viewer_detaches_then_retires(tmp_path, monkeypatch, leave_mode):
    """A viewer attached to a cron session pins it in authority.sessions after the drain exits;
    all three last-viewer leave paths (plain detach, explicit close with end_reason, and dropped
    socket orphaned=True) must retire the finished unwatched cron session."""
    import asyncio
    import threading
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import SessionActor, SessionRef
    from gateway import session_cron
    from persistence_assembly import open_persistence, profile_scope
    from tests.waiting import async_wait_until

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_BASE_HOME", str(tmp_path))
    import gateway.run as gw
    monkeypatch.setattr(gw, "_hermes_home", tmp_path)

    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
    runner._init_session_store()
    db = open_persistence(profile_scope(home=tmp_path))
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="owner", persistence=db)

    fake_job = {
        "id": "job-watch-1",
        "name": "Watch Test Cron",
        "prompt": "ping",
        "model": "fixture-model",
        "enabled": True,
        "no_agent": False,
    }
    monkeypatch.setattr("cron.jobs.get_job", lambda jid: fake_job if jid == "job-watch-1" else None)

    started = threading.Event()
    release = threading.Event()

    def _blocking_run_job(job, *, execution_id=None, extra_prompt=None, cancel_event=None):
        exec_ctx = session_cron.current_execution()
        assert exec_ctx is not None
        _, sid, _, _ = exec_ctx
        started.set()
        release.wait(timeout=10)
        db.sessions.end(SessionId(sid), reason="cron_complete")
        return (True, "done", "done", None)

    monkeypatch.setattr("cron.scheduler.run_job", _blocking_run_job)

    try:
        sub = await session_cron.operation(
            authority, "submit",
            {"job_id": "job-watch-1", "request_id": f"exec-watch-{leave_mode}", "extra_prompt": None},
        )
        sid = sub["session_id"]
        aid = sub["admission_id"]
        await async_wait_until(started.is_set, timeout=10, what="cron run to start")

        drain_task = authority.sessions[sid].task
        assert drain_task is not None

        viewer = SessionActor(
            "operator", "default",
            frozenset({"session:read", "session:operator"}), "viewer-1",
        )
        snap = await authority.attach(viewer, SessionRef("default", sid))
        release.set()

        # Wait for the drain task itself to exit before asserting viewer pinning.
        await asyncio.wait_for(drain_task, timeout=10)
        assert db.admissions.get(admission_id=aid).status == "terminal"
        assert sid in authority.sessions

        if leave_mode == "plain":
            await authority.detach(viewer, snap.subscription_id)
        elif leave_mode == "explicit_close":
            await authority.detach(viewer, snap.subscription_id, end_reason="tui_shutdown")
        else:
            await authority.detach(viewer, snap.subscription_id, orphaned=True)

        assert sid not in authority.sessions
        assert sid in authority.retired_local
    finally:
        release.set()
        runner.session_store.close_all_db_handles()
        db.close()
        close_stores_under(tmp_path)


def test_compressed_local_automation_route_repoints_and_demotes_cold(tmp_path, monkeypatch):
    """Managed kanban/cron workers advance the local receipt + scope='' on compression without
    repointing hot SessionStore._entries[route]. Cold demotion must reconcile a stale lineage
    ancestor to its validated ended tip, preserve distinct post-seed mutable overrides, and store
    the tip in cold."""
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage

    store, home = _make_store(tmp_path, monkeypatch)
    try:
        db = store.persistence
        assert db is not None
        route, source, entry, _ = _seed_local_automation_route(
            store, db,
            owner_sid="loc-comp-1",
            source_kind="kanban",
            ended_ago_s=90000.0,
        )
        owner_sid = entry.session_id
        # Apply distinct hot overrides AFTER seeding (different from creation receipt defaults!).
        with store._lock:
            entry.yolo = True
            entry.model_override = {"model": "gemini-4-neon", "provider": "vertex"}
            entry.prompt_pin = dict(_SAMPLE_PIN)
            entry.metadata = {"terminal_cwd": "/tmp/kanban-hot-override"}
        store._save_entry(route)

        # Reopen root so publish_compression_child can rotate a 2-hop lineage: root -> mid -> tip
        raw_holder(db)._write_sql("UPDATE sessions SET ended_at=NULL, end_reason=NULL WHERE id=?", (owner_sid,))
        mid = "20261208_100000_mid001"
        tip = "20261208_110000_tip002"
        assert db.coordination.try_acquire_compression_lock(session_id=owner_sid, holder="h1", ttl_seconds=60)
        db.lineage.publish_compression_child(
            SessionId(owner_sid),
            CompressionChild(session_id=SessionId(mid), source="kanban", system_prompt="p"),
            [NewMessage.from_live({"role": "user", "content": "summary 1"})],
            compression_lock_holder="h1",
        )
        assert db.coordination.try_acquire_compression_lock(session_id=mid, holder="h2", ttl_seconds=60)
        db.lineage.publish_compression_child(
            SessionId(mid),
            CompressionChild(session_id=SessionId(tip), source="kanban", system_prompt="p"),
            [NewMessage.from_live({"role": "user", "content": "summary 2"})],
            compression_lock_holder="h2",
        )
        # End the tip >24h ago while hot SessionStore._entries still points at stale owner_sid!
        db.sessions.end(SessionId(tip), reason="ws_orphan_reap")
        old_end = time.time() - 90000
        raw_holder(db)._write_sql("UPDATE sessions SET ended_at=? WHERE id=?", (old_end, tip))

        assert store._entries[route].session_id == owner_sid  # stale pre-compression ancestor

        # Cold demotion reconciles owner_sid -> tip and demotes in the same pass!
        assert store.demote_cold_local_routes(86400) == 1
        assert route not in store._entries

        # Cold row must store the rotated tip (so O(1) lookup by tip hits) and all hot overrides.
        assert store._cold_owner_key_for_session_id(tip) == route
        cold_entry = store.peek_cold_local_entry(route, expected_session_id=tip, fail_closed=True)
        assert cold_entry is not None
        assert cold_entry.session_id == tip
        assert cold_entry.yolo is True
        assert cold_entry.model_override == {"model": "gemini-4-neon", "provider": "vertex"}
        assert cold_entry.prompt_pin == _SAMPLE_PIN
        assert cold_entry.metadata == {"terminal_cwd": "/tmp/kanban-hot-override"}

        # First-touch promotion restores tip + all hot overrides cleanly.
        promoted = store.get_or_create_session(source)
        assert promoted.session_id == tip
        assert promoted.yolo is True
        assert promoted.model_override == {"model": "gemini-4-neon", "provider": "vertex"}
        assert promoted.prompt_pin == _SAMPLE_PIN
        assert promoted.metadata == {"terminal_cwd": "/tmp/kanban-hot-override"}
    finally:
        store.close_all_db_handles()
        close_stores_under(home)


def test_compressed_split_state_ram_tip_stale_sql_demotes_cold(tmp_path, monkeypatch):
    """If RAM already names the validated compression tip (e.g., from restore or failed save)
    while hot SQLite + baseline still name the parent, both repoint_local_lineage_target and
    demote_cold_local_routes must reconcile and demote without an intervening full save."""
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage

    store, home = _make_store(tmp_path, monkeypatch)
    try:
        db = store.persistence
        assert db is not None
        route, _, entry, _ = _seed_local_automation_route(
            store, db,
            owner_sid="loc-split-1",
            source_kind="kanban",
            ended_ago_s=90000.0,
        )
        owner_sid = entry.session_id
        raw_holder(db)._write_sql("UPDATE sessions SET ended_at=NULL, end_reason=NULL WHERE id=?", (owner_sid,))
        tip = "20261209_150000_splittip"
        assert db.coordination.try_acquire_compression_lock(session_id=owner_sid, holder="h1", ttl_seconds=60)
        db.lineage.publish_compression_child(
            SessionId(owner_sid),
            CompressionChild(session_id=SessionId(tip), source="kanban", system_prompt="p"),
            [NewMessage.from_live({"role": "user", "content": "summary"})],
            compression_lock_holder="h1",
        )
        db.sessions.end(SessionId(tip), reason="ws_orphan_reap")
        raw_holder(db)._write_sql("UPDATE sessions SET ended_at=? WHERE id=?", (time.time() - 90000, tip))

        # Mutate ONLY RAM to tip (simulating publish_local_session:323 or failed save),
        # leaving hot SQLite & _routing_baseline naming stale owner_sid.
        with store._lock:
            store._entries[route].session_id = tip
        raw_before = db.routing.load_routing_entry(route, routing_scope=store._routing_scope())
        assert raw_before is not None and json.loads(raw_before)["session_id"] == owner_sid

        assert store.demote_cold_local_routes(86400) == 1
        assert route not in store._entries
        assert store._cold_owner_key_for_session_id(tip) == route
    finally:
        store.close_all_db_handles()
        close_stores_under(home)


def test_session_reset_edge_does_not_leak_prereset_overrides_to_cold(tmp_path, monkeypatch):
    """When a lineage advances across a session_reset edge (not compression), reconciling a stale
    pre-reset hot entry during cold demotion must NOT carry pre-reset yolo, prompt_pin, metadata,
    or counters onto the reset child's cold row."""
    from persistence.sqlite.conversation._store.local_lineage import advance_local_target

    store, home = _make_store(tmp_path, monkeypatch)
    try:
        db = store.persistence
        assert db is not None
        route, _, entry, _ = _seed_local_automation_route(
            store, db,
            owner_sid="loc-reset-1",
            source_kind="kanban",
            ended_ago_s=90000.0,
        )
        owner_sid = entry.session_id
        # Give stale pre-reset hot entry distinct overrides and counters.
        with store._lock:
            entry.yolo = True
            entry.prompt_pin = dict(_SAMPLE_PIN)
            entry.metadata = {"terminal_cwd": "/tmp/prereset-secret"}
            entry.input_tokens = 1700
        store._save_entry(route)

        # Create a session_reset child (root ended with session_reset, NOT compression).
        raw_holder(db)._write_sql(
            "UPDATE sessions SET ended_at=?, end_reason='session_reset' WHERE id=?",
            (time.time() - 100000, owner_sid),
        )
        reset_tip = "20261209_160000_resettip"
        now_old = time.time() - 95000
        assert entry.origin is not None
        raw_holder(db)._write_sql(
            "INSERT INTO sessions(id, source, user_id, chat_id, session_key, parent_session_id, "
            "model_config, started_at, ended_at, end_reason) VALUES(?, 'kanban', ?, ?, ?, ?, ?, ?, ?, 'ws_orphan_reap')",
            (
                reset_tip, entry.origin.user_id, owner_sid, route, owner_sid,
                json.dumps({"_reset_from": owner_sid}), now_old, time.time() - 90000,
            ),
        )
        # Advance local receipt & scope='' via the real local_lineage helper (producing a reset edge).
        raw_holder(db)._execute_write(lambda conn: advance_local_target(conn, owner_sid, reset_tip))

        assert store._entries[route].session_id == owner_sid  # stale pre-reset hot entry

        assert store.demote_cold_local_routes(86400) == 1
        assert route not in store._entries

        cold_entry = store.peek_cold_local_entry(route, expected_session_id=reset_tip, fail_closed=True)
        assert cold_entry is not None
        assert cold_entry.session_id == reset_tip
        assert not cold_entry.yolo
        assert cold_entry.prompt_pin is None
        assert cold_entry.metadata == {}
        assert cold_entry.input_tokens == 0
    finally:
        store.close_all_db_handles()
        close_stores_under(home)


def test_compressed_route_with_open_or_recent_tip_stays_hot(tmp_path, monkeypatch):
    """A stale-ancestor route whose rotated compression tip is still open or ended <24h ago
    must NOT be demoted early based on the compressed ancestor's older ended_at."""
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage

    store, home = _make_store(tmp_path, monkeypatch)
    try:
        db = store.persistence
        assert db is not None
        route, _, entry, _ = _seed_local_automation_route(
            store, db,
            owner_sid="loc-comp-open",
            source_kind="kanban",
            ended_ago_s=90000.0,
        )
        owner_sid = entry.session_id
        raw_holder(db)._write_sql("UPDATE sessions SET ended_at=NULL, end_reason=NULL WHERE id=?", (owner_sid,))
        tip = "20261209_120000_tipopen"
        assert db.coordination.try_acquire_compression_lock(session_id=owner_sid, holder="h1", ttl_seconds=60)
        db.lineage.publish_compression_child(
            SessionId(owner_sid),
            CompressionChild(session_id=SessionId(tip), source="kanban", system_prompt="p"),
            [NewMessage.from_live({"role": "user", "content": "summary"})],
            compression_lock_holder="h1",
        )
        # Age compressed parent to 48h ago while tip is still OPEN.
        raw_holder(db)._write_sql("UPDATE sessions SET ended_at=? WHERE id=?", (time.time() - 172800, owner_sid))
        assert store.demote_cold_local_routes(86400) == 0
        assert route in store._entries

        # Now end tip 1 hour ago (<24h): must STILL stay hot.
        db.sessions.end(SessionId(tip), reason="ws_orphan_reap")
        raw_holder(db)._write_sql("UPDATE sessions SET ended_at=? WHERE id=?", (time.time() - 3600, tip))
        assert store.demote_cold_local_routes(86400) == 0
        assert route in store._entries
    finally:
        store.close_all_db_handles()
        close_stores_under(home)


def test_repoint_local_lineage_target_preserves_updated_at_and_overrides(tmp_path, monkeypatch):
    """repoint_local_lineage_target updates RAM, hot SQLite, and sessions.json mirror to a real
    compression tip without bumping updated_at or clobbering overrides, and enforces expected_epoch."""
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage

    store, home = _make_store(tmp_path, monkeypatch)
    try:
        db = store.persistence
        assert db is not None
        route, _, entry, _ = _seed_local_automation_route(
            store, db,
            owner_sid="loc-repoint-1",
            source_kind="kanban",
            ended_ago_s=90000.0,
            yolo=True,
            metadata={"terminal_cwd": "/tmp/repoint"},
        )
        owner_sid = entry.session_id
        orig_updated_at = entry.updated_at
        raw_holder(db)._write_sql("UPDATE sessions SET ended_at=NULL, end_reason=NULL WHERE id=?", (owner_sid,))
        tip = "20261210_010000_tiprep"
        assert db.coordination.try_acquire_compression_lock(session_id=owner_sid, holder="h1", ttl_seconds=60)
        db.lineage.publish_compression_child(
            SessionId(owner_sid),
            CompressionChild(session_id=SessionId(tip), source="kanban", system_prompt="p"),
            [NewMessage.from_live({"role": "user", "content": "summary"})],
            compression_lock_holder="h1",
        )
        status = db.bindings.local_binding_status(owner_sid, route=route)
        assert status.kind == "valid" and status.target_id == tip

        # Mismatched expected_session_id -> CAS no-op
        assert store.repoint_local_lineage_target(route, "wrong-sid", tip) is None
        assert store._entries[route].session_id == owner_sid

        # Stale expected_epoch after concurrent route mutation -> CAS no-op
        with store._lock:
            stale_epoch = store._lazy("_route_epochs", dict).get(route, 0)
            store._bump_route_epoch_locked(route)
        assert store.repoint_local_lineage_target(
            route, owner_sid, tip, lineage=status.lineage, expected_epoch=stale_epoch,
        ) is None
        assert store._entries[route].session_id == owner_sid

        # Valid repoint -> updates RAM + hot SQLite + sessions.json mirror, preserves updated_at & overrides
        res = store.repoint_local_lineage_target(route, owner_sid, tip, lineage=status.lineage)
        assert res is not None
        repointed_entry, _, repointed_dict = res
        assert repointed_entry.session_id == tip
        assert repointed_entry.updated_at == orig_updated_at
        assert repointed_entry.yolo is True
        assert repointed_entry.metadata == {"terminal_cwd": "/tmp/repoint"}
        assert repointed_dict["session_id"] == tip

        raw_hot = db.routing.load_routing_entry(route, routing_scope=store._routing_scope())
        assert raw_hot is not None and json.loads(raw_hot)["session_id"] == tip
        mirror = json.loads((home / "sessions" / "sessions.json").read_text())
        assert mirror[route]["session_id"] == tip
    finally:
        store.close_all_db_handles()
        close_stores_under(home)


def test_settled_managed_worker_compression_repoints_hot_route_and_isolates_failures(tmp_path, monkeypatch):
    """When a managed worker compresses mid-turn, _settled_session_usage repoints RAM, hot SQLite,
    and sessions.json mirror immediately; a route-save error must NEVER drop the accepted result."""
    from types import SimpleNamespace
    from gateway.session_managed_worker import _settled_session_usage
    from gateway.session_persistence import _RoutingJournalError
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage

    store, home = _make_store(tmp_path, monkeypatch)
    try:
        db = store.persistence
        assert db is not None
        route, _, entry, _ = _seed_local_automation_route(
            store, db,
            owner_sid="loc-mw-comp",
            source_kind="kanban",
            ended_ago_s=90000.0,
            yolo=True,
        )
        owner_sid = entry.session_id
        orig_updated_at = entry.updated_at
        raw_holder(db)._write_sql("UPDATE sessions SET ended_at=NULL, end_reason=NULL WHERE id=?", (owner_sid,))
        tip = "20261210_020000_mwtip"
        assert db.coordination.try_acquire_compression_lock(session_id=owner_sid, holder="h1", ttl_seconds=60)
        db.lineage.publish_compression_child(
            SessionId(owner_sid),
            CompressionChild(session_id=SessionId(tip), source="kanban", system_prompt="p"),
            [NewMessage.from_live({"role": "user", "content": "summary"})],
            compression_lock_holder="h1",
        )
        raw_holder(db)._write_sql(
            "INSERT INTO worker_executions(execution_id, session_id, kind, owner_epoch, generation, "
            "status, adoption_digest, last_sequence) VALUES(?, ?, ?, ?, ?, ?, ?, ?)",
            ("exec-mw-1", tip, "kanban", 1, 1, "terminal", "digest-1", 1),
        )
        fake_auth = SimpleNamespace(
            persistence=db,
            runner=SimpleNamespace(session_store=store),
        )

        # (a) Route save error (_RoutingJournalError) must NOT fail settlement!
        orig_repoint = store.repoint_local_lineage_target
        monkeypatch.setattr(
            store, "repoint_local_lineage_target",
            lambda *a, **kw: (_ for _ in ()).throw(_RoutingJournalError("journal changed")),
        )
        usage_err = _settled_session_usage(
            fake_auth, owner_sid, {"model": "test-model"}, execution_id="exec-mw-1", route=route,
        )
        assert "session_usage" in usage_err

        # (b) Normal settlement repoints RAM + hot SQLite + sessions.json mirror immediately.
        monkeypatch.setattr(store, "repoint_local_lineage_target", orig_repoint)
        usage = _settled_session_usage(
            fake_auth, owner_sid, {"model": "test-model"}, execution_id="exec-mw-1", route=route,
        )
        assert "session_usage" in usage
        assert store._entries[route].session_id == tip
        assert store._entries[route].updated_at == orig_updated_at
        assert store._entries[route].yolo is True
        raw_hot = db.routing.load_routing_entry(route, routing_scope=store._routing_scope())
        assert raw_hot is not None and json.loads(raw_hot)["session_id"] == tip
        mirror = json.loads((home / "sessions" / "sessions.json").read_text())
        assert mirror[route]["session_id"] == tip
    finally:
        store.close_all_db_handles()
        close_stores_under(home)
