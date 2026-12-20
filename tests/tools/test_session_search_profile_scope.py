"""Cross-profile ``session_search`` reads under one process serving several profiles (#87779).

A secondary profile's turn must not read another profile's transcripts by naming it; the default
(root) profile keeps cross-profile reads so its ``@session:<profile>/<id>`` links resolve.
"""

import json
from pathlib import Path

import pytest

from gateway.session_policy import _ACTIVE_POLICY, SURFACES, LocalSessionPolicy
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session
from tools.session_search_tool import session_search


def _seed(home: Path, sid: str, text: str) -> None:
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text("{}\n", encoding="utf-8")
    with open_persistence(profile_scope(home=home)) as db:
        seed_session(db, sid, "telegram")
        seed_messages(db, sid, {"role": "user", "content": text})


@pytest.fixture
def two_profiles(tmp_path, monkeypatch):
    root = tmp_path / ".hermes"
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(root))  # the multiplexer's launch home
    eva = root / "profiles" / "eva"
    _seed(root, "s_owner", "owner secret marker")
    _seed(eva, "s_eva", "eva own marker")
    from agent import secret_scope
    monkeypatch.setattr(secret_scope, "_MULTIPLEX_ACTIVE", True)
    return root, eva


def _as(home: Path, launched_from: str | None = None, **kwargs) -> dict:
    """``launched_from``: the frozen launch policy's source of a canonical local session's turn."""
    token = set_hermes_home_override(home)
    policy = _ACTIVE_POLICY.set(launched_from and LocalSessionPolicy(
        source=launched_from, platform=SURFACES.get(launched_from, launched_from), cwd=str(home), model="m", toolsets=(),
        config_json="{}", request_json="{}", terminal_json="{}"))
    try:
        return json.loads(session_search(**kwargs))
    finally:
        _ACTIVE_POLICY.reset(policy)
        reset_hermes_home_override(token)


def test_secondary_profile_cannot_read_another_profile(two_profiles):
    _root, eva = two_profiles
    for kwargs in ({"profile": "default"}, {"query": "secret", "profile": "default"},
                   {"session_id": "s_owner", "profile": "default"}, {"session_id": "default/s_owner"}):
        result = _as(eva, **kwargs)
        assert result["success"] is False, kwargs
        assert "owner secret marker" not in json.dumps(result) and "default profile" in result["error"]
    # A miss no longer nudges the model towards profile=.
    miss = _as(eva, session_id="s_owner")
    assert miss["success"] is False and "profile=" not in miss["error"]


@pytest.mark.parametrize("setting", ["false", '"false"', "bogus", "[]"])
def test_team_scope_is_not_permission_and_launch_home_cannot_opt_in(two_profiles, setting):
    root, eva = two_profiles
    (root / "config.yaml").write_text("session_search:\n  allow_cross_profile_reads: true\n")
    (eva / "config.yaml").write_text(
        f"session_search:\n  default_scope: all\n  allow_cross_profile_reads: {setting}\n"
    )
    for profile in (None, "all"):
        result = _as(eva, query="marker", profile=profile)
        assert result["success"] and {r["session_id"] for r in result["results"]} == {"s_eva"}
    for kwargs in ({"session_id": "@session:default/s_owner"},
                   {"session_id": "s_owner", "profile": "default", "around_message_id": 1}):
        assert _as(eva, **kwargs)["success"] is False


def test_opted_in_secondary_discovers_reads_and_scrolls_across_profiles(two_profiles):
    root, eva = two_profiles
    peer = root / "profiles" / "peer"
    _seed(peer, "s_peer", "peer marker")
    (eva / "config.yaml").write_text("session_search:\n  allow_cross_profile_reads: true\n  default_scope: all\n")
    for profile in (None, "all"):
        result = _as(eva, query="marker", profile=profile, limit=10)
        assert set(result["profiles_searched"]) == {"default", "eva", "peer"}
        hits = {r["profile"]: r for r in result["results"]}
        assert set(hits) == {"default", "eva", "peer"}
    for name, sid, marker in (("default", "s_owner", "owner secret marker"), ("peer", "s_peer", "peer marker")):
        assert hits[name]["link"] == f"@session:{name}/{sid}"
        for target in ({"session_id": sid, "profile": name}, {"session_id": hits[name]["link"]}):
            assert _as(eva, **target)["messages"][0]["content"] == marker
            scroll = _as(eva, around_message_id=hits[name]["match_message_id"], **target)
            assert scroll["mode"] == "scroll" and scroll["messages"][0]["content"] == marker
    assert _as(eva, query="marker", profile="default")["results"][0]["session_id"] == "s_owner"
    miss = _as(eva, session_id="s_owner")
    assert not miss["success"] and "profile=" in miss["error"]
    assert not _as(peer, session_id="eva/s_eva")["success"]  # opt-in belongs to the caller


def test_opt_in_honors_excluded_profiles(two_profiles):
    root, eva = two_profiles
    _seed(root / "profiles" / "peer", "s_peer", "peer marker")
    (eva / "config.yaml").write_text("session_search:\n  allow_cross_profile_reads: true\n  exclude_profiles: [default]\n")
    result = _as(eva, query="marker", profile="all")
    assert set(result["profiles_searched"]) == {"eva", "peer"}
    assert "owner secret marker" not in json.dumps(result)
    assert not _as(eva, profile="default", query="marker")["success"]
    assert not _as(eva, session_id="@session:default/s_owner")["success"]


def test_opt_in_and_exclusions_use_one_policy_snapshot(two_profiles, monkeypatch):
    from tools import session_search_tool as search

    _root, eva = two_profiles
    snapshots = iter([{"allow_cross_profile_reads": True, "exclude_profiles": ["default"]}, {}])
    monkeypatch.setattr(search, "_search_config", lambda: next(snapshots))
    assert not _as(eva, session_id="default/s_owner")["success"]


def test_secondary_profile_still_reads_itself(two_profiles):
    _root, eva = two_profiles
    for kwargs in ({"session_id": "s_eva"}, {"session_id": "s_eva", "profile": "eva"},
                   {"session_id": "eva/s_eva"}):
        result = _as(eva, **kwargs)
        assert result["success"] is True, (kwargs, result)
        assert result["messages"][0]["content"] == "eva own marker"


def test_operator_session_in_secondary_profile_keeps_cross_profile_reads(two_profiles):
    # The operator's own Desktop/TUI session: the All-profiles sidebar drags @session:<profile>/<id>
    # chips from any profile into any profile's composer.
    _root, eva = two_profiles
    for kwargs in ({"session_id": "default/s_owner"}, {"session_id": "s_owner", "profile": "default"}):
        result = _as(eva, launched_from="gui", **kwargs)
        assert result["success"] is True, (kwargs, result)
        assert result["messages"][0]["content"] == "owner secret marker"
    # An A2A peer's forwarded session is a canonical local session too, but not the operator's.
    peer = _as(eva, launched_from="a2a", session_id="default/s_owner")
    assert peer["success"] is False and "owner secret marker" not in json.dumps(peer)


def test_default_profile_keeps_cross_profile_reads(two_profiles):
    root, _eva = two_profiles
    for kwargs in ({"session_id": "s_eva", "profile": "eva"}, {"session_id": "eva/s_eva"}):
        result = _as(root, **kwargs)
        assert result["success"] is True, (kwargs, result)
        assert result["messages"][0]["content"] == "eva own marker"
    # A bare id that misses stays a miss (#106761), with the hint for the sanctioned form.
    miss = _as(root, session_id="s_eva")
    assert miss["success"] is False and "profile=" in miss["error"]


def test_standalone_secondary_profile_is_unchanged(two_profiles, monkeypatch):
    # A process launched for one profile only (no multiplexing, no routed scope) has no tenant
    # boundary to enforce: the explicit read behaves as before.
    _root, eva = two_profiles
    from agent import secret_scope
    monkeypatch.setattr(secret_scope, "_MULTIPLEX_ACTIVE", False)
    monkeypatch.setenv("HERMES_HOME", str(eva))
    result = json.loads(session_search(session_id="s_owner", profile="default"))
    assert result["success"] is True and result["messages"][0]["content"] == "owner secret marker"
