"""Cross-profile ``session_search`` reads under one process serving several profiles (#87779).

A secondary profile's turn must not read another profile's transcripts by naming it; the default
(root) profile keeps cross-profile reads so its ``@session:<profile>/<id>`` links resolve.
"""

import json
import os
from contextlib import nullcontext
from pathlib import Path

import pytest

from agent import safe_worker_policy
from agent.runtime_scope import bind_profile_scope
from gateway.session_policy import _ACTIVE_POLICY, SURFACES, LocalSessionPolicy
from hermes_cli.config_backend import ConfigBackendUnavailable
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session
from tools.session_search_tool import _allows_cross_profile, session_search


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


_FOREIGN_EVA = ({"profile": "eva"}, {"query": "marker", "profile": "eva"}, {"session_id": "s_eva", "profile": "eva"},
                {"session_id": "eva/s_eva"}, {"session_id": "s_eva", "profile": "eva", "around_message_id": 1},
                {"session_id": "s_eva", "profile": "eva", "query": "marker"})


def _set(home: Path, text: str) -> None:
    (home / "config.yaml").write_text(text, encoding="utf-8")


def _assert_refused(result: dict, leaked: str) -> None:
    assert result["success"] is False, result
    assert leaked not in json.dumps(result) and "session_search.allow_cross_profile" in result["error"]


def test_opted_out_profile_is_neither_read_nor_reads(two_profiles):
    # #161102: the private profile's own setting stops the default agent and the operator's local sessions.
    root, eva = two_profiles
    _set(eva, "session_search:\n  allow_cross_profile: false\n")
    for kwargs in _FOREIGN_EVA:
        _assert_refused(_as(root, **kwargs), "eva own marker")
        _assert_refused(_as(root, launched_from="gui", **kwargs), "eva own marker")
    _assert_refused(_as(eva, launched_from="gui", session_id="default/s_owner"), "owner secret marker")
    # Its own history stays searchable, also when it names itself.
    for kwargs in ({"query": "marker"}, {"session_id": "s_eva"}, {"session_id": "eva/s_eva"}):
        result = _as(eva, launched_from="gui", **kwargs)
        assert result["success"] is True and "eva own marker" in json.dumps(result).replace(">>>", "").replace("<<<", "")


def test_opt_out_on_the_default_profile_stops_its_own_reads(two_profiles):
    root, eva = two_profiles
    _set(root, "session_search:\n  allow_cross_profile: false\n")
    for kwargs in _FOREIGN_EVA:
        _assert_refused(_as(root, **kwargs), "eva own marker")
    _assert_refused(_as(eva, launched_from="gui", session_id="default/s_owner"), "owner secret marker")


@pytest.mark.parametrize("config", [
    "session_search: [broken\n", "- not\n- a mapping\n", "[]\n", "session_search: off\n",
    "session_search:\n  allow_cross_profile:\n", 'session_search:\n  allow_cross_profile: "no"\n',
    "session_search:\n  allow_cross_profile: [false]\n", "session_search:\n  allow_cross_profile: {enabled: false}\n"])
@pytest.mark.parametrize("side", ["named", "calling"])
def test_unusable_setting_refuses_the_cross_profile_read(two_profiles, config, side):
    root, eva = two_profiles
    broken = eva if side == "named" else root
    _set(broken, config)
    before = sorted(broken.rglob("*"))
    assert _allows_cross_profile(broken) is False
    assert sorted(broken.rglob("*")) == before  # judging a profile leaves no copy of its broken file there
    _assert_refused(_as(root, session_id="eva/s_eva"), "eva own marker")


def test_config_that_cannot_be_opened_refuses_the_cross_profile_read(two_profiles):
    root, eva = two_profiles
    (eva / "config.yaml").unlink()
    (eva / "config.yaml").mkdir()  # an OSError on open for every user, root included
    _assert_refused(_as(root, session_id="eva/s_eva"), "eva own marker")


@pytest.mark.parametrize("config", [
    None, "", "session_search:\n", "session_search:\n  allow_cross_profile: true\n",
    'session_search:\n  allow_cross_profile: "true"\n'])
def test_unset_or_true_keeps_the_cross_profile_read(two_profiles, config):
    root, eva = two_profiles
    if config is None:
        (eva / "config.yaml").unlink()
    else:
        _set(eva, config)
    assert _as(root, session_id="eva/s_eva")["messages"][0]["content"] == "eva own marker"


@pytest.mark.parametrize("own, managed, allowed", [
    ("true", "session_search:\n  allow_cross_profile: false\n", False), ("true", "session_search: [broken\n", False),
    ("false", "session_search:\n  allow_cross_profile: true\n", True)])
def test_managed_config_decides_over_the_profiles(two_profiles, tmp_path, monkeypatch, own, managed, allowed):
    root, eva = two_profiles
    _set(eva, f"session_search:\n  allow_cross_profile: {own}\n")
    policy = tmp_path / "managed"
    policy.mkdir()
    _set(policy, managed)
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(policy))
    result = _as(root, session_id="eva/s_eva")
    if allowed:
        assert result["success"] is True
    else:
        _assert_refused(result, "eva own marker")


@pytest.mark.parametrize("session", ["managed worker", "--ignore-user-config"])
def test_calling_sessions_frozen_config_does_not_hide_the_opt_out(two_profiles, monkeypatch, session):
    root, eva = two_profiles
    if session == "managed worker":  # every ordinary config read returns the owner's snapshot
        monkeypatch.setattr(safe_worker_policy, "_policy",
                            safe_worker_policy._SafeWorkerPolicy(os.getpid(), False, False, "{}"))
    else:
        monkeypatch.setenv("HERMES_IGNORE_USER_CONFIG", "1")
    assert _as(root, session_id="eva/s_eva")["success"] is True
    _set(eva, "session_search:\n  allow_cross_profile: false\n")
    _assert_refused(_as(root, session_id="eva/s_eva"), "eva own marker")


@pytest.mark.parametrize("multiplexed", [True, False], ids=["multiplexed", "one profile"])
@pytest.mark.parametrize("side", ["named", "calling"])
@pytest.mark.parametrize("ref, own_env, allowed", [
    ("${env:XPROF_TEST}", "true", True), ("${XPROF_TEST}", "false", False), ("${XPROF_TEST}", None, False)])
def test_env_reference_takes_the_profiles_own_value(two_profiles, monkeypatch, multiplexed, side, ref, own_env, allowed):
    root, eva = two_profiles
    from agent import secret_scope
    monkeypatch.setattr(secret_scope, "_MULTIPLEX_ACTIVE", multiplexed)
    owner, other = (eva, root) if side == "named" else (root, eva)
    _set(owner, f"session_search:\n  allow_cross_profile: {ref}\n")
    if own_env is not None:
        (owner / ".env").write_text(f"XPROF_TEST={own_env}\n", encoding="utf-8")
    # The other profile's value must not decide; the launch profile's is in the process environment too.
    (other / ".env").write_text("XPROF_TEST=true\n", encoding="utf-8")
    if side == "named":
        monkeypatch.setenv("XPROF_TEST", "true")
    result = _as(root, session_id="eva/s_eva")
    if allowed:
        assert result["messages"][0]["content"] == "eva own marker"
    else:
        _assert_refused(result, "eva own marker")


def test_managed_env_reference_is_not_answered_by_the_profile(two_profiles, tmp_path, monkeypatch):
    root, eva = two_profiles
    _set(eva, "session_search:\n  allow_cross_profile: ${XPROF_TEST}\n")
    (eva / ".env").write_text("XPROF_TEST=true\n", encoding="utf-8")
    policy = tmp_path / "managed"
    policy.mkdir()
    _set(policy, "session_search:\n  allow_cross_profile: ${XPROF_TEST}\n")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(policy))
    assert _allows_cross_profile(eva) is False  # on its own: the tool stops at the calling profile's refusal
    _assert_refused(_as(root, session_id="eva/s_eva"), "eva own marker")


@pytest.mark.parametrize("bound", [True, False], ids=["secret scope bound", "home override only"])
@pytest.mark.parametrize("process, own, allowed", [("false", "true", False), ("true", "false", True)])
def test_managed_env_reference_takes_the_process_value_in_a_profiles_turn(
        two_profiles, tmp_path, monkeypatch, bound, process, own, allowed):
    root, eva = two_profiles
    for home in (root, eva):
        (home / ".env").write_text(f"XPROF_TEST={own}\n", encoding="utf-8")
    monkeypatch.setenv("XPROF_TEST", process)
    policy = tmp_path / "managed"
    policy.mkdir()
    _set(policy, "session_search:\n  allow_cross_profile: ${XPROF_TEST}\n")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(policy))
    with bind_profile_scope(eva, hydrate_secrets=False, defer_terminal=True) if bound else nullcontext():
        result = _as(eva, launched_from="gui", session_id="default/s_owner")
    if allowed:
        assert result["messages"][0]["content"] == "owner secret marker"
    else:
        _assert_refused(result, "owner secret marker")


def test_unknown_profile_name_is_reported_before_any_config_is_read(two_profiles, monkeypatch):
    # A remote config backend would fetch, retry and keep polling a profile that does not exist.
    root, _eva = two_profiles
    reads = []

    def unavailable(path):
        reads.append(Path(path).parent)
        raise ConfigBackendUnavailable("config service unreachable")

    monkeypatch.setattr("tools.session_search_tool.read_config_doc", unavailable)
    result = _as(root, session_id="s_eva", profile="evaa")
    assert result["success"] is False and "'evaa' does not exist" in result["error"] and reads == []
    _assert_refused(_as(root, session_id="eva/s_eva"), "eva own marker")
    assert reads
