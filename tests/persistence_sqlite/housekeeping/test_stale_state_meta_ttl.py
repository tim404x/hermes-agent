"""Regression tests for state_meta TTL eviction/compaction (#163521), messages(session_id, active, compacted)
covering index (#163987), and single-transaction Turn-1 prompt + tool-pin persistence."""

from __future__ import annotations

import json

from persistence.authority.bindings import local_session_id
from persistence.sqlite.conversation._store.local import (
    POLICY_CONFIG_REF_PREFIX,
    POLICY_PREFIX,
    POLICY_SKILLS_REF_PREFIX,
    load_local_policy_receipt,
    rehydrate_local_policy_receipt,
)
from persistence.sqlite.conversation._store.sessions import (
    create_session,
    get_session,
    update_system_prompt,
    update_system_prompt_and_tool_names,
)
from persistence.sqlite.conversation._store.terminal import ADMISSION_PREFIX, RESULT_PREFIX
from persistence.sqlite.housekeeping._retirement import (
    apply_stale_state_meta_batch,
    collect_stale_state_meta_candidates,
    prune_stale_state_meta,
)
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder


def _seed_admission(conn, *, seq: int, admission_id: str, session_id: str, status: str = "terminal", payload: str = "{}"):
    conn.execute(
        "INSERT INTO session_admissions "
        "(seq, admission_id, request_id, principal_id, target_session_id, lineage_json, payload_json, payload_digest, intent, status, outcome, owner_epoch, generation) "
        "VALUES (?, ?, ?, 'local', ?, '[]', '{}', ?, 'queue', ?, 'completed', 1, 1)",
        (seq, admission_id, f"req-{admission_id}", session_id, f"dig-{admission_id}", status),
    )
    conn.execute(
        "INSERT INTO state_meta (key, value) VALUES (?, ?)",
        (RESULT_PREFIX + admission_id, payload),
    )


def test_messages_active_compacted_covering_index_exists(tmp_path):
    with open_persistence(profile_scope(home=tmp_path)) as handle:
        holder = raw_holder(handle)
        idxs = {
            row[0]
            for row in holder._read_all(
                "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='messages'"
            )
        }
        assert "idx_messages_session_active_compacted" in idxs


def test_prune_stale_state_meta_evicts_and_compacts_without_breaking_recovery(tmp_path):
    now = 1_800_000_000.0
    old_ts = now - 48 * 3600.0
    recent_ts = now - 3600.0
    big_result = json.dumps({
        "result": {
            "final_response": "exact-reply",
            "completed": True,
            "messages": [{"role": "assistant", "content": "x" * 10000}],
        }
    })
    big_policy = lambda sid, req: json.dumps({
        "session_id": sid,
        "lineage": [sid],
        "request_id": req,
        "entry": {"session_id": sid},
        "policy": {"cwd": "/tmp", "skills_prompt": "S" * 50000, "config_json": "C" * 5000},
    })

    with open_persistence(profile_scope(home=tmp_path)) as handle:
        holder = raw_holder(handle)
        create_session(holder, "old-oneshot", "oneshot")
        create_session(holder, "old-cron-clean", "cron")
        create_session(holder, "recent-cron", "cron")
        create_session(holder, "active-human", "telegram")
        create_session(holder, "open-webhook", "webhook")
        create_session(holder, "old-human", "desktop")

        def _seed(conn):
            conn.execute("UPDATE sessions SET started_at=?, last_activity_at=?, ended_at=? WHERE id='old-oneshot'", (old_ts, old_ts, old_ts))
            conn.execute("UPDATE sessions SET started_at=?, last_activity_at=?, ended_at=? WHERE id='old-cron-clean'", (old_ts, old_ts, old_ts))
            conn.execute("UPDATE sessions SET started_at=?, last_activity_at=?, ended_at=? WHERE id='recent-cron'", (recent_ts, recent_ts, recent_ts))
            conn.execute("UPDATE sessions SET started_at=?, last_activity_at=?, ended_at=NULL WHERE id='active-human'", (old_ts, recent_ts))
            conn.execute("UPDATE sessions SET started_at=?, last_activity_at=?, ended_at=NULL WHERE id='open-webhook'", (old_ts, old_ts))
            conn.execute("UPDATE sessions SET started_at=?, last_activity_at=?, ended_at=? WHERE id='old-human'", (old_ts, old_ts, old_ts))

            # 1. Expired terminal admission on clean ended finite worker -> EVICT
            _seed_admission(conn, seq=1, admission_id="adm-old-cron-clean", session_id="old-cron-clean", payload=big_result)
            # 2. Recent terminal admission on recent-cron -> KEEP intact
            _seed_admission(conn, seq=2, admission_id="adm-recent-cron", session_id="recent-cron", payload=big_result)
            # 3. Active non-terminal admission on old-oneshot -> KEEP BOTH its started and older terminal admissions!
            _seed_admission(conn, seq=3, admission_id="adm-started", session_id="old-oneshot", status="started", payload=big_result)
            _seed_admission(conn, seq=9, admission_id="adm-old-oneshot-busy", session_id="old-oneshot", status="terminal", payload=big_result)
            # 4. Open webhook terminal admission -> KEEP intact
            _seed_admission(conn, seq=4, admission_id="adm-webhook", session_id="open-webhook", payload=big_result)
            # 5. Long-lived human chat with 8 large terminal admissions -> COMPACT oldest 3 (keep final_response!), KEEP newest 5 intact
            for i in range(8):
                _seed_admission(conn, seq=10 + i, admission_id=f"adm-human-{i}", session_id="active-human", payload=big_result)
            # 6. Orphan admission result (no session_admissions row, no tombstone) -> EVICT
            conn.execute("INSERT INTO state_meta (key, value) VALUES (?, ?)", (RESULT_PREFIX + "adm-orphan", '{"x":1}'))
            # 7. Retired tombstone admission result (even 6 days old) -> KEEP until prune_retired_tombstones retires tombstone
            conn.execute("INSERT INTO state_meta (key, value) VALUES (?, ?)", (RESULT_PREFIX + "adm-retired-tomb", '{"x":1}'))
            conn.execute(
                "INSERT INTO state_meta (key, value) VALUES (?, ?)",
                (ADMISSION_PREFIX + "adm-retired-tomb", json.dumps({"admission_id": "adm-retired-tomb", "retired_at": old_ts})),
            )

            # Local policy receipts
            conn.execute("INSERT INTO state_meta (key, value) VALUES (?, ?)", (POLICY_PREFIX + "old-oneshot", big_policy("old-oneshot", "oneshot:1")))
            conn.execute("INSERT INTO state_meta (key, value) VALUES (?, ?)", (POLICY_PREFIX + "old-cron-clean", big_policy("old-cron-clean", "cron:2")))
            conn.execute("INSERT INTO state_meta (key, value) VALUES (?, ?)", (POLICY_PREFIX + "recent-cron", big_policy("recent-cron", "cron:1")))
            conn.execute("INSERT INTO state_meta (key, value) VALUES (?, ?)", (POLICY_PREFIX + "old-human", big_policy("old-human", "local:1")))
            conn.execute("INSERT INTO state_meta (key, value) VALUES (?, ?)", (POLICY_PREFIX + "ghost-orphan", big_policy("ghost-orphan", "oneshot:2")))

        holder._execute_write(_seed)

        touched = holder._execute_write(lambda conn: prune_stale_state_meta(conn, max_age_s=86400.0, keep_recent_per_session=5, now=now))
        assert touched > 0

        rows = dict(holder._read_all("SELECT key, value FROM state_meta"))
        # Deleted
        assert RESULT_PREFIX + "adm-old-cron-clean" not in rows
        assert RESULT_PREFIX + "adm-orphan" not in rows
        assert POLICY_PREFIX + "ghost-orphan" not in rows

        # Active long-lived human chat: oldest 3 COMPACTED (row still present with final_response, messages cleared!)
        for i in range(3):
            raw = rows[RESULT_PREFIX + f"adm-human-{i}"]
            parsed = json.loads(raw)
            assert parsed["result"]["final_response"] == "exact-reply"
            assert parsed["result"]["messages"] == []
            assert len(raw) < 1000
        for i in range(3, 8):
            assert len(rows[RESULT_PREFIX + f"adm-human-{i}"]) > 9000

        # Ended finite worker policy COMPACTED: skills_prompt & config_json deduplicated via *_ref!
        compacted_lp = json.loads(rows[POLICY_PREFIX + "old-cron-clean"])
        assert compacted_lp["session_id"] == "old-cron-clean"
        assert compacted_lp["entry"] == {"session_id": "old-cron-clean"}
        assert "skills_prompt" not in compacted_lp["policy"]
        assert "config_json" not in compacted_lp["policy"]
        ref_digest = compacted_lp["policy"]["config_json_ref"]
        skills_ref_digest = compacted_lp["policy"]["skills_prompt_ref"]
        assert isinstance(ref_digest, str) and len(ref_digest) == 64
        assert isinstance(skills_ref_digest, str) and len(skills_ref_digest) == 64
        assert rows[POLICY_CONFIG_REF_PREFIX + ref_digest] == "C" * 5000
        assert rows[POLICY_SKILLS_REF_PREFIX + skills_ref_digest] == "S" * 50000
        assert compacted_lp["policy"]["cwd"] == "/tmp"

        # Transparent rehydration restores BOTH config_json and skills_prompt losslessly!
        with holder._read_ctx() as conn:
            rehydrated = load_local_policy_receipt(conn, "old-cron-clean")
        assert rehydrated is not None
        assert rehydrated["policy"]["config_json"] == "C" * 5000
        assert rehydrated["policy"]["skills_prompt"] == "S" * 50000
        assert "config_json_ref" not in rehydrated["policy"]
        assert "skills_prompt_ref" not in rehydrated["policy"]

        # Active/recent/human/tombstone rows preserved intact
        assert RESULT_PREFIX + "adm-recent-cron" in rows
        assert RESULT_PREFIX + "adm-started" in rows
        assert RESULT_PREFIX + "adm-old-oneshot-busy" in rows
        assert RESULT_PREFIX + "adm-webhook" in rows
        assert RESULT_PREFIX + "adm-retired-tomb" in rows
        assert "skills_prompt" in json.loads(rows[POLICY_PREFIX + "old-oneshot"])["policy"]  # has started admission!
        assert "skills_prompt" in json.loads(rows[POLICY_PREFIX + "recent-cron"])["policy"]
        assert "skills_prompt" in json.loads(rows[POLICY_PREFIX + "old-human"])["policy"]


def test_local_policy_compaction_deduplicates_config_json_and_preserves_referenced_refs(tmp_path):
    now = 1_800_000_000.0
    old_ts = now - 48 * 3600.0
    shared_config = json.dumps({"model": {"provider": "openai", "name": "gpt-5"}, "pad": "Z" * 4000})
    shared_skills = "Always follow -s launch skill instructions:\n" + ("S" * 10000)

    def _policy(sid: str) -> str:
        return json.dumps({
            "session_id": sid,
            "lineage": [sid],
            "request_id": f"cron:{sid}",
            "entry": {"session_id": sid},
            "policy": {"cwd": "/tmp", "skills_prompt": shared_skills, "config_json": shared_config},
        })

    with open_persistence(profile_scope(home=tmp_path)) as handle:
        holder = raw_holder(handle)
        create_session(holder, "cron-1", "cron")
        create_session(holder, "cron-2", "cron")

        def _seed(conn):
            for sid in ("cron-1", "cron-2"):
                conn.execute(
                    "UPDATE sessions SET started_at=?, last_activity_at=?, ended_at=? WHERE id=?",
                    (old_ts, old_ts, old_ts, sid),
                )
                conn.execute("INSERT INTO state_meta (key, value) VALUES (?, ?)", (POLICY_PREFIX + sid, _policy(sid)))
            # Seed genuinely unreferenced config + skills refs as well
            conn.execute(
                "INSERT INTO state_meta (key, value) VALUES (?, ?)",
                (POLICY_CONFIG_REF_PREFIX + "0" * 64, '{"orphan": true}'),
            )
            conn.execute(
                "INSERT INTO state_meta (key, value) VALUES (?, ?)",
                (POLICY_SKILLS_REF_PREFIX + "1" * 64, "orphan-skills-prompt"),
            )

        holder._execute_write(_seed)

        # First sweep compacts both cron receipts to ONE deduplicated config_json_ref + ONE skills_prompt_ref
        # and deletes both orphan refs.
        touched = holder._execute_write(lambda conn: prune_stale_state_meta(conn, max_age_s=86400.0, now=now))
        assert touched >= 4

        rows = dict(holder._read_all("SELECT key, value FROM state_meta"))
        cfg_ref_keys = [k for k in rows if k.startswith(POLICY_CONFIG_REF_PREFIX)]
        skills_ref_keys = [k for k in rows if k.startswith(POLICY_SKILLS_REF_PREFIX)]
        assert len(cfg_ref_keys) == 1
        assert len(skills_ref_keys) == 1
        assert rows[cfg_ref_keys[0]] == shared_config
        assert rows[skills_ref_keys[0]] == shared_skills

        lp1 = json.loads(rows[POLICY_PREFIX + "cron-1"])
        lp2 = json.loads(rows[POLICY_PREFIX + "cron-2"])
        assert lp1["policy"]["config_json_ref"] == lp2["policy"]["config_json_ref"]
        assert lp1["policy"]["skills_prompt_ref"] == lp2["policy"]["skills_prompt_ref"]

        # Both rehydrate losslessly (both bare digest and full prefixed key forms)
        with holder._read_ctx() as conn:
            r1 = load_local_policy_receipt(conn, "cron-1")
            r2 = load_local_policy_receipt(conn, "cron-2")
            assert r1["policy"]["config_json"] == shared_config
            assert r1["policy"]["skills_prompt"] == shared_skills
            assert r2["policy"]["config_json"] == shared_config
            assert r2["policy"]["skills_prompt"] == shared_skills
            prefixed_copy = {
                **lp1,
                "policy": {
                    **lp1["policy"],
                    "config_json_ref": cfg_ref_keys[0],
                    "skills_prompt_ref": skills_ref_keys[0],
                },
            }
            rehydrated_prefixed = rehydrate_local_policy_receipt(conn, prefixed_copy)
            assert rehydrated_prefixed["policy"]["config_json"] == shared_config
            assert rehydrated_prefixed["policy"]["skills_prompt"] == shared_skills

        # A second sweep MUST NOT delete either still-referenced ref
        touched2 = holder._execute_write(lambda conn: prune_stale_state_meta(conn, max_age_s=86400.0, now=now))
        assert touched2 == 0
        assert holder._read_one("SELECT value FROM state_meta WHERE key = ?", (cfg_ref_keys[0],))[0] == shared_config
        assert holder._read_one("SELECT value FROM state_meta WHERE key = ?", (skills_ref_keys[0],))[0] == shared_skills

        # Once all referencing local_policy receipts are gone, the next sweep reclaims BOTH unreferenced refs
        holder._execute_write(
            lambda conn: conn.execute(
                "DELETE FROM state_meta WHERE key IN (?, ?)",
                (POLICY_PREFIX + "cron-1", POLICY_PREFIX + "cron-2"),
            )
        )
        touched3 = holder._execute_write(lambda conn: prune_stale_state_meta(conn, max_age_s=86400.0, now=now))
        assert touched3 == 2
        assert holder._read_one("SELECT 1 FROM state_meta WHERE key = ?", (cfg_ref_keys[0],)) is None
        assert holder._read_one("SELECT 1 FROM state_meta WHERE key = ?", (skills_ref_keys[0],)) is None


def test_apply_stale_state_meta_batch_re_verifies_against_concurrent_writes(tmp_path):
    """Candidates collected in the read-only scan must NOT be deleted/compacted if a concurrent
    write makes them ineligible before ``apply_stale_state_meta_batch`` enters its write tx."""
    now = 1_800_000_000.0
    old_ts = now - 48 * 3600.0
    big_result = json.dumps({
        "result": {
            "final_response": "keep-intact",
            "completed": True,
            "messages": [{"role": "assistant", "content": "M" * 9000}],
        }
    })
    big_policy = lambda sid, lineage=None, target=None: json.dumps({
        "session_id": sid,
        "lineage": lineage if lineage is not None else [sid],
        "request_id": f"cron:{sid}",
        "entry": {"session_id": target or sid},
        "policy": {"cwd": "/tmp", "skills_prompt": "S" * 10000, "config_json": "C" * 4000},
    })

    with open_persistence(profile_scope(home=tmp_path)) as handle:
        holder = raw_holder(handle)
        for sid in ("s-reopen", "s-new-adm", "s-new-worker", "s-lp-race", "s-lp-tip-race"):
            create_session(holder, sid, "cron")
        for sid in ("s-cmp-active", "s-cmp-rank", "s-cmp-small"):
            create_session(holder, sid, "desktop")

        def _seed(conn):
            for sid in ("s-reopen", "s-new-adm", "s-new-worker", "s-lp-race", "s-lp-tip-race"):
                conn.execute(
                    "UPDATE sessions SET started_at=?, last_activity_at=?, ended_at=? WHERE id=?",
                    (old_ts, old_ts, old_ts, sid),
                )
            conn.execute("UPDATE sessions SET started_at=?, last_activity_at=?, ended_at=NULL WHERE id='s-cmp-active'", (old_ts, old_ts))
            conn.execute("UPDATE sessions SET started_at=?, last_activity_at=?, ended_at=NULL WHERE id='s-cmp-rank'", (old_ts, now))
            conn.execute("UPDATE sessions SET started_at=?, last_activity_at=?, ended_at=NULL WHERE id='s-cmp-small'", (old_ts, old_ts))

            _seed_admission(conn, seq=1, admission_id="adm-reopen", session_id="s-reopen", payload='{"ok":1}')
            _seed_admission(conn, seq=2, admission_id="adm-new-adm", session_id="s-new-adm", payload='{"ok":1}')
            _seed_admission(conn, seq=3, admission_id="adm-new-worker", session_id="s-new-worker", payload='{"ok":1}')
            _seed_admission(conn, seq=4, admission_id="adm-cmp-active", session_id="s-cmp-active", payload=big_result)
            _seed_admission(conn, seq=5, admission_id="adm-cmp-small", session_id="s-cmp-small", payload=big_result)
            # 6 admissions on active desktop session -> oldest (seq=10) has rn=6 > 5
            for i in range(6):
                _seed_admission(conn, seq=10 + i, admission_id=f"adm-rank-{i}", session_id="s-cmp-rank", payload=big_result)

            conn.execute("INSERT INTO state_meta (key, value) VALUES (?, ?)", (RESULT_PREFIX + "adm-orphan-raced", '{"ok":1}'))
            conn.execute("INSERT INTO state_meta (key, value) VALUES (?, ?)", (POLICY_PREFIX + "s-lp-race", big_policy("s-lp-race")))
            conn.execute("INSERT INTO state_meta (key, value) VALUES (?, ?)", (POLICY_PREFIX + "s-lp-tip-race", big_policy("s-lp-tip-race")))
            conn.execute("INSERT INTO state_meta (key, value) VALUES (?, ?)", (POLICY_PREFIX + "orphan-lp-raced", big_policy("orphan-lp-raced")))
            # Regression for Finding 1: orphan receipt with lineage tip that appears between scan and apply!
            conn.execute(
                "INSERT INTO state_meta (key, value) VALUES (?, ?)",
                (
                    POLICY_PREFIX + "orphan-lineage-raced",
                    big_policy("orphan-lineage-raced", lineage=["orphan-lineage-raced", "live-tip-raced"], target="live-tip-raced"),
                ),
            )
            conn.execute("INSERT INTO state_meta (key, value) VALUES (?, ?)", (POLICY_CONFIG_REF_PREFIX + "a" * 64, '{"raced":true}'))
            conn.execute("INSERT INTO state_meta (key, value) VALUES (?, ?)", (POLICY_SKILLS_REF_PREFIX + "b" * 64, "raced-skills-prompt"))

        holder._execute_write(_seed)

        # Phase 1: read-only scan collects all of them as eligible
        with holder._read_ctx() as conn:
            del_adm, cmp_adm, cmp_lp, del_lp = collect_stale_state_meta_candidates(
                conn, max_age_s=86400.0, keep_recent_per_session=5, now=now,
            )
        assert RESULT_PREFIX + "adm-reopen" in del_adm
        assert RESULT_PREFIX + "adm-new-adm" in del_adm
        assert RESULT_PREFIX + "adm-new-worker" in del_adm
        assert RESULT_PREFIX + "adm-orphan-raced" in del_adm
        assert "adm-cmp-active" in cmp_adm
        assert "adm-cmp-small" in cmp_adm
        assert "adm-rank-0" in cmp_adm
        assert POLICY_PREFIX + "s-lp-race" in cmp_lp
        assert POLICY_PREFIX + "s-lp-tip-race" in cmp_lp
        assert POLICY_PREFIX + "orphan-lp-raced" in del_lp
        assert POLICY_PREFIX + "orphan-lineage-raced" in del_lp
        assert POLICY_CONFIG_REF_PREFIX + "a" * 64 in del_lp
        assert POLICY_SKILLS_REF_PREFIX + "b" * 64 in del_lp

        # Simulate concurrent writes arriving BEFORE Phase 2 write transaction runs!
        def _concurrent_writes(conn):
            # 1. s-reopen gets reopened
            conn.execute("UPDATE sessions SET ended_at = NULL, last_activity_at = ? WHERE id = 's-reopen'", (now,))
            # 2. s-new-adm gets a fresh started admission
            _seed_admission(conn, seq=50, admission_id="adm-active-arrived", session_id="s-new-adm", status="started")
            # 3. s-new-worker gets a fresh running worker execution
            conn.execute(
                "INSERT INTO worker_executions (execution_id, session_id, kind, owner_epoch, generation, status, adoption_digest) "
                "VALUES ('exec-1', 's-new-worker', 'cron', 1, 1, 'running', 'dig-1')"
            )
            # 4. adm-orphan-raced gets a retirement tombstone
            conn.execute(
                "INSERT INTO state_meta (key, value) VALUES (?, ?)",
                (ADMISSION_PREFIX + "adm-orphan-raced", json.dumps({"admission_id": "adm-orphan-raced", "retired_at": now})),
            )
            # 5. s-lp-race gets an active admission
            _seed_admission(conn, seq=51, admission_id="adm-lp-active", session_id="s-lp-race", status="queued")
            # 6. s-lp-tip-race gets compressed into a brand-new open continuation tip!
            conn.execute("UPDATE sessions SET end_reason = 'compression' WHERE id = 's-lp-tip-race'")
            conn.execute(
                "INSERT INTO sessions (id, source, parent_session_id, started_at, last_activity_at, ended_at) "
                "VALUES ('s-lp-tip-child', 'cron', 's-lp-tip-race', ?, ?, NULL)",
                (now, now),
            )
            # 7. orphan-lp-raced gets its owner session row created
            conn.execute(
                "INSERT INTO sessions (id, source, started_at) VALUES ('orphan-lp-raced', 'cron', ?)",
                (now,),
            )
            # 8. Finding 1 regression: ONLY the lineage tip (NOT the owner!) appears in sessions
            conn.execute(
                "INSERT INTO sessions (id, source, started_at) VALUES ('live-tip-raced', 'cron', ?)",
                (now,),
            )
            # 9. config_json_ref AND skills_prompt_ref get referenced by a local_policy receipt
            conn.execute(
                "INSERT INTO state_meta (key, value) VALUES (?, ?)",
                (
                    POLICY_PREFIX + "new-ref-holder",
                    json.dumps({
                        "session_id": "new-ref-holder",
                        "policy": {
                            "config_json_ref": "a" * 64,
                            "skills_prompt_ref": POLICY_SKILLS_REF_PREFIX + "b" * 64,
                        },
                    }),
                ),
            )
            # 10. Finding 3B admission-compaction races:
            #     - s-cmp-active gets fresh activity so sess_ts >= cutoff (and rn=1 <= 5)
            conn.execute("UPDATE sessions SET last_activity_at = ? WHERE id = 's-cmp-active'", (now,))
            #     - adm-cmp-small shrinks to <= 4096 bytes
            conn.execute(
                "UPDATE state_meta SET value = ? WHERE key = ?",
                (json.dumps({"result": {"final_response": "already-small", "messages": [{"role": "user", "content": "hi"}]}}), RESULT_PREFIX + "adm-cmp-small"),
            )
            #     - adm-rank-0 loses newer results so its rank drops from 6 to <= 5
            conn.execute(
                "DELETE FROM state_meta WHERE key IN (?, ?)",
                (RESULT_PREFIX + "adm-rank-4", RESULT_PREFIX + "adm-rank-5"),
            )

        holder._execute_write(_concurrent_writes)

        # Phase 2: apply_stale_state_meta_batch MUST re-verify and touch ZERO raced rows!
        touched = holder._execute_write(
            lambda conn: apply_stale_state_meta_batch(
                conn,
                delete_keys=del_adm + del_lp,
                compact_adm_ids=cmp_adm,
                compact_lp_keys=cmp_lp,
                max_age_s=86400.0,
                keep_recent_per_session=5,
                now=now,
            )
        )
        assert touched == 0

        rows = dict(holder._read_all("SELECT key, value FROM state_meta"))
        assert RESULT_PREFIX + "adm-reopen" in rows
        assert RESULT_PREFIX + "adm-new-adm" in rows
        assert RESULT_PREFIX + "adm-new-worker" in rows
        assert RESULT_PREFIX + "adm-orphan-raced" in rows
        assert POLICY_PREFIX + "orphan-lp-raced" in rows
        assert POLICY_PREFIX + "orphan-lineage-raced" in rows
        assert POLICY_CONFIG_REF_PREFIX + "a" * 64 in rows
        assert POLICY_SKILLS_REF_PREFIX + "b" * 64 in rows
        assert "skills_prompt" in json.loads(rows[POLICY_PREFIX + "s-lp-race"])["policy"]
        assert "skills_prompt" in json.loads(rows[POLICY_PREFIX + "s-lp-tip-race"])["policy"]
        # Admission compaction candidates MUST remain uncompacted
        assert len(rows[RESULT_PREFIX + "adm-cmp-active"]) > 9000
        assert len(rows[RESULT_PREFIX + "adm-rank-0"]) > 9000
        assert json.loads(rows[RESULT_PREFIX + "adm-cmp-small"])["result"]["messages"] == [{"role": "user", "content": "hi"}]


def test_combined_prompt_and_tool_pin_write_reclaims_replaced_and_skips_missing_session(tmp_path):
    with open_persistence(profile_scope(home=tmp_path)) as handle:
        holder = raw_holder(handle)
        # Missing session must NOT leak an unreferenced system_prompts blob
        update_system_prompt(holder, "does-not-exist", "orphan-prompt")
        update_system_prompt_and_tool_names(holder, "does-not-exist", "orphan-prompt", {"version": "v1", "tools": []})
        assert holder._read_one("SELECT COUNT(*) FROM system_prompts")[0] == 0

        create_session(holder, "s-turn1", "desktop")
        pin1 = {"version": "v1", "tools": [{"type": "function", "function": {"name": "read_file"}}]}
        pin2 = {"version": "v2", "tools": [{"type": "function", "function": {"name": "patch"}}]}

        handle.sessions.update_system_prompt_and_tool_pin("s-turn1", "prompt-1", pin1)
        row = get_session(holder, "s-turn1")
        assert row is not None
        assert row["system_prompt"] == "prompt-1"
        assert json.loads(row["tool_names"]) == pin1
        assert holder._read_one("SELECT COUNT(*) FROM system_prompts")[0] == 2

        # Replacing both reclaims both orphaned hashes in O(1)
        update_system_prompt_and_tool_names(holder, "s-turn1", "prompt-2", pin2)
        row2 = get_session(holder, "s-turn1")
        assert row2 is not None
        assert row2["system_prompt"] == "prompt-2"
        assert json.loads(row2["tool_names"]) == pin2
        assert holder._read_one("SELECT COUNT(*) FROM system_prompts")[0] == 2

        # Clearing prompt alone reclaims prompt-2 while keeping pin2
        update_system_prompt(holder, "s-turn1", None)
        assert holder._read_one("SELECT COUNT(*) FROM system_prompts")[0] == 1


def test_authority_local_receipt_and_snapshot_rehydrate_config_json_ref(tmp_path):
    """Authority readers (`local_receipt`, `local_snapshot`) transparently resolve BOTH
    `config_json_ref` AND `skills_prompt_ref` back to `policy.config_json` and
    `policy.skills_prompt` after `prune_stale_state_meta` externalizes them."""
    import time
    from persistence.sqlite.authority._local import local_receipt
    from persistence.sqlite.authority._runtime_picks import local_snapshot

    with open_persistence(profile_scope(home=tmp_path)) as handle:
        holder = raw_holder(handle)
        old_ts = time.time() - 200_000.0
        sid = local_session_id("default", "u1", "cron:r1")
        cfg_blob = json.dumps({"model": {"provider": "vertex", "default": "google/gemini-4-neon"}, "padding": "x" * 2048})
        skills_blob = "Launch with -s deploy-checklist:\n" + ("HUGE" * 1024)
        create_session(holder, sid, "cron")
        holder._write_sql(
            "UPDATE sessions SET started_at = ?, ended_at = ?, last_activity_at = ? WHERE id = ?",
            (old_ts - 60, old_ts, old_ts, sid),
        )
        receipt = {
            "profile_id": "default",
            "principal_id": "u1",
            "request_id": "cron:r1",
            "session_id": sid,
            "route": f"local:{sid}",
            "entry": {"session_id": sid, "created_at": "2026-12-01T00:00:00+00:00", "origin": {"chat_id": sid}},
            "policy": {
                "source": "cron",
                "model": "google/gemini-4-neon",
                "cwd": str(tmp_path),
                "skills_prompt": skills_blob,
                "config_json": cfg_blob,
                "request_json": "{}",
            },
        }
        holder._write_sql(
            "INSERT INTO state_meta(key, value) VALUES(?, ?)",
            (POLICY_PREFIX + sid, json.dumps(receipt)),
        )

        touched = handle.maintenance.prune_stale_state_meta(max_age_s=86400.0)
        assert touched >= 1

        raw_after = json.loads(holder._read_one("SELECT value FROM state_meta WHERE key = ?", (POLICY_PREFIX + sid,))[0])
        assert "config_json" not in raw_after["policy"]
        assert "skills_prompt" not in raw_after["policy"]
        assert "config_json_ref" in raw_after["policy"]
        assert "skills_prompt_ref" in raw_after["policy"]

        recovered = local_receipt(holder, sid)
        assert recovered["policy"]["config_json"] == cfg_blob
        assert recovered["policy"]["skills_prompt"] == skills_blob
        assert "config_json_ref" not in recovered["policy"]
        assert "skills_prompt_ref" not in recovered["policy"]

        with holder._read_ctx() as conn:
            snap = local_snapshot(holder, conn, sid)
        assert snap["receipt"]["policy"]["config_json"] == cfg_blob
        assert snap["receipt"]["policy"]["skills_prompt"] == skills_blob
        assert "config_json_ref" not in snap["receipt"]["policy"]
        assert "skills_prompt_ref" not in snap["receipt"]["policy"]


def test_active_continuation_and_lineage_tips_protect_owner_admissions_and_policy(tmp_path):
    """An ended logical owner whose lineage target or continuation tip is still open,
    recently active, or has active admissions/workers must not lose its admission results
    or have its local_policy compacted — in either scan or apply."""
    now = 1_800_000_000.0
    old_ts = now - 48 * 3600.0
    big_result = json.dumps({
        "result": {"final_response": "ok", "messages": [{"role": "assistant", "content": "X" * 8000}]}
    })

    def _lp(owner: str, tip: str) -> str:
        return json.dumps({
            "session_id": owner,
            "lineage": [owner, tip],
            "request_id": f"cron:{owner}",
            "entry": {"session_id": tip},
            "policy": {"cwd": "/tmp", "skills_prompt": "S" * 5000, "config_json": "C" * 5000},
        })

    with open_persistence(profile_scope(home=tmp_path)) as handle:
        holder = raw_holder(handle)
        # 1. Owner ended old via compression, lineage tip is STILL OPEN
        create_session(holder, "own-open", "cron")
        create_session(holder, "tip-open", "cron")
        # 2. Owner ended old, lineage tip ended old BUT has active worker_execution
        create_session(holder, "own-worker", "cron")
        create_session(holder, "tip-worker", "cron")
        # 3. Owner ended old, lineage tip ended old BUT has non-terminal admission
        create_session(holder, "own-adm", "cron")
        create_session(holder, "tip-adm", "cron")
        # 4. Owner ended old, lineage tip ALSO ended old & idle -> eligible!
        create_session(holder, "own-dead", "cron")
        create_session(holder, "tip-dead", "cron")
        # 5. Desktop owner compressed >24h ago into active tip with recent activity -> newest admission NOT compacted!
        create_session(holder, "desk-owner", "desktop")
        create_session(holder, "desk-tip", "desktop")

        def _seed(conn):
            for owner, tip in (
                ("own-open", "tip-open"),
                ("own-worker", "tip-worker"),
                ("own-adm", "tip-adm"),
                ("own-dead", "tip-dead"),
                ("desk-owner", "desk-tip"),
            ):
                conn.execute(
                    "UPDATE sessions SET started_at=?, last_activity_at=?, ended_at=?, end_reason='compression' WHERE id=?",
                    (old_ts, old_ts, old_ts, owner),
                )
                conn.execute(
                    "UPDATE sessions SET parent_session_id=?, chat_id=?, started_at=?, last_activity_at=?, ended_at=? WHERE id=?",
                    (owner, owner, old_ts, old_ts, old_ts, tip),
                )
                if owner != "desk-owner":
                    conn.execute("INSERT INTO state_meta (key, value) VALUES (?, ?)", (POLICY_PREFIX + owner, _lp(owner, tip)))
            # Make tip-open still open (and active recently)
            conn.execute("UPDATE sessions SET ended_at=NULL, last_activity_at=? WHERE id='tip-open'", (now,))
            # Make tip-worker have a running worker
            conn.execute(
                "INSERT INTO worker_executions (execution_id, session_id, kind, owner_epoch, generation, status, adoption_digest) "
                "VALUES ('w-tip', 'tip-worker', 'cron', 1, 1, 'running', 'd-tip')"
            )
            # Make tip-adm have a queued admission
            _seed_admission(conn, seq=20, admission_id="adm-tip-queued", session_id="tip-adm", status="queued", payload="{}")
            # Make desk-tip recently active
            conn.execute("UPDATE sessions SET ended_at=NULL, last_activity_at=? WHERE id='desk-tip'", (now,))
            conn.execute("INSERT INTO state_meta (key, value) VALUES (?, ?)", (POLICY_PREFIX + "desk-owner", _lp("desk-owner", "desk-tip")))

            # Seed terminal admissions on all 5 logical owners
            _seed_admission(conn, seq=1, admission_id="adm-own-open", session_id="own-open", payload=big_result)
            _seed_admission(conn, seq=2, admission_id="adm-own-worker", session_id="own-worker", payload='{"ok":1}')
            _seed_admission(conn, seq=3, admission_id="adm-own-adm", session_id="own-adm", payload='{"ok":1}')
            _seed_admission(conn, seq=4, admission_id="adm-own-dead", session_id="own-dead", payload='{"ok":1}')
            _seed_admission(conn, seq=5, admission_id="adm-desk-owner", session_id="desk-owner", payload=big_result)

        holder._execute_write(_seed)

        touched = holder._execute_write(lambda conn: prune_stale_state_meta(conn, max_age_s=86400.0, keep_recent_per_session=5, now=now))
        assert touched >= 2  # own-dead admission deleted + own-dead policy compacted

        rows = dict(holder._read_all("SELECT key, value FROM state_meta"))
        # Protected active lineages
        assert RESULT_PREFIX + "adm-own-open" in rows
        assert len(rows[RESULT_PREFIX + "adm-own-open"]) > 7000
        assert RESULT_PREFIX + "adm-own-worker" in rows
        assert RESULT_PREFIX + "adm-own-adm" in rows
        assert "skills_prompt" in json.loads(rows[POLICY_PREFIX + "own-open"])["policy"]
        assert "skills_prompt" in json.loads(rows[POLICY_PREFIX + "own-worker"])["policy"]
        assert "skills_prompt" in json.loads(rows[POLICY_PREFIX + "own-adm"])["policy"]
        # Desktop owner's newest admission kept uncompacted because desk-tip is active!
        assert len(rows[RESULT_PREFIX + "adm-desk-owner"]) > 7000
        # Truly dead lineage WAS cleaned up
        assert RESULT_PREFIX + "adm-own-dead" not in rows
        dead_lp = json.loads(rows[POLICY_PREFIX + "own-dead"])
        assert "config_json_ref" in dead_lp["policy"]
        assert "skills_prompt_ref" in dead_lp["policy"]


def test_policy_ref_gc_uses_decoded_json_not_substring_matching(tmp_path):
    """Unreferenced policy_*_ref GC must match decoded JSON ref fields (normalized for bare
    or prefixed keys) rather than raw substring matching via instr()."""
    now = 1_800_000_000.0
    orphan_cfg_hex = "c" * 64
    orphan_skills_hex = "d" * 64
    live_cfg_hex = "e" * 64
    live_skills_hex = "f" * 64
    escaped_cfg_hex = "a" * 64  # stored with JSON \u0061 escape in receipt

    with open_persistence(profile_scope(home=tmp_path)) as handle:
        holder = raw_holder(handle)
        create_session(holder, "s-holder", "desktop")

        def _seed(conn):
            # Seed refs
            conn.execute("INSERT INTO state_meta (key, value) VALUES (?, ?)", (POLICY_CONFIG_REF_PREFIX + orphan_cfg_hex, '{"orphan":1}'))
            conn.execute("INSERT INTO state_meta (key, value) VALUES (?, ?)", (POLICY_SKILLS_REF_PREFIX + orphan_skills_hex, "orphan-skills"))
            # Cross-type orphan: same digest as live_skills_hex, but under CONFIG prefix (unreferenced!)
            conn.execute("INSERT INTO state_meta (key, value) VALUES (?, ?)", (POLICY_CONFIG_REF_PREFIX + live_skills_hex, '{"wrong_kind":1}'))
            # Live refs (bare, prefixed, and JSON-escaped)
            conn.execute("INSERT INTO state_meta (key, value) VALUES (?, ?)", (POLICY_CONFIG_REF_PREFIX + live_cfg_hex, '{"live":1}'))
            conn.execute("INSERT INTO state_meta (key, value) VALUES (?, ?)", (POLICY_SKILLS_REF_PREFIX + live_skills_hex, "live-skills"))
            conn.execute("INSERT INTO state_meta (key, value) VALUES (?, ?)", (POLICY_CONFIG_REF_PREFIX + escaped_cfg_hex, '{"escaped":1}'))

            # Receipt 1: mentions orphan digests ONLY in request_json (must NOT protect them!),
            # references live_cfg_hex (prefixed) and live_skills_hex (bare).
            lp1 = json.dumps({
                "session_id": "s-holder",
                "request_id": "local:1",
                "entry": {"session_id": "s-holder"},
                "policy": {
                    "request_json": f"mentions {orphan_cfg_hex} and {orphan_skills_hex}",
                    "config_json_ref": POLICY_CONFIG_REF_PREFIX + live_cfg_hex,
                    "skills_prompt_ref": live_skills_hex,
                },
            })
            # Receipt 2: uses JSON unicode escape \u0061 for first char of escaped_cfg_hex
            lp2_raw = (
                '{"session_id":"s-holder","request_id":"local:2","entry":{"session_id":"s-holder"},'
                '"policy":{"config_json_ref":"\\u0061' + ("a" * 63) + '"}}'
            )
            conn.execute("INSERT INTO state_meta (key, value) VALUES (?, ?)", (POLICY_PREFIX + "s-holder", lp1))
            conn.execute("INSERT INTO state_meta (key, value) VALUES (?, ?)", (POLICY_PREFIX + "s-escaped", lp2_raw))

        holder._execute_write(_seed)

        touched = holder._execute_write(lambda conn: prune_stale_state_meta(conn, max_age_s=86400.0, now=now))
        assert touched == 3  # orphan_cfg + orphan_skills + cross-type orphan

        rows = dict(holder._read_all("SELECT key, value FROM state_meta"))
        assert POLICY_CONFIG_REF_PREFIX + orphan_cfg_hex not in rows
        assert POLICY_SKILLS_REF_PREFIX + orphan_skills_hex not in rows
        assert POLICY_CONFIG_REF_PREFIX + live_skills_hex not in rows
        assert rows[POLICY_CONFIG_REF_PREFIX + live_cfg_hex] == '{"live":1}'
        assert rows[POLICY_SKILLS_REF_PREFIX + live_skills_hex] == "live-skills"
        assert rows[POLICY_CONFIG_REF_PREFIX + escaped_cfg_hex] == '{"escaped":1}'


def test_local_receipt_rehydrates_in_single_read_transaction_against_concurrent_ref_gc(tmp_path, monkeypatch):
    """`local_receipt()` must read the receipt and resolve its ref blobs inside a single
    read transaction so concurrent ref GC cannot race between two separate SQLite snapshots."""
    import time
    from persistence.sqlite.authority._local import local_receipt
    from persistence.sqlite.conversation._store import local as local_store_mod

    with open_persistence(profile_scope(home=tmp_path)) as handle:
        holder = raw_holder(handle)
        old_ts = time.time() - 200_000.0
        sid = local_session_id("default", "u1", "cron:snap-race")
        cfg_blob = json.dumps({"model": {"provider": "openai", "name": "gpt-5"}, "pad": "K" * 2048})
        skills_blob = "Launch -s snapshot-skill:\n" + ("P" * 2048)
        create_session(holder, sid, "cron")
        holder._write_sql(
            "UPDATE sessions SET started_at = ?, ended_at = ?, last_activity_at = ? WHERE id = ?",
            (old_ts - 60, old_ts, old_ts, sid),
        )
        receipt = {
            "profile_id": "default",
            "principal_id": "u1",
            "request_id": "cron:snap-race",
            "session_id": sid,
            "route": f"local:{sid}",
            "entry": {"session_id": sid, "created_at": "2026-12-01T00:00:00+00:00", "origin": {"chat_id": sid}},
            "policy": {
                "source": "cron",
                "model": "gpt-5",
                "cwd": str(tmp_path),
                "skills_prompt": skills_blob,
                "config_json": cfg_blob,
                "request_json": "{}",
            },
        }
        holder._write_sql("INSERT INTO state_meta(key, value) VALUES(?, ?)", (POLICY_PREFIX + sid, json.dumps(receipt)))
        assert handle.maintenance.prune_stale_state_meta(max_age_s=86400.0) >= 1

        orig_rehydrate = local_store_mod.rehydrate_local_policy_receipt
        gc_ran = {"done": False, "in_tx": False}

        def _racy_rehydrate(conn, val):
            gc_ran["in_tx"] = bool(conn.in_transaction)
            # Simulate concurrent receipt deletion + ref GC committing right between
            # the receipt SELECT and the ref SELECTs!
            if not gc_ran["done"]:
                gc_ran["done"] = True
                def _wipe(wconn):
                    wconn.execute("DELETE FROM state_meta WHERE key = ?", (POLICY_PREFIX + sid,))
                    wconn.execute("DELETE FROM state_meta WHERE key GLOB ?", (POLICY_CONFIG_REF_PREFIX + "*",))
                    wconn.execute("DELETE FROM state_meta WHERE key GLOB ?", (POLICY_SKILLS_REF_PREFIX + "*",))
                holder._execute_write(_wipe)
            return orig_rehydrate(conn, val)

        monkeypatch.setattr(local_store_mod, "rehydrate_local_policy_receipt", _racy_rehydrate)

        recovered = local_receipt(holder, sid)
        assert gc_ran["done"] is True
        assert gc_ran["in_tx"] is True
        assert recovered["policy"]["config_json"] == cfg_blob
        assert recovered["policy"]["skills_prompt"] == skills_blob
        assert "config_json_ref" not in recovered["policy"]
        assert "skills_prompt_ref" not in recovered["policy"]
