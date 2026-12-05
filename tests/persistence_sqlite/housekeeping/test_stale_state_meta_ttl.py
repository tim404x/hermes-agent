"""Regression tests for state_meta TTL eviction/compaction (#163521), messages(session_id, active, compacted)
covering index (#163987), and single-transaction Turn-1 prompt + tool-pin persistence."""

from __future__ import annotations

import json

from persistence.sqlite.conversation._store.local import POLICY_PREFIX
from persistence.sqlite.conversation._store.sessions import (
    create_session,
    get_session,
    update_system_prompt,
    update_system_prompt_and_tool_names,
)
from persistence.sqlite.conversation._store.terminal import ADMISSION_PREFIX, RESULT_PREFIX
from persistence.sqlite.housekeeping._retirement import prune_stale_state_meta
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

            # 1. Expired terminal admission on ended finite worker -> EVICT
            _seed_admission(conn, seq=1, admission_id="adm-old-oneshot", session_id="old-oneshot", payload=big_result)
            # 2. Recent terminal admission on recent-cron -> KEEP intact
            _seed_admission(conn, seq=2, admission_id="adm-recent-cron", session_id="recent-cron", payload=big_result)
            # 3. Active non-terminal admission on old-oneshot -> KEEP intact
            _seed_admission(conn, seq=3, admission_id="adm-started", session_id="old-oneshot", status="started", payload=big_result)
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
        assert RESULT_PREFIX + "adm-old-oneshot" not in rows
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

        # Ended finite worker policy COMPACTED (row still present for cold recovery, heavy fields stripped!)
        compacted_lp = json.loads(rows[POLICY_PREFIX + "old-cron-clean"])
        assert compacted_lp["session_id"] == "old-cron-clean"
        assert compacted_lp["entry"] == {"session_id": "old-cron-clean"}
        assert "skills_prompt" not in compacted_lp["policy"]
        assert "config_json" not in compacted_lp["policy"]
        assert compacted_lp["policy"]["cwd"] == "/tmp"

        # Active/recent/human/tombstone rows preserved intact
        assert RESULT_PREFIX + "adm-recent-cron" in rows
        assert RESULT_PREFIX + "adm-started" in rows
        assert RESULT_PREFIX + "adm-webhook" in rows
        assert RESULT_PREFIX + "adm-retired-tomb" in rows
        assert "skills_prompt" in json.loads(rows[POLICY_PREFIX + "old-oneshot"])["policy"]  # has started admission!
        assert "skills_prompt" in json.loads(rows[POLICY_PREFIX + "recent-cron"])["policy"]
        assert "skills_prompt" in json.loads(rows[POLICY_PREFIX + "old-human"])["policy"]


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
