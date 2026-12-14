"""Monitor-mode cron support — hash-suppressed change detection.

A monitor job attaches a cheap source (``monitor_script`` / ``monitor_url``) to an LLM cron job.
Each tick runs the source FIRST and hashes its EXACT output bytes (no timestamp/whitespace
normalization — scripts must emit stable output) against the hash from the last agent-triggering
tick: unchanged → agent run suppressed (silent ``no_change`` run); changed/first run → a "MONITOR
CHANGE DETECTED" block (unified diff + new output) is injected into the prompt; source
failure → an ERROR, never a change, and the stored hash is left untouched. State:
``job["monitor_state"]`` in jobs.json (hash + last_changed_at) and
``OUTPUT_DIR/<job_id>/monitor_last_output.txt`` (for the diff).
"""

from __future__ import annotations

import difflib
import hashlib
import json
import logging
import os
from dataclasses import dataclass
from typing import Any, Optional

from agent.hook_output_spill import save_full_text
from cron import prompt_scan
from tools.results import DEFAULT_RESULT_SIZE_CHARS

logger = logging.getLogger(__name__)

# Caps on the diff and on the new-output block, used only when the two together are over the
# tool-result limit. Then bounded-GET limits for monitor_url sources.
MAX_DIFF_CHARS = 4000
MAX_OUTPUT_CHARS = 8000
URL_TIMEOUT_SECONDS = 30
MAX_URL_BYTES = 262_144  # 256 KiB
MAX_URL_REDIRECTS = 5

_SNAPSHOT_FILENAME = "monitor_last_output.txt"
_PENDING_EVENT_FILENAME = "monitor_pending_event.json"


@dataclass
class MonitorOutcome:
    """Result of one monitor-source evaluation."""

    ok: bool
    changed: bool = False
    first_run: bool = False
    context_block: Optional[str] = None
    error: Optional[str] = None
    staged: Optional[dict] = None  # commit=False: the change to commit once the run is admitted


def hash_monitor_output(output: str) -> str:
    """Hash the monitor output as exact UTF-8 bytes (no normalization)."""
    return hashlib.sha256(output.encode("utf-8", errors="replace")).hexdigest()


def build_monitor_diff(old: str, new: str) -> str:
    """Unified diff of old vs new monitor output."""
    return "\n".join(
        difflib.unified_diff(
            old.splitlines(), new.splitlines(), fromfile="previous", tofile="current", lineterm="",
        )
    )


def _change_block(diff: Optional[str], output: str) -> str:
    """The prompt block for one change: *diff* against the last output (None on the first run) and the new
    *output*. Whole while the block fits in one tool result, else both cut, plus the file with all of it."""
    def block(diff: Optional[str], output: str) -> str:
        current = f"### Current output\n\n```\n{output}\n```"
        if diff is None:
            return (
                "## Monitor Baseline (first run)\n\n"
                "This is the first observation of the monitored source — there is "
                "no previous output to diff against.\n\n" + current
            )
        return (
            "## MONITOR CHANGE DETECTED\n\n"
            "The monitored source's output changed since the last run.\n\n"
            f"### Diff (previous → current)\n\n```diff\n{diff}\n```\n\n" + current
        )

    whole = block(diff, output)
    if len(whole) <= DEFAULT_RESULT_SIZE_CHARS:
        return whole
    if diff is not None and len(diff) > MAX_DIFF_CHARS:
        diff = diff[:MAX_DIFF_CHARS] + "\n... [diff truncated]"
    if len(output) > MAX_OUTPUT_CHARS:
        output = output[:MAX_OUTPUT_CHARS] + "\n... [output truncated]"
    # The scan of the finished prompt only sees the cut block, so the file is scanned here.
    cleaned, flagged = prompt_scan._scan_cron_skill_assembled(whole)
    rest = "the rest was withheld by the prompt-injection scan" if flagged else save_full_text(cleaned)
    return f"{block(diff, output)}\n\n[cut from {len(whole):,} chars; {rest}]"


def _snapshot_path(job_id: str):
    from cron.jobs import _job_output_dir

    return _job_output_dir(job_id) / _SNAPSHOT_FILENAME


def _pending_event_path(job_id: str):
    from cron.jobs import _job_output_dir

    return _job_output_dir(job_id) / _PENDING_EVENT_FILENAME


def _atomic_fsync_write_text(path, text: str, *, tmp_prefix: str) -> None:
    """Write *text* atomically with file + parent-directory fsync."""
    from pathlib import Path
    from utils import atomic_replace, fsync_directory, mkstemp_beside

    fd, tmp_path = mkstemp_beside(path, suffix=".tmp", prefix=tmp_prefix)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        replaced = Path(atomic_replace(tmp_path, path))
        tmp_path = None
        fsync_directory(replaced.parent)
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _write_pending_event(
    job_id: str,
    new_hash: str,
    output: str,
    *,
    previous_hash: Optional[str],
    first_run: bool,
) -> None:
    """Durably commit a pending change event before advancing the monitor cursor."""
    from cron.jobs import _ensure_cron_dir, _hermes_now

    path = _pending_event_path(job_id)
    _ensure_cron_dir(path.parent)
    payload = {
        "job_id": job_id,
        "output_hash": new_hash,
        "previous_hash": previous_hash,
        "output": output,
        "first_run": bool(first_run),
        "detected_at": _hermes_now().isoformat(),
    }
    _atomic_fsync_write_text(
        path, json.dumps(payload, ensure_ascii=False), tmp_prefix=".monitor_pending_",
    )


def _read_pending_event(job_id: str) -> Optional[dict[str, Any]]:
    try:
        path = _pending_event_path(job_id)
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(data, dict) and isinstance(data.get("output_hash"), str) and isinstance(data.get("output"), str):
            return data
    except Exception as exc:
        logger.warning("Monitor: failed to read pending event for %r: %s", job_id, exc)
    return None


def _clear_pending_event(job_id: str) -> None:
    try:
        path = _pending_event_path(job_id)
        path.unlink(missing_ok=True)
    except OSError as exc:
        logger.debug("Monitor: failed to clear pending event for %r: %s", job_id, exc)


def _read_last_output(job_id: str) -> str:
    try:
        path = _snapshot_path(job_id)
        if path.exists():
            return path.read_text(encoding="utf-8-sig")
    except Exception as exc:
        logger.warning("Monitor: failed to read last output for %r: %s", job_id, exc)
    return ""


def _write_last_output(job_id: str, output: str) -> bool:
    """Persist the latest monitor output atomically; returns False on I/O failure."""
    try:
        from cron.jobs import _ensure_cron_dir

        path = _snapshot_path(job_id)
        _ensure_cron_dir(path.parent)
        _atomic_fsync_write_text(path, output, tmp_prefix=".monitor_snap_")
        return True
    except Exception as exc:
        logger.warning("Monitor: failed to persist last output for %r: %s", job_id, exc)
        return False


def _fetch_monitor_url(url: str) -> tuple[bool, str]:
    """Bounded GET of a monitor URL. Returns (ok, body-or-error).

    The URL can come from the agent's own cronjob tool call and the body is fed back into the
    agent's prompt, so every hop (initial URL and each redirect target) passes the shared SSRF
    policy, and the connection itself goes through the connect-time-guarded client.
    """
    from urllib.parse import urljoin

    from utils.url_safety import create_ssrf_safe_client, is_safe_url

    current_url = str(url)
    if not current_url.lower().startswith(("http://", "https://")):
        return False, f"monitor_url must be http(s): {url!r}"
    try:
        with create_ssrf_safe_client(timeout=URL_TIMEOUT_SECONDS, follow_redirects=False,
                                     headers={"User-Agent": "hermes-cron-monitor",
                                              "Accept-Encoding": "identity"}) as client:
            for _ in range(MAX_URL_REDIRECTS + 1):
                if not is_safe_url(current_url):
                    return False, ("monitor_url blocked: private/internal or unsafe destination "
                                   "(intranet monitors need security.allow_private_urls: true)")
                with client.stream("GET", current_url) as resp:
                    if resp.is_redirect:
                        location = resp.headers.get("location")
                        if not location:
                            return False, "monitor_url redirect without a Location header"
                        current_url = urljoin(current_url, location)
                        continue
                    resp.raise_for_status()
                    body = bytearray()
                    # Raw bytes, as urllib read them: decoding happens before this cap sees a
                    # chunk, and one read of a hostile br/gzip body inflates to GBs.
                    for chunk in resp.iter_raw():
                        body += chunk
                        if len(body) > MAX_URL_BYTES:
                            break
                return True, bytes(body[:MAX_URL_BYTES]).decode("utf-8", errors="replace")
        return False, f"monitor_url exceeded {MAX_URL_REDIRECTS} redirects"
    except Exception as exc:
        return False, f"monitor_url fetch failed: {exc}"


def _field(job: dict, key: str) -> str:
    return (job.get(key) or "").strip()


def _run_monitor_source(job: dict) -> tuple[bool, str]:
    """Run the job's monitor source (script or URL). Returns (ok, output)."""
    monitor_script = _field(job, "monitor_script")
    if monitor_script:
        # Same containment + interpreter rules as the existing `script` field.
        from cron.scheduler_script import _run_job_script

        return _run_job_script(monitor_script, workdir=_field(job, "workdir") or None,
                               interpreter=job.get("interpreter"))
    monitor_url = _field(job, "monitor_url")
    if monitor_url:
        return _fetch_monitor_url(monitor_url)
    return False, "monitor job has neither monitor_script nor monitor_url"


def job_has_monitor(job: dict) -> bool:
    return bool(_field(job, "monitor_script") or _field(job, "monitor_url"))


@dataclass
class MonitorPeek:
    """One read-only monitor evaluation (``peek_monitor``): nothing is persisted."""

    ok: bool
    unchanged: bool = False
    first_run: bool = False
    output_hash: Optional[str] = None
    error: Optional[str] = None


def peek_monitor(job: dict) -> MonitorPeek:
    """Compare the source output with the stored hash without updating the hash or snapshot."""
    ok, output = _run_monitor_source(job)
    if not ok:
        return MonitorPeek(ok=False, error=output)
    new_hash = hash_monitor_output(output)
    raw_state = job.get("monitor_state")
    last_hash = raw_state.get("last_output_hash") if isinstance(raw_state, dict) else None
    job_id = str(job.get("id") or "")
    pending = _read_pending_event(job_id) if job_id else None
    has_uncommitted_pending = bool(
        pending is not None and pending.get("output_hash") != last_hash
    )
    return MonitorPeek(
        ok=True,
        unchanged=last_hash is not None and new_hash == last_hash and not has_uncommitted_pending,
        first_run=last_hash is None,
        output_hash=new_hash,
    )


def check_monitor(job: dict, *, commit: bool = True) -> MonitorOutcome:
    """Run the monitor source and decide whether the agent should run.

    Two-phase cursor advance: on change (or first run) a durable pending event is fsynced to disk
    FIRST inside ``_persist_monitor_state``; the monitor cursor (``monitor_state.last_output_hash``
    + baseline snapshot) advances ONLY after the pending event is durably committed, and if either
    phase fails the pending event stays on disk so no detected change is silently lost.
    """
    job_id = str(job.get("id") or "")
    raw_state = job.get("monitor_state")
    last_hash = raw_state.get("last_output_hash") if isinstance(raw_state, dict) else None

    # Check for an uncommitted pending event from a prior crashed/failed cursor advance BEFORE
    # accepting a newer live observation, so intermediate changes (A -> B fail -> C) or a crash
    # between cursor advance and baseline snapshot write are cleanly recovered.
    pending = _read_pending_event(job_id) if job_id else None
    if pending is not None:
        if last_hash is not None and pending.get("output_hash") == last_hash:
            # Cursor already advanced on a previous run, then crashed before snapshot/unlink:
            # repair baseline snapshot and clear pending before evaluating the fresh tick.
            if _write_last_output(job_id, pending["output"]):
                _clear_pending_event(job_id)
            pending = None
        elif pending.get("previous_hash") not in (None, last_hash):
            # Cursor was manually edited/jumped past this pending event; discard stale pending.
            _clear_pending_event(job_id)
            pending = None

    if pending is not None:
        output = pending["output"]
        new_hash = pending["output_hash"]
    else:
        ok, output = _run_monitor_source(job)
        if not ok:
            return MonitorOutcome(ok=False, error=output)
        new_hash = hash_monitor_output(output)
        if last_hash is not None and new_hash == last_hash:
            return MonitorOutcome(ok=True, changed=False)

    first_run = last_hash is None
    diff = None if first_run else build_monitor_diff(_read_last_output(job_id), output)
    context_block = _change_block(diff, output)

    if not commit:
        return MonitorOutcome(
            ok=True, changed=True, first_run=first_run, context_block=context_block,
            staged={"hash": new_hash, "output": output, "baseline": last_hash},
        )
    persisted = _persist_monitor_state(
        job_id, new_hash, output, previous_hash=last_hash, first_run=first_run,
    )
    if persisted is False:
        return MonitorOutcome(
            ok=False,
            error=f"Monitor cursor advance failed for {job_id!r}; pending event preserved for retry",
        )
    return MonitorOutcome(ok=True, changed=True, first_run=first_run, context_block=context_block)


def commit_staged_monitor_state(job_id: str, staged: dict, claim_by: Optional[str] = None) -> bool:
    """Commit a staged change only if its baseline and any supplied claim still match."""
    from cron.jobs import _jobs_lock, get_job

    with _jobs_lock():
        job = get_job(job_id)
        if job is None:
            return False
        claim = job.get("fire_claim")
        owner = claim.get("by") if isinstance(claim, dict) else None
        raw_state = job.get("monitor_state")
        current = raw_state.get("last_output_hash") if isinstance(raw_state, dict) else None
        baseline = staged["baseline"]
        if (claim_by is not None and owner != claim_by) or current != baseline:
            return False
        return _persist_monitor_state(
            job_id, staged["hash"], staged["output"],
            previous_hash=baseline, first_run=baseline is None,
        )


def _persist_monitor_state(
    job_id: str,
    new_hash: str,
    output: str,
    *,
    previous_hash: Optional[str] = None,
    first_run: bool = False,
) -> bool:
    """Two-phase commit for monitor state:
    1. Durably fsync ``monitor_pending_event.json`` BEFORE advancing ``monitor_state``.
    2. Advance ``monitor_state`` in ``jobs.json`` (if job was concurrently deleted, clean up).
    3. Atomically fsync ``monitor_last_output.txt`` baseline snapshot.
    4. Remove ``monitor_pending_event.json`` ONLY once both cursor and snapshot succeeded.
    """
    from cron.jobs import _hermes_now, update_job

    # Phase 1: Durably commit pending event BEFORE advancing the monitor cursor.
    if job_id:
        try:
            _write_pending_event(
                job_id, new_hash, output, previous_hash=previous_hash, first_run=first_run,
            )
        except Exception as exc:
            logger.error("Monitor: failed to commit pending event for %r: %s", job_id, exc)
            return False

    # Phase 2: Advance cursor ONLY after durable pending-event commit succeeded.
    try:
        updated = update_job(
            job_id,
            {
                "monitor_state": {
                    "last_output_hash": new_hash,
                    "last_changed_at": _hermes_now().isoformat(),
                }
            },
        )
        if updated is None:
            logger.warning("Monitor: job %r not found when advancing monitor cursor", job_id)
            if job_id:
                _clear_pending_event(job_id)
            return False
    except Exception as exc:
        logger.warning("Monitor: failed to persist state for %r: %s", job_id, exc)
        return False

    # Phase 3: Persist baseline snapshot; keep pending event on disk if snapshot write fails
    # so the next tick repairs the snapshot before clearing it.
    if not _write_last_output(job_id, output):
        return False
    if job_id:
        _clear_pending_event(job_id)
    return True
