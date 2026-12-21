"""`hermes sessions build-uid-index` — explicit drained maintenance for ``idx_messages_session_any_uid``.

Live gateway housekeeping only initializes the transcript UID index on an empty store so a large
populated legacy ``state.db`` never stalls foreground message, route, or Kanban writes behind
unbounded index DDL. Until this command runs on a drained store, transcript and search reads use
their grouped fallback with identical display semantics.
"""
from __future__ import annotations

from pathlib import Path

from persistence.core.admin import AdminUnsupported


def cmd_build_uid_index(args) -> int:
    from persistence import PersistenceError
    from persistence_assembly import open_store_admin, profile_scope, store_location

    try:
        db_path = getattr(args, "db", None) or store_location(profile_scope())
    except (PersistenceError, OSError, ValueError) as exc:
        print(f"✗ {exc}")
        return 1
    if db_path is None:
        print("✗ Building the message-UID index needs a file-backed session store; this profile's store has no file.")
        return 1
    db_path = Path(db_path)
    if not db_path.is_file():
        print(f"✗ No database at {db_path} (nothing to index).")
        return 1
    try:
        admin = open_store_admin(db_path, read_only=False)
        if isinstance(admin, AdminUnsupported):
            print(f"✗ Store admin is not supported for {db_path}.")
            return 1
        result = admin.build_uid_index(force=getattr(args, "force", False))
    except (PersistenceError, OSError, ValueError) as exc:
        print(f"✗ {exc}")
        return 1
    index_name = result.get("index", "idx_messages_session_any_uid")
    if not result.get("ok"):
        print(f"✗ {db_path}: {index_name} did not report completion.")
        return 1
    if result.get("already_present"):
        print(f"✓ {db_path}: {index_name} is already present — nothing to do.")
        return 0
    if result.get("built"):
        print(f"✓ {db_path}: built {index_name} (verified).")
        return 0
    print(f"✗ {db_path}: {index_name} did not report completion.")
    return 1
