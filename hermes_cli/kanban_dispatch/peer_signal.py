"""Coalescing post-commit hint for dispatch loops. SQLite remains authoritative."""
from __future__ import annotations

import logging
import os
from tempfile import NamedTemporaryFile


def _path():
    from hermes_cli.kanban_db import kanban_home
    return kanban_home() / ".peer-dispatch"


def generation() -> tuple[int, int]:
    try:
        st = _path().lstat()
    except OSError:
        return (0, 0)
    return st.st_ino, st.st_mtime_ns


def notify() -> None:
    # Replace rather than truncate: concurrent sends coalesce, no symlink following.
    # A lost hint only delays the next claim until the normal dispatcher interval.
    try:
        path = _path()
        with NamedTemporaryFile(dir=path.parent, prefix=".peer-", delete=False) as marker:
            pass
        try:
            os.replace(marker.name, path)
        finally:
            if os.path.exists(marker.name):
                os.unlink(marker.name)
    except OSError:
        logging.getLogger(__name__).warning("Peer dispatch hint unavailable; using normal tick", exc_info=True)
