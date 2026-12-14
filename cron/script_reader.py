"""Bounded reader for scripts the lifecycle guard scans, run as its own process.

``cron.lifecycle_guard`` runs this file as a script in a child process, so a read that stalls in
the kernel cannot hold the parent's SQLite registry lock, and the child's close cannot drop the
parent's POSIX locks. It imports only ``os``, ``stat`` and ``sys`` to keep the child's start-up
short. The result travels on stdout, never in the exit status: another thread of the parent (the
kanban dispatcher's zombie reaper) can collect the child first, and then the status reads as 0.

Output is one tag byte, then a payload:

- ``T`` + script bytes: text to scan.
- ``N`` + NUL-stripped bytes: binary-looking header; the parent still checks lifecycle commands.
- ``S``: nothing to scan (missing, unreadable, a directory, the null device, a compiled binary).
- ``U`` + a reason code: refuse. ``size`` is over the byte limit, ``special`` is another device, a
  FIFO or a socket, ``cloud`` is a FileProvider path.

Every result ends with ``END`` (a NUL byte, which never occurs in a result: NULs are stripped from
script text). Anything else, including empty or cut-off output, means the read failed and the guard
fails closed.
"""

import os
import stat
import sys

TEXT, SKIP, UNSAFE, END = b"T", b"S", b"U", b"\0"
NUL_HEADER = b"N"
REASON_SIZE, REASON_SPECIAL, REASON_CLOUD = b"size", b"special", b"cloud"

# Bytes sniffed before reading a file in full.
BINARY_SNIFF_BYTES = 4096
BINARY_MAGICS = (
    b"\x7fELF",              # ELF — Linux/BSD executables and shared objects
    b"\xfe\xed\xfa\xce",     # Mach-O 32-bit
    b"\xfe\xed\xfa\xcf",     # Mach-O 64-bit
    b"\xce\xfa\xed\xfe",     # Mach-O 32-bit, byte-swapped
    b"\xcf\xfa\xed\xfe",     # Mach-O 64-bit, byte-swapped
    b"\xca\xfe\xba\xbe",     # Mach-O universal ("fat") binary
    b"\xbe\xba\xfe\xca",     # Mach-O universal, byte-swapped
    b"\x1f\x8b",             # gzip
    b"PK\x03\x04",           # zip (also .jar/.whl/.egg)
    b"SQLite format 3\x00",  # SQLite database
    b"\x00\x01\x00\x00",     # TrueType font (.ttf)
    b"\x89PNG\r\n\x1a\n",    # PNG image
    b"\xff\xd8\xff",         # JPEG image
    b"\xfd7zXZ\x00",         # xz archive
    b"\x28\xb5\x2f\xfd",     # zstd archive
)

# Container magics whose prefix bytes are printable ASCII: a shell script starting with
# `%PDF-1.4\nhermes gateway restart` would execute line 2 in bash, so only treat these as
# binary when the sniffed header also carries NUL or non-text control bytes.
ASCII_CONTAINER_MAGICS = (
    b"MZ",                   # PE/COFF — Windows .exe/.dll
    b"!<arch>",              # static archive (.a)
    b"OTTO",                 # OpenType font (.otf)
    b"wOFF",                 # WOFF font
    b"wOF2",                 # WOFF2 font
    b"%PDF-",                # PDF document
    b"GIF87a",               # GIF image
    b"GIF89a",               # GIF image
    b"BZh",                  # bzip2 archive
    b"RIFF",                 # WebP / WAV / AVI container
)
# Directory names directly under `Library` that mark a FileProvider-backed subtree: `Mobile
# Documents` is iCloud Drive; `CloudStorage` hosts third-party providers (Dropbox, OneDrive, Google
# Drive, ...).
CLOUD_PLACEHOLDER_MARKERS = frozenset({"Mobile Documents", "CloudStorage"})


def has_binary_magic(data: bytes) -> bool:
    """True when *data* starts with a known binary file signature. A shebang always wins
    (interpreted, never binary). Pure non-ASCII/control headers match directly; ASCII-prefixed
    container magics (``%PDF-``, ``MZ``, ``RIFF``, ``GIF89a``, etc.) require NUL or non-text
    control bytes in the sniffed header so a shell script starting with ``%PDF-1.4`` on line 1
    and ``hermes gateway restart`` on line 2 cannot bypass scanning."""
    if data.startswith(b"#!"):
        return False
    if data.startswith(BINARY_MAGICS):
        return True
    if data.startswith(ASCII_CONTAINER_MAGICS):
        sample = data[:512]
        if b"\x00" in sample:
            return True
        return any((b < 9) or (14 <= b < 32) for b in sample)
    return False


def _cloud_parts(path: str) -> bool:
    parts = os.path.normpath(path).split(os.sep)
    return any(parts[i - 1] == "Library" and part in CLOUD_PLACEHOLDER_MARKERS for i, part in enumerate(parts) if i)


def on_cloud_path(path: str) -> bool:
    """Lexical or resolved FileProvider check; opening an evicted placeholder can hang (#88052)."""
    try:
        resolved = os.path.realpath(path)
    except (OSError, ValueError):
        resolved = path
    return _cloud_parts(path) or _cloud_parts(resolved)


def _is_null_device(metadata: os.stat_result) -> bool:
    """Whether *metadata* is ``os.devnull``: executing or sourcing it runs nothing."""
    try:
        return stat.S_ISCHR(metadata.st_mode) and os.path.samestat(metadata, os.stat(os.devnull))
    except OSError:
        return False


def read_script(path: str, byte_limit: int) -> bytes:
    """Read *path* as one tagged result (see the module docstring)."""
    if on_cloud_path(path):
        return UNSAFE + REASON_CLOUD
    try:
        # macOS can stall open() on protected directories even with O_NONBLOCK, and the parent's
        # directory check can be stale by now; the fstat below still catches a later swap.
        if os.path.isdir(path):
            return SKIP
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    except (OSError, ValueError):
        # Unreadable, missing or over-long, or an embedded NUL (#77703): nothing to scan.
        return SKIP
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode):
            # Directories are not scripts (`fpath=(~/.docker/completions ...)` in ~/.zshrc must not
            # block `source ~/.zshrc`, #86753), and the null device reads empty (`diff <(...)
            # /dev/null`). Other devices, FIFOs and sockets fail closed.
            return SKIP if stat.S_ISDIR(metadata.st_mode) or _is_null_device(metadata) else UNSAFE + REASON_SPECIAL
        # Sniff a prefix first so a binary is skipped without reading the rest. Not keyed on a NUL
        # byte alone: bash runs a text script straight past one (#77927).
        data = os.read(descriptor, BINARY_SNIFF_BYTES)
        if has_binary_magic(data):
            return SKIP
        if metadata.st_size > byte_limit:
            return UNSAFE + REASON_SIZE
        while len(data) <= byte_limit:
            chunk = os.read(descriptor, byte_limit + 1 - len(data))
            if not chunk:
                break
            data += chunk
    except OSError:
        return SKIP
    finally:
        os.close(descriptor)
    if has_binary_magic(data):
        return SKIP
    # Size check before NUL stripping: stripping shrinks the buffer and would let an oversized file
    # slip under the limit.
    if len(data) > byte_limit:
        return UNSAFE + REASON_SIZE
    # A NUL later than the header must not suppress a full scan of the leading script.
    tag = NUL_HEADER if b"\x00" in data[:80] else TEXT
    return tag + data.replace(b"\x00", b"")


if __name__ == "__main__":
    sys.stdout.buffer.write(read_script(sys.argv[1], int(sys.argv[2])) + END)
