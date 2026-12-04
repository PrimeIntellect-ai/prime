"""The body of a batch upload: several small task archives in one request.

    4 bytes   length of the header, big-endian
    header    a UTF-8 JSON array, one object per task, each with the `size` of
              its archive in bytes
    archives  the `tar.gz` archives, back to back, in the header's order

Raw bytes rather than base64 in JSON, which would add a third to every upload.
"""

import json
import struct
from typing import Any, Iterable

MEDIA_TYPE = "application/vnd.prime.hub-tasks.v1"
MAX_TASKS = 16
MAX_ARCHIVE_BYTES = 8 * 1024 * 1024
MAX_HEADER_BYTES = 512 * 1024


def encode(entries: Iterable[tuple[dict[str, Any], bytes]]) -> bytes:
    """`entries` are `(metadata, archive)` pairs; `size` is filled in."""
    entries = list(entries)
    if not 1 <= len(entries) <= MAX_TASKS:
        raise ValueError(f"A batch holds 1 to {MAX_TASKS} tasks")
    if sum(len(archive) for _, archive in entries) > MAX_ARCHIVE_BYTES:
        raise ValueError("The archives of a batch total at most 8 MiB")
    header = header_of([{**metadata, "size": len(archive)} for metadata, archive in entries])
    if len(header) > MAX_HEADER_BYTES:
        raise ValueError("The header of a batch is at most 512 KiB")
    return b"".join([struct.pack("!I", len(header)), header, *(archive for _, archive in entries)])


def header_of(entries: list[dict[str, Any]]) -> bytes:
    return json.dumps(entries, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
