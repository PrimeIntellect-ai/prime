"""Reading a task archive (`tar.gz`) and naming its content.

One pass over the compressed bytes gives the archive's sha256, a manifest of
what it unpacks to, and the content hash, which is the sha256 of that manifest.
Memory stays bounded, whatever the archive holds. Given a `Sink`, the same pass
also writes the files out.

The Hub reads every archive with these same rules and refuses what they refuse,
so a change here must be a change there.
"""

import codecs
import hashlib
import json
import posixpath
import re
import tarfile
import unicodedata
import zlib
from dataclasses import dataclass
from typing import IO, Any, Collection, Protocol

MANIFEST_SCHEMA = "prime-tasks-package-v1"

_CHUNK = 64 * 1024
_BLOCK = 512
_MAX_TAR_HEADER = 1024 * 1024
_MAX_KEPT_FILE = 1024 * 1024
MAX_MANIFEST_BYTES = 8 * 1024 * 1024

_UNSAFE_CHARACTERS = re.compile(r"[\\:\x00-\x1f\x7f]")
_WINDOWS_DEVICE = re.compile(r"(?i)(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\..*)?")
_TAR_METADATA = (
    tarfile.XHDTYPE,
    tarfile.XGLTYPE,
    tarfile.GNUTYPE_LONGNAME,
    tarfile.GNUTYPE_LONGLINK,
)


_MAX_UNPACK_RATIO = 100
_MIN_UNPACKED_LIMIT = 32 * 1024**2
_MAX_UNPACKED = 20 * 1024**3


def unpacked_limit(archive_size: int) -> int:
    """How many bytes the Hub lets an archive of this size unpack to."""
    return min(_MAX_UNPACKED, max(_MIN_UNPACKED_LIMIT, _MAX_UNPACK_RATIO * archive_size))


class ArchiveError(ValueError):
    """The task can't be stored as it is. The message is safe to show."""


class Sink(Protocol):
    """Where a scan writes the files it reads. A path is only ever given once it
    has been checked, and never runs through a link."""

    def start(self, path: str, mode: int) -> None: ...

    def write(self, data: bytes) -> None: ...

    def end(self) -> None: ...


@dataclass(frozen=True)
class ScannedArchive:
    sha256: str
    size: int
    content_hash: str
    manifest: dict[str, Any]
    # Hard links too, which the manifest lists as files.
    links: dict[str, dict[str, str]]
    # What each link ends at.
    resolved: dict[str, str]
    # Every path that reads as a directory, a link to one included.
    directories: frozenset[str]
    # Every path that reads as a file, a link to one included, and whether its
    # bytes are UTF-8.
    files: dict[str, bool]
    # The bytes of the files the caller asked to keep.
    kept: dict[str, bytes]


def canonical(value: object) -> bytes:
    """The one JSON form a hash is taken over: UTF-8, sorted keys, compact."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def safe_path(name: str) -> str:
    """A relative path that unpacks to the same place on every OS."""
    parts = name.split("/")
    if (
        not name
        or len(name.encode()) > 1000
        or name.startswith("/")
        or any(part in {"", ".", ".."} for part in parts)
        or _UNSAFE_CHARACTERS.search(name)
    ):
        raise ArchiveError(f"Unsafe path: {name!r}")
    for part in parts:
        if len(part.encode()) > 255 or part.endswith((".", " ")) or _WINDOWS_DEVICE.fullmatch(part):
            raise ArchiveError(f"Path isn't portable: {name!r}")
    return name


def _link_target(path: str, target: str, kind: str) -> str:
    """Where a link points, as a path in the archive. A symlink's target is
    relative to its own directory, a hard link's to the root.

    `..` may only lead the target. After a name it would be resolved from
    wherever that name leads, and if the name is a link to a shallower
    directory, a target that looks inside the folder would land outside it.
    """
    parts = [part for part in target.split("/") if part not in ("", ".")]
    names_started = False
    for part in parts:
        if part != "..":
            names_started = True
        elif names_started:
            raise ArchiveError(f"Link leaves the task folder: {path}")
    if not parts or target.startswith("/") or _UNSAFE_CHARACTERS.search(target):
        raise ArchiveError(f"Link leaves the task folder: {path}")
    base = posixpath.dirname(path) if kind == "symlink" else ""
    try:
        return safe_path(posixpath.normpath(posixpath.join(base, target)))
    except ArchiveError:
        raise ArchiveError(f"Link leaves the task folder: {path}") from None


def _resolve_links(entries: dict[str, str], links: dict[str, dict[str, str]]) -> dict[str, str]:
    """What each link ends at. Each link is followed once, however long the
    chains are."""
    resolved: dict[str, str] = {}
    for path in links:
        chain: list[str] = []
        on_chain: set[str] = set()
        current = path
        while current in links and current not in resolved:
            if current in on_chain:
                raise ArchiveError(f"Link cycle: {path}")
            on_chain.add(current)
            chain.append(current)
            link = links[current]
            current = _link_target(current, link["target"], link["kind"])
        final = resolved.get(current, current)
        if final not in entries:
            raise ArchiveError(f"Link points at nothing in the task: {path}")
        for link_path in chain:
            resolved[link_path] = final
    for path, link in links.items():
        if link["kind"] == "hardlink" and entries[resolved[path]] != "file":
            raise ArchiveError(f"Hard link must point at a file: {path}")
    return resolved


class _Gunzip:
    """Exact-size reads of a gzip stream, hashing the compressed bytes."""

    def __init__(self, source: IO[bytes], max_unpacked: int):
        self._source = source
        self._max_unpacked = max_unpacked
        self._inflate = zlib.decompressobj(16 + zlib.MAX_WBITS)
        self._compressed = b""
        self._buffer = bytearray()
        self._hash = hashlib.sha256()
        self.size = 0
        self.unpacked = 0
        self._done = False

    @property
    def sha256(self) -> str:
        return self._hash.hexdigest()

    def _fill(self) -> None:
        if not self._compressed:
            chunk = self._source.read(_CHUNK)
            if not chunk:
                if not self._inflate.eof:
                    raise ArchiveError("Truncated gzip stream")
                self._done = True
                return
            self._hash.update(chunk)
            self.size += len(chunk)
            if self._inflate.eof:
                raise ArchiveError("Data after the end of the gzip stream")
            self._compressed = chunk
        raw = self._inflate.decompress(self._compressed, _CHUNK)
        self._compressed = self._inflate.unconsumed_tail
        if self._inflate.unused_data:
            raise ArchiveError("Data after the end of the gzip stream")
        self.unpacked += len(raw)
        if self.unpacked > self._max_unpacked:
            raise ArchiveError("The task is too large when unpacked")
        self._buffer.extend(raw)

    def read(self, count: int) -> bytes:
        """`count` bytes, or fewer only at the end of the stream."""
        while len(self._buffer) < count and not self._done:
            self._fill()
        data = bytes(self._buffer[:count])
        del self._buffer[:count]
        return data

    def drain(self) -> None:
        """Read to the end, so the gzip checksum is verified. Only zero bytes
        may follow the tar end marker."""
        while True:
            data = self.read(_CHUNK)
            if not data:
                return
            if any(data):
                raise ArchiveError("Data after the end of the tar archive")


def _pax_records(body: bytes) -> dict[str, str]:
    records = {}
    while body:
        space = body.find(b" ")
        if space < 1 or not body[:space].isdigit():
            raise ArchiveError("Invalid tar header")
        length = int(body[:space])
        if length <= space + 2 or length > len(body) or body[length - 1 : length] != b"\n":
            raise ArchiveError("Invalid tar header")
        key, separator, value = body[space + 1 : length - 1].partition(b"=")
        if not separator:
            raise ArchiveError("Invalid tar header")
        records[key.decode("utf-8")] = value.decode("utf-8")
        body = body[length:]
    return records


def _exactly(stream: _Gunzip, count: int, what: str) -> bytes:
    data = stream.read(count)
    if len(data) != count:
        raise ArchiveError(f"Truncated {what}")
    return data


def _kind(info: tarfile.TarInfo) -> str | None:
    if info.isdir():
        return "dir"
    if info.isfile():
        return "file"
    if info.issym():
        return "symlink"
    if info.islnk():
        return "hardlink"
    return None


def _scan(stream: _Gunzip, keep: Collection[str], sink: Sink | None) -> ScannedArchive:
    entries: dict[str, str] = {}
    explicit: set[str] = set()
    files: list[dict[str, Any]] = []
    links: dict[str, dict[str, str]] = {}
    utf8: dict[str, bool] = {}
    kept: dict[str, bytes] = {}
    pending: dict[str, str] = {}
    global_pax: dict[str, str] = {}
    budget = 0

    def spend(amount: int) -> None:
        nonlocal budget
        budget += amount
        if budget > MAX_MANIFEST_BYTES:
            raise ArchiveError("The task has too many files to list")

    while True:
        block = stream.read(_BLOCK)
        if not block:
            break
        if len(block) != _BLOCK:
            raise ArchiveError("Truncated tar header")
        if block == bytes(_BLOCK):
            stream.drain()
            break
        info = tarfile.TarInfo.frombuf(block, "utf-8", "strict")
        if info.type in _TAR_METADATA:
            if not 0 <= info.size <= _MAX_TAR_HEADER:
                raise ArchiveError("Tar header is too large")
            body = _exactly(stream, info.size, "tar header")
            _exactly(stream, -info.size % _BLOCK, "tar header")
            if info.type == tarfile.XHDTYPE:
                pending.update(_pax_records(body))
            elif info.type == tarfile.XGLTYPE:
                global_pax.update(_pax_records(body))
            else:
                key = "path" if info.type == tarfile.GNUTYPE_LONGNAME else "linkpath"
                pending[key] = body.rstrip(b"\0").decode("utf-8")
            if len(canonical({**global_pax, **pending})) > _MAX_TAR_HEADER:
                raise ArchiveError("Tar header is too large")
            continue

        attributes = {**global_pax, **pending}
        pending = {}
        if info.issparse() or any(key.startswith("GNU.sparse") for key in attributes):
            raise ArchiveError("Sparse files aren't supported")
        name = attributes.get("path", info.name)
        target = attributes.get("linkpath", info.linkname)
        size = int(attributes["size"]) if "size" in attributes else info.size
        path = safe_path(name.rstrip("/") if info.isdir() else name)
        if path in explicit or (path in entries and not info.isdir()):
            raise ArchiveError(f"Two entries for one path: {path}")
        explicit.add(path)
        kind = _kind(info)
        if kind is None or size < 0 or (kind != "file" and size != 0):
            raise ArchiveError(f"Not a file, directory or link: {path}")
        ancestor = posixpath.dirname(path)
        while ancestor:
            if entries.get(ancestor, "dir") != "dir":
                raise ArchiveError(f"Path runs through a file or link: {path}")
            if ancestor not in entries:
                spend(len(ancestor.encode()) + 8)
            entries[ancestor] = "dir"
            ancestor = posixpath.dirname(ancestor)
        entries[path] = kind

        if kind in ("symlink", "hardlink"):
            _link_target(path, target, kind)
            links[path] = {"path": path, "target": target, "kind": kind}
            spend(len(canonical(links[path])))
        elif kind == "file":
            if path in keep and size > _MAX_KEPT_FILE:
                raise ArchiveError(f"{path} is larger than 1 MiB")
            sha = hashlib.sha256()
            decoder = codecs.getincrementaldecoder("utf-8")("strict")
            is_utf8 = True
            content = bytearray()
            remaining = size
            mode = 0o755 if info.mode & 0o111 else 0o644
            if sink is not None:
                sink.start(path, mode)
            while remaining:
                body = stream.read(min(_CHUNK, remaining))
                if not body:
                    raise ArchiveError(f"Truncated file: {path}")
                remaining -= len(body)
                sha.update(body)
                if sink is not None:
                    sink.write(body)
                if path in keep:
                    content.extend(body)
                if is_utf8:
                    try:
                        decoder.decode(body)
                    except UnicodeError:
                        is_utf8 = False
            if is_utf8:
                try:
                    decoder.decode(b"", final=True)
                except UnicodeError:
                    is_utf8 = False
            utf8[path] = is_utf8
            if path in keep:
                kept[path] = bytes(content)
            if sink is not None:
                sink.end()
            entry = {
                "path": path,
                "sha256": sha.hexdigest(),
                "size": size,
                "mode": mode,
            }
            files.append(entry)
            spend(len(canonical(entry)))
        else:
            spend(len(path.encode()) + 8)
        _exactly(stream, -size % _BLOCK, "tar padding")

    if pending:
        raise ArchiveError("Invalid tar header")
    resolved = _resolve_links(entries, links)
    by_path = {entry["path"]: entry for entry in files}
    for path, link in links.items():
        final = resolved[path]
        if entries[final] == "file":
            utf8[path] = utf8[final]
        if link["kind"] == "hardlink":
            entry = {**by_path[final], "path": path}
            spend(len(canonical(entry)))
            files.append(entry)

    folded: dict[str, str] = {}
    for path in entries:
        key = unicodedata.normalize("NFC", path).casefold()
        if key in folded:
            raise ArchiveError(f"Two paths differ only by case: {folded[key]} and {path}")
        folded[key] = path

    directories = sorted(path for path, kind in entries.items() if kind == "dir")
    manifest: dict[str, Any] = {
        "schema": MANIFEST_SCHEMA,
        "directories": directories,
        "files": sorted(files, key=lambda entry: entry["path"]),
    }
    symlinks = [link for link in links.values() if link["kind"] == "symlink"]
    if symlinks:
        manifest["links"] = sorted(symlinks, key=lambda link: link["path"])
    return ScannedArchive(
        sha256=stream.sha256,
        size=stream.size,
        content_hash=digest(canonical(manifest)),
        manifest=manifest,
        links=links,
        resolved=resolved,
        directories=frozenset(directories)
        | {path for path, final in resolved.items() if entries[final] == "dir"},
        files=utf8,
        kept=kept,
    )


def scan(
    source: IO[bytes],
    *,
    max_unpacked: int,
    keep: Collection[str] = (),
    sink: Sink | None = None,
) -> ScannedArchive:
    """Read a whole `tar.gz` from `source` and describe what it unpacks to.

    Refuses anything that can't be unpacked safely everywhere: a path or link
    that leaves the folder, a device or other special file, two entries for one
    path, two paths that differ only by case, trailing data. `keep` names files
    whose bytes are returned, each at most 1 MiB. `sink` is given the regular
    files as they are read, before the whole archive has been checked: it must
    write somewhere that can be thrown away.
    """
    stream = _Gunzip(source, max_unpacked)
    try:
        return _scan(stream, frozenset(keep), sink)
    except ArchiveError:
        raise
    # ValueError too: a number in a header can be malformed in ways only
    # `int` finds, such as more digits than Python will convert.
    except (zlib.error, tarfile.TarError, EOFError, ValueError) as exc:
        raise ArchiveError("Not a valid tar.gz archive") from exc
