"""A task as a folder on disk: finding it, choosing its files, packing and hashing it."""

import gzip
import hashlib
import io
import os
import stat
import tarfile
import tempfile
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, Dict, Iterator, List, Optional, Tuple, Union

from pathspec import GitIgnoreSpec

from . import archive
from .exceptions import TaskFolderError

CONFIG_FILE = "task.toml"
IGNORE_FILE = ".hubignore"
MAX_DEPTH = 3
# What the Hub takes for one task.
MAX_ARCHIVE_BYTES = 5 * 1024**3
# An archive this size or smaller stays in memory while it waits to be sent.
MEMORY_BYTES = 8 * 1024**2

_ALWAYS_SKIP = frozenset({".git", ".venv", "__pycache__", ".pytest_cache"})
_SECRETS = GitIgnoreSpec.from_lines([".env", ".env.*", "!.env.example", "!.env.sample"])
# The default, 9, is slower for nearly the same size.
_GZIP_LEVEL = 6


def is_task(folder: Path) -> bool:
    return (folder / CONFIG_FILE).is_file()


def discover(folder: Union[str, Path], max_depth: int = MAX_DEPTH) -> List[Path]:
    """The task folders at or under `folder`, searching `max_depth` levels down. The
    search stops at a task: a `task.toml` inside one is one of its files."""
    folder = Path(folder)
    if folder.is_symlink() or not folder.is_dir():
        raise TaskFolderError(f"{folder} isn't a folder")
    if is_task(folder):
        return [folder]
    if max_depth < 1:
        return []
    found: List[Path] = []
    for child in sorted(folder.iterdir()):
        if child.name.startswith(".") or child.name in _ALWAYS_SKIP:
            continue
        if child.is_dir() and not child.is_symlink():
            found.extend(discover(child, max_depth - 1))
    return found


def read_config(folder: Path) -> Dict[str, Any]:
    try:
        return tomllib.loads((folder / CONFIG_FILE).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise TaskFolderError(f"{folder} has no {CONFIG_FILE}") from None
    except UnicodeDecodeError:
        raise TaskFolderError(f"{folder / CONFIG_FILE} isn't UTF-8") from None
    except tomllib.TOMLDecodeError as exc:
        raise TaskFolderError(f"{folder / CONFIG_FILE} isn't valid TOML: {exc}") from None


def task_name(folder: Union[str, Path]) -> str:
    """The name `task.toml` declares, or the folder's own."""
    folder = Path(folder)
    task = read_config(folder).get("task", {})
    if not isinstance(task, dict):
        raise TaskFolderError(f"{folder / CONFIG_FILE}: `task` must be a table")
    if "name" not in task:
        return folder.resolve().name
    name = task["name"]
    if not isinstance(name, str) or not name.strip():
        raise TaskFolderError(f"{folder / CONFIG_FILE}: the task's `name` must be a string")
    return name


def _rules(path: Path) -> Optional[GitIgnoreSpec]:
    if not path.is_file():
        return None
    try:
        return GitIgnoreSpec.from_lines(path.read_text(encoding="utf-8").splitlines())
    except ValueError as exc:
        # Not UTF-8, or a pattern that isn't one.
        raise TaskFolderError(f"{path} can't be read: {exc}") from exc


def files_of(folder: Path) -> Iterator[Path]:
    """What belongs to the task, in a fixed order: directories, files and links.

    Follows `.gitignore`, including the rules of the repository around the folder,
    and leaves out `.env` files. `.hubignore` at the task's root has the last word
    on both. Version control and caches are never included.
    """
    root = folder.resolve()
    override = _rules(root / IGNORE_FILE)
    inherited: List[Tuple[Path, GitIgnoreSpec]] = []
    ancestors = list(root.parents)
    repository = next((parent for parent in ancestors if (parent / ".git").exists()), None)
    if repository is not None:
        for parent in reversed(ancestors[: ancestors.index(repository) + 1]):
            rules = _rules(parent / ".gitignore")
            if rules is not None:
                inherited.append((parent, rules))

    def walk(directory: Path, specs: List[Tuple[Path, GitIgnoreSpec]]) -> Iterator[Path]:
        own = _rules(directory / ".gitignore")
        if own is not None:
            specs = [*specs, (directory, own)]
        for path in sorted(directory.iterdir()):
            if path.name in _ALWAYS_SKIP:
                continue
            is_directory = path.is_dir() and not path.is_symlink()
            suffix = "/" if is_directory else ""
            relative = path.relative_to(root).as_posix() + suffix
            excluded: Optional[bool] = None
            for base, spec in specs:
                verdict = spec.check_file(path.relative_to(base).as_posix() + suffix).include
                excluded = excluded if verdict is None else verdict
            # After `.gitignore`, so a `!.env` there doesn't upload a secret.
            excluded = excluded or _SECRETS.match_file(relative)
            if override is not None:
                verdict = override.check_file(relative).include
                excluded = excluded if verdict is None else verdict
            if excluded:
                continue
            yield path
            if is_directory:
                yield from walk(path, specs)

    yield from walk(root, inherited)


def write_archive(folder: Path, output: IO[bytes]) -> None:
    root = folder.resolve()
    with gzip.GzipFile(
        fileobj=output, mode="wb", compresslevel=_GZIP_LEVEL, mtime=0, filename=""
    ) as compressed:
        with tarfile.open(fileobj=compressed, mode="w", format=tarfile.PAX_FORMAT) as tar:
            for path in files_of(root):
                info = tarfile.TarInfo(archive.safe_path(path.relative_to(root).as_posix()))
                status = path.lstat()
                if stat.S_ISLNK(status.st_mode):
                    info.type = tarfile.SYMTYPE
                    info.linkname = os.readlink(path)
                    info.mode = 0o777
                    tar.addfile(info)
                elif stat.S_ISDIR(status.st_mode):
                    info.type = tarfile.DIRTYPE
                    info.mode = 0o755
                    tar.addfile(info)
                elif stat.S_ISREG(status.st_mode):
                    info.mode = 0o755 if status.st_mode & 0o111 else 0o644
                    info.size = status.st_size
                    with path.open("rb") as source:
                        tar.addfile(info, source)
                else:
                    raise archive.ArchiveError(f"Not a file, directory or link: {info.name}")


def _check_layout(scanned: archive.ScannedArchive) -> None:
    """What a Harbor task must hold, so a mistake shows before the upload. The Hub
    also checks `task.toml` against Harbor's schema."""
    if CONFIG_FILE not in scanned.kept:
        raise TaskFolderError(f"{CONFIG_FILE} must be a file at the root of the task")
    try:
        config = tomllib.loads(scanned.kept[CONFIG_FILE].decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise TaskFolderError(f"{CONFIG_FILE} isn't valid TOML: {exc}") from None
    # Without `environment/`, whatever runs the task defines the rest of its layout.
    if "environment" not in scanned.directories:
        return
    environment = config.get("environment")
    windows = isinstance(environment, dict) and environment.get("os") == "windows"
    test = f"tests/test.{'bat' if windows else 'sh'}"
    steps = config.get("steps")
    names = [
        step["name"]
        for step in (steps if isinstance(steps, list) else [])
        if isinstance(step, dict) and isinstance(step.get("name"), str)
    ]
    for name in names or [None]:
        prefix = f"steps/{name}/" if name else ""
        if not scanned.files.get(f"{prefix}instruction.md", False):
            raise TaskFolderError(f"{prefix}instruction.md is missing, or isn't UTF-8")
        if f"{prefix}{test}" not in scanned.files and test not in scanned.files:
            raise TaskFolderError(f"{prefix}{test} is missing")


@dataclass
class PackedTask:
    """A task ready to upload. `archive` is the caller's to close."""

    archive: IO[bytes]
    size: int
    archive_sha256: str
    content_hash: str


def pack(folder: Union[str, Path]) -> PackedTask:
    """Pack a task folder and check it as the Hub will."""
    folder = Path(folder)
    if not folder.is_dir():
        raise TaskFolderError(f"{folder} isn't a folder")
    output: IO[bytes] = tempfile.SpooledTemporaryFile(max_size=MEMORY_BYTES)
    try:
        write_archive(folder, output)
        size = output.tell()
        if size > MAX_ARCHIVE_BYTES:
            raise TaskFolderError("The task is larger than 5 GiB when packed")
        output.seek(0)
        scanned = archive.scan(
            output, max_unpacked=archive.unpacked_limit(size), keep={CONFIG_FILE}
        )
        _check_layout(scanned)
        output.seek(0)
    except TaskFolderError:
        output.close()
        raise
    except ValueError as exc:
        # What the archive rules refuse, and a name that isn't UTF-8.
        output.close()
        raise TaskFolderError(str(exc)) from exc
    except BaseException:
        output.close()
        raise
    return PackedTask(output, size, scanned.sha256, scanned.content_hash)


def content_hash(folder: Union[str, Path]) -> str:
    """The content hash of what is on disk now, with nothing left out."""
    directories: List[str] = []
    files: List[Dict[str, Any]] = []
    links: List[Dict[str, str]] = []
    pending = [(os.fspath(folder), "")]
    while pending:
        directory, prefix = pending.pop()
        with os.scandir(directory) as children:
            for child in children:
                name = prefix + child.name
                if child.is_symlink():
                    links.append(
                        {"path": name, "target": os.readlink(child.path), "kind": "symlink"}
                    )
                elif child.is_dir(follow_symlinks=False):
                    directories.append(name)
                    pending.append((child.path, f"{name}/"))
                elif child.is_file(follow_symlinks=False):
                    sha, size = hashlib.sha256(), 0
                    with open(child.path, "rb", buffering=0) as source:
                        mode = os.fstat(source.fileno()).st_mode
                        while chunk := source.read(256 * 1024):
                            sha.update(chunk)
                            size += len(chunk)
                    files.append(
                        {
                            "path": name,
                            "sha256": sha.hexdigest(),
                            "size": size,
                            "mode": 0o755 if mode & 0o111 else 0o644,
                        }
                    )
                else:
                    raise TaskFolderError(f"Not a file, directory or link: {name}")
    manifest: Dict[str, Any] = {
        "schema": archive.MANIFEST_SCHEMA,
        "directories": sorted(directories),
        "files": sorted(files, key=lambda entry: entry["path"]),
    }
    if links:
        manifest["links"] = sorted(links, key=lambda link: link["path"])
    return archive.digest(archive.canonical(manifest))


class _FolderSink:
    def __init__(self, root: Path):
        self._root = root
        self._made = {root}
        self._file: Optional[io.BufferedWriter] = None

    def mkdir(self, path: Path) -> None:
        if path not in self._made:
            path.mkdir(parents=True, exist_ok=True)
            self._made.add(path)

    def start(self, path: str, mode: int) -> None:
        target = self._root / path
        self.mkdir(target.parent)
        # `x`: two paths that are one file on this disk are an error, not a merge.
        self._file = target.open("xb")
        os.chmod(target, mode)

    def write(self, data: bytes) -> None:
        assert self._file is not None
        self._file.write(data)

    def end(self) -> None:
        self.close()

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None


def unpack(source: IO[bytes], root: Path, *, size: int) -> archive.ScannedArchive:
    """Unpack into `root`, which must not exist. Links are made last, once the whole
    archive has been read, so no file is ever written through one."""
    root.mkdir()
    sink = _FolderSink(root)
    try:
        scanned = archive.scan(source, max_unpacked=archive.unpacked_limit(size), sink=sink)
    finally:
        sink.close()
    for name in scanned.manifest["directories"]:
        sink.mkdir(root / name)
    for name, link in scanned.links.items():
        if link["kind"] == "hardlink":
            os.link(root / scanned.resolved[name], root / name)
        else:
            final = root / scanned.resolved[name]
            (root / name).symlink_to(link["target"], target_is_directory=final.is_dir())
    return scanned
