"""Downloading task versions into folders, and whole releases into one folder.

A task's folder appears only once its archive and what it unpacked to have matched
the hashes the Hub gave. A folder that is already there is checked the same way:
left alone if it matches, and never written over if it doesn't.
"""

import contextlib
import os
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import BoundedSemaphore
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

from . import archive, folder, transfer
from .exceptions import (
    HubError,
    IntegrityError,
    NotFoundError,
    PrimeHubError,
    StorageError,
    TaskFolderError,
    TransportError,
)
from .http import HubHTTP, segment, task_path
from .models import ArchiveLink, Manifest, ManifestTask, TasksetRelease, TaskVersion
from .refs import Ref
from .transfer import Progress, TransferItem, TransferReport

# Archives come from storage, not through the Hub, and are mostly small, so it's the
# number of connections that decides the speed.
JOBS = 128
MANIFEST_FILE = "manifest.json"
PATHS_FILE = "paths.json"
TASKS_FOLDER = "tasks"
_STAGING = ".prime-hub-"
_SPOOL_BYTES = 1024**2
_LONGEST_FOLDER = 180
# Signing a link takes the Hub over a millisecond, so a short first page gets the
# downloads going while the next is made.
_FIRST_LINKS = 200
_LINKS = 1000
# For tasks by name, where the order of the answers doesn't matter.
_LINKS_PER_LOOK_UP = 250
_LOOK_UPS = 4
# What storage answers to a link that is no longer good.
_LINK_EXPIRED = frozenset({400, 401, 403})

# Unpacking is mostly Python, so it goes no faster on more threads than this.
_UNPACK_JOBS = 4
_unpacking = BoundedSemaphore(_UNPACK_JOBS)


def destination_of(path: Path) -> Path:
    """Where a download goes. The parent may be reached through links, as `/tmp` is
    on macOS; the folder itself must not be one."""
    if path.is_symlink():
        raise TaskFolderError(f"{path} is a symbolic link")
    return path.expanduser().parent.resolve() / path.name


def _is_free(target: Path) -> bool:
    """Nothing there, or an empty folder."""
    if target.is_symlink():
        raise TaskFolderError(f"{target} is a symbolic link")
    if not target.exists():
        return True
    if not target.is_dir():
        raise TaskFolderError(f"{target} exists and isn't a folder")
    return next(target.iterdir(), None) is None


def holds(target: Path, content_hash: str) -> bool:
    """True if `target` holds exactly this content, False if it's free to write.
    Anything else there is the user's, and an error."""
    if _is_free(target):
        return False
    with _unpacking:
        matches = folder.content_hash(target) == content_hash
    if not matches:
        raise TaskFolderError(
            f"{target} already holds something else, or was edited. It was left alone."
        )
    return True


def _unpack(source, target: Path, version: TaskVersion) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=_STAGING, dir=target.parent) as staging:
        unpacked = Path(staging) / "task"
        with _unpacking:
            try:
                scanned = folder.unpack(source, unpacked, size=version.archive_size)
            except archive.ArchiveError as exc:
                raise IntegrityError(str(exc)) from exc
        if scanned.sha256 != version.archive_sha256:
            raise IntegrityError("The download isn't the archive the Hub described")
        if scanned.content_hash != version.content_hash:
            raise IntegrityError("The archive doesn't unpack to the version's content")
        with contextlib.suppress(OSError):
            # Free, so absent or empty. Windows doesn't rename onto a folder.
            target.rmdir()
        try:
            os.rename(unpacked, target)
        except OSError:
            # Another download of the same task can have finished first.
            if not holds(target, version.content_hash):
                raise


def save(
    http: HubHTTP,
    version: TaskVersion,
    target: Path,
    link: Callable[[], str],
    renew: Callable[[], str],
) -> str:
    """Put one version in `target`: `downloaded`, or `skipped` if it's there. `link`
    is asked only when something has to be downloaded, `renew` if that link has
    stopped working."""
    if holds(target, version.content_hash):
        return "skipped"
    with tempfile.SpooledTemporaryFile(max_size=_SPOOL_BYTES) as source:
        try:
            http.fetch(link(), source, size=version.archive_size)
        except StorageError as exc:
            if exc.status_code not in _LINK_EXPIRED:
                raise
            http.fetch(renew(), source, size=version.archive_size)
        _unpack(source, target, version)
    return "downloaded"


def archive_link(http: HubHTTP, ref: Ref) -> ArchiveLink:
    params = {"version": ref.version} if ref.version else None
    return ArchiveLink.model_validate(
        http.request("GET", f"/task-archives/{task_path(ref.owner, ref.name)}", params=params)
    )


def archive_links(http: HubHTTP, refs: Sequence[Ref]) -> List[Union[ArchiveLink, PrimeHubError]]:
    """A link for each task, or why there is none, in order. Many to a request."""
    results: List[Union[ArchiveLink, PrimeHubError]] = [
        TransportError("The Hub gave no answer for this task") for _ in refs
    ]
    by_owner: Dict[str, List[int]] = {}
    for index, ref in enumerate(refs):
        by_owner.setdefault(ref.owner, []).append(index)
    groups = [
        (owner, indices[start : start + _LINKS_PER_LOOK_UP])
        for owner, indices in by_owner.items()
        for start in range(0, len(indices), _LINKS_PER_LOOK_UP)
    ]

    def look_up(group: Tuple[str, List[int]]) -> None:
        owner, indices = group
        tasks = [
            {"name": refs[i].name, **({"version": refs[i].version} if refs[i].version else {})}
            for i in indices
        ]
        try:
            answer = http.request("POST", f"/task-archives/{segment(owner)}", json={"tasks": tasks})
            outcomes = answer.get("results")
            if not isinstance(outcomes, list) or len(outcomes) != len(indices):
                raise TransportError("The Hub answered for another number of tasks")
            for index, outcome in zip(indices, outcomes):
                error = outcome.get("error")
                if error:
                    results[index] = NotFoundError(
                        404, error["code"], error["message"], error.get("details")
                    )
                else:
                    results[index] = ArchiveLink.model_validate(
                        {**outcome, "expires_at": answer["expires_at"]}
                    )
        except PrimeHubError as exc:
            for index in indices:
                results[index] = exc

    for _ in transfer.unordered(groups, look_up, _LOOK_UPS):
        pass
    return results


def version_link(http: HubHTTP, version_id: str) -> ArchiveLink:
    return ArchiveLink.model_validate(
        http.request("GET", f"/task-versions/{segment(version_id)}/archive")
    )


def download(http: HubHTTP, link: ArchiveLink, target: Path) -> TransferItem:
    """One version, raising what goes wrong."""
    version = link.version
    target = destination_of(target)
    status = save(
        http,
        version,
        target,
        lambda: link.url,
        lambda: version_link(http, version.id).url,
    )
    return TransferItem(
        name=version.name,
        status=status,
        owner=version.owner,
        version=version.version,
        version_id=version.id,
        folder=str(target),
    )


def _failed(item: TransferItem, exc: Exception) -> TransferItem:
    item.status = "failed"
    item.error = str(exc) or type(exc).__name__
    item.error_code = exc.code if isinstance(exc, HubError) else None
    return item


# --- folder names -------------------------------------------------------------


def folder_names(tasks: Sequence[Tuple[str, str, str]]) -> List[str]:
    """A folder for each `(owner, name, id)`, in order, the same every time.

    It's the task's name with `/` as `--`. Where that isn't enough to tell two tasks
    apart, or the name is too long for a folder, the owner or the id is added.
    """

    def usable(name: str) -> bool:
        try:
            archive.safe_path(name)
        except archive.ArchiveError:
            return False
        return len(name.encode()) <= _LONGEST_FOLDER

    plain = [name.replace("/", "--") for _, name, _ in tasks]
    names = [name if usable(name) else f"task-{task[2]}" for name, task in zip(plain, tasks)]
    for suffix in (lambda task: task[0], lambda task: task[2]):
        counts = Counter(name.casefold() for name in names)
        names = [
            name if counts[name.casefold()] == 1 else f"{name}--{suffix(task)}"
            for name, task in zip(names, tasks)
        ]
    if len({name.casefold() for name in names}) != len(names) or not all(map(usable, names)):
        names = [f"task-{task[2]}" for task in tasks]
    return names


# --- a selection of tasks -----------------------------------------------------


def download_many(
    http: HubHTTP,
    refs: Iterable[Ref],
    destination: Path,
    *,
    jobs: int = JOBS,
    progress: Optional[Progress] = None,
) -> TransferReport:
    """Each task in a folder of its own directly under `destination`."""
    wanted = list(dict.fromkeys(refs))
    destination = destination_of(destination)
    jobs = transfer.download_jobs(jobs)
    # Named by what was asked for, so that a task that fails now leaves the others in
    # the folders they will have when it is asked for again.
    folders = folder_names(
        [(ref.owner, ref.name, archive.digest(str(ref).encode())[:12]) for ref in wanted]
    )
    items = [TransferItem(name=ref.name, owner=ref.owner, version=ref.version) for ref in wanted]
    found: List[Tuple[int, ArchiveLink]] = []
    for index, link in enumerate(archive_links(http, wanted)):
        if isinstance(link, ArchiveLink):
            found.append((index, link))
        else:
            _failed(items[index], link)

    def fetch(entry: Tuple[int, ArchiveLink]) -> None:
        index, link = entry
        try:
            items[index] = download(http, link, destination / folders[index])
        except (PrimeHubError, OSError) as exc:
            _failed(items[index], exc)

    finished = len(wanted) - len(found)
    if progress and finished:
        progress(finished, len(wanted))
    for _ in transfer.unordered(found, fetch, jobs):
        finished += 1
        if progress:
            progress(finished, len(wanted))
    return TransferReport(items, destination=str(destination))


# --- a release ----------------------------------------------------------------


@dataclass
class ReleaseManifest:
    """A release's manifest, and the exact bytes its hash is taken over."""

    release: TasksetRelease
    manifest: Manifest
    data: bytes


def release_path(owner: str, name: str, release: str) -> str:
    return f"/tasksets/{segment(owner)}/{segment(name)}/releases/{segment(release)}"


def fetch_manifest(http: HubHTTP, owner: str, name: str, release: str) -> ReleaseManifest:
    answer = http.request("GET", f"{release_path(owner, name, release)}/manifest")
    described = TasksetRelease.model_validate(answer["release"])
    with tempfile.SpooledTemporaryFile(max_size=64 * 1024**2) as output:
        http.fetch(answer["url"], output)
        data = output.read()
    if archive.digest(data) != described.manifest_sha256:
        raise IntegrityError("The manifest isn't the one the Hub described")
    try:
        manifest = Manifest.model_validate_json(data)
    except ValueError as exc:
        raise IntegrityError(f"The manifest can't be read: {exc}") from exc
    return ReleaseManifest(described, manifest, data)


def _links(
    http: HubHTTP, release: str, wanted: Dict[str, ManifestTask]
) -> Iterator[Tuple[ManifestTask, str]]:
    """A link for each wanted version, one page at a time and one page ahead."""

    def page(cursor: Optional[str]) -> Dict:
        params = {"limit": _LINKS, "cursor": cursor} if cursor else {"limit": _FIRST_LINKS}
        return http.request("GET", f"{release}/archives", params=params)

    missing = len(wanted)
    if not missing:
        return
    with ThreadPoolExecutor(max_workers=1) as ahead:
        following = ahead.submit(page, None)
        while missing:
            answer = following.result()
            cursor = answer.get("next_cursor")
            items = answer["items"]
            missing -= sum(1 for link in items if link["version_id"] in wanted)
            if missing and not cursor:
                raise IntegrityError("The release has fewer archives than its manifest lists")
            if missing:
                following = ahead.submit(page, cursor)
            for link in items:
                task = wanted.get(link["version_id"])
                if task is not None:
                    yield task, link["url"]


def _only_staging(destination: Path) -> bool:
    """A download that was killed before it had written its manifest."""
    return all(path.name.startswith(_STAGING) for path in destination.iterdir())


def _prepare(destination: Path, data: bytes) -> None:
    """Mark the folder as holding this release, or check that it does."""
    record = destination / MANIFEST_FILE
    for path in (record, destination / PATHS_FILE, destination / TASKS_FOLDER):
        if path.is_symlink():
            raise TaskFolderError(f"{path} is a symbolic link")
    if not _is_free(destination) and not _only_staging(destination):
        if not record.is_file():
            raise TaskFolderError(f"{destination} isn't empty. Choose another folder.")
        if record.read_bytes() != data:
            raise TaskFolderError(
                f"{destination} holds another release. Choose another folder for this one."
            )
        return
    destination.mkdir(parents=True, exist_ok=True)
    _write(record, data)


def _write(path: Path, data: bytes) -> None:
    """Whole or not at all, so an interrupted download leaves nothing half written."""
    handle, pending = tempfile.mkstemp(prefix=_STAGING, dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as output:
            output.write(data)
        os.chmod(pending, 0o644)
        os.replace(pending, path)
    except BaseException:
        Path(pending).unlink(missing_ok=True)
        raise


def download_release(
    http: HubHTTP,
    owner: str,
    name: str,
    destination: Path,
    *,
    release: str = "latest",
    jobs: int = JOBS,
    progress: Optional[Progress] = None,
) -> TransferReport:
    """`manifest.json`, `paths.json` (each version's folder), and the task folders
    under `tasks/`. Run again, it downloads only what is missing."""
    destination = destination_of(destination)
    jobs = transfer.download_jobs(jobs)
    fetched = fetch_manifest(http, owner, name, release)
    tasks = fetched.manifest.tasks
    _prepare(destination, fetched.data)
    names = folder_names([(task.owner, task.name, task.version_id) for task in tasks])
    targets = {
        task.version_id: destination / TASKS_FOLDER / name for task, name in zip(tasks, names)
    }
    paths = {task.version_id: f"{TASKS_FOLDER}/{name}" for task, name in zip(tasks, names)}
    _write(destination / PATHS_FILE, archive.canonical(paths))
    (destination / TASKS_FOLDER).mkdir(exist_ok=True)

    items = {
        task.version_id: TransferItem(
            name=task.name,
            owner=task.owner,
            version=task.version,
            version_id=task.version_id,
            folder=str(targets[task.version_id]),
        )
        for task in tasks
    }

    def check(task: ManifestTask) -> None:
        item = items[task.version_id]
        try:
            if holds(targets[task.version_id], task.content_hash):
                item.status = "skipped"
            else:
                item.status = "wanted"
        except (PrimeHubError, OSError) as exc:
            _failed(item, exc)

    finished = 0

    def tell(count: int = 1) -> None:
        nonlocal finished
        finished += count
        if progress:
            progress(finished, len(tasks))

    for _ in transfer.unordered(tasks, check, _UNPACK_JOBS):
        pass
    wanted = {task.version_id: task for task in tasks if items[task.version_id].status == "wanted"}
    if len(wanted) < len(tasks):
        tell(len(tasks) - len(wanted))

    def fetch(entry: Tuple[ManifestTask, str]) -> None:
        task, url = entry
        item = items[task.version_id]
        try:
            item.status = save(
                http,
                _version_of(task, fetched),
                targets[task.version_id],
                lambda: url,
                lambda: version_link(http, task.version_id).url,
            )
        except (PrimeHubError, OSError) as exc:
            _failed(item, exc)

    path = release_path(owner, name, str(fetched.release.release))
    try:
        for _ in transfer.unordered(_links(http, path, wanted), fetch, jobs):
            tell()
    except PrimeHubError as exc:
        # The links stopped coming; what was downloaded stays.
        for item in items.values():
            if item.status == "wanted":
                _failed(item, exc)
        # Counts those that failed here and those that were still on their way.
        tell(len(tasks) - finished)
    return TransferReport([items[task.version_id] for task in tasks], str(destination))


def download_pinned(
    http: HubHTTP, fetched: ReleaseManifest, task: ManifestTask, target: Path
) -> TransferItem:
    """One task a release pins, checked against the hashes in the release's manifest."""
    target = destination_of(target)
    status = save(
        http,
        _version_of(task, fetched),
        target,
        lambda: version_link(http, task.version_id).url,
        lambda: version_link(http, task.version_id).url,
    )
    return TransferItem(
        name=task.name,
        status=status,
        owner=task.owner,
        version=task.version,
        version_id=task.version_id,
        folder=str(target),
    )


def _version_of(task: ManifestTask, fetched: ReleaseManifest) -> TaskVersion:
    return TaskVersion(
        id=task.version_id,
        owner=task.owner,
        name=task.name,
        version=task.version,
        task_type=fetched.manifest.task_type,
        content_hash=task.content_hash,
        archive_sha256=task.archive_sha256,
        archive_size=task.archive_size,
        created_at=fetched.release.created_at,
    )
