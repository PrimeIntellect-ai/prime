"""Uploading task folders: small ones several to a request, large ones in parts."""

import time
from dataclasses import dataclass
from pathlib import Path
from threading import BoundedSemaphore
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

import httpx

from . import batch, folder, transfer
from .exceptions import (
    ForbiddenError,
    HubError,
    PrimeHubError,
    StorageError,
    TaskFolderError,
    TransportError,
    UnauthorizedError,
)
from .http import NOT_TRANSIENT_CODES, HubHTTP, delay, segment
from .models import TaskVersion
from .refs import check_task_name
from .transfer import Progress, TransferItem, TransferReport

JOBS = 32
# Parts are 16 MiB and held in memory, so these two bound what large tasks take.
_PART_JOBS = 8
_LARGE_JOBS = 4
# Packing is mostly Python, so threads help only with large files.
_PACK_JOBS = 4
_ATTEMPTS = 3
# The Hub reads the whole archive back before it answers.
_COMPLETE_TIMEOUT = httpx.Timeout(900.0, connect=15.0)
# Codes that say "send it again", for one task or a whole upload.
_SEND_AGAIN = frozenset({"storage_error", "internal_error"})
_START_AGAIN = frozenset(
    {"upload_lost", "upload_expired", "upload_conflict", "upload_not_found", "upload_incomplete"}
)


@dataclass
class _Ready:
    item: TransferItem
    packed: folder.PackedTask
    data: bytes = b""


def named_folders(
    folders: Iterable[Union[str, Path]], *, name: Optional[str] = None
) -> List[Tuple[Path, TransferItem]]:
    """Each folder with the name it will have. A folder whose name can't be read
    becomes a failure of its own; one name twice stops everything, because the
    second would become a version of the first."""
    paths = [Path(path) for path in folders]
    if name is not None and len(paths) != 1:
        raise TaskFolderError("A name can only be given for one task")
    named: List[Tuple[Path, TransferItem]] = []
    seen: Dict[str, Path] = {}
    for path in paths:
        item = TransferItem(name=name or path.name, folder=str(path))
        try:
            item.name = check_task_name(name if name is not None else folder.task_name(path))
        except (TaskFolderError, OSError) as exc:
            item.error = str(exc)
        else:
            if item.name in seen:
                raise TaskFolderError(
                    f"{seen[item.name]} and {path} are both named {item.name!r}. "
                    "Give each task its own name."
                )
            seen[item.name] = path
        named.append((path, item))
    return named


def _fail(item: TransferItem, error: Exception) -> None:
    item.status = "failed"
    item.error = str(error) or type(error).__name__
    item.error_code = error.code if isinstance(error, HubError) else None


def _record(item: TransferItem, status: str, version: TaskVersion) -> None:
    item.status = status
    item.error = item.error_code = None
    item.owner = version.owner
    item.version = version.version
    item.version_id = version.id


class _Uploader:
    def __init__(
        self,
        http: HubHTTP,
        owner: str,
        description: Optional[str],
        labels: Sequence[str],
    ):
        self._http = http
        self._owner = owner
        self._large = BoundedSemaphore(_LARGE_JOBS)
        self._extra: Dict[str, Any] = {}
        if description:
            self._extra["description"] = description
        if labels:
            self._extra["labels"] = list(labels)

    def _declaration(self, ready: _Ready) -> Dict[str, Any]:
        return {
            "name": ready.item.name,
            "archive_sha256": ready.packed.archive_sha256,
            "content_hash": ready.packed.content_hash,
            **self._extra,
        }

    # --- packing ------------------------------------------------------------

    @staticmethod
    def pack(entry: Tuple[Path, TransferItem]) -> Union[TransferItem, _Ready]:
        path, item = entry
        if item.error is not None:
            return item
        try:
            return _Ready(item, folder.pack(path))
        except (TaskFolderError, OSError) as exc:
            _fail(item, exc)
            return item

    def groups(self, packed: Iterable[Union[TransferItem, _Ready]]) -> Iterator[List[Any]]:
        """Failures and large tasks alone, small tasks by the batch."""
        waiting: List[_Ready] = []
        held = 0
        for ready in packed:
            if isinstance(ready, TransferItem):
                yield [ready]
                continue
            if ready.packed.size > batch.MAX_ARCHIVE_BYTES:
                yield [ready]
                continue
            with ready.packed.archive as source:
                ready.data = source.read()
            full = len(waiting) == batch.MAX_TASKS
            if full or held + len(ready.data) > batch.MAX_ARCHIVE_BYTES:
                yield waiting
                waiting, held = [], 0
            waiting.append(ready)
            held += len(ready.data)
        if waiting:
            yield waiting

    # --- sending ------------------------------------------------------------

    def send(self, group: List[Any]) -> List[TransferItem]:
        first = group[0]
        if isinstance(first, TransferItem):
            return [first]
        if first.packed.size > batch.MAX_ARCHIVE_BYTES:
            with self._large, first.packed.archive:
                self._send_large(first)
            return [first.item]
        self._send_batch(group)
        return [ready.item for ready in group]

    def _send_batch(self, group: List[_Ready]) -> None:
        remaining = group
        for attempt in range(_ATTEMPTS):
            try:
                answer = self._http.request(
                    "POST",
                    f"/tasks/{segment(self._owner)}",
                    content=batch.encode(
                        [(self._declaration(ready), ready.data) for ready in remaining]
                    ),
                    content_type=batch.MEDIA_TYPE,
                )
                results = answer.get("results")
                if not isinstance(results, list) or len(results) != len(remaining):
                    raise TransportError("The Hub answered for another number of tasks")
                for ready, result in zip(remaining, results):
                    self._result(ready.item, result)
            except (UnauthorizedError, ForbiddenError):
                # The same for every other batch.
                raise
            except (PrimeHubError, ValueError) as exc:
                for ready in remaining:
                    _fail(ready.item, exc)
                return
            remaining = [r for r in remaining if r.item.error_code in _SEND_AGAIN]
            if not remaining or attempt + 1 == _ATTEMPTS:
                return
            time.sleep(delay(attempt))

    @staticmethod
    def _result(item: TransferItem, result: Dict[str, Any]) -> None:
        if result.get("status") in ("created", "exists") and result.get("version"):
            _record(item, result["status"], TaskVersion.model_validate(result["version"]))
            return
        error = result.get("error") or {}
        item.status = "failed"
        item.error = str(error.get("message") or "The Hub gave no reason")
        item.error_code = error.get("code")

    def _send_large(self, ready: _Ready) -> None:
        item = ready.item
        for attempt in range(_ATTEMPTS):
            try:
                started = self._http.request(
                    "POST",
                    "/task-uploads",
                    json={
                        **self._declaration(ready),
                        "owner": self._owner,
                        "size": ready.packed.size,
                    },
                )
                if started["status"] == "exists":
                    _record(item, "exists", TaskVersion.model_validate(started["version"]))
                    return
                self._put_parts(ready, started)
                done = self._http.request(
                    "POST",
                    f"/task-uploads/{segment(started['upload_id'])}/complete",
                    # A lost answer is found again by starting over, which says
                    # `exists`; asking twice would find no upload.
                    repeatable=False,
                    timeout=_COMPLETE_TIMEOUT,
                )
                self._result(item, done)
                return
            except (UnauthorizedError, ForbiddenError):
                raise
            except (PrimeHubError, OSError) as exc:
                _fail(item, exc)
                code = exc.code if isinstance(exc, HubError) else None
                again = (
                    isinstance(exc, (TransportError, StorageError))
                    or code in _SEND_AGAIN
                    or code in _START_AGAIN
                    or (
                        isinstance(exc, HubError)
                        and exc.status_code in (502, 503, 504)
                        and code not in NOT_TRANSIENT_CODES
                    )
                )
                if not again or attempt + 1 == _ATTEMPTS:
                    return
            time.sleep(delay(attempt))

    def _put_parts(self, ready: _Ready, started: Dict[str, Any]) -> None:
        source = ready.packed.archive
        offset = 0
        missing: List[Tuple[str, int, int]] = []
        for part in started["parts"]:
            if not part["uploaded"]:
                missing.append((part["url"], offset, part["size"]))
            offset += part["size"]
        if offset != ready.packed.size:
            raise TransportError("The Hub's parts don't add up to the archive")

        def read() -> Iterator[Tuple[str, bytes]]:
            for url, start, size in missing:
                source.seek(start)
                yield url, source.read(size)

        for _ in transfer.unordered(read(), lambda part: self._http.put(*part), _PART_JOBS):
            pass


def upload(
    http: HubHTTP,
    folders: Iterable[Union[str, Path]],
    *,
    owner: str,
    name: Optional[str] = None,
    description: Optional[str] = None,
    labels: Sequence[str] = (),
    jobs: int = JOBS,
    progress: Optional[Progress] = None,
) -> TransferReport:
    """Every folder's outcome, in the order given. Only what stops all of them, such
    as an owner you can't upload under, is raised."""
    transfer.check_jobs(jobs)
    named = named_folders(folders, name=name)
    uploader = _Uploader(http, owner, description, labels)
    packed = transfer.ordered(named, uploader.pack, _PACK_JOBS)
    finished = 0
    for items in transfer.unordered(uploader.groups(packed), uploader.send, jobs):
        finished += len(items)
        if progress:
            progress(finished, len(named))
    return TransferReport([item for _, item in named])
