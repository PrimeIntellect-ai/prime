"""Running many uploads or downloads at once, and reporting how each one went."""

import os
import sys
from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Set, TypeVar

from .exceptions import PrimeTasksError

T = TypeVar("T")
R = TypeVar("R")

# Called with how many tasks are finished and how many there are.
Progress = Callable[[int, int], None]


@dataclass
class TransferItem:
    """How one task's upload or download went."""

    name: str
    # Uploads: created, exists or failed. Downloads: downloaded, skipped or failed.
    status: str = "failed"
    owner: Optional[str] = None
    version: Optional[int] = None
    version_id: Optional[str] = None
    folder: Optional[str] = None
    error: Optional[str] = None
    error_code: Optional[str] = None


@dataclass
class TransferReport:
    items: List[TransferItem] = field(default_factory=list)
    destination: Optional[str] = None

    def count(self, status: str) -> int:
        return sum(1 for item in self.items if item.status == status)

    @property
    def failures(self) -> List[TransferItem]:
        return [item for item in self.items if item.status == "failed"]

    def raise_for_failures(self) -> None:
        if self.failures:
            raise TransferFailed(self)

    def as_dict(self) -> Dict[str, Any]:
        statuses: Dict[str, int] = {}
        for item in self.items:
            statuses[item.status] = statuses.get(item.status, 0) + 1
        result: Dict[str, Any] = {
            "total": len(self.items),
            "failed": len(self.failures),
            "statuses": statuses,
            "items": [
                {key: value for key, value in asdict(item).items() if value is not None}
                for item in self.items
            ],
        }
        if self.destination is not None:
            result["destination"] = self.destination
        return result


class TransferFailed(PrimeTasksError):
    """Some tasks of a transfer failed. Running it again does only those."""

    def __init__(self, report: TransferReport):
        self.report = report
        first = report.failures[0]
        super().__init__(
            f"{len(report.failures)} of {len(report.items)} tasks failed. "
            f"The first, {first.name}: {first.error}"
        )


def check_jobs(jobs: int) -> int:
    if jobs < 1:
        raise ValueError("`jobs` must be at least 1")
    return jobs


def download_jobs(jobs: int) -> int:
    """`jobs`, or fewer where this process may not open that many files: a download
    holds a connection and a file."""
    check_jobs(jobs)
    if sys.platform == "win32":
        return jobs
    try:
        limit = os.sysconf("SC_OPEN_MAX")
        open_now = len(os.listdir("/dev/fd"))
    except (OSError, ValueError):
        return jobs
    if limit <= 0:
        return jobs
    spare = limit - open_now - 32
    return max(1, min(jobs, spare // 2))


def unordered(items: Iterable[T], action: Callable[[T], R], jobs: int) -> Iterator[R]:
    """Results as they finish. `items` is read no faster than the work is done."""
    source = iter(items)
    pool = ThreadPoolExecutor(max_workers=jobs, thread_name_prefix="prime-tasks")
    pending: Set["Future[R]"] = set()
    try:
        exhausted = False
        while True:
            while not exhausted and len(pending) < jobs + 1:
                try:
                    pending.add(pool.submit(action, next(source)))
                except StopIteration:
                    exhausted = True
            if not pending:
                return
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                yield future.result()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def ordered(items: Iterable[T], action: Callable[[T], R], jobs: int) -> Iterator[R]:
    """Results in the order of `items`, at most `2 * jobs` ahead of the reader."""
    source = iter(items)
    pool = ThreadPoolExecutor(max_workers=jobs, thread_name_prefix="prime-tasks")
    pending: "deque[Future[R]]" = deque()
    try:
        exhausted = False
        while True:
            while not exhausted and len(pending) < 2 * jobs:
                try:
                    pending.append(pool.submit(action, next(source)))
                except StopIteration:
                    exhausted = True
            if not pending:
                return
            yield pending.popleft().result()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
