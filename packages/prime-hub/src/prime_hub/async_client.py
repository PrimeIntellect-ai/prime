"""The same client for asyncio.

Each call runs the synchronous client's on a thread, so the two can't come to differ.
The threads are this client's own: a program that downloads a task per episode doesn't
use up the event loop's default pool. Cancelling a call stops the waiting, not the
request; a download still only appears once it's whole.
"""

import asyncio
import functools
from concurrent.futures import ThreadPoolExecutor
from typing import (
    Any,
    Awaitable,
    Callable,
    Concatenate,
    Coroutine,
    Generic,
    Optional,
    ParamSpec,
    TypeVar,
)

import httpx

from .client import HubClient, Tasks, Tasksets

P = ParamSpec("P")
R = TypeVar("R")
S = TypeVar("S")

# Calls at once. A whole-taskset download is one call, with its own connections.
THREADS = 64


class _AsyncResource(Generic[S]):
    def __init__(self, resource: S, pool: ThreadPoolExecutor):
        self._resource = resource
        self._pool = pool

    def _run(self, call: Callable[[], R]) -> Awaitable[R]:
        return asyncio.get_running_loop().run_in_executor(self._pool, call)


def _awaitable(
    method: Callable[Concatenate[Any, P], R],
) -> Callable[Concatenate[Any, P], Coroutine[Any, Any, R]]:
    @functools.wraps(method)
    async def call(self: Any, /, *args: P.args, **kwargs: P.kwargs) -> R:
        return await self._run(functools.partial(method, self._resource, *args, **kwargs))

    return call


class AsyncTasks(_AsyncResource[Tasks]):
    list = _awaitable(Tasks.list)
    get = _awaitable(Tasks.get)
    get_version = _awaitable(Tasks.get_version)
    upload = _awaitable(Tasks.upload)
    download = _awaitable(Tasks.download)
    download_version = _awaitable(Tasks.download_version)
    download_many = _awaitable(Tasks.download_many)
    archive_link = _awaitable(Tasks.archive_link)
    archive_links = _awaitable(Tasks.archive_links)
    update = _awaitable(Tasks.update)
    archive = _awaitable(Tasks.archive)
    restore = _awaitable(Tasks.restore)
    label = _awaitable(Tasks.label)


class AsyncTasksets(_AsyncResource[Tasksets]):
    list = _awaitable(Tasksets.list)
    get = _awaitable(Tasksets.get)
    create = _awaitable(Tasksets.create)
    get_or_create = _awaitable(Tasksets.get_or_create)
    update = _awaitable(Tasksets.update)
    archive = _awaitable(Tasksets.archive)
    restore = _awaitable(Tasksets.restore)
    members = _awaitable(Tasksets.members)
    add = _awaitable(Tasksets.add)
    remove = _awaitable(Tasksets.remove)
    release = _awaitable(Tasksets.release)
    releases = _awaitable(Tasksets.releases)
    get_release = _awaitable(Tasksets.get_release)
    manifest = _awaitable(Tasksets.manifest)
    download_task = _awaitable(Tasksets.download_task)
    download = _awaitable(Tasksets.download)


class AsyncHubClient:
    """`HubClient` for asyncio. `progress` callbacks are called from other threads."""

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        user_agent: Optional[str] = None,
        transport: Optional[httpx.BaseTransport] = None,
    ):
        self._client = HubClient(
            api_key=api_key, base_url=base_url, user_agent=user_agent, transport=transport
        )
        self._pool = ThreadPoolExecutor(max_workers=THREADS, thread_name_prefix="prime-hub")
        self.tasks = AsyncTasks(self._client.tasks, self._pool)
        self.tasksets = AsyncTasksets(self._client.tasksets, self._pool)

    async def close(self) -> None:
        # Off the loop: it waits for the calls still running.
        await asyncio.to_thread(self._pool.shutdown, wait=True, cancel_futures=True)
        self._client.close()

    async def __aenter__(self) -> "AsyncHubClient":
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()
