"""Run a stored taskset release as Verifiers tasks, fetching each task when it first runs.

Loading the taskset reads the release's manifest and nothing else: every task starts as
a placeholder that carries its name and the version the release pins. A task's archive
is downloaded, checked against the manifest's hashes and parsed when its first episode
starts, so a run fetches only the tasks it runs. A process downloads a task at most
once, and its other episodes reuse the files.

Needs `prime-hub[verifiers]`. Verifiers loads it by the taskset id `prime-hub-taskset`.
"""

import asyncio
import logging
import tempfile
import tomllib
from collections import OrderedDict
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

from pydantic import Field, field_validator, model_validator
from verifiers.v1 import Taskset
from verifiers.v1.env import _as_error
from verifiers.v1.envs.single_agent import SingleAgentEnv
from verifiers.v1.episode import EnvInfo, Episode
from verifiers.v1.tasksets.harbor import HarborConfig, HarborData, HarborTask
from verifiers.v1.tasksets.harbor.taskset import parse_task
from verifiers.v1.trace import TraceTask

from . import refs
from .async_client import AsyncHubClient
from .client import HubClient
from .downloads import ReleaseManifest, folder_names
from .exceptions import TaskFolderError
from .models import ManifestTask

logger = logging.getLogger(__name__)

HARBOR = "harbor"


class HubTasksetConfig(HarborConfig):
    release: str = Field("", description="A pinned release: OWNER/NAME@RELEASE.")
    download_root: Path = Field(default_factory=lambda: Path.home() / ".cache/prime-hub/runs")
    download_jobs: int = Field(32, ge=1, le=256)
    """The most task downloads in flight at once, in one process."""
    reuse_download: bool = False
    """Keep downloaded tasks under `download_root`, by release, and reuse them on later
    runs. Off by default: each run fetches freshly checked files into a new folder."""
    exclude_gpu_tasks: bool = True
    """Leave out tasks that ask for GPUs."""

    @field_validator("release")
    @classmethod
    def _pinned(cls, value: str) -> str:
        if not value:
            return value
        try:
            ref = refs.parse(value)
        except TaskFolderError as exc:
            raise ValueError(str(exc)) from None
        if ref.version is None:
            raise ValueError(
                f"{value!r} pins no release: write OWNER/NAME@RELEASE. "
                "The latest release can't be reproduced."
            )
        return value

    @model_validator(mode="after")
    def _from_the_hub(self) -> "HubTasksetConfig":
        if self.repo or self.registry_path or self.registry_url:
            raise ValueError(
                "A stored taskset is named by `release`, without Harbor's own "
                "`repo`, `registry_path` or `registry_url`."
            )
        return self


class TaskUnavailable(ValueError):
    """This task can't run here. The message says why, and trying again won't help."""


class HubTaskData(HarborData):
    hub_taskset: str
    """The taskset, `owner/name`."""
    hub_release: int
    hub_release_id: str
    hub_task: str
    """The task, `owner/name`."""
    hub_task_version: int
    hub_task_version_id: str
    hub_content_hash: str
    hub_archive_sha256: str
    hub_archive_size: int
    hub_loaded: bool = True
    """False for a placeholder whose files aren't fetched yet."""


class HubTask(HarborTask):
    @classmethod
    def data_type(cls):
        return HubTaskData

    @property
    def key(self) -> str:
        # The pinned version is what a result is about, whatever the task is named later.
        return self.data.hub_task_version_id


_HUB_FIELDS = frozenset(name for name in HubTaskData.model_fields if name.startswith("hub_"))


def needs_gpu(config: dict) -> bool:
    boxes = [config.get("environment", {}), config.get("verifier", {}).get("environment", {})]
    return any((box.get("gpus") or 0) > 0 for box in boxes)


def _names(task: ManifestTask) -> Tuple[str, str, str]:
    """What `tasks` may call a pinned task: its name, with or without its owner, or the
    id of the version."""
    return task.name, f"{task.owner}/{task.name}", task.version_id


class _Store:
    """Fetches and parses a release's tasks on first use, for one download folder in this
    process. Episodes of one task share its download, at most `download_jobs` downloads
    run at once, and tasks parsed lately stay in memory."""

    KEEP_PARSED = 2048

    def __init__(self, config: HubTasksetConfig, manifest: ReleaseManifest):
        self.config = config
        self.manifest = manifest
        self.pinned: Dict[str, ManifestTask] = {
            task.version_id: task for task in manifest.manifest.tasks
        }
        self.failures: Dict[str, Tuple[str, str]] = {}
        """Version id -> (task name, reason), for tasks that can't run."""
        self._parsed: "OrderedDict[str, HubTask]" = OrderedDict()
        self._jobs = asyncio.Semaphore(config.download_jobs)
        self._client: Optional[AsyncHubClient] = None
        self._inflight: Dict[str, asyncio.Future] = {}

    async def close(self) -> None:
        pending = list(self._inflight.values())
        for future in pending:
            future.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        self._parsed.clear()
        client, self._client = self._client, None
        if client is not None:
            await client.close()

    async def materialize(self, task: HubTask) -> HubTask:
        version = task.data.hub_task_version_id
        if version in self.failures:
            raise TaskUnavailable(self.failures[version][1])
        if (parsed := self._parsed.get(version)) is not None:
            self._parsed.move_to_end(version)
            return parsed
        future = self._inflight.get(version)
        if future is None:
            future = self._inflight[version] = asyncio.ensure_future(self._load(task))
            future.add_done_callback(lambda _, v=version: self._inflight.pop(v, None))
        # Shielded: an episode that is cancelled mustn't cancel a download others wait on.
        return await asyncio.shield(future)

    async def _load(self, task: HubTask) -> HubTask:
        data = task.data
        folder = Path(data.task_dir)
        async with self._jobs:
            if self._client is None:
                self._client = AsyncHubClient()
            # Skips a folder that already holds this content, and checks one it writes.
            await self._client.tasksets.download_task(
                self.manifest, self.pinned[data.hub_task_version_id], folder
            )
        try:
            loaded = await asyncio.to_thread(self._parse, folder, task)
        except Exception as exc:
            # Harbor says a task can't run with ValueError, FileNotFoundError and others.
            reason = (str(exc).splitlines() or [type(exc).__name__])[0]
            self.failures[data.hub_task_version_id] = (data.name, reason)
            raise TaskUnavailable(reason) from exc
        self._parsed[data.hub_task_version_id] = loaded
        while len(self._parsed) > self.KEEP_PARSED:
            self._parsed.popitem(last=False)
        return loaded

    def _parse(self, folder: Path, task: HubTask) -> HubTask:
        data = task.data
        if self.config.exclude_gpu_tasks and needs_gpu(
            tomllib.loads((folder / "task.toml").read_text())
        ):
            raise TaskUnavailable("needs GPUs (set exclude_gpu_tasks = false to run it)")
        parsed = parse_task(folder, data.idx, self.config)
        kept = {"id", "name", "idx", *_HUB_FIELDS}
        loaded = HubTaskData.model_validate(
            {
                **parsed.model_dump(),
                **data.model_dump(include=kept),
                "task_dir": str(folder),
                "hub_loaded": True,
            }
        )
        return HubTask(loaded, task.config)


class HubTaskset(Taskset[HubTask, HubTasksetConfig]):
    manifest: Optional[ReleaseManifest] = None
    directory: Optional[Path] = None
    _members: List[Tuple[int, ManifestTask]] = []
    _folders: Dict[str, Path] = {}

    def __init__(self, config: HubTasksetConfig):
        super().__init__(config)
        # Verifiers copies a taskset shallowly to select, take or shuffle its tasks. The
        # copies of one run share these downloads.
        self._stores: Dict[Path, _Store] = {}

    async def close(self) -> None:
        for store in self._stores.values():
            await store.close()

    def load(self) -> Iterator[HubTask]:
        if not self.config.release:
            raise ValueError("Set --env.taskset.release OWNER/NAME@RELEASE.")
        if self.manifest is None:
            self._resolve()
        assert self.manifest is not None
        release = self.manifest.release
        for index, member in self._members:
            yield HubTask(
                HubTaskData(
                    id=member.version_id,
                    name=member.name,
                    idx=index,
                    task_dir=str(self._folders[member.version_id]),
                    hub_taskset=f"{release.owner}/{release.name}",
                    hub_release=release.release,
                    hub_release_id=release.id,
                    hub_task=f"{member.owner}/{member.name}",
                    hub_task_version=member.version,
                    hub_task_version_id=member.version_id,
                    hub_content_hash=member.content_hash,
                    hub_archive_sha256=member.archive_sha256,
                    hub_archive_size=member.archive_size,
                    hub_loaded=False,
                ),
                self.config.task,
            )

    async def materialize(self, task: HubTask) -> HubTask:
        """`task` with its files fetched and parsed. Raises `TaskUnavailable` if it can't
        run."""
        if task.data.hub_loaded:
            return task
        assert self.manifest is not None and self.directory is not None
        if self.directory not in self._stores:
            self._stores[self.directory] = _Store(self.config, self.manifest)
        return await self._stores[self.directory].materialize(task)

    @property
    def skipped(self) -> Dict[str, str]:
        """Task name -> why it didn't run, for the tasks fetched so far."""
        store = self._stores.get(self.directory) if self.directory is not None else None
        return dict(store.failures.values()) if store is not None else {}

    def _resolve(self) -> None:
        ref = refs.parse(self.config.release)
        with HubClient() as hub:
            manifest = hub.tasksets.manifest(ref.owner, ref.name, ref.version or "latest")
        if manifest.manifest.task_type != HARBOR:
            raise ValueError(
                f"{self.config.release} holds {manifest.manifest.task_type} tasks. "
                "Only Harbor tasks can be run from a stored taskset so far."
            )
        members = list(enumerate(manifest.manifest.tasks))
        if self.config.tasks is not None:
            wanted = set(self.config.tasks)
            members = [(i, m) for i, m in members if wanted.intersection(_names(m))]
            matched = {name for _, m in members for name in _names(m)}
            if missing := wanted - matched:
                raise ValueError(f"The release pins no such tasks: {sorted(missing)}")
        if not members:
            raise ValueError(f"{self.config.release} pins no tasks.")
        root = self.config.download_root.expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        if self.config.reuse_download:
            directory = root / manifest.release.id
        else:
            # A folder of its own, so nothing a run reads was written by another.
            directory = Path(tempfile.mkdtemp(prefix="release-", dir=root))
        pinned = manifest.manifest.tasks
        folders = folder_names([(task.owner, task.name, task.version_id) for task in pinned])
        self._folders = {
            task.version_id: directory / "tasks" / folder for task, folder in zip(pinned, folders)
        }
        self.manifest, self.directory, self._members = manifest, directory, members
        logger.info(
            "%s: %d tasks, fetched into %s as they run",
            self.config.release,
            len(members),
            directory,
        )


class HubTasksetEnv(SingleAgentEnv):
    """The taskset's own env: one agent, and each task fetched when its first episode
    starts. A task that can't run comes back as a failed episode that says why."""

    async def stop(self) -> None:
        try:
            await super().stop()
        finally:
            await self.taskset.close()

    async def run_episode(self, task, ctx, *, on_trace=None, on_discard=None):
        if isinstance(task.data, HubTaskData) and not task.data.hub_loaded:
            try:
                task = await self.taskset.materialize(task)
            except Exception as exc:  # noqa: BLE001 - on the episode, like any setup failure
                episode = Episode(
                    env=EnvInfo(id=self.config.env_id),
                    task=TraceTask(
                        type=type(task).__name__, data=task.data, key=task.key, hash=task.hash
                    ),
                )
                episode.errors.append(_as_error(exc))
                return episode
        return await super().run_episode(task, ctx, on_trace=on_trace, on_discard=on_discard)


__all__ = [
    "HubTask",
    "HubTaskData",
    "HubTaskset",
    "HubTasksetConfig",
    "HubTasksetEnv",
    "TaskUnavailable",
]
