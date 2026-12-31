"""The Hub's stored tasks and tasksets, as a Python client."""

import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Union

import httpx

from . import downloads, uploads
from .exceptions import ConflictError, NotFoundError, PrimeHubError
from .http import HubHTTP, segment, task_path
from .models import (
    ArchiveLink,
    LabelsResult,
    MembersResult,
    ReleaseOutcome,
    ResultOutcome,
    Task,
    TaskDetail,
    TaskResult,
    Taskset,
    TasksetDetail,
    TasksetMember,
    TasksetRelease,
    TaskVersionDetail,
)
from .refs import Ref, parse
from .transfer import Progress, TransferItem, TransferReport

Sort = Literal["newest", "name"]
PathLike = Union[str, Path]

_PAGE = 1000
_RESULTS_PAGE = 100
# What the Hub takes in one edit of labels or members.
MAX_PER_EDIT = 1000


class _Keep:
    """A field an edit leaves alone, since None clears a description."""


KEEP = _Keep()


def _chunks(names: Sequence[str]) -> Iterable[List[str]]:
    for start in range(0, len(names), MAX_PER_EDIT):
        yield list(names[start : start + MAX_PER_EDIT])


class _Resource:
    def __init__(self, http: HubHTTP):
        self._http = http

    def _pages(
        self, path: str, params: Dict[str, Any], limit: Optional[int], *, most: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        cursor: Optional[str] = None
        most = most or _PAGE
        while limit is None or len(items) < limit:
            size = most if limit is None else min(most, limit - len(items))
            query = {key: value for key, value in params.items() if value is not None}
            query["limit"] = size
            if cursor:
                query["cursor"] = cursor
            page = self._http.request("GET", path, params=query)
            items.extend(page["items"])
            cursor = page.get("next_cursor")
            if not cursor:
                break
        return items


def _ref(task: Union[str, Ref]) -> Ref:
    return parse(task) if isinstance(task, str) else task


class Tasks(_Resource):
    """Stored tasks. Each has numbered versions, which never change."""

    def list(
        self,
        *,
        owner: Optional[str] = None,
        labels: Sequence[str] = (),
        sort: Sort = "newest",
        archived: bool = False,
        limit: Optional[int] = None,
        model: Optional[str] = None,
        harness: Optional[str] = None,
        min_passes: Optional[int] = None,
        max_passes: Optional[int] = None,
        attempts: Optional[int] = None,
        check: Optional[str] = None,
        passed: Optional[bool] = None,
        author: Optional[str] = None,
    ) -> List[Task]:
        """The tasks you can read; with `labels`, those that have every one.

        The filters from `model` on are on the results of a task's latest version, and
        there on each author's newest. One result has to match all of `model`, `harness`,
        `min_passes`, `max_passes` and `attempts`. `passed` is how `check` came out.
        """
        params = {
            "owner": owner,
            "label": list(labels) or None,
            "sort": sort,
            "archived": "true" if archived else None,
            "model": model,
            "harness": harness,
            "min_passes": min_passes,
            "max_passes": max_passes,
            "attempts": attempts,
            "check": check,
            "check_result": None if passed is None else "passed" if passed else "failed",
            "author": author,
        }
        return [Task.model_validate(item) for item in self._pages("/tasks", params, limit)]

    def get(self, owner: str, name: str, *, version: Optional[int] = None) -> TaskDetail:
        params = {"version": version} if version else None
        return TaskDetail.model_validate(
            self._http.request("GET", f"/tasks/{task_path(owner, name)}", params=params)
        )

    def get_version(self, version_id: str) -> TaskVersionDetail:
        return TaskVersionDetail.model_validate(
            self._http.request("GET", f"/task-versions/{segment(version_id)}")
        )

    def upload(
        self,
        folders: Union[PathLike, Iterable[PathLike]],
        *,
        owner: str,
        name: Optional[str] = None,
        description: Optional[str] = None,
        labels: Sequence[str] = (),
        jobs: int = uploads.JOBS,
        progress: Optional[Progress] = None,
    ) -> TransferReport:
        """Upload task folders under `owner`. New content becomes a task's next version;
        the same content again finds the version it already has.

        One folder's failure doesn't stop the others: see the report's `failures`, or
        call its `raise_for_failures()`. A description and labels apply to the tasks
        this creates. `label` sets them on tasks that were already there.
        """
        paths = [folders] if isinstance(folders, (str, Path)) else folders
        return uploads.upload(
            self._http,
            paths,
            owner=owner,
            name=name,
            description=description,
            labels=labels,
            jobs=jobs,
            progress=progress,
        )

    def download(self, task: Union[str, Ref], destination: PathLike) -> TransferItem:
        """Put one version of a task (`owner/name` or `owner/name@version`) in the folder
        `destination`."""
        link = downloads.archive_link(self._http, _ref(task))
        return downloads.download(self._http, link, Path(destination))

    def download_version(self, version_id: str, destination: PathLike) -> TransferItem:
        """The same by a version's id, which a manifest lists and a rename doesn't change."""
        link = downloads.version_link(self._http, version_id)
        return downloads.download(self._http, link, Path(destination))

    def download_many(
        self,
        tasks: Iterable[Union[str, Ref]],
        destination: PathLike,
        *,
        jobs: int = downloads.JOBS,
        progress: Optional[Progress] = None,
    ) -> TransferReport:
        """Each task in a folder of its own under `destination`."""
        return downloads.download_many(
            self._http,
            [_ref(task) for task in tasks],
            Path(destination),
            jobs=jobs,
            progress=progress,
        )

    def archive_link(self, task: Union[str, Ref]) -> ArchiveLink:
        """A link to the `tar.gz`, for a caller that downloads it its own way."""
        return downloads.archive_link(self._http, _ref(task))

    def archive_links(
        self, tasks: Iterable[Union[str, Ref]]
    ) -> List[Union[ArchiveLink, PrimeHubError]]:
        """The same for many tasks, in order. One that can't be had is its error."""
        return downloads.archive_links(self._http, [_ref(task) for task in tasks])

    def update(
        self,
        owner: str,
        name: str,
        *,
        new_name: Optional[str] = None,
        description: Union[str, None, _Keep] = KEEP,
        labels: Optional[Sequence[str]] = None,
    ) -> TaskDetail:
        """Rename a task or change its description; `labels` replaces all of them."""
        body: Dict[str, Any] = {}
        if new_name is not None:
            body["new_name"] = new_name
        if not isinstance(description, _Keep):
            body["description"] = description
        if labels is not None:
            body["labels"] = list(labels)
        return self._patch(owner, name, body, repeatable=new_name is None)

    def archive(self, owner: str, name: str) -> TaskDetail:
        """Hide a task from lists and stop new versions. Nothing is deleted."""
        return self._patch(owner, name, {"archived": True})

    def restore(self, owner: str, name: str) -> TaskDetail:
        return self._patch(owner, name, {"archived": False})

    def _patch(
        self, owner: str, name: str, body: Dict[str, Any], *, repeatable: bool = True
    ) -> TaskDetail:
        return TaskDetail.model_validate(
            self._http.request(
                "PATCH", f"/tasks/{task_path(owner, name)}", json=body, repeatable=repeatable
            )
        )

    def results(
        self,
        owner: str,
        name: str,
        *,
        version: Optional[int] = None,
        history: bool = False,
        limit: Optional[int] = None,
    ) -> List[TaskResult]:
        """What was measured on one version of a task, newest first. An author's newest
        result for a model and harness, or for a check, replaces their older ones, which
        `history` lists too."""
        path = f"/task-results/{task_path(owner, name)}"
        params = {"version": version, "history": "true" if history else None}
        pages = self._pages(path, params, limit, most=_RESULTS_PAGE)
        return [TaskResult.model_validate(item) for item in pages]

    def add_eval_result(
        self,
        owner: str,
        name: str,
        version: int,
        *,
        model: str,
        harness: str,
        passes: int,
        attempts: int,
        retry_key: Optional[str] = None,
    ) -> ResultOutcome:
        """Record how often a model solved a version of a task. Results are never changed
        or deleted. The same result with the same `retry_key` is recorded once."""
        measured = {"model": model, "harness": harness, "passes": passes, "attempts": attempts}
        return self._add_result(owner, name, version, "eval", measured, retry_key)

    def add_check_result(
        self,
        owner: str,
        name: str,
        version: int,
        *,
        check: str,
        passed: bool,
        note: Optional[str] = None,
        retry_key: Optional[str] = None,
    ) -> ResultOutcome:
        """Record whether a version of a task passed a named check, as `add_eval_result`
        records an eval."""
        measured = {"check": check, "passed": passed, "note": note}
        return self._add_result(owner, name, version, "qc", measured, retry_key)

    def _add_result(
        self,
        owner: str,
        name: str,
        version: int,
        kind: str,
        measured: Dict[str, Any],
        retry_key: Optional[str],
    ) -> ResultOutcome:
        entry = {
            "kind": kind,
            "name": name,
            "version": version,
            **measured,
            # Always one, so that asking again after a lost answer records nothing more.
            "retry_key": uuid.uuid4().hex if retry_key is None else retry_key,
        }
        answer = self._http.request(
            "POST", f"/task-results/{segment(owner)}", json={"results": [entry]}
        )
        return ResultOutcome.model_validate(answer["results"][0])

    def label(
        self,
        owner: str,
        names: Sequence[str],
        *,
        add: Sequence[str] = (),
        remove: Sequence[str] = (),
        dry_run: bool = False,
    ) -> LabelsResult:
        """Add and remove labels on many of one owner's tasks. Each 1,000 tasks are
        changed together or not at all."""
        result = LabelsResult(total=0, updated=0, unchanged=0, dry_run=dry_run, changes=[])
        for chunk in _chunks(list(dict.fromkeys(names))):
            part = LabelsResult.model_validate(
                self._http.request(
                    "PATCH",
                    f"/tasks/{segment(owner)}",
                    json={
                        "names": chunk,
                        "add": list(add),
                        "remove": list(remove),
                        "dry_run": dry_run,
                    },
                )
            )
            result.total += part.total
            result.updated += part.updated
            result.unchanged += part.unchanged
            result.changes.extend(part.changes)
        return result


class Tasksets(_Resource):
    """Stored tasksets: an editable list of tasks, and sealed releases that pin each
    task's version."""

    def list(
        self,
        *,
        owner: Optional[str] = None,
        sort: Sort = "newest",
        archived: bool = False,
        limit: Optional[int] = None,
    ) -> List[Taskset]:
        params = {"owner": owner, "sort": sort, "archived": "true" if archived else None}
        return [Taskset.model_validate(item) for item in self._pages("/tasksets", params, limit)]

    def get(self, owner: str, name: str) -> TasksetDetail:
        return TasksetDetail.model_validate(self._http.request("GET", self._path(owner, name)))

    def create(self, owner: str, name: str, *, description: Optional[str] = None) -> TasksetDetail:
        body: Dict[str, Any] = {"owner": owner, "name": name}
        if description:
            body["description"] = description
        return TasksetDetail.model_validate(
            self._http.request("POST", "/tasksets", json=body, repeatable=False)
        )

    def get_or_create(self, owner: str, name: str) -> TasksetDetail:
        try:
            return self.get(owner, name)
        except NotFoundError as exc:
            if exc.code != "taskset_not_found":
                raise
        try:
            return self.create(owner, name)
        except ConflictError as exc:
            # Created by someone else since, unless the name is a task's or a package's.
            try:
                return self.get(owner, name)
            except NotFoundError:
                raise exc from None

    def update(
        self, owner: str, name: str, *, description: Union[str, None, _Keep] = KEEP
    ) -> TasksetDetail:
        body: Dict[str, Any] = {}
        if not isinstance(description, _Keep):
            body["description"] = description
        return self._patch(owner, name, body)

    def archive(self, owner: str, name: str) -> TasksetDetail:
        """Hide a taskset from lists and stop new members and releases."""
        return self._patch(owner, name, {"archived": True})

    def restore(self, owner: str, name: str) -> TasksetDetail:
        return self._patch(owner, name, {"archived": False})

    def members(self, owner: str, name: str, *, limit: Optional[int] = None) -> List[TasksetMember]:
        pages = self._pages(f"{self._path(owner, name)}/members", {}, limit)
        return [TasksetMember.model_validate(item) for item in pages]

    def add(self, owner: str, name: str, tasks: Iterable[Union[str, Ref]]) -> MembersResult:
        """Add tasks at the end, in this order. A task that's already a member stays
        where it is. The list holds tasks: a release is what pins their versions."""
        return self._edit(owner, name, "add", [_ref(task) for task in tasks])

    def remove(
        self,
        owner: str,
        name: str,
        tasks: Iterable[Union[str, Ref]] = (),
        *,
        positions: Sequence[int] = (),
    ) -> MembersResult:
        """Take tasks out, by name or by their position in the list."""
        refs = [_ref(task) for task in tasks]
        removed = 0
        result: Optional[MembersResult] = None
        for start in range(0, len(positions), MAX_PER_EDIT):
            chunk = list(positions[start : start + MAX_PER_EDIT])
            result = self._members(owner, name, {"remove_positions": chunk})
            removed += result.removed
        if refs or result is None:
            result = self._edit(owner, name, "remove", refs)
            removed += result.removed
        return result.model_copy(update={"removed": removed})

    def release(
        self, owner: str, name: str, *, description: Optional[str] = None
    ) -> ReleaseOutcome:
        """Seal a release that pins each member's latest version. If the latest release
        already pins exactly that, it's the answer, as `unchanged`."""
        body = {"description": description} if description else {}
        return ReleaseOutcome.model_validate(
            self._http.request("POST", f"{self._path(owner, name)}/releases", json=body)
        )

    def releases(
        self, owner: str, name: str, *, limit: Optional[int] = None
    ) -> List[TasksetRelease]:
        """Newest first."""
        pages = self._pages(f"{self._path(owner, name)}/releases", {}, limit)
        return [TasksetRelease.model_validate(item) for item in pages]

    def get_release(
        self, owner: str, name: str, release: Union[int, str] = "latest"
    ) -> TasksetRelease:
        return TasksetRelease.model_validate(
            self._http.request("GET", downloads.release_path(owner, name, str(release)))
        )

    def manifest(
        self, owner: str, name: str, release: Union[int, str] = "latest"
    ) -> downloads.ReleaseManifest:
        """The task versions a release pins, checked against the release's hash. With
        `Tasks.download_version`, it fetches a release's tasks one by one."""
        return downloads.fetch_manifest(self._http, owner, name, str(release))

    def download(
        self,
        owner: str,
        name: str,
        destination: PathLike,
        *,
        release: Union[int, str] = "latest",
        jobs: int = downloads.JOBS,
        progress: Optional[Progress] = None,
    ) -> TransferReport:
        """A whole release: `manifest.json`, `paths.json` and the folders under `tasks/`.
        Run again, it checks what is there and downloads the rest."""
        return downloads.download_release(
            self._http,
            owner,
            name,
            Path(destination),
            release=str(release),
            jobs=jobs,
            progress=progress,
        )

    @staticmethod
    def _path(owner: str, name: str) -> str:
        return f"/tasksets/{segment(owner)}/{segment(name)}"

    def _patch(self, owner: str, name: str, body: Dict[str, Any]) -> TasksetDetail:
        return TasksetDetail.model_validate(
            self._http.request("PATCH", self._path(owner, name), json=body)
        )

    def _members(self, owner: str, name: str, body: Dict[str, Any]) -> MembersResult:
        return MembersResult.model_validate(
            self._http.request("PATCH", f"{self._path(owner, name)}/members", json=body)
        )

    def _edit(
        self, owner: str, name: str, action: Literal["add", "remove"], refs: List[Ref]
    ) -> MembersResult:
        # A request names tasks of one owner, and the order of the list is kept, so it
        # goes by runs of one owner rather than by owner.
        refs = list(dict.fromkeys(Ref(ref.owner, ref.name) for ref in refs))
        if not refs:
            raise ValueError("Name at least one task")
        runs: List[List[Ref]] = []
        for ref in refs:
            if runs and runs[-1][0].owner == ref.owner:
                runs[-1].append(ref)
            else:
                runs.append([ref])
        total = MembersResult(added=0, removed=0, member_count=0)
        for run in runs:
            for chunk in _chunks([ref.name for ref in run]):
                body = {"task_owner": run[0].owner, action: chunk}
                part = self._members(owner, name, body)
                total.added += part.added
                total.removed += part.removed
                total.member_count = part.member_count
        return total


class HubClient:
    """Stored tasks and tasksets on the Prime Intellect Hub.

    The API key is `api_key`, or `PRIME_API_KEY`, or the one `prime login` saved. One
    client can be used from many threads.
    """

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        user_agent: Optional[str] = None,
        transport: Optional[httpx.BaseTransport] = None,
    ):
        self._http = HubHTTP(
            api_key=api_key, base_url=base_url, agent=user_agent, transport=transport
        )
        self.tasks = Tasks(self._http)
        self.tasksets = Tasksets(self._http)

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "HubClient":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
