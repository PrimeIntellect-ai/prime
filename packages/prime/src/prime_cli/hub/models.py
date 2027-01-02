"""What the Hub answers. A field the Hub adds later is kept as it comes."""

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict


class HubModel(BaseModel):
    model_config = ConfigDict(extra="allow")


class TaskVersion(HubModel):
    id: str
    owner: str
    name: str
    version: int
    task_type: str
    content_hash: str
    archive_sha256: str
    archive_size: int
    created_at: datetime


class TaskVersionDetail(TaskVersion):
    data: Dict[str, Any]
    files: Dict[str, Any]


class Task(HubModel):
    id: str
    owner: str
    name: str
    description: Optional[str] = None
    labels: List[str] = []
    task_type: str
    latest_version: int
    archived_at: Optional[datetime] = None
    created_at: datetime
    updated_at: datetime


class TaskDetail(Task):
    version: TaskVersionDetail
    versions: List[TaskVersion]
    version_count: int


class ArchiveLink(HubModel):
    version: TaskVersion
    url: str
    expires_at: datetime


class TaskResult(HubModel):
    """What was measured on one version of a task: a model's passes, or a check's outcome."""

    id: str
    name: str
    version: int
    kind: str  # `eval` or `qc`
    # Of an eval.
    model: Optional[str] = None
    harness: Optional[str] = None
    passes: Optional[int] = None
    attempts: Optional[int] = None
    # Of a check.
    check: Optional[str] = None
    passed: Optional[bool] = None
    note: Optional[str] = None
    # None for someone without a username.
    author: Optional[str] = None
    created_at: datetime


class ResultOutcome(HubModel):
    # `exists`: you recorded this one before, with the same retry key.
    status: Literal["created", "exists"]
    result: TaskResult


class LabelChange(HubModel):
    name: str
    before: List[str]
    after: List[str]


class LabelsResult(HubModel):
    total: int
    updated: int
    unchanged: int
    dry_run: bool
    changes: List[LabelChange]


class TasksetRelease(HubModel):
    id: str
    owner: str
    name: str
    release: int
    description: Optional[str] = None
    member_count: int
    manifest_sha256: str
    created_at: datetime


class Taskset(HubModel):
    id: str
    owner: str
    name: str
    description: Optional[str] = None
    task_type: str
    member_count: int
    latest_release: Optional[int] = None
    archived_at: Optional[datetime] = None
    created_at: datetime
    updated_at: datetime


class TasksetDetail(Taskset):
    latest: Optional[TasksetRelease] = None


class MemberTask(HubModel):
    owner: str
    name: str
    latest_version: int
    archived_at: Optional[datetime] = None


class TasksetMember(HubModel):
    position: int
    # None for a task you may not read.
    task: Optional[MemberTask] = None


class MembersResult(HubModel):
    added: int
    removed: int
    member_count: int


class ReleaseOutcome(HubModel):
    # `unchanged`: the latest release already pins these members.
    status: Literal["created", "unchanged"]
    release: TasksetRelease


class ManifestTask(HubModel):
    position: int
    owner: str
    name: str
    version: int
    version_id: str
    content_hash: str
    archive_sha256: str
    archive_size: int


class Manifest(HubModel):
    """A sealed release: the exact task versions it pins, in order."""

    release: int
    task_type: str
    taskset: Dict[str, str]
    tasks: List[ManifestTask]
