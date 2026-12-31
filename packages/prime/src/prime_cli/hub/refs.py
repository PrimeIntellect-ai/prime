"""Naming a task or a taskset: `owner/name`, `name`, and `@version` after either.

A task's name may itself hold `/`, so `owner/group/name` is the task `group/name`
of `owner`. With a slash, the first part is always the owner; without one, the
name is the default owner's.
"""

import json
import re
from dataclasses import dataclass
from typing import Any, List, Optional

from .exceptions import TaskFolderError

_TASK_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*(/[A-Za-z0-9][A-Za-z0-9_.-]*)*")
_TASKSET_NAME = re.compile(r"[a-z0-9]([a-z0-9-]{0,62}[a-z0-9])?")
_OWNER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,254}")


@dataclass(frozen=True)
class Ref:
    owner: str
    name: str
    # A task's version or a taskset's release. None is the latest.
    version: Optional[int] = None

    def __str__(self) -> str:
        return f"{self.owner}/{self.name}" + (f"@{self.version}" if self.version else "")


def check_task_name(name: str) -> str:
    if len(name) > 400 or _TASK_NAME.fullmatch(name) is None:
        raise TaskFolderError(
            f"{name!r} can't be a task's name: use letters, digits, `_`, `.` and `-`, "
            "starting with a letter or digit, with `/` between parts"
        )
    return name


def comparable_name(name: str) -> str:
    """The form the Hub compares a task's name with a taskset's or a package's in: a task
    `My_Set` or `my.set` keeps its owner from having a taskset `my-set`. Two tasks are
    compared as written. A taskset's name is always in this form."""
    return re.sub(r"[-_.]+", "-", name).lower()


def check_taskset_name(name: str) -> str:
    if _TASKSET_NAME.fullmatch(name) is None or "--" in name:
        raise TaskFolderError(
            f"{name!r} can't be a taskset's name: use lowercase letters, digits and single "
            "hyphens, at most 64 characters, starting and ending with a letter or digit"
        )
    return name


def parse(text: str, default_owner: Optional[str] = None) -> Ref:
    rest, at, number = text.strip().partition("@")
    version: Optional[int] = None
    if at and number != "latest":
        if re.fullmatch(r"[1-9][0-9]{0,8}", number) is None:
            raise TaskFolderError(f"{text!r}: after `@` comes a version number, or `latest`")
        version = int(number)
    owner, slash, name = rest.partition("/")
    if not slash:
        if not default_owner:
            raise TaskFolderError(f"{text!r} names no owner: write it as OWNER/NAME")
        owner, name = default_owner, rest
    if _OWNER.fullmatch(owner) is None:
        raise TaskFolderError(f"{text!r}: {owner!r} can't be an owner")
    return Ref(owner, check_task_name(name), version)


def parse_many(text: str, default_owner: Optional[str] = None) -> List[Ref]:
    """A selection: names separated by whitespace, or the JSON of a task list, which
    also pins each task's version. Repeats are dropped."""
    text = text.strip()
    if text.startswith(("{", "[")):
        refs = [_listed(item) for item in _items(text)]
    else:
        refs = [parse(word, default_owner) for word in text.split()]
    return list(dict.fromkeys(refs))


def _items(text: str) -> List[Any]:
    try:
        value = json.loads(text)
    except ValueError as exc:
        raise TaskFolderError(f"The selection isn't valid JSON: {exc}") from exc
    items = value.get("items") if isinstance(value, dict) else value
    if not isinstance(items, list):
        raise TaskFolderError("The selection's JSON has no `items` list")
    return items


def _listed(item: Any) -> Ref:
    try:
        version = item.get("latest_version")
        if version is not None and (type(version) is not int or version < 1):
            raise ValueError
        return Ref(str(item["owner"]), check_task_name(str(item["name"])), version)
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise TaskFolderError(
            "Each selected task needs an `owner` and a `name`, as a task list gives them"
        ) from exc
