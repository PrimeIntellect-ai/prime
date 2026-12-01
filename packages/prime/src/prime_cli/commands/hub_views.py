"""Tables for `prime hub`."""

from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence

from prime_hub import (
    ManifestTask,
    Task,
    TaskDetail,
    Taskset,
    TasksetDetail,
    TasksetMember,
    TasksetRelease,
    TransferReport,
)
from rich.markup import escape
from rich.table import Table

from ..utils import build_table, get_console, human_age
from ..utils.time_utils import format_time_ago

console = get_console()

MEMBERS_SHOWN = 20
RELEASES_SHOWN = 10
_FAILURES_SHOWN = 20


def _age(when: Optional[datetime]) -> str:
    return human_age(when) if when else ""


def _size(count: int) -> str:
    value = float(count)
    for unit in ("B", "KB", "MB"):
        if value < 1000:
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1000
    return f"{value:.1f} GB"


def _show_fields(title: str, rows: Sequence[tuple]) -> None:
    console.print(f"[bold]{title}[/bold]", soft_wrap=True, highlight=False)
    table = Table(show_header=False)
    table.add_column(style="cyan")
    table.add_column(overflow="fold")
    for name, value in rows:
        if value not in (None, ""):
            table.add_row(name, escape(str(value)))
    console.print(table)


def _names_whole(table: Table) -> Table:
    """The first column is a name someone will copy, so it is never cut short."""
    table.columns[0].overflow = "fold"
    return table


def show_tasks(tasks: List[Task]) -> None:
    if not tasks:
        console.print("No tasks.")
        return
    table = build_table(
        f"Tasks ({len(tasks)})",
        [
            ("Task", "cyan"),
            ("Version", "white"),
            ("Labels", "white"),
            ("Updated", "dim"),
            ("Description", "white"),
        ],
        show_lines=False,
    )
    for task in tasks:
        table.add_row(
            escape(f"{task.owner}/{task.name}"),
            str(task.latest_version),
            escape(", ".join(task.labels)),
            _age(task.updated_at),
            escape((task.description or "").split("\n")[0][:80]),
        )
    console.print(_names_whole(table))


def show_tasksets(tasksets: List[Taskset]) -> None:
    if not tasksets:
        console.print("No tasksets.")
        return
    table = build_table(
        f"Tasksets ({len(tasksets)})",
        [
            ("Taskset", "cyan"),
            ("Tasks", "white"),
            ("Latest release", "white"),
            ("Updated", "dim"),
            ("Description", "white"),
        ],
        show_lines=False,
    )
    for taskset in tasksets:
        table.add_row(
            escape(f"{taskset.owner}/{taskset.name}"),
            str(taskset.member_count),
            str(taskset.latest_release or "none"),
            _age(taskset.updated_at),
            escape((taskset.description or "").split("\n")[0][:80]),
        )
    console.print(_names_whole(table))


def show_packages(packages: List[Dict[str, Any]]) -> None:
    if not packages:
        console.print("No packages.")
        return
    table = build_table(
        f"Packages ({len(packages)})",
        [
            ("Package", "cyan"),
            ("Version", "white"),
            ("Kinds", "white"),
            ("Visibility", "white"),
            ("Updated", "dim"),
            ("Description", "white"),
        ],
        show_lines=False,
    )
    for package in packages:
        table.add_row(
            escape(f"{package['owner']}/{package['name']}"),
            escape(package["latest_version"] or "none"),
            ", ".join(package["kinds"]),
            package["visibility"] or "",
            _age(datetime.fromisoformat(package["updated_at"])),
            escape((package["description"] or "").split("\n")[0][:80]),
        )
    console.print(_names_whole(table))


def show_package(
    package: Dict[str, Any], releases: List[Dict[str, Any]], version: Optional[str]
) -> None:
    name = f"{package['owner']}/{package['name']}"
    _show_fields(
        f"Package {escape(name)}",
        [
            ("Description", package["description"]),
            ("Kinds", ", ".join(package["kinds"])),
            ("Verifiers", package["framework"]),
            ("Visibility", package["visibility"]),
            ("Tags", ", ".join(package["tags"])),
            ("License", package["license"]),
            ("Latest version", package["latest_version"] or "none"),
            ("Installs", package["installs"]),
            ("Stars", package["stars"]),
        ],
    )
    if releases:
        table = build_table(
            "Release" if version else "Releases",
            [("Version", "cyan"), ("Kinds", "white"), ("Pushed", "dim"), ("Hash", "dim")],
            show_lines=False,
        )
        for release in releases:
            shown = escape(release["version"] or "none")
            table.add_row(
                f"{shown} [yellow]yanked[/yellow]" if release["yanked"] else shown,
                ", ".join(release["kinds"]),
                format_time_ago(release["created_at"]),
                release["content_hash"][:12],
            )
        console.print(table)
        if not version and len(releases) < package["release_count"]:
            console.print(f"[dim]{package['release_count'] - len(releases)} older releases.[/dim]")
    at = f"@{version}" if version else ""
    console.print(
        f"[dim]Install it with: prime env install {escape(name + at)}[/dim]",
        soft_wrap=True,
        highlight=False,
    )


def show_task(task: TaskDetail) -> None:
    files = task.version.files.get("files") or []
    _show_fields(
        f"Task {escape(task.owner)}/{escape(task.name)}",
        [
            ("Description", task.description),
            ("Type", task.task_type),
            ("Labels", ", ".join(task.labels)),
            ("Version", f"{task.version.version} of {task.version_count}"),
            ("Version ID", task.version.id),
            ("Content hash", task.version.content_hash),
            ("Size", f"{len(files)} files, {_size(task.version.archive_size)} packed"),
            ("Archived", _age(task.archived_at)),
        ],
    )
    table = build_table(
        "Versions",
        [("Version", "cyan"), ("Uploaded", "dim"), ("Size", "white"), ("ID", "dim")],
        show_lines=False,
    )
    for version in task.versions:
        table.add_row(
            str(version.version),
            _age(version.created_at),
            _size(version.archive_size),
            version.id,
        )
    console.print(table)
    if len(task.versions) < task.version_count:
        console.print(f"[dim]{task.version_count - len(task.versions)} older versions.[/dim]")


def show_taskset(
    taskset: TasksetDetail, members: List[TasksetMember], releases: List[TasksetRelease]
) -> None:
    _show_fields(
        f"Taskset {escape(taskset.owner)}/{escape(taskset.name)}",
        [
            ("Description", taskset.description),
            ("Type", taskset.task_type),
            ("Tasks", taskset.member_count),
            ("Latest release", taskset.latest_release or "none"),
            ("Archived", _age(taskset.archived_at)),
        ],
    )
    if members:
        table = build_table(
            "Tasks",
            [("Position", "dim"), ("Task", "cyan"), ("Latest version", "white")],
            show_lines=False,
        )
        for member in members:
            if member.task is None:
                table.add_row(str(member.position), "[dim]a task you can't read[/dim]", "")
                continue
            table.add_row(
                str(member.position),
                escape(f"{member.task.owner}/{member.task.name}"),
                str(member.task.latest_version),
            )
        console.print(table)
        if len(members) < taskset.member_count:
            console.print(
                f"[dim]{taskset.member_count - len(members)} more. "
                "Use --members to list them all.[/dim]"
            )
    if releases:
        table = build_table(
            "Releases",
            [
                ("Release", "cyan"),
                ("Tasks", "white"),
                ("Made", "dim"),
                ("Description", "white"),
            ],
            show_lines=False,
        )
        for release in releases[:RELEASES_SHOWN]:
            table.add_row(
                str(release.release),
                str(release.member_count),
                _age(release.created_at),
                escape(release.description or ""),
            )
        console.print(table)


def show_release(release: TasksetRelease, tasks: List[ManifestTask], everything: bool) -> None:
    _show_fields(
        f"Release {escape(release.owner)}/{escape(release.name)}@{release.release}",
        [
            ("Description", release.description),
            ("Tasks", release.member_count),
            ("Made", _age(release.created_at)),
            ("Manifest hash", release.manifest_sha256),
        ],
    )
    table = build_table(
        "Tasks", [("Position", "dim"), ("Task", "cyan"), ("Version", "white")], show_lines=False
    )
    shown = tasks if everything else tasks[:MEMBERS_SHOWN]
    for task in shown:
        table.add_row(str(task.position), escape(f"{task.owner}/{task.name}"), str(task.version))
    console.print(table)
    if len(shown) < len(tasks):
        console.print(f"[dim]{len(tasks) - len(shown)} more. Use --members to list them all.[/dim]")


def show_failures(report: TransferReport) -> None:
    failures = report.failures
    if not failures:
        return
    table = build_table(
        f"Failed ({len(failures)})", [("Task", "cyan"), ("Why", "red")], show_lines=False
    )
    for item in failures[:_FAILURES_SHOWN]:
        table.add_row(escape(item.name), escape(item.error or ""))
    console.print(table)
    if len(failures) > _FAILURES_SHOWN:
        console.print(
            f"[dim]{len(failures) - _FAILURES_SHOWN} more. Use --output json for all.[/dim]"
        )
