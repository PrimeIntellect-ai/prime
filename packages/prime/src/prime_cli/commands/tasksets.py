"""`prime tasksets`: build, release, and pull versioned tasksets."""

from pathlib import Path
from typing import Any, List, Optional

import typer
from rich.markup import escape

from prime_cli.hub import (
    NotFoundError,
    PrimeHubError,
    TaskFolderError,
)
from prime_cli.hub.refs import check_taskset_name

from ..utils import (
    PlainTyper,
    json_output_help,
    output_data_as_json,
    validate_output_format,
)
from . import tasks_views as views
from .tasks import (
    _DOWNLOAD_JOBS,
    _OUTPUT,
    _REPORT_HELP,
    _STDIN_HELP,
    _TASK_ARGUMENT,
    _allow_many_files,
    _client,
    _errors,
    _finish,
    _no_at,
    _not_found,
    _Owner,
    _plain,
    _progress,
    _say,
    _tasks,
    console,
)

app = PlainTyper(help="Build, release, and pull versioned tasksets", no_args_is_help=True)

LIST_JSON_HELP = json_output_help(
    ".items[] = {id, owner, name, description, task_type, member_count,"
    " latest_release, archived_at, created_at, updated_at}",
)
SHOW_JSON_HELP = json_output_help(
    "taskset: .taskset = {owner, name, member_count, latest{...}, ...}, .releases[],"
    " .members[] = {position, task{owner, name, latest_version}}",
    "release (@RELEASE): .release = {release, member_count, ...}, .tasks[] = {position, owner,"
    " name, version, version_id, content_hash, archive_sha256, archive_size}",
)
PULL_JSON_HELP = json_output_help(
    *_REPORT_HELP,
    ".items[].status = downloaded | skipped | failed",
    ".destination = string",
)
MEMBERS_JSON_HELP = json_output_help(". = {added, removed, member_count}")
RELEASE_JSON_HELP = json_output_help(
    ".status = created | unchanged",
    ".release = {owner, name, release, member_count, manifest_sha256, created_at, ...}",
)
EDIT_JSON_HELP = json_output_help(".taskset = the edited taskset")
STATE_JSON_HELP = json_output_help(".items[] = {owner, name, archived}")

_NO_MEMBER_VERSIONS = (
    "A taskset's list holds tasks, not versions: leave out the @. "
    "`prime tasksets release` pins the latest version of each."
)


@app.command("list", epilog=LIST_JSON_HELP)
def list_(
    owner: Optional[str] = typer.Option(
        None, "--owner", help="A user's or team's (default: the selected team's, or yours)"
    ),
    everyone: bool = typer.Option(False, "--all", help="All that you can read, whoever owns them"),
    sort: str = typer.Option("name", "--sort", help="name, or newest (last created first)"),
    archived: bool = typer.Option(False, "--archived", help="The archived ones instead"),
    limit: Optional[int] = typer.Option(
        None,
        "--limit",
        min=1,
        help=(
            f"At most this many (default: {views.LIST_LIMIT} for table, "
            "all for --ids/--output json)"
        ),
    ),
    ids: bool = typer.Option(
        False, "--ids", help="Print OWNER/NAME, one a line, for another command's stdin"
    ),
    output: str = _OUTPUT,
) -> None:
    """List tasksets. Shows up to 50 in table output unless --limit is given;
    --ids and --output json return every match."""
    validate_output_format(output, console)
    with _errors():
        if sort not in ("name", "newest"):
            raise TaskFolderError("--sort is name or newest")
        if ids and output == "json":
            raise TaskFolderError("Choose either --ids or --output json")
        if everyone and owner:
            raise TaskFolderError("Choose either --owner or --all")
        under = None if everyone else _Owner(owner).slug
        order: Any = sort
        capped = limit is None and not ids and output == "table"
        fetch_limit = views.LIST_LIMIT + 1 if capped else limit
        with _client() as client:
            items = list(
                client.tasksets.list(owner=under, sort=order, archived=archived, limit=fetch_limit)
            )
    has_more = capped and len(items) > views.LIST_LIMIT
    if has_more:
        items = items[: views.LIST_LIMIT]
    if ids:
        for item in items:
            typer.echo(f"{item.owner}/{item.name}")
    elif output == "json":
        output_data_as_json({"items": [item.model_dump(mode="json") for item in items]}, console)
    else:
        views.show_tasksets(items, has_more=has_more)


@app.command("show", epilog=SHOW_JSON_HELP)
def show(
    name: str = typer.Argument(..., help=f"{_TASK_ARGUMENT}, with @RELEASE for a sealed release"),
    all_members: bool = typer.Option(False, "--members", help="List every task of the taskset"),
    output: str = _OUTPUT,
) -> None:
    """Show a taskset, its tasks and releases, or a sealed release."""
    validate_output_format(output, console)
    with _errors(), _client() as client:
        owner = _Owner()
        ref = owner.parse(name)
        try:
            found = client.tasksets.get(ref.owner, ref.name)
            if "@" in name:
                sealed = client.tasksets.manifest(ref.owner, ref.name, ref.version or "latest")
                if output == "json":
                    output_data_as_json(
                        _plain({"release": sealed.release, "tasks": sealed.manifest.tasks}),
                        console,
                    )
                else:
                    views.show_release(sealed.release, sealed.manifest.tasks, all_members)
                return
            members = client.tasksets.members(
                ref.owner,
                ref.name,
                limit=None if all_members or output == "json" else views.MEMBERS_SHOWN,
            )
            releases = client.tasksets.releases(
                ref.owner,
                ref.name,
                limit=None if output == "json" else views.RELEASES_SHOWN,
            )
        except NotFoundError as exc:
            if exc.code == "taskset_not_found":
                raise _not_found("taskset", name, ref, owner) from None
            raise
    if output == "json":
        output_data_as_json(
            _plain({"taskset": found, "members": members, "releases": releases}),
            console,
        )
    else:
        views.show_taskset(found, members, releases)


@app.command("pull", epilog=PULL_JSON_HELP)
def pull(
    name: str = typer.Argument(
        ...,
        help=f"A taskset: {_TASK_ARGUMENT}, with @RELEASE if not the latest",
    ),
    destination: Optional[Path] = typer.Argument(
        None, help="Folder to create (default: the taskset's name)"
    ),
    jobs: int = typer.Option(_DOWNLOAD_JOBS, "--jobs", min=1, help="Downloads at once"),
    output: str = _OUTPUT,
) -> None:
    """Download a taskset's release.

    A release is written as manifest.json, paths.json and a folder per task under tasks/.
    Every download is checked against its hashes before its folder appears. Run the
    command again to resume: what is already there is checked and kept, and a folder you
    edited is never written over.
    """
    validate_output_format(output, console)
    with _errors(), _client() as client:
        owner = _Owner()
        _allow_many_files()
        ref = owner.parse(name)
        target = destination or Path(ref.name.rpartition("/")[2])
        try:
            with _progress("Downloading tasks", output) as tell:
                report = client.tasksets.download(
                    ref.owner,
                    ref.name,
                    target,
                    release=ref.version or "latest",
                    jobs=jobs,
                    progress=tell,
                )
        except NotFoundError as exc:
            if exc.code == "taskset_not_found":
                raise _not_found("taskset", name, ref, owner) from None
            raise
        if output != "json" and not report.failures:
            kept = report.count("skipped")
            _say(
                f"{_tasks(len(report.items))} in {report.destination}"
                + (f" ({kept} already there)" if kept else "")
            )
        _finish(report, output)


@app.command("add", epilog=MEMBERS_JSON_HELP)
def add(
    taskset: str = typer.Argument(..., help=f"Taskset: {_TASK_ARGUMENT}"),
    tasks: List[str] = typer.Argument(..., help=f"Tasks: {_TASK_ARGUMENT}. {_STDIN_HELP}"),
    output: str = _OUTPUT,
) -> None:
    """Add tasks to a taskset, creating it if needed.

    The list holds tasks. `prime tasksets release` pins their versions.
    """
    validate_output_format(output, console)
    with _errors(), _client() as client:
        owner = _Owner()
        ref = _no_at(owner, taskset, "taskset")
        check_taskset_name(ref.name)
        members = owner.parse_all(tasks, _NO_MEMBER_VERSIONS)
        if not members:
            raise TaskFolderError("There are no tasks to add")
        # Check every task before anything changes: a taskset can't be deleted, and a long
        # list is added in several requests.
        for link in client.tasks.archive_links(members):
            if isinstance(link, PrimeHubError):
                raise link from None
        client.tasksets.get_or_create(ref.owner, ref.name)
        result = client.tasksets.add(ref.owner, ref.name, members)
    if output == "json":
        output_data_as_json(result.model_dump(mode="json"), console)
        return
    _say(
        f"Added {_tasks(result.added)} to {ref.owner}/{ref.name}, now {_tasks(result.member_count)}"
    )


@app.command("remove", epilog=MEMBERS_JSON_HELP)
def remove(
    taskset: str = typer.Argument(..., help=f"Taskset: {_TASK_ARGUMENT}"),
    tasks: Optional[List[str]] = typer.Argument(
        None, help=f"Tasks: {_TASK_ARGUMENT}. {_STDIN_HELP}"
    ),
    positions: Optional[List[int]] = typer.Option(
        None, "--position", min=1, help="Take out by position: for a task you can't read"
    ),
    output: str = _OUTPUT,
) -> None:
    """Take tasks out of a taskset. Releases already made don't change."""
    validate_output_format(output, console)
    with _errors(), _client() as client:
        owner = _Owner()
        ref = _no_at(owner, taskset, "taskset")
        members = owner.parse_all(tasks or [], _NO_MEMBER_VERSIONS)
        if not members and not positions:
            raise TaskFolderError("There are no tasks to remove")
        result = client.tasksets.remove(ref.owner, ref.name, members, positions=positions or [])
    if output == "json":
        output_data_as_json(result.model_dump(mode="json"), console)
        return
    _say(
        f"Removed {_tasks(result.removed)} from {ref.owner}/{ref.name}, "
        f"now {_tasks(result.member_count)}"
    )


@app.command("release", epilog=RELEASE_JSON_HELP)
def release(
    taskset: str = typer.Argument(..., help=f"Taskset: {_TASK_ARGUMENT}"),
    description: Optional[str] = typer.Option(None, "--description", help="What this release is"),
    output: str = _OUTPUT,
) -> None:
    """Seal a release of a taskset: the latest version of each of its tasks.

    A release never changes. If nothing changed since the latest one, that one is the
    answer.
    """
    validate_output_format(output, console)
    with _errors(), _client() as client:
        ref = _no_at(_Owner(), taskset, "taskset")
        outcome = client.tasksets.release(ref.owner, ref.name, description=description)
    if output == "json":
        output_data_as_json(outcome.model_dump(mode="json"), console)
        return
    made = outcome.release
    label = f"{made.owner}/{made.name}@{made.release}"
    if outcome.status == "unchanged":
        console.print(
            f"Nothing changed since {escape(label)} ({_tasks(made.member_count)}).",
            soft_wrap=True,
            highlight=False,
        )
    else:
        _say(f"Released {label} with {_tasks(made.member_count)}")


@app.command("edit", epilog=EDIT_JSON_HELP)
def edit(
    name: str = typer.Argument(..., help=f"Taskset: {_TASK_ARGUMENT}"),
    description: Optional[str] = typer.Option(
        None, "--description", help="New description; an empty one clears it"
    ),
    output: str = _OUTPUT,
) -> None:
    """Describe a taskset."""
    validate_output_format(output, console)
    with _errors(), _client() as client:
        if description is None:
            raise TaskFolderError("Say what to change: --description")
        owner = _Owner()
        ref = _no_at(owner, name, "taskset")
        try:
            edited = client.tasksets.update(ref.owner, ref.name, description=description or None)
        except NotFoundError as exc:
            if exc.code == "taskset_not_found":
                raise _not_found("taskset", name, ref, owner) from None
            raise
    if output == "json":
        output_data_as_json({"taskset": edited.model_dump(mode="json")}, console)
        return
    _say(f"Edited {edited.owner}/{edited.name}")


def _set_archived(names: List[str], archived: bool, output: str) -> None:
    validate_output_format(output, console)
    done: List[dict] = []
    with _errors(), _client() as client:
        owner = _Owner()
        refs = [(text, _no_at(owner, text, "taskset")) for text in dict.fromkeys(names)]
        change = client.tasksets.archive if archived else client.tasksets.restore
        for text, ref in refs:
            try:
                found = change(ref.owner, ref.name)
            except NotFoundError as exc:
                if exc.code == "taskset_not_found":
                    raise _not_found("taskset", text, ref, owner) from None
                raise
            entry = {"owner": found.owner, "name": found.name, "archived": archived}
            done.append(entry)
            if output != "json":
                verb = "Archived" if archived else "Restored"
                _say(f"{verb} the taskset {found.owner}/{found.name}")
    if output == "json":
        output_data_as_json({"items": done}, console)


@app.command("archive", epilog=STATE_JSON_HELP)
def archive(
    names: List[str] = typer.Argument(..., help=f"Tasksets: {_TASK_ARGUMENT}"),
    output: str = _OUTPUT,
) -> None:
    """Hide tasksets from lists. Nothing is deleted.

    An archived taskset takes no new releases. Releases already made can still be
    downloaded.
    """
    _set_archived(names, True, output)


@app.command("restore", epilog=STATE_JSON_HELP)
def restore(
    names: List[str] = typer.Argument(..., help=f"Tasksets: {_TASK_ARGUMENT}"),
    output: str = _OUTPUT,
) -> None:
    """Bring back archived tasksets."""
    _set_archived(names, False, output)
