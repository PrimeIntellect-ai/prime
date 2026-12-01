"""`prime hub`: packages, stored tasks and tasksets."""

import contextlib
import re
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple, TypeVar

import typer
from prime_hub import (
    HubClient,
    HubError,
    MembersResult,
    NotFoundError,
    PrimeHubError,
    Ref,
    TaskFolderError,
    TransferReport,
    discover,
    parse,
    parse_many,
)
from prime_hub.client import MAX_PER_EDIT
from prime_hub.http import HubHTTP
from prime_hub.refs import check_taskset_name
from rich.markup import escape
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn

from ..client import APIClient, APIError
from ..core import Config
from ..core.client import default_user_agent
from ..utils import (
    PlainTyper,
    confirm_or_skip,
    get_console,
    is_plain_mode,
    json_output_help,
    output_data_as_json,
    validate_output_format,
)
from ..utils.hub_packages import Packages, is_package
from . import env
from . import hub_views as views
from .teams import fetch_teams

app = PlainTyper(
    help="Publish, find and download packages, tasks and tasksets", no_args_is_help=True
)

taskset_app = PlainTyper(
    help="Change which tasks a taskset has, and release it", no_args_is_help=True
)
app.add_typer(taskset_app, name="taskset")

console = get_console()
error_console = get_console(stderr=True)

T = TypeVar("T")

# What a task's version or a taskset's release can be.
_NUMBER = re.compile(r"[1-9][0-9]{0,8}")
_PACKAGE_VERSION = re.compile(r"[A-Za-z0-9][A-Za-z0-9.+!_-]*")

_CONFIRM_FROM = 10
_DOWNLOAD_JOBS = 128
_UPLOAD_JOBS = 32
_OPEN_FILES = 4096

_REPORT_HELP = (
    ".total, .failed = numbers, .statuses = {status: number}",
    ".items[] = {name, status, owner?, version?, version_id?, folder?, error?, error_code?}",
)
PUSH_JSON_HELP = json_output_help(
    *_REPORT_HELP,
    ".items[].status = created | exists | failed",
    ".taskset? = {owner, name, added, member_count}",
)
PULL_JSON_HELP = json_output_help(
    *_REPORT_HELP,
    ".items[].status = downloaded | skipped | failed",
    ".destination = string",
    "package: . = {kind, package{owner, name, version}, destination}",
)
LIST_JSON_HELP = json_output_help(
    "task: .items[] = {id, owner, name, description, labels[], task_type, latest_version,"
    " archived_at, created_at, updated_at}",
    "taskset: .items[] = {id, owner, name, description, task_type, member_count,"
    " latest_release, archived_at, created_at, updated_at}",
    "package: .items[] = {id, owner, name, description, kinds[], visibility, tags[],"
    " latest_version, created_at, updated_at}",
)
SHOW_JSON_HELP = json_output_help(
    ".kind = task | taskset | release | package",
    "task: .task = {owner, name, labels[], version{...}, versions[], version_count, ...}",
    "taskset: .taskset = {owner, name, member_count, latest{...}, ...}, .releases[],"
    " .members[] = {position, task{owner, name, latest_version}}",
    "release: .release = {release, member_count, ...}, .tasks[] = {position, owner, name,"
    " version, version_id, content_hash, archive_sha256, archive_size}",
    "package: .package = {owner, name, kinds[], visibility, latest_version, ...},"
    " .releases[] = {version, kinds[], yanked, content_hash, created_at, ...}",
)
MEMBERS_JSON_HELP = json_output_help(". = {added, removed, member_count}")
RELEASE_JSON_HELP = json_output_help(
    ".status = created | unchanged",
    ".release = {owner, name, release, member_count, manifest_sha256, created_at, ...}",
)
EDIT_JSON_HELP = json_output_help(
    ".task? or .taskset? = the edited one",
    ".labels? = {total, updated, unchanged, dry_run, changes[]}",
)
STATE_JSON_HELP = json_output_help(".items[] = {kind, owner, name, archived}")

_OUTPUT = typer.Option("table", "--output", "-o", help="Output format: table or json")
_PACKAGE_PANEL = "Packages only"
_TASK_PANEL = "Tasks only"
_TASK_ARGUMENT = "OWNER/NAME, or NAME for your own"
_STDIN_HELP = "Use - to read names, or the JSON of `prime hub list`, from stdin."


# --- shared -------------------------------------------------------------------


def _client() -> HubClient:
    config = Config()
    return HubClient(
        api_key=config.api_key, base_url=config.base_url, user_agent=default_user_agent()
    )


@contextlib.contextmanager
def _packages() -> Iterator[Packages]:
    config = Config()
    http = HubHTTP(api_key=config.api_key, base_url=config.base_url, agent=default_user_agent())
    try:
        yield Packages(http)
    finally:
        http.close()


def _package(ref: Ref) -> dict:
    with _packages() as packages:
        return packages.get(ref.owner, ref.name)


def _default_owner() -> str:
    """The selected team's slug, or your own username."""
    api = APIClient()
    frontend = api.config.frontend_url.rstrip("/")
    team = (api.config.team_id or "").strip()
    if team:
        for item in fetch_teams(api):
            if team in (item.get("teamId"), item.get("slug")):
                if item.get("slug"):
                    return str(item["slug"])
                raise TaskFolderError(
                    f"The team {item.get('name')} has no handle yet. An admin can choose one "
                    f"at {frontend}/dashboard/team-profile."
                )
        raise TaskFolderError(
            "The selected team isn't one of yours. Change it with `prime switch`, or pass --owner."
        )
    response = api.get("/user/whoami")
    data = response.get("data")
    slug = data.get("slug") if isinstance(data, dict) else None
    if not slug:
        raise TaskFolderError(
            f"You have no username yet. Choose one at {frontend}/dashboard/profile, "
            "or select a team with `prime switch`."
        )
    return str(slug)


class _Owner:
    """The default owner, looked up only if a name needs it."""

    def __init__(self, given: Optional[str] = None):
        self._slug = given.strip() if given else None

    @property
    def slug(self) -> str:
        if self._slug is None:
            self._slug = _default_owner()
        return self._slug

    def parse(self, text: str) -> Ref:
        return parse(text, None if "/" in text else self.slug)

    def parse_any(self, text: str) -> Tuple[Ref, Optional[str]]:
        """The name, and the version as written. One that can't be a task's can only be a
        package's; `latest` is None."""
        base, at, version = text.strip().partition("@")
        if not at or version in ("", "latest") or _NUMBER.fullmatch(version):
            return self.parse(text), version if at and version != "latest" else None
        if _PACKAGE_VERSION.fullmatch(version) is None:
            raise TaskFolderError(f"{text!r}: {version!r} can't be a version")
        return self.parse(base), version

    def parse_all(self, texts: List[str], no_versions: Optional[str] = None) -> List[Ref]:
        """`no_versions` is what to say where a version can't be given."""
        if texts == ["-"]:
            text = sys.stdin.read()
            # A task list's JSON carries versions without anyone having asked for one.
            words = [] if text.lstrip().startswith(("{", "[")) else text.split()
            if no_versions and any("@" in word for word in words):
                raise TaskFolderError(no_versions)
            bare = any("/" not in word for word in words)
            return parse_many(text, self.slug if bare else None)
        if "-" in texts:
            raise TaskFolderError("`-` reads every name from stdin: give it alone")
        if no_versions and any("@" in text for text in texts):
            raise TaskFolderError(no_versions)
        return list(dict.fromkeys(self.parse(text) for text in texts))


@contextlib.contextmanager
def _errors() -> Iterator[None]:
    try:
        yield
    except HubError as exc:
        error_console.print(
            f"[red]Error:[/red] {escape(exc.message)} [dim]({exc.code})[/dim]", soft_wrap=True
        )
        if exc.status_code == 401:
            error_console.print("[dim]Run `prime login`, or set PRIME_API_KEY.[/dim]")
        raise typer.Exit(1) from None
    except (PrimeHubError, APIError, OSError, ValueError) as exc:
        error_console.print(f"[red]Error:[/red] {escape(str(exc))}", soft_wrap=True)
        raise typer.Exit(1) from None


def _not_found(text: str, ref: Ref, owner: _Owner) -> TaskFolderError:
    message = f"There is no task, taskset or package '{ref.owner}/{ref.name}' that you can read."
    if "/" in text:
        # Only a hint: who you are may not be known, and isn't what went wrong.
        with contextlib.suppress(PrimeHubError, APIError):
            if ref.owner != owner.slug:
                message += (
                    " The part before the first `/` is the owner: for a task of yours with "
                    f"that name, write {owner.slug}/{text}."
                )
    return TaskFolderError(message)


def _either(
    text: str,
    ref: Ref,
    owner: _Owner,
    task: Callable[[], T],
    taskset: Callable[[], T],
    package: Callable[[], T],
    version: Optional[str] = None,
) -> T:
    """What a name means is found by asking: an owner's tasks, tasksets and packages
    share one set of names, and only a task's can hold `/`."""
    numbered = version is None or _NUMBER.fullmatch(version) is not None
    if numbered:
        try:
            return task()
        except NotFoundError as exc:
            if exc.code != "task_not_found":
                raise
    if "/" not in ref.name:
        if numbered:
            try:
                return taskset()
            except NotFoundError as exc:
                if exc.code != "taskset_not_found":
                    raise
        try:
            return package()
        except NotFoundError as exc:
            if exc.code != "package_not_found":
                raise
    if not numbered:
        raise TaskFolderError(
            f"There is no package '{ref.owner}/{ref.name}' that you can read. (A task's "
            "version and a taskset's release are numbers from 1.)"
        )
    raise _not_found(text, ref, owner)


def _package_refuses(ref: Ref, why: str) -> Callable[[], Any]:
    def refuse() -> Any:
        found = _package(ref)
        raise TaskFolderError(f"{found['owner']}/{found['name']} is a package, {why}")

    return refuse


@contextlib.contextmanager
def _progress(label: str, output: str) -> Iterator[Optional[Callable[[int, int], None]]]:
    if output == "json" or is_plain_mode() or not sys.stderr.isatty():
        yield None
        return
    bar = Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=error_console,
        transient=True,
    )
    with bar:
        row = bar.add_task(label, total=None)

        def tell(done: int, total: int) -> None:
            bar.update(row, completed=done, total=total)

        yield tell


def _allow_many_files() -> None:
    """Each download holds a connection open, and some systems allow 256 files."""
    with contextlib.suppress(ImportError, OSError, ValueError):
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        wanted = _OPEN_FILES if hard == resource.RLIM_INFINITY else min(_OPEN_FILES, hard)
        if soft != resource.RLIM_INFINITY and soft < wanted:
            resource.setrlimit(resource.RLIMIT_NOFILE, (wanted, hard))


def _finish(report: TransferReport, output: str, extra: Optional[dict] = None) -> None:
    if output == "json":
        output_data_as_json({**report.as_dict(), **(extra or {})}, console)
    else:
        views.show_failures(report)
    if report.failures:
        if output != "json":
            error_console.print(
                f"[red]{len(report.failures)} of {len(report.items)} tasks failed.[/red] "
                "Run the same command again: what succeeded is not done twice."
            )
        raise typer.Exit(1)


def _say(message: str) -> None:
    """One line, however narrow the terminal: a path or a name stays whole."""
    console.print(f"[green]✓[/green] {escape(message)}", soft_wrap=True, highlight=False)


def _tasks(count: int) -> str:
    return f"{count} task{'' if count == 1 else 's'}"


# --- commands -----------------------------------------------------------------


def _holds(folder: Path, max_depth: int, kind: Optional[str]) -> Tuple[List[Path], bool]:
    """The tasks to upload, and whether `folder` is itself the task. No tasks: a package."""
    if not folder.is_dir():
        raise TaskFolderError(f"{folder} isn't a folder")
    if kind not in (None, "task", "package"):
        raise TaskFolderError("--kind is task or package")
    package = is_package(folder)
    if kind == "package":
        if not package:
            raise TaskFolderError(f"{folder} isn't a package: it has no pyproject.toml of one")
        return [], False
    # A task may be given by a link to it. `discover` follows none.
    found = [folder] if (folder / "task.toml").is_file() else discover(_real(folder), max_depth)
    if package and kind is None:
        if not found:
            return [], False
        raise TaskFolderError(
            f"{folder} is a package (pyproject.toml) and holds {_tasks(len(found))}. Pass "
            "--kind package to publish the package, or --kind task to upload the tasks."
        )
    if not found:
        what = "task.toml" if kind else "pyproject.toml of a package, and no task.toml"
        raise TaskFolderError(
            f"{folder} has no {what}, or up to {max_depth} levels under it. "
            "Use --max-depth to search deeper for tasks."
        )
    return found, found == [folder]


def _real(folder: Path) -> Path:
    return folder.resolve() if folder.is_symlink() else folder


def _refuse(options: Dict[str, Any], what: str) -> None:
    given = [option for option, value in options.items() if value]
    if given:
        raise TaskFolderError(f"{', '.join(given)}: for {what} only")


@app.command("push", epilog=PUSH_JSON_HELP)
def push(
    folder: Path = typer.Argument(..., help="A package, a task, or a folder of tasks"),
    owner: Optional[str] = typer.Option(
        None, "--owner", help="User or team to push under (default: the selected team, or you)"
    ),
    name: Optional[str] = typer.Option(
        None,
        "--name",
        help="Name for a package or one task (default: pyproject.toml's, or task.toml's, then "
        "the folder's)",
    ),
    kind: Optional[str] = typer.Option(
        None, "--kind", help="Say what the folder is, when it could be both: task or package"
    ),
    description: Optional[str] = typer.Option(
        None,
        "--description",
        help="Description for the tasks this creates",
        rich_help_panel=_TASK_PANEL,
    ),
    labels: Optional[List[str]] = typer.Option(
        None,
        "--label",
        help="Label the uploaded tasks; repeat for more",
        rich_help_panel=_TASK_PANEL,
    ),
    taskset: Optional[str] = typer.Option(
        None,
        "--taskset",
        help="Also add them to this taskset, creating it if needed",
        rich_help_panel=_TASK_PANEL,
    ),
    max_depth: int = typer.Option(
        3, "--max-depth", min=0, help="Levels to search for tasks", rich_help_panel=_TASK_PANEL
    ),
    jobs: int = typer.Option(
        _UPLOAD_JOBS, "--jobs", min=1, help="Uploads at once", rich_help_panel=_TASK_PANEL
    ),
    yes: bool = typer.Option(
        False,
        "--yes",
        "-y",
        help=f"Don't ask before uploading {_CONFIRM_FROM} tasks or more",
        rich_help_panel=_TASK_PANEL,
    ),
    visibility: Optional[str] = typer.Option(
        None, "--visibility", help="PUBLIC or PRIVATE", rich_help_panel=_PACKAGE_PANEL
    ),
    runtime: Optional[str] = typer.Option(
        None,
        "--runtime",
        help="Verifiers API it targets: v0 or v1 (default: by its verifiers requirement)",
        rich_help_panel=_PACKAGE_PANEL,
    ),
    auto_bump: bool = typer.Option(
        False, "--auto-bump", help="Bump the patch version first", rich_help_panel=_PACKAGE_PANEL
    ),
    rc: bool = typer.Option(
        False, "--rc", help="Bump or start a .rc pre-release", rich_help_panel=_PACKAGE_PANEL
    ),
    post: bool = typer.Option(
        False, "--post", help="Bump or start a .post release", rich_help_panel=_PACKAGE_PANEL
    ),
    output: str = _OUTPUT,
) -> None:
    """Publish a package, or upload a task or every task under a folder.

    A folder with a pyproject.toml is a package; a task is a folder with a task.toml.

    New content becomes a task's next version. The same content again finds the version
    it already has, so an interrupted push can simply be run again.

    A task's upload follows .gitignore and leaves out .env files. A .hubignore at its root
    has the last word on both.
    """
    validate_output_format(output, console)
    labels = list(dict.fromkeys(labels or []))
    with _errors():
        folders, single = _holds(folder, max_depth, kind)
        package_options = {
            "--visibility": visibility,
            "--runtime": runtime,
            "--auto-bump": auto_bump,
            "--rc": rc,
            "--post": post,
        }
        if folders:
            _refuse(package_options, "packages")
        else:
            _refuse(
                {
                    "--description": description,
                    "--label": labels,
                    "--taskset": taskset,
                    "--output json": output == "json",
                },
                "tasks",
            )
            env.push(
                env_id=None,
                path=str(folder),
                name=name,
                owner=owner.strip() if owner else None,
                team=None,
                visibility=visibility,
                runtime=runtime,
                auto_bump=auto_bump,
                rc=rc,
                post=post,
            )
            return
        if name and not single:
            raise TaskFolderError("--name is for one task; this is a folder of them")
        into: Optional[Ref] = None
        default = _Owner(owner)
        if taskset:
            into = _taskset(default, taskset)
            check_taskset_name(into.name)
        under = default.slug

        if len(folders) >= _CONFIRM_FROM and not yes:
            question = f"Upload {len(folders)} tasks from {folder.resolve()} under {under}?"
            if not sys.stdin.isatty():
                raise TaskFolderError(f"{question} Pass --yes to do it without a terminal.")
            if not confirm_or_skip(question, False, err=True):
                raise typer.Exit(1)

        with _client() as client:
            if into is not None:
                _require_open(client, into)
            with _progress("Uploading tasks", output) as tell:
                report = client.tasks.upload(
                    folders,
                    owner=under,
                    name=name,
                    description=description,
                    labels=labels,
                    jobs=jobs,
                    progress=tell,
                )
            extra: dict = {}
            members: Optional[MembersResult] = None
            # A task that was already there keeps its labels on upload.
            known = [
                item.name
                for item in report.items
                if item.status == "exists" or (item.status == "created" and item.version != 1)
            ]
            if labels and known:
                client.tasks.label(under, known, add=labels)
            if not report.failures:
                if into is not None:
                    client.tasksets.get_or_create(into.owner, into.name)
                    members = client.tasksets.add(
                        into.owner, into.name, [Ref(under, item.name) for item in report.items]
                    )
                    extra["taskset"] = {
                        "owner": into.owner,
                        "name": into.name,
                        "added": members.added,
                        "member_count": members.member_count,
                    }

        if output != "json" and not report.failures:
            if len(report.items) == 1:
                item = report.items[0]
                what = "Uploaded" if item.status == "created" else "Already on the Hub:"
                _say(f"{what} {item.owner}/{item.name}@{item.version}")
            else:
                _say(
                    f"{_tasks(len(report.items))} under {under}: "
                    f"{report.count('created')} uploaded, "
                    f"{report.count('exists')} already there"
                )
            if into is not None and members is not None:
                _say(
                    f"Added {members.added} to the taskset "
                    f"{into.owner}/{into.name}, now {_tasks(members.member_count)}"
                )
        _finish(report, output, extra)


def _require_open(client: HubClient, taskset: Ref) -> None:
    """Find out before the uploads, not after, that they can't go in this taskset."""
    try:
        found = client.tasksets.get(taskset.owner, taskset.name)
    except NotFoundError:
        try:
            client.tasks.archive_link(taskset)
        except NotFoundError:
            return
        raise TaskFolderError(f"{taskset} is a task, so a taskset can't have that name.") from None
    if found.archived_at is not None:
        raise TaskFolderError(
            f"The taskset {taskset} is archived. Bring it back with `prime hub restore {taskset}`."
        )


@app.command("list", epilog=LIST_JSON_HELP)
def list_(
    kind: str = typer.Option(..., "--kind", help="What to list: task, taskset or package"),
    owner: Optional[str] = typer.Option(
        None, "--owner", help="A user's or team's (default: the selected team's, or yours)"
    ),
    everyone: bool = typer.Option(False, "--all", help="All that you can read, whoever owns them"),
    labels: Optional[List[str]] = typer.Option(
        None, "--label", help="Tasks with this label; repeat to require several"
    ),
    sort: Optional[str] = typer.Option(
        None,
        "--sort",
        help="Tasks and tasksets by name (the default), or newest (last created first). "
        "Packages are listed last changed first",
    ),
    archived: bool = typer.Option(False, "--archived", help="The archived ones instead"),
    limit: Optional[int] = typer.Option(None, "--limit", min=1, help="At most this many"),
    ids: bool = typer.Option(
        False, "--ids", help="Print OWNER/NAME, one a line, for another command's stdin"
    ),
    output: str = _OUTPUT,
) -> None:
    """List packages, tasks or tasksets. Every match is listed unless --limit is given.

    To download a selection:
    prime hub list --kind task --label swe --ids | prime hub pull - ./tasks
    """
    validate_output_format(output, console)
    with _errors():
        if kind not in ("task", "taskset", "package"):
            raise TaskFolderError("--kind is task, taskset or package")
        if kind == "package":
            _refuse({"--sort": sort, "--archived": archived}, "tasks and tasksets")
        if sort not in (None, "name", "newest"):
            raise TaskFolderError("--sort is name or newest")
        if ids and output == "json":
            raise TaskFolderError("Choose either --ids or --output json")
        if everyone and owner:
            raise TaskFolderError("Choose either --owner or --all")
        if labels and kind != "task":
            raise TaskFolderError("Only tasks have labels")
        under = None if everyone else _Owner(owner).slug
        if kind == "package":
            with _packages() as packages:
                _show_packages(packages.list(owner=under, limit=limit), ids, output)
            return
        order: Any = sort or "name"
        items: List[Any]
        with _client() as client:
            if kind == "task":
                items = list(
                    client.tasks.list(
                        owner=under,
                        labels=labels or [],
                        sort=order,
                        archived=archived,
                        limit=limit,
                    )
                )
            else:
                items = list(
                    client.tasksets.list(owner=under, sort=order, archived=archived, limit=limit)
                )
    if ids:
        for item in items:
            typer.echo(f"{item.owner}/{item.name}")
    elif output == "json":
        output_data_as_json({"items": [item.model_dump(mode="json") for item in items]}, console)
    elif kind == "task":
        views.show_tasks(items)
    else:
        views.show_tasksets(items)


def _show_packages(items: List[dict], ids: bool, output: str) -> None:
    if ids:
        for item in items:
            typer.echo(f"{item['owner']}/{item['name']}")
    elif output == "json":
        output_data_as_json({"items": items}, console)
    else:
        views.show_packages(items)


@app.command("show", epilog=SHOW_JSON_HELP)
def show(
    name: str = typer.Argument(..., help=f"{_TASK_ARGUMENT}, with @VERSION or @RELEASE"),
    all_members: bool = typer.Option(False, "--members", help="List every task of a taskset"),
    output: str = _OUTPUT,
) -> None:
    """Show a package and its releases, a task and its versions, or a taskset, its tasks
    and its releases."""
    validate_output_format(output, console)
    with _errors(), _client() as client:
        owner = _Owner()
        ref, version = owner.parse_any(name)
        release = version or ("latest" if "@" in name else None)
        result: dict

        def task() -> dict:
            found = client.tasks.get(ref.owner, ref.name, version=ref.version)
            return {"kind": "task", "task": found}

        def taskset() -> dict:
            found = client.tasksets.get(ref.owner, ref.name)
            if "@" in name:
                sealed = client.tasksets.manifest(ref.owner, ref.name, ref.version or "latest")
                return {
                    "kind": "release",
                    "release": sealed.release,
                    "tasks": sealed.manifest.tasks,
                }
            return {
                "kind": "taskset",
                "taskset": found,
                "members": client.tasksets.members(
                    ref.owner,
                    ref.name,
                    limit=None if all_members or output == "json" else views.MEMBERS_SHOWN,
                ),
                "releases": client.tasksets.releases(
                    ref.owner,
                    ref.name,
                    limit=None if output == "json" else views.RELEASES_SHOWN,
                ),
            }

        def package() -> dict:
            with _packages() as packages:
                found = packages.get(ref.owner, ref.name)
                at = found["owner"], found["name"]
                if release is not None:
                    releases = [packages.release(*at, release)]
                else:
                    shown = None if output == "json" else views.RELEASES_SHOWN
                    releases = packages.releases(*at, limit=shown)
            return {"kind": "package", "package": found, "releases": releases}

        result = _either(name, ref, owner, task, taskset, package, version)
    if output == "json":
        output_data_as_json(_plain(result), console)
    elif result["kind"] == "task":
        views.show_task(result["task"])
    elif result["kind"] == "release":
        views.show_release(result["release"], result["tasks"], all_members)
    elif result["kind"] == "package":
        views.show_package(result["package"], result["releases"], release)
    else:
        views.show_taskset(result["taskset"], result["members"], result["releases"])


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_plain(item) for item in value]
    return value.model_dump(mode="json") if hasattr(value, "model_dump") else value


@app.command("pull", epilog=PULL_JSON_HELP)
def pull(
    name: str = typer.Argument(
        ...,
        help=f"A package, task or taskset: {_TASK_ARGUMENT}, with @VERSION or @RELEASE if "
        f"not the latest. {_STDIN_HELP}",
    ),
    destination: Optional[Path] = typer.Argument(
        None, help="Folder to create (default: the name's last part)"
    ),
    jobs: int = typer.Option(_DOWNLOAD_JOBS, "--jobs", min=1, help="Downloads at once"),
    output: str = _OUTPUT,
) -> None:
    """Download a package's source, a task, a taskset's release, or the tasks named on stdin.

    A taskset's release is written as manifest.json, paths.json and a folder per task under tasks/.
    Every task is checked against its hashes before its folder appears. Run the command
    again to resume: what is already there is checked and kept, and a folder you edited
    is never written over. A package goes into a new folder.
    """
    validate_output_format(output, console)
    with _errors(), _client() as client:
        owner = _Owner()
        _allow_many_files()
        if name == "-":
            if destination is None:
                raise TaskFolderError("Say which folder to put the tasks in")
            refs = owner.parse_all(["-"])
            with _progress("Downloading tasks", output) as tell:
                report = client.tasks.download_many(refs, destination, jobs=jobs, progress=tell)
        else:
            ref, version = owner.parse_any(name)
            target = destination or Path(ref.name.rpartition("/")[2])

            def task() -> TransferReport:
                item = client.tasks.download(ref, target)
                return TransferReport([item], destination=item.folder)

            def taskset() -> TransferReport:
                with _progress("Downloading tasks", output) as tell:
                    return client.tasksets.download(
                        ref.owner,
                        ref.name,
                        target,
                        release=ref.version or "latest",
                        jobs=jobs,
                        progress=tell,
                    )

            def package() -> None:
                _pull_package(ref, version, target, output)

            found: Optional[TransferReport] = _either(
                name, ref, owner, task, taskset, package, version
            )
            if found is None:
                return
            report = found
        if output != "json" and not report.failures:
            kept = report.count("skipped")
            _say(
                f"{_tasks(len(report.items))} in {report.destination}"
                + (f" ({kept} already there)" if kept else "")
            )
        _finish(report, output)


def _pull_package(ref: Ref, version: Optional[str], target: Path, output: str) -> None:
    found = _package(ref)
    if target.is_symlink() or (target.exists() and not _is_empty_folder(target)):
        raise TaskFolderError(f"{target} already exists: a package goes into a new folder")
    owner, name = found["owner"], found["name"]
    # What it prints along the way isn't part of the JSON.
    printed = contextlib.redirect_stdout(sys.stderr) if output == "json" else None
    with printed or contextlib.nullcontext():
        env.pull(env_id=f"{owner}/{name}", target=str(target), version=version or "latest")
    if output == "json":
        package = {"owner": owner, "name": name, "version": version or found["latest_version"]}
        output_data_as_json(
            {"kind": "package", "package": package, "destination": str(target)}, console
        )


def _is_empty_folder(path: Path) -> bool:
    return path.is_dir() and not any(path.iterdir())


@taskset_app.command("add", epilog=MEMBERS_JSON_HELP)
def add(
    taskset: str = typer.Argument(..., help=f"Taskset: {_TASK_ARGUMENT}"),
    tasks: List[str] = typer.Argument(..., help=f"Tasks: {_TASK_ARGUMENT}. {_STDIN_HELP}"),
    output: str = _OUTPUT,
) -> None:
    """Add tasks to a taskset, creating it if needed.

    The list holds tasks. A release is what pins their versions.
    """
    validate_output_format(output, console)
    with _errors(), _client() as client:
        owner = _Owner()
        ref = _taskset(owner, taskset)
        check_taskset_name(ref.name)
        members = owner.parse_all(tasks, _NO_MEMBER_VERSIONS)
        if not members:
            raise TaskFolderError("There are no tasks to add")
        # All of them before anything changes: a taskset can't be deleted, and a long list
        # is added in several requests.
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


@taskset_app.command("remove", epilog=MEMBERS_JSON_HELP)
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
        ref = _taskset(owner, taskset)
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


_NO_MEMBER_VERSIONS = (
    "A taskset's list holds tasks, not versions: leave out the @. "
    "`prime hub taskset release` pins the latest version of each."
)


def _taskset(owner: _Owner, text: str) -> Ref:
    ref = owner.parse(text)
    if "@" in text:
        raise TaskFolderError(f"{text!r}: give the taskset's name without @")
    return ref


@taskset_app.command("release", epilog=RELEASE_JSON_HELP)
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
        ref = _taskset(_Owner(), taskset)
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
    names: List[str] = typer.Argument(
        ..., help=f"A task or taskset: {_TASK_ARGUMENT}. Several for labels. {_STDIN_HELP}"
    ),
    new_name: Optional[str] = typer.Option(None, "--name", help="Rename a task"),
    description: Optional[str] = typer.Option(
        None, "--description", help="New description; an empty one clears it"
    ),
    labels: Optional[List[str]] = typer.Option(
        None, "--label", help="Add a label; repeat for more"
    ),
    remove_labels: Optional[List[str]] = typer.Option(
        None, "--remove-label", help="Take a label off; repeat for more"
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show which labels would change"),
    output: str = _OUTPUT,
) -> None:
    """Rename or describe a task or taskset, or change labels on many tasks at once.

    prime hub list --kind task --ids | prime hub edit - --label swe
    """
    validate_output_format(output, console)
    with _errors(), _client() as client:
        owner = _Owner()
        refs = owner.parse_all(names, "Versions never change: leave out the @")
        labelling = bool(labels or remove_labels)
        describing = new_name is not None or description is not None
        if not labelling and not describing:
            raise TaskFolderError("Say what to change: --name, --description or --label")
        if describing and (len(refs) != 1 or names == ["-"]):
            raise TaskFolderError("--name and --description change one task or taskset")
        if dry_run and (describing or not labelling):
            raise TaskFolderError("--dry-run is for --label and --remove-label")
        result: dict = {}
        if describing:
            ref = refs[0]
            if labelling:
                # A refusal of the labels comes before the other change.
                _edit_labels(client, refs, labels or [], remove_labels or [], True)
            changes: dict = {}
            if description is not None:
                changes["description"] = description or None

            def task() -> dict:
                edited = client.tasks.update(ref.owner, ref.name, new_name=new_name, **changes)
                return {"task": edited.model_dump(mode="json")}

            def taskset() -> dict:
                if new_name is not None:
                    client.tasksets.get(ref.owner, ref.name)
                    raise TaskFolderError("A taskset can't be renamed")
                edited = client.tasksets.update(ref.owner, ref.name, **changes)
                return {"taskset": edited.model_dump(mode="json")}

            package = _package_refuses(
                ref,
                "so its settings are on its page: "
                f"{Config().frontend_url.rstrip('/')}/dashboard/environments/{ref.owner}/{ref.name}",
            )
            result.update(_either(names[0], ref, owner, task, taskset, package))
            if "task" in result:
                refs = [Ref(ref.owner, result["task"]["name"])]
        if labelling:
            result["labels"] = _edit_labels(
                client, refs, labels or [], remove_labels or [], dry_run
            )
    if output == "json":
        output_data_as_json(result, console)
        return
    changed = result.get("labels")
    if changed is not None:
        verb = "would change" if dry_run else "changed"
        _say(f"Labels {verb} on {changed['updated']} of {_tasks(changed['total'])}")
        if dry_run:
            for change in changed["changes"][:50]:
                before, after = ", ".join(change["before"]), ", ".join(change["after"])
                console.print(escape(f"  {change['name']}: {before or '-'} -> {after or '-'}"))
    edited = result.get("task") or result.get("taskset")
    if edited is not None:
        _say(f"Edited {edited['owner']}/{edited['name']}")


def _edit_labels(
    client: HubClient, refs: List[Ref], add: List[str], remove: List[str], dry_run: bool
) -> dict:
    several = len({ref.owner for ref in refs}) > 1 or len(refs) > MAX_PER_EDIT
    if several and not dry_run:
        # The Hub changes one request's tasks together or not at all. This takes more
        # than one, so find out first what any of them would refuse.
        _edit_labels(client, refs, add, remove, True)
    changes: List[dict] = []
    total = {"total": 0, "updated": 0, "unchanged": 0}
    for slug in dict.fromkeys(ref.owner for ref in refs):
        part = client.tasks.label(
            slug,
            [ref.name for ref in refs if ref.owner == slug],
            add=add,
            remove=remove,
            dry_run=dry_run,
        )
        total["total"] += part.total
        total["updated"] += part.updated
        total["unchanged"] += part.unchanged
        changes += [{"owner": slug, **change.model_dump()} for change in part.changes]
    return {**total, "dry_run": dry_run, "changes": changes}


def _set_archived(names: List[str], archived: bool, output: str) -> None:
    validate_output_format(output, console)
    done: List[dict] = []
    with _errors(), _client() as client:
        owner = _Owner()
        refs = [(text, _taskset(owner, text)) for text in dict.fromkeys(names)]
        for text, ref in refs:
            found: dict = _either(
                text,
                ref,
                owner,
                lambda ref=ref: _archive_one("task", client.tasks, ref, archived),
                lambda ref=ref: _archive_one("taskset", client.tasksets, ref, archived),
                _package_refuses(ref, "and packages can't be archived"),
            )
            done.append(found)
            if output != "json":
                verb = "Archived" if archived else "Restored"
                _say(f"{verb} the {found['kind']} {found['owner']}/{found['name']}")
    if output == "json":
        output_data_as_json({"items": done}, console)


def _archive_one(kind: str, resource: Any, ref: Ref, archived: bool) -> dict:
    change = resource.archive if archived else resource.restore
    found = change(ref.owner, ref.name)
    return {"kind": kind, "owner": found.owner, "name": found.name, "archived": archived}


@app.command("archive", epilog=STATE_JSON_HELP)
def archive(
    names: List[str] = typer.Argument(..., help=f"Tasks or tasksets: {_TASK_ARGUMENT}"),
    output: str = _OUTPUT,
) -> None:
    """Hide a task or taskset from lists. Nothing is deleted.

    An archived task takes no new versions and an archived taskset no new releases.
    What was released before can still be downloaded.
    """
    _set_archived(names, True, output)


@app.command("restore", epilog=STATE_JSON_HELP)
def restore(
    names: List[str] = typer.Argument(..., help=f"Tasks or tasksets: {_TASK_ARGUMENT}"),
    output: str = _OUTPUT,
) -> None:
    """Bring back an archived task or taskset."""
    _set_archived(names, False, output)
