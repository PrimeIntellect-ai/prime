"""`prime tasks`: upload, version, and pull stored tasks."""

import contextlib
import sys
from pathlib import Path
from typing import Any, Callable, Iterator, List, Optional, Set, Tuple

import typer
from rich.markup import escape
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn

from prime_cli.hub import (
    ArchiveLink,
    HubClient,
    HubError,
    MembersResult,
    NotFoundError,
    PrimeHubError,
    Ref,
    TaskDetail,
    TaskFolderError,
    TransferReport,
    discover,
    parse,
    parse_many,
    task_name,
)
from prime_cli.hub.client import MAX_PER_EDIT
from prime_cli.hub.refs import check_taskset_name, comparable_name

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
from . import tasks_views as views
from .teams import fetch_teams

app = PlainTyper(help="Upload, version, and pull tasks", no_args_is_help=True)

console = get_console()
error_console = get_console(stderr=True)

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
)
LIST_JSON_HELP = json_output_help(
    ".items[] = {id, owner, name, description, labels[], task_type, latest_version,"
    " archived_at, created_at, updated_at}",
)
SHOW_JSON_HELP = json_output_help(
    ".task = {owner, name, labels[], version{...}, versions[], version_count, ...}",
    ".results[] = {version, kind, author, created_at, ...}, newest first",
    "kind eval: {model, harness, passes, attempts}, kind qc: {check, passed, note}",
)
ANNOTATE_JSON_HELP = json_output_help(
    ".status = created | exists",
    ".result = {id, name, version, kind, author, created_at, ...}",
    "kind eval: {model, harness, passes, attempts}, kind qc: {check, passed, note}",
)
EDIT_JSON_HELP = json_output_help(
    ".task? = the edited task",
    ".labels? = {total, updated, unchanged, dry_run, changes[]}",
)
STATE_JSON_HELP = json_output_help(".items[] = {owner, name, archived}")

_OUTPUT = typer.Option("table", "--output", "-o", help="Output format: table or json")
_TASK_ARGUMENT = "OWNER/NAME, or NAME for your own"
_STDIN_HELP = "Use - to read names, or the JSON of `prime tasks list`, from stdin."


# --- shared helpers (also used by tasksets.py) --------------------------------


def _client() -> HubClient:
    config = Config()
    return HubClient(
        api_key=config.api_key, base_url=config.base_url, user_agent=default_user_agent()
    )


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
            "The selected team isn't one of yours. Change it with `prime switch`, or say whose: "
            "--owner to push or list, OWNER/NAME for everything else."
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


def _not_found(kind: str, text: str, ref: Ref, owner: _Owner) -> TaskFolderError:
    message = f"There is no {kind} '{ref.owner}/{ref.name}' that you can read."
    if "/" in text:
        # Only a hint: who you are may not be known, and isn't what went wrong.
        with contextlib.suppress(PrimeHubError, APIError):
            if ref.owner != owner.slug:
                # A task's name can hold `/`, so all of it may be the name. A taskset's can't.
                yours = text if kind == "task" else ref.name
                message += (
                    f" The part before the first `/` is the owner: for a {kind} of yours with "
                    f"that name, write {owner.slug}/{yours}."
                )
    return TaskFolderError(message)


def _get_task(client: HubClient, owner: _Owner, text: str) -> TaskDetail:
    ref = owner.parse(text)
    try:
        return client.tasks.get(ref.owner, ref.name, version=ref.version)
    except NotFoundError as exc:
        if exc.code == "task_not_found":
            raise _not_found("task", text, ref, owner) from None
        raise


def _no_at(owner: _Owner, text: str, noun: str) -> Ref:
    ref = owner.parse(text)
    if "@" in text:
        raise TaskFolderError(f"{text!r}: give the {noun}'s name without @")
    return ref


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_plain(item) for item in value]
    return value.model_dump(mode="json") if hasattr(value, "model_dump") else value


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


def _task_folders(folder: Path, max_depth: int) -> Tuple[List[Path], bool]:
    """The tasks to upload, and whether `folder` is itself the task."""
    if not folder.is_dir():
        raise TaskFolderError(f"{folder} isn't a folder")
    if (folder / "task.toml").is_file():
        return [folder], True
    found = discover(folder, max_depth)
    if not found:
        if (folder / "pyproject.toml").is_file():
            raise TaskFolderError(
                f"No task.toml in {folder}. It holds a pyproject.toml, so if it's a package, "
                "publish it with `prime env push` or `prime pipelines push`."
            )
        raise TaskFolderError(
            f"No task.toml in {folder}, or up to {max_depth} levels under it. "
            "Use --max-depth to search deeper."
        )
    return found, False


def _readable_names(folders: List[Path]) -> Set[str]:
    """A folder whose name can't be read is left out: the upload reports it as its own
    failure, and still uploads the others."""
    names = set()
    for folder in folders:
        with contextlib.suppress(TaskFolderError, OSError):
            names.add(task_name(folder))
    return names


def _note_newer_versions(client: HubClient, report: TransferReport) -> None:
    """A taskset holds tasks, not versions. Say so where files just pushed are an older
    version of their task, since the next release won't have them."""
    pushed = [item for item in report.items if item.status == "exists" and item.owner]
    links = client.tasks.archive_links([Ref(item.owner or "", item.name) for item in pushed])
    newer = [
        f"{item.owner}/{item.name}@{link.version.version} (these files are @{item.version})"
        for item, link in zip(pushed, links)
        if isinstance(link, ArchiveLink) and link.version.version != item.version
    ]
    if newer:
        listed = ", ".join(newer[:5]) + (f", and {len(newer) - 5} more" if len(newer) > 5 else "")
        error_console.print(
            "[yellow]Note:[/yellow] a release takes each task's latest version, which isn't "
            f"what was pushed for {_tasks(len(newer))}: {escape(listed)}",
            soft_wrap=True,
            highlight=False,
        )


def _require_open_taskset(client: HubClient, taskset: Ref) -> None:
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
            f"The taskset {taskset} is archived. Bring it back with "
            f"`prime tasksets restore {taskset}`."
        )


@app.command("push", epilog=PUSH_JSON_HELP)
def push(
    folder: Path = typer.Argument(..., help="A task folder, or a folder of them"),
    owner: Optional[str] = typer.Option(
        None, "--owner", help="User or team to upload under (default: the selected team, or you)"
    ),
    name: Optional[str] = typer.Option(
        None, "--name", help="Name for one task (default: task.toml's, then the folder's)"
    ),
    description: Optional[str] = typer.Option(
        None, "--description", help="Description for the tasks this creates"
    ),
    labels: Optional[List[str]] = typer.Option(
        None, "--label", help="Label the uploaded tasks; repeat for more"
    ),
    taskset: Optional[str] = typer.Option(
        None, "--taskset", help="Also add them to this taskset, creating it if needed"
    ),
    max_depth: int = typer.Option(3, "--max-depth", min=0, help="Levels to search for tasks"),
    jobs: int = typer.Option(_UPLOAD_JOBS, "--jobs", min=1, help="Uploads at once"),
    yes: bool = typer.Option(
        False, "--yes", "-y", help=f"Don't ask before uploading {_CONFIRM_FROM} tasks or more"
    ),
    output: str = _OUTPUT,
) -> None:
    """Upload a task, or every task under a folder.

    New content becomes a task's next version. The same content again finds the version
    it already has, so an interrupted push can simply be run again.

    Follows .gitignore and leaves out .env files. A .hubignore at a task's root has the
    last word on both.
    """
    validate_output_format(output, console)
    labels = list(dict.fromkeys(labels or []))
    with _errors():
        folders, single = _task_folders(folder, max_depth)
        if name and not single:
            raise TaskFolderError("--name is for one task; this is a folder of them")
        into: Optional[Ref] = None
        default = _Owner(owner)
        if taskset:
            into = _no_at(default, taskset, "taskset")
            check_taskset_name(into.name)
        under = default.slug
        if into is not None and into.owner == under:
            # Found before anything is uploaded: a task of that name would take it for good.
            names = {name} if name else _readable_names(folders)
            same = sorted(name for name in names if comparable_name(name) == into.name)
            if same:
                raise TaskFolderError(
                    f"The task {same[0]!r} and the taskset {into.name!r} have the same name to "
                    "the Hub. Under one owner a name is a task or a taskset: give the taskset "
                    "another name."
                )

        if len(folders) >= _CONFIRM_FROM and not yes:
            question = f"Upload {len(folders)} tasks from {folder.resolve()} under {under}?"
            if not sys.stdin.isatty():
                raise TaskFolderError(f"{question} Pass --yes to do it without a terminal.")
            if not confirm_or_skip(question, False, err=True):
                raise typer.Exit(1)

        with _client() as client:
            if into is not None:
                _require_open_taskset(client, into)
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
                    _note_newer_versions(client, report)

        if output != "json" and not report.failures:
            if len(report.items) == 1:
                item = report.items[0]
                what = "Uploaded" if item.status == "created" else "Already uploaded:"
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


@app.command("list", epilog=LIST_JSON_HELP)
def list_(
    owner: Optional[str] = typer.Option(
        None, "--owner", help="A user's or team's (default: the selected team's, or yours)"
    ),
    everyone: bool = typer.Option(False, "--all", help="All that you can read, whoever owns them"),
    labels: Optional[List[str]] = typer.Option(
        None, "--label", help="Tasks with this label; repeat to require several"
    ),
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
    model: Optional[str] = typer.Option(None, "--model", help="With an eval of this model"),
    harness: Optional[str] = typer.Option(None, "--harness", help="With an eval in this harness"),
    min_passes: Optional[int] = typer.Option(
        None, "--min-passes", min=0, help="With an eval that passed at least this often"
    ),
    max_passes: Optional[int] = typer.Option(
        None, "--max-passes", min=0, help="With an eval that passed at most this often"
    ),
    attempts: Optional[int] = typer.Option(
        None, "--attempts", min=1, help="With an eval of exactly this many attempts"
    ),
    check: Optional[str] = typer.Option(None, "--check", help="With a result of this check"),
    passed: Optional[bool] = typer.Option(
        None, "--passed/--failed", help="How that --check came out"
    ),
    author: Optional[str] = typer.Option(
        None, "--author", help="With a result this user recorded, by username"
    ),
    ids: bool = typer.Option(
        False, "--ids", help="Print OWNER/NAME, one a line, for another command's stdin"
    ),
    output: str = _OUTPUT,
) -> None:
    """List tasks. Shows up to 50 in table output unless --limit is given;
    --ids and --output json return every match.

    To download a selection:
    prime tasks list --label swe --ids | prime tasks pull - ./tasks

    The filters on results (`prime tasks annotate`) look at a task's latest version,
    and at each author's newest result there. One eval has to match every filter on evals:
    prime tasks list --model MODEL --attempts 8 --min-passes 1 --max-passes 7
    """
    validate_output_format(output, console)
    with _errors():
        if sort not in ("name", "newest"):
            raise TaskFolderError("--sort is name or newest")
        if ids and output == "json":
            raise TaskFolderError("Choose either --ids or --output json")
        if everyone and owner:
            raise TaskFolderError("Choose either --owner or --all")
        if passed is not None and check is None:
            raise TaskFolderError("--passed and --failed are for a --check")
        if min_passes is not None and max_passes is not None and min_passes > max_passes:
            raise TaskFolderError("--min-passes can't be more than --max-passes")
        under = None if everyone else _Owner(owner).slug
        order: Any = sort
        capped = limit is None and not ids and output == "table"
        fetch_limit = views.LIST_LIMIT + 1 if capped else limit
        with _client() as client:
            items = list(
                client.tasks.list(
                    owner=under,
                    labels=labels or [],
                    sort=order,
                    archived=archived,
                    limit=fetch_limit,
                    model=model,
                    harness=harness,
                    min_passes=min_passes,
                    max_passes=max_passes,
                    attempts=attempts,
                    check=check,
                    passed=passed,
                    author=author,
                )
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
        views.show_tasks(items, has_more=has_more)


@app.command("show", epilog=SHOW_JSON_HELP)
def show(
    name: str = typer.Argument(..., help=f"{_TASK_ARGUMENT}, with @VERSION if not the latest"),
    history: bool = typer.Option(
        False, "--history", help="Also the results that a newer one of the same author replaced"
    ),
    output: str = _OUTPUT,
) -> None:
    """Show a task, its versions, and the results on the one asked for."""
    validate_output_format(output, console)
    with _errors(), _client() as client:
        found = _get_task(client, _Owner(), name)
        version = found.version.version
        results = client.tasks.results(
            found.owner,
            found.name,
            version=version,
            history=history,
            limit=None if output == "json" else views.RESULTS_SHOWN + 1,
        )
    if output == "json":
        output_data_as_json(_plain({"task": found, "results": results}), console)
    else:
        views.show_task(found)
        views.show_results(results, version)


@app.command("annotate", epilog=ANNOTATE_JSON_HELP)
def annotate(
    name: str = typer.Argument(..., help=f"{_TASK_ARGUMENT}, with @VERSION if not the latest"),
    model: Optional[str] = typer.Option(None, "--model", help="Eval: the model"),
    harness: Optional[str] = typer.Option(None, "--harness", help="Eval: what ran the model"),
    passes: Optional[int] = typer.Option(
        None, "--passes", min=0, help="Eval: how often it solved the task"
    ),
    attempts: Optional[int] = typer.Option(
        None, "--attempts", min=1, help="Eval: how often it tried"
    ),
    check: Optional[str] = typer.Option(None, "--check", help="Check: its name"),
    passed: Optional[bool] = typer.Option(
        None, "--passed/--failed", help="Check: whether the task passed it"
    ),
    note: Optional[str] = typer.Option(None, "--note", help="Check: why, in a few words"),
    retry_key: Optional[str] = typer.Option(
        None,
        "--retry-key",
        help="A key of your own for this result: run again with it, nothing more is recorded",
    ),
    output: str = _OUTPUT,
) -> None:
    """Record a result on a version of a task: an eval, or a check.

    prime tasks annotate my-task --model MODEL --harness HARNESS --passes 3 --attempts 8

    prime tasks annotate my-task@2 --check my-audit --failed --note "tests leak the answer"

    Results are never changed or deleted. Your newest one for a model and harness, or
    for a check, is the one that counts.
    """
    validate_output_format(output, console)
    with _errors():
        of_eval = (model, harness, passes, attempts)
        of_check = (check, passed, note)
        is_eval = any(value is not None for value in of_eval)
        if is_eval == any(value is not None for value in of_check):
            raise TaskFolderError(
                "Give one result: an eval (--model, --harness, --passes and --attempts) or a "
                "check (--check with --passed or --failed)"
            )
        with _client() as client:
            if is_eval:
                if model is None or harness is None or passes is None or attempts is None:
                    raise TaskFolderError(
                        "An eval needs all of --model, --harness, --passes and --attempts"
                    )
                if passes > attempts:
                    raise TaskFolderError("--passes can't be more than --attempts")
                task = _get_task(client, _Owner(), name)
                outcome = client.tasks.add_eval_result(
                    task.owner,
                    task.name,
                    task.version.version,
                    model=model,
                    harness=harness,
                    passes=passes,
                    attempts=attempts,
                    retry_key=retry_key,
                )
                what = f"{model} with {harness} passed {passes} of {attempts}"
            else:
                if check is None or passed is None:
                    raise TaskFolderError("A check needs --check, and --passed or --failed")
                task = _get_task(client, _Owner(), name)
                outcome = client.tasks.add_check_result(
                    task.owner,
                    task.name,
                    task.version.version,
                    check=check,
                    passed=passed,
                    note=note,
                    retry_key=retry_key,
                )
                what = f"{check} {'passed' if passed else 'failed'}"
    if output == "json":
        output_data_as_json(_plain(outcome), console)
    else:
        verb = "Recorded" if outcome.status == "created" else "Already recorded"
        _say(f"{verb} on {task.owner}/{task.name}@{task.version.version}: {what}")


@app.command("pull", epilog=PULL_JSON_HELP)
def pull(
    name: str = typer.Argument(
        ...,
        help=f"A task: {_TASK_ARGUMENT}, with @VERSION if not the latest. {_STDIN_HELP}",
    ),
    destination: Optional[Path] = typer.Argument(
        None, help="Folder to create (default: the name's last part)"
    ),
    jobs: int = typer.Option(_DOWNLOAD_JOBS, "--jobs", min=1, help="Downloads at once"),
    output: str = _OUTPUT,
) -> None:
    """Download a task, or the tasks named on stdin.

    Every download is checked against its hashes before its folder appears. Run the
    command again to resume: what is already there is checked and kept, and a folder you
    edited is never written over.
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
            ref = owner.parse(name)
            target = destination or Path(ref.name.rpartition("/")[2])
            try:
                item = client.tasks.download(ref, target)
            except NotFoundError as exc:
                if exc.code == "task_not_found":
                    raise _not_found("task", name, ref, owner) from None
                raise
            report = TransferReport([item], destination=item.folder)
        if output != "json" and not report.failures:
            kept = report.count("skipped")
            _say(
                f"{_tasks(len(report.items))} in {report.destination}"
                + (f" ({kept} already there)" if kept else "")
            )
        _finish(report, output)


@app.command("edit", epilog=EDIT_JSON_HELP)
def edit(
    names: List[str] = typer.Argument(
        ..., help=f"Tasks: {_TASK_ARGUMENT}. Several for labels. {_STDIN_HELP}"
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
    """Rename or describe a task, or change labels on many tasks at once.

    prime tasks list --ids | prime tasks edit - --label swe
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
            raise TaskFolderError("--name and --description change one task")
        if dry_run and (describing or not labelling):
            raise TaskFolderError("--dry-run is for --label and --remove-label")
        result: dict = {}
        planned: List[dict] = []
        if describing:
            ref = refs[0]
            if labelling:
                # A refusal of the labels comes before the other change.
                planned = _edit_labels(client, refs, labels or [], remove_labels or [], True)[
                    "changes"
                ]
            changes: dict = {}
            if description is not None:
                changes["description"] = description or None
            try:
                edited = client.tasks.update(ref.owner, ref.name, new_name=new_name, **changes)
            except NotFoundError as exc:
                if exc.code == "task_not_found":
                    raise _not_found("task", names[0], ref, owner) from None
                raise
            result["task"] = edited.model_dump(mode="json")
            refs = [Ref(ref.owner, edited.name)]
        if labelling:
            result["labels"] = _edit_labels(
                client, refs, labels or [], remove_labels or [], dry_run
            )
            if describing:
                # The answer to the first change has the labels from before this one. And if
                # the answer to this one was lost, asking again changed nothing more.
                for change in planned + result["labels"]["changes"]:
                    result["task"]["labels"] = change["after"]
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
    edited_task = result.get("task")
    if edited_task is not None:
        _say(f"Edited {edited_task['owner']}/{edited_task['name']}")


def _edit_labels(
    client: HubClient, refs: List[Ref], add: List[str], remove: List[str], dry_run: bool
) -> dict:
    several = len({ref.owner for ref in refs}) > 1 or len(refs) > MAX_PER_EDIT
    if several and not dry_run:
        # The API changes one request's tasks together or not at all. This takes more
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
        refs = [(text, _no_at(owner, text, "task")) for text in dict.fromkeys(names)]
        change = client.tasks.archive if archived else client.tasks.restore
        for text, ref in refs:
            try:
                found = change(ref.owner, ref.name)
            except NotFoundError as exc:
                if exc.code == "task_not_found":
                    raise _not_found("task", text, ref, owner) from None
                raise
            entry = {"owner": found.owner, "name": found.name, "archived": archived}
            done.append(entry)
            if output != "json":
                verb = "Archived" if archived else "Restored"
                _say(f"{verb} the task {found.owner}/{found.name}")
    if output == "json":
        output_data_as_json({"items": done}, console)


@app.command("archive", epilog=STATE_JSON_HELP)
def archive(
    names: List[str] = typer.Argument(..., help=f"Tasks: {_TASK_ARGUMENT}"),
    output: str = _OUTPUT,
) -> None:
    """Hide tasks from lists. Nothing is deleted.

    An archived task takes no new versions. Versions already released in a taskset
    can still be downloaded.
    """
    _set_archived(names, True, output)


@app.command("restore", epilog=STATE_JSON_HELP)
def restore(
    names: List[str] = typer.Argument(..., help=f"Tasks: {_TASK_ARGUMENT}"),
    output: str = _OUTPUT,
) -> None:
    """Bring back archived tasks."""
    _set_archived(names, False, output)
