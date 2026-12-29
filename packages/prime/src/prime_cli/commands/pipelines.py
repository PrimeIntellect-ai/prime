"""`prime pipelines`: run a pipeline (a package on the Environments Hub) and fetch what it made."""

import json
import math
import os
import re
import shlex
import sys
import tempfile
import time
import tomllib
from pathlib import Path
from typing import Any, List, NoReturn, Optional
from urllib.parse import quote

import httpx
import typer
from rich.markup import escape
from rich.table import Table

from ..client import APIClient, APIError
from ..core import Config
from ..utils import (
    PlainTyper,
    get_console,
    json_output_help,
    output_data_as_json,
    validate_output_format,
)
from ..utils.environment_runtime import (
    VERIFIERS_V0,
    classify_runtime_from_metadata,
    find_verifiers_requirement,
)
from ..utils.hub import HubAPIError, HubClient, ReleaseRequest, publish_release
from ..utils.hub_components import detect_components
from ..utils.package_push import (
    PushError,
    build_wheel,
    check_name_matches_distribution,
    hub_names,
    print_push_error,
    requires_dist_of,
    resolve_owner,
    wheel_distribution,
    wheel_source_mismatches,
    write_source,
)
from ..utils.prompt import confirm_or_skip
from .config import validate_team_id

app = PlainTyper(
    help="Run a pipeline (a package on the Environments Hub) on the platform, and fetch what "
    "it made.",
    no_args_is_help=True,
)
console = get_console()

_RUN_FIELDS = (
    "id, pipeline_id, version, package?, status, error?, stopped, idle, idle_until?, restoring, "
    "forked_from?, "
    "launches[{n, started_at?, ended_at?, ok?, error?, from_machine, settings[], version?}], "
    "outputs[{node, name, bytes}], network{allow[]}, evaluations[], trainings[], deployments[], "
    "spend_limit?, created_at, started_at?, completed_at?"
)
RUN_JSON_HELP = json_output_help(f". = {{{_RUN_FIELDS}}}")
LIST_JSON_HELP = json_output_help(
    ".pipelines[] = {id, name, team_id?, version?, package?, updated_at, runs, latest_run?}",
    f".pipelines[].latest_run = {{{_RUN_FIELDS}}}",
    ".total = number",
    ".page = number",
    ".per_page = number",
)
RUNS_JSON_HELP = json_output_help(
    f".runs[] = {{{_RUN_FIELDS}}}",
    ".total = number",
    ".page = number",
    ".per_page = number",
)
# The most items the platform's lists give in one page.
MAX_PER_PAGE = 100
# A pipeline's or a run's id, as the platform's routes take it.
_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
GET_JSON_HELP = json_output_help(
    f". = {{{_RUN_FIELDS}, spent?, state?, machines[], machine_seconds_limit?, secret_names[]}}",
    ".machines[] = {n, vm?, up_at, down_at?, seconds, cost} — each time a machine was up for "
    "the run; cost is dollars at list price, and isn't billed",
    ".secret_names[] = the names of the secrets the run started with, never their values",
    ".secret_bindings[] = {name, source} — which of them are registered secrets: the platform "
    "looks them up again for a new machine or a fork",
    ".state.jobs = {<status>: number} — how many jobs are ready, waiting, held or terminal (done)",
    ".state.stages.<stage> = {<status>: number}",
    ".state.waiting_on_people[] = {job, stage, reason, by?} — what waits on you",
    ".state.failures[] = {job, stage, reason, error?} — jobs an error holds",
    ".state.skipped_controls[] = {seq, error} — replies the run couldn't apply",
    ".state.graph = the pipeline's stages and how they connect, as its package declares them",
)


def _fail(error: Exception) -> NoReturn:
    console.print(f"[red]Error:[/red] {escape(str(error))}")
    raise typer.Exit(1)


def _team_id(team: Optional[str]) -> Optional[str]:
    """The team a command acts for: `--team`, else the selected account context. `--team` is a
    team's ID, as on the other commands that act for a team; only `push` names a team by its
    slug, which is how the Hub names an owner."""
    if not team or not team.strip():
        return Config().team_id
    team = team.strip()
    if not validate_team_id(team):
        _fail(
            ValueError(
                f"--team takes a team ID here, and {team!r} isn't one. "
                "`prime teams list` shows your teams' IDs."
            )
        )
    return team


def _when(value: Optional[str]) -> str:
    """A time the platform sent, to the minute, in UTC."""
    return value[:16].replace("T", " ") if value else ""


def _idle(run: dict[str, Any]) -> None:
    """What an idle run is, until when, and the command that launches it again."""
    ended = [launch for launch in run.get("launches") or [] if launch.get("ended_at")]
    last = ended[-1] if ended else {}
    how = "finished" if last.get("ok", True) else "failed"
    until = f" until {_when(run['idle_until'])} UTC" if run.get("idle_until") else " for a while"
    console.print(
        f"[yellow]Idle[/yellow]: its process has {how}, and its machine stays up{until}. "
        "Then the run ends."
    )
    if last.get("error") and not last.get("ok"):
        console.print(f"[red]{escape(str(last['error']))}[/red]")
    # Only on reads of one run, and only its starter may: nobody else is given the command.
    if run.get("may_operate") is False:
        console.print("  The person who started it can launch it again.")
    else:
        again = shlex.join(["prime", "pipelines", "launch", run["id"]])
        console.print(f"  Launch it again: {escape(again)}")


def _coming_up(run: dict[str, Any]) -> None:
    """What a run is while a machine brought up on it fetches the run's saved files."""
    console.print(
        "[yellow]Coming up[/yellow]: a machine is fetching the run's saved files and installing "
        "its package, which takes a few minutes. Nothing of it runs until it is launched."
    )
    if run.get("may_operate") is False:
        console.print("  The person who started it can launch it then.")
    else:
        again = shlex.join(["prime", "pipelines", "launch", run["id"]])
        console.print(f"  Launch it then: {escape(again)}")


def _summary(run: dict[str, Any]) -> None:
    stopped = bool(run.get("stopped"))
    coming_up = bool(run.get("restoring")) and not stopped
    idle = bool(run.get("idle")) and not stopped
    note = " (stopped)" if stopped else " (coming up)" if coming_up else " (idle)" if idle else ""
    console.print(f"Run [bold]{run['id']}[/bold]: {run['status']}{note}")
    if run.get("pipeline_id"):
        console.print(f"Pipeline: {run['pipeline_id']}")
    if run.get("package"):
        console.print(f"Package: {escape(run['package'])}")
    console.print(f"Version: {run['version'][:12]}")
    if run.get("forked_from"):
        console.print(f"Forked from: run {escape(str(run['forked_from']))}")
    if run.get("error") and not stopped:
        console.print(f"[red]{escape(run['error'])}[/red]")
    if coming_up:
        _coming_up(run)
    elif idle:
        _idle(run)


def _run(run_id: str) -> dict[str, Any]:
    try:
        return APIClient().get(f"/pipelines/runs/{quote(run_id, safe='')}")
    except APIError as error:
        _fail(error)


# A package on the Hub: `owner/name`, or `owner/name@version` to pin a release.
_PACKAGE = re.compile(r"^[^/@\s]+/[^/@\s]+(?:@\S+)?$")
_LAUNCH_KEYS = ("config", "capabilities")


def _launch(path: Path) -> dict[str, Any]:
    """A launch file's `config` and `capabilities`: JSON if it is named `.json`, TOML otherwise."""
    try:
        # UTF-8 whatever the locale says; utf-8-sig also takes a file saved with a BOM.
        text = path.read_text(encoding="utf-8-sig")
    except OSError as error:
        _fail(ValueError(f"can't read {path}: {error.strerror or error}"))
    except ValueError as error:
        _fail(ValueError(f"{path} is not UTF-8 text: {error}"))
    try:
        data = json.loads(text) if path.suffix.lower() == ".json" else tomllib.loads(text)
    except ValueError as error:
        kind = "JSON" if path.suffix.lower() == ".json" else "TOML"
        _fail(ValueError(f"{path} is not {kind}: {error}"))
    if not isinstance(data, dict) or set(data) - set(_LAUNCH_KEYS):
        _fail(ValueError(f"{path}: a launch file has two tables, config and capabilities"))
    for key, value in data.items():
        if not isinstance(value, dict):
            _fail(ValueError(f"{path}: {key} is a table"))
    try:
        # What is sent is JSON: a TOML date or time, inf and nan have no JSON form.
        json.dumps(data, allow_nan=False)
    except (TypeError, ValueError):
        _fail(ValueError(f"{path}: write dates and times as strings, and no inf or nan"))
    return data


def _registered(run: dict[str, Any]) -> set[str]:
    """The names of the registered secrets bound to a run, which the platform looks up itself."""
    return {str(binding.get("name")) for binding in run.get("secret_bindings") or []}


def _inline_names(run: dict[str, Any]) -> list[str]:
    """The names of the secrets a run was given from its starter's environment, who chose them."""
    bound = _registered(run)
    return [str(name) for name in run.get("secret_names") or [] if str(name) not in bound]


def _secrets_of(run: dict[str, Any], doing: str) -> dict[str, str]:
    """The secrets a run was given from its starter's environment, taken again from this one by
    their names: the platform keeps the names and never the values. The registered secrets bound
    to it are left out, as the platform looks those up again itself. `doing` is what they are
    for."""
    names = _inline_names(run)
    missing = [name for name in names if name not in os.environ]
    if missing:
        _fail(
            ValueError(
                f"set {', '.join(missing)} in your environment: the run started with "
                f"{'it' if len(names) == 1 else 'them'}, and {doing} is given "
                f"{'it' if len(names) == 1 else 'them'} again"
            )
        )
    return {name: os.environ[name] for name in names}


def _start(
    body: dict[str, Any],
    agreed: bool,
    as_json: bool,
    endpoint: str = "/pipelines/runs",
    doing: str = "start the run",
    withhold_secrets: bool = False,
) -> dict[str, Any]:
    """Start the run. A team run needs its starter's agreement to run the package's code and to
    what its launch declares: the platform's refusal lists it, and this asks, once. `endpoint`
    is where the run is started, and `doing` what the question calls that. `withhold_secrets`
    leaves the secrets out of the request the platform refuses, so none is sent before the
    agreement: only for a run that is refused without it, as any other would start with none."""
    try:
        sent = {**body, "run_package": agreed}
        if withhold_secrets and not agreed:
            sent["secrets"] = {}
        return APIClient().post(endpoint, json=sent, timeout=120)
    except APIError as error:
        if "with pipeline_id" in str(error):
            _fail(APIError(f"{error} Pass one of these ids with --pipeline."))
        if agreed or "run_package" not in str(error):
            _fail(error)
        asked = error
    # To stderr with --output json, so stdout stays the run alone.
    out = get_console(stderr=True) if as_json else console
    out.print(f"[yellow]{escape(str(asked).removeprefix('HTTP 422: '))}[/yellow]")
    out.print("[dim]To agree without being asked, pass --run-package.[/dim]")
    if not confirm_or_skip(f"Agree, and {doing}?", False, err=as_json):
        out.print("Cancelled.")
        raise typer.Exit(0)
    return _start(body, True, as_json, endpoint, doing)


PUSH_JSON_HELP = json_output_help(
    ". = {reference, owner, name, version, package_id, release_id, created_package, components[]}",
    ".components[] = {kind, name?, source}",
)


@app.command("push", epilog=PUSH_JSON_HELP)
def push(
    path: Path = typer.Option(
        Path("."), "--path", "-p", help="The pipeline package's folder (default: here)."
    ),
    owner: Optional[str] = typer.Option(
        None,
        "--owner",
        "-o",
        help="Owner slug (user or team) to push to, for collaborators with write access.",
    ),
    team: Optional[str] = typer.Option(
        None,
        "--team",
        "-t",
        help="Team slug to push under, as `prime env push` takes it (default: your selected "
        "team). The other pipelines commands take a team ID.",
    ),
    visibility: Optional[str] = typer.Option(
        None,
        "--visibility",
        "-v",
        help="Visibility of a new package: PUBLIC or PRIVATE (default: private, or the team's "
        "default).",
    ),
    output: str = typer.Option("table", "--output", help="Output format: table or json"),
) -> None:
    """Publish the pipeline package in a folder to the Environments Hub as a new release.

    It uploads the package's wheel and a source archive of the folder (honoring .gitignore),
    declares it a pipeline, and prints owner/name@version, the reference a run pins. Each
    version is published once; bump it in pyproject.toml to push again.
    """
    validate_output_format(output, console)
    as_json = output == "json"
    if visibility is not None and visibility.strip().lower() not in ("public", "private"):
        _fail(ValueError("--visibility must be PUBLIC or PRIVATE"))
    # With --owner the team isn't used: the package goes under the owner.
    if not owner and team and validate_team_id(team.strip()):
        _fail(
            ValueError(
                f"--team takes a team slug here, and {team.strip()!r} is a team ID. "
                "`prime teams list` shows your teams' slugs."
            )
        )
    package_dir = path.resolve()
    try:
        with (package_dir / "pyproject.toml").open("rb") as file:
            project = tomllib.load(file).get("project", {})
    except (OSError, tomllib.TOMLDecodeError) as error:
        _fail(ValueError(f"Can't read {package_dir / 'pyproject.toml'}: {error}"))
    if not isinstance(project, dict):
        project = {}
    name, version = project.get("name"), project.get("version")
    if not name or not version:
        _fail(ValueError("pyproject.toml needs [project] name and version"))

    def step(message: str) -> None:
        if not as_json:
            console.print(f"[dim]{escape(message)}[/dim]")

    try:
        step(f"Building {name} {version}...")
        wheel = build_wheel(package_dir)
        distribution = wheel_distribution(wheel)
        check_name_matches_distribution(str(name), distribution)
        requires_dist = requires_dist_of(wheel)
        if classify_runtime_from_metadata(requires_dist) == VERIFIERS_V0:
            # The Hub takes no components from a verifiers v0 release, and a pipeline is one.
            _fail(
                ValueError(
                    f"A pipeline can't be a verifiers v0 package, and this one requires "
                    f"`{find_verifiers_requirement(requires_dist)}`. Require verifiers>=0.2.0 "
                    "in pyproject.toml."
                )
            )
        # The verifiers components it exports too, if any; the platform checks the pipeline.
        components: List[dict[str, Any]] = detect_components(package_dir, distribution).components
        components.append({"kind": "pipeline"})
        api = APIClient()
        owner_slug = resolve_owner(api, owner=owner, team=team, configured_team=api.config.team_id)
        with tempfile.TemporaryDirectory(prefix="prime-pipelines-push-") as out_dir:
            source = write_source(package_dir, Path(out_dir), distribution, str(version))
            if not as_json:
                for warning in wheel_source_mismatches(wheel, source):
                    console.print(f"[yellow]Warning:[/yellow] {escape(warning)}")
            published = publish_release(
                HubClient(api),
                owner=owner_slug,
                names=hub_names(str(name)),
                request=ReleaseRequest(
                    version=str(version),
                    source=source,
                    wheel=wheel,
                    metadata={
                        "description": project.get("description", ""),
                        "requires_dist": requires_dist,
                    },
                    components=components,
                ),
                visibility=visibility.strip().lower() if visibility else None,
                on_step=step,
            )
    except PushError as error:
        _fail(error)
    except HubAPIError as error:
        print_push_error(console, error)
        raise typer.Exit(1)
    except (APIError, OSError) as error:
        _fail(error)

    owner_name = (published.package.get("owner") or {}).get("slug") or published.owner
    release = published.release
    reference = f"{owner_name}/{published.name}@{release.get('version') or version}"
    if as_json:
        output_data_as_json(
            {
                "reference": reference,
                "owner": owner_name,
                "name": published.name,
                "version": release.get("version") or version,
                "package_id": published.package.get("id"),
                "release_id": release.get("id"),
                "created_package": published.created_package,
                "components": release.get("components", []),
            },
            console,
        )
        return
    console.print(f"[green]✓ Pushed {escape(reference)}[/green]")
    console.print(f"Run it with: {shlex.join(['prime', 'pipelines', 'run', reference])}")


@app.command("run", epilog=RUN_JSON_HELP)
def run(
    target: Optional[str] = typer.Argument(
        None,
        metavar="PACKAGE | PIPELINE",
        help="A pipeline's package on the Environments Hub, to save and run: owner/name runs its "
        "latest release, owner/name@version that one. Or a saved pipeline's id, to run its latest "
        "version. Left out with --from.",
    ),
    source: Optional[str] = typer.Option(
        None,
        "--from",
        metavar="RUN",
        help="Fork a run you can see: a new run of yours, of the same pipeline and package "
        "release, whose machine comes up with a copy of that run's saved files and nothing "
        "running, for you to launch. It works with your access, not that run's. Registered "
        "secrets bound to that run are looked up again; the others it started with are taken "
        "from your environment, by the same names. If someone else started that run, you are "
        "shown the names and asked first.",
    ),
    launch: Optional[Path] = typer.Option(
        None,
        "--launch",
        help="With a package: a TOML or JSON file with two tables. `config` is the package's own "
        "settings for this run. `capabilities` declares what the run may do besides run the "
        "package: packages (other Hub packages it installs, each owner/name@version), publish, "
        "evaluate, train, metrics, traces and spend_limit.",
    ),
    team: Optional[str] = typer.Option(
        None,
        "--team",
        "-t",
        help="With a package: Team ID to run as (defaults to the selected account context). A "
        "saved pipeline runs as its own account.",
    ),
    name: Optional[str] = typer.Option(
        None,
        "--name",
        help="With a package: the pipeline's name (default: the package's name; with "
        "--pipeline, the name it has).",
    ),
    pipeline: Optional[str] = typer.Option(
        None,
        "--pipeline",
        help="With a package: save the launch as a new version of this pipeline (default: the "
        "pipeline that has the name, or a new one).",
    ),
    spend_limit: Optional[float] = typer.Option(
        None,
        "--spend-limit",
        help="With a package: dollars past which the run starts no new training, deployment or "
        "evaluation. Sets `spend_limit` over the launch file's.",
    ),
    secret: List[str] = typer.Option(
        [],
        "--secret",
        help="A secret the package reads from its environment, taken from yours by name. Repeat "
        "for more. With --from: agree, without being asked, to give the fork this one of the "
        "secrets that run started with.",
    ),
    allow_host: List[str] = typer.Option(
        [],
        "--allow-host",
        help="A host this run's machine may reach besides the platform's, such as api.github.com. "
        "Repeat for more.",
    ),
    run_package: bool = typer.Option(
        False,
        "--run-package",
        help="On a team run: agree, without being asked, to run the package's code and to what "
        "its launch declares. The code, which any member of the team may have saved or pushed, "
        "runs on the run's machine, where it can use your key and the secrets you pass, and does "
        "what the launch declares as you.",
    ),
    output: str = typer.Option("table", "--output", "-o", help="table or json"),
) -> None:
    """Start a run: of a package, saved with its launch as a version of the pipeline that has the
    name; or of a saved pipeline, by its id. Or, with --from, fork a run from its saved files.
    A team run asks you to agree to what it may do."""
    validate_output_format(output, console)
    if source is not None:
        given = (target, launch, team, name, pipeline, spend_limit)
        if any(option is not None for option in given) or allow_host:
            _fail(
                ValueError(
                    "--from forks a run as it is: it takes no package or pipeline, and none of "
                    "--launch, --team, --name, --pipeline, --spend-limit and --allow-host. The "
                    "fork runs that run's package and launch, in its account, with its hosts and "
                    "registered secrets, and takes its other secrets from your environment by "
                    "name."
                )
            )
        _fork(source, secret, run_package, output == "json")
        return
    if target is None:
        # Raised here, not through `_fail`: what follows reads `target` as a name.
        console.print(
            "[red]Error:[/red] name a package or a saved pipeline to run, or a run to fork "
            "with --from"
        )
        raise typer.Exit(1)
    missing = [name for name in secret if name not in os.environ]
    if missing:
        _fail(ValueError(f"set {', '.join(missing)} in your environment"))
    body: dict[str, Any] = {
        "secrets": {name: os.environ[name] for name in secret},
        "network": {"allow": allow_host},
    }
    if _PACKAGE.match(target):
        declared = _launch(launch) if launch is not None else {}
        capabilities = dict(declared.get("capabilities") or {})
        if spend_limit is not None:
            if not math.isfinite(spend_limit):
                _fail(ValueError("--spend-limit is a number of dollars, not inf or nan"))
            capabilities["spend_limit"] = spend_limit
        if pipeline is not None and name is None:
            # A save names the pipeline: without this it would take the package's name.
            try:
                name = APIClient().get(f"/pipelines/{quote(pipeline, safe='')}")["name"]
            except APIError as error:
                _fail(error)
        body |= {
            "package": target,
            "config": declared.get("config") or {},
            "capabilities": capabilities,
            "name": name,
            "team_id": _team_id(team),
            "pipeline_id": pipeline,
        }
    elif not _ID.match(target):
        _fail(
            ValueError(
                f"{target} is neither a package (owner/name, or owner/name@version) nor a "
                "saved pipeline's id"
            )
        )
    elif any(option is not None for option in (launch, name, pipeline, spend_limit)):
        _fail(
            ValueError(
                "--launch, --name, --pipeline and --spend-limit go with a package; a saved "
                "pipeline runs the launch it was saved with"
            )
        )
    else:
        # The pipeline's latest version runs, as the pipeline's own account.
        body["pipeline_id"] = target
    started = _start(body, run_package, output == "json")
    if output == "json":
        output_data_as_json(started, console)
        return
    _summary(started)
    console.print(f"Follow it with: prime pipelines get {started['id']}")


def _can_ask() -> bool:
    """Whether someone is there to answer, not a pipe or a file."""
    return sys.stdin.isatty()


def _agree_to_secrets(run: dict[str, Any], agreed: List[str], as_json: bool) -> None:
    """Show the names of the secrets a fork of `run` takes from this environment, and ask about
    those not in `agreed` when someone else started the run: they chose the names, and the
    package's code reads the values. Nothing is sent before the answer. Only a person at a
    terminal is asked: a script names each secret, as a piped "y" agrees to names nobody read."""
    names = _inline_names(run)
    if unknown := [name for name in agreed if name not in names]:
        _fail(
            ValueError(
                f"--secret {', '.join(unknown)}: a fork takes from your environment only the "
                f"secrets the run started with ({', '.join(names) or 'none'})"
            )
        )
    if not names:
        return
    # To stderr with --output json, so stdout stays the run alone.
    out = get_console(stderr=True) if as_json else console
    out.print(f"The fork takes from your environment: {escape(', '.join(names))}")
    asked = [name for name in names if name not in agreed]
    # Only a run the platform says is yours: its names are the ones you gave it.
    if run.get("may_operate") is True or not asked:
        return
    out.print(
        "[yellow]Someone else started this run and chose these names. The package's code can "
        "read their values.[/yellow]"
    )
    if not _can_ask():
        missing = " ".join(f"--secret {shlex.quote(name)}" for name in asked)
        out.print(
            "[red]Error:[/red] there is no terminal to ask on, so nothing was sent. To give the "
            f"fork these secrets, add {escape(missing)}"
        )
        raise typer.Exit(1)
    options = " ".join(f"--secret {shlex.quote(name)}" for name in names)
    out.print(f"[dim]To agree without being asked, pass {escape(options)}.[/dim]")
    if not confirm_or_skip(f"Give the fork your {', '.join(asked)}?", False, err=as_json):
        out.print("Cancelled.")
        raise typer.Exit(0)


def _is_teams(run: dict[str, Any]) -> bool:
    """Whether the run is a team's: so, too, when the platform doesn't say."""
    try:
        found = APIClient().get(f"/pipelines/{quote(str(run['pipeline_id']), safe='')}")
    except APIError as error:
        _fail(error)
    return found.get("team_id", "unknown") is not None


def _fork(run_id: str, agreed_secrets: List[str], agreed: bool, as_json: bool) -> None:
    """Fork the run, with the secrets it was given inline taken from this environment by name,
    and say what came of it."""
    source = _run(run_id)
    secrets = _secrets_of(source, "a fork")
    _agree_to_secrets(source, agreed_secrets, as_json)
    forked = _start(
        {"secrets": secrets},
        agreed,
        as_json,
        f"/pipelines/runs/{quote(run_id, safe='')}/fork",
        "fork the run",
        withhold_secrets=bool(secrets) and not agreed and _is_teams(source),
    )
    if as_json:
        output_data_as_json(forked, console)
        return
    _summary(forked)
    console.print(f"Follow it with: prime pipelines get {forked['id']}")


def _status(found: dict[str, Any]) -> str:
    if found.get("stopped"):
        return "STOPPED"
    # Its status is RUNNING, and nothing of it runs: a machine brought up on it is fetching its
    # files, or its process has ended and its machine is up.
    if found.get("restoring"):
        return "COMING UP"
    return "IDLE" if found.get("idle") else str(found["status"])


def _page(page: int, num: int, total: int, shown: int, what: str) -> None:
    """The line under a list: where the next page is, or how many there are."""
    if page * num < total:
        console.print(f"[dim]{shown} of {total} {what}. Use --page {page + 1} to see more.[/dim]")
    else:
        console.print(f"[dim]Total: {total} {what}[/dim]")


def _listing(endpoint: str, params: dict[str, Any], num: int, page: int) -> dict[str, Any]:
    if not 1 <= num <= MAX_PER_PAGE or page < 1:
        _fail(ValueError(f"--num must be from 1 to {MAX_PER_PAGE}, and --page at least 1"))
    wanted = {**params, "page": page, "per_page": num}
    try:
        return APIClient().get(endpoint, params={k: v for k, v in wanted.items() if v})
    except APIError as error:
        _fail(error)


@app.command("list", epilog=LIST_JSON_HELP)
def list_pipelines(
    team: Optional[str] = typer.Option(
        None, "--team", "-t", help="Team ID (defaults to the selected account context)"
    ),
    num: int = typer.Option(20, "--num", "-n", help=f"Items per page (at most {MAX_PER_PAGE})"),
    page: int = typer.Option(1, "--page", "-p", help="Page number"),
    output: str = typer.Option("table", "--output", "-o", help="table or json"),
) -> None:
    """Your pipelines, last saved first, each with its latest run."""
    validate_output_format(output, console)
    found = _listing("/pipelines", {"team_id": _team_id(team)}, num, page)
    if output == "json":
        output_data_as_json(found, console)
        return
    if not found["pipelines"]:
        console.print("No more pipelines." if page > 1 else "No pipelines yet.")
        return
    table = Table("id", "name", "package", "runs", "latest run", "status", "saved")
    for row in found["pipelines"]:
        latest = row.get("latest_run") or {}
        table.add_row(
            escape(row["id"]),
            escape(row["name"]),
            escape(row.get("package") or ""),
            str(row["runs"]),
            escape(latest.get("id", "")),
            _status(latest) if latest else "",
            _when(row["updated_at"]),
        )
    console.print(table)
    _page(page, num, found["total"], len(found["pipelines"]), "pipelines")


@app.command("runs", epilog=RUNS_JSON_HELP)
def list_runs(
    pipeline: Optional[str] = typer.Argument(
        None, help="Only this pipeline's runs (default: the runs of all your pipelines)."
    ),
    team: Optional[str] = typer.Option(
        None,
        "--team",
        "-t",
        help="Without a pipeline: Team ID (defaults to the selected account context).",
    ),
    num: int = typer.Option(20, "--num", "-n", help=f"Items per page (at most {MAX_PER_PAGE})"),
    page: int = typer.Option(1, "--page", "-p", help="Page number"),
    output: str = typer.Option("table", "--output", "-o", help="table or json"),
) -> None:
    """Runs, newest first: of one pipeline, or of all your pipelines."""
    validate_output_format(output, console)
    # A pipeline has its own account, so no team goes with it.
    where = {"pipeline_id": pipeline} if pipeline else {"team_id": _team_id(team)}
    found = _listing("/pipelines/runs", where, num, page)
    if output == "json":
        output_data_as_json(found, console)
        return
    if not found["runs"]:
        console.print("No more runs." if page > 1 else "No runs yet.")
        return
    table = Table("id", "pipeline", "package", "status", "version", "started", "outputs")
    for row in found["runs"]:
        table.add_row(
            escape(row["id"]),
            escape(row["pipeline_id"]),
            escape(row.get("package") or ""),
            _status(row),
            escape(row["version"][:12]),
            _when(row.get("started_at") or row["created_at"]),
            str(len(row.get("outputs") or [])),
        )
    console.print(table)
    _page(page, num, found["total"], len(found["runs"]), "runs")


# A job's statuses, in the order it goes through them; any other follows, by name.
_STATUSES = ("ready", "waiting", "held", "terminal")
# As the run's page names them.
_STATUS_LABELS = {"terminal": "done"}


def _waiting(run_id: str, held: dict[str, Any]) -> None:
    """A job the run holds for a person, and the command that answers it."""
    console.print(
        f"[yellow]Waiting on you[/yellow] at [bold]{escape(held['stage'])}[/bold] "
        f"(job {escape(held['job'])}): {escape(held.get('reason') or 'no reason given')}"
    )
    # Quoted for a shell: the command is there to be copied, and the names in it are the run's.
    where = shlex.join([run_id, "--job", held["job"]])
    console.print(f"  Answer: prime pipelines reply {escape(where)} --patch JSON")


def _launched(launch: dict[str, Any]) -> str:
    """One launch of the run, in a line: who started it and how it went."""
    if launch.get("from_machine"):
        changed = ", ".join(str(name) for name in launch.get("settings") or [])
        by = "from its machine" + (f", with {changed}" if changed else "")
    else:
        by = "by its starter" if launch.get("started_at") else "with the run"
    if not launch.get("ended_at"):
        went = "running"
    else:
        went = ("succeeded" if launch.get("ok") else "failed") + f" {_when(launch['ended_at'])}"
    ran = f", version {escape(str(launch['version']))}" if launch.get("version") else ""
    return f"Launch {launch['n']} ({escape(by)}{ran}): {went}"


def _span(seconds: float) -> str:
    """A length of time in words: `2h 5m`, `9m 12s`, `40s`."""
    hours, rest = divmod(int(seconds), 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}h {minutes}m"
    return f"{minutes}m {secs}s" if minutes else f"{secs}s"


def _machines(run: dict[str, Any]) -> None:
    """Each time a machine was up for the run, and how long its machines may still be up."""
    machines = [m for m in run.get("machines") or [] if isinstance(m, dict)]
    for count, machine in enumerate(machines, 1):
        up = f"up {_when(machine.get('up_at'))}"
        down = f", down {_when(machine['down_at'])}" if machine.get("down_at") else ", up still"
        took = _span(machine.get("seconds") or 0)
        cost = f"${machine.get('cost') or 0:,.2f}"
        console.print(f"Machine {count}: {up}{down} ({took}, {cost} at list price, not billed)")
    limit = run.get("machine_seconds_limit")
    if machines and limit is not None:
        used = sum(machine.get("seconds") or 0 for machine in machines)
        left = max(0, limit - used)
        console.print(
            f"Machine time: {_span(used)} of {_span(limit)}"
            + ("" if left else "; none is brought up on it again")
        )


@app.command("get", epilog=GET_JSON_HELP)
def get(
    run_id: str = typer.Argument(..., help="The run's id."),
    output: str = typer.Option("table", "--output", "-o", help="table or json"),
) -> None:
    """A run: its status, each stage's job counts, what waits on you and how to answer, what it
    started and spent, its machines and its outputs. An idle run says until when its machine
    stays up, and how to launch it again or take the machine down."""
    validate_output_format(output, console)
    found = _run(run_id)
    if output == "json":
        output_data_as_json(found, console)
        return
    _summary(found)
    state = found.get("state") or {}
    if stages := state.get("stages"):
        seen = {status for counts in stages.values() for status in counts}
        statuses = [s for s in _STATUSES if s in seen] + sorted(seen - set(_STATUSES))
        table = Table("stage", *(_STATUS_LABELS.get(status, status) for status in statuses))
        for stage, counts in stages.items():
            table.add_row(escape(stage), *(str(counts.get(status, 0)) for status in statuses))
        console.print(table)
    if names := [str(name) for name in found.get("secret_names") or []]:
        bound = _registered(found)
        listed = ", ".join(f"{name} (registered)" if name in bound else name for name in names)
        console.print(f"Secrets: {escape(listed)}")
    for launch in found.get("launches") or []:
        console.print(_launched(launch))
    _machines(found)
    for control in state.get("skipped_controls") or []:
        console.print(
            f"[red]Not applied[/red] (control {control['seq']}): {escape(control['error'])}"
        )
    for failure in state.get("failures") or []:
        why = " ".join(str(part) for part in (failure.get("error"), failure.get("reason")) if part)
        console.print(
            f"[red]Failed[/red] at [bold]{escape(failure['stage'])}[/bold] "
            f"(job {escape(failure['job'])}): {escape(why)}"
        )
    for held in state.get("waiting_on_people") or []:
        _waiting(run_id, held)
    for started, key in (("Evaluation", "evaluation_id"), ("Training", "training_id")):
        for row in found.get(f"{started.lower()}s") or []:
            of = " with ".join(str(row[k]) for k in ("taskset", "model") if row.get(k))
            console.print(
                f"{started} {escape(row[key])} ({escape(row['node'])})"
                + (f": {escape(of)}" if of else "")
            )
    for row in found.get("deployments") or []:
        console.print(f"Deployment {escape(row['deployment_id'])} ({escape(row['node'])})")
    if (limit := found.get("spend_limit")) is not None:
        spent = found.get("spent")
        console.print(
            f"Spend limit: ${limit:,.2f}" + (f", ${spent:,.2f} spent" if spent is not None else "")
        )
    for out in found.get("outputs") or []:
        console.print(f"Output: {escape(out['node'] + '/' + out['name'])} ({out['bytes']} bytes)")


def _board(run_id: str, output: str, method: Optional[str] = None, args: str = "[]") -> None:
    """Pass the board's JSON through unchanged, including its result envelope."""
    try:
        if output not in ("json", "pretty"):
            raise ValueError("--output must be json or pretty")
        if not _ID.fullmatch(run_id):
            raise ValueError("Expected a run ID")
        path = f"/pipelines/runs/{run_id}/board"
        if method is None:
            response = APIClient().get(f"{path}/calls")
        else:
            values = json.loads(sys.stdin.buffer.read() if args == "-" else args)
            if not isinstance(values, list):
                raise ValueError("--args must be a JSON array of positional arguments")
            body = {"method": method, "args": values}
            json.dumps(body, allow_nan=False)
            response = APIClient().post(f"{path}/call", json=body, timeout=150)
    except (APIError, ValueError) as error:
        typer.echo(
            json.dumps({"error": str(error), "status": getattr(error, "status_code", None)}),
            err=True,
        )
        raise typer.Exit(1) from None
    typer.echo(json.dumps(response, indent=2 if output == "pretty" else None))


@app.command("calls")
def calls(
    run_id: str,
    output: str = typer.Option("json", "--output", "-o", help="json or pretty"),
) -> None:
    """List the methods this key can call on this run, with their access classes.

    Use 'describe RUN_ID METHOD' for positional argument schemas and 'call RUN_ID
    pipeline' for the stage graph and job data schemas.
    """
    _board(run_id, output)


@app.command("describe")
def describe(
    run_id: str,
    method: str,
    output: str = typer.Option("json", "--output", "-o", help="json or pretty"),
) -> None:
    """Show METHOD's description and ordered argument schemas, as this run defines them.

    Requires a live run with 'describe' listed by 'prime pipelines calls'.
    """
    _board(run_id, output, "describe", json.dumps([method]))


@app.command("call")
def call(
    run_id: str,
    method: str,
    args: str = typer.Option(
        "[]", "--args", help="Positional JSON array, or - to read it from stdin."
    ),
    output: str = typer.Option("json", "--output", "-o", help="json or pretty"),
) -> None:
    """Invoke a method listed by 'prime pipelines calls RUN_ID'.

    Example: prime pipelines call RUN_ID jobs --args '[{"status":"held"}]'.
    Read 'job' before steering and pass its revision as the expected revision.
    """
    _board(run_id, output, method, args)


def _control(run_id: str, control: dict[str, Any]) -> int:
    """Queue a control for the run; its seq."""
    try:
        queued = APIClient().post(
            f"/pipelines/runs/{quote(run_id, safe='')}/control", json={"control": control}
        )
    except APIError as error:
        _fail(error)
    return int(queued["seq"])


def _held(run_id: str, waiting: list[dict[str, Any]], job: Optional[str]) -> dict[str, Any]:
    """The one job waiting on a person; `job` names it when several wait."""
    matches = [held for held in waiting if job is None or held["job"] == job]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        _fail(ValueError(f"nothing waiting matches; see prime pipelines get {run_id}"))
    # Quoted for a shell, as the Answer line is: the names are the run's.
    listed = ", ".join(shlex.join(["--job", held["job"]]) for held in matches)
    _fail(ValueError(f"{len(matches)} jobs wait on you; name one with {listed}"))


@app.command("reply")
def reply(
    run_id: str = typer.Argument(..., help="The run's id."),
    job: Optional[str] = typer.Option(
        None, "--job", help="The job to answer (needed when several wait on you)."
    ),
    patch: str = typer.Option(
        ...,
        "--patch",
        help="The answer: a JSON object merged over the job's data before its stage runs again, "
        "such as '{\"approved\": true}'. What it holds is up to the pipeline's package.",
    ),
) -> None:
    """Answer a job the run holds for a person, as the run's page does. `prime pipelines get`
    lists them, each with the command that answers it."""
    try:
        answer = json.loads(patch)
    except ValueError as error:
        _fail(ValueError(f"--patch is not JSON: {error}"))
    if not isinstance(answer, dict):
        _fail(ValueError("--patch is a JSON object, such as '{\"approved\": true}'"))
    try:
        # Python reads NaN, Infinity and 1e999; none of them can be sent as JSON.
        json.dumps(answer, allow_nan=False)
    except ValueError:
        _fail(ValueError("--patch is not JSON: it holds NaN or a number out of range"))
    waiting = (_run(run_id).get("state") or {}).get("waiting_on_people") or []
    held = _held(run_id, waiting, job)
    seq = _control(run_id, {"type": "answer", "job": held["job"], "patch": answer})
    console.print(
        f"Sent (control {seq}). The run picks it up in a few seconds; "
        f"if it can't, prime pipelines get {escape(shlex.quote(run_id))} says why."
    )


# A run's statuses while it has a machine.
_LIVE = ("QUEUED", "RUNNING")
# How often a run is read while its machine comes up, and for how long.
_UP_POLL_SECONDS = 5.0
_UP_WAIT_SECONDS = 30 * 60.0


def _wait_for_machine(run_id: str) -> None:
    """Until the machine brought up on the run has the run's saved files, when the run can be
    launched. Fails when the run ends again first, or when that takes too long."""
    get = shlex.join(["prime", "pipelines", "get", run_id])
    console.print(
        "Waiting for its machine to have the run's saved files, which takes a few minutes. "
        "Ctrl-C leaves it coming up."
    )
    deadline = time.monotonic() + _UP_WAIT_SECONDS
    while True:
        found = _run(run_id)
        if found.get("status") not in _LIVE:
            why = f": {found['error']}" if found.get("error") else ""
            _fail(APIError(f"its machine didn't come up, and the run has ended again{why}"))
        # Stopped meanwhile, by anyone who sees the run: it is going down, and takes no launch.
        if found.get("stopping") or found.get("stopped"):
            _fail(APIError("the run was stopped while its machine came up: nothing is launched"))
        if not found.get("restoring"):
            return
        if time.monotonic() >= deadline:
            _fail(APIError(f"its machine is still coming up; {get} shows when it is idle"))
        time.sleep(_UP_POLL_SECONDS)


@app.command("launch")
def launch_again(
    run_id: str = typer.Argument(..., help="The run's id."),
    hold: bool = typer.Option(
        False,
        "--hold",
        help="For a run that has ended: bring its machine up and start nothing. It waits with "
        "the run's files, for you to change its code or to start it later with this command, "
        "and goes down by itself if you don't.",
    ),
) -> None:
    """Start a run again, on its own files, as the run's page does. An idle run (its process has
    ended, its machine is still up) starts at once. A run that has ended gets a machine first,
    which fetches the run's saved files and its package's code: that takes a few minutes.
    Registered secrets bound to the run are looked up again; the others it started with are taken
    from your environment, by the same names. Only the person who started the run can."""
    found = _run(run_id)
    again = shlex.join(["prime", "pipelines", "launch", run_id])
    get = shlex.join(["prime", "pipelines", "get", run_id])
    coming_up = bool(found.get("restoring"))
    if found.get("status") not in _LIVE:
        # The platform would refuse, but only after it was sent this environment's secrets by
        # the names someone else chose.
        if found.get("may_operate") is False:
            _fail(
                ValueError(
                    "only the person who started this run can launch it again; to run a copy of "
                    f"it as yourself: {shlex.join(['prime', 'pipelines', 'run', '--from', run_id])}"
                )
            )
        if found.get("may_operate") is not True and (names := _inline_names(found)):
            _fail(
                ValueError(
                    "the platform didn't say whether you started this run, so your "
                    f"{', '.join(names)} can't be sent to it. Nothing was sent"
                )
            )
        secrets = _secrets_of(found, "its machine")
        try:
            APIClient().post(
                f"/pipelines/runs/{quote(run_id, safe='')}/up",
                json={"secrets": secrets},
                timeout=120,
            )
        except APIError as error:
            _fail(error)
        console.print(f"Run [bold]{run_id}[/bold] had ended: a machine is coming up on it.")
        coming_up = True
    elif hold:
        console.print(f"Run [bold]{run_id}[/bold] has a machine already: nothing to bring up.")
        return
    if coming_up and hold:
        console.print(
            "It waits there with nothing running, once it has the run's saved files. "
            f"Start it with: {escape(again)}"
        )
        return
    if coming_up:
        _wait_for_machine(run_id)
    seq = _control(run_id, {"type": "launch"})
    console.print(
        f"Sent (control {seq}). The run starts again in a few seconds; {escape(get)} shows it."
    )


# What a download of everything a run saved is named: a file's name, never a path.
_SNAPSHOT_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,200}\.tar\.gz$")


def _megabytes(size: float) -> str:
    return f"{size / (1024 * 1024):,.1f} MB" if size >= 1024 * 1024 else f"{int(size):,} bytes"


def _snapshot(run_id: str, directory: Path) -> None:
    """Download everything the run saved, as one .tar.gz in `directory`, under the name the
    platform gives it."""
    try:
        found = APIClient().get(f"/pipelines/runs/{quote(run_id, safe='')}/snapshot")
    except APIError as error:
        _fail(error)
    url, filename = str(found.get("url") or ""), str(found.get("filename") or "")
    if not url.startswith("https://") or not _SNAPSHOT_NAME.match(filename):
        _fail(APIError("the platform gave no download this command can save"))
    expected = found.get("bytes")
    target = directory / filename
    partial: Optional[Path] = None
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        # The link is to storage and signed for a minute: it is fetched as it is, with none
        # of this command's own credentials.
        timeout = httpx.Timeout(600.0, connect=10.0)
        with httpx.stream("GET", url, timeout=timeout, follow_redirects=False) as response:
            response.raise_for_status()
            # The whole file or nothing: never part of it (206), nor an answer with no file.
            if response.status_code != 200:
                _fail(APIError(f"downloading the run's files: HTTP {response.status_code}"))
            handle, name = tempfile.mkstemp(dir=target.parent, prefix=".part-")
            partial = Path(name)
            received = 0
            with os.fdopen(handle, "wb") as file:
                for chunk in response.iter_bytes():
                    file.write(chunk)
                    received += len(chunk)
        # Only a complete download replaces what was there: one that ended short of the size
        # the platform gave is an archive that doesn't unpack.
        if isinstance(expected, int) and received != expected:
            _fail(
                APIError(
                    f"downloading the run's files: got {received:,} of {expected:,} bytes; "
                    "try again"
                )
            )
        partial.replace(target)
        partial = None
    except httpx.HTTPStatusError as error:
        # Never the link itself: whoever reads it could fetch the files while it lasts.
        _fail(APIError(f"downloading the run's files: HTTP {error.response.status_code}"))
    except httpx.HTTPError as error:
        _fail(APIError(f"downloading the run's files: {type(error).__name__}"))
    except OSError as error:
        _fail(APIError(f"saving {target}: {error.strerror or error}"))
    finally:
        # Also on Ctrl-C, which is no Exception: a partial file is never left behind.
        if partial is not None:
            partial.unlink(missing_ok=True)
    saved = f", saved {_when(str(found['saved_at']))} UTC" if found.get("saved_at") else ""
    console.print(f"Saved {escape(str(target))} ({_megabytes(target.stat().st_size)}{saved})")
    console.print(f"Unpack it with: {escape(shlex.join(['tar', '-xzf', str(target)]))}")


# Characters and device names Windows can't use in a file name.
_WINDOWS_RESERVED_CHARACTERS = re.compile(r'[<>"|?*\x00-\x1f]')
_WINDOWS_DEVICES = re.compile(r"^(con|prn|aux|nul|com[0-9¹²³]|lpt[0-9¹²³])(\..*)?$", re.IGNORECASE)


def _not_a_windows_name(part: str) -> bool:
    # Windows drops a name's trailing dots and spaces, so `report.` would be saved as
    # `report`, over another output of that name.
    return bool(
        part != part.rstrip(". ")
        or _WINDOWS_RESERVED_CHARACTERS.search(part)
        or _WINDOWS_DEVICES.match(part)
    )


@app.command("outputs")
def outputs(
    run_id: str = typer.Argument(..., help="The run's id."),
    directory: Path = typer.Option(Path("."), "--dir", "-d", help="Where to save them."),
    everything: bool = typer.Option(
        False,
        "--all",
        help="Download everything the run saved instead, as one .tar.gz: its state, history, "
        "traces and artifacts, and under code/ its copy of the package's code, with the commits "
        "made on its machine. It is saved when a launch ends, on a stop, and while the machine "
        "idles.",
    ),
) -> None:
    """Download the files a run wrote to its outputs, each into the folder it was written to.
    With --all, everything the run saved, as one archive."""
    if everything:
        _snapshot(run_id, directory)
        return
    client = APIClient()
    listed = _run(run_id).get("outputs") or []
    if not listed:
        console.print("This run has no outputs yet.")
        return
    try:
        base = directory.resolve()
    except (OSError, RuntimeError) as error:
        # A symlink loop in the path is a RuntimeError before Python 3.13.
        _fail(APIError(f"can't save to {directory}: {error}"))
    # The files saved so far, as the filesystem knows them.
    saved: set[tuple[int, int]] = set()
    for out in listed:
        parts = (str(out["node"]), str(out["name"]))
        # Nothing but dots and spaces is `.` or `..` to Windows, which drops trailing ones.
        if any(
            not part.rstrip(". ")
            or "/" in part
            or "\\" in part
            or ":" in part
            or (os.name == "nt" and _not_a_windows_name(part))
            for part in parts
        ):
            _fail(APIError(f"refusing an output named {out['node']}/{out['name']}"))
        target = directory / parts[0] / parts[1]
        partial: Optional[Path] = None
        url = (
            f"{client.base_url}/api/v1/pipelines/runs/{quote(run_id, safe='')}"
            f"/outputs/{quote(str(out['node']), safe='')}/{quote(str(out['name']), safe='')}"
        )
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            # A node's folder that is a symlink (an existing `.ssh` linked elsewhere, say)
            # would take the file out of the directory.
            if not target.parent.resolve().is_relative_to(base):
                _fail(APIError(f"refusing {target.parent}: it leads out of {directory}"))
            timeout = httpx.Timeout(300.0, connect=10.0)
            with client.client.stream("GET", url, timeout=timeout) as response:
                response.raise_for_status()
                # A new file with a random name (O_EXCL), so nothing already there is followed. The
                # name is short and its own: one built on the output's would pass the filesystem's
                # limit for a name near it.
                handle, name = tempfile.mkstemp(dir=target.parent, prefix=".part-")
                partial = Path(name)
                with os.fdopen(handle, "wb") as file:
                    for chunk in response.iter_bytes():
                        file.write(chunk)
            # Two outputs can be one file to the filesystem (`a.md` and `A.md` where case
            # doesn't count), and the second would replace the first.
            there = os.stat(target) if target.exists() else None
            if there is not None and (there.st_dev, there.st_ino) in saved:
                _fail(
                    APIError(
                        f"refusing {out['node']}/{out['name']}: here it is the same file as "
                        "another output of this run, which it would replace"
                    )
                )
            # Only a complete download replaces what was there.
            partial.replace(target)
            partial = None
            now = os.stat(target)
            saved.add((now.st_dev, now.st_ino))
        except (httpx.HTTPError, OSError) as error:
            _fail(APIError(f"downloading {out['name']}: {error}"))
        finally:
            # Also on Ctrl-C, which is no Exception: a partial file is never left behind.
            if partial is not None:
                partial.unlink(missing_ok=True)
        console.print(f"Saved {escape(str(target))}")


@app.command("stop")
def stop(
    run_id: str = typer.Argument(..., help="The run's id."),
    drain: bool = typer.Option(
        False,
        "--drain",
        help="Let running work finish: the run starts nothing new, then ends.",
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip the confirmation."),
) -> None:
    """Stop a run. What's running gets a short grace period, the run's files are saved, then its
    runner and every sandbox it started end. Evaluations and training it started end at once.
    With --drain, the run ends once what's running has finished. An idle run has nothing running
    and ends at once."""
    question = (
        f"Wind down run {run_id}? It starts no new work and ends once what's running finishes."
        if drain
        else f"Stop run {run_id}? What's running gets a short grace period and the run's files "
        "are saved, then its runner and every sandbox it started end."
    )
    if not confirm_or_skip(question, yes):
        console.print("Cancelled.")
        raise typer.Exit(0)
    if drain:
        seq = _control(run_id, {"type": "drain"})
        console.print(f"Sent (control {seq}). The run ends once what's running finishes.")
        return
    try:
        stopped = APIClient().post(f"/pipelines/runs/{quote(run_id, safe='')}/stop")
    except APIError as error:
        _fail(error)
    _summary(stopped)


_LIVE_RUN = re.compile(r"Run (\S+) of this pipeline is still running")


@app.command("delete")
def delete(
    pipeline: str = typer.Argument(..., help="The pipeline's id."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip the confirmation."),
) -> None:
    """Delete a pipeline with its versions, its runs and their outputs. Stop its live runs
    first."""
    client = APIClient()
    path = f"/pipelines/{quote(pipeline, safe='')}"
    try:
        found = client.get(path)
    except APIError as error:
        _fail(error)
    runs = found["runs"]
    goes = (
        "It has no runs."
        if not runs
        else "Its 1 run and that run's outputs are deleted with it."
        if runs == 1
        else f"Its {runs} runs and their outputs are deleted with it."
    )
    question = f'Delete pipeline "{found["name"]}" ({found["id"]})? {goes} This can\'t be undone.'
    if not confirm_or_skip(question, yes):
        console.print("Cancelled.")
        raise typer.Exit(0)
    try:
        # Longer than a read: every output file is deleted before the pipeline is.
        gone = client.request("DELETE", path, timeout=120)
    except APIError as error:
        if live := _LIVE_RUN.search(str(error)):
            stop = shlex.join(["prime", "pipelines", "stop", live.group(1)])
            _fail(APIError(f"{error} Stop it with: {stop}"))
        _fail(error)
    console.print(
        f"Deleted pipeline [bold]{escape(gone['name'])}[/bold] ({escape(gone['id'])}) "
        f"with {gone['runs']} run{'' if gone['runs'] == 1 else 's'}."
    )
