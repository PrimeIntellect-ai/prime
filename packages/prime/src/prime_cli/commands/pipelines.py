"""`prime pipelines`: full lifecycle CLI for hosted pipelines (push, 1-step up/run,
live inspect/steer/pools/set/drain/relaunch, code diff/pull/publish, fork/restore/outputs)."""

import json
import math
import os
import re
import shlex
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
from ..utils.pipelines_helpers import (
    bump_patch_version,
    bump_post_version,
    bump_rc_version,
    checkout_git_branch,
    dev_version,
    diff_directories,
    extract_subfolder_from_tar,
    git_diff_from_checkout,
    is_git_dirty,
    is_local_path_target,
    parse_board_args,
    parse_pool_overrides,
    parse_relaunch_settings,
    stage_with_version,
    sync_code_directory,
    update_pyproject_version,
)
from ..utils.prompt import confirm_or_skip
from .config import validate_team_id

app = PlainTyper(
    help="Run a pipeline (a package on the Environments Hub) on the platform, steer it live, "
    "round-trip mutated code, and fetch what it made.",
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
RUN_JSON_HELP = json_output_help(
    f". = {{{_RUN_FIELDS}, pushed?}}",
    ".pushed = {reference, owner, name, version, package_id, release_id, created_package, "
    "ephemeral_dev} — present when launched directly from a local folder",
)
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
    ".state.jobs = {<status>: number} — how many jobs are ready, waiting, held or terminal (done)",
    ".state.stages.<stage> = {<status>: number}",
    ".state.waiting_on_people[] = {job, stage, reason, by?} — what waits on you",
    ".state.failures[] = {job, stage, reason, error?} — jobs an error holds",
    ".state.skipped_controls[] = {seq, error} — replies the run couldn't apply",
    ".state.graph = the pipeline's stages and how they connect, as its package declares them",
)
PUSH_JSON_HELP = json_output_help(
    ". = {reference, owner, name, version, package_id, release_id, created_package, "
    "components[], ephemeral_dev?}",
    ".components[] = {kind, name?, source}",
)
REPLY_JSON_HELP = json_output_help(
    ". = {run_id, job, seq, control}",
)
LAUNCH_JSON_HELP = json_output_help(
    ". = {run_id, action, seq?, restoring, hold?}",
)
STOP_JSON_HELP = json_output_help(
    f". = {{{_RUN_FIELDS}}} (stop) or {{run_id, seq, control}} (--drain)",
)
DELETE_JSON_HELP = json_output_help(
    ". = {id, name, runs}",
)
OUTPUTS_JSON_HELP = json_output_help(
    ". = {run_id, files[{node, name, bytes, path}]} or "
    "{run_id, filename, bytes, saved_at?, path} (--all)",
)
INSPECT_JSON_HELP = json_output_help(
    ". = {run_id, method, result} or {run_id, calls{<method>: class}} (--calls)",
)
CALL_JSON_HELP = json_output_help(
    ". = {run_id, method, result}",
)
STEER_JSON_HELP = json_output_help(
    ". = {run_id, method, result}",
)
APPLY_JSON_HELP = json_output_help(
    ". = {run_id, job, method, result}",
)
POOLS_JSON_HELP = json_output_help(
    ". = {run_id, method, result, overrides?}",
)
RELAUNCH_JSON_HELP = json_output_help(
    ". = {run_id, seq, control, settings{<flow.key>: value}, status?}",
)
DRAIN_JSON_HELP = json_output_help(
    ". = {run_id, seq, control}",
)
DIFF_JSON_HELP = json_output_help(
    ". = {run_id, source, diff, added[], modified[], removed[], commits[]?}",
)
PULL_JSON_HELP = json_output_help(
    ". = {run_id, dir, added[], modified[], removed[], branch?, patch?}",
)
PUBLISH_JSON_HELP = json_output_help(
    ". = {run_id, reference, owner, name, previous_version, version, package_id, "
    "release_id, created_package, components[]}",
)
RESTORE_JSON_HELP = json_output_help(
    f". = {{{_RUN_FIELDS}, seq?}}",
)
SNAPSHOT_JSON_HELP = json_output_help(
    ". = {run_id, filename, bytes, saved_at?, expires_in?, path?, url?}",
)
TRACES_JSON_HELP = json_output_help(
    ". = {run_id, method, result} or {run_id, dir, files[]} (--dir)",
)


def _fail(error: Exception) -> NoReturn:
    console.print(f"[red]Error:[/red] {escape(str(error))}")
    raise typer.Exit(1)


def _team_id(team: Optional[str]) -> Optional[str]:
    """The team a command acts for: `--team`, else the selected account context. `--team` is a
    team's ID, as on the other commands that act for a team; only `push`/`publish` name a team
    by its slug, which is how the Hub names an owner."""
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


def _secrets_of(
    run: dict[str, Any], doing: str, *, skip_names: Optional[set[str]] = None
) -> dict[str, str]:
    """The secrets a run started with, taken again from this environment by their names: the
    platform keeps the names and never the values. `doing` is what they are for."""
    skipped = skip_names or set()
    names = [str(name) for name in run.get("secret_names") or [] if str(name) not in skipped]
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


def _apply_launch_options(
    body: dict[str, Any],
    *,
    start_idle: bool = False,
    vm_tier: Optional[str] = None,
    ram: Optional[int] = None,
    secret_refs: Optional[List[str]] = None,
    volumes: Optional[List[str]] = None,
) -> dict[str, Any]:
    """Attach optional forward-compatible launch fields only when explicitly requested."""
    if start_idle:
        body["start_idle"] = True
    if vm_tier is not None:
        cleaned = vm_tier.strip()
        if not cleaned:
            _fail(ValueError("--vm-tier cannot be empty"))
        body["vm_tier"] = cleaned
    if ram is not None:
        if ram <= 0:
            _fail(ValueError("--ram must be a positive number of GiB"))
        body["ram_gb"] = ram
    if secret_refs:
        body["secret_refs"] = list(secret_refs)
    if volumes:
        body["volumes"] = list(volumes)
    return body


def _start(
    body: dict[str, Any],
    agreed: bool,
    as_json: bool,
    endpoint: str = "/pipelines/runs",
    doing: str = "start the run",
) -> dict[str, Any]:
    """Start the run. A team run needs its starter's agreement to run the package's code and to
    what its launch declares: the platform's refusal lists it, and this asks, once. `endpoint`
    is where the run is started, and `doing` what the question calls that."""
    try:
        sent = {**body, "run_package": agreed}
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


def _read_project_meta(package_dir: Path) -> tuple[str, str, dict[str, Any]]:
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
    return str(name), str(version), project


def _publish_dir_once(
    build_dir: Path,
    *,
    name: str,
    version: str,
    description: str,
    owner: Optional[str],
    team_slug: Optional[str],
    configured_team: Optional[str],
    visibility: Optional[str],
    as_json: bool,
) -> dict[str, Any]:
    """Build wheel + source archive from `build_dir` and publish to Hub."""

    def step(message: str) -> None:
        if not as_json:
            console.print(f"[dim]{escape(message)}[/dim]")

    step(f"Building {name} {version}...")
    wheel = build_wheel(build_dir)
    distribution = wheel_distribution(wheel)
    check_name_matches_distribution(name, distribution)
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
    components: List[dict[str, Any]] = detect_components(build_dir, distribution).components
    components.append({"kind": "pipeline"})
    api = APIClient()
    owner_slug = resolve_owner(
        api,
        owner=owner,
        team=team_slug,
        configured_team=configured_team if configured_team is not None else api.config.team_id,
    )
    with tempfile.TemporaryDirectory(prefix="prime-pipelines-push-") as out_dir:
        source = write_source(build_dir, Path(out_dir), distribution, version)
        if not as_json:
            for warning in wheel_source_mismatches(wheel, source):
                console.print(f"[yellow]Warning:[/yellow] {escape(warning)}")
        published = publish_release(
            HubClient(api),
            owner=owner_slug,
            names=hub_names(name),
            request=ReleaseRequest(
                version=version,
                source=source,
                wheel=wheel,
                metadata={
                    "description": description,
                    "requires_dist": requires_dist,
                },
                components=components,
            ),
            visibility=visibility.strip().lower() if visibility else None,
            on_step=step,
        )
    owner_name = (published.package.get("owner") or {}).get("slug") or published.owner
    release = published.release
    resolved_version = str(release.get("version") or version)
    return {
        "reference": f"{owner_name}/{published.name}@{resolved_version}",
        "owner": owner_name,
        "name": published.name,
        "version": resolved_version,
        "package_id": published.package.get("id"),
        "release_id": release.get("id"),
        "created_package": published.created_package,
        "components": release.get("components", []),
    }


def _push_local_package(
    package_dir: Path,
    *,
    owner: Optional[str] = None,
    team_slug: Optional[str] = None,
    configured_team: Optional[str] = None,
    visibility: Optional[str] = None,
    auto_bump: bool = False,
    dev: bool = False,
    rc: bool = False,
    post: bool = False,
    auto_dev_on_exists: bool = False,
    as_json: bool = False,
) -> dict[str, Any]:
    """Push a local pipeline checkout to the Hub with optional version bumping or ephemeral dev."""
    if visibility is not None and visibility.strip().lower() not in ("public", "private"):
        _fail(ValueError("--visibility must be PUBLIC or PRIVATE"))
    bump_flags = sum(bool(flag) for flag in (auto_bump, dev, rc, post))
    if bump_flags > 1:
        _fail(ValueError("--auto-bump, --dev, --rc, and --post are mutually exclusive"))

    resolved_dir = package_dir.resolve()
    name, current_version, project = _read_project_meta(resolved_dir)
    description = str(project.get("description", ""))
    target_version = current_version
    ephemeral_dev = False

    if auto_bump or rc or post:
        if auto_bump:
            target_version = bump_patch_version(current_version)
        elif rc:
            target_version = bump_rc_version(current_version)
        else:
            target_version = bump_post_version(current_version)
        try:
            update_pyproject_version(resolved_dir / "pyproject.toml", target_version)
        except (OSError, ValueError) as error:
            _fail(error)
        if not as_json:
            console.print(
                f"[dim]Auto-bumping version: {escape(current_version)} → "
                f"{escape(target_version)}[/dim]"
            )

    def _publish_ephemeral(base_version: str) -> dict[str, Any]:
        ephemeral_version = dev_version(base_version)
        if not as_json:
            console.print(
                f"[dim]Publishing ephemeral dev release {escape(ephemeral_version)} "
                "(pyproject.toml unchanged)...[/dim]"
            )
        with tempfile.TemporaryDirectory(prefix="prime-pipelines-dev-") as stage_root:
            staged = stage_with_version(resolved_dir, Path(stage_root), ephemeral_version)
            result = _publish_dir_once(
                staged,
                name=name,
                version=ephemeral_version,
                description=description,
                owner=owner,
                team_slug=team_slug,
                configured_team=configured_team,
                visibility=visibility,
                as_json=as_json,
            )
        result["ephemeral_dev"] = True
        return result

    try:
        if dev:
            return _publish_ephemeral(current_version)
        result = _publish_dir_once(
            resolved_dir,
            name=name,
            version=target_version,
            description=description,
            owner=owner,
            team_slug=team_slug,
            configured_team=configured_team,
            visibility=visibility,
            as_json=as_json,
        )
        result["ephemeral_dev"] = ephemeral_dev
        return result
    except HubAPIError as error:
        if auto_dev_on_exists and error.code == "version_exists":
            try:
                return _publish_ephemeral(target_version)
            except PushError as inner:
                _fail(inner)
            except HubAPIError as inner:
                print_push_error(console, inner)
                raise typer.Exit(1)
            except (APIError, OSError) as inner:
                _fail(inner)
        print_push_error(
            console,
            error,
            bump_hint="Or pass --auto-bump or --dev." if not auto_dev_on_exists else "",
        )
        raise typer.Exit(1)
    except PushError as error:
        _fail(error)
    except (APIError, OSError) as error:
        _fail(error)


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
    auto_bump: bool = typer.Option(
        False,
        "--auto-bump",
        help="Automatically bump the patch version in pyproject.toml before pushing.",
    ),
    dev: bool = typer.Option(
        False,
        "--dev",
        help="Publish an ephemeral .dev release without modifying pyproject.toml.",
    ),
    rc: bool = typer.Option(
        False,
        "--rc",
        help="Bump or create a .rc pre-release version in pyproject.toml.",
    ),
    post: bool = typer.Option(
        False,
        "--post",
        help="Bump or create a .post release version in pyproject.toml.",
    ),
    output: str = typer.Option("table", "--output", help="Output format: table or json"),
) -> None:
    """Publish the pipeline package in a folder to the Environments Hub as a new release.

    It uploads the package's wheel and a source archive of the folder (honoring .gitignore),
    declares it a pipeline, and prints owner/name@version, the reference a run pins. Pass
    --auto-bump to bump pyproject.toml or --dev for an ephemeral dev release.
    """
    validate_output_format(output, console)
    as_json = output == "json"
    # With --owner the team isn't used: the package goes under the owner.
    if not owner and team and validate_team_id(team.strip()):
        _fail(
            ValueError(
                f"--team takes a team slug here, and {team.strip()!r} is a team ID. "
                "`prime teams list` shows your teams' slugs."
            )
        )
    pushed = _push_local_package(
        path,
        owner=owner,
        team_slug=team,
        visibility=visibility,
        auto_bump=auto_bump,
        dev=dev,
        rc=rc,
        post=post,
        as_json=as_json,
    )
    if as_json:
        output_data_as_json(pushed, console)
        return
    console.print(f"[green]✓ Pushed {escape(pushed['reference'])}[/green]")
    console.print(f"Run it with: {shlex.join(['prime', 'pipelines', 'run', pushed['reference']])}")


def _push_and_run_local(
    package_dir: Path,
    *,
    launch: Optional[Path],
    team: Optional[str],
    owner: Optional[str],
    name: Optional[str],
    pipeline: Optional[str],
    spend_limit: Optional[float],
    secret: List[str],
    secret_ref: List[str],
    allow_host: List[str],
    start_idle: bool,
    vm_tier: Optional[str],
    ram: Optional[int],
    volume: List[str],
    visibility: Optional[str],
    auto_bump: bool,
    dev: bool,
    run_package: bool,
    as_json: bool,
) -> None:
    """1-step Push -> Import -> Launch for a local pipeline checkout (APR-466)."""
    if not package_dir.exists() or not package_dir.is_dir():
        _fail(ValueError(f"{package_dir} is not a directory"))
    missing = [s for s in secret if s not in os.environ]
    if missing:
        _fail(ValueError(f"set {', '.join(missing)} in your environment"))
    resolved_team_id = _team_id(team)
    declared = _launch(launch) if launch is not None else {}
    capabilities = dict(declared.get("capabilities") or {})
    if spend_limit is not None:
        if not math.isfinite(spend_limit):
            _fail(ValueError("--spend-limit is a number of dollars, not inf or nan"))
        capabilities["spend_limit"] = spend_limit
    if pipeline is not None and name is None:
        try:
            name = APIClient().get(f"/pipelines/{quote(pipeline, safe='')}")["name"]
        except APIError as error:
            _fail(error)

    pushed = _push_local_package(
        package_dir,
        owner=owner,
        team_slug=None,
        configured_team=resolved_team_id,
        visibility=visibility,
        auto_bump=auto_bump,
        dev=dev,
        auto_dev_on_exists=not auto_bump and not dev,
        as_json=as_json,
    )
    if not as_json:
        console.print(f"[green]✓ Pushed {escape(pushed['reference'])}[/green]")

    body: dict[str, Any] = {
        "secrets": {s: os.environ[s] for s in secret},
        "network": {"allow": allow_host},
        "package": pushed["reference"],
        "config": declared.get("config") or {},
        "capabilities": capabilities,
        "name": name,
        "team_id": resolved_team_id,
        "pipeline_id": pipeline,
    }
    _apply_launch_options(
        body,
        start_idle=start_idle,
        vm_tier=vm_tier,
        ram=ram,
        secret_refs=secret_ref,
        volumes=volume,
    )
    started = _start(body, run_package, as_json)
    if as_json:
        output_data_as_json({**started, "pushed": pushed}, console)
        return
    _summary(started)
    console.print(f"Follow it with: prime pipelines get {started['id']}")


@app.command("up", epilog=RUN_JSON_HELP)
def up(
    target: str = typer.Argument(
        ".",
        metavar="PATH | RUN",
        help="Local pipeline directory to push and launch in one step (default: '.'), "
        "or an ended run's ID to bring its machine back up.",
    ),
    run_id: Optional[str] = typer.Option(
        None,
        "--run",
        help="Explicitly restore an ended run's machine by ID instead of pushing a local folder.",
    ),
    launch: Optional[Path] = typer.Option(
        None,
        "--launch",
        help="A TOML or JSON launch file with `config` and `capabilities` tables.",
    ),
    team: Optional[str] = typer.Option(
        None,
        "--team",
        "-t",
        help="Team ID to run under (defaults to the selected account context).",
    ),
    owner: Optional[str] = typer.Option(
        None,
        "--owner",
        help="Hub owner slug (user or team) to push under when launching from a local folder.",
    ),
    name: Optional[str] = typer.Option(
        None,
        "--name",
        help="Pipeline name (default: the package's name).",
    ),
    pipeline: Optional[str] = typer.Option(
        None,
        "--pipeline",
        help="Save the launch as a new version of this pipeline ID.",
    ),
    spend_limit: Optional[float] = typer.Option(
        None,
        "--spend-limit",
        help="Dollars past which the run starts no new training, deployment or evaluation.",
    ),
    secret: List[str] = typer.Option(
        [],
        "--secret",
        help="A secret taken from your local environment by name. Repeat for more.",
    ),
    secret_ref: List[str] = typer.Option(
        [],
        "--secret-ref",
        help="Registered Platform secret name or ID to inject into the run. Repeat for more.",
    ),
    allow_host: List[str] = typer.Option(
        [],
        "--allow-host",
        help="Extra egress host this run's machine may reach. Repeat for more.",
    ),
    start_idle: bool = typer.Option(
        False,
        "--start-idle",
        help="Start the run's machine with package and code ready, without launching Flow yet.",
    ),
    vm_tier: Optional[str] = typer.Option(
        None,
        "--vm-tier",
        help="Runner VM sizing tier (e.g. small, medium, large, xlarge).",
    ),
    ram: Optional[int] = typer.Option(
        None,
        "--ram",
        help="Minimum runner VM RAM in GiB.",
    ),
    volume: List[str] = typer.Option(
        [],
        "--volume",
        help="Volume mount specification (e.g. vol_id:/mnt/data). Repeat for more.",
    ),
    visibility: Optional[str] = typer.Option(
        None,
        "--visibility",
        "-v",
        help="Visibility if creating a new Hub package: PUBLIC or PRIVATE.",
    ),
    auto_bump: bool = typer.Option(
        False,
        "--auto-bump",
        "--bump",
        help="Bump pyproject.toml patch version before pushing.",
    ),
    dev: bool = typer.Option(
        False,
        "--dev",
        help="Always publish an ephemeral .dev release (without modifying pyproject.toml).",
    ),
    run_package: bool = typer.Option(
        False,
        "--run-package",
        help="On a team run: agree without prompting to run the package and its capabilities.",
    ),
    wait: bool = typer.Option(
        False,
        "--wait",
        help="When restoring an ended run: wait until its machine has the saved files.",
    ),
    launch_flow: bool = typer.Option(
        False,
        "--launch-flow",
        help="When restoring an ended run: wait for restore and launch Flow immediately.",
    ),
    output: str = typer.Option("table", "--output", "-o", help="table or json"),
) -> None:
    """1-step Push -> Import -> Launch from a local pipeline checkout (default '.'),
    or bring a machine back up on an ended run when given a run ID or --run."""
    validate_output_format(output, console)
    as_json = output == "json"
    if run_id is not None:
        _restore_run(
            run_id,
            wait=wait or launch_flow,
            launch_flow=launch_flow,
            secret_refs=secret_ref,
            as_json=as_json,
        )
        return
    if not is_local_path_target(target) and _ID.match(target):
        _restore_run(
            target,
            wait=wait or launch_flow,
            launch_flow=launch_flow,
            secret_refs=secret_ref,
            as_json=as_json,
        )
        return
    _push_and_run_local(
        Path(target),
        launch=launch,
        team=team,
        owner=owner,
        name=name,
        pipeline=pipeline,
        spend_limit=spend_limit,
        secret=secret,
        secret_ref=secret_ref,
        allow_host=allow_host,
        start_idle=start_idle,
        vm_tier=vm_tier,
        ram=ram,
        volume=volume,
        visibility=visibility,
        auto_bump=auto_bump,
        dev=dev,
        run_package=run_package,
        as_json=as_json,
    )


@app.command("run", epilog=RUN_JSON_HELP)
def run(
    target: Optional[str] = typer.Argument(
        None,
        metavar="PACKAGE | PIPELINE | PATH",
        help="A Hub package (owner/name or owner/name@version), a saved pipeline's id, or a "
        "local pipeline folder (e.g. '.') to push and launch in one step. Left out with --from.",
    ),
    source: Optional[str] = typer.Option(
        None,
        "--from",
        metavar="RUN",
        help="Fork a run you can see: a new run of yours, of the same pipeline and package "
        "release, whose machine comes up with a copy of that run's saved files and nothing "
        "running, for you to launch. It works with your access, not that run's. The secrets "
        "that run started with are taken from your environment, by the same names.",
    ),
    launch: Optional[Path] = typer.Option(
        None,
        "--launch",
        help="With a package or local path: a TOML or JSON file with two tables. `config` is the "
        "package's own settings for this run. `capabilities` declares what the run may do besides "
        "run the package: packages (other Hub packages it installs, each owner/name@version), "
        "publish, evaluate, train, metrics, traces and spend_limit.",
    ),
    team: Optional[str] = typer.Option(
        None,
        "--team",
        "-t",
        help="With a package or local path: Team ID to run as (defaults to the selected account "
        "context). A saved pipeline runs as its own account.",
    ),
    owner: Optional[str] = typer.Option(
        None,
        "--owner",
        help="With a local path: Hub owner slug (user or team) to push under.",
    ),
    name: Optional[str] = typer.Option(
        None,
        "--name",
        help="With a package or local path: the pipeline's name (default: the package's name; "
        "with --pipeline, the name it has).",
    ),
    pipeline: Optional[str] = typer.Option(
        None,
        "--pipeline",
        help="With a package or local path: save the launch as a new version of this pipeline "
        "(default: the pipeline that has the name, or a new one).",
    ),
    spend_limit: Optional[float] = typer.Option(
        None,
        "--spend-limit",
        help="With a package or local path: dollars past which the run starts no new training, "
        "deployment or evaluation. Sets `spend_limit` over the launch file's.",
    ),
    secret: List[str] = typer.Option(
        [],
        "--secret",
        help="A secret the package reads from its environment, taken from yours by name. Repeat "
        "for more.",
    ),
    secret_ref: List[str] = typer.Option(
        [],
        "--secret-ref",
        help="Registered Platform secret name or ID to inject into the run. Repeat for more.",
    ),
    allow_host: List[str] = typer.Option(
        [],
        "--allow-host",
        help="A host this run's machine may reach besides the platform's, such as api.github.com. "
        "Repeat for more.",
    ),
    start_idle: bool = typer.Option(
        False,
        "--start-idle",
        help="Start the run's machine with package and code ready, without starting Flow yet.",
    ),
    vm_tier: Optional[str] = typer.Option(
        None,
        "--vm-tier",
        help="Runner VM sizing tier (e.g. small, medium, large, xlarge).",
    ),
    ram: Optional[int] = typer.Option(
        None,
        "--ram",
        help="Minimum runner VM RAM in GiB.",
    ),
    volume: List[str] = typer.Option(
        [],
        "--volume",
        help="Volume mount specification (e.g. vol_id:/mnt/data). Repeat for more.",
    ),
    visibility: Optional[str] = typer.Option(
        None,
        "--visibility",
        "-v",
        help="With a local path: Hub package visibility (PUBLIC or PRIVATE).",
    ),
    auto_bump: bool = typer.Option(
        False,
        "--auto-bump",
        "--bump",
        help="With a local path: bump pyproject.toml patch version before pushing.",
    ),
    dev: bool = typer.Option(
        False,
        "--dev",
        help="With a local path: always publish an ephemeral .dev release.",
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
    """Start a run: of a package, of a local pipeline folder (1-step push and run), or of a
    saved pipeline by its id. Or, with --from, fork a run from its saved files. A team run
    asks you to agree to what it may do."""
    validate_output_format(output, console)
    as_json = output == "json"
    if source is not None:
        given = (target, launch, team, owner, name, pipeline, spend_limit, visibility)
        if any(option is not None for option in given) or secret or allow_host or auto_bump or dev:
            _fail(
                ValueError(
                    "--from forks a run as it is: it takes no package or pipeline, and none of "
                    "--launch, --team, --name, --pipeline, --spend-limit, --secret and "
                    "--allow-host. The fork runs that run's package and launch, in its account, "
                    "with its hosts, and takes its secrets from your environment by name."
                )
            )
        _fork(
            source,
            run_package,
            as_json,
            start_idle=start_idle,
            vm_tier=vm_tier,
            ram=ram,
            secret_refs=secret_ref,
            volumes=volume,
        )
        return
    if target is None:
        # Raised here, not through `_fail`: what follows reads `target` as a name.
        console.print(
            "[red]Error:[/red] name a package, a local folder, or a saved pipeline to run, or a "
            "run to fork with --from"
        )
        raise typer.Exit(1)
    if is_local_path_target(target):
        _push_and_run_local(
            Path(target),
            launch=launch,
            team=team,
            owner=owner,
            name=name,
            pipeline=pipeline,
            spend_limit=spend_limit,
            secret=secret,
            secret_ref=secret_ref,
            allow_host=allow_host,
            start_idle=start_idle,
            vm_tier=vm_tier,
            ram=ram,
            volume=volume,
            visibility=visibility,
            auto_bump=auto_bump,
            dev=dev,
            run_package=run_package,
            as_json=as_json,
        )
        return
    if any((owner is not None, visibility is not None, auto_bump, dev)):
        _fail(
            ValueError(
                "--owner, --visibility, --auto-bump and --dev only apply when running a "
                "local folder"
            )
        )
    missing = [s for s in secret if s not in os.environ]
    if missing:
        _fail(ValueError(f"set {', '.join(missing)} in your environment"))
    body: dict[str, Any] = {
        "secrets": {s: os.environ[s] for s in secret},
        "network": {"allow": allow_host},
    }
    _apply_launch_options(
        body,
        start_idle=start_idle,
        vm_tier=vm_tier,
        ram=ram,
        secret_refs=secret_ref,
        volumes=volume,
    )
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
                f"{target} is neither a package (owner/name, or owner/name@version), a local "
                "folder, nor a saved pipeline's id"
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
    started = _start(body, run_package, as_json)
    if as_json:
        output_data_as_json(started, console)
        return
    _summary(started)
    console.print(f"Follow it with: prime pipelines get {started['id']}")


def _fork(
    run_id: str,
    agreed: bool,
    as_json: bool,
    *,
    start_idle: bool = False,
    vm_tier: Optional[str] = None,
    ram: Optional[int] = None,
    secret_refs: Optional[List[str]] = None,
    volumes: Optional[List[str]] = None,
) -> None:
    """Fork the run, with its secrets taken from this environment by name, and say what came
    of it."""
    secrets = _secrets_of(_run(run_id), "a fork", skip_names=set(secret_refs or []))
    body: dict[str, Any] = {"secrets": secrets}
    _apply_launch_options(
        body,
        start_idle=start_idle,
        vm_tier=vm_tier,
        ram=ram,
        secret_refs=secret_refs,
        volumes=volumes,
    )
    forked = _start(
        body,
        agreed,
        as_json,
        f"/pipelines/runs/{quote(run_id, safe='')}/fork",
        "fork the run",
    )
    if as_json:
        output_data_as_json(forked, console)
        return
    _summary(forked)
    console.print(f"Follow it with: prime pipelines get {forked['id']}")


@app.command("fork", epilog=RUN_JSON_HELP)
def fork_cmd(
    run_id: str = typer.Argument(..., help="The source run's id to fork."),
    code: Optional[Path] = typer.Option(
        None,
        "--code",
        help="Fork from an edited local checkout directory: pushes a new release and starts a "
        "run on the same pipeline carrying over its network and secrets.",
    ),
    owner: Optional[str] = typer.Option(
        None,
        "--owner",
        help="With --code: Hub owner slug to push under.",
    ),
    visibility: Optional[str] = typer.Option(
        None,
        "--visibility",
        "-v",
        help="With --code: Hub visibility if creating a new package (PUBLIC or PRIVATE).",
    ),
    auto_bump: bool = typer.Option(
        False,
        "--auto-bump",
        "--bump",
        help="With --code: bump pyproject.toml patch version before pushing.",
    ),
    dev: bool = typer.Option(
        False,
        "--dev",
        help="With --code: always publish an ephemeral .dev release.",
    ),
    secret: List[str] = typer.Option(
        [],
        "--secret",
        help="With --code: extra local environment secret name to pass. Repeat for more.",
    ),
    secret_ref: List[str] = typer.Option(
        [],
        "--secret-ref",
        help="Registered Platform secret name or ID to inject. Repeat for more.",
    ),
    allow_host: List[str] = typer.Option(
        [],
        "--allow-host",
        help="With --code: extra egress host besides the source run's hosts. Repeat for more.",
    ),
    start_idle: bool = typer.Option(
        False,
        "--start-idle",
        help="Start the forked run's machine idle without starting Flow yet.",
    ),
    vm_tier: Optional[str] = typer.Option(
        None,
        "--vm-tier",
        help="Runner VM sizing tier.",
    ),
    ram: Optional[int] = typer.Option(
        None,
        "--ram",
        help="Minimum runner VM RAM in GiB.",
    ),
    volume: List[str] = typer.Option(
        [],
        "--volume",
        help="Volume mount specification. Repeat for more.",
    ),
    run_package: bool = typer.Option(
        False,
        "--run-package",
        help="On a team run: agree without prompting to run the package and its capabilities.",
    ),
    output: str = typer.Option("table", "--output", "-o", help="table or json"),
) -> None:
    """Fork a run from its saved folder, or with --code from an edited local checkout."""
    validate_output_format(output, console)
    as_json = output == "json"
    if code is None:
        if any((owner is not None, visibility is not None, auto_bump, dev)) or secret or allow_host:
            _fail(
                ValueError(
                    "--owner, --visibility, --auto-bump, --dev, --secret and --allow-host "
                    "only apply with --code"
                )
            )
        _fork(
            run_id,
            run_package,
            as_json,
            start_idle=start_idle,
            vm_tier=vm_tier,
            ram=ram,
            secret_refs=secret_ref,
            volumes=volume,
        )
        return

    if not code.exists() or not code.is_dir():
        _fail(ValueError(f"{code} is not a directory"))
    source = _run(run_id)
    pipeline_id = source.get("pipeline_id")
    pipeline_meta: dict[str, Any] = {}
    if pipeline_id:
        try:
            pipeline_meta = APIClient().get(f"/pipelines/{quote(str(pipeline_id), safe='')}")
        except APIError as error:
            _fail(error)
    base_secrets = _secrets_of(source, "a fork", skip_names=set(secret_ref))
    missing = [s for s in secret if s not in os.environ]
    if missing:
        _fail(ValueError(f"set {', '.join(missing)} in your environment"))
    merged_secrets = {**base_secrets, **{s: os.environ[s] for s in secret}}
    hosts = list(dict.fromkeys([*((source.get("network") or {}).get("allow") or []), *allow_host]))
    team_id = pipeline_meta.get("team_id")

    pushed = _push_local_package(
        code,
        owner=owner,
        team_slug=None,
        configured_team=team_id,
        visibility=visibility,
        auto_bump=auto_bump,
        dev=dev,
        auto_dev_on_exists=not auto_bump and not dev,
        as_json=as_json,
    )
    if not as_json:
        console.print(f"[green]✓ Pushed {escape(pushed['reference'])}[/green]")

    body: dict[str, Any] = {
        "package": pushed["reference"],
        "config": {},
        "capabilities": {},
        "name": pipeline_meta.get("name"),
        "team_id": team_id,
        "pipeline_id": pipeline_id,
        "secrets": merged_secrets,
        "network": {"allow": hosts},
    }
    _apply_launch_options(
        body,
        start_idle=start_idle,
        vm_tier=vm_tier,
        ram=ram,
        secret_refs=secret_ref,
        volumes=volume,
    )
    started = _start(body, run_package, as_json, doing="fork the run")
    if as_json:
        output_data_as_json({**started, "pushed": pushed, "forked_from_run": run_id}, console)
        return
    _summary(started)
    console.print(f"Follow it with: prime pipelines get {started['id']}")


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


def _board_call(run_id: str, method: str, args: Optional[List[Any]] = None) -> Any:
    """Invoke one of Flow's board calls through the platform's v1 relay."""
    try:
        response = APIClient().post(
            f"/pipelines/runs/{quote(run_id, safe='')}/board/call",
            json={"method": method, "args": list(args or [])},
            timeout=90,
        )
    except APIError as error:
        _fail(error)
    if isinstance(response, dict) and "result" in response and len(response) == 1:
        return response["result"]
    return response


def _print_result(value: Any) -> None:
    if isinstance(value, str):
        console.print(escape(value))
    elif isinstance(value, (dict, list)):
        output_data_as_json(value, console)
    else:
        console.print(escape(str(value)))


@app.command("inspect", epilog=INSPECT_JSON_HELP)
def inspect_run(
    run_id: str = typer.Argument(..., help="The run's id."),
    job: Optional[str] = typer.Option(None, "--job", help="Inspect one job by id."),
    stage: Optional[str] = typer.Option(None, "--stage", help="List jobs in one stage."),
    calls: bool = typer.Option(
        False, "--calls", help="List the Flow board calls available on this run and their classes."
    ),
    output: str = typer.Option("table", "--output", "-o", help="table or json"),
) -> None:
    """Live inspection of a running pipeline via its Flow board."""
    validate_output_format(output, console)
    if calls:
        try:
            available = APIClient().get(f"/pipelines/runs/{quote(run_id, safe='')}/board/calls")
        except APIError as error:
            _fail(error)
        if output == "json":
            output_data_as_json({"run_id": run_id, "calls": available}, console)
            return
        table = Table("method", "class")
        for method_name, kind in sorted((available or {}).items()):
            table.add_row(escape(str(method_name)), escape(str(kind)))
        console.print(table)
        return

    if job and stage:
        _fail(ValueError("Pass either --job or --stage, not both"))
    if job:
        method, args = "job", [job]
    elif stage:
        method, args = "jobs", [{"stage": stage}]
    else:
        method, args = "inspect", []
    result = _board_call(run_id, method, args)
    if output == "json":
        output_data_as_json({"run_id": run_id, "method": method, "result": result}, console)
        return
    _print_result(result)


@app.command("call", epilog=CALL_JSON_HELP)
def call_board(
    run_id: str = typer.Argument(..., help="The run's id."),
    method: str = typer.Argument(
        ..., help="Flow board call name (e.g. jobs, cost, config, trace)."
    ),
    arg: List[str] = typer.Option(
        [],
        "--arg",
        help="Positional argument (parsed as JSON if valid, else string). Repeat for more.",
    ),
    args_json: Optional[str] = typer.Option(
        None, "--args-json", help="Full JSON array of positional arguments."
    ),
    output: str = typer.Option("table", "--output", "-o", help="table or json"),
) -> None:
    """Invoke any Flow board call on a live run."""
    validate_output_format(output, console)
    try:
        parsed_args = parse_board_args(arg, args_json)
    except ValueError as error:
        _fail(error)
    result = _board_call(run_id, method, parsed_args)
    if output == "json":
        output_data_as_json({"run_id": run_id, "method": method, "result": result}, console)
        return
    _print_result(result)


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


def _parse_json_object(raw: str, flag: str) -> dict[str, Any]:
    try:
        parsed = json.loads(raw)
    except ValueError as error:
        _fail(ValueError(f"{flag} is not JSON: {error}"))
    if not isinstance(parsed, dict):
        _fail(ValueError(f"{flag} is a JSON object, such as '{{\"approved\": true}}'"))
    try:
        # Python reads NaN, Infinity and 1e999; none of them can be sent as JSON.
        json.dumps(parsed, allow_nan=False)
    except ValueError:
        _fail(ValueError(f"{flag} is not JSON: it holds NaN or a number out of range"))
    return parsed


@app.command("reply", epilog=REPLY_JSON_HELP)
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
    output: str = typer.Option("table", "--output", "-o", help="table or json"),
) -> None:
    """Answer a job the run holds for a person, as the run's page does. `prime pipelines get`
    lists them, each with the command that answers it."""
    validate_output_format(output, console)
    answer = _parse_json_object(patch, "--patch")
    waiting = (_run(run_id).get("state") or {}).get("waiting_on_people") or []
    held = _held(run_id, waiting, job)
    seq = _control(run_id, {"type": "answer", "job": held["job"], "patch": answer})
    if output == "json":
        output_data_as_json(
            {"run_id": run_id, "job": held["job"], "seq": seq, "control": "answer"}, console
        )
        return
    console.print(
        f"Sent (control {seq}). The run picks it up in a few seconds; "
        f"if it can't, prime pipelines get {escape(shlex.quote(run_id))} says why."
    )


@app.command("steer", epilog=STEER_JSON_HELP)
def steer(
    run_id: str = typer.Argument(..., help="The run's id."),
    job: Optional[str] = typer.Option(None, "--job", help="Target job id to steer."),
    stage: Optional[str] = typer.Option(None, "--stage", help="Target stage name to steer."),
    message: Optional[str] = typer.Option(
        None, "--message", "-m", help="Steering instruction or note."
    ),
    patch: Optional[str] = typer.Option(
        None, "--patch", help="JSON object of fields to send with the steer call."
    ),
    output: str = typer.Option("table", "--output", "-o", help="table or json"),
) -> None:
    """Steer a live pipeline run via its Flow board (`steer` call)."""
    validate_output_format(output, console)
    payload: dict[str, Any] = _parse_json_object(patch, "--patch") if patch is not None else {}
    if job is not None:
        payload["job"] = job
    if stage is not None:
        payload["stage"] = stage
    if message is not None:
        payload["message"] = message
    if not payload:
        _fail(ValueError("Provide at least one of --message, --patch, --job, or --stage"))
    result = _board_call(run_id, "steer", [payload])
    if output == "json":
        output_data_as_json({"run_id": run_id, "method": "steer", "result": result}, console)
        return
    console.print(f"Steered run [bold]{escape(run_id)}[/bold].")
    if result is not None:
        _print_result(result)


@app.command("apply", epilog=APPLY_JSON_HELP)
def apply_patch(
    run_id: str = typer.Argument(..., help="The run's id."),
    job: str = typer.Option(..., "--job", help="The job id to apply the patch to."),
    patch: str = typer.Option(..., "--patch", help="JSON object patch to apply to the job."),
    output: str = typer.Option("table", "--output", "-o", help="table or json"),
) -> None:
    """Apply a live JSON patch to a job through the run's Flow board (`apply` call)."""
    validate_output_format(output, console)
    parsed = _parse_json_object(patch, "--patch")
    result = _board_call(run_id, "apply", [job, parsed])
    if output == "json":
        output_data_as_json(
            {"run_id": run_id, "job": job, "method": "apply", "result": result}, console
        )
        return
    console.print(
        f"Applied patch to job [bold]{escape(job)}[/bold] on run [bold]{escape(run_id)}[/bold]."
    )
    if result is not None:
        _print_result(result)


@app.command("pools", epilog=POOLS_JSON_HELP)
def pools(
    run_id: str = typer.Argument(..., help="The run's id."),
    set_pool: List[str] = typer.Option(
        [],
        "--set",
        help="Override a pool's concurrency as POOL=N (e.g. --set eval=4). Repeat for more.",
    ),
    output: str = typer.Option("table", "--output", "-o", help="table or json"),
) -> None:
    """Show or override worker pool capacities on a live run."""
    validate_output_format(output, console)
    if set_pool:
        try:
            overrides = parse_pool_overrides(set_pool)
        except ValueError as error:
            _fail(error)
        result = _board_call(run_id, "pools", [overrides])
        if output == "json":
            output_data_as_json(
                {"run_id": run_id, "method": "pools", "overrides": overrides, "result": result},
                console,
            )
            return
        changed = ", ".join(f"{k}={v}" for k, v in overrides.items())
        console.print(f"Updated pools on run [bold]{escape(run_id)}[/bold]: {escape(changed)}")
        if result is not None:
            _print_result(result)
        return

    result = _board_call(run_id, "poolsShow", [])
    if output == "json":
        output_data_as_json({"run_id": run_id, "method": "poolsShow", "result": result}, console)
        return
    if isinstance(result, dict):
        table = Table("pool", "capacity")
        for pool_name, value in sorted(result.items()):
            table.add_row(escape(str(pool_name)), escape(str(value)))
        console.print(table)
        return
    _print_result(result)


_RELAUNCH_POLL_SECONDS = 3.0
_RELAUNCH_WAIT_SECONDS = 10 * 60.0


def _wait_for_relaunch(run_id: str, seq: int) -> dict[str, Any]:
    deadline = time.monotonic() + _RELAUNCH_WAIT_SECONDS
    while True:
        try:
            status = APIClient().get(
                f"/pipelines/runs/{quote(run_id, safe='')}/board/relaunch-status",
                params={"seq": seq},
            )
        except APIError as error:
            _fail(error)
        if isinstance(status, dict) and "pending" in status:
            if not status["pending"]:
                if status.get("error"):
                    _fail(APIError(str(status["error"])))
                return status
        else:
            state = str((status or {}).get("status") or "").lower()
            if state in ("done", "applied", "completed", "succeeded", "failed", "skipped", "error"):
                return status
        if time.monotonic() >= deadline:
            _fail(APIError(f"relaunch control {seq} is still pending"))
        time.sleep(_RELAUNCH_POLL_SECONDS)


def _queue_relaunch(run_id: str, settings: dict[str, str], *, wait: bool, as_json: bool) -> None:
    seq = _control(run_id, {"type": "relaunch", "settings": settings})
    relaunch_status = _wait_for_relaunch(run_id, seq) if wait else None
    payload: dict[str, Any] = {
        "run_id": run_id,
        "seq": seq,
        "control": "relaunch",
        "settings": settings,
    }
    if relaunch_status is not None:
        payload["status"] = relaunch_status
    if as_json:
        output_data_as_json(payload, console)
        return
    changed = f" with {', '.join(f'{k}={v}' for k, v in settings.items())}" if settings else ""
    console.print(f"Sent relaunch (control {seq}){escape(changed)}.")
    if relaunch_status is not None:
        _print_result(relaunch_status)


@app.command("set", epilog=RELAUNCH_JSON_HELP)
def set_settings(
    run_id: str = typer.Argument(..., help="The run's id."),
    overrides: List[str] = typer.Argument(
        ...,
        metavar="KEY=VALUE...",
        help="Flow config override(s) (e.g. max_steps=50 or flow.max_steps=50).",
    ),
    wait: bool = typer.Option(
        False, "--wait", help="Wait until the relaunch with these settings settles."
    ),
    output: str = typer.Option("table", "--output", "-o", help="table or json"),
) -> None:
    """Apply Flow settings overrides to a run by queueing a relaunch control."""
    validate_output_format(output, console)
    try:
        parsed = parse_relaunch_settings(overrides)
    except ValueError as error:
        _fail(error)
    _queue_relaunch(run_id, parsed, wait=wait, as_json=output == "json")


@app.command("relaunch", epilog=RELAUNCH_JSON_HELP)
def relaunch(
    run_id: str = typer.Argument(..., help="The run's id."),
    setting: List[str] = typer.Option(
        [],
        "--set",
        help="Flow config override as KEY=VALUE (e.g. --set flow.max_steps=50). Repeat for more.",
    ),
    wait: bool = typer.Option(False, "--wait", help="Wait until the relaunch control settles."),
    output: str = typer.Option("table", "--output", "-o", help="table or json"),
) -> None:
    """Relaunch a live or idle run's Flow process, optionally with settings overrides."""
    validate_output_format(output, console)
    try:
        parsed = parse_relaunch_settings(setting)
    except ValueError as error:
        _fail(error)
    _queue_relaunch(run_id, parsed, wait=wait, as_json=output == "json")


@app.command("drain", epilog=DRAIN_JSON_HELP)
def drain_run(
    run_id: str = typer.Argument(..., help="The run's id."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation."),
    output: str = typer.Option("table", "--output", "-o", help="table or json"),
) -> None:
    """Gracefully drain a running pipeline: start no new work, finish in-flight work, then end."""
    validate_output_format(output, console)
    as_json = output == "json"
    question = (
        f"Wind down run {run_id}? It starts no new work and ends once what's running finishes."
    )
    if not confirm_or_skip(question, yes, err=as_json):
        (get_console(stderr=True) if as_json else console).print("Cancelled.")
        raise typer.Exit(0)
    seq = _control(run_id, {"type": "drain"})
    if as_json:
        output_data_as_json({"run_id": run_id, "seq": seq, "control": "drain"}, console)
        return
    console.print(f"Sent (control {seq}). The run ends once what's running finishes.")


# A run's statuses while it has a machine.
_LIVE = ("QUEUED", "RUNNING")
# How often a run is read while its machine comes up, and for how long.
_UP_POLL_SECONDS = 5.0
_UP_WAIT_SECONDS = 30 * 60.0


def _wait_for_machine(run_id: str, *, quiet: bool = False) -> None:
    """Until the machine brought up on the run has the run's saved files, when the run can be
    launched. Fails when the run ends again first, or when that takes too long."""
    get_cmd = shlex.join(["prime", "pipelines", "get", run_id])
    if not quiet:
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
            _fail(APIError(f"its machine is still coming up; {get_cmd} shows when it is idle"))
        time.sleep(_UP_POLL_SECONDS)


def _restore_run(
    run_id: str,
    *,
    wait: bool = False,
    launch_flow: bool = False,
    secret_refs: Optional[List[str]] = None,
    as_json: bool = False,
) -> None:
    """Bring a machine up on an ended run (`POST /pipelines/runs/{id}/up`), optionally
    waiting and launching Flow."""
    found = _run(run_id)
    if found.get("status") not in _LIVE:
        secrets = _secrets_of(found, "its machine", skip_names=set(secret_refs or []))
        body: dict[str, Any] = {"secrets": secrets}
        if secret_refs:
            body["secret_refs"] = list(secret_refs)
        try:
            restored = APIClient().post(
                f"/pipelines/runs/{quote(run_id, safe='')}/up",
                json=body,
                timeout=120,
            )
        except APIError as error:
            _fail(error)
    else:
        restored = found

    if wait or launch_flow:
        if restored.get("restoring") or restored.get("status") in _LIVE:
            if restored.get("restoring"):
                _wait_for_machine(run_id, quiet=as_json)
            restored = _run(run_id)

    seq: Optional[int] = None
    if launch_flow:
        seq = _control(run_id, {"type": "launch"})

    if as_json:
        payload = dict(restored)
        if seq is not None:
            payload["seq"] = seq
        output_data_as_json(payload, console)
        return
    _summary(restored)
    if seq is not None:
        get_cmd = shlex.join(["prime", "pipelines", "get", run_id])
        console.print(
            f"Sent (control {seq}). The run starts again in a few seconds; "
            f"{escape(get_cmd)} shows it."
        )


@app.command("restore", epilog=RESTORE_JSON_HELP)
def restore(
    run_id: str = typer.Argument(..., help="The ended run's id to restore."),
    wait: bool = typer.Option(
        False, "--wait", help="Wait until the machine has fetched the run's saved files."
    ),
    launch_flow: bool = typer.Option(
        False, "--launch", help="Wait for restore and launch Flow immediately."
    ),
    secret_ref: List[str] = typer.Option(
        [],
        "--secret-ref",
        help="Registered Platform secret name or ID to supply instead of local env vars.",
    ),
    output: str = typer.Option("table", "--output", "-o", help="table or json"),
) -> None:
    """Bring a machine up on an ended run with its saved files and code checkout."""
    validate_output_format(output, console)
    _restore_run(
        run_id,
        wait=wait,
        launch_flow=launch_flow,
        secret_refs=secret_ref,
        as_json=output == "json",
    )


@app.command("launch", epilog=LAUNCH_JSON_HELP)
def launch_again(
    run_id: str = typer.Argument(..., help="The run's id."),
    hold: bool = typer.Option(
        False,
        "--hold",
        help="For a run that has ended: bring its machine up and start nothing. It waits with "
        "the run's files, for you to change its code or to start it later with this command, "
        "and goes down by itself if you don't.",
    ),
    secret_ref: List[str] = typer.Option(
        [],
        "--secret-ref",
        help="Registered Platform secret name or ID to supply instead of local env vars.",
    ),
    output: str = typer.Option("table", "--output", "-o", help="table or json"),
) -> None:
    """Start a run again, on its own files, as the run's page does. An idle run (its process has
    ended, its machine is still up) starts at once. A run that has ended gets a machine first,
    which fetches the run's saved files and its package's code: that takes a few minutes, and the
    secrets the run started with are taken from your environment, by the same names. Only the
    person who started the run can."""
    validate_output_format(output, console)
    as_json = output == "json"
    found = _run(run_id)
    again = shlex.join(["prime", "pipelines", "launch", run_id])
    get_cmd = shlex.join(["prime", "pipelines", "get", run_id])
    coming_up = bool(found.get("restoring"))
    if found.get("status") not in _LIVE:
        secrets = _secrets_of(found, "its machine", skip_names=set(secret_ref))
        body: dict[str, Any] = {"secrets": secrets}
        if secret_ref:
            body["secret_refs"] = list(secret_ref)
        try:
            APIClient().post(
                f"/pipelines/runs/{quote(run_id, safe='')}/up",
                json=body,
                timeout=120,
            )
        except APIError as error:
            _fail(error)
        if not as_json:
            console.print(f"Run [bold]{run_id}[/bold] had ended: a machine is coming up on it.")
        coming_up = True
    elif hold:
        if as_json:
            output_data_as_json(
                {"run_id": run_id, "action": "noop", "restoring": coming_up, "hold": True},
                console,
            )
            return
        console.print(f"Run [bold]{run_id}[/bold] has a machine already: nothing to bring up.")
        return
    if coming_up and hold:
        if as_json:
            output_data_as_json(
                {"run_id": run_id, "action": "up", "restoring": True, "hold": True},
                console,
            )
            return
        console.print(
            "It waits there with nothing running, once it has the run's saved files. "
            f"Start it with: {escape(again)}"
        )
        return
    if coming_up:
        _wait_for_machine(run_id, quiet=as_json)
    seq = _control(run_id, {"type": "launch"})
    if as_json:
        output_data_as_json(
            {"run_id": run_id, "action": "launch", "seq": seq, "restoring": False},
            console,
        )
        return
    console.print(
        f"Sent (control {seq}). The run starts again in a few seconds; {escape(get_cmd)} shows it."
    )


# What a download of everything a run saved is named: a file's name, never a path.
_SNAPSHOT_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,200}\.tar\.gz$")


def _megabytes(size: float) -> str:
    return f"{size / (1024 * 1024):,.1f} MB" if size >= 1024 * 1024 else f"{int(size):,} bytes"


def _download_snapshot_file(run_id: str, directory: Path) -> tuple[Path, dict[str, Any]]:
    """Download everything the run saved as one .tar.gz in `directory`; return (path, meta)."""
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
    return target, found


def _snapshot(run_id: str, directory: Path, *, as_json: bool = False) -> None:
    """Download everything the run saved, as one .tar.gz in `directory`, under the name the
    platform gives it."""
    target, found = _download_snapshot_file(run_id, directory)
    if as_json:
        output_data_as_json(
            {
                "run_id": run_id,
                "filename": found.get("filename"),
                "bytes": target.stat().st_size,
                "saved_at": found.get("saved_at"),
                "path": str(target),
            },
            console,
        )
        return
    saved = f", saved {_when(str(found['saved_at']))} UTC" if found.get("saved_at") else ""
    console.print(f"Saved {escape(str(target))} ({_megabytes(target.stat().st_size)}{saved})")
    console.print(f"Unpack it with: {escape(shlex.join(['tar', '-xzf', str(target)]))}")


@app.command("snapshot", epilog=SNAPSHOT_JSON_HELP)
def snapshot(
    run_id: str = typer.Argument(..., help="The run's id."),
    directory: Path = typer.Option(Path("."), "--dir", "-d", help="Where to save the snapshot."),
    url_only: bool = typer.Option(
        False, "--url-only", help="Print snapshot metadata and signed URL without downloading."
    ),
    output: str = typer.Option("table", "--output", "-o", help="table or json"),
) -> None:
    """Download or inspect a run's saved folder snapshot (.tar.gz with state, traces, code/)."""
    validate_output_format(output, console)
    as_json = output == "json"
    if url_only:
        try:
            found = APIClient().get(f"/pipelines/runs/{quote(run_id, safe='')}/snapshot")
        except APIError as error:
            _fail(error)
        if as_json:
            output_data_as_json({"run_id": run_id, **found}, console)
            return
        console.print(f"Filename: {escape(str(found.get('filename') or ''))}")
        console.print(f"Size: {_megabytes(float(found.get('bytes') or 0))}")
        if found.get("saved_at"):
            console.print(f"Saved at: {_when(str(found['saved_at']))} UTC")
        if found.get("url"):
            console.print(f"URL: {escape(str(found['url']))}")
        return
    _snapshot(run_id, directory, as_json=as_json)


@app.command("diff", epilog=DIFF_JSON_HELP)
def diff_code(
    run_id: str = typer.Argument(..., help="The run's id."),
    local: Optional[Path] = typer.Option(
        None,
        "--local",
        help="Compare the run's saved code/ against this local directory.",
    ),
    from_snapshot: bool = typer.Option(
        False,
        "--from-snapshot",
        help="Read code/ from the saved snapshot instead of querying the live board.",
    ),
    stat: bool = typer.Option(
        False, "--stat", help="Show changed file summary only instead of full unified diff."
    ),
    output: str = typer.Option("table", "--output", "-o", help="table or json"),
) -> None:
    """Inspect mutated in-run `code/` from a live board or saved snapshot."""
    validate_output_format(output, console)
    as_json = output == "json"
    if local is not None and not local.exists():
        _fail(ValueError(f"{local} does not exist"))

    if not from_snapshot and local is None:
        try:
            response = APIClient().post(
                f"/pipelines/runs/{quote(run_id, safe='')}/board/call",
                json={"method": "diff", "args": []},
                timeout=90,
            )
            board_diff = (
                response["result"]
                if isinstance(response, dict) and "result" in response and len(response) == 1
                else response
            )
            diff_text = (
                board_diff if isinstance(board_diff, str) else json.dumps(board_diff, indent=2)
            )
            payload = {
                "run_id": run_id,
                "source": "board",
                "diff": diff_text,
                "added": [],
                "modified": [],
                "removed": [],
            }
            if as_json:
                output_data_as_json(payload, console)
                return
            if not diff_text.strip():
                console.print("No code changes on the live run.")
                return
            console.print(escape(diff_text))
            return
        except APIError:
            # Fall back to the saved snapshot (e.g. finished run without live board).
            pass

    with tempfile.TemporaryDirectory(prefix="prime-pipelines-diff-") as tmp_root:
        archive, _meta = _download_snapshot_file(run_id, Path(tmp_root))
        code_dir = Path(tmp_root) / "code"
        extracted = extract_subfolder_from_tar(archive, code_dir, "code", include_git=local is None)
        if not extracted:
            _fail(APIError("this run's snapshot contains no code/ checkout"))
        if local is not None:
            result = diff_directories(
                local.resolve(), code_dir, from_label=str(local), to_label=f"run:{run_id}"
            )
            payload = {"run_id": run_id, "source": "snapshot", **result}
        else:
            git_info = git_diff_from_checkout(code_dir)
            payload = {
                "run_id": run_id,
                "source": "snapshot",
                "diff": git_info["diff"],
                "added": [],
                "modified": git_info["changed_files"],
                "removed": [],
                "commits": git_info["commits"],
            }

    if as_json:
        output_data_as_json(payload, console)
        return
    if stat:
        table = Table("change", "file")
        for f in payload["added"]:
            table.add_row("added", escape(f))
        for f in payload["modified"]:
            table.add_row("modified", escape(f))
        for f in payload["removed"]:
            table.add_row("removed", escape(f))
        if table.row_count:
            console.print(table)
        else:
            console.print("No code differences found.")
        return
    diff_text = payload.get("diff")
    if not isinstance(diff_text, str) or not diff_text.strip():
        console.print("No code differences found.")
        return
    console.print(escape(diff_text))


@app.command("pull", epilog=PULL_JSON_HELP)
def pull_code(
    run_id: str = typer.Argument(..., help="The run's id."),
    directory: Path = typer.Option(
        Path("."), "--dir", "-d", help="Local checkout directory to pull mutated code/ into."
    ),
    branch: Optional[str] = typer.Option(
        None,
        "--branch",
        help="Create/switch to this git branch in --dir before writing pulled files.",
    ),
    patch_file: Optional[Path] = typer.Option(
        None,
        "--patch",
        help="Write a unified diff patch file instead of modifying files in --dir.",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        "-f",
        help="Overwrite files even if the local git working tree has uncommitted changes.",
    ),
    output: str = typer.Option("table", "--output", "-o", help="table or json"),
) -> None:
    """Pull mutated in-run `code/` from a snapshot back into a local checkout or patch file."""
    validate_output_format(output, console)
    as_json = output == "json"
    dest_dir = directory.resolve()

    if patch_file is None and not force and is_git_dirty(dest_dir):
        _fail(
            ValueError(
                f"{dest_dir} has uncommitted git changes. Commit/stash them, pass --patch to "
                "export a diff, or pass --force to overwrite."
            )
        )

    with tempfile.TemporaryDirectory(prefix="prime-pipelines-pull-") as tmp_root:
        archive, _meta = _download_snapshot_file(run_id, Path(tmp_root))
        code_dir = Path(tmp_root) / "code"
        extracted = extract_subfolder_from_tar(archive, code_dir, "code", include_git=False)
        if not extracted:
            _fail(APIError("this run's snapshot contains no code/ checkout"))

        if patch_file is not None:
            result = diff_directories(dest_dir, code_dir, from_label="a", to_label="b")
            try:
                patch_file.parent.mkdir(parents=True, exist_ok=True)
                patch_file.write_text(result["diff"], encoding="utf-8")
            except OSError as error:
                _fail(APIError(f"writing {patch_file}: {error.strerror or error}"))
            payload = {
                "run_id": run_id,
                "dir": str(dest_dir),
                "added": result["added"],
                "modified": result["modified"],
                "removed": result["removed"],
                "patch": str(patch_file),
            }
            if as_json:
                output_data_as_json(payload, console)
                return
            console.print(
                f"Wrote patch to {escape(str(patch_file))} "
                f"(+{len(result['added'])} ~{len(result['modified'])} -{len(result['removed'])})."
            )
            return

        if branch is not None:
            try:
                checkout_git_branch(dest_dir, branch)
            except ValueError as error:
                _fail(error)
        changes = sync_code_directory(code_dir, dest_dir)

    payload = {
        "run_id": run_id,
        "dir": str(dest_dir),
        **changes,
    }
    if branch is not None:
        payload["branch"] = branch
    if as_json:
        output_data_as_json(payload, console)
        return
    branch_note = f" on branch {escape(branch)}" if branch else ""
    console.print(
        f"Pulled code/ from run [bold]{escape(run_id)}[/bold] into "
        f"{escape(str(dest_dir))}{branch_note} "
        f"(+{len(changes['added'])} ~{len(changes['modified'])} -{len(changes['removed'])})."
    )


@app.command("publish", epilog=PUBLISH_JSON_HELP)
def publish_run_code(
    run_id: str = typer.Argument(..., help="The run's id whose mutated code/ to publish."),
    version: Optional[str] = typer.Option(
        None,
        "--version",
        help="Target Hub version to publish (default: auto-bump patch version 0.1.x -> 0.1.y).",
    ),
    dev: bool = typer.Option(
        False, "--dev", help="Publish as an ephemeral .dev version instead of bumping patch."
    ),
    owner: Optional[str] = typer.Option(
        None, "--owner", "-o", help="Owner slug (user or team) to publish under."
    ),
    team: Optional[str] = typer.Option(None, "--team", "-t", help="Team slug to publish under."),
    visibility: Optional[str] = typer.Option(
        None, "--visibility", "-v", help="Visibility of a new package: PUBLIC or PRIVATE."
    ),
    output: str = typer.Option("table", "--output", help="Output format: table or json"),
) -> None:
    """Publish a run's mutated in-run `code/` directly as a new Environments Hub release."""
    validate_output_format(output, console)
    as_json = output == "json"
    if version is not None and dev:
        _fail(ValueError("Pass either --version or --dev, not both"))
    if visibility is not None and visibility.strip().lower() not in ("public", "private"):
        _fail(ValueError("--visibility must be PUBLIC or PRIVATE"))
    if not owner and team and validate_team_id(team.strip()):
        _fail(
            ValueError(
                f"--team takes a team slug here, and {team.strip()!r} is a team ID. "
                "`prime teams list` shows your teams' slugs."
            )
        )

    with tempfile.TemporaryDirectory(prefix="prime-pipelines-publish-") as tmp_root:
        archive, _meta = _download_snapshot_file(run_id, Path(tmp_root))
        code_dir = Path(tmp_root) / "code"
        extracted = extract_subfolder_from_tar(archive, code_dir, "code", include_git=False)
        if not extracted:
            _fail(APIError("this run's snapshot contains no code/ checkout"))
        name, previous_version, project = _read_project_meta(code_dir)
        target_version = (
            version.strip()
            if version is not None
            else dev_version(previous_version)
            if dev
            else bump_patch_version(previous_version)
        )
        if not target_version:
            _fail(ValueError("--version cannot be empty"))
        try:
            update_pyproject_version(code_dir / "pyproject.toml", target_version)
        except (OSError, ValueError) as error:
            _fail(error)
        try:
            pushed = _publish_dir_once(
                code_dir,
                name=name,
                version=target_version,
                description=str(project.get("description", "")),
                owner=owner,
                team_slug=team,
                configured_team=None,
                visibility=visibility,
                as_json=as_json,
            )
        except PushError as error:
            _fail(error)
        except HubAPIError as error:
            print_push_error(console, error)
            raise typer.Exit(1)
        except (APIError, OSError) as error:
            _fail(error)

    payload = {"run_id": run_id, "previous_version": previous_version, **pushed}
    if as_json:
        output_data_as_json(payload, console)
        return
    console.print(
        f"[green]✓ Published {escape(pushed['reference'])}[/green] "
        f"(from run {escape(run_id)}, {escape(previous_version)} → {escape(pushed['version'])})"
    )
    console.print(f"Run it with: {shlex.join(['prime', 'pipelines', 'run', pushed['reference']])}")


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


@app.command("outputs", epilog=OUTPUTS_JSON_HELP)
def outputs(
    run_id: str = typer.Argument(..., help="The run's id."),
    directory: Path = typer.Option(Path("."), "--dir", "-d", help="Where to save them."),
    node: Optional[str] = typer.Option(
        None, "--node", help="Download only outputs from this node folder."
    ),
    everything: bool = typer.Option(
        False,
        "--all",
        help="Download everything the run saved instead, as one .tar.gz: its state, history, "
        "traces and artifacts, and under code/ its copy of the package's code, with the commits "
        "made on its machine. It is saved when a launch ends, on a stop, and while the machine "
        "idles.",
    ),
    output: str = typer.Option("table", "--output", "-o", help="table or json"),
) -> None:
    """Download the files a run wrote to its outputs, each into the folder it was written to.
    With --all, everything the run saved, as one archive."""
    validate_output_format(output, console)
    as_json = output == "json"
    if everything:
        _snapshot(run_id, directory, as_json=as_json)
        return
    client = APIClient()
    listed = _run(run_id).get("outputs") or []
    if node is not None:
        listed = [out for out in listed if str(out.get("node")) == node]
    if not listed:
        if as_json:
            output_data_as_json({"run_id": run_id, "files": []}, console)
            return
        console.print("This run has no outputs yet.")
        return
    try:
        base = directory.resolve()
    except (OSError, RuntimeError) as error:
        # A symlink loop in the path is a RuntimeError before Python 3.13.
        _fail(APIError(f"can't save to {directory}: {error}"))
    # The files saved so far, as the filesystem knows them.
    saved: set[tuple[int, int]] = set()
    downloaded_files: List[dict[str, Any]] = []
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
        downloaded_files.append(
            {
                "node": parts[0],
                "name": parts[1],
                "bytes": target.stat().st_size,
                "path": str(target),
            }
        )
        if not as_json:
            console.print(f"Saved {escape(str(target))}")
    if as_json:
        output_data_as_json({"run_id": run_id, "files": downloaded_files}, console)


@app.command("traces", epilog=TRACES_JSON_HELP)
def traces(
    run_id: str = typer.Argument(..., help="The run's id."),
    job: Optional[str] = typer.Option(None, "--job", help="Inspect traces for one job id."),
    nodes: bool = typer.Option(False, "--nodes", help="List trace nodes from the live board."),
    directory: Optional[Path] = typer.Option(
        None,
        "--dir",
        "-d",
        help="Download and extract saved trace files from the run snapshot into this folder.",
    ),
    output: str = typer.Option("table", "--output", "-o", help="table or json"),
) -> None:
    """Inspect live run traces via the board, or extract saved traces from the run snapshot."""
    validate_output_format(output, console)
    as_json = output == "json"
    if directory is not None:
        dest = directory.resolve()
        with tempfile.TemporaryDirectory(prefix="prime-pipelines-traces-") as tmp_root:
            archive, _meta = _download_snapshot_file(run_id, Path(tmp_root))
            files = extract_subfolder_from_tar(archive, dest, "traces", include_git=False)
        if as_json:
            output_data_as_json({"run_id": run_id, "dir": str(dest), "files": files}, console)
            return
        if not files:
            console.print("No saved traces found in this run's snapshot.")
            return
        console.print(f"Extracted {len(files)} trace file(s) into {escape(str(dest))}.")
        return

    method = "traceNodes" if nodes else "trace"
    args: List[Any] = [job] if (job and not nodes) else []
    result = _board_call(run_id, method, args)
    if as_json:
        output_data_as_json({"run_id": run_id, "method": method, "result": result}, console)
        return
    _print_result(result)


@app.command("stop", epilog=STOP_JSON_HELP)
def stop(
    run_id: str = typer.Argument(..., help="The run's id."),
    drain: bool = typer.Option(
        False,
        "--drain",
        help="Let running work finish: the run starts nothing new, then ends.",
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip the confirmation."),
    output: str = typer.Option("table", "--output", "-o", help="table or json"),
) -> None:
    """Stop a run. What's running gets a short grace period, the run's files are saved, then its
    runner and every sandbox it started end. Evaluations and training it started end at once.
    With --drain, the run ends once what's running has finished. An idle run has nothing running
    and ends at once."""
    validate_output_format(output, console)
    as_json = output == "json"
    question = (
        f"Wind down run {run_id}? It starts no new work and ends once what's running finishes."
        if drain
        else f"Stop run {run_id}? What's running gets a short grace period and the run's files "
        "are saved, then its runner and every sandbox it started end."
    )
    if not confirm_or_skip(question, yes, err=as_json):
        (get_console(stderr=True) if as_json else console).print("Cancelled.")
        raise typer.Exit(0)
    if drain:
        seq = _control(run_id, {"type": "drain"})
        if as_json:
            output_data_as_json({"run_id": run_id, "seq": seq, "control": "drain"}, console)
            return
        console.print(f"Sent (control {seq}). The run ends once what's running finishes.")
        return
    try:
        stopped = APIClient().post(f"/pipelines/runs/{quote(run_id, safe='')}/stop")
    except APIError as error:
        _fail(error)
    if as_json:
        output_data_as_json(stopped, console)
        return
    _summary(stopped)


_LIVE_RUN = re.compile(r"Run (\S+) of this pipeline is still running")


@app.command("delete", epilog=DELETE_JSON_HELP)
def delete(
    pipeline: str = typer.Argument(..., help="The pipeline's id."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip the confirmation."),
    output: str = typer.Option("table", "--output", "-o", help="table or json"),
) -> None:
    """Delete a pipeline with its versions, its runs and their outputs. Stop its live runs
    first."""
    validate_output_format(output, console)
    as_json = output == "json"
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
    if not confirm_or_skip(question, yes, err=as_json):
        (get_console(stderr=True) if as_json else console).print("Cancelled.")
        raise typer.Exit(0)
    try:
        # Longer than a read: every output file is deleted before the pipeline is.
        gone = client.request("DELETE", path, timeout=120)
    except APIError as error:
        if live := _LIVE_RUN.search(str(error)):
            stop_cmd = shlex.join(["prime", "pipelines", "stop", live.group(1)])
            _fail(APIError(f"{error} Stop it with: {stop_cmd}"))
        _fail(error)
    if as_json:
        output_data_as_json(gone, console)
        return
    console.print(
        f"Deleted pipeline [bold]{escape(gone['name'])}[/bold] ({escape(gone['id'])}) "
        f"with {gone['runs']} run{'' if gone['runs'] == 1 else 's'}."
    )
