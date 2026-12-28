import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from datetime import datetime

# Wheel METADATA files use RFC 822 format (PEP 566), same as email headers
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import httpx
import typer
from rich.table import Table
from rich.text import Text

from ..client import APIClient, APIError
from ..core import is_http_status
from ..utils import (
    PlainTyper,
    get_console,
    json_output_help,
    output_data_as_json,
    validate_output_format,
)
from ..utils.env_metadata import find_environment_metadata
from ..utils.environment_runtime import (
    VERIFIERS_V0,
    VERIFIERS_V1,
    classify_runtime_from_metadata,
    parse_runtime_option,
)
from ..utils.formatters import format_file_size
from ..utils.hub import HubAPIError, HubClient, ReleaseRequest, publish_release, sha256_of
from ..utils.hub_components import detect_components
from ..utils.hub_netrc import hub_credentials_env
from ..utils.package_archive import (  # noqa: F401 (re-exported for callers and tests)
    _add_file_to_archive,
    _collect_archive_files,
    compute_content_hash,
    should_include_directory_in_archive,
    should_include_file_in_archive,
)
from ..utils.package_push import (
    PushError,
    build_wheel,
    check_name_matches_distribution,
    hub_names,
    print_push_error,
    requires_dist_of,
    resolve_owner,
    wheel_distribution,
    write_source,
)
from ..utils.prompt import (
    any_provided,
    prompt_for_value,
    require_selection,
    validate_env_var_name,
)
from ..utils.time_utils import format_time_ago, iso_timestamp
from ..utils.workspace_python import resolve_workspace_python

app = PlainTyper(help="Manage verifiers environments", no_args_is_help=True)
console = get_console()

# Constants
MAX_FILES_TO_SHOW = 10
DEFAULT_HASH_LENGTH = 8
DEFAULT_LIST_LIMIT = 20
MAX_TARBALL_SIZE_LIMIT = 250 * 1024 * 1024  # 250MB

# Action subcommand app
action_app = PlainTyper(
    help="Removed: the Environments Hub no longer runs Environment Actions.",
    no_args_is_help=True,
)
app.add_typer(action_app, name="action", rich_help_panel="Manage", hidden=True, deprecated=True)

_ACTIONS_REMOVED_NOTE = (
    "[yellow]Environment Actions were removed from the Environments Hub.[/yellow] "
    "Pushed environments no longer run CI, so there is no action status to show. "
    "See https://docs.primeintellect.ai/tutorials-environments/environments"
)

# Secret subcommand app
secret_app = PlainTyper(help="Manage environment secrets", no_args_is_help=True)
app.add_typer(secret_app, name="secret", rich_help_panel="Manage")

# Variable subcommand app
var_app = PlainTyper(help="Manage environment variables", no_args_is_help=True)
app.add_typer(var_app, name="var", rich_help_panel="Manage")

ENV_LIST_JSON_HELP = json_output_help(
    ".environments[] = {environment, description, visibility, version, stars, updated_at, tags[]?}",
    ".total = number",
    ".page = number",
    ".per_page = number",
)

ENV_STATUS_JSON_HELP = json_output_help(
    ". = {name, description?, visibility, latest_version?}",
    ".latest_version? = {semantic_version?, content_hash?, created_at?}",
)

ENV_INSPECT_JSON_HELP = json_output_help(
    ". = {kind, path, version_id, entry?, entries[]?, content?, truncated, total_bytes?}",
    ".entry? = {name, path, is_directory, size?, modified_at?, content_hash?}",
    ".entries[] = {name, path, is_directory, size?, modified_at?, content_hash?}",
)

ENV_SECRET_LIST_JSON_HELP = json_output_help(
    ".secrets[] = {id, name, source, description?, createdAt, updatedAt?}",
)

ENV_SECRET_DETAIL_JSON_HELP = json_output_help(
    ". = {id, name, source, description?, value?, createdAt, updatedAt?}",
)

ENV_SECRET_LINK_JSON_HELP = json_output_help(
    ". = {id, secretId, secretName, environmentId, createdAt}",
)

ENV_VAR_LIST_JSON_HELP = json_output_help(
    ".variables[] = {id, name, value, description?, createdAt, updatedAt?}",
)

ENV_VAR_DETAIL_JSON_HELP = json_output_help(
    ". = {id, name, value, description?, createdAt, updatedAt?}",
)


def _uv_pip_command(subcommand: str, *args: str) -> List[str]:
    """Run uv pip against the workspace interpreter."""
    return ["uv", "pip", subcommand, "--python", resolve_workspace_python(), *args]


def _parse_environment_slug(environment: str) -> Tuple[str, str]:
    """Parse owner/name from an environment slug.

    Args:
        environment: Environment slug in format 'owner/name'

    Returns:
        Tuple of (owner, name)

    Raises:
        typer.Exit: If the slug is invalid
    """
    if "/" not in environment:
        console.print(f"[red]Invalid environment format: {environment}[/red]")
        console.print("[dim]Use format: owner/environment-name[/dim]")
        raise typer.Exit(1)

    parts = environment.split("/", 1)
    if len(parts) != 2 or not parts[0] or not parts[1]:
        console.print(f"[red]Invalid environment format: {environment}[/red]")
        console.print("[dim]Use format: owner/environment-name[/dim]")
        raise typer.Exit(1)

    return parts[0], parts[1]


def _resolve_environment(environment: Optional[str]) -> Tuple[str, str]:
    """Resolve environment slug from argument or auto-detect from current directory."""
    if environment:
        return _parse_environment_slug(environment)

    metadata = find_environment_metadata()
    if metadata:
        owner = metadata.get("owner")
        name = metadata.get("name")
        if owner and name:
            console.print(f"[dim]Using environment: {owner}/{name}[/dim]")
            return owner, name

    console.print(
        "[red]Error: No environment specified and none detected in current directory[/red]"
    )
    raise typer.Exit(1)


def _environment_actions_removed() -> None:
    console.print(_ACTIONS_REMOVED_NOTE)
    raise typer.Exit(1)


_IGNORE_LEGACY_FLAGS = {"allow_extra_args": True, "ignore_unknown_options": True}


@action_app.command("list", hidden=True, deprecated=True, context_settings=_IGNORE_LEGACY_FLAGS)
def actions_list(
    environment: str = typer.Argument(
        ...,
        help="Environment slug (e.g., 'owner/environment-name')",
    ),
) -> None:
    """Removed: the Hub no longer runs Environment Actions."""
    _environment_actions_removed()


@action_app.command("logs", hidden=True, deprecated=True, context_settings=_IGNORE_LEGACY_FLAGS)
def actions_logs(
    environment: str = typer.Argument(
        ...,
        help="Environment slug (e.g., 'owner/environment-name')",
    ),
    action_id: Optional[str] = typer.Argument(None, help="Action/job ID"),
) -> None:
    """Removed: the Hub no longer runs Environment Actions."""
    _environment_actions_removed()


@action_app.command("retry", hidden=True, deprecated=True, context_settings=_IGNORE_LEGACY_FLAGS)
def actions_retry(
    environment: str = typer.Argument(
        ...,
        help="Environment slug (e.g., 'owner/environment-name')",
    ),
    action_id: Optional[str] = typer.Argument(None, help="Action ID"),
) -> None:
    """Removed: the Hub no longer runs Environment Actions."""
    _environment_actions_removed()


def display_upstream_environment_info(
    env_path: Optional[Path] = None, environment_name: Optional[str] = None
) -> bool:
    """Display the upstream environment name if metadata exists.

    Checks the provided path (or current directory) for environment metadata
    and displays "Using upstream environment {owner}/{name}" if found.

    If environment_name is provided, also checks ./environments/{module_name} as a fallback.

    Args:
        env_path: Path to check for metadata (defaults to current directory)
        environment_name: Optional environment name to check in ./environments/{module_name}
    """
    # Determine module_name if environment_name is provided
    module_name = None
    if environment_name:
        module_name = environment_name.replace("-", "_")

    # Search for environment metadata in common locations
    env_metadata = find_environment_metadata(
        env_name=environment_name,
        env_path=env_path,
        module_name=module_name,
    )

    if env_metadata and env_metadata.get("owner") and env_metadata.get("name"):
        owner = env_metadata.get("owner")
        env_name = env_metadata.get("name")
        console.print(f"[dim]Using upstream environment {owner}/{env_name}[/dim]\n")
        return True
    else:
        console.print("[dim]No upstream environment found.[/dim]\n")
        return False


def _environment_ref(
    owner: Any,
    name: Any,
    *,
    environment_id: Any = None,
    version: Any = None,
) -> Dict[str, str]:
    if not owner or not name:
        return {}
    ref = {"owner": str(owner), "name": str(name)}
    if environment_id is not None:
        ref["environment_id"] = str(environment_id)
    if version is not None:
        ref["version"] = str(version)
    return ref


def _environment_fork_chain(
    metadata: Dict[str, Any],
    upstream: Dict[str, str] | None = None,
) -> List[Dict[str, str]]:
    chain: List[Dict[str, str]] = []
    for value in metadata.get("fork_chain") or ():
        if isinstance(value, dict):
            ref = _environment_ref(
                value.get("owner"),
                value.get("name"),
                environment_id=value.get("environment_id"),
                version=value.get("version"),
            )
            if ref:
                chain.append(ref)
    if isinstance(metadata.get("origin"), dict):
        origin = metadata["origin"]
        ref = _environment_ref(
            origin.get("owner"),
            origin.get("name"),
            environment_id=origin.get("environment_id"),
            version=origin.get("version"),
        )
        if ref:
            chain.insert(0, ref)
    if upstream:
        chain.append(upstream)

    deduped: List[Dict[str, str]] = []
    seen: set[Tuple[str, str, str, str]] = set()
    for ref in chain:
        key = (
            ref.get("owner", ""),
            ref.get("name", ""),
            ref.get("environment_id", ""),
            ref.get("version", ""),
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(ref)
    return deduped


def _environment_push_metadata(
    existing_metadata: Dict[str, Any],
    *,
    environment_id: str,
    owner: str,
    name: str,
    version: Any,
    pushed_at: str,
    wheel_sha256: str,
) -> Dict[str, Any]:
    old_owner = existing_metadata.get("owner")
    old_name = existing_metadata.get("name")
    upstream_changed = bool(existing_metadata and (old_owner != owner or old_name != name))
    old_upstream = _environment_ref(
        old_owner,
        old_name,
        environment_id=existing_metadata.get("environment_id"),
        version=existing_metadata.get("version"),
    )
    fork_chain = _environment_fork_chain(
        existing_metadata,
        old_upstream if upstream_changed else None,
    )
    existing_forked_from: Dict[str, str] = {}
    if isinstance(existing_metadata.get("forked_from"), dict):
        forked_from = existing_metadata["forked_from"]
        existing_forked_from = _environment_ref(
            forked_from.get("owner"),
            forked_from.get("name"),
            environment_id=forked_from.get("environment_id"),
            version=forked_from.get("version"),
        )
    stale_fork_keys = {"forked_from", "origin", "fork_chain"}
    metadata = {
        key: value for key, value in existing_metadata.items() if key not in stale_fork_keys
    } | {
        "environment_id": environment_id,
        "owner": owner,
        "name": name,
        "pushed_at": pushed_at,
        "wheel_sha256": wheel_sha256,
    }
    if version is not None:
        metadata["version"] = version
    if fork_chain:
        metadata["origin"] = fork_chain[0]
        metadata["fork_chain"] = fork_chain
    if upstream_changed and old_upstream:
        metadata["forked_from"] = old_upstream
    elif existing_forked_from:
        metadata["forked_from"] = existing_forked_from
    return metadata


def _print_env_inspect_examples(owner: str, name: str, version: str) -> None:
    """Print inspect commands for an environment version."""
    console.print("[bold yellow]Inspect[/bold yellow]")
    console.print(f"  [green]$[/green] prime env inspect {owner}/{name}@{version}")
    console.print(f"  [green]$[/green] prime env inspect {owner}/{name}@{version} README.md")


@app.command("list", rich_help_panel="Explore", epilog=ENV_LIST_JSON_HELP)
def list_cmd(
    num: int = typer.Option(DEFAULT_LIST_LIMIT, "--num", "-n", help="Items per page"),
    page: int = typer.Option(1, "--page", "-p", help="Page number"),
    owner: Optional[str] = typer.Option(None, "--owner", help="Filter by owner name"),
    visibility: Optional[str] = typer.Option(
        None, "--visibility", help="Filter by visibility (PUBLIC/PRIVATE)"
    ),
    output: str = typer.Option("table", "--output", help="Output format: table or json"),
    search: Optional[str] = typer.Option(
        None, "--search", "-s", help="Search by name or description"
    ),
    tag: Optional[List[str]] = typer.Option(None, "--tag", "-t", help="Filter by tag (repeatable)"),
    action_status: Optional[str] = typer.Option(
        None,
        "--action-status",
        hidden=True,
        help="Deprecated: Environment Actions were removed; this filter is ignored.",
    ),
    sort: str = typer.Option(
        "created_at", "--sort", help="Sort by: name, created_at, updated_at, stars"
    ),
    order: str = typer.Option("desc", "--order", help="Sort order: asc, desc"),
    show_actions: bool = typer.Option(
        False,
        "--show-actions",
        hidden=True,
        help="Deprecated: Environment Actions were removed; this flag is ignored.",
    ),
    starred: bool = typer.Option(
        False, "--starred", help="Filter to only environments you have starred"
    ),
    mine: bool = typer.Option(
        False, "--mine", help="Filter to only your own environments (personal + team)"
    ),
) -> None:
    """List environments from the hub.

    Shows all public environments plus the private environments you have
    access to. Requires 'prime login'. Use --starred or --mine to filter.

    \b
    Examples:
        prime env list                       # All public environments
        prime env list --starred             # Your starred environments
        prime env list --mine                # Your own environments
        prime env list --search "math"       # Search by name/description
        prime env list --sort stars          # Sort by most starred
    """
    validate_output_format(output, console)

    if num < 1 or page < 1:
        console.print("[red]Error:[/red] --num and --page must be at least 1")
        raise typer.Exit(1)

    # Validate sort and order
    if sort not in ("name", "created_at", "updated_at", "stars"):
        console.print(
            "[red]Error: --sort must be one of: name, created_at, updated_at, stars[/red]"
        )
        raise typer.Exit(1)
    if order.lower() not in ("asc", "desc"):
        console.print("[red]Error: --order must be one of: asc, desc[/red]")
        raise typer.Exit(1)

    try:
        client = APIClient()

        offset = (page - 1) * num
        params: Dict[str, Any] = {
            "include_teams": True,
            "limit": num,
            "offset": offset,
            "sort_by": sort,
            "sort_order": order,
        }
        if owner:
            params["owner"] = owner
        if visibility:
            params["visibility"] = visibility
        if search:
            params["search"] = search
        if tag:
            params["tags"] = tag
        if (show_actions or action_status) and output != "json":
            console.print(_ACTIONS_REMOVED_NOTE)
        if starred:
            params["starred_only"] = True
        if mine:
            params["mine_only"] = True

        result = client.get("/environmentshub/", params=params)

        environments = result.get("data", result.get("environments", []))
        total = result.get("total_count", result.get("total", 0))

        if not environments:
            if output == "json":
                output_data_as_json(
                    {"environments": [], "total": 0, "page": page, "per_page": num}, console
                )
            elif page > 1:
                console.print("[yellow]No more results.[/yellow]")
            else:
                console.print("No environments found.", style="yellow")
            return

        if output == "json":
            # Format environments for JSON output
            env_data = []
            for env in environments:
                owner_name = env["owner"]["name"]
                env_name = env["name"]
                env_entry = {
                    "environment": f"{owner_name}/{env_name}",
                    "description": env.get("description", ""),
                    "visibility": env.get("visibility", ""),
                    "version": env.get("latest_version"),
                    "stars": env.get("stars", 0),
                    "updated_at": env.get("updated_at"),
                }
                if env.get("tags"):
                    env_entry["tags"] = env.get("tags")
                env_data.append(env_entry)

            output_data = {
                "environments": env_data,
                "total": total,
                "page": page,
                "per_page": num,
            }
            output_data_as_json(output_data, console)
        else:
            # Table output
            table = Table(title=f"Environments (Total: {total})")
            table.add_column("Environment", style="cyan")
            table.add_column("Description", style="green")
            table.add_column("Version", style="blue")
            table.add_column("Stars", style="yellow", justify="right")
            table.add_column("Updated", style="dim")

            for env in environments:
                owner_name = env["owner"]["name"]
                env_name = env["name"]
                env_id = f"{owner_name}/{env_name}"
                description = env.get("description", "")
                version = env.get("latest_version") or "-"
                stars = str(env.get("stars", 0))
                updated_at = env.get("updated_at", "")
                if updated_at:
                    # Format as short date
                    try:
                        dt = datetime.fromisoformat(updated_at.replace("Z", "+00:00"))
                        updated_at = dt.strftime("%Y-%m-%d")
                    except (ValueError, AttributeError):
                        pass

                table.add_row(env_id, description, version, stars, updated_at)

            console.print(table)

            if total > page * num:
                console.print(
                    f"\n[yellow]Showing page {page} of results. "
                    f"Use --page {page + 1} to see more.[/yellow]"
                )
            else:
                console.print(f"\n[dim]Total: {total} environment(s)[/dim]")

    except APIError as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)
    except Exception as e:
        console.print(f"[red]Unexpected error: {e}[/red]")
        raise typer.Exit(1)


@app.command("status", rich_help_panel="Explore", epilog=ENV_STATUS_JSON_HELP)
def status_cmd(
    env_id: str = typer.Argument(..., help="Environment ID (owner/name)"),
    output: str = typer.Option("table", "--output", help="Output format: table or json"),
) -> None:
    """Show an environment's visibility and latest version.

    \b
    Examples:
        prime env status owner/my-env
        prime env status owner/my-env --output json
    """
    validate_output_format(output, console)

    # Parse env_id
    owner_name, env_name = _parse_environment_slug(env_id)

    try:
        client = APIClient()

        result = client.get(
            f"/environmentshub/{owner_name}/{env_name}/status",
        )

        data = result.get("data", result)

        if output == "json":
            output_data_as_json(data, console)
        else:
            # Header
            env_display_name = data.get("name", env_name)
            console.print(f"\n[bold cyan]Environment:[/bold cyan] {owner_name}/{env_display_name}")
            if data.get("description"):
                console.print(f"[dim]Description:[/dim] {data['description']}")
            console.print(f"[dim]Visibility:[/dim] {data.get('visibility', 'UNKNOWN')}")

            # Latest Version section
            console.print("\n[bold]Latest Version:[/bold]")
            latest_version = data.get("latest_version")
            if latest_version:
                content_hash = latest_version.get("content_hash") or ""
                version_str = latest_version.get("semantic_version") or content_hash[:8]
                console.print(f"  Version: {version_str}")
                console.print(f"  Hash: {(latest_version.get('content_hash') or '-')[:12]}")
                created_at = latest_version.get("created_at")
                console.print(f"  Created: {format_time_ago(created_at)}")
            else:
                console.print("  [dim]No versions found[/dim]")

            console.print()

    except APIError as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)
    except Exception as e:
        console.print(f"[red]Unexpected error: {e}[/red]")
        raise typer.Exit(1)


def _resolve_push_environment_path(path: Optional[str], env_id: Optional[str]) -> Path:
    """Resolve the local environment directory for `prime env push`."""
    if env_id:
        env_folder = env_id.split("/")[-1].replace("-", "_")
        parent = Path(path) if path else Path("./environments")
        return (parent / env_folder).resolve()

    return Path(path or ".").resolve()


def _resolve_pull_environment_path(target: Optional[str], env_name: str) -> Path:
    """Resolve the local target directory for `prime env pull`."""
    if target:
        return Path(target)

    env_folder = env_name.replace("-", "_")
    cwd = Path.cwd()
    parent = cwd / "environments" if (cwd / "environments").is_dir() else cwd
    return parent / env_folder


_FRAMEWORKS = {VERIFIERS_V0: "v0", VERIFIERS_V1: "v1"}


def _declared_components(env_path: Path, distribution: str) -> List[Dict[str, str]]:
    """Detect the v1 components the package exports, and say what was found."""
    detected = detect_components(env_path, distribution)
    for kind, names in detected.ambiguous.items():
        console.print(
            f"[yellow]Not declaring a {kind}: __all__ exports {len(names)} "
            f"({', '.join(names)}), and a release declares one.[/yellow]"
        )
    if detected.components:
        exports = ", ".join(f"{item['kind']} {item['name']}" for item in detected.components)
        console.print(f"Exports: {exports}")
    elif not detected.found_exports:
        console.print(
            "[dim]No __all__ found in the package's module, so no components are "
            "declared; the Hub lists them once it indexes the release.[/dim]"
        )
    return detected.components


def _save_push_metadata(
    env_path: Path, *, package_id: str, owner: str, name: str, version: Any, wheel_sha256: str
) -> None:
    """Record where the package was pushed in .prime/.env-metadata.json."""
    prime_dir = env_path / ".prime"
    prime_dir.mkdir(exist_ok=True)
    metadata_path = prime_dir / ".env-metadata.json"

    # Environments pulled or pushed by older CLIs kept this file at the root.
    old_metadata_path = env_path / ".env-metadata.json"
    migration_failed = False
    if old_metadata_path.exists() and not metadata_path.exists():
        try:
            old_metadata_path.rename(metadata_path)
            console.print("[dim]Migrated environment metadata from root to .prime/ subfolder[/dim]")
        except OSError as e:
            migration_failed = True
            console.print(
                f"[yellow]Warning: Could not migrate old .env-metadata.json "
                f"file to .prime/ subfolder: {e}[/yellow]"
            )
    elif old_metadata_path.exists() and metadata_path.exists():
        try:
            old_metadata_path.unlink()
        except OSError:
            console.print("[yellow]Warning: Could not remove old .env-metadata.json[/yellow]")

    existing_metadata: Dict[str, Any] = {}
    source = metadata_path if metadata_path.exists() else None
    if source is None and migration_failed and old_metadata_path.exists():
        source = old_metadata_path
    if source is not None:
        try:
            existing_metadata = json.loads(source.read_text())
        except (json.JSONDecodeError, OSError) as e:
            console.print(f"[yellow]Warning: Could not read existing metadata: {e}[/yellow]")

    env_metadata = _environment_push_metadata(
        existing_metadata,
        environment_id=package_id,
        owner=owner,
        name=name,
        version=version,
        pushed_at=datetime.now().isoformat(),
        wheel_sha256=wheel_sha256,
    )
    metadata_path.write_text(json.dumps(env_metadata, indent=2))

    verb = (
        "Updated environment metadata in "
        if existing_metadata
        else "Saved environment metadata to "
    )
    message = Text(verb, style="dim")
    message.append(str(metadata_path), style="dim")
    console.print(message)
    if env_metadata.get("forked_from"):
        upstream_message = Text("Upstream set to ", style="dim")
        upstream_message.append(f"{owner}/{name}", style="dim")
        console.print(upstream_message)


@app.command(rich_help_panel="Manage")
def push(
    env_id: Optional[str] = typer.Argument(
        None,
        help="Optional environment ID used as the local folder name (hyphens map to underscores)",
    ),
    path: Optional[str] = typer.Option(
        None,
        "--path",
        "-p",
        help=(
            "Path to environment directory. Defaults to '.' without env_id, "
            "or './environments' as the parent directory with env_id."
        ),
    ),
    name: Optional[str] = typer.Option(
        None,
        "--name",
        "-n",
        help=(
            "Override environment name (defaults to pyproject.toml name); it must be "
            "the same name, up to case and '-' vs '_'"
        ),
    ),
    owner: Optional[str] = typer.Option(
        None,
        "--owner",
        "-o",
        help="Owner slug (user or team) to push to (for collaborators with write access)",
    ),
    team: Optional[str] = typer.Option(
        None,
        "--team",
        "-t",
        help="Team slug for team ownership (uses config team_id if not provided)",
    ),
    visibility: Optional[str] = typer.Option(
        None,
        "--visibility",
        "-v",
        help="Visibility of a new environment (PUBLIC/PRIVATE); defaults to the team's default",
    ),
    runtime: Optional[str] = typer.Option(
        None,
        "--runtime",
        help=(
            "Verifiers API the package targets: v0 or v1. Defaults to the package's "
            "verifiers requirement (a lower bound of 0.2.0 or newer means v1)."
        ),
    ),
    auto_bump: bool = typer.Option(
        False, "--auto-bump", help="Automatically bump patch version before push"
    ),
    rc: bool = typer.Option(False, "--rc", help="Bump or create a .rc pre-release (rc0 -> rc1)"),
    post: bool = typer.Option(
        False,
        "--post",
        help="Bump or create a .post release (post0 -> post1)",
    ),
) -> None:
    """Push environment to registry

    Publishes a new release through the Hub: the wheel and a source archive of
    the folder (honoring .gitignore). A version is published once. For a
    verifiers v1 package, the components its __all__ exports (taskset, harness,
    env, judges) are declared with the release.
    """

    try:
        declared_runtime = parse_runtime_option(runtime)
    except ValueError as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)

    if visibility is not None and visibility.strip().lower() not in ("public", "private"):
        console.print("[red]Error: --visibility must be PUBLIC or PRIVATE[/red]")
        raise typer.Exit(1)

    env_path = _resolve_push_environment_path(path, env_id)

    # Display upstream environment info if metadata exists
    display_upstream_environment_info(env_path)

    pyproject_path = env_path / "pyproject.toml"
    if not pyproject_path.exists():
        console.print("[red]Error: pyproject.toml not found[/red]")
        raise typer.Exit(1)

    try:
        pyproject_data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    except Exception as e:
        console.print(f"[red]Failed to parse pyproject.toml: {e}[/red]")
        raise typer.Exit(1)
    project_info = pyproject_data.get("project", {})

    env_name = name or project_info.get("name")
    if not env_name:
        console.print("[red]Error: No name found in pyproject.toml and no --name provided[/red]")
        raise typer.Exit(1)

    # Auto-bump version if requested
    if auto_bump or rc or post:
        if sum(bool(x) for x in (auto_bump, rc, post)) > 1:
            console.print("[red]Error: --auto-bump, --rc, and --post are mutually exclusive[/red]")
            raise typer.Exit(1)
        current_version = project_info.get("version")
        if not current_version:
            console.print("[red]Error: No version found in pyproject.toml for auto-bump[/red]")
            raise typer.Exit(1)
        if auto_bump:
            new_version = bump_version(current_version)
        elif rc:
            new_version = bump_rc_version(current_version)
        else:
            new_version = bump_post_version(current_version)
        console.print(f"Auto-bumping version: {current_version} → {new_version}")
        try:
            update_pyproject_version(pyproject_path, new_version)
            project_info = tomllib.loads(pyproject_path.read_text(encoding="utf-8")).get(
                "project", {}
            )
            console.print("[green]✓ Updated version in pyproject.toml[/green]")
        except Exception as e:
            console.print(f"[red]Failed to update version in pyproject.toml: {e}[/red]")
            raise typer.Exit(1)

    console.print(f"Environment name: {env_name}")

    version = project_info.get("version")
    if not version:
        console.print("[red]Error: No version found in pyproject.toml[/red]")
        raise typer.Exit(1)

    # Any Python file at the top, or a package folder.
    has_env_file = any(env_path.glob("*.py")) or any(
        (subdir / "__init__.py").exists() for subdir in env_path.iterdir() if subdir.is_dir()
    )
    if not has_env_file:
        console.print("[red]Error: No environment Python file found[/red]")
        raise typer.Exit(1)

    try:
        console.print(f"Building environment package at {env_path}...")
        wheel_path = build_wheel(env_path)
        distribution = wheel_distribution(wheel_path)
        check_name_matches_distribution(env_name, distribution)
        console.print(
            f"[green]✓ Built {wheel_path.name} ({wheel_path.stat().st_size:,} bytes)[/green]"
        )

        requires_dist = requires_dist_of(wheel_path)
        runtime_hint = declared_runtime or classify_runtime_from_metadata(
            requires_dist or project_info.get("dependencies", [])
        )
        if runtime_hint is None:
            console.print(
                "[yellow]No verifiers requirement found, so the Hub will list this "
                "package as Unclassified; pass --runtime v0|v1 to declare it.[/yellow]"
            )
        else:
            label = "verifiers v1" if runtime_hint == VERIFIERS_V1 else "legacy verifiers v0"
            source = "--runtime" if declared_runtime else "the verifiers requirement"
            console.print(f"Publishing as {label} (from {source})")

        components: List[Dict[str, str]] = []
        if runtime_hint == VERIFIERS_V1:
            components = _declared_components(env_path, distribution)

        metadata = {
            "description": project_info.get("description", ""),
            "tags": project_info.get("tags", []),
            "license": project_info.get("license", ""),
            "dependencies": project_info.get("dependencies", []),
            "python_requires": project_info.get("requires-python", ">=3.8"),
            "requires_dist": requires_dist,
        }

        api = APIClient()
        owner_slug = resolve_owner(api, owner=owner, team=team, configured_team=api.config.team_id)

        with tempfile.TemporaryDirectory(prefix="prime-push-") as out_dir:
            console.print("Creating source archive...")
            source_path = write_source(env_path, Path(out_dir), distribution, str(version))
            tarball_size = source_path.stat().st_size
            console.print(f"Source archive size: {format_file_size(tarball_size)}")
            if tarball_size > MAX_TARBALL_SIZE_LIMIT:
                console.print(
                    f"\n[yellow]⚠ Warning: Your tarball size "
                    f"({format_file_size(tarball_size)}) exceeds the recommended limit of "
                    f"{format_file_size(MAX_TARBALL_SIZE_LIMIT)}. Consider excluding large "
                    "data files, model weights or build artifacts with .gitignore.[/yellow]\n"
                )

            console.print("\nUploading to Prime Intellect Hub...")
            published = publish_release(
                HubClient(api),
                owner=owner_slug,
                names=hub_names(env_name),
                request=ReleaseRequest(
                    version=str(version),
                    source=source_path,
                    wheel=wheel_path,
                    metadata=metadata,
                    framework=_FRAMEWORKS.get(declared_runtime or ""),
                    components=components,
                ),
                visibility=visibility.strip().lower() if visibility else None,
                on_step=lambda message: console.print(f"[dim]{message}[/dim]"),
            )
    except PushError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1)
    except HubAPIError as e:
        print_push_error(console, e, bump_hint="Or pass --auto-bump, --rc or --post.")
        raise typer.Exit(1)
    except APIError as e:
        console.print(f"[red]API Error: {e}[/red]")
        raise typer.Exit(1)
    except OSError as e:
        console.print(f"[red]Push failed: {e}[/red]")
        raise typer.Exit(1)

    package = published.package
    owner_name = (package.get("owner") or {}).get("slug") or published.owner
    package_name = published.name
    release_version = published.release.get("version") or version
    if published.created_package:
        console.print(f"[green]✓ Created environment: {owner_name}/{package_name}[/green]")
    elif visibility and package.get("visibility") != visibility.strip().lower():
        console.print(
            f"[yellow]--visibility applies to new environments; {owner_name}/{package_name} "
            f"stays {package.get('visibility')}.[/yellow]"
        )
    console.print(
        f"\n[green]✓ Successfully pushed {owner_name}/{package_name}@{release_version}[/green]"
    )
    wheel_sha256 = sha256_of(wheel_path)
    console.print(f"Wheel: {wheel_path.name}")
    console.print(f"SHA256: {wheel_sha256}")

    try:
        _save_push_metadata(
            env_path,
            package_id=package["id"],
            owner=owner_name,
            name=package_name,
            version=project_info.get("version"),
            wheel_sha256=wheel_sha256,
        )
    except Exception as e:
        console.print(f"[yellow]Warning: Could not save environment metadata: {e}[/yellow]")

    frontend_url = api.config.frontend_url.rstrip("/")
    hub_url = f"{frontend_url}/dashboard/environments/{owner_name}/{package_name}"
    console.print("\n[cyan]View on Environments Hub:[/cyan]")
    console.print(f"  [link={hub_url}]{hub_url}[/link]")
    console.print("\n[cyan]Install with:[/cyan]")
    console.print(f"  prime env install {owner_name}/{package_name}")


@app.command(no_args_is_help=True, rich_help_panel="Manage")
def pull(
    env_id: str = typer.Argument(..., help="Environment ID (owner/name or owner/name@version)"),
    target: Optional[str] = typer.Option(None, "--target", "-t", help="Target directory"),
    version: str = typer.Option("latest", "--version", "-v", help="Version to pull"),
) -> None:
    """Pull environment for local inspection"""
    try:
        client = APIClient()

        # Parse version from env_id if present (e.g., owner/name@version)
        if "@" in env_id:
            env_id_base, id_version = env_id.rsplit("@", 1)
            # Use the version from the env_id, overriding the --version flag
            version = id_version
            env_id = env_id_base

        parts = env_id.split("/")
        if len(parts) != 2:
            console.print("[red]Error: Invalid environment ID format. Expected: owner/name[/red]")
            raise typer.Exit(1)

        owner, name = parts

        console.print(f"Pulling {env_id}@{version}...")

        try:
            response = client.get(f"/environmentshub/{owner}/{name}/@{version}")

            if "data" in response:
                details = response["data"]
            else:
                # Fallback for old format
                details = response
        except APIError as e:
            console.print(f"[red]Failed to get environment details: {e}[/red]")
            raise typer.Exit(1)

        download_url = _environment_package_download_url(details)
        if not download_url:
            console.print("[red]Error: No downloadable package found[/red]")
            raise typer.Exit(1)

        base_dir = _resolve_pull_environment_path(target, name)
        target_dir = base_dir
        if not target and target_dir.exists():
            # Find the next available directory with index suffix
            index = 1
            while target_dir.exists():
                target_dir = base_dir.parent / f"{base_dir.name}-{index}"
                index += 1
            console.print(
                f"[yellow]Directory {base_dir} already exists. Using {target_dir} instead.[/yellow]"
            )

        try:
            target_dir.mkdir(parents=True, exist_ok=True)
        except PermissionError as e:
            console.print(f"[red]Permission error creating directory: {e}[/red]")
            raise typer.Exit(1)
        except OSError as e:
            console.print(f"[red]Error creating directory: {e}[/red]")
            raise typer.Exit(1)

        console.print(f"Downloading to {target_dir}...")

        temp_file_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tmp:
                temp_file_path = tmp.name
                try:
                    if is_valid_url(download_url):
                        headers = _download_headers(download_url, client)
                        with httpx.Client(
                            follow_redirects=True,
                            event_hooks={
                                "request": [_strip_api_key_outside_allowed_origins(client)]
                            },
                        ) as dl_client:
                            with dl_client.stream(
                                "GET", download_url, headers=headers, timeout=60.0
                            ) as resp:
                                resp.raise_for_status()
                                with open(tmp.name, "wb") as f:
                                    for chunk in resp.iter_bytes(chunk_size=8192):
                                        f.write(chunk)
                    else:
                        console.print(f"[red]Error: Invalid download URL: {download_url}[/red]")
                        raise typer.Exit(1)
                except httpx.RequestError as e:
                    console.print(f"[red]Download failed: {e}[/red]")
                    raise typer.Exit(1)
                except IOError as e:
                    console.print(f"[red]Failed to write downloaded file: {e}[/red]")
                    raise typer.Exit(1)

                try:
                    with tarfile.open(tmp.name, "r:gz") as tar:
                        # Use path-traversal / symlink-safe extract (same as install)
                        _safe_tar_extract(tar, Path(target_dir))
                except ValueError as e:
                    console.print(f"[red]Failed to extract archive: {e}[/red]")
                    raise typer.Exit(1)
                except tarfile.TarError as e:
                    console.print(f"[red]Failed to extract archive: {e}[/red]")
                    raise typer.Exit(1)
                except IOError as e:
                    console.print(f"[red]Failed to extract files: {e}[/red]")
                    raise typer.Exit(1)
        except OSError as e:
            console.print(f"[red]Failed to create temporary file: {e}[/red]")
            raise typer.Exit(1)
        finally:
            # Clean up temporary file if it was created
            if temp_file_path and Path(temp_file_path).exists():
                Path(temp_file_path).unlink()

        console.print(f"[green]✓ Environment pulled to {target_dir}[/green]")

        # Create .env-metadata.json for proper resolution
        try:
            prime_dir = target_dir / ".prime"
            prime_dir.mkdir(exist_ok=True)
            metadata_path = prime_dir / ".env-metadata.json"
            version_value = (
                details.get("semantic_version")
                or details.get("semanticVersion")
                or details.get("version")
                or version
            )
            source_metadata = details.get("metadata")
            if not isinstance(source_metadata, dict):
                source_metadata = {}
            origin = _environment_ref(
                owner,
                name,
                environment_id=details.get("id"),
                version=version_value,
            )
            fork_chain = _environment_fork_chain(source_metadata, origin)
            env_metadata = {
                "environment_id": details.get("id"),
                "owner": owner,
                "name": name,
                "version": version_value,
                "origin": origin,
                "fork_chain": fork_chain,
                "pulled_at": datetime.now().isoformat(),
            }
            with open(metadata_path, "w") as f:
                json.dump(env_metadata, f, indent=2)
            message = Text("Created environment metadata at ", style="dim")
            message.append(str(metadata_path), style="dim")
            console.print(message)
        except Exception as e:
            console.print(f"[yellow]Warning: Could not create metadata file: {e}[/yellow]")

        try:
            all_files = list(target_dir.iterdir())
            # Filter out .prime directory and .env-metadata.json files
            # (created locally, not extracted)
            extracted_files = [
                f for f in all_files if f.name != ".prime" and f.name != ".env-metadata.json"
            ]
            if extracted_files:
                console.print("\nExtracted files:")
                for file in extracted_files[:MAX_FILES_TO_SHOW]:
                    console.print(f"  - {file.name}")
                if len(extracted_files) > MAX_FILES_TO_SHOW:
                    remaining = len(extracted_files) - MAX_FILES_TO_SHOW
                    console.print(f"  ... and {remaining} more files")
        except OSError as e:
            console.print(f"[yellow]Warning: Could not list extracted files: {e}[/yellow]")

    except APIError as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)
    except Exception as e:
        console.print(f"[red]Unexpected error: {e}[/red]")
        raise typer.Exit(1)


def validate_env_id(env_id: str) -> Tuple[str, str]:
    """Validate and parse environment ID.

    Args:
        env_id: Environment ID in format 'owner/name' or 'owner/name@version'

    Returns:
        Tuple of (env_id_without_version, version)

    Raises:
        ValueError: If format is invalid
    """
    if not env_id or not env_id.strip():
        raise ValueError("Environment ID cannot be empty")

    # Handle version suffix
    version = "latest"
    if "@" in env_id:
        env_id, version = env_id.rsplit("@", 1)

    parts = env_id.split("/")
    if len(parts) != 2:
        raise ValueError(
            f"Invalid environment ID format: '{env_id}'. "
            f"Expected: 'owner/name' or 'owner/name@version'"
        )

    owner, name = parts
    if not owner or not name:
        raise ValueError("Owner and name cannot be empty")

    return env_id, version


def is_valid_url(url: str) -> bool:
    """Check if a string is a valid URL."""
    try:
        result = urlparse(url)
        return all([result.scheme in ("http", "https"), result.netloc])
    except Exception:
        return False


def _origin_tuple(scheme: str, host: Optional[str], port: Optional[int]) -> tuple:
    """Normalized (scheme, host, port) triple for origin comparisons."""
    scheme = (scheme or "").lower()
    host = (host or "").lower()
    default_port = 80 if scheme == "http" else 443
    if port in (None, default_port):
        port = None
    return (scheme, host, port)


def _api_key_origins(client: APIClient) -> frozenset:
    """Origins where the user's API key may be sent as a Bearer header.

    Package download URLs come from environment metadata and can point at
    any host, so the key is only attached when the URL's origin matches the
    configured API, frontend or Environments Hub host.
    """
    origins = set()
    bases = [getattr(client, "base_url", None) or ""]
    config = getattr(client, "config", None)
    for attr in ("frontend_url", "hub_url"):
        url = getattr(config, attr, None)
        if isinstance(url, str) and url:
            bases.append(url)
    for base in bases:
        if not base:
            continue
        try:
            parsed = urlparse(base if "//" in base else f"https://{base}")
            if parsed.scheme.lower() in ("http", "https") and parsed.hostname:
                origins.add(_origin_tuple(parsed.scheme, parsed.hostname, parsed.port))
        except ValueError:
            continue
    return frozenset(origins)


def _origin_allows_api_key(url: str, client: APIClient) -> bool:
    """True when ``url`` lives on an origin where the API key may be attached."""
    try:
        parsed = urlparse(url)
        if parsed.scheme.lower() not in ("http", "https") or not parsed.hostname:
            return False
        return _origin_tuple(parsed.scheme, parsed.hostname, parsed.port) in _api_key_origins(
            client
        )
    except ValueError:
        return False


def _download_headers(url: str, client: APIClient) -> Dict[str, str]:
    """Headers for a package download: API key only on allowed origins."""
    headers = {}
    if client.api_key and _origin_allows_api_key(url, client):
        headers["Authorization"] = f"Bearer {client.api_key}"
    return headers


def _strip_api_key_outside_allowed_origins(client: APIClient):
    """httpx event hook dropping Authorization from cross-origin requests.

    Redirects followed by httpx keep the original headers, so without this
    hook a same-origin download redirected to another host would still carry
    the user's API key.
    """
    origins = _api_key_origins(client)

    def hook(request: httpx.Request) -> None:
        if _origin_tuple(request.url.scheme, request.url.host, request.url.port) not in origins:
            request.headers.pop("Authorization", None)

    return hook


def _environment_package_download_url(details: Dict[str, Any]) -> Optional[str]:
    """Return the platform package URL, preferring tracked public downloads."""
    for key in ("tracked_package_url", "package_url"):
        url = details.get(key)
        if isinstance(url, str) and url:
            return url
    return None


def normalize_package_name(name: str) -> str:
    """Normalize package name according to Python packaging standards."""
    return name.replace("-", "_").lower()


def bump_version(version: str) -> str:
    """Bump patch version (e.g., 1.2.3 -> 1.2.4)."""
    parts = version.split(".")
    if len(parts) >= 3:
        # Handle pre-release versions (e.g., 1.2.3-alpha -> 1.2.4)
        patch_part = parts[2]
        if "-" in patch_part:
            patch_num = patch_part.split("-")[0]
        elif "+" in patch_part:
            patch_num = patch_part.split("+")[0]
        else:
            patch_num = patch_part

        try:
            new_patch = str(int(patch_num) + 1)
            parts[2] = new_patch
            return ".".join(parts)
        except ValueError:
            # If patch is non-numeric, append .1
            return f"{version}.1"
    elif len(parts) == 2:
        return f"{version}.1"
    else:
        return f"{version}.0.1"


def bump_rc_version(version: str) -> str:
    """
    Bump or create an .post suffix.
    Examples:
      1.2.3 -> 1.2.3.post0
      1.2.3.post0 -> 1.2.3.post1
      1.2.3post2 -> 1.2.3post3
    """
    m = re.match(r"^(?P<base>.*?)(?:\.rc|rc)(?P<num>\d+)$", version)
    if m:
        base = m.group("base")
        num = int(m.group("num"))
        return f"{base}.rc{num + 1}"
    else:
        base = re.sub(r"([+-].*)$", "", version)
        return f"{base}.rc0"


def bump_post_version(version: str) -> str:
    """
    Bump or create an .post suffix.
    Examples:
      1.2.3 -> 1.2.3.post0
      1.2.3.post0 -> 1.2.3.post1
      1.2.3post2 -> 1.2.3post3
    """
    m = re.match(r"^(?P<base>.*?)(?:\.post|post)(?P<num>\d+)$", version)
    if m:
        base = m.group("base")
        num = int(m.group("num"))
        return f"{base}.post{num + 1}"
    else:
        base = re.sub(r"([+-].*)$", "", version)
        return f"{base}.post0"


def update_pyproject_version(pyproject_path: Path, new_version: str) -> None:
    """Update version in pyproject.toml file."""
    with open(pyproject_path, "r") as f:
        content = f.read()

    # Find and replace version line (handles indentation)
    updated_content = re.sub(
        r'(\s*)version\s*=\s*["\'][^"\']*["\']',
        rf'\1version = "{new_version}"',
        content,
        flags=re.MULTILINE,
    )

    # Verify the replacement worked
    if updated_content == content:
        raise ValueError("Version line not found or updated in pyproject.toml")

    with open(pyproject_path, "w") as f:
        f.write(updated_content)


def get_install_command(
    tool: str, wheel_url: str, package_name: str, no_upgrade: bool = False
) -> List[str]:
    """Generate install command for the specified tool.

    Args:
        tool: Package manager to use ('uv' or 'pip')
        wheel_url: URL to the wheel file
        package_name: Package name for targeted upgrade with -P flag (uv only)
        no_upgrade: If True, don't include upgrade flags (preserves locked dependencies)
    """
    if tool == "uv":
        cmd = _uv_pip_command("install")
        if not no_upgrade:
            # Use -P to only upgrade this package, not its dependencies
            cmd.extend(["-P", package_name])
        cmd.append(wheel_url)
        return cmd
    elif tool == "pip":
        cmd = ["pip", "install"]
        if not no_upgrade:
            cmd.append("--upgrade")
        cmd.append(wheel_url)
        return cmd
    else:
        raise ValueError(f"Unsupported package manager: {tool}. Use 'uv' or 'pip'.")


@app.command(no_args_is_help=True, rich_help_panel="Explore")
def info(
    env_id: str = typer.Argument(..., help="Environment ID (owner/name)"),
    version: str = typer.Option("latest", "--version", "-v", help="Version to show"),
) -> None:
    """Show environment details and installation commands"""
    try:
        client = APIClient()

        # Validate and parse environment ID
        try:
            env_id, parsed_version = validate_env_id(env_id)
            # Use parsed version if it was specified in the env_id, otherwise use the --version flag
            if parsed_version != "latest":
                target_version = parsed_version
            else:
                target_version = version
        except ValueError as e:
            console.print(f"[red]Error: {e}[/red]")
            raise typer.Exit(1)

        owner, name = env_id.split("/")

        console.print(f"Fetching {env_id}@{target_version}...")

        # Fetch environment details
        try:
            response = client.get(f"/environmentshub/{owner}/{name}/@{target_version}")
            details = response.get("data", response)
        except APIError as e:
            console.print(f"[red]Failed to get environment details: {e}[/red]")
            raise typer.Exit(1)

        # Process wheel URL
        wheel_url = process_wheel_url(details.get("wheel_url"))

        # Display basic info with nice formatting
        console.print()
        console.print(f"[bold cyan]{owner}/{name}[/bold cyan][dim]@{target_version}[/dim]")

        # Display metadata if available
        if metadata := details.get("metadata"):
            if desc := metadata.get("description"):
                console.print(f"[dim]{desc}[/dim]")

        console.print()

        # Display key installation commands based on availability
        simple_index_url = details.get("install_index_url") or details.get("simple_index_url")
        _print_env_inspect_examples(owner, name, target_version)
        console.print()

        if wheel_url or simple_index_url:
            normalized_name = normalize_package_name(name)

            console.print("[bold yellow]Install (choose one)[/bold yellow]")
            console.print(f"  [green]$[/green] prime env install {owner}/{name}@{target_version}")

            # Use simple index if available, otherwise fall back to wheel URL
            if simple_index_url:
                # For versioned installs, show package name with version specification
                if target_version and target_version != "latest":
                    console.print(
                        f"  [green]$[/green] uv pip install {normalized_name}=={target_version} "
                        f"--extra-index-url {simple_index_url}"
                    )
                    console.print(
                        f"  [green]$[/green] uv add {normalized_name}=={target_version} "
                        f"--index {simple_index_url}"
                    )
                    console.print(
                        f"  [green]$[/green] pip install {normalized_name}=={target_version} "
                        f"--extra-index-url {simple_index_url}"
                    )
                else:
                    console.print(
                        f"  [green]$[/green] uv pip install {normalized_name} "
                        f"--extra-index-url {simple_index_url}"
                    )
                    console.print(
                        f"  [green]$[/green] uv add {normalized_name} --index {simple_index_url}"
                    )
                    console.print(
                        f"  [green]$[/green] pip install {normalized_name} "
                        f"--extra-index-url {simple_index_url}"
                    )
            elif wheel_url:
                console.print(f"  [green]$[/green] uv pip install {wheel_url}")
                console.print(f"  [green]$[/green] uv add {normalized_name}@{wheel_url}")
                console.print(f"  [green]$[/green] pip install {wheel_url}")
            console.print(
                "  [dim]Direct uv/pip installs authenticate with username __token__ and "
                "your API key as password (e.g. via ~/.netrc); "
                "prime env install handles this for you.[/dim]"
            )

            console.print()
            console.print("[bold yellow]Usage[/bold yellow]")
            console.print("  [blue]>>>[/blue] from verifiers import load_environment")
            console.print(f"  [blue]>>>[/blue] env = load_environment('{name}')")
        elif details.get("visibility") == "PRIVATE":
            console.print("[bold yellow]Install (private environment)[/bold yellow]")
            console.print(f"  [green]$[/green] prime env pull {owner}/{name}@{target_version}")
            console.print(
                "  [dim]Note: Direct UV/pip install not available for private environments[/dim]"
            )

            console.print()
            console.print("[bold yellow]After pulling[/bold yellow]")
            console.print("  [green]$[/green] cd <target_directory>")
            console.print("  [green]$[/green] uv pip install -e .")
        else:
            console.print("[yellow]No wheel available for this version[/yellow]")

        console.print()

    except APIError as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)
    except typer.Exit:
        raise
    except Exception as e:
        console.print(f"[red]Unexpected error: {e}[/red]")
        raise typer.Exit(1)


@app.command(
    "inspect", no_args_is_help=True, rich_help_panel="Explore", epilog=ENV_INSPECT_JSON_HELP
)
def inspect_cmd(
    env_id: str = typer.Argument(..., help="Environment ID (owner/name or owner/name@version)"),
    source_path: Optional[str] = typer.Argument(
        None,
        help="Optional file or directory path inside the environment source",
    ),
    version: str = typer.Option("latest", "--version", "-v", help="Version to inspect"),
    output: str = typer.Option("table", "--output", "-o", help="Output format: table or json"),
    max_bytes: int = typer.Option(
        100000,
        "--max-bytes",
        min=1,
        max=500000,
        help="Maximum file bytes to return when inspecting a file",
    ),
) -> None:
    """Inspect environment source without downloading the archive locally."""
    validate_output_format(output, console)

    try:
        try:
            env_id, parsed_version = validate_env_id(env_id)
            target_version = parsed_version if parsed_version != "latest" else version
        except ValueError as e:
            console.print(f"[red]Error: {e}[/red]")
            raise typer.Exit(1)

        owner, name = env_id.split("/")
        client = APIClient()
        params: Dict[str, Any] = {"max_bytes": max_bytes}
        if source_path:
            params["path"] = source_path

        response = client.get(
            f"/environmentshub/{owner}/{name}/@{target_version}/inspect",
            params=params,
        )
        data = response.get("data", response)

        if output == "json":
            output_data_as_json(data, console)
            return

        if data.get("kind") == "file":
            inspected_path = data.get("path") or source_path or "/"
            console.print()
            console.print(f"[bold cyan]{owner}/{name}[/bold cyan][dim]@{target_version}[/dim]")
            console.print(f"[dim]{inspected_path}[/dim]")
            console.print()

            content = data.get("content") or ""
            if content:
                console.print(content, markup=False, highlight=False)
                if not content.endswith("\n"):
                    console.print()
            else:
                console.print("[dim](empty file)[/dim]")

            if data.get("truncated"):
                total_bytes = data.get("total_bytes") or max_bytes
                console.print(
                    f"[yellow]Output truncated from {format_file_size(total_bytes)}. "
                    f"Re-run with --max-bytes > {max_bytes} to view more.[/yellow]"
                )
            return

        entries = data.get("entries", [])
        title_path = data.get("path") or "/"
        table = Table(title=f"Source: {owner}/{name}@{target_version} (path: {title_path})")
        table.add_column("Type", style="blue", no_wrap=True)
        table.add_column("Path", style="cyan")
        table.add_column("Size", style="dim", justify="right")

        for entry in entries:
            is_directory = bool(entry.get("is_directory"))
            entry_type = "dir" if is_directory else "file"
            size_value = entry.get("size")
            size_display = (
                "-" if is_directory or size_value is None else format_file_size(size_value)
            )
            table.add_row(entry_type, entry.get("path", ""), size_display)

        console.print(table)
        if not entries:
            console.print("[dim]No files found in this directory.[/dim]")
            return

        example_path = next(
            (entry.get("path") for entry in entries if not entry.get("is_directory")),
            entries[0].get("path"),
        )
        if example_path:
            inspect_example = f"prime env inspect {owner}/{name}@{target_version} {example_path}"
            console.print(f"\n[dim]Inspect a file with: {inspect_example}[/dim]")

    except APIError as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)
    except typer.Exit:
        raise
    except Exception as e:
        console.print(f"[red]Unexpected error: {e}[/red]")
        raise typer.Exit(1)


def fetch_environment_details(
    client: APIClient, owner: str, name: str, version: str
) -> Dict[str, Any]:
    """Fetch environment details from the API.

    Returns:
        Dictionary containing environment details

    Raises:
        APIError: If the API request fails
    """
    response = client.get(f"/environmentshub/{owner}/{name}/@{version}")
    details = response.get("data", response)
    # Ensure we return a dict
    if not isinstance(details, dict):
        raise ValueError(f"Invalid response format: expected dict, got {type(details)}")
    return details


def process_wheel_url(wheel_url: Optional[str]) -> Optional[str]:
    """Process and validate wheel URL.

    Args:
        wheel_url: The wheel URL from API (should be a full URL)

    Returns:
        Full wheel URL or None if not available
    """
    if not wheel_url:
        return None

    # Validate the URL
    if not is_valid_url(wheel_url):
        raise ValueError(f"Invalid wheel URL: {wheel_url}")

    return wheel_url


class InstallCredentialError(Exception):
    """An install URL would receive hub credentials outside the allowed origins."""


_URL_IN_ARG = re.compile(r"(?:[A-Za-z][A-Za-z0-9.-]*\+)?[A-Za-z][A-Za-z0-9+.-]*://[^\s;]+")


def _url_from_install_arg(arg: str) -> Optional[str]:
    """The URL in an install argument: a bare URL, ``--option=URL``, or a PEP 508
    ``name @ url`` requirement, including VCS forms such as ``git+https://``."""
    if arg.startswith("-"):
        if "=" not in arg:
            return None
        arg = arg.split("=", 1)[1]
    elif "@" in arg and "://" not in arg.split("@", 1)[0]:
        arg = arg.split("@", 1)[1]
    match = _URL_IN_ARG.search(arg.strip())
    return match.group(0) if match else None


def _url_origin_label(url: str) -> str:
    """``scheme://host[:port]`` without userinfo, path or query, safe to print."""
    parsed = urlparse(url)
    port = f":{parsed.port}" if parsed.port else ""
    return f"{parsed.scheme}://{parsed.hostname or ''}{port}"


def _hub_credential_hosts(cmd: List[str], client: APIClient) -> List[str]:
    """Hosts in ``cmd`` (index, wheel and URL-dependency URLs) allowed to receive the API key.

    `uv` and `pip` look netrc credentials up by hostname alone, so once a host is
    credentialed every URL on it gets the key, whatever its scheme or port. Any
    URL on such a host whose origin is not allowed (e.g. ``http://`` or another
    port) is refused instead of letting the installer send the key there.

    Raises:
        InstallCredentialError: If ``cmd`` mixes allowed and disallowed origins
            on a credentialed host.
    """
    urls = [url for url in map(_url_from_install_arg, cmd) if url]
    hosts: List[str] = []
    for url in urls:
        host = urlparse(url).hostname
        if host and host not in hosts and _origin_allows_api_key(url, client):
            hosts.append(host)
    for url in urls:
        if urlparse(url).hostname in hosts and not _origin_allows_api_key(url, client):
            raise InstallCredentialError(
                f"Refusing to install: {_url_origin_label(url)} is on a host that receives "
                "your API key, but not over an allowed origin (HTTPS on the hub's port). "
                "Fix or remove that URL."
            )
    return hosts


def execute_install_command(
    cmd: List[str],
    env_id: str,
    version: str,
    tool: str,
    client: Optional[APIClient] = None,
) -> None:
    """Execute the installation command with proper output handling.

    Hub index and wheel URLs on an allowed origin authenticate with the API key
    through a temporary netrc (see ``hub_credentials_env``); the key never
    appears in ``cmd`` or in the printed command.

    Args:
        cmd: Command to execute
        env_id: Environment ID for display
        version: Version for display
        tool: Tool name for display
        client: API client whose key authenticates hub downloads

    Raises:
        Exception: If installation fails (caller should catch)
    """
    console.print(f"\n[cyan]Installing {env_id}@{version} with {tool}...[/cyan]")

    console.print(f"[dim]Command: {' '.join(cmd)}[/dim]")

    hosts = _hub_credential_hosts(cmd, client) if client is not None else []
    with hub_credentials_env(hosts, client.api_key if client is not None else None) as env:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            universal_newlines=True,
            env=env,
        )

        try:
            while True:
                output = process.stdout.readline() if process.stdout else ""
                if output == "" and process.poll() is not None:
                    break
                if output:
                    console.print(output.rstrip())
        except BaseException:
            # The installer must not outlive the netrc cleanup: on Windows an
            # open handle would make the deletion fail and leave the key on disk.
            process.kill()
            process.wait()
            raise

    return_code = process.poll()
    if return_code != 0:
        raise Exception(f"Installation failed with exit code {return_code}")

    console.print(f"\n[green]✓ Successfully installed {env_id}@{version}[/green]")


@app.command(no_args_is_help=True, rich_help_panel="Manage")
def install(
    env_ids: List[str] = typer.Argument(
        ..., help="Environment ID(s) to install (owner/name or local name)"
    ),
    with_tool: str = typer.Option(
        "uv",
        "--with",
        help="Package manager to use (uv or pip)",
    ),
    path: str = typer.Option(
        "./environments",
        "--path",
        "-p",
        help="Path to local environments directory (for local installs)",
    ),
    no_upgrade: bool = typer.Option(
        False,
        "--no-upgrade",
        help="Don't upgrade existing packages. Useful with locked dependencies (uv.lock).",
    ),
    prerelease: bool = typer.Option(
        False,
        "--prerelease",
        help="Allow pre-release versions (e.g., verifiers>=0.1.12.dev3).",
    ),
) -> None:
    """Install a verifiers environment.

    \b
    Examples:
        prime env install gsm8k                    # local install from ./environments
        prime env install gsm8k -p /path/to/envs   # local install from custom path
        prime env install owner/environment        # install from Prime Hub
        prime env install owner/environment@0.2.3  # specific version
        prime env install owner/environment --with pip
        prime env install env1 env2 env3           # install multiple
    """
    try:
        client = APIClient()

        # Validate package manager
        if with_tool not in ["uv", "pip"]:
            console.print(
                f"[red]Error: Unsupported package manager '{with_tool}'. Use 'uv' or 'pip'.[/red]"
            )
            raise typer.Exit(1)

        # Check if tool is installed
        if not shutil.which(with_tool):
            console.print(f"[red]Error: {with_tool} is not installed.[/red]")
            raise typer.Exit(1)

        # De-dup environment IDs just in case
        env_ids = list(dict.fromkeys(env_ids))

        # Resolving and validating environments
        installable_envs = []
        failed_envs = []
        skipped_envs = []

        console.print(
            f"[bold]Resolving {len(env_ids)} "
            f"environment{'s' if len(env_ids) != 1 else ''}...[/bold]"
        )
        for env_id in env_ids:
            # Check if this is a local environment (no "/" in the name)
            local_name = env_id.split("@")[0]
            if "/" not in local_name:
                if not local_name or not local_name.strip():
                    skipped_envs.append((env_id, "Empty environment name"))
                    console.print("[yellow]⚠ Skipping: Empty environment name[/yellow]")
                    continue
                env_folder = local_name.replace("-", "_")
                env_path = Path(path) / env_folder
                if env_path.exists():
                    if with_tool == "uv":
                        cmd_parts = _uv_pip_command("install", "-e", str(env_path))
                    else:
                        cmd_parts = ["pip", "install", "-e", str(env_path)]
                    installable_envs.append((cmd_parts, local_name, "local", local_name))
                    console.print(f"[green]✓ Found local environment: {env_path}[/green]")
                else:
                    failed_envs.append((local_name, f"Local path not found: {env_path}"))
                    console.print(f"[red]✗ Local environment not found: {env_path}[/red]")
                    if "-" in local_name:
                        alt_path = Path(path) / local_name
                        if alt_path.exists():
                            console.print(
                                f"[yellow]  Hint: Found '{alt_path}' but expected "
                                f"'{env_path}'[/yellow]"
                            )
                            console.print(
                                "[yellow]  Python packages use underscores, not dashes. "
                                f"Rename folder to '{env_folder}'[/yellow]"
                            )
                continue

            # Validate environment ID format (owner/name)
            try:
                env_id, target_version = validate_env_id(env_id)
            except ValueError as e:
                skipped_envs.append((env_id, f"Invalid format: {e}"))
                console.print(f"[yellow]⚠ Skipping {env_id}: Invalid format[/yellow]")
                continue

            owner, name = env_id.split("/")

            # Fetch environment details
            try:
                details = fetch_environment_details(client, owner, name, target_version)
            except APIError as e:
                failed_envs.append((f"{env_id}@{target_version}", f"{e}"))
                console.print(f"[red]✗ Failed to resolve {env_id}@{target_version}: {e}[/red]")
                continue

            # Get both simple index URL and wheel URL
            simple_index_url = details.get("install_index_url") or details.get("simple_index_url")
            wheel_url = process_wheel_url(details.get("wheel_url"))
            url_dependencies = details.get("url_dependencies", [])

            # Check if this is a private environment - pull, build, and install from cache
            if not simple_index_url and not wheel_url and details.get("visibility") == "PRIVATE":
                console.print("[dim]Private environment detected, pulling and building...[/dim]")
                try:
                    # Pull, build, and get actual version (resolves "latest" from pyproject.toml)
                    wheel_path, resolved_version = _pull_and_build_private_env(
                        client, owner, name, target_version, details
                    )
                    normalized_name = normalize_package_name(name)
                    if with_tool == "uv":
                        cmd_parts = _uv_pip_command("install")
                        if not no_upgrade:
                            # Use -P to only upgrade this package, not its dependencies
                            cmd_parts.extend(["-P", normalized_name])
                        cmd_parts.append(str(wheel_path))
                        if prerelease:
                            cmd_parts.append("--prerelease=allow")
                    else:
                        cmd_parts = ["pip", "install", str(wheel_path)]
                        if not no_upgrade:
                            cmd_parts.append("--upgrade")
                        if prerelease:
                            cmd_parts.append("--pre")
                    installable_envs.append((cmd_parts, env_id, resolved_version, name))
                    console.print(f"[green]✓ Built {env_id}@{resolved_version}[/green]")
                except Exception as e:
                    failed_envs.append((f"{env_id}@{target_version}", f"Failed to build: {e}"))
                    console.print(
                        f"[red]✗ Failed to build private environment {env_id}@{target_version}: "
                        f"{e}[/red]"
                    )
                continue
            elif not simple_index_url and not wheel_url:
                skipped_envs.append((f"{env_id}@{target_version}", "No installation method"))
                console.print(
                    f"[yellow]⚠ Skipping {env_id}@{target_version}: "
                    f"No installation method available[/yellow]"
                )
                console.print(
                    "[dim]  Use 'prime env info' to see available options "
                    "or 'pull' to download source.[/dim]"
                )
                continue

            console.print(f"[green]✓ Found {env_id}@{target_version}[/green]")

            cmd_parts = _build_install_command(
                name,
                target_version,
                simple_index_url,
                wheel_url,
                with_tool,
                no_upgrade,
                url_dependencies,
                prerelease=prerelease,
            )
            if not cmd_parts:
                skipped_envs.append((f"{env_id}@{target_version}", "No installation method"))
                console.print(
                    f"[yellow]⚠ Skipping {env_id}@{target_version}: No installation method[/yellow]"
                )
                continue

            installable_envs.append((cmd_parts, env_id, target_version, name))

        if not installable_envs:
            console.print("[red]Error: Unable to resolve installable environments[/red]")
            raise typer.Exit(1)

        # Install resolved environments
        installed_envs = []
        install_failed_envs = []

        console.print(
            f"\n[bold]Installing {len(installable_envs)} "
            f"environment{'s' if len(installable_envs) != 1 else ''}...[/bold]"
        )
        for cmd_parts, env_id, target_version, name in installable_envs:
            try:
                execute_install_command(cmd_parts, env_id, target_version, with_tool, client=client)
                installed_envs.append((env_id, target_version))

                # Display usage instructions
                console.print("\n[dim]Use in Python:[/dim]")
                console.print("  from verifiers import load_environment")
                console.print(f"  env = load_environment('{name}')")
            except FileNotFoundError:
                error_msg = f"{cmd_parts[0]} command not found"
                install_failed_envs.append((f"{env_id}@{target_version}", error_msg))
                console.print(f"[red]✗ Installation failed: {error_msg}[/red]")
            except Exception as e:
                install_failed_envs.append((f"{env_id}@{target_version}", str(e)))
                console.print(f"[red]✗ Installation failed: {e}[/red]")

        # Display final summary of installed/failed environments
        if installed_envs:
            console.print(
                f"\n[bold]Installed {len(installed_envs)} "
                f"environment{'s' if len(installed_envs) != 1 else ''}:[/bold]"
            )
            for env_id, version in installed_envs:
                console.print(f"[green]✓ {env_id}@{version}[/green]")

        if install_failed_envs:
            console.print(
                f"\n[bold]Failed to install {len(install_failed_envs)} "
                f"environment{'s' if len(install_failed_envs) != 1 else ''}:[/bold]"
            )
            for env_id, reason in install_failed_envs:
                console.print(f"[red]✗ {env_id} - {reason}")

    except typer.Exit:
        raise
    except APIError as e:
        console.print(f"[red]API Error: {e}[/red]")
        raise typer.Exit(1)
    except KeyboardInterrupt:
        console.print("\n[yellow]Installation cancelled by user[/yellow]")
        raise typer.Exit(1)
    except Exception as e:
        console.print(f"[red]Unexpected error: {e}[/red]")
        raise typer.Exit(1)


def execute_uninstall_command(cmd: List[str], env_name: str, tool: str) -> None:
    """Execute the uninstall command with proper output handling.

    Args:
        cmd: Command to execute
        env_name: Environment name for display
        tool: Tool name for display

    Raises:
        typer.Exit: If uninstall fails
    """

    console.print(f"\n[cyan]Uninstalling {env_name} with {tool}...[/cyan]")
    console.print(f"[dim]Command: {' '.join(cmd)}[/dim]")

    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            universal_newlines=True,
        )

        # Stream output line by line
        while True:
            output = process.stdout.readline() if process.stdout else ""
            if output == "" and process.poll() is not None:
                break
            if output:
                console.print(output.rstrip())

        return_code = process.poll()
        if return_code != 0:
            console.print(f"[red]Environment uninstall failed with exit code {return_code}[/red]")
            raise typer.Exit(1)

        console.print(f"\n[green]✓ Successfully uninstalled {env_name}[/green]")

    except FileNotFoundError:
        console.print(f"[red]Failed to run command. Is {cmd[0]} installed?[/red]")
        raise typer.Exit(1)
    except Exception as e:
        console.print(f"[red]Uninstall failed: {e}[/red]")
        raise typer.Exit(1)


@app.command(no_args_is_help=True, rich_help_panel="Manage")
def uninstall(
    env_name: str = typer.Argument(..., help="Environment name to uninstall"),
    with_tool: str = typer.Option(
        "uv",
        "--with",
        help="Package manager to use (uv or pip)",
    ),
) -> None:
    """Uninstall a verifiers environment.

    \b
    Examples:
        prime env uninstall environment
        prime env uninstall environment --with pip
    """
    try:
        # Validate package manager
        if with_tool not in ["uv", "pip"]:
            console.print(
                f"[red]Error: Unsupported package manager '{with_tool}'. Use 'uv' or 'pip'.[/red]"
            )
            raise typer.Exit(1)

        # Ignore owner if given
        if "/" in env_name:
            _, env_name = env_name.split("/", 1)

        normalized_name = normalize_package_name(env_name)

        # Generate uninstall command
        if with_tool == "uv":
            cmd_parts = [
                "uv",
                "pip",
                "uninstall",
                normalized_name,
            ]
        else:  # pip
            cmd_parts = [
                "pip",
                "uninstall",
                normalized_name,
            ]

        # Check if tool is installed
        if not shutil.which(cmd_parts[0]):
            console.print(f"[red]Error: {cmd_parts[0]} is not installed.[/red]")
            raise typer.Exit(1)

        # Execute uninstall
        execute_uninstall_command(cmd_parts, env_name, with_tool)

    except KeyboardInterrupt:
        console.print("\n[yellow]Uninstall cancelled by user[/yellow]")
        raise typer.Exit(1)
    except Exception as e:
        console.print(f"[red]Unexpected error: {e}[/red]")
        raise typer.Exit(1)


version_app = PlainTyper(help="Manage environment versions", no_args_is_help=True)
app.add_typer(version_app, name="version", rich_help_panel="Manage")


@version_app.command("list", no_args_is_help=True)
def list_versions(
    env_id: str = typer.Argument(..., help="Environment ID (owner/name)"),
    full_hashes: bool = typer.Option(
        False, "--full-hashes", help="Show full content hashes instead of shortened ones"
    ),
) -> None:
    """List all versions of an environment"""
    try:
        client = APIClient()

        parts = env_id.split("/")
        if len(parts) != 2:
            console.print("[red]Error: Invalid environment ID format. Expected: owner/name[/red]")
            raise typer.Exit(1)

        owner, name = parts

        console.print(f"Fetching versions for {env_id}...")

        try:
            response = client.get(f"/environmentshub/{owner}/{name}/versions")

            if "data" in response:
                versions_data = response["data"]
            else:
                versions_data = response

        except APIError as e:
            console.print(f"[red]Failed to get environment versions: {e}[/red]")
            raise typer.Exit(1)

        if not versions_data:
            console.print("No versions found.")
            return

        table = Table(title=f"Versions for {env_id}")
        table.add_column("Version", style="cyan")
        table.add_column("Created", style="green")
        table.add_column("Content Hash", style="yellow")
        table.add_column("Artifacts", style="magenta")

        # Sort versions by creation date (newest first)
        if isinstance(versions_data, list):
            versions_list = versions_data
        else:
            versions_list = versions_data.get("versions", [])

        for version in versions_list:
            version_display = version.get("version", "unknown")
            created_date = version.get("created_at", "")
            if created_date:
                # Format date nicely if it's a full timestamp
                try:
                    if "T" in created_date:
                        created_date = iso_timestamp(created_date)
                except Exception:
                    pass

            content_hash = version.get("sha256", "")
            if full_hashes or version_display == "unknown":
                content_hash_display = content_hash
            else:
                content_hash_display = content_hash[:DEFAULT_HASH_LENGTH] if content_hash else ""

            artifact_count = version.get("size", 0)
            artifacts_str = f"{artifact_count} artifact{'s' if artifact_count != 1 else ''}"

            table.add_row(version_display, created_date, content_hash_display, artifacts_str)

        console.print(table)

        if versions_list:
            latest = versions_list[0]  # Assuming first is latest
            console.print(f"\n[dim]Latest version: {latest.get('version', 'unknown')}[/dim]")
            install_cmd = f"prime env install {env_id}@{latest.get('version', 'latest')}"
            console.print(f"[dim]Install with: {install_cmd}[/dim]")

    except APIError as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)
    except Exception as e:
        console.print(f"[red]Unexpected error: {e}[/red]")
        raise typer.Exit(1)


@version_app.command("delete", no_args_is_help=True)
def delete_version(
    env_id: str = typer.Argument(..., help="Environment ID (owner/name)"),
    content_hash: str = typer.Argument(..., help="Content hash of the version to delete"),
    force: bool = typer.Option(False, "--force", "-f", help="Skip confirmation"),
) -> None:
    """Delete a specific environment version from the environments hub using its content hash"""
    try:
        # Validate that we have a proper content hash (basic validation)
        if len(content_hash) < 8:
            console.print(
                "[red]Error: Please provide a valid content hash (at least 8 characters)[/red]"
            )
            console.print(
                "[yellow]Use 'prime env version list' to see available content hashes[/yellow]"
            )
            raise typer.Exit(1)

        if not force:
            try:
                confirm_msg = (
                    f"Are you sure you want to permanently delete version with content "
                    f"hash '{content_hash}' from '{env_id}' on the environments hub?"
                )
                confirm = typer.confirm(confirm_msg)
                if not confirm:
                    console.print("Deletion cancelled.")
                    raise typer.Exit()
            except typer.Abort:
                console.print("Deletion cancelled.")
                raise typer.Exit()

        client = APIClient()

        parts = env_id.split("/")
        if len(parts) != 2:
            console.print("[red]Error: Invalid environment ID format. Expected: owner/name[/red]")
            raise typer.Exit(1)

        owner, name = parts
        console.print(f"Deleting version {content_hash} from {env_id}...")

        try:
            url = f"/environmentshub/{owner}/{name}/@{content_hash}"
            client.delete(url)
            console.print(
                f"[green]✓ Version {content_hash} deleted successfully from {env_id}[/green]"
            )
        except APIError as e:
            if is_http_status(e, 404):
                console.print(
                    f"[red]Version with content hash '{content_hash}' "
                    f"not found in environment '{env_id}'[/red]"
                )
            else:
                console.print(f"[red]Failed to delete version: {e}[/red]")
            raise typer.Exit(1)

    except APIError as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)
    except Exception as e:
        console.print(f"[red]Unexpected error: {e}[/red]")
        raise typer.Exit(1)


@app.command(no_args_is_help=True, rich_help_panel="Manage")
def delete(
    env_id: str = typer.Argument(..., help="Environment ID to delete"),
    force: bool = typer.Option(False, "--force", "-f", help="Skip confirmation"),
) -> None:
    """Delete an entire environment from the environments hub"""
    try:
        if not force:
            try:
                delete_msg = (
                    f"Are you sure you want to permanently delete entire environment "
                    f"'{env_id}' and ALL its versions from the environments hub?"
                )
                confirm = typer.confirm(delete_msg)
                if not confirm:
                    console.print("Deletion cancelled.")
                    raise typer.Exit()
            except typer.Abort:
                console.print("Deletion cancelled.")
                raise typer.Exit()

        client = APIClient()
        console.print(f"Deleting {env_id} from remote hub...")

        try:
            client.delete(f"/environmentshub/{env_id}")
            console.print(f"[green]✓ Environment {env_id} deleted successfully[/green]")
        except APIError as e:
            console.print(f"[red]Failed to delete environment: {e}[/red]")
            raise typer.Exit(1)

    except APIError as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)
    except Exception as e:
        console.print(f"[red]Unexpected error: {e}[/red]")
        raise typer.Exit(1)


def _safe_tar_extract(tar: tarfile.TarFile, dest_path: Path) -> None:
    """Safely extract tar archive, preventing path traversal and symlink attacks.

    Args:
        tar: Open tarfile object
        dest_path: Destination directory for extraction

    Raises:
        ValueError: If archive contains unsafe paths, symlinks, or hardlinks
    """
    dest_path = dest_path.resolve()

    for member in tar.getmembers():
        member_path = Path(member.name)

        # Block symlinks - they can be used to write outside destination
        # (e.g., symlink "evil" -> "/tmp", then file "evil/malicious.txt")
        if member.issym():
            raise ValueError(f"Refusing to extract symlink: {member.name}")

        # Block hardlinks - they can also be used for attacks
        if member.islnk():
            raise ValueError(f"Refusing to extract hardlink: {member.name}")

        # Block absolute paths
        if member_path.is_absolute():
            raise ValueError(f"Refusing to extract absolute path: {member.name}")

        # Block path traversal
        if ".." in member_path.parts:
            raise ValueError(f"Refusing to extract path with '..': {member.name}")

        # Verify resolved path is within destination
        target_path = (dest_path / member_path).resolve()
        if not target_path.is_relative_to(dest_path):
            raise ValueError(f"Path escapes destination directory: {member.name}")

    # All members validated, safe to extract
    tar.extractall(dest_path)


def _get_env_cache_dir() -> Path:
    """Get the cache directory for private environment wheels."""
    cache_dir = Path.home() / ".prime" / "wheel_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def _validate_path_component(component: str, component_name: str) -> None:
    """Validate a path component doesn't contain traversal sequences.

    Args:
        component: The path component to validate (owner, name, or version)
        component_name: Name of the component for error messages

    Raises:
        ValueError: If component contains unsafe characters
    """
    if not component:
        raise ValueError(f"{component_name} cannot be empty")

    # Block path traversal sequences
    if ".." in component:
        raise ValueError(f"{component_name} cannot contain '..'")

    # Block path separators
    if "/" in component or "\\" in component:
        raise ValueError(f"{component_name} cannot contain path separators")

    # Block null bytes
    if "\x00" in component:
        raise ValueError(f"{component_name} cannot contain null bytes")


def _get_version_from_pyproject(env_path: Path) -> Optional[str]:
    """Extract version from pyproject.toml in the environment directory."""
    pyproject_path = env_path / "pyproject.toml"
    if not pyproject_path.exists():
        return None
    try:
        pyproject_data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
        return pyproject_data.get("project", {}).get("version")
    except Exception:
        return None


def _pull_and_build_private_env(
    client: APIClient,
    owner: str,
    name: str,
    version: str,
    details: Dict[str, Any],
) -> Tuple[Path, str]:
    """Pull a private environment, build it, and return the wheel path and resolved version.

    Args:
        client: API client with authentication
        owner: Environment owner
        name: Environment name
        version: Environment version (may be "latest")
        details: Environment details from API

    Returns:
        Tuple of (wheel_path, resolved_version)

    Raises:
        Exception: If download, extraction, or build fails
    """
    # Validate path components to prevent directory traversal
    _validate_path_component(owner, "owner")
    _validate_path_component(name, "name")
    _validate_path_component(version, "version")

    download_url = _environment_package_download_url(details)
    if not download_url:
        raise ValueError("No downloadable package found for private environment")

    cache_dir = _get_env_cache_dir()

    # If version is not "latest", check cache directly
    if version != "latest":
        env_cache_path = cache_dir / owner / name / version
        if not env_cache_path.resolve().is_relative_to(cache_dir.resolve()):
            raise ValueError("Cache path escapes cache directory")
        wheel_cache_path = env_cache_path / "dist"
        if wheel_cache_path.exists():
            existing_wheels = list(wheel_cache_path.glob("*.whl"))
            if existing_wheels:
                console.print(f"[dim]Using cached wheel at {existing_wheels[0]}[/dim]")
                return existing_wheels[0], version

    # Download to temp directory first to determine actual version
    temp_extract_dir = None
    temp_file_path = None
    try:
        temp_extract_dir = tempfile.mkdtemp(prefix="prime_env_")
        temp_extract_path = Path(temp_extract_dir)

        with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tmp:
            temp_file_path = tmp.name
            headers = _download_headers(download_url, client)

            with httpx.Client(
                follow_redirects=True,
                event_hooks={"request": [_strip_api_key_outside_allowed_origins(client)]},
            ) as dl_client:
                with dl_client.stream("GET", download_url, headers=headers, timeout=60.0) as resp:
                    resp.raise_for_status()
                    with open(tmp.name, "wb") as f:
                        for chunk in resp.iter_bytes(chunk_size=8192):
                            f.write(chunk)

            # Extract to temp path (with path traversal protection)
            with tarfile.open(tmp.name, "r:gz") as tar:
                _safe_tar_extract(tar, temp_extract_path)

        # Get actual version from pyproject.toml
        actual_version = _get_version_from_pyproject(temp_extract_path) or version
        _validate_path_component(actual_version, "version")

        # Now we know the real version - check if it's already cached
        env_cache_path = cache_dir / owner / name / actual_version
        if not env_cache_path.resolve().is_relative_to(cache_dir.resolve()):
            raise ValueError("Cache path escapes cache directory")
        wheel_cache_path = env_cache_path / "dist"

        if wheel_cache_path.exists():
            existing_wheels = list(wheel_cache_path.glob("*.whl"))
            if existing_wheels:
                console.print(f"[dim]Using cached wheel at {existing_wheels[0]}[/dim]")
                return existing_wheels[0], actual_version

        # Move extracted content to final cache location
        env_cache_path.mkdir(parents=True, exist_ok=True)
        for item in temp_extract_path.iterdir():
            shutil.move(str(item), str(env_cache_path / item.name))

    finally:
        if temp_file_path and Path(temp_file_path).exists():
            Path(temp_file_path).unlink()
        if temp_extract_dir and Path(temp_extract_dir).exists():
            shutil.rmtree(temp_extract_dir, ignore_errors=True)

    # Build the wheel
    console.print("[dim]Building wheel...[/dim]")
    try:
        if shutil.which("uv"):
            subprocess.run(
                ["uv", "build", "--wheel", "--out-dir", "dist"],
                cwd=env_cache_path,
                capture_output=True,
                text=True,
                check=True,
            )
        else:
            subprocess.run(
                [sys.executable, "-m", "build", "--wheel", str(env_cache_path)],
                capture_output=True,
                text=True,
                check=True,
            )
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"Failed to build wheel: {e.stderr}") from e

    # Find the built wheel
    wheels = list(wheel_cache_path.glob("*.whl"))
    if not wheels:
        raise RuntimeError("No wheel file found after build")

    wheel_path = wheels[0]

    # Create metadata file for tracking
    try:
        prime_dir = env_cache_path / ".prime"
        prime_dir.mkdir(exist_ok=True)
        metadata_path = prime_dir / ".env-metadata.json"
        env_metadata = {
            "environment_id": details.get("id"),
            "owner": owner,
            "name": name,
            "version": actual_version,
            "cached_at": datetime.now().isoformat(),
            "wheel_path": str(wheel_path),
        }
        with open(metadata_path, "w") as f:
            json.dump(env_metadata, f, indent=2)
    except Exception:
        pass  # Non-critical if metadata save fails

    return wheel_path, actual_version


def _is_environment_installed(env_name: str, required_version: Optional[str] = None) -> bool:
    """Check if an environment package is installed."""
    try:
        pkg_name = normalize_package_name(env_name)
        result = subprocess.run(
            _uv_pip_command("show", pkg_name),
            capture_output=True,
            text=True,
        )

        if result.returncode != 0:
            return False

        if required_version and required_version != "latest":
            for line in result.stdout.splitlines():
                if line.startswith("Version:"):
                    installed_version = line.split(":", 1)[1].strip()
                    return installed_version == required_version
            return False

        return True
    except Exception:
        return False


def _build_install_command(
    name: str,
    version: str,
    simple_index_url: Optional[str],
    wheel_url: Optional[str],
    tool: str = "uv",
    no_upgrade: bool = False,
    url_dependencies: Optional[List[str]] = None,
    prerelease: bool = False,
) -> Optional[List[str]]:
    """Build install command for an environment. Returns None if no install method available.

    Args:
        name: Package name
        version: Package version
        simple_index_url: Simple index URL for the package
        wheel_url: Direct wheel URL
        tool: Package manager to use ('uv' or 'pip')
        no_upgrade: If True, don't include upgrade flags (preserves locked dependencies)
        url_dependencies: List of URL dependencies to install as direct requirements
    """
    normalized_name = normalize_package_name(name)

    if simple_index_url:
        if tool == "uv":
            cmd = _uv_pip_command("install")
            if not no_upgrade:
                # Use -P to only upgrade this package, not its dependencies
                cmd.extend(["-P", normalized_name])
            if version and version != "latest":
                cmd.append(f"{normalized_name}=={version}")
            else:
                cmd.append(normalized_name)
            # Add URL dependencies as direct requirements (uv requires this)
            if url_dependencies:
                cmd.extend(url_dependencies)
            cmd.extend(["--extra-index-url", simple_index_url])
            # Hub simple index doesn't emit PEP 700 upload-time metadata, so any
            # exclude-newer cutoff on the consumer side filters hub wheels
            # regardless of how permissive the cutoff is. Disable per-package.
            cmd.extend(["--exclude-newer-package", f"{normalized_name}=false"])
            if prerelease:
                cmd.append("--prerelease=allow")
            return cmd
        else:  # pip
            cmd = ["pip", "install"]
            if not no_upgrade:
                cmd.append("--upgrade")
            if prerelease:
                cmd.append("--pre")
            if version and version != "latest":
                cmd.append(f"{normalized_name}=={version}")
            else:
                cmd.append(normalized_name)
            # Add URL dependencies for consistency
            if url_dependencies:
                cmd.extend(url_dependencies)
            cmd.extend(["--extra-index-url", simple_index_url])
            return cmd
    elif wheel_url:
        try:
            cmd = get_install_command(tool, wheel_url, normalized_name, no_upgrade)
            # Add URL dependencies for wheel-only installs too
            if url_dependencies:
                cmd.extend(url_dependencies)
            if prerelease:
                if tool == "uv":
                    cmd.append("--prerelease=allow")
                else:
                    cmd.append("--pre")
            return cmd
        except ValueError:
            return None

    return None


def _install_single_environment(env_slug: str, tool: str = "uv", prerelease: bool = False) -> bool:
    """Install a single environment from the hub. Returns True on success."""
    try:
        env_id, target_version = validate_env_id(env_slug)
    except ValueError as e:
        console.print(f"[red]Invalid environment format: {e}[/red]")
        return False

    owner, name = env_id.split("/")

    client = APIClient()
    try:
        client._check_auth_required()
    except APIError as e:
        console.print(f"[red]Error: {e}[/red]")
        return False
    try:
        details = fetch_environment_details(client, owner, name, target_version)
    except APIError as e:
        console.print(f"[red]Failed to find environment {env_slug}: {e}[/red]")
        return False

    simple_index_url = details.get("install_index_url") or details.get("simple_index_url")
    wheel_url = process_wheel_url(details.get("wheel_url"))
    url_dependencies = details.get("url_dependencies", [])

    # Mirror the same private-environment behavior as `prime env install`.
    if not simple_index_url and not wheel_url and details.get("visibility") == "PRIVATE":
        try:
            wheel_path, resolved_version = _pull_and_build_private_env(
                client,
                owner,
                name,
                target_version,
                details,
            )
            normalized_name = normalize_package_name(name)
            if tool == "uv":
                cmd_parts = _uv_pip_command("install", "-P", normalized_name, str(wheel_path))
                if prerelease:
                    cmd_parts.append("--prerelease=allow")
            else:
                cmd_parts = ["pip", "install", "--upgrade", str(wheel_path)]
                if prerelease:
                    cmd_parts.append("--pre")
            execute_install_command(cmd_parts, env_id, resolved_version, tool, client=client)
            return True
        except Exception as e:
            console.print(f"[red]Failed to install private environment {env_slug}: {e}[/red]")
            return False

    if not simple_index_url and not wheel_url:
        console.print(f"[red]No installation method available for {env_slug}[/red]")
        return False

    cmd_parts = _build_install_command(
        name,
        target_version,
        simple_index_url,
        wheel_url,
        tool,
        url_dependencies=url_dependencies,
        prerelease=prerelease,
    )
    if not cmd_parts:
        console.print(f"[red]Failed to build install command for {env_slug}[/red]")
        return False

    try:
        execute_install_command(cmd_parts, env_id, target_version, tool, client=client)
        return True
    except Exception as e:
        console.print(f"[red]Installation failed: {e}[/red]")
        return False


def _get_environment_id(client: APIClient, owner: str, env_name: str) -> str:
    """Resolve environment slug to environment ID using the detail endpoint."""
    response = client.get(f"/environmentshub/{owner}/{env_name}/@latest")
    data = response.get("data", {})
    env_id = data.get("id")
    if not env_id:
        raise APIError(f"Environment {owner}/{env_name} not found")
    return env_id


def _fetch_env_secrets(client: APIClient, env_id: str) -> List[Dict[str, Any]]:
    """Fetch secrets for an environment."""
    response = client.get(f"/environmentshub/{env_id}/secrets")
    return response.get("data", [])


@secret_app.command("list", epilog=ENV_SECRET_LIST_JSON_HELP)
def env_secret_list(
    environment: Optional[str] = typer.Argument(
        None,
        help="Environment slug (e.g., 'owner/environment-name'). Auto-detected if not provided.",
    ),
    output: str = typer.Option(
        "table",
        "--output",
        "-o",
        help="Output format: table or json",
    ),
) -> None:
    """List all secrets for an environment."""
    validate_output_format(output, console)
    owner, env_name = _resolve_environment(environment)

    try:
        client = APIClient()
        env_id = _get_environment_id(client, owner, env_name)
        secrets = _fetch_env_secrets(client, env_id)

        if output == "json":
            output_data_as_json({"secrets": secrets}, console)
            return

        if not secrets:
            console.print("[yellow]No secrets found for this environment.[/yellow]")
            return

        table = Table(title=f"Secrets for {owner}/{env_name}")
        table.add_column("ID", style="dim", no_wrap=True)
        table.add_column("Name", style="cyan")
        table.add_column("Source", style="blue")
        table.add_column("Description", style="dim")
        table.add_column("Created", style="dim")

        for secret in secrets:
            secret_id = secret.get("id", "")
            name = secret.get("name", "")
            source = secret.get("source", "")
            description = secret.get("description") or ""
            created = secret.get("createdAt", "")
            if created:
                created = format_time_ago(created)
            table.add_row(secret_id, name, source, description, created)

        console.print(table)

    except APIError as e:
        console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(1)


@secret_app.command("create", epilog=ENV_SECRET_DETAIL_JSON_HELP)
def env_secret_create(
    environment: Optional[str] = typer.Argument(
        None,
        help="Environment slug (e.g., 'owner/environment-name'). Auto-detected if not provided.",
    ),
    name: Optional[str] = typer.Option(
        None,
        "--name",
        "-n",
        help="Secret name (must be uppercase with underscores, e.g., MY_SECRET)",
    ),
    value: Optional[str] = typer.Option(
        None,
        "--value",
        "-v",
        help="Secret value",
    ),
    description: Optional[str] = typer.Option(
        None,
        "--description",
        "-d",
        help="Secret description",
    ),
    output: str = typer.Option(
        "table",
        "--output",
        "-o",
        help="Output format: table or json",
    ),
) -> None:
    """Create an environment-specific secret."""
    validate_output_format(output, console)
    owner, env_name = _resolve_environment(environment)

    try:
        if not name:
            name = prompt_for_value("Secret name")
            if not name:
                console.print("\n[dim]Cancelled.[/dim]")
                raise typer.Exit()

        if not validate_env_var_name(name, "secret"):
            raise typer.Exit(1)

        if not value:
            value = prompt_for_value("Secret value", hide_input=True)
            if not value:
                console.print("\n[dim]Cancelled.[/dim]")
                raise typer.Exit()

        with console.status("[bold blue]Creating secret...", spinner="dots"):
            client = APIClient()
            env_id = _get_environment_id(client, owner, env_name)

            payload: Dict[str, Any] = {"name": name, "value": value}
            if description:
                payload["description"] = description

            response = client.post(f"/environmentshub/{env_id}/secrets", json=payload)
            secret = response.get("data", {})

        if output == "json":
            output_data_as_json(secret, console)
            return

        console.print(f"[green]✓ Created secret '{name}' for {owner}/{env_name}[/green]")
        console.print(f"[dim]ID: {secret.get('id')}[/dim]")

    except KeyboardInterrupt:
        console.print("\n[dim]Cancelled.[/dim]")
        raise typer.Exit()
    except APIError as e:
        console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(1)


@secret_app.command("update", epilog=ENV_SECRET_DETAIL_JSON_HELP)
def env_secret_update(
    environment: Optional[str] = typer.Argument(
        None,
        help="Environment slug (e.g., 'owner/environment-name'). Auto-detected if not provided.",
    ),
    secret_id: Optional[str] = typer.Option(
        None,
        "--id",
        help="Secret ID to update (interactive selection if not provided)",
    ),
    name: Optional[str] = typer.Option(
        None,
        "--name",
        "-n",
        help="New secret name",
    ),
    value: Optional[str] = typer.Option(
        None,
        "--value",
        "-v",
        help="New secret value",
    ),
    description: Optional[str] = typer.Option(
        None,
        "--description",
        "-d",
        help="New secret description",
    ),
    output: str = typer.Option(
        "table",
        "--output",
        "-o",
        help="Output format: table or json",
    ),
) -> None:
    """Update an environment-specific secret."""
    validate_output_format(output, console)
    owner, env_name = _resolve_environment(environment)

    try:
        client = APIClient()
        env_id = _get_environment_id(client, owner, env_name)

        if not secret_id:
            secrets = _fetch_env_secrets(client, env_id)
            selected = require_selection(
                secrets, "update", f"No secrets to update for {owner}/{env_name}."
            )
            secret_id = selected.get("id")

        if not any_provided(name, value, description):
            console.print("\n[bold]What would you like to update?[/bold]")
            new_value = prompt_for_value("New value", required=False, hide_input=True)
            if new_value:
                value = new_value

            if not value:
                console.print("\n[dim]No changes made.[/dim]")
                raise typer.Exit()

        if name is not None and not validate_env_var_name(name, "secret"):
            raise typer.Exit(1)

        payload: Dict[str, Any] = {}
        if name is not None:
            payload["name"] = name
        if value is not None:
            payload["value"] = value
        if description is not None:
            payload["description"] = description

        response = client.patch(f"/environmentshub/{env_id}/secrets/{secret_id}", json=payload)
        secret = response.get("data", {})

        if output == "json":
            output_data_as_json(secret, console)
            return

        console.print(
            f"[green]✓ Updated secret '{secret.get('name')}' for {owner}/{env_name}[/green]"
        )

    except KeyboardInterrupt:
        console.print("\n[dim]Cancelled.[/dim]")
        raise typer.Exit()
    except APIError as e:
        console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(1)


@secret_app.command("delete")
def env_secret_delete(
    environment: Optional[str] = typer.Argument(
        None,
        help="Environment slug (e.g., 'owner/environment-name'). Auto-detected if not provided.",
    ),
    secret_id: Optional[str] = typer.Option(
        None,
        "--id",
        help="Secret ID to delete (interactive selection if not provided)",
    ),
    yes: bool = typer.Option(
        False,
        "--yes",
        "-y",
        help="Skip confirmation prompt",
    ),
) -> None:
    """Delete an environment-specific secret."""
    owner, env_name = _resolve_environment(environment)

    try:
        client = APIClient()
        env_id = _get_environment_id(client, owner, env_name)

        if not secret_id:
            secrets = _fetch_env_secrets(client, env_id)
            selected = require_selection(
                secrets, "delete", f"No secrets to delete for {owner}/{env_name}."
            )
            secret_id = selected.get("id")
            secret_name = selected.get("name")
        else:
            secrets = _fetch_env_secrets(client, env_id)
            secret_data = next((s for s in secrets if s.get("id") == secret_id), None)
            secret_name = secret_data.get("name") if secret_data else secret_id

        if not yes:
            confirm = typer.confirm(f"Delete secret '{secret_name}' from {owner}/{env_name}?")
            if not confirm:
                console.print("\n[dim]Cancelled.[/dim]")
                raise typer.Exit()

        client.delete(f"/environmentshub/{env_id}/secrets/{secret_id}")
        console.print(f"[green]✓ Deleted secret '{secret_name}' from {owner}/{env_name}[/green]")

    except KeyboardInterrupt:
        console.print("\n[dim]Cancelled.[/dim]")
        raise typer.Exit()
    except APIError as e:
        console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(1)


@secret_app.command("link", epilog=ENV_SECRET_LINK_JSON_HELP)
def env_secret_link(
    global_secret_id: str = typer.Argument(
        ...,
        help="Global secret ID to link",
    ),
    environment: Optional[str] = typer.Argument(
        None,
        help="Environment slug (e.g., 'owner/environment-name'). Auto-detected if not provided.",
    ),
    output: str = typer.Option(
        "table",
        "--output",
        "-o",
        help="Output format: table or json",
    ),
) -> None:
    """Link a global secret to an environment."""
    validate_output_format(output, console)
    owner, env_name = _resolve_environment(environment)

    try:
        client = APIClient()
        env_id = _get_environment_id(client, owner, env_name)

        response = client.post(
            f"/environmentshub/{env_id}/secrets/link/{global_secret_id}",
            json={},
        )
        linked = response.get("data", {})

        if output == "json":
            output_data_as_json(linked, console)
            return

        secret_name = linked.get("secretName", global_secret_id)
        console.print(
            f"[green]✓ Linked global secret '{secret_name}' to {owner}/{env_name}[/green]"
        )

    except APIError as e:
        console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(1)


@secret_app.command("unlink")
def env_secret_unlink(
    global_secret_id: str = typer.Argument(
        ...,
        help="Global secret ID to unlink",
    ),
    environment: Optional[str] = typer.Argument(
        None,
        help="Environment slug (e.g., 'owner/environment-name'). Auto-detected if not provided.",
    ),
    yes: bool = typer.Option(
        False,
        "--yes",
        "-y",
        help="Skip confirmation prompt",
    ),
) -> None:
    """Unlink a global secret from an environment."""
    owner, env_name = _resolve_environment(environment)

    try:
        if not yes:
            confirm = typer.confirm(
                f"Unlink global secret {global_secret_id} from {owner}/{env_name}?"
            )
            if not confirm:
                console.print("\n[dim]Cancelled.[/dim]")
                raise typer.Exit()

        client = APIClient()
        env_id = _get_environment_id(client, owner, env_name)
        client.delete(f"/environmentshub/{env_id}/secrets/link/{global_secret_id}")
        console.print(f"[green]✓ Unlinked global secret from {owner}/{env_name}[/green]")

    except KeyboardInterrupt:
        console.print("\n[dim]Cancelled.[/dim]")
        raise typer.Exit()
    except APIError as e:
        console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(1)


@var_app.command("list", epilog=ENV_VAR_LIST_JSON_HELP)
def var_list(
    environment: Optional[str] = typer.Argument(
        None,
        help="Environment slug (e.g., 'owner/environment-name'). Auto-detected if not provided.",
    ),
    output: str = typer.Option(
        "table",
        "--output",
        "-o",
        help="Output format: table or json",
    ),
) -> None:
    """List all variables for an environment."""
    validate_output_format(output, console)
    owner, env_name = _resolve_environment(environment)

    try:
        client = APIClient()
        env_id = _get_environment_id(client, owner, env_name)
        response = client.get(f"/environmentshub/{env_id}/variables")
        variables = response.get("data", [])

        if output == "json":
            output_data_as_json({"variables": variables}, console)
            return

        if not variables:
            console.print("[yellow]No variables found for this environment.[/yellow]")
            return

        table = Table(title=f"Variables for {owner}/{env_name}")
        table.add_column("ID", style="dim", no_wrap=True)
        table.add_column("Name", style="cyan")
        table.add_column("Value", style="green")
        table.add_column("Description", style="dim")
        table.add_column("Created", style="dim")

        for var in variables:
            var_id = var.get("id", "")
            name = var.get("name", "")
            value = var.get("value", "")
            if len(value) > 30:
                value = value[:27] + "..."
            description = var.get("description") or ""
            created = var.get("createdAt", "")
            if created:
                created = format_time_ago(created)
            table.add_row(var_id, name, value, description, created)

        console.print(table)

    except APIError as e:
        console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(1)


@var_app.command("create", epilog=ENV_VAR_DETAIL_JSON_HELP)
def var_create(
    environment: Optional[str] = typer.Argument(
        None,
        help="Environment slug (e.g., 'owner/environment-name'). Auto-detected if not provided.",
    ),
    name: Optional[str] = typer.Option(
        None,
        "--name",
        "-n",
        help="Variable name (must be uppercase with underscores, e.g., MY_VAR)",
    ),
    value: Optional[str] = typer.Option(
        None,
        "--value",
        "-v",
        help="Variable value",
    ),
    description: Optional[str] = typer.Option(
        None,
        "--description",
        "-d",
        help="Variable description",
    ),
    output: str = typer.Option(
        "table",
        "--output",
        "-o",
        help="Output format: table or json",
    ),
) -> None:
    """Create an environment variable."""
    validate_output_format(output, console)
    owner, env_name = _resolve_environment(environment)

    try:
        if not name:
            name = prompt_for_value("Variable name")
            if not name:
                console.print("\n[dim]Cancelled.[/dim]")
                raise typer.Exit()

        if not validate_env_var_name(name, "variable"):
            raise typer.Exit(1)

        if not value:
            value = prompt_for_value("Variable value")
            if not value:
                console.print("\n[dim]Cancelled.[/dim]")
                raise typer.Exit()

        with console.status("[bold blue]Creating variable...", spinner="dots"):
            client = APIClient()
            env_id = _get_environment_id(client, owner, env_name)

            payload: Dict[str, Any] = {"name": name, "value": value}
            if description:
                payload["description"] = description

            response = client.post(f"/environmentshub/{env_id}/variables", json=payload)
            var = response.get("data", {})

        if output == "json":
            output_data_as_json(var, console)
            return

        console.print(f"[green]✓ Created variable '{name}' for {owner}/{env_name}[/green]")
        console.print(f"[dim]ID: {var.get('id')}[/dim]")

    except KeyboardInterrupt:
        console.print("\n[dim]Cancelled.[/dim]")
        raise typer.Exit()
    except APIError as e:
        console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(1)


@var_app.command("update", epilog=ENV_VAR_DETAIL_JSON_HELP)
def var_update(
    var_id: str = typer.Argument(
        ...,
        help="Variable ID to update",
    ),
    environment: Optional[str] = typer.Argument(
        None,
        help="Environment slug (e.g., 'owner/environment-name'). Auto-detected if not provided.",
    ),
    name: Optional[str] = typer.Option(
        None,
        "--name",
        "-n",
        help="New variable name",
    ),
    value: Optional[str] = typer.Option(
        None,
        "--value",
        "-v",
        help="New variable value",
    ),
    description: Optional[str] = typer.Option(
        None,
        "--description",
        "-d",
        help="New variable description",
    ),
    output: str = typer.Option(
        "table",
        "--output",
        "-o",
        help="Output format: table or json",
    ),
) -> None:
    """Update an environment variable."""
    validate_output_format(output, console)

    if not any_provided(name, value, description):
        console.print(
            "[red]Error: At least one of --name, --value, or --description is required[/red]"
        )
        raise typer.Exit(1)

    owner, env_name = _resolve_environment(environment)

    try:
        client = APIClient()
        env_id = _get_environment_id(client, owner, env_name)

        if name is not None and not validate_env_var_name(name, "variable"):
            raise typer.Exit(1)

        payload: Dict[str, Any] = {}
        if name is not None:
            payload["name"] = name
        if value is not None:
            payload["value"] = value
        if description is not None:
            payload["description"] = description

        response = client.patch(
            f"/environmentshub/{env_id}/variables/{var_id}",
            json=payload,
        )
        var = response.get("data", {})

        if output == "json":
            output_data_as_json(var, console)
            return

        console.print(f"[green]✓ Updated variable '{var.get('name')}'[/green]")

    except APIError as e:
        console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(1)


@var_app.command("delete")
def var_delete(
    var_id: str = typer.Argument(
        ...,
        help="Variable ID to delete",
    ),
    environment: Optional[str] = typer.Argument(
        None,
        help="Environment slug (e.g., 'owner/environment-name'). Auto-detected if not provided.",
    ),
    yes: bool = typer.Option(
        False,
        "--yes",
        "-y",
        help="Skip confirmation prompt",
    ),
) -> None:
    """Delete an environment variable."""
    owner, env_name = _resolve_environment(environment)

    try:
        if not yes:
            confirm = typer.confirm(f"Delete variable {var_id} from {owner}/{env_name}?")
            if not confirm:
                console.print("\n[dim]Cancelled.[/dim]")
                raise typer.Exit()

        client = APIClient()
        env_id = _get_environment_id(client, owner, env_name)
        client.delete(f"/environmentshub/{env_id}/variables/{var_id}")
        console.print("[green]✓ Variable deleted[/green]")

    except KeyboardInterrupt:
        console.print("\n[dim]Cancelled.[/dim]")
        raise typer.Exit()
    except APIError as e:
        console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(1)
