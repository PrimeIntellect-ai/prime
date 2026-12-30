from functools import wraps
from typing import Any, Dict, Optional, Tuple

import typer

from ..client import APIClient, APIError
from ..utils import get_console, json_output_help, output_data_as_json, validate_output_format

console = get_console()

FORK_JSON_HELP = json_output_help(
    ". = {success, message, environment_id, version_id, name, owner, slug}",
)


def _parse_fork_source(environment: str) -> Tuple[str, str]:
    """Parse a fork source slug in owner/name format."""
    if "@" in environment:
        raise ValueError("Forking a specific version is not supported; omit the @version suffix")

    parts = environment.split("/")
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise ValueError("Invalid environment format. Expected: owner/name")

    return parts[0], parts[1]


def _build_fork_payload(
    client: APIClient, team: Optional[str], name: Optional[str]
) -> Dict[str, str]:
    """Build the fork request payload from CLI flags and configured context."""
    payload = {}
    if name:
        payload["name"] = name
    if team:
        payload["team_slug"] = team
    elif client.config.team_id:
        payload["team_id"] = client.config.team_id
    return payload


def fork(
    environment: str = typer.Argument(
        ...,
        help="Public environment to fork, in owner/name format",
    ),
    team: Optional[str] = typer.Option(
        None,
        "--team",
        "-t",
        help="Team slug to fork into (uses configured team ID if omitted)",
    ),
    fork_name: Optional[str] = typer.Option(
        None,
        "--name",
        "-n",
        help=(
            "Name for the fork. If omitted, the original name is used, "
            "or that name plus a number (name-1) if it can't be reused"
        ),
    ),
    output: str = typer.Option(
        "table",
        "--output",
        "-o",
        help="Output format: table or json",
    ),
) -> None:
    """Fork a public environment into your Prime Intellect namespace."""
    validate_output_format(output, console)

    try:
        owner, name = _parse_fork_source(environment)
    except ValueError as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)

    try:
        client = APIClient()
        payload = _build_fork_payload(client, team, fork_name)
        response = client.post(f"/environmentshub/{owner}/{name}/fork", json=payload)
        data = response.get("data", response)

        if output == "json":
            output_data_as_json(data, console)
            return

        slug = data.get("slug")
        environment_id = data.get("environment_id")
        version_id = data.get("version_id")

        console.print(f"[green]✓ Forked {environment} to {slug}[/green]")
        console.print(f"Environment ID: [dim]{environment_id}[/dim]")
        console.print(f"Version ID: [dim]{version_id}[/dim]")
        console.print("\nNext steps:")
        console.print(f"  prime env pull {slug}")
        new_name = data.get("name")
        if new_name and new_name.lower() != name.lower():
            console.print(f'  # set name = "{new_name}" in pyproject.toml, and rename the module')
        console.print(
            "  # edit the pulled environment, then run `prime env push` from that directory"
        )
    except APIError as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)
    except Exception as e:
        console.print(f"[red]Unexpected error: {e}[/red]")
        raise typer.Exit(1)


@wraps(fork)
def deprecated_fork(*args: Any, **kwargs: Any) -> None:
    # On stderr, so `--output json` stays parseable.
    typer.echo(
        "[DEPRECATED] The 'prime fork' command is deprecated. Use 'prime env fork' instead.",
        err=True,
    )
    fork(*args, **kwargs)
