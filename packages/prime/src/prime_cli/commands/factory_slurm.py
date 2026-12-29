"""`prime factory slurm` — the team's Slurm deployment roster."""

import time
from typing import Any, Dict, List, Optional, Tuple

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table
from rich.text import Text

from ..api.factory_slurm import (
    FactorySlurmClient,
    FactorySlurmCluster,
    FactorySlurmConnection,
    FactorySlurmMember,
)
from ..client import APIClient, APIError
from ..core import Config, is_http_status
from ..utils import (
    PlainTyper,
    confirm_or_skip,
    get_console,
    json_output_help,
    output_data_as_json,
    status_color,
    validate_output_format,
)
from ..utils.display import SLURM_CLUSTER_STATUS_COLORS

app = PlainTyper(help="Manage your team's Slurm cluster deployments", no_args_is_help=True)
console = get_console()

# Hidden: the team resolves automatically from the selected account
# context; --team is the documented override only.
TEAM_OPTION = typer.Option(None, "--team", "-t", hidden=True)

LIST_JSON_HELP = json_output_help(
    ". = {data[]}",
    ".data[] = {id, primeClusterId, displayName, status, gpuType,",
    "            gpuCount, createdAt, startedAt?}",
    "--team: use a different team than the selected account context",
)
MEMBERS_JSON_HELP = json_output_help(
    ". = {data[]}",
    ".data[] = {username, uid, sshAuthorizedKeys[], sudo, status,",
    "            linkedUserId?, linkedUserName?, linkedUserEmail?}",
    "--team: use a different team than the selected account context",
)
# The cluster row is echoed verbatim from the list response; `connection`
# is the separate /connection payload, also verbatim (hence its
# snake_case keys), or null when that lookup failed.
GET_JSON_HELP = json_output_help(
    ". = {id, primeClusterId, displayName, status, gpuType, gpuCount,",
    "      createdAt, startedAt?, ...,",
    "      connection: {connectable, ssh_host, ssh_port, ssh_command}",
    "                  | null}",
    "connection.ssh_port null means the default port 22",
    "--team: use a different team than the selected account context",
)


def _resolve_team_id(team: Optional[str], err_console) -> Optional[str]:
    resolved = team or Config().team_id
    if not resolved:
        # Diagnostics never pollute stdout in --json mode.
        err_console.print(
            "No team selected in the current account context. "
            "`prime factory slurm` manages your team's Slurm deployments."
        )
        err_console.print(
            "[dim]Run `prime switch` to select a team, or pass --team <team_id>.[/dim]"
        )
        return None
    return resolved


def _client() -> FactorySlurmClient:
    return FactorySlurmClient(APIClient())


def _plain_error(e: Exception, err_console) -> None:
    # Escape upstream error text: raw brackets would crash Rich markup.
    err_console.print(f"[red]Error:[/red] {escape(str(e))}")
    raise typer.Exit(1)


def _stderr_console_for(output: str):
    # JSON mode keeps stdout strictly data: diagnostics go to stderr.
    return get_console(stderr=True) if output == "json" else console


def _envelope_rows(envelope, model):
    """Validate the documented {data: [...]} envelope and parse its rows.

    A missing or non-list `data` field is schema drift, never an
    authoritative empty roster — fail closed as a malformed response.
    """
    if not isinstance(envelope, dict) or not isinstance(envelope.get("data"), list):
        raise APIError("Slurm cluster API returned a malformed response body.")
    try:
        return [model.model_validate(row) for row in envelope["data"]]
    except Exception as e:  # pydantic validation drift
        raise APIError("Slurm cluster API returned a malformed response body.") from e


def _cluster_rows(envelope) -> "list[FactorySlurmCluster]":
    return _envelope_rows(envelope, FactorySlurmCluster)


def _member_rows(envelope) -> "list[FactorySlurmMember]":
    return _envelope_rows(envelope, FactorySlurmMember)


@app.command(name="list", epilog=LIST_JSON_HELP)
def list_clusters(
    team: Optional[str] = TEAM_OPTION,
    json_output: bool = typer.Option(
        False, "--json", help="Print the API response as JSON (same as --output json)"
    ),
    output: str = typer.Option("table", "--output", "-o", help="Output format: table or json"),
) -> None:
    """List your team's Slurm deployments."""
    if json_output:
        output = "json"
    validate_output_format(output, console)
    err_console = _stderr_console_for(output)
    team_id = _resolve_team_id(team, err_console)
    if not team_id:
        return

    try:
        envelope = _client().list_clusters(team_id)
        clusters = _cluster_rows(envelope)
    except (APIError, ValueError) as e:
        # Parsing stays inside the caught path: schema drift surfaces as
        # the clean error, never an unhandled traceback. (pydantic
        # ValidationError is a ValueError subclass.)
        _plain_error(e, err_console)

    if output == "json":
        output_data_as_json(envelope, console)
        return

    if not clusters:
        console.print("No Slurm deployments found.")
        return

    table = Table(show_header=True, header_style="bold", show_lines=False)
    table.add_column("ID", style="cyan")
    table.add_column("NAME")
    table.add_column("STATUS")
    table.add_column("GPU TYPE")
    table.add_column("GPUS", justify="right")
    for c in clusters:
        table.add_row(
            Text(c.id),
            Text(c.display_name),
            Text(c.status, style=status_color(c.status, SLURM_CLUSTER_STATUS_COLORS)),
            Text(c.gpu_type or "—"),
            Text(str(c.gpu_count)),
        )
    console.print(table)


def _find_cluster_row(
    team_id: str, cluster_id: str, err_console: Optional[Console] = None
) -> Tuple[FactorySlurmCluster, Dict[str, Any]]:
    """The matching deployment, paired with its untouched list row.

    The parsed model drops fields this CLI version doesn't model, so
    --json echoes the raw row rather than a re-serialized model.
    """
    envelope = _client().list_clusters(team_id)
    for cluster, raw in zip(_cluster_rows(envelope), envelope["data"]):
        if cluster.id == cluster_id:
            return cluster, raw
    (err_console or console).print(
        f"[red]Error:[/red] No Slurm deployment matched '{escape(cluster_id)}'."
    )
    raise typer.Exit(1)


def _find_cluster(
    team_id: str, cluster_id: str, err_console: Optional[Console] = None
) -> FactorySlurmCluster:
    return _find_cluster_row(team_id, cluster_id, err_console)[0]


def _fetch_connection(
    team_id: str, cluster_id: str, err_console: Console
) -> Tuple[Optional[Dict[str, Any]], Optional[FactorySlurmConnection]]:
    """The deployment's SSH coordinates as (raw payload, parsed), or
    (None, None) when unobtainable.

    A failure here never fails `get`: the roster details are still
    worth printing, so the error is reported on stderr and the connect
    block reads as unavailable. The raw payload is kept so --json
    echoes the response rather than a re-serialized model.
    """
    try:
        payload = _client().get_connection(team_id, cluster_id)
        return payload, FactorySlurmConnection.model_validate(payload)
    except (APIError, ValueError) as e:
        err_console.print(f"[dim]Could not read SSH coordinates: {escape(str(e))}[/dim]")
        return None, None


def _print_connection(connection: Optional[FactorySlurmConnection]) -> None:
    """Render the connect block from the server's own resolution.

    `ssh_command` is authoritative — the server builds the same string
    the dashboard's connect box shows, so the two can't drift. The
    coordinates are printed only when the server reports them: a
    command override (jump host, custom identity file) carries no
    host/port, and a null `ssh_port` means the default 22, never a
    port this CLI should guess at.
    """
    if connection is None:
        # The lookup itself failed (its own error line precedes this):
        # nothing is known either way, which is not the same claim as
        # the server reporting no login target.
        console.print("SSH: unknown (coordinates could not be read)")
        return
    if not connection.connectable:
        console.print("SSH: unavailable (deployment is not RUNNING, or has no public endpoint)")
        return
    if connection.ssh_host:
        console.print(f"SSH host: {escape(connection.ssh_host)}")
    if connection.ssh_port:
        console.print(f"SSH port: {connection.ssh_port}")
    if connection.ssh_command:
        console.print(f"SSH: {escape(connection.ssh_command)}")
        console.print(
            "[dim]Replace `username` with your cluster login "
            "(see `prime factory slurm members`).[/dim]"
        )


@app.command(name="get", epilog=GET_JSON_HELP)
def get_cluster(
    cluster_id: str,
    team: Optional[str] = TEAM_OPTION,
    json_output: bool = typer.Option(
        False, "--json", help="Print the API response as JSON (same as --output json)"
    ),
    output: str = typer.Option("table", "--output", "-o", help="Output format: table or json"),
) -> None:
    """Show one Slurm deployment's details, including its SSH login address."""
    if json_output:
        output = "json"
    validate_output_format(output, console)
    err_console = _stderr_console_for(output)
    team_id = _resolve_team_id(team, err_console)
    if not team_id:
        return

    try:
        cluster, raw = _find_cluster_row(team_id, cluster_id, err_console)
    except (APIError, ValueError) as e:
        _plain_error(e, err_console)

    connection_payload, connection = _fetch_connection(team_id, cluster_id, err_console)

    if output == "json":
        output_data_as_json({**raw, "connection": connection_payload}, console)
        return

    console.print(f"Name: {escape(cluster.display_name)}")
    console.print(f"Status: {escape(cluster.status)}")
    console.print(f"GPU type: {escape(cluster.gpu_type) if cluster.gpu_type else '—'}")
    console.print(f"GPUs: {cluster.gpu_count}")
    if cluster.started_at:
        console.print(f"Started: {escape(str(cluster.started_at))}")
    _print_connection(connection)


@app.command(name="members", no_args_is_help=True, epilog=MEMBERS_JSON_HELP)
def list_members(
    cluster_id: str,
    team: Optional[str] = TEAM_OPTION,
    json_output: bool = typer.Option(
        False, "--json", help="Print the API response as JSON (same as --output json)"
    ),
    output: str = typer.Option("table", "--output", "-o", help="Output format: table or json"),
) -> None:
    """List members with SSH access to a Slurm deployment."""
    if json_output:
        output = "json"
    validate_output_format(output, console)
    err_console = _stderr_console_for(output)
    team_id = _resolve_team_id(team, err_console)
    if not team_id:
        return

    try:
        envelope = _client().list_members(team_id, cluster_id)
        members = _member_rows(envelope)
    except (APIError, ValueError) as e:
        _plain_error(e, err_console)

    if output == "json":
        output_data_as_json(envelope, console)
        return

    if not members:
        console.print("No members found.")
        return

    table = Table(show_header=True, header_style="bold", show_lines=False)
    table.add_column("USERNAME", style="cyan")
    table.add_column("UID", justify="right")
    table.add_column("SSH KEYS")
    table.add_column("SUDO")
    table.add_column("STATUS")
    table.add_column("LINKED USER")
    for m in members:
        keys = Text("\n").join(Text(_truncate_ssh_key(k)) for k in m.ssh_authorized_keys)
        # --link-user operates on IDs: an ID-only link is a real link,
        # never render it as absent.
        linked = m.linked_user_name or m.linked_user_email or m.linked_user_id or "—"
        table.add_row(
            Text(m.username),
            Text(str(m.uid)),
            keys,
            Text("yes" if m.sudo else "no"),
            Text(m.status),
            Text(linked),
        )
    console.print(table)


def _truncate_ssh_key(key: str, max_len: int = 60) -> str:
    """Shorten a key line for table display; --json carries the full value."""
    return key if len(key) <= max_len else f"{key[:max_len]}..."


def _print_member(m: FactorySlurmMember) -> None:
    console.print(f"Username: {escape(m.username)}")
    console.print(f"UID: {m.uid}")
    console.print(f"Sudo: {'yes' if m.sudo else 'no'}")
    console.print(f"Status: {escape(m.status)}")
    for key in m.ssh_authorized_keys:
        console.print(f"SSH Key: {escape(key)}")


@app.command(name="add-member", no_args_is_help=True)
def add_member(
    cluster_id: str,
    username: str,
    ssh_key: list[str] = typer.Option(
        ..., "--ssh-key", help="Authorized SSH public key line. Repeatable."
    ),
    link_user: Optional[str] = typer.Option(
        None, "--link-user", help="Prime user ID to link this member to"
    ),
    team: Optional[str] = TEAM_OPTION,
) -> None:
    """Add a member with SSH access to a Slurm deployment. Requires team admin."""
    err_console = _stderr_console_for("table")
    team_id = _resolve_team_id(team, err_console)
    if not team_id:
        return

    try:
        member = _client().add_member(team_id, cluster_id, username, ssh_key, link_user)
        # Invalid JSON or a mistyped field normalizes to the same coarse
        # malformed-response error as list/members — never raw
        # JSON/pydantic diagnostics. Raised INSIDE the try so the
        # except APIError path renders it cleanly.
        try:
            parsed = FactorySlurmMember.model_validate(member)
        except Exception as exc:
            raise APIError("Slurm cluster API returned a malformed response body.") from exc
    except APIError as e:
        _plain_error(e, err_console)

    console.print(
        f"[green]Successfully added {escape(parsed.username)} to {escape(cluster_id)}[/green]"
    )
    _print_member(parsed)


@app.command(name="remove-member", no_args_is_help=True)
def remove_member(
    cluster_id: str,
    username: str,
    team: Optional[str] = TEAM_OPTION,
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation prompt"),
) -> None:
    """Remove a member's SSH access from a Slurm deployment. Requires team admin."""
    err_console = _stderr_console_for("table")
    team_id = _resolve_team_id(team, err_console)
    if not team_id:
        return

    if not confirm_or_skip(f"Remove {username}'s access to {cluster_id}?", yes):
        console.print("Cancelled")
        return

    try:
        _client().remove_member(team_id, cluster_id, username)
    except (APIError, ValueError) as e:
        _plain_error(e, err_console)

    console.print(
        f"[green]Successfully removed {escape(username)} from {escape(cluster_id)}[/green]"
    )


@app.command(name="add-ssh-key", no_args_is_help=True)
def add_ssh_key(
    cluster_id: str,
    username: str,
    ssh_key: str = typer.Option(..., "--ssh-key", help="Authorized SSH public key line."),
    team: Optional[str] = TEAM_OPTION,
) -> None:
    """Add one SSH key to an existing member, without touching their other
    keys or sudo access. Requires team admin.

    Use this instead of remove-member + add-member when a member just
    needs a second key (e.g. a new devbox): recreating the member resets
    sudo to no, since add-member has no way to set it.
    """
    err_console = _stderr_console_for("table")
    team_id = _resolve_team_id(team, err_console)
    if not team_id:
        return

    try:
        member = _client().add_ssh_key(team_id, cluster_id, username, ssh_key)
        try:
            parsed = FactorySlurmMember.model_validate(member)
        except Exception as exc:
            raise APIError("Slurm cluster API returned a malformed response body.") from exc
    except APIError as e:
        _plain_error(e, err_console)

    console.print(
        f"[green]Successfully added a key to {escape(username)} on {escape(cluster_id)}[/green]"
    )
    _print_member(parsed)


@app.command(name="remove-ssh-key", no_args_is_help=True)
def remove_ssh_key(
    cluster_id: str,
    username: str,
    key_prefix: str,
    team: Optional[str] = TEAM_OPTION,
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation prompt"),
) -> None:
    """Remove one SSH key from a member by a prefix of its base64 blob (at
    least 8 characters — see `prime factory slurm members` for the full
    key). Requires team admin. Refuses to remove a member's last key; use
    remove-member instead.
    """
    err_console = _stderr_console_for("table")
    team_id = _resolve_team_id(team, err_console)
    if not team_id:
        return

    if not confirm_or_skip(
        f"Remove the key starting {key_prefix!r} from {username} on {cluster_id}?", yes
    ):
        console.print("Cancelled")
        return

    try:
        _client().remove_ssh_key(team_id, cluster_id, username, key_prefix)
    except (APIError, ValueError) as e:
        _plain_error(e, err_console)

    console.print(
        f"[green]Successfully removed a key from {escape(username)} on {escape(cluster_id)}[/green]"
    )


RESIZE_JSON_HELP = json_output_help(
    ". = {numNodes, added[], removed[]}",
    "numNodes: new total node count after resize",
    "added[]: node names that were added",
    "removed[]: node names that were removed",
    "--team: use a different team than the selected account context",
)


RESIZE_ERROR_HINTS = {
    400: ("Ensure numNodes is >= 1 and <= 512 with sufficient resources."),
    403: (
        "Resizing requires an API key with the factory:write scope, team admin "
        "privileges, and a cluster with self-service enabled."
    ),
    404: "Cluster not found. Check the cluster ID and team context.",
    409: (
        "The cluster may not be running, another operation is in progress, "
        "or there are insufficient idle nodes."
    ),
    502: "Node labels were changed but verification failed. Check cluster status.",
    503: ("Slurm state unavailable. This is likely temporary - please retry in a moment."),
}
LOOKUP_403_HINT = "Looking up the cluster requires an API key with the slurm_clusters:read scope."

RESIZE_WAIT_TIMEOUT_S = 300
RESIZE_POLL_INTERVAL_S = 5


def _target_gpu_count(
    gpus_before: int, num_nodes: int, added: List[str], removed: List[str]
) -> Optional[int]:
    """GPU count the cluster list reports once the resize has reconciled.

    The list endpoint exposes GPUs, not nodes: derive GPUs per node from the
    pre-resize size, recovered from the response's target and node delta.
    None when the pre-resize size cannot be split evenly into nodes.
    """
    nodes_before = num_nodes - len(added) + len(removed)
    if nodes_before <= 0 or gpus_before % nodes_before:
        return None
    return num_nodes * (gpus_before // nodes_before)


def _wait_for_gpu_count(
    team_id: str, cluster_id: str, target_gpus: int, err_console: Console
) -> None:
    """Poll the cluster list until it reports target_gpus; exit 1 on timeout."""
    err_console.print(f"Waiting for the cluster to reach {target_gpus} GPUs...")
    elapsed = 0
    while True:
        try:
            cluster = _find_cluster(team_id, cluster_id, err_console)
            err_console.print(
                f"  Status: {escape(cluster.status)} | GPUs: {cluster.gpu_count}/{target_gpus}"
            )
            if cluster.gpu_count == target_gpus:
                err_console.print(f"[green]✓[/green] Resize complete: {cluster.gpu_count} GPUs")
                return
        except (APIError, ValueError) as e:
            err_console.print(f"[yellow]Warning:[/yellow] Status check failed: {escape(str(e))}")
        if elapsed >= RESIZE_WAIT_TIMEOUT_S:
            break
        time.sleep(RESIZE_POLL_INTERVAL_S)
        elapsed += RESIZE_POLL_INTERVAL_S

    err_console.print(
        f"[yellow]Timeout:[/yellow] Resize did not complete within {RESIZE_WAIT_TIMEOUT_S} seconds."
    )
    err_console.print(
        "The resize may still be in progress. Check status with: prime factory slurm list"
    )
    raise typer.Exit(1)


@app.command(name="resize", no_args_is_help=True, epilog=RESIZE_JSON_HELP)
def resize_cluster(
    cluster_id: str = typer.Argument(..., help="Cluster/job ID to resize"),
    nodes: int = typer.Option(
        ...,
        "--nodes",
        "-n",
        help=("New total node count (absolute target, not delta; must be >= 1 and <= 512)"),
    ),
    team: Optional[str] = TEAM_OPTION,
    yes: bool = typer.Option(
        False,
        "--yes",
        "-y",
        help="Skip confirmation prompt",
    ),
    wait: bool = typer.Option(
        False,
        "--wait",
        "-w",
        help=(
            "Wait until the cluster reports the new GPU count "
            f"(polls every {RESIZE_POLL_INTERVAL_S}s; exits 1 after {RESIZE_WAIT_TIMEOUT_S}s)"
        ),
    ),
    json_output: bool = typer.Option(
        False, "--json", help="Print the API response as JSON (same as --output json)"
    ),
    output: str = typer.Option("table", "--output", "-o", help="Output format: table or json"),
) -> None:
    """Resize a Slurm cluster to the specified node count.

    Requires team admin privileges, an API key with the factory:write scope
    (plus slurm_clusters:read for the cluster lookup and --wait polling), and a
    cluster with self-service enabled. The resize is asynchronous - nodes are
    added/removed by the reconciler.
    """
    if json_output:
        output = "json"
    validate_output_format(output, console)
    err_console = _stderr_console_for(output)

    if nodes <= 0:
        err_console.print(f"[red]Error:[/red] --nodes must be a positive integer (got {nodes}).")
        raise typer.Exit(1)

    team_id = _resolve_team_id(team, err_console)
    if not team_id:
        return

    try:
        cluster = _find_cluster(team_id, cluster_id, err_console)
    except (APIError, ValueError) as e:
        err_console.print(f"[red]Error:[/red] {escape(str(e))}")
        if is_http_status(e, 403):
            err_console.print(f"[dim]{LOOKUP_403_HINT}[/dim]")
        raise typer.Exit(1)
    gpus_before = cluster.gpu_count

    if not yes:
        err_console.print(
            f"[yellow]Resize Slurm cluster '{escape(cluster.display_name)}':[/yellow]"
        )
        err_console.print(f"  Cluster ID:   {escape(cluster.id)}")
        err_console.print(f"  Current size: {gpus_before} GPUs")
        err_console.print(f"  New nodes:    {nodes} nodes")
        err_console.print()
    if not confirm_or_skip("Proceed with resize?", yes, err=output == "json"):
        err_console.print("Resize cancelled.")
        raise typer.Exit(0)

    try:
        response = _client().resize_cluster(team_id, cluster_id, nodes)
    except APIError as e:
        err_console.print(f"[red]Error:[/red] {escape(str(e))}")
        hint = RESIZE_ERROR_HINTS.get(e.status_code)
        if hint:
            err_console.print(f"[dim]{hint}[/dim]")
        raise typer.Exit(1)

    num_nodes = response.get("numNodes", nodes)
    added = response.get("added", [])
    removed = response.get("removed", [])

    if output != "json":
        console.print(
            f"[green]Resize initiated for cluster '{escape(cluster.display_name)}'[/green]"
        )
        console.print(f"Target nodes: {num_nodes}")
        if added:
            console.print(f"Nodes to add: {', '.join(escape(n) for n in added)}")
        if removed:
            console.print(f"Nodes to remove: {', '.join(escape(n) for n in removed)}")
        if not added and not removed:
            console.print("[dim]No immediate node changes (target matches current)[/dim]")

    if wait:
        target_gpus = _target_gpu_count(gpus_before, num_nodes, added, removed)
        if target_gpus is None:
            err_console.print(
                f"[red]Error:[/red] Cannot derive the target GPU count from {gpus_before} GPUs "
                f"and the resize response; check progress with: prime factory slurm list"
            )
            raise typer.Exit(1)
        err_console.print()
        _wait_for_gpu_count(team_id, cluster_id, target_gpus, err_console)

    if output == "json":
        output_data_as_json(response, console)
