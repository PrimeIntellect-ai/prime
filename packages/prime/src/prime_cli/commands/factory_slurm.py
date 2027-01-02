"""`prime factory slurm` — the team's Slurm deployment roster."""

import time
from typing import Any, Dict, List, NoReturn, Optional, Tuple

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table
from rich.text import Text

from ..api.factory_slurm import (
    AUTOSCALE_MAX_COOLDOWN_SECONDS,
    AUTOSCALE_MAX_IDLE_MINUTES,
    AUTOSCALE_MAX_SCALE_STEP,
    AUTOSCALE_MIN_COOLDOWN_SECONDS,
    AUTOSCALE_MIN_IDLE_MINUTES,
    AUTOSCALE_MIN_NODES,
    AUTOSCALE_MIN_SCALE_STEP,
    FactorySlurmAutoscaling,
    FactorySlurmClient,
    FactorySlurmCluster,
    FactorySlurmConnection,
    FactorySlurmMember,
    validate_autoscaling_bounds,
)
from ..client import APIClient, APIError
from ..core import Config, is_http_status
from ..utils import (
    PlainTyper,
    confirm_or_skip,
    get_console,
    iso_timestamp,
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


AUTOSCALE_JSON_HELP = json_output_help(
    ". = {enabled, minNodes, maxNodes, scaleUpStep, scaleDownStep,",
    "      scaleDownIdleMinutes, scaleUpCooldownSeconds,",
    "      scaleDownCooldownSeconds, clusterCapacityNodes?,",
    "      currentNodes, supported, unsupportedReason?, status,",
    "      lastEvaluatedAt?, lastDecision?, lastDecisionReason?,",
    "      lastDecisionSummary?, lastPendingJobs?, lastPendingNodes?,",
    "      lastUnfitJobs?, lastIdleNodes?, lastTargetNodes?,",
    "      lastScaleUpAt?, lastScaleDownAt?, events[]}",
    ".events[] = {id, action, reason, summary, fromNodes, toNodes,",
    "             pendingJobs, pendingNodes, idleNodes,",
    "             addedNodeCount, removedNodeCount, createdAt}",
    "--team: use a different team than the selected account context",
)

AUTOSCALE_READ_ERROR_HINTS = {
    403: (
        "Reading autoscaling settings requires an API key with the "
        "slurm_clusters:read scope and team membership."
    ),
    404: "Cluster not found. Check the cluster ID and team context.",
    503: "Autoscaling state is temporarily unavailable - please retry in a moment.",
}

AUTOSCALE_WRITE_ERROR_HINTS = {
    400: (
        "Ensure 0 <= minNodes <= maxNodes <= cluster capacity, and that the "
        "cluster uses DaemonSet mode."
    ),
    403: (
        "Updating autoscaling requires an API key with the factory:write scope, "
        "team admin privileges, and a cluster with self-service enabled."
    ),
    404: "Cluster not found. Check the cluster ID and team context.",
    409: "The cluster must be running before autoscaling settings can be updated.",
    422: (
        "Invalid autoscaling parameters. Ensure 0 <= minNodes <= maxNodes, "
        "step 1-64, idle 1-1440m, and cooldown 0-86400s."
    ),
    503: (
        "Cluster capacity is unavailable right now. This is likely temporary - "
        "please retry in a moment."
    ),
}

AUTOSCALE_STATUS_COLORS = {
    "active": "green",
    "disabled": "dim",
    "paused": "dim",
    "unavailable": "yellow",
    "error": "red",
    "unsupported": "dim",
}

AUTOSCALE_EVENT_COLORS = {
    "scale_up": "cyan",
    "scale_down": "green",
    "error": "red",
    "config_updated": "dim",
}


def _parse_autoscaling(payload: Any) -> FactorySlurmAutoscaling:
    if not isinstance(payload, dict):
        raise APIError("Slurm cluster API returned a malformed response body.")
    try:
        return FactorySlurmAutoscaling.model_validate(payload)
    except Exception as exc:
        raise APIError("Slurm cluster API returned a malformed response body.") from exc


def _autoscale_error(e: Exception, err_console: Console, hints: Dict[int, str]) -> NoReturn:
    err_console.print(f"[red]Error:[/red] {escape(str(e))}")
    status_code = getattr(e, "status_code", None)
    hint = hints.get(status_code) if status_code is not None else None
    if hint:
        err_console.print(f"[dim]{hint}[/dim]")
    raise typer.Exit(1)


def _format_autoscale_timestamp(ts: str) -> str:
    try:
        return iso_timestamp(ts)
    except ValueError:
        return ts


def _validate_autoscale_cli_flags(
    *,
    min_nodes: Optional[int],
    max_nodes: Optional[int],
    scale_up_step: Optional[int],
    scale_down_step: Optional[int],
    idle_minutes: Optional[int],
    scale_up_cooldown: Optional[int],
    scale_down_cooldown: Optional[int],
) -> Optional[str]:
    if min_nodes is not None and min_nodes < AUTOSCALE_MIN_NODES:
        return f"--min-nodes must be >= {AUTOSCALE_MIN_NODES} (got {min_nodes})."
    if max_nodes is not None and max_nodes < AUTOSCALE_MIN_NODES:
        return f"--max-nodes must be >= {AUTOSCALE_MIN_NODES} (got {max_nodes})."
    if min_nodes is not None and max_nodes is not None and max_nodes < min_nodes:
        return f"--max-nodes ({max_nodes}) must be >= --min-nodes ({min_nodes})."
    if scale_up_step is not None and not (
        AUTOSCALE_MIN_SCALE_STEP <= scale_up_step <= AUTOSCALE_MAX_SCALE_STEP
    ):
        return (
            f"--scale-up-step must be between {AUTOSCALE_MIN_SCALE_STEP} and "
            f"{AUTOSCALE_MAX_SCALE_STEP} (got {scale_up_step})."
        )
    if scale_down_step is not None and not (
        AUTOSCALE_MIN_SCALE_STEP <= scale_down_step <= AUTOSCALE_MAX_SCALE_STEP
    ):
        return (
            f"--scale-down-step must be between {AUTOSCALE_MIN_SCALE_STEP} and "
            f"{AUTOSCALE_MAX_SCALE_STEP} (got {scale_down_step})."
        )
    if idle_minutes is not None and not (
        AUTOSCALE_MIN_IDLE_MINUTES <= idle_minutes <= AUTOSCALE_MAX_IDLE_MINUTES
    ):
        return (
            f"--idle-minutes must be between {AUTOSCALE_MIN_IDLE_MINUTES} and "
            f"{AUTOSCALE_MAX_IDLE_MINUTES} (got {idle_minutes})."
        )
    if scale_up_cooldown is not None and not (
        AUTOSCALE_MIN_COOLDOWN_SECONDS <= scale_up_cooldown <= AUTOSCALE_MAX_COOLDOWN_SECONDS
    ):
        return (
            f"--scale-up-cooldown must be between {AUTOSCALE_MIN_COOLDOWN_SECONDS} and "
            f"{AUTOSCALE_MAX_COOLDOWN_SECONDS} (got {scale_up_cooldown})."
        )
    if scale_down_cooldown is not None and not (
        AUTOSCALE_MIN_COOLDOWN_SECONDS <= scale_down_cooldown <= AUTOSCALE_MAX_COOLDOWN_SECONDS
    ):
        return (
            f"--scale-down-cooldown must be between {AUTOSCALE_MIN_COOLDOWN_SECONDS} and "
            f"{AUTOSCALE_MAX_COOLDOWN_SECONDS} (got {scale_down_cooldown})."
        )
    return None


def _print_autoscaling(state: FactorySlurmAutoscaling) -> None:
    enabled_label = "enabled" if state.enabled else "disabled"
    status_style = status_color(state.status, AUTOSCALE_STATUS_COLORS)
    if state.status == enabled_label:
        console.print(f"Autoscaling: [{status_style}]{escape(state.status)}[/{status_style}]")
    else:
        console.print(
            f"Autoscaling: {enabled_label} "
            f"([{status_style}]{escape(state.status)}[/{status_style}])"
        )

    if not state.supported and state.unsupported_reason:
        console.print(f"Unsupported: {escape(state.unsupported_reason)}")

    bounds_parts = [f"min {state.min_nodes}", f"max {state.max_nodes}"]
    if state.cluster_capacity_nodes is not None:
        bounds_parts.append(f"capacity {state.cluster_capacity_nodes}")
    console.print(f"Nodes: {state.current_nodes} current ({', '.join(bounds_parts)})")
    console.print(
        f"Policy: step +{state.scale_up_step}/-{state.scale_down_step}, "
        f"idle {state.scale_down_idle_minutes}m, "
        f"cooldown {state.scale_up_cooldown_seconds}s up / "
        f"{state.scale_down_cooldown_seconds}s down"
    )

    console.print()
    console.print("State:")
    if state.last_decision or state.last_decision_summary:
        decision_head = ""
        if state.last_decision:
            decision_head = escape(state.last_decision)
            if state.last_decision_reason:
                decision_head += f" ({escape(state.last_decision_reason)})"
        if decision_head and state.last_decision_summary:
            console.print(
                f"  Last decision: {decision_head} — {escape(state.last_decision_summary)}"
            )
        elif decision_head:
            console.print(f"  Last decision: {decision_head}")
        elif state.last_decision_summary:
            console.print(f"  Last decision: {escape(state.last_decision_summary)}")
    elif state.enabled:
        console.print("  Waiting for next cluster evaluation.")
    else:
        console.print("  Autoscaling is disabled.")

    queue_parts: List[str] = []
    if state.last_pending_jobs is not None:
        if state.last_pending_nodes is not None:
            queue_parts.append(
                f"{state.last_pending_jobs} pending jobs ({state.last_pending_nodes} nodes)"
            )
        else:
            queue_parts.append(f"{state.last_pending_jobs} pending jobs")
    if state.last_idle_nodes is not None:
        queue_parts.append(f"{state.last_idle_nodes} idle nodes")
    if state.last_unfit_jobs is not None and state.last_unfit_jobs > 0:
        queue_parts.append(f"{state.last_unfit_jobs} over max")
    if queue_parts:
        console.print(f"  Queue: {', '.join(queue_parts)}")

    if state.last_target_nodes is not None:
        console.print(f"  Target nodes: {state.last_target_nodes}")
    if state.last_evaluated_at:
        console.print(
            f"  Last evaluated: {escape(_format_autoscale_timestamp(state.last_evaluated_at))}"
        )
    if state.last_scale_up_at:
        console.print(
            f"  Last scale out: {escape(_format_autoscale_timestamp(state.last_scale_up_at))}"
        )
    if state.last_scale_down_at:
        console.print(
            f"  Last scale in: {escape(_format_autoscale_timestamp(state.last_scale_down_at))}"
        )

    console.print()
    if not state.events:
        console.print("[dim]No recent scaling events.[/dim]")
        return

    console.print("Recent events:")
    table = Table(show_header=True, header_style="bold", show_lines=False)
    table.add_column("TIME")
    table.add_column("ACTION")
    table.add_column("NODES", justify="right")
    table.add_column("SUMMARY")
    for ev in state.events:
        nodes_text = (
            f"{ev.from_nodes} -> {ev.to_nodes}"
            if ev.action in ("scale_up", "scale_down") or ev.from_nodes != ev.to_nodes
            else str(ev.to_nodes)
        )
        table.add_row(
            Text(_format_autoscale_timestamp(ev.created_at)),
            Text(ev.action, style=status_color(ev.action, AUTOSCALE_EVENT_COLORS)),
            Text(nodes_text),
            Text(ev.summary),
        )
    console.print(table)


@app.command(name="autoscale", no_args_is_help=True, epilog=AUTOSCALE_JSON_HELP)
def autoscale_cluster(
    cluster_id: str = typer.Argument(
        ..., help="Cluster/job ID to view or configure autoscaling for"
    ),
    enabled: Optional[bool] = typer.Option(
        None,
        "--enable/--disable",
        help="Enable or disable autoscaling",
    ),
    min_nodes: Optional[int] = typer.Option(
        None,
        "--min-nodes",
        help="Minimum worker nodes (>= 0; 0 allows scale-to-zero)",
    ),
    max_nodes: Optional[int] = typer.Option(
        None,
        "--max-nodes",
        help="Maximum worker nodes (>= --min-nodes and <= cluster capacity)",
    ),
    scale_up_step: Optional[int] = typer.Option(
        None,
        "--scale-up-step",
        help="Maximum nodes added per scale-out tick (1-64)",
    ),
    scale_down_step: Optional[int] = typer.Option(
        None,
        "--scale-down-step",
        help="Maximum idle nodes removed per scale-in tick (1-64)",
    ),
    idle_minutes: Optional[int] = typer.Option(
        None,
        "--idle-minutes",
        help="Continuous idle minutes before a node is eligible for scale-in (1-1440)",
    ),
    scale_up_cooldown: Optional[int] = typer.Option(
        None,
        "--scale-up-cooldown",
        help="Seconds to wait after a scale-out or manual resize before scaling out (0-86400)",
    ),
    scale_down_cooldown: Optional[int] = typer.Option(
        None,
        "--scale-down-cooldown",
        help="Seconds to wait after any resize before scaling in (0-86400)",
    ),
    team: Optional[str] = TEAM_OPTION,
    json_output: bool = typer.Option(
        False, "--json", help="Print the API response as JSON (same as --output json)"
    ),
    output: str = typer.Option("table", "--output", "-o", help="Output format: table or json"),
) -> None:
    """Show or update autoscaling settings for a Slurm deployment.

    With no change flags, prints the current autoscaling policy, runtime state,
    and recent scaling events (requires slurm_clusters:read). Passing any
    change flag updates the configuration (requires factory:write, team admin
    privileges, and self-service enabled on the cluster).
    """
    if json_output:
        output = "json"
    validate_output_format(output, console)
    err_console = _stderr_console_for(output)

    has_changes = any(
        value is not None
        for value in (
            enabled,
            min_nodes,
            max_nodes,
            scale_up_step,
            scale_down_step,
            idle_minutes,
            scale_up_cooldown,
            scale_down_cooldown,
        )
    )

    if has_changes:
        validation_error = _validate_autoscale_cli_flags(
            min_nodes=min_nodes,
            max_nodes=max_nodes,
            scale_up_step=scale_up_step,
            scale_down_step=scale_down_step,
            idle_minutes=idle_minutes,
            scale_up_cooldown=scale_up_cooldown,
            scale_down_cooldown=scale_down_cooldown,
        )
        if validation_error:
            err_console.print(f"[red]Error:[/red] {escape(validation_error)}")
            raise typer.Exit(1)

    team_id = _resolve_team_id(team, err_console)
    if not team_id:
        return

    client = _client()

    if not has_changes:
        try:
            payload = client.get_autoscaling(team_id, cluster_id)
            state = _parse_autoscaling(payload)
        except (APIError, ValueError) as e:
            _autoscale_error(e, err_console, AUTOSCALE_READ_ERROR_HINTS)

        if output == "json":
            output_data_as_json(payload, console)
            return

        _print_autoscaling(state)
        return

    # PUT requires enabled, minNodes, and maxNodes; read current settings only
    # when one of those three was omitted so a full write does not need
    # slurm_clusters:read.
    if enabled is None or min_nodes is None or max_nodes is None:
        try:
            current_payload = client.get_autoscaling(team_id, cluster_id)
            current = _parse_autoscaling(current_payload)
        except (APIError, ValueError) as e:
            _autoscale_error(e, err_console, AUTOSCALE_READ_ERROR_HINTS)

        effective_enabled = enabled if enabled is not None else current.enabled
        effective_min = min_nodes if min_nodes is not None else current.min_nodes
        effective_max = max_nodes if max_nodes is not None else current.max_nodes

        if effective_max < effective_min:
            if min_nodes is not None and max_nodes is None:
                err_console.print(
                    f"[red]Error:[/red] --min-nodes ({effective_min}) cannot exceed current "
                    f"max nodes ({effective_max}); pass --max-nodes to raise it."
                )
            elif max_nodes is not None and min_nodes is None:
                err_console.print(
                    f"[red]Error:[/red] --max-nodes ({effective_max}) cannot be less than "
                    f"current min nodes ({effective_min}); pass --min-nodes to lower it."
                )
            else:
                err_console.print(
                    f"[red]Error:[/red] max nodes ({effective_max}) must be >= min nodes "
                    f"({effective_min})."
                )
            raise typer.Exit(1)
    else:
        effective_enabled = enabled
        effective_min = min_nodes
        effective_max = max_nodes

    try:
        validate_autoscaling_bounds(
            min_nodes=effective_min,
            max_nodes=effective_max,
            scale_up_step=scale_up_step,
            scale_down_step=scale_down_step,
            scale_down_idle_minutes=idle_minutes,
            scale_up_cooldown_seconds=scale_up_cooldown,
            scale_down_cooldown_seconds=scale_down_cooldown,
        )
    except ValueError as e:
        err_console.print(f"[red]Error:[/red] {escape(str(e))}")
        raise typer.Exit(1)

    try:
        payload = client.update_autoscaling(
            team_id,
            cluster_id,
            enabled=effective_enabled,
            min_nodes=effective_min,
            max_nodes=effective_max,
            scale_up_step=scale_up_step,
            scale_down_step=scale_down_step,
            scale_down_idle_minutes=idle_minutes,
            scale_up_cooldown_seconds=scale_up_cooldown,
            scale_down_cooldown_seconds=scale_down_cooldown,
        )
        state = _parse_autoscaling(payload)
    except (APIError, ValueError) as e:
        _autoscale_error(e, err_console, AUTOSCALE_WRITE_ERROR_HINTS)

    if output == "json":
        output_data_as_json(payload, console)
        return

    console.print(f"[green]Updated autoscaling for {escape(cluster_id)}[/green]")
    _print_autoscaling(state)
