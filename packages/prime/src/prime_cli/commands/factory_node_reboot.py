"""`prime factory reboot` — request a graceful reboot of one cluster node."""

import json
from typing import NoReturn, Optional, Tuple

import typer
from rich.markup import escape

from ..api.factory import FactoryClient, FactoryCluster
from ..api.factory_node_reboot import (
    FactoryNodeRebootClient,
    NodeRebootRequestError,
    is_node_name,
)
from ..client import APIClient, APIError
from ..core import Config
from ..core.client import APITimeoutError, ServerError, UnauthorizedError
from ..utils import get_console, json_output_help, output_data_as_json
from .factory_clusters import CLUSTER_ID

console = get_console()

REBOOT_JSON_HELP = json_output_help(
    ". = {nodeName, requestedAt} — the API response, echoed as-is",
    "requestedAt: when the reboot was requested (ISO 8601 UTC); the reboot is pending",
    "Errors go to stderr as {error: {code, message}}; code: invalid_argument,",
    "  ambiguous_cluster, confirmation_mismatch, cancelled, bad_request, not_found,",
    "  unauthorized, forbidden, already_pending, not_supported, cluster_unreachable,",
    "  rate_limited, server_error",
    "Exit codes (all output modes): 0 requested, 1 other error, cancelled or rate limited,",
    "  2 invalid usage or confirmation mismatch, 3 cluster/node not found or no access,",
    "  4 unauthorized or not a team admin, 5 cluster unreachable, 6 reboot already pending,",
    "  7 node reboot not available on this cluster",
)

ERROR_EXIT_CODES = {
    "invalid_argument": 2,
    "ambiguous_cluster": 2,
    "confirmation_mismatch": 2,
    "bad_request": 2,
    "cancelled": 1,
    "not_found": 3,
    "unauthorized": 4,
    "forbidden": 4,
    "cluster_unreachable": 5,
    "already_pending": 6,
    "not_supported": 7,
    "rate_limited": 1,
    "server_error": 1,
}

GRACEFUL_NOTE = (
    "This is a graceful reboot. The cluster first drains the node from Slurm and "
    "Kubernetes, then reboots and re-validates it, respecting maintenance windows. "
    "It can take up to about 15 minutes for the reboot to start."
)
UNREACHABLE_MESSAGE = "The cluster could not be reached. Try again in a few minutes."


def _not_supported_message(cluster: str) -> str:
    return f"Node reboot is not available on cluster '{cluster}'. Nothing was requested."


def _fail(json_mode: bool, code: str, message: str) -> NoReturn:
    """JSON mode: one ``{"error": {code, message}}`` object on stderr; else the human line."""
    if json_mode:
        typer.echo(json.dumps({"error": {"code": code, "message": message}}), err=True)
    else:
        console.print(f"[red]Error:[/red] {escape(message)}")
    raise typer.Exit(ERROR_EXIT_CODES[code])


def _request_error(
    error: NodeRebootRequestError, cluster: str, node: str, has_team: bool = True
) -> tuple[str, str]:
    """``(code, message)`` for a refused request.

    Only the API's own ``detail`` sentence is shown, and never for 5xx, where
    the CLI's fixed wording stands in for whatever the server or cluster said.
    """
    status, detail = error.status_code, error.api_message
    if status == 422:
        # The route's one 422: the cluster does not advertise node reboot.
        return "not_supported", _not_supported_message(cluster)
    if status == 400:
        return "bad_request", detail or "This node can't be rebooted from here."
    if status == 403:
        return "forbidden", detail or "Only team admins can reboot nodes."
    if status == 404:
        if not has_team:
            # Without a team the selector went to the server as an id: display
            # names and indexes only exist in the team-scoped `prime factory status`.
            return "not_found", (
                f"Cluster '{cluster}' or its node '{node}' was not found. No team is "
                "selected, so a display name or index can't be resolved — run "
                "`prime switch` to select a team, or pass --team <team_id>."
            )
        return "not_found", (
            f"Cluster '{cluster}' or its node '{node}' was not found, or you are not a "
            "member of the cluster's team. Run `prime factory nodes` to see your nodes."
        )
    if status == 409:
        return "already_pending", detail or "A reboot is already pending for this node."
    if status is not None and status >= 500:
        return "cluster_unreachable", UNREACHABLE_MESSAGE
    if status == 429:
        return "rate_limited", "Too many reboot requests. Wait a minute and try again."
    if status is not None:
        return "server_error", f"The reboot could not be requested (HTTP {status})."
    return "server_error", "The reboot could not be requested. Try again in a few minutes."


def _resolve_cluster_id(
    selector: str, team: Optional[str], json_mode: bool
) -> Tuple[str, Optional[FactoryCluster]]:
    """Map a display name or 1-based index from `prime factory status` to a cluster id.

    Returns the id and, when the selector matched one, its status entry.

    Anything that doesn't match (or no team context) is passed through as an id.
    A failed lookup passes through only a cuid-shaped selector; otherwise
    it fails with fixed wording, never the status endpoint's own text.
    """
    team_id = team or Config().team_id
    if not team_id:
        return selector, None
    try:
        clusters = FactoryClient(APIClient()).get_status(team_id).clusters
    except UnauthorizedError as e:
        _fail(json_mode, "unauthorized", str(e))
    except APIError as e:
        if CLUSTER_ID.fullmatch(selector):
            return selector, None
        if isinstance(e, (ServerError, APITimeoutError)):
            _fail(
                json_mode,
                "cluster_unreachable",
                f"Could not look up cluster '{selector}': `prime factory status` is "
                "unavailable. Try again in a few minutes, or pass the cluster id.",
            )
        _fail(
            json_mode,
            "server_error",
            f"Could not resolve cluster '{selector}' by name or index. Pass the cluster id.",
        )
    by_id = [c for c in clusters if c.id == selector]
    if by_id:
        return selector, by_id[0]
    matches = [c for c in clusters if c.display_name == selector]
    if not matches and selector.isascii() and selector.isdigit():
        if 1 <= int(selector) <= len(clusters):
            matches = [clusters[int(selector) - 1]]
    if len(matches) > 1:
        _fail(
            json_mode,
            "ambiguous_cluster",
            f"'{selector}' matches multiple clusters. "
            "Use its 1-based index from `prime factory status` or its id instead.",
        )
    if not matches:
        return selector, None
    if matches[0].id is None:
        _fail(
            json_mode,
            "invalid_argument",
            "This server does not report cluster ids yet; pass the cluster id instead of its name.",
        )
    return matches[0].id, matches[0]


def node_reboot(
    cluster: str = typer.Argument(
        ..., help="Cluster id, or display name / 1-based index from `prime factory status`"
    ),
    node: str = typer.Argument(..., help="Exact node name, as shown by `prime factory nodes`"),
    confirm: Optional[str] = typer.Option(
        None,
        "--confirm",
        help="The node name again, to confirm without the interactive prompt; must match exactly",
    ),
    json_output: bool = typer.Option(
        False, "--json", help="Print the API response as JSON (same as --output json)"
    ),
    output: str = typer.Option("table", "--output", "-o", help="Output format: table or json"),
    team: Optional[str] = typer.Option(
        None,
        "--team",
        "-t",
        hidden=True,
        help="Team ID override for name/index lookup (defaults to the selected account context)",
    ),
) -> None:
    """Request a graceful reboot of one node of a dedicated cluster.

    The node is drained from Slurm and Kubernetes before it reboots; the
    reboot can take up to about 15 minutes to start. Requires team admin.
    Confirm by typing the node name at the prompt, or pass --confirm <node>.
    """
    if json_output:
        output = "json"
    if output not in ("table", "json"):
        _fail(False, "invalid_argument", f"Invalid output format: {output}")
    json_mode = output == "json"
    # JSON mode keeps stdout strictly data: every diagnostic goes to stderr.
    err_console = get_console(stderr=True) if json_mode else console

    if not is_node_name(node):
        _fail(
            json_mode,
            "invalid_argument",
            f"'{node}' is not a valid node name. Use the exact name from `prime factory nodes`.",
        )
    if confirm is not None and confirm != node:
        _fail(
            json_mode,
            "confirmation_mismatch",
            f"--confirm '{confirm}' does not match node '{node}'. Nothing was requested.",
        )

    # A cluster id needs no `prime factory status` lookup (1.5s warm, 13s cold).
    guessed = bool(CLUSTER_ID.fullmatch(cluster))
    status_entry: Optional[FactoryCluster] = None
    if guessed:
        cluster_id = cluster
    else:
        cluster_id, status_entry = _resolve_cluster_id(cluster, team, json_mode)
    if status_entry is not None and status_entry.reboot_supported is False:
        _fail(json_mode, "not_supported", _not_supported_message(cluster))
    target = cluster if cluster == cluster_id else f"{cluster} ({cluster_id})"

    err_console.print(
        f"[yellow]Reboot node '{escape(node)}' on cluster '{escape(target)}'.[/yellow]"
    )
    err_console.print(GRACEFUL_NOTE)

    if confirm is None:
        try:
            typed = typer.prompt(
                f"Type the node name ({node}) to confirm",
                default="",
                show_default=False,
                err=json_mode,
            )
        except typer.Abort:
            _fail(json_mode, "cancelled", "Cancelled. Nothing was requested.")
        if typed != node:
            _fail(
                json_mode,
                "confirmation_mismatch",
                f"'{typed}' does not match node '{node}'. Nothing was requested.",
            )

    client = FactoryNodeRebootClient(APIClient())
    try:
        try:
            response = client.request_reboot(cluster_id, node, node)
        except NodeRebootRequestError as e:
            # An id-shaped selector skipped the lookup; a 404 changed nothing on
            # the server, so it is safe to resolve it as a name and send again.
            if not guessed or e.status_code != 404:
                raise
            resolved, retry_entry = _resolve_cluster_id(cluster, team, json_mode)
            if retry_entry is not None and retry_entry.reboot_supported is False:
                _fail(json_mode, "not_supported", _not_supported_message(cluster))
            if resolved == cluster_id:
                raise
            response = client.request_reboot(resolved, node, node)
    except UnauthorizedError as e:
        _fail(
            json_mode,
            "unauthorized",
            f"{e} Node reboots need an owner-issued API key with the factory:write scope.",
        )
    except NodeRebootRequestError as e:
        if isinstance(e.__cause__, APITimeoutError):
            _fail(
                json_mode,
                "server_error",
                "The request timed out; the reboot may still have been requested. Check "
                "`prime factory nodes` before retrying (a repeat request reports it as pending).",
            )
        _fail(json_mode, *_request_error(e, cluster, node, bool(team or Config().team_id)))
    except APIError as e:
        _fail(json_mode, "server_error", str(e))

    if json_mode:
        output_data_as_json(response, console)
        return

    requested_at = response.get("requestedAt")
    console.print(f"[green]Reboot requested for node '{escape(node)}'.[/green]")
    state = "reboot pending"
    if isinstance(requested_at, str) and requested_at:
        state += f" (requested {escape(requested_at)})"
    console.print(f"State: {state}")
    console.print(
        "[dim]The cluster picks the request up within about 15 minutes, drains the node, "
        "reboots it and re-validates it. Follow it with `prime factory nodes`.[/dim]"
    )


__all__ = ["REBOOT_JSON_HELP", "node_reboot"]
