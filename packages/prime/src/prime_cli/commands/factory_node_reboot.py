"""`prime factory reboot` — request a graceful reboot of one cluster node."""

import json
from typing import NoReturn, Optional

import typer
from rich.markup import escape

from ..api.factory_node_reboot import (
    FactoryNodeRebootClient,
    NodeRebootRequestError,
    is_node_name,
)
from ..client import APIClient, APIError
from ..core.client import APITimeoutError, UnauthorizedError
from ..utils import get_console, json_output_help, output_data_as_json
from .factory_clusters import _resolve_cluster_id

console = get_console()

REBOOT_JSON_HELP = json_output_help(
    ". = {nodeName, requestedAt} — the API response, echoed as-is",
    "requestedAt: when the reboot was requested (ISO 8601 UTC); the reboot is pending",
    "Errors go to stderr as {error: {code, message}}; code: invalid_argument,",
    "  ambiguous_cluster, confirmation_mismatch, cancelled, bad_request, not_found,",
    "  unauthorized, forbidden, already_pending, cluster_unreachable, server_error",
    "Exit codes (all output modes): 0 requested, 1 other error or cancelled,",
    "  2 invalid usage or confirmation mismatch, 3 cluster/node not found or no access,",
    "  4 unauthorized or not a team admin, 5 cluster unreachable, 6 reboot already pending",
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
    "server_error": 1,
}

GRACEFUL_NOTE = (
    "This is a graceful reboot. The cluster first drains the node from Slurm and "
    "Kubernetes, then reboots and re-validates it, respecting maintenance windows. "
    "It can take up to about 15 minutes for the reboot to start."
)
UNREACHABLE_MESSAGE = "The cluster could not be reached. Try again in a few minutes."


def _fail(json_mode: bool, code: str, message: str) -> NoReturn:
    """JSON mode: one ``{"error": {code, message}}`` object on stderr; else the human line."""
    if json_mode:
        typer.echo(json.dumps({"error": {"code": code, "message": message}}), err=True)
    else:
        console.print(f"[red]Error:[/red] {escape(message)}")
    raise typer.Exit(ERROR_EXIT_CODES[code])


def _request_error(error: NodeRebootRequestError, cluster: str, node: str) -> tuple[str, str]:
    """``(code, message)`` for a refused request.

    Only the API's own ``detail`` sentence is shown, and never for 5xx, where
    the CLI's fixed wording stands in for whatever the server or cluster said.
    """
    status, detail = error.status_code, error.api_message
    if status == 400 or status == 422:
        return "bad_request", detail or "This node can't be rebooted from here."
    if status == 403:
        return "forbidden", detail or "Only team admins can reboot nodes."
    if status == 404:
        return "not_found", (
            f"Cluster '{cluster}' or its node '{node}' was not found, or you are not a "
            "member of the cluster's team. Run `prime factory nodes` to see your nodes."
        )
    if status == 409:
        return "already_pending", detail or "A reboot is already pending for this node."
    if status is not None and status >= 500:
        return "cluster_unreachable", UNREACHABLE_MESSAGE
    if status is not None:
        return "server_error", f"The reboot could not be requested (HTTP {status})."
    return "server_error", "The reboot could not be requested. Try again in a few minutes."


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

    cluster_id = _resolve_cluster_id(cluster, team, json_mode)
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

    try:
        response = FactoryNodeRebootClient(APIClient()).request_reboot(cluster_id, node, node)
    except UnauthorizedError as e:
        _fail(json_mode, "unauthorized", str(e))
    except NodeRebootRequestError as e:
        if isinstance(e.__cause__, APITimeoutError):
            _fail(
                json_mode,
                "server_error",
                "The request timed out; the reboot may still have been requested. Check "
                "`prime factory nodes` before retrying (a repeat request reports it as pending).",
            )
        _fail(json_mode, *_request_error(e, cluster, node))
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
