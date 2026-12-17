import asyncio
import signal
from enum import Enum
from typing import Any, List, Optional

import typer
from rich.table import Table

from prime_cli.utils import (
    PlainTyper,
    get_console,
    human_age,
    iso_timestamp,
    output_data_as_json,
    validate_output_format,
)
from prime_cli.utils.prompt import confirm_or_skip

app = PlainTyper(help="Manage tunnels for exposing local services", no_args_is_help=True)
console = get_console()


class TunnelAccess(str, Enum):
    owner = "owner"
    team = "team"


def _create_tunnel_client() -> Any:
    from prime_tunnel.core.client import TunnelClient

    return TunnelClient()


def _format_tunnel_for_output(tunnel) -> dict:
    created_at = tunnel.created_at
    return {
        "tunnel_id": tunnel.tunnel_id,
        "name": tunnel.name,
        "url": tunnel.url,
        "hostname": tunnel.hostname,
        "status": tunnel.status or "UNKNOWN",
        "labels": tunnel.labels,
        "local_port": tunnel.local_port,
        "http_user": getattr(tunnel, "http_user", None),
        "access": getattr(tunnel, "access", None),
        "user_id": tunnel.user_id,
        "team_id": tunnel.team_id,
        "created_at": iso_timestamp(created_at) if created_at else None,
        "created": human_age(created_at) if created_at else None,
        "expires_at": iso_timestamp(tunnel.expires_at),
    }


def _access_label(access: Optional[str], http_user: Optional[str]) -> str:
    if access:
        return f"Prime ({access})"
    return "Basic" if http_user else "Public"


@app.command("start")
def start_tunnel(
    port: int = typer.Option(8765, "--port", "-p", help="Local port to tunnel"),
    name: Optional[str] = typer.Option(None, "--name", "-n", help="Friendly name for the tunnel"),
    labels: Optional[List[str]] = typer.Option(
        None,
        "--label",
        "-l",
        help="Labels/tags for the tunnel. Can be specified multiple times.",
    ),
    team_id: Optional[str] = typer.Option(
        None,
        "--team-id",
        help="Team for the tunnel (defaults to your configured team). Does not restrict access.",
    ),
    access: Optional[TunnelAccess] = typer.Option(
        None,
        "--access",
        help=(
            "Require Prime sign-in. Choose owner for just you or team for current members "
            "of the selected team. Cannot be combined with --basic-auth."
        ),
    ),
    basic_auth: Optional[str] = typer.Option(
        None,
        "--basic-auth",
        "--auth",
        metavar="USER",
        help="Require HTTP Basic auth with this username. The generated password is shown once.",
    ),
) -> None:
    """Expose a local port. Tunnels are public unless you use --access or --basic-auth."""

    if access is not None and basic_auth is not None:
        console.print("[red]Cannot combine --access and --basic-auth (alias --auth)[/red]")
        raise typer.Exit(1)
    http_user: Optional[str] = None
    if basic_auth is not None:
        http_user = basic_auth.strip()
        if (
            not 1 <= len(http_user) <= 64
            or ":" in http_user
            or not all("!" <= ch <= "~" for ch in http_user)
        ):
            console.print(
                "[red]Invalid --basic-auth username.[/red] "
                "Use 1–64 printable ASCII characters without spaces or ':'.",
                style="bold",
            )
            raise typer.Exit(1)

    async def run_tunnel():
        from prime_tunnel import Config, Tunnel
        from prime_tunnel.exceptions import (
            TunnelConnectionError,
            TunnelLimitReachedError,
            TunnelTimeoutError,
        )

        # Resolve the selected team before starting frpc or downloading its binary.
        selected_team = team_id
        if access is not None and selected_team is None:
            selected_team = Config().team_id
        if access == TunnelAccess.team and not (selected_team and selected_team.strip()):
            raise ValueError("Use --team-id or configure a team for --access team")

        tunnel = Tunnel(
            local_port=port,
            name=name,
            team_id=selected_team,
            labels=labels,
            http_user=http_user,
            **({"access": access.value} if access else {}),
        )

        shutdown_event = asyncio.Event()

        def signal_handler():
            console.print("\n[yellow]Shutting down tunnel...[/yellow]")
            shutdown_event.set()

        loop = asyncio.get_event_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, signal_handler)
            except NotImplementedError:
                # Windows doesn't support add_signal_handler
                pass

        try:
            url = await tunnel.start()
            console.print("\n[green]Tunnel started successfully![/green]")
            console.print(f"[bold]URL:[/bold] {url}")
            console.print(f"[bold]Tunnel ID:[/bold] {tunnel.tunnel_id}")
            if access:
                console.print(f"[bold]Access:[/bold] {_access_label(access.value, None)}")
                if selected_team:
                    console.print(f"[bold]Team ID:[/bold] {selected_team}")
            if http_user:
                console.print(f"[bold]Basic auth user:[/bold] {http_user}")
                console.print(f"[bold]Basic auth password:[/bold] {tunnel.http_password}")
                console.print(
                    "[yellow]Save this password - it is shown only once and "
                    "cannot be retrieved later[/yellow]"
                )
            console.print(f"\n[dim]Forwarding to localhost:{port}[/dim]")
            console.print("[dim]Press Ctrl+C to stop the tunnel[/dim]\n")

            # Monitor tunnel health while waiting for shutdown signal
            while not shutdown_event.is_set():
                if not tunnel.is_running:
                    output = "\n".join(tunnel.recent_output) or "(no output captured)"
                    raise TunnelConnectionError(
                        message=(
                            f"Tunnel process exited unexpectedly\n--- frpc output ---\n{output}"
                        ),
                        tunnel_id=tunnel.tunnel_id,
                    )
                try:
                    await asyncio.wait_for(shutdown_event.wait(), timeout=2.0)
                except asyncio.TimeoutError:
                    pass

        except TunnelConnectionError as e:
            console.print(f"\n[red]Tunnel error:[/red] {e}", style="bold")
            if e.tunnel_id:
                console.print(f"[dim]Tunnel ID: {e.tunnel_id}[/dim]")
            raise typer.Exit(1)
        except TunnelLimitReachedError as e:
            console.print(f"\n[red]Tunnel limit reached:[/red] {e}", style="bold")
            console.print("[dim]Delete an existing tunnel before creating a new one.[/dim]")
            raise typer.Exit(1)
        except TunnelTimeoutError as e:
            console.print(f"\n[red]Connection timed out:[/red] {e}", style="bold")
            raise typer.Exit(1)
        except Exception as e:
            console.print(f"[red]Error:[/red] {e}", style="bold")
            raise typer.Exit(1)
        finally:
            await tunnel.stop()
            console.print("[green]Tunnel stopped[/green]")

    try:
        asyncio.run(run_tunnel())
    except KeyboardInterrupt:
        pass
    except typer.Exit:
        raise
    except Exception as e:
        console.print(f"[red]Error:[/red] {e}", style="bold")
        raise typer.Exit(1)


@app.command("list")
def list_tunnels(
    team_id: Optional[str] = typer.Option(
        None,
        "--team-id",
        help="Team ID to list team tunnels (uses config team_id if not specified)",
    ),
    labels: Optional[List[str]] = typer.Option(
        None,
        "--label",
        "-l",
        help="Filter by labels. Can be specified multiple times.",
    ),
    status: Optional[str] = typer.Option(None, "--status", help="Filter by status"),
    sort_by: str = typer.Option(
        "createdAt",
        "--sort-by",
        help="Sort field: createdAt, status, name, expiresAt, connectedAt",
    ),
    sort_order: str = typer.Option(
        "desc",
        "--sort-order",
        help="Sort order: asc or desc",
    ),
    page: int = typer.Option(1, "--page", "-p", help="Page number"),
    num: int = typer.Option(50, "--num", "-n", help="Items per page"),
    output: str = typer.Option("table", "--output", "-o", help="Output format: table or json"),
) -> None:
    """List active tunnels."""
    validate_output_format(output, console)

    async def fetch_tunnels():
        client = _create_tunnel_client()
        try:
            return await client.list_tunnels_page(
                team_id=team_id,
                labels=labels,
                status=status,
                page=page,
                per_page=num,
                sort_by=sort_by,
                sort_order=sort_order,
            )
        finally:
            await client.close()

    try:
        page_result = asyncio.run(fetch_tunnels())
    except Exception as e:
        console.print(f"[red]Error:[/red] {e}", style="bold")
        raise typer.Exit(1)

    tunnels = page_result.tunnels
    total = page_result.total
    has_next = page_result.has_next

    tunnels_data = [_format_tunnel_for_output(tunnel) for tunnel in tunnels]
    if output == "json":
        output_data_as_json(
            {
                "tunnels": tunnels_data,
                "total": total,
                "page": page,
                "per_page": num,
                "has_next": has_next,
            },
            console,
        )
        return

    if not tunnels:
        console.print("[dim]No active tunnels[/dim]")
        return

    table = Table(title=f"Active Tunnels (Total: {total})")
    table.add_column("Tunnel ID", style="cyan")
    table.add_column("Name", style="blue")
    table.add_column("User ID", style="magenta")
    table.add_column("URL", style="green")
    table.add_column("Access")
    table.add_column("Status")
    table.add_column("Labels")
    table.add_column("Created")

    for tunnel_data in tunnels_data:
        status_display = tunnel_data["status"]
        normalized_status = str(status_display).upper()
        if normalized_status == "CONNECTED":
            status_display = "[green]connected[/green]"
        elif normalized_status == "PENDING":
            status_display = "[yellow]pending[/yellow]"
        elif normalized_status == "DISCONNECTED":
            status_display = "[red]disconnected[/red]"
        elif normalized_status == "EXPIRED":
            status_display = "[dim]expired[/dim]"

        table.add_row(
            tunnel_data["tunnel_id"],
            tunnel_data["name"] or "",
            tunnel_data["user_id"] or "",
            tunnel_data["url"],
            _access_label(tunnel_data["access"], tunnel_data["http_user"]),
            status_display,
            ", ".join(tunnel_data["labels"]) if tunnel_data["labels"] else "-",
            tunnel_data["created"] or "-",
        )

    console.print(table)

    start = (page - 1) * num + 1
    end = start + len(tunnels) - 1
    console.print(f"\n[dim]Page {page} • showing {start}-{end} of {total} tunnel(s)[/dim]")
    if has_next:
        console.print(f"[dim]Use --page {page + 1} to see more.[/dim]")


@app.command("status")
def tunnel_status(
    tunnel_id: str = typer.Argument(..., help="Tunnel ID to check"),
) -> None:
    """Get status of a specific tunnel."""

    async def fetch_status():
        client = _create_tunnel_client()
        try:
            return await client.get_tunnel(tunnel_id)
        finally:
            await client.close()

    try:
        tunnel = asyncio.run(fetch_status())
    except Exception as e:
        console.print(f"[red]Error:[/red] {e}", style="bold")
        raise typer.Exit(1)

    if not tunnel:
        console.print(f"[red]Tunnel not found:[/red] {tunnel_id}")
        raise typer.Exit(1)

    console.print(f"[bold]Tunnel ID:[/bold] {tunnel.tunnel_id}")
    console.print(f"[bold]URL:[/bold] {tunnel.url}")
    console.print(f"[bold]Hostname:[/bold] {tunnel.hostname}")
    console.print(f"[bold]Status:[/bold] {tunnel.status or 'unknown'}")
    access = _access_label(getattr(tunnel, "access", None), getattr(tunnel, "http_user", None))
    console.print(f"[bold]Access:[/bold] {access}")
    if tunnel.team_id:
        console.print(f"[bold]Team ID:[/bold] {tunnel.team_id}")
    if tunnel.labels:
        console.print(f"[bold]Labels:[/bold] {', '.join(tunnel.labels)}")
    console.print(f"[bold]Expires At:[/bold] {tunnel.expires_at}")


@app.command("stop")
def stop_tunnel(
    tunnel_ids: Optional[List[str]] = typer.Argument(
        None,
        help=(
            "Explicit tunnel ID(s) to stop, space- or comma-separated. "
            "Cannot be combined with --all, --label, or --status (those select "
            "tunnels by filter instead)."
        ),
    ),
    all: bool = typer.Option(
        False,
        "--all",
        "-a",
        help=(
            "Stop every tunnel in scope (your own by default; add --all-users "
            "for all members of a team). Cannot be combined with tunnel IDs or "
            "--label; may be narrowed with --status."
        ),
    ),
    labels: Optional[List[str]] = typer.Option(
        None,
        "--label",
        "-l",
        help=(
            "Stop tunnels carrying ALL of the given labels (AND match, not OR). "
            "Repeatable, e.g. -l dev -l preview. Cannot be combined with tunnel "
            "IDs or --all; may be narrowed with --status."
        ),
    ),
    status: Optional[str] = typer.Option(
        None,
        "--status",
        help=(
            "Stop only tunnels currently in this status: pending, connected, or "
            "disconnected (case-insensitive). Use alone to stop all tunnels in "
            "that status, or combine with --all/--label to narrow further. "
            "Cannot be combined with explicit tunnel IDs."
        ),
    ),
    team_id: Optional[str] = typer.Option(
        None,
        "--team-id",
        help=(
            "Team whose tunnels to target for --all/--label/--status "
            "(defaults to your configured team_id). Required when using "
            "--all-users."
        ),
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation prompt"),
    only_mine: bool = typer.Option(
        True,
        "--only-mine/--all-users",
        "-m/-A",
        help=(
            "Scope for filter deletes (--all/--label/--status): --only-mine "
            "(default) restricts to tunnels you own; --all-users targets every "
            "team member's tunnels and requires a team."
        ),
        show_default=True,
    ),
) -> None:
    """Stop and delete one or more tunnels.

    Select tunnels in exactly one of two ways: pass explicit tunnel IDs, or use
    the filter flags --all/--label/--status (which can be combined with each
    other but not with explicit IDs). --only-mine/--all-users controls whether
    filter deletes apply to just your tunnels or all members of a team.
    """

    if tunnel_ids and (all or labels or status):
        console.print(
            "[red]Error:[/red] Tunnel IDs cannot be combined with --all, --label, or --status"
        )
        raise typer.Exit(1)

    if all and labels:
        console.print("[red]Error:[/red] Use only one of --all or --label")
        raise typer.Exit(1)

    if not all and not tunnel_ids and not labels and not status:
        console.print("[red]Error:[/red] Must specify tunnel IDs, --all, --label, or --status")
        raise typer.Exit(1)

    if status is not None:
        status = status.strip().lower()
        allowed_statuses = {"pending", "connected", "disconnected"}
        if status not in allowed_statuses:
            console.print(
                "[red]Error:[/red] --status must be one of: " + ", ".join(sorted(allowed_statuses))
            )
            raise typer.Exit(1)

    parsed_ids: List[str] = []
    if tunnel_ids:
        raw_ids: List[str] = []
        for id_string in tunnel_ids or []:
            if "," in id_string:
                raw_ids.extend([id_.strip() for id_ in id_string.split(",") if id_.strip()])
            else:
                raw_ids.append(id_string.strip())

        seen = set()
        for tunnel_id in raw_ids:
            if tunnel_id and tunnel_id not in seen:
                parsed_ids.append(tunnel_id)
                seen.add(tunnel_id)

        if not parsed_ids:
            console.print("[red]Error:[/red] No valid tunnel IDs provided")
            raise typer.Exit(1)

    is_filter_delete = bool(all or labels or status)

    if is_filter_delete:

        async def validate_filter_scope() -> None:
            client = _create_tunnel_client()
            try:
                scoped_user_id = client.config.user_id if only_mine else None
                scoped_team_id = team_id if team_id is not None else client.config.team_id
                if only_mine and not scoped_user_id:
                    raise ValueError(
                        "Cannot resolve current user ID for scoped bulk delete. "
                        "Run `prime login`, set PRIME_USER_ID, or delete explicit tunnel IDs."
                    )
                if not only_mine and not scoped_team_id:
                    raise ValueError("all_users requires a team ID")
            finally:
                await client.close()

        try:
            asyncio.run(validate_filter_scope())
        except Exception as e:
            console.print(f"[red]Error:[/red] {e}", style="bold")
            raise typer.Exit(1)

        filter_parts: List[str] = []
        if status:
            filter_parts.append(f"status '{status}'")
        if labels:
            filter_parts.append(f"label(s) {', '.join(labels)}")
        subject = f"tunnels matching {' and '.join(filter_parts)}" if filter_parts else "tunnels"

        if team_id and only_mine:
            who = f"your {subject} in team {team_id}"
        elif team_id and not only_mine:
            who = f"all {subject} in team {team_id}"
        elif not only_mine:
            who = f"all {subject} (all users)"
        else:
            who = f"your {subject}"

        confirmation_msg = f"Are you sure you want to stop {who}? This action cannot be undone."
        cancel_msg = "Stop cancelled"
    elif len(parsed_ids) == 1:
        confirmation_msg = f"Are you sure you want to stop tunnel {parsed_ids[0]}?"
        cancel_msg = "Stop cancelled"
    else:
        confirmation_msg = f"Are you sure you want to stop {len(parsed_ids)} tunnel(s)?"
        cancel_msg = "Bulk stop cancelled"

    if not confirm_or_skip(confirmation_msg, yes):
        console.print(cancel_msg)
        return

    async def delete_tunnels() -> tuple[List[str], List[dict], List[dict]]:
        client = _create_tunnel_client()
        succeeded: List[str] = []
        not_found: List[dict] = []
        failed: List[dict] = []
        try:
            if parsed_ids:
                result = await client.bulk_delete_tunnels(parsed_ids)
            else:
                scoped_team_id = team_id if team_id is not None else client.config.team_id
                scoped_user_id = client.config.user_id if only_mine else None
                if only_mine and not scoped_user_id:
                    raise ValueError(
                        "Cannot resolve current user ID for scoped bulk delete. "
                        "Run `prime login`, set PRIME_USER_ID, or delete explicit tunnel IDs."
                    )
                result = await client.bulk_delete_tunnels(
                    labels=labels or None,
                    status=status,
                    team_id=scoped_team_id,
                    user_id=scoped_user_id,
                    all_users=not only_mine,
                )
            succeeded = result.get("succeeded", [])
            for failure in result.get("failed", []):
                tid = failure.get("tunnel_id", "")
                error = failure.get("error", "Unknown error")
                if "not found" in error.lower():
                    not_found.append({"tunnel_id": tid, "error": error})
                else:
                    failed.append({"tunnel_id": tid, "error": error})
        except Exception as e:
            succeeded = []
            not_found = []
            failed_ids = parsed_ids if parsed_ids else ["*"]
            failed = [{"tunnel_id": tid, "error": str(e)} for tid in failed_ids]
        finally:
            await client.close()
        return succeeded, not_found, failed

    try:
        with console.status("[bold blue]Stopping tunnel(s)...", spinner="dots"):
            succeeded, not_found, failed = asyncio.run(delete_tunnels())
    except Exception as e:
        console.print(f"[red]Error:[/red] {e}", style="bold")
        raise typer.Exit(1)

    if len(parsed_ids) == 1 and succeeded and not all:
        console.print(f"[green]Tunnel deleted:[/green] {parsed_ids[0]}")
        return

    total_failed = len(not_found) + len(failed)
    total_processed = len(succeeded) + total_failed
    console.print(f"\n[green]Processed {total_processed} tunnel(s)[/green]")

    if succeeded:
        console.print(
            f"\n[bold green]Successfully deleted {len(succeeded)} tunnel(s):[/bold green]"
        )
        for tunnel_id in succeeded:
            console.print(f"  ✓ {tunnel_id}")

    if not_found:
        console.print(f"\n[bold yellow]Not found ({len(not_found)}):[/bold yellow]")
        for failure in not_found:
            console.print(f"  - {failure['tunnel_id']}")

    if failed:
        console.print(f"\n[bold red]Failed to delete {len(failed)} tunnel(s):[/bold red]")
        for failure in failed:
            console.print(f"  ✗ {failure['tunnel_id']}: {failure['error']}")

    if total_failed > 0:
        raise typer.Exit(1)

    if parsed_ids:
        console.print("[green]All specified tunnels deleted successfully[/green]")
    else:
        console.print("[green]All matching tunnels deleted successfully[/green]")
