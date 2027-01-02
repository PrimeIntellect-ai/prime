"""`prime billing report` — export billing line items for a date range.

Modeled on ``modal billing report``: table by default, ``--csv`` / ``--json``
for piping to a file or ``jq``. Only the report goes to stdout; progress and
errors go to stderr.
"""

import csv
import json
import sys
from datetime import date, datetime
from typing import Any, Dict, List, Optional

import typer
from rich.markup import escape as rich_escape

from prime_cli.api.billing import BillingClient, BillingReportItem, BillingReportPage
from prime_cli.core import APIClient, APIError, Config
from prime_cli.utils import PlainTyper, build_table, get_console
from prime_cli.utils.formatters import format_usd

app = PlainTyper(help="Export billing data", no_args_is_help=True)
console = get_console()

MAX_RANGE_DAYS = 366

REPORT_COLUMNS = (
    "period_start",
    "period_end",
    "resource_type",
    "resource_id",
    "resource_name",
    "quantity",
    "unit",
    "amount_usd",
    "credits_covered_usd",
    "currency",
    "wallet_id",
    "team_id",
)

BILLING_REPORT_HELP = "Output columns (--csv header, --json object keys):\n  " + ", ".join(
    REPORT_COLUMNS
)


def _parse_day(value: str, flag: str) -> date:
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError:
        raise typer.BadParameter(f"expected YYYY-MM-DD, got {value!r}", param_hint=flag)


def _validate_range(start: date, end: date) -> None:
    if end <= start:
        raise typer.BadParameter("must be after --start (end is exclusive)", param_hint="--end")
    if (end - start).days > MAX_RANGE_DAYS:
        raise typer.BadParameter(
            f"date range cannot exceed {MAX_RANGE_DAYS} days", param_hint="--end"
        )


def _row(item: BillingReportItem, wallet_id: str, team_id: Optional[str]) -> Dict[str, Any]:
    data = item.model_dump(mode="json", exclude={"id"})
    data["wallet_id"] = wallet_id
    data["team_id"] = team_id
    return {column: data.get(column) for column in REPORT_COLUMNS}


def _write_csv(rows: List[Dict[str, Any]]) -> None:
    writer = csv.DictWriter(sys.stdout, fieldnames=REPORT_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: "" if v is None else v for k, v in row.items()})
    sys.stdout.flush()


def _write_json(rows: List[Dict[str, Any]]) -> None:
    sys.stdout.write(json.dumps(rows, indent=2))
    sys.stdout.write("\n")
    sys.stdout.flush()


def _format_quantity(item: BillingReportItem) -> str:
    if item.quantity is None:
        return ""
    unit = f" {item.unit.replace('_', '-')}s" if item.unit else ""
    return f"{item.quantity:.2f}{unit}"


def _format_resource(item: BillingReportItem) -> str:
    if item.resource_name and item.resource_id:
        return f"{rich_escape(item.resource_name)} [dim]({rich_escape(item.resource_id)})[/dim]"
    return rich_escape(item.resource_name or item.resource_id or "")


def _print_table(items: List[BillingReportItem], start: date, end: date, scope_label: str) -> None:
    title = f"Billing report {start.isoformat()} → {end.isoformat()} ({scope_label})"
    if not items:
        console.print(f"[bold]{title}[/bold]")
        console.print("[dim]No billing line items in this range.[/dim]")
        return

    table = build_table(
        title,
        [
            ("Last billed", "dim"),
            ("Product", "cyan"),
            ("Resource", "white"),
            ("Quantity", "white"),
            ("Credits", "yellow"),
            ("Cost", "green"),
        ],
        show_lines=False,
    )
    for item in items:
        table.add_row(
            item.period_end.strftime("%Y-%m-%d"),
            rich_escape(item.resource_type),
            _format_resource(item),
            _format_quantity(item),
            format_usd(item.credits_covered_usd) if item.credits_covered_usd else "",
            format_usd(item.amount_usd),
        )
    total = sum(item.amount_usd for item in items)
    credits = sum(item.credits_covered_usd for item in items)
    table.add_section()
    table.add_row(
        "[bold]Total[/bold]",
        "",
        f"[dim]{len(items)} line items[/dim]",
        "",
        format_usd(credits) if credits else "",
        f"[bold]{format_usd(total)}[/bold]",
    )
    console.print(table)
    console.print(
        "[dim]Each line item is the resource's running total as of its last billing.[/dim]"
    )


def _scope_label(config: Config, team_id: Optional[str], team_from_flag: bool) -> str:
    if not team_id:
        return "personal"
    if not team_from_flag and not config.team_id_from_env and config.team_name:
        return f"team {rich_escape(config.team_name)}"
    return f"team {rich_escape(team_id)}"


@app.command("report", epilog=BILLING_REPORT_HELP)
def report(
    start: str = typer.Option(..., "--start", help="First day to include, YYYY-MM-DD (UTC)"),
    end: str = typer.Option(
        ..., "--end", help="Day after the last one to include, YYYY-MM-DD (UTC, exclusive)"
    ),
    team: Optional[str] = typer.Option(
        None,
        "--team",
        "-t",
        help="Team ID to report on (defaults to the team selected with `prime switch`)",
    ),
    as_csv: bool = typer.Option(False, "--csv", help="Write CSV to stdout"),
    as_json: bool = typer.Option(False, "--json", help="Write a JSON array to stdout"),
) -> None:
    """Export billing line items last billed in a date range.

    A line item is one resource's billing record (pod, disk, sandbox,
    training run, inference endpoint, ...) and is included when its most
    recent billing falls in [--start, --end).

    Example:

        prime billing report --start 2026-12-01 --end 2027-01-01

        prime billing report --start 2026-12-01 --end 2027-01-01 --csv > report.csv
    """
    if as_csv and as_json:
        raise typer.BadParameter("use only one of --csv or --json", param_hint="--csv")
    start_day = _parse_day(start, "--start")
    end_day = _parse_day(end, "--end")
    _validate_range(start_day, end_day)

    config = Config()
    team_id = team or config.team_id
    err_console = get_console(stderr=True)
    client = BillingClient(APIClient())

    status = err_console.status("Fetching billing report…")
    # Plain / non-interactive consoles return a bare context manager.
    update_status = getattr(status, "update", None)
    fetched = 0
    wallet_id = ""

    def on_page(page: BillingReportPage) -> None:
        nonlocal fetched, wallet_id
        fetched += len(page.items)
        wallet_id = page.wallet_id
        if update_status is not None and page.next_cursor:
            update_status(f"Fetching billing report… {fetched} line items")

    try:
        with status:
            items = client.get_report(start_day, end_day, team_id=team_id, on_page=on_page)
    except APIError as exc:
        err_console.print(f"[red]Error: {exc}[/red]")
        raise typer.Exit(1) from exc

    if as_csv or as_json:
        rows = [_row(item, wallet_id, team_id) for item in items]
        if as_csv:
            _write_csv(rows)
        else:
            _write_json(rows)
        return

    _print_table(items, start_day, end_day, _scope_label(config, team_id, team is not None))
