"""`prime limits` — view account limits and file limit increase requests."""

import sys
from typing import Any, Dict, List, Optional

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from prime_cli.api.limits import (
    LIMIT_CATEGORIES,
    MAX_PAGE_SIZE,
    REASON_MAX_LENGTH,
    REASON_MIN_LENGTH,
    REQUEST_STATUSES,
    Limit,
    LimitIncreaseRequest,
    LimitsClient,
    Number,
)
from prime_cli.core import APIClient, APIError, Config, is_http_status

from ..utils import (
    PlainTyper,
    get_console,
    json_output_help,
    output_data_as_json,
    prompt_validated,
    sanitize_terminal_text,
    select_item_interactive,
    validate_output_format,
)
from ..utils.time_utils import format_time_ago
from .config import validate_team_id

app = PlainTyper(help="View account limits and request limit increases", no_args_is_help=True)
requests_app = PlainTyper(
    help="List, inspect and cancel limit increase requests", no_args_is_help=True
)
app.add_typer(requests_app, name="requests")

console = get_console()

_REQUEST_FIELDS = (
    "id, wallet_id, team_id?, limit_key, label, unit, current_value, requested_value, "
    "approved_value?, reason, status, reviewer_note?, reviewed_at?, requested_by_user_id?, "
    "created_at, updated_at"
)
LIMITS_JSON_HELP = json_output_help(
    ". = {wallet_id, team_id?, limits: [{key, label, description, category, unit, "
    "current_value, default_value, current_usage?, requestable, max_requestable_value?, "
    "pending_request?}]}"
)
REQUEST_JSON_HELP = json_output_help(f". = {{{_REQUEST_FIELDS}}}")
REQUESTS_LIST_JSON_HELP = json_output_help(
    f".data[] = {{{_REQUEST_FIELDS}}}",
    ". = {data, total_count, offset, limit}",
)

STATUS_COLORS = {
    "pending": "yellow",
    "approved": "green",
    "rejected": "red",
    "canceled": "dim",
}

TEAM_OPTION = typer.Option(
    None,
    "--team",
    "-t",
    help="Team ID whose wallet to use (defaults to the selected account context)",
)
OUTPUT_OPTION = typer.Option("table", "--output", "-o", help="Output format: table or json")
JSON_OPTION = typer.Option(False, "--json", help="Print JSON (same as --output json)")


def _client() -> LimitsClient:
    return LimitsClient(APIClient())


def _is_interactive() -> bool:
    return sys.stdin.isatty()


def _resolve_output(output: str, json_output: bool) -> str:
    output = "json" if json_output else output
    validate_output_format(output, console)
    return output


def _err_console(output: str) -> Console:
    # JSON mode keeps stdout strictly data: everything else goes to stderr.
    return get_console(stderr=True) if output == "json" else console


def _safe(text: str, *, allow_newlines: bool = False) -> str:
    return escape(sanitize_terminal_text(text, allow_newlines=allow_newlines))


def _tokens_url() -> str:
    return f"{Config().frontend_url.rstrip('/')}/dashboard/tokens"


def _is_missing_scope_401(error: APIError) -> bool:
    if not is_http_status(error, 401):
        return False
    # APIClient appends generic "(key source: ...). ... token permissions." to every 401;
    # check the server message prefix so plain invalid-key 401s don't get a scope hint.
    lead = str(error).split(" (key source:", 1)[0].lower()
    return "token permission missing" in lead or "permission" in lead or "scope" in lead


def _fail(err: Console, message: str, hint: Optional[str] = None) -> typer.Exit:
    """Print the error; the caller raises the returned exit."""
    err.print(f"[red]Error:[/red] {_safe(message, allow_newlines=True)}")
    if hint:
        err.print(f"[dim]{_safe(hint, allow_newlines=True)}[/dim]")
    return typer.Exit(1)


def _cancelled(err: Console = console) -> typer.Exit:
    err.print("\n[dim]Cancelled.[/dim]")
    return typer.Exit()


def _api_fail(
    err: Console,
    error: APIError,
    action: str = "read",
    limit_key: Optional[str] = None,
    team_arg: str = "",
) -> typer.Exit:
    """Print an API error with a hint for the failures a user can act on.

    `action` is "read" (wallet-scoped reads), "get", "create" or "cancel".
    `team_arg` is the `--team` flag to repeat in suggested commands.
    """
    writes = action in ("create", "cancel")
    hint: Optional[str] = None
    if _is_missing_scope_401(error):
        scope = "billing:write" if writes else "billing:read"
        hint = (
            f"This needs an API key with the {scope} scope; create one at {_tokens_url()} "
            "or run `prime login`."
        )
    elif is_http_status(error, 403):
        scope = "billing:write" if writes else "billing:read"
        hint = (
            f"This needs an API key with the {scope} scope; create one at {_tokens_url()}. "
            "A team wallet also needs you to be a member of the team"
            + (", and only team admins can create or cancel requests." if writes else ".")
        )
    elif is_http_status(error, 404):
        if action in ("get", "cancel"):
            hint = "Check the request ID with `prime limits requests list`."
        else:
            hint = "Check --team or the selected team (`prime whoami`)."
    elif is_http_status(error, 409):
        if action == "create":
            filter_hint = f" --limit-key {limit_key}" if limit_key else ""
            hint = (
                "A pending request already exists for this limit. See it with "
                f"`prime limits requests list --status pending{filter_hint}{team_arg}`, or cancel "
                "it with `prime limits requests cancel <request_id>`."
            )
        else:
            hint = "Only pending requests can be canceled."
    elif is_http_status(error, 422) and action == "create":
        hint = (
            f"The reason must be {REASON_MIN_LENGTH}-{REASON_MAX_LENGTH} characters and the "
            "requested value a positive whole number."
        )
    elif is_http_status(error, 429):
        hint = "Too many requests; wait a moment and try again."
    elif is_http_status(error, 400) and action == "create":
        hint = (
            f"`prime limits list --requestable{team_arg}` shows each limit's current value "
            "and the most you can request."
        )
    return _fail(err, str(error), hint)


def _resolve_team(team: Optional[str], err: Console) -> Optional[str]:
    """The wallet's team: `--team`, else the selected account context (None = personal)."""
    if team is None:
        return Config().team_id
    team = team.strip()
    if not team or not validate_team_id(team):
        raise _fail(
            err,
            f"--team takes a team ID, and {team!r} isn't one.",
            "`prime teams list` shows your teams' IDs.",
        )
    return team


def _wallet_label(team_id: Optional[str], team_flag: Optional[str]) -> str:
    if not team_id:
        return "personal"
    config = Config()
    # The configured team_name only describes the configured team, not an
    # explicit --team or a PRIME_TEAM_ID override.
    name = None
    if not (team_flag and team_flag.strip()) and not config.team_id_from_env:
        name = config.team_name
    return f"team {name or team_id}"


def _team_arg(team_flag: Optional[str]) -> str:
    """The `--team` flag to repeat in suggested follow-up commands."""
    return f" --team {team_flag.strip()}" if team_flag else ""


def _fmt_num(value: Optional[Number]) -> str:
    if value is None:
        return "-"
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return f"{value:,}"


def _with_unit(value: Optional[Number], unit: Optional[str]) -> str:
    text = _fmt_num(value)
    clean_unit = sanitize_terminal_text(unit) if unit else ""
    return f"{text} {clean_unit}" if clean_unit and value is not None else text


def _parse_value(raw: str) -> Optional[int]:
    """A positive whole number from user input, or None."""
    text = raw.strip().replace(",", "").replace("_", "")
    if not text or not text.isascii():
        return None
    try:
        value = int(text)
    except ValueError:
        return None
    return value if value > 0 else None


def _value_error(value: Optional[int], limit: Optional[Limit]) -> Optional[str]:
    if value is None:
        return "Enter a positive whole number."
    if limit is None:
        return None
    unit = limit.unit
    if value <= limit.current_value:
        return (
            f"The requested value must be greater than the current limit "
            f"({_with_unit(limit.current_value, unit)})."
        )
    if limit.max_requestable_value is not None and value > limit.max_requestable_value:
        return (
            f"The requested value can be at most {_with_unit(limit.max_requestable_value, unit)}."
        )
    return None


def _reason_error(reason: str) -> Optional[str]:
    length = len(reason.strip())
    if length < REASON_MIN_LENGTH or length > REASON_MAX_LENGTH:
        return (
            f"The reason must be {REASON_MIN_LENGTH}-{REASON_MAX_LENGTH} characters (got {length})."
        )
    return None


def _normalize_category(category: str) -> str:
    return category.strip().lower().replace("-", "_")


def _when(timestamp: Optional[str]) -> str:
    if not timestamp:
        return "-"
    try:
        return format_time_ago(timestamp)
    except ValueError:
        return _safe(timestamp)


def _status_text(status: str) -> str:
    color = STATUS_COLORS.get(status, "white")
    return f"[{color}]{_safe(status)}[/{color}]"


def _limit_name(limit_label: Optional[str], key: str) -> str:
    return _safe(limit_label or key)


# ---------------------------------------------------------------------------
# prime limits list
# ---------------------------------------------------------------------------


def _limits_table(limits: List[Limit], title: str) -> Table:
    table = Table(title=title, show_lines=False)
    table.add_column("Key", style="cyan", no_wrap=True)
    table.add_column("Name")
    table.add_column("Category", style="dim")
    table.add_column("Usage", justify="right")
    table.add_column("Limit", justify="right", style="bold")
    table.add_column("Default", justify="right", style="dim")
    table.add_column("Max", justify="right")
    table.add_column("Unit", style="dim")
    table.add_column("Pending", justify="right", style="yellow")
    for limit in limits:
        pending = (
            _fmt_num(limit.pending_request.requested_value)
            if limit.pending_request is not None
            else "-"
        )
        max_requestable = _fmt_num(limit.max_requestable_value) if limit.requestable else "-"
        table.add_row(
            _safe(limit.key),
            _safe(limit.label or ""),
            _safe(limit.category or ""),
            _fmt_num(limit.current_usage),
            _fmt_num(limit.current_value),
            _fmt_num(limit.default_value),
            max_requestable,
            _safe(limit.unit or ""),
            pending,
        )
    return table


@app.command("list", epilog=LIMITS_JSON_HELP)
def list_limits(
    category: Optional[str] = typer.Option(
        None,
        "--category",
        "-c",
        help=f"Only show limits in this category ({', '.join(LIMIT_CATEGORIES)})",
    ),
    requestable: bool = typer.Option(
        False, "--requestable", help="Only show limits you can request an increase for"
    ),
    team: Optional[str] = TEAM_OPTION,
    output: str = OUTPUT_OPTION,
    json_output: bool = JSON_OPTION,
) -> None:
    """List the limits on your personal or team wallet.

    Example:

        prime limits list

        prime limits list --category compute --requestable

        prime limits list --team <team_id> --output json
    """
    output = _resolve_output(output, json_output)
    err = _err_console(output)
    wanted_category: Optional[str] = None
    if category is not None:
        wanted_category = _normalize_category(category)
        if wanted_category not in LIMIT_CATEGORIES:
            raise _fail(
                err,
                f"Invalid --category {category!r}.",
                f"Use one of: {', '.join(LIMIT_CATEGORIES)}.",
            )
    team_id = _resolve_team(team, err)

    try:
        response = _client().list_limits(team_id)
    except APIError as e:
        raise _api_fail(err, e, team_arg=_team_arg(team))

    limits = response.limits
    if wanted_category:
        limits = [
            lim for lim in limits if _normalize_category(lim.category or "") == wanted_category
        ]
    if requestable:
        limits = [lim for lim in limits if lim.requestable]

    if output == "json":
        data = response.model_dump(mode="json")
        data["limits"] = [lim.model_dump(mode="json") for lim in limits]
        output_data_as_json(data, console)
        return

    wallet = _wallet_label(team_id, team)
    if not limits:
        if response.limits and (wanted_category or requestable):
            console.print(f"[yellow]No limits match the filters ({_safe(wallet)}).[/yellow]")
            categories = sorted({lim.category for lim in response.limits if lim.category})
            if wanted_category and categories:
                console.print(f"[dim]Categories: {_safe(', '.join(categories))}[/dim]")
        else:
            console.print(f"[yellow]No limits found ({_safe(wallet)}).[/yellow]")
        return

    console.print(_limits_table(limits, f"Limits ({_safe(wallet)})"))
    if any(lim.requestable and lim.pending_request is None for lim in limits):
        console.print(
            f"[dim]Request an increase with `prime limits request{_safe(_team_arg(team))}`.[/dim]"
        )


# ---------------------------------------------------------------------------
# prime limits request
# ---------------------------------------------------------------------------


def _limit_choice_label(item: Dict[str, Any]) -> str:
    limit: Limit = item["limit"]
    unit = limit.unit
    parts = [f"current {_with_unit(limit.current_value, unit)}"]
    if limit.max_requestable_value is not None:
        parts.append(f"max {_with_unit(limit.max_requestable_value, unit)}")
    return f"[cyan]{_safe(limit.key)}[/cyan] — {_limit_name(limit.label, limit.key)} " + (
        f"[dim]({_safe(', '.join(parts))})[/dim]"
    )


def _select_limit(limits: List[Limit], wallet: str, team_arg: str = "") -> Limit:
    requestable = [lim for lim in limits if lim.requestable]
    pending = [lim for lim in requestable if lim.pending_request is not None]
    choices = [lim for lim in requestable if lim.pending_request is None]
    if not choices:
        if pending:
            console.print(
                f"[yellow]Every requestable limit ({_safe(wallet)}) already has a pending "
                "request.[/yellow]"
            )
            console.print(
                "[dim]See them with "
                f"`prime limits requests list --status pending{_safe(team_arg)}`.[/dim]"
            )
        else:
            console.print(f"[yellow]No requestable limits ({_safe(wallet)}).[/yellow]")
        raise typer.Exit()

    if pending:
        keys = ", ".join(lim.key for lim in pending)
        console.print(f"[dim]Already pending, so not listed: {_safe(keys)}[/dim]")
    selected = select_item_interactive(
        [{"limit": lim} for lim in choices],
        action="increase",
        item_type="limit",
        display_fn=_limit_choice_label,
    )
    if selected is None:
        raise _cancelled()
    return selected["limit"]


def _find_limit(limits: List[Limit], key: str, err: Console, team_arg: str = "") -> Limit:
    limit = next((lim for lim in limits if lim.key == key), None)
    if limit is None:
        raise _fail(
            err,
            f"Unknown limit {key!r}.",
            f"`prime limits list --requestable{team_arg}` shows the limits you can request.",
        )
    if not limit.requestable:
        raise _fail(
            err,
            f"The {key!r} limit can't be increased by request.",
            f"`prime limits list --requestable{team_arg}` shows the limits you can request.",
        )
    if limit.pending_request is not None:
        raise _fail(
            err,
            f"A request to raise {key!r} to {_fmt_num(limit.pending_request.requested_value)} "
            "is already pending.",
            f"Cancel it with `prime limits requests cancel {limit.pending_request.id}` to file "
            "a new one.",
        )
    return limit


def _print_request_summary(limit: Limit, value: int, reason: str, wallet: str) -> None:
    unit = limit.unit
    console.print("\n[bold]Limit increase request[/bold]")
    console.print(
        f"  Limit:     {_limit_name(limit.label, limit.key)} [dim]({_safe(limit.key)})[/dim]"
    )
    console.print(f"  Wallet:    {_safe(wallet)}")
    console.print(f"  Current:   {_safe(_with_unit(limit.current_value, unit))}")
    console.print(f"  Requested: [bold]{_safe(_with_unit(value, unit))}[/bold]")
    if limit.max_requestable_value is not None:
        console.print(f"  Max:       {_safe(_with_unit(limit.max_requestable_value, unit))}")
    console.print(f"  Reason:    {_safe(reason.strip(), allow_newlines=True)}")
    console.print()


@app.command("request", epilog=REQUEST_JSON_HELP)
def request_increase(
    limit_key: Optional[str] = typer.Option(
        None, "--limit", "-l", help="Key of the limit to increase (see `prime limits list`)"
    ),
    value: Optional[str] = typer.Option(
        None, "--value", "-v", help="Requested new value for the limit (positive whole number)"
    ),
    reason: Optional[str] = typer.Option(
        None,
        "--reason",
        "-r",
        help=f"Why you need the increase ({REASON_MIN_LENGTH}-{REASON_MAX_LENGTH} characters)",
    ),
    team: Optional[str] = TEAM_OPTION,
    yes: bool = typer.Option(False, "--yes", "-y", help="Submit without a confirmation prompt"),
    output: str = OUTPUT_OPTION,
    json_output: bool = JSON_OPTION,
) -> None:
    """Request an increase of a limit.

    Prompts for anything not passed as a flag when run in a terminal.

    Example:

        prime limits request

        prime limits request -l instances -v 24 -r "Scaling our eval fleet" -y
    """
    output = _resolve_output(output, json_output)
    err = _err_console(output)
    team_id = _resolve_team(team, err)
    interactive = output != "json" and _is_interactive()
    team_arg = _team_arg(team)

    missing = [
        flag
        for flag, given in (("--limit", limit_key), ("--value", value), ("--reason", reason))
        if given is None or not given.strip()
    ]
    if missing and not interactive:
        how = (
            "JSON output never prompts: pass --limit, --value and --reason."
            if output == "json"
            else "Pass --limit, --value and --reason, or run in a terminal to be prompted."
        )
        raise _fail(
            err,
            f"Missing required option(s): {', '.join(missing)}.",
            f"{how} `prime limits list --requestable{team_arg}` shows the limits you can request.",
        )

    requested: Optional[int] = None
    if value is not None and value.strip():
        requested = _parse_value(value)
        if requested is None:
            raise _fail(err, f"--value must be a positive whole number, not {value!r}.")
    if reason is not None and reason.strip():
        reason_error = _reason_error(reason)
        if reason_error:
            raise _fail(err, reason_error)
    key = limit_key.strip() if limit_key and limit_key.strip() else None
    reason = reason.strip() if reason and reason.strip() else None

    client = _client()
    needs_limits = interactive and (key is None or requested is None or not yes)

    if needs_limits:
        wallet = _wallet_label(team_id, team)
        try:
            limits = client.list_limits(team_id).limits
        except APIError as e:
            raise _api_fail(err, e, team_arg=team_arg)

        try:
            limit = (
                _find_limit(limits, key, err, team_arg)
                if key
                else _select_limit(limits, wallet, team_arg)
            )
            key = limit.key

            if requested is None:
                unit = limit.unit
                hint = f"current {_with_unit(limit.current_value, unit)}"
                if limit.max_requestable_value is not None:
                    hint += f", max {_with_unit(limit.max_requestable_value, unit)}"
                entered = prompt_validated(
                    f"Requested value ({hint})",
                    lambda raw: _value_error(_parse_value(raw), limit),
                )
                if entered is None:
                    raise _cancelled()
                requested = _parse_value(entered)
            else:
                value_error = _value_error(requested, limit)
                if value_error:
                    raise _fail(err, value_error)

            if reason is None:
                reason = prompt_validated(
                    f"Reason ({REASON_MIN_LENGTH}-{REASON_MAX_LENGTH} characters)",
                    _reason_error,
                )
                if reason is None:
                    raise _cancelled()

            assert requested is not None
            if not yes:
                _print_request_summary(limit, requested, reason, wallet)
                if not typer.confirm("Submit this request?", default=True):
                    raise _cancelled()
        except (KeyboardInterrupt, typer.Abort):
            raise _cancelled()
    elif interactive and reason is None:
        try:
            reason = prompt_validated(
                f"Reason ({REASON_MIN_LENGTH}-{REASON_MAX_LENGTH} characters)",
                _reason_error,
            )
            if reason is None:
                raise _cancelled()
        except (KeyboardInterrupt, typer.Abort):
            raise _cancelled()

    assert key is not None and requested is not None and reason is not None
    try:
        created = client.create_request(key, requested, reason, team_id=team_id)
    except APIError as e:
        raise _api_fail(err, e, action="create", limit_key=key, team_arg=team_arg)

    if output == "json":
        output_data_as_json(created.model_dump(mode="json"), console)
        return

    console.print(
        f"[green]✓ Requested {_safe(created.label or created.limit_key)} increase: "
        f"{_safe(_with_unit(created.current_value, created.unit))} → "
        f"{_safe(_with_unit(created.requested_value, created.unit))}[/green]"
    )
    console.print(f"  Status: {_status_text(created.status)}")
    console.print(f"  [dim]ID: {_safe(created.id)}[/dim]")
    console.print(f"[dim]Track it with `prime limits requests get {_safe(created.id)}`.[/dim]")


# ---------------------------------------------------------------------------
# prime limits requests list|get|cancel
# ---------------------------------------------------------------------------


def _requested_change(req: LimitIncreaseRequest) -> str:
    clean_unit = sanitize_terminal_text(req.unit) if req.unit else ""
    return f"{_fmt_num(req.current_value)} → {_fmt_num(req.requested_value)}" + (
        f" {escape(clean_unit)}" if clean_unit else ""
    )


@requests_app.command("list", epilog=REQUESTS_LIST_JSON_HELP)
def list_requests(
    status: Optional[str] = typer.Option(
        None,
        "--status",
        "-s",
        help=f"Only show requests with this status ({', '.join(REQUEST_STATUSES)})",
    ),
    limit_key: Optional[str] = typer.Option(
        None, "--limit-key", "-k", help="Only show requests for this limit key"
    ),
    limit: int = typer.Option(
        50, "--limit", "-n", min=1, max=MAX_PAGE_SIZE, help="Number of requests to show (max 100)"
    ),
    offset: int = typer.Option(0, "--offset", min=0, help="Number of requests to skip"),
    team: Optional[str] = TEAM_OPTION,
    output: str = OUTPUT_OPTION,
    json_output: bool = JSON_OPTION,
) -> None:
    """List limit increase requests.

    Example:

        prime limits requests list

        prime limits requests list --status pending --limit-key instances
    """
    output = _resolve_output(output, json_output)
    err = _err_console(output)
    if status is not None:
        status = status.strip().lower()
        if status not in REQUEST_STATUSES:
            raise _fail(
                err,
                f"Invalid --status {status!r}.",
                f"Use one of: {', '.join(REQUEST_STATUSES)}.",
            )
    if limit_key is not None:
        limit_key = limit_key.strip()
        if not limit_key:
            raise _fail(err, "--limit-key can't be blank.")
    team_id = _resolve_team(team, err)

    try:
        page = _client().list_requests(
            team_id=team_id,
            status=status,
            limit_key=limit_key,
            limit=limit,
            offset=offset,
        )
    except APIError as e:
        raise _api_fail(err, e, team_arg=_team_arg(team))

    if output == "json":
        output_data_as_json(page.model_dump(mode="json"), console)
        return

    wallet = _wallet_label(team_id, team)
    if not page.data:
        if page.total_count and offset:
            console.print(
                f"[yellow]No requests at offset {offset} ({page.total_count} total).[/yellow]"
            )
        else:
            console.print(f"[yellow]No limit increase requests found ({_safe(wallet)}).[/yellow]")
        return

    table = Table(title=f"Limit Increase Requests ({_safe(wallet)})", show_lines=False)
    table.add_column("ID", style="dim", no_wrap=True)
    table.add_column("Limit", style="cyan")
    table.add_column("Current → Requested", justify="right")
    table.add_column("Approved", justify="right")
    table.add_column("Status")
    table.add_column("Created", style="dim")
    for req in page.data:
        table.add_row(
            _safe(req.id),
            _safe(req.limit_key),
            _requested_change(req),
            _fmt_num(req.approved_value),
            _status_text(req.status),
            _when(req.created_at),
        )
    console.print(table)

    shown_to = page.offset + len(page.data)
    console.print(f"[dim]Showing {page.offset + 1}-{shown_to} of {page.total_count}.[/dim]")
    if shown_to < page.total_count:
        console.print(f"[dim]Next page: --offset {shown_to}[/dim]")


def _print_request_detail(req: LimitIncreaseRequest) -> None:
    unit = req.unit
    console.print("\n[bold]Limit Increase Request[/bold]")
    console.print(f"  ID:            {_safe(req.id)}")
    console.print(
        f"  Limit:         {_limit_name(req.label, req.limit_key)} "
        f"[dim]({_safe(req.limit_key)})[/dim]"
    )
    console.print(f"  Status:        {_status_text(req.status)}")
    console.print(f"  Current:       {_safe(_with_unit(req.current_value, unit))}")
    console.print(f"  Requested:     {_safe(_with_unit(req.requested_value, unit))}")
    if req.approved_value is not None:
        console.print(f"  Approved:      {_safe(_with_unit(req.approved_value, unit))}")
    wallet = f"team {req.team_id}" if req.team_id else "personal"
    console.print(f"  Wallet:        {_safe(wallet)}")
    console.print(f"  Reason:        {_safe(req.reason, allow_newlines=True)}")
    if req.reviewer_note:
        console.print(f"  Reviewer note: {_safe(req.reviewer_note, allow_newlines=True)}")
    console.print(f"  Created:       {_safe(req.created_at or '-')}")
    console.print(f"  Updated:       {_safe(req.updated_at or '-')}")
    if req.reviewed_at:
        console.print(f"  Reviewed:      {_safe(req.reviewed_at)}")
    console.print()


@requests_app.command("get", epilog=REQUEST_JSON_HELP)
def get_request(
    request_id: str = typer.Argument(..., help="ID of the limit increase request"),
    output: str = OUTPUT_OPTION,
    json_output: bool = JSON_OPTION,
) -> None:
    """Show one limit increase request.

    Example:

        prime limits requests get <request_id>
    """
    output = _resolve_output(output, json_output)
    err = _err_console(output)
    try:
        req = _client().get_request(request_id)
    except APIError as e:
        raise _api_fail(err, e, action="get")

    if output == "json":
        output_data_as_json(req.model_dump(mode="json"), console)
        return
    _print_request_detail(req)


@requests_app.command("cancel", epilog=REQUEST_JSON_HELP)
def cancel_request(
    request_id: str = typer.Argument(..., help="ID of the pending request to cancel"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Cancel without a confirmation prompt"),
    output: str = OUTPUT_OPTION,
    json_output: bool = JSON_OPTION,
) -> None:
    """Cancel a pending limit increase request.

    Example:

        prime limits requests cancel <request_id> --yes
    """
    output = _resolve_output(output, json_output)
    err = _err_console(output)
    client = _client()

    if not yes:
        if not _is_interactive() or output == "json":
            hint = (
                "JSON output never prompts: pass --yes to cancel."
                if output == "json"
                else "Pass --yes to cancel."
            )
            raise _fail(err, "Refusing to cancel without confirmation.", hint)
        try:
            req = client.get_request(request_id)
        except APIError as e:
            raise _api_fail(err, e, action="get")
        if req.status != "pending":
            raise _fail(
                err,
                f"Request {request_id} is {req.status}; only pending requests can be canceled.",
            )
        prompt = sanitize_terminal_text(
            f"Cancel the request to raise {req.label or req.limit_key} "
            f"from {_with_unit(req.current_value, req.unit)} "
            f"to {_with_unit(req.requested_value, req.unit)}?"
        )
        try:
            confirmed = typer.confirm(prompt, default=False)
        except (KeyboardInterrupt, typer.Abort):
            confirmed = False
        if not confirmed:
            raise _cancelled(err)

    try:
        canceled = client.cancel_request(request_id)
    except APIError as e:
        raise _api_fail(err, e, action="cancel")

    if output == "json":
        output_data_as_json(canceled.model_dump(mode="json"), console)
        return
    console.print(
        f"[green]✓ Canceled request {_safe(canceled.id)} "
        f"({_safe(canceled.label or canceled.limit_key)}: {_requested_change(canceled)})[/green]"
    )
