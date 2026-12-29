"""`prime factory k8s logs` — container logs of Kubernetes reservations.

`logs [CLUSTER]` prints recent lines (it is `logs show`), `--follow` streams
new ones, and `logs targets` lists the namespaces the caller may read. The
platform is the authority on access: it only ever returns the namespaces of
the caller's own grants (or, with --all, the team's), each clamped to the time
its grant was live.
"""

import json
import re
import time
import zlib
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Dict, List, NoReturn, Optional, Tuple

import typer
from rich.markup import escape
from rich.table import Table
from rich.text import Text

from ..api.factory_k8s_logs import FactoryK8sLogsClient, LogStreamInterrupted, build_params
from ..client import APIClient, APIError
from ..core.client import UnauthorizedError, ValidationError, is_http_status
from ..utils import DefaultCommandGroup, PlainTyper, get_console, output_data_as_json
from .factory_k8s import NO_RESERVATION_HINT, app

console = get_console()
err_console = get_console(stderr=True)

# The platform's bound for one page; larger --tail values are paged.
PAGE_MAX = 5000
MAX_TAIL = 50_000
RETENTION_NOTE = "Logs are kept for 30 days."
SCOPE_NOTE = "Needs an API key with the factory:read scope; keys from `prime login` have it."

# A stream that closes this soon without sending anything counts as a failed
# connection; this many in a row and --follow gives up.
QUICK_CLOSE_S = 30.0
MAX_QUICK_RECONNECTS = 5

ERROR_EXIT_CODES = {
    "invalid_argument": 2,
    "cluster_required": 2,
    "not_found": 3,
    "unauthorized": 4,
    "forbidden": 4,
    "logs_unavailable": 5,
    "server_error": 1,
}

_SOURCE_COLORS = (
    "cyan",
    "magenta",
    "green",
    "yellow",
    "blue",
    "bright_cyan",
    "bright_magenta",
    "bright_green",
)
_TS = re.compile(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.(\d+))?(Z|[+-]\d\d:\d\d)")
# FastAPI's own 404 for a route this platform doesn't have yet, as opposed to
# the route's "unknown cluster" answer.
_BARE_NOT_FOUND = re.compile(r"Not Found( \(request_id: [^)]*\))?")


class _LogsGroup(DefaultCommandGroup):
    """`logs [CLUSTER] [OPTIONS]`, with or without a cluster, means `logs show`."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, default_cmd_name="show", **kwargs)

    def parse_args(self, ctx: Any, args: List[str]) -> List[str]:
        if not [arg for arg in args if arg != "--plain"]:
            args = [self.default_cmd_name, *args]
        return super().parse_args(ctx, args)


logs_app = PlainTyper(
    cls=_LogsGroup,
    help=(
        "Read the container logs of your Kubernetes reservations\n\n"
        "`prime factory k8s logs [CLUSTER]` prints recent lines (same as `logs show`); "
        "`logs targets` lists the namespaces you can read. You see your own "
        "reservations' namespaces, for the time your access was granted; team admins "
        f"can read every reservation on the cluster with --all. {RETENTION_NOTE} "
        f"{SCOPE_NOTE}"
    ),
    no_args_is_help=False,
)
app.add_typer(logs_app, name="logs")


def _fail(json_mode: bool, code: str, message: str, hint: Optional[str] = None) -> NoReturn:
    """JSON mode: one ``{"error": {code, message}}`` object on stderr; else the human lines."""
    if json_mode:
        text = f"{message} {hint}" if hint else message
        typer.echo(json.dumps({"error": {"code": code, "message": text}}), err=True)
    else:
        err_console.print(f"[red]Error:[/red] {escape(message)}")
        if hint:
            err_console.print(f"[dim]{escape(hint)}[/dim]")
    raise typer.Exit(ERROR_EXIT_CODES[code])


def _api_fail(json_mode: bool, error: APIError, cluster: str, all_namespaces: bool) -> NoReturn:
    message = str(error)
    if isinstance(error, UnauthorizedError):
        _fail(json_mode, "unauthorized", message, SCOPE_NOTE)
    if is_http_status(error, 403):
        if all_namespaces:
            hint = (
                "--all reads every reservation of the team on the cluster, which needs "
                "team admin rights on the cluster's team (or the team permission to read "
                "all reservation logs). Leave out --all to read your own reservations."
            )
        else:
            hint = (
                "You can read the logs of your own reservations only. Run "
                f"`prime factory k8s logs targets {cluster}` to see which namespaces those are."
            )
        _fail(json_mode, "forbidden", message, hint)
    if is_http_status(error, 404):
        if _BARE_NOT_FOUND.fullmatch(message):
            _fail(json_mode, "not_found", "This platform doesn't serve reservation logs yet.")
        _fail(
            json_mode,
            "not_found",
            f"Cluster '{cluster}' was not found, or you are not a member of its team.",
            "Run `prime factory k8s list` to see your reservations.",
        )
    if is_http_status(error, 503):
        _fail(
            json_mode,
            "logs_unavailable",
            "The log store is unavailable right now. Try again shortly.",
        )
    if is_http_status(error, 400) or isinstance(error, ValidationError):
        _fail(json_mode, "invalid_argument", message)
    _fail(json_mode, "server_error", message)


def _default_cluster(json_mode: bool, command: str) -> str:
    """The caller's only reservation cluster; anything else is an error naming the choices."""
    try:
        data: Dict[str, Any] = APIClient().get("/clusters")
    except APIError as e:
        code = "unauthorized" if isinstance(e, UnauthorizedError) else "server_error"
        _fail(
            json_mode,
            code,
            f"Couldn't look up your reservations: {e}",
            f"Pass the cluster name to skip the lookup: {command} CLUSTER",
        )
    names = sorted(
        {entry["cluster"] for entry in data.get("clusters") or [] if entry.get("cluster")}
    )
    if len(names) == 1:
        return names[0]
    if not names:
        _fail(json_mode, "not_found", NO_RESERVATION_HINT)
    _fail(
        json_mode,
        "cluster_required",
        "You have reservations on several clusters; pass one of: " + ", ".join(names),
        f"For example: {command} {names[0]}",
    )


def _ts_parts(ts: Any) -> Optional[Tuple[datetime, str]]:
    """(second-precision UTC time, fractional digits) of an RFC 3339 timestamp,
    which may carry more fractional digits than datetime holds."""
    match = _TS.fullmatch(ts) if isinstance(ts, str) else None
    if not match:
        return None
    base, frac, tz = match.groups()
    try:
        moment = datetime.fromisoformat(base + ("+00:00" if tz == "Z" else tz))
    except ValueError:
        return None
    return moment.astimezone(timezone.utc), frac or ""


def _sort_key(entry: Dict[str, Any]) -> Tuple[int, int, int]:
    parts = _ts_parts(entry.get("ts"))
    if parts is None:
        return (1, 0, 0)
    moment, frac = parts
    return (0, int(moment.timestamp()), int(frac[:9].ljust(9, "0")))


def _display_ts(ts: Any) -> str:
    parts = _ts_parts(ts)
    if parts is None:
        return str(ts or "-")
    moment, frac = parts
    return moment.strftime("%Y-%m-%dT%H:%M:%S") + "." + frac[:3].ljust(3, "0") + "Z"


def _render(entry: Dict[str, Any]) -> Text:
    source = "/".join(str(entry.get(key) or "-") for key in ("namespace", "pod", "container"))
    color = _SOURCE_COLORS[zlib.crc32(source.encode()) % len(_SOURCE_COLORS)]
    line = str(entry.get("line") or "").rstrip("\r\n")
    return Text.assemble((_display_ts(entry.get("ts")), "dim"), " ", (source, color), "  ", line)


def _print_entry(entry: Dict[str, Any]) -> None:
    console.print(_render(entry), soft_wrap=True, highlight=False)


def _query(
    client: FactoryK8sLogsClient,
    params: Dict[str, Any],
    tail: int,
    json_mode: bool,
    cluster: str,
    all_namespaces: bool,
) -> Dict[str, Any]:
    """Up to `tail` lines, following next_cursor across pages, as one response."""
    lines: List[Dict[str, Any]] = []
    namespaces: List[str] = []
    cursor: Optional[str] = None
    page: Dict[str, Any] = {}
    while True:
        page_params = {**params, "tail": min(tail - len(lines), PAGE_MAX)}
        if cursor:
            page_params["cursor"] = cursor
        try:
            page = client.query(page_params)
        except APIError as e:
            _api_fail(json_mode, e, cluster, all_namespaces)
        got = page.get("lines") or []
        lines.extend(got)
        for namespace in page.get("namespaces") or []:
            if namespace not in namespaces:
                namespaces.append(namespace)
        cursor = page.get("next_cursor")
        if not cursor or not got or len(lines) >= tail:
            break
    return {**page, "lines": lines[:tail], "namespaces": namespaces}


def _follow(
    client: FactoryK8sLogsClient,
    params: Dict[str, Any],
    json_mode: bool,
    cluster: str,
    all_namespaces: bool,
) -> None:
    """Print stream lines until interrupted, reconnecting when the server ends
    the stream (it caps each one) or the connection drops."""
    newest: Optional[Tuple[int, int, int]] = None
    newest_ts: Optional[str] = None
    # Every line printed at the newest timestamp, with how often: a reconnect
    # resumes at that timestamp, so the server sends them all again.
    at_newest: Counter = Counter()
    resumed_at: Optional[Tuple[int, int, int]] = None
    replay: Counter = Counter()
    quick_closes = 0
    stream_params = dict(params)
    while True:
        opened = time.monotonic()
        received = False
        interrupted: Optional[APIError] = None
        try:
            for raw in client.stream(stream_params):
                try:
                    entry = json.loads(raw)
                except ValueError:
                    continue
                if not isinstance(entry, dict):
                    continue
                received = True
                if entry.get("type") == "heartbeat":
                    continue
                if "line" not in entry:
                    if json_mode:
                        typer.echo(raw)
                    continue
                key = _sort_key(entry)
                ident = tuple(entry.get(k) for k in ("ts", "namespace", "pod", "container", "line"))
                if key == resumed_at and replay[ident] > 0:
                    replay[ident] -= 1
                    continue
                # A line without a usable timestamp prints but can't mark a
                # resume point.
                if key[0] == 0:
                    if newest is None or key > newest:
                        newest, newest_ts, at_newest = key, entry.get("ts"), Counter([ident])
                    elif key == newest:
                        at_newest[ident] += 1
                if json_mode:
                    typer.echo(raw)
                else:
                    _print_entry(entry)
        except LogStreamInterrupted as e:
            interrupted = e
        except APIError as e:
            _api_fail(json_mode, e, cluster, all_namespaces)

        if received or time.monotonic() - opened >= QUICK_CLOSE_S:
            quick_closes = 0
        else:
            quick_closes += 1
            if quick_closes >= MAX_QUICK_RECONNECTS:
                _fail(
                    json_mode,
                    "server_error",
                    str(interrupted) if interrupted else "The log stream keeps closing.",
                )
            time.sleep(min(2**quick_closes, 30))
        if interrupted and not quick_closes:
            time.sleep(1)
        if newest_ts:
            stream_params = {k: v for k, v in params.items() if k not in ("since", "start")}
            stream_params["start"] = newest_ts
            resumed_at, replay = newest, Counter(at_newest)


CLUSTER_ARGUMENT = typer.Argument(
    None,
    help="Cluster name, as shown by `prime factory k8s list` "
    "(default: your only reservation cluster)",
)
JSON_OPTION = typer.Option(False, "--json", help="Print the API response as JSON")


@logs_app.command("show")
def show(
    cluster: Optional[str] = CLUSTER_ARGUMENT,
    pool: Optional[str] = typer.Option(
        None, "--pool", help="Only this pool's namespace (a pool id from `logs targets`)"
    ),
    namespace: Optional[str] = typer.Option(None, "--namespace", help="Only this namespace"),
    pod: Optional[str] = typer.Option(None, "--pod", help="Only this pod"),
    container: Optional[str] = typer.Option(None, "--container", help="Only this container"),
    all_namespaces: bool = typer.Option(
        False,
        "--all",
        help="Every reservation of the team on the cluster, not just yours. "
        "Needs team admin rights on the cluster's team",
    ),
    since: Optional[str] = typer.Option(
        None,
        "--since",
        help="How far back, e.g. 15m, 1h, 24h, up to 720h (30 days). "
        "Default 1h, or 1m with --follow",
    ),
    start: Optional[str] = typer.Option(
        None, "--start", help="Start time, RFC 3339 (overrides --since)"
    ),
    end: Optional[str] = typer.Option(None, "--end", help="End time, RFC 3339"),
    tail: int = typer.Option(
        200,
        "--tail",
        min=1,
        max=MAX_TAIL,
        help="Most recent lines to print; ignored with --follow",
    ),
    search: Optional[str] = typer.Option(
        None, "--search", help="Only lines containing this text (a literal substring)"
    ),
    follow: bool = typer.Option(
        False, "--follow", "-f", help="Keep printing new lines until interrupted"
    ),
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Print the API response as JSON; with --follow, one JSON object per line",
    ),
) -> None:
    """Print the container logs of your reservations on a cluster.

    Lines print as `time namespace/pod/container  line`, oldest first. You see
    your own reservations' namespaces, for the time your access was granted;
    --all widens that to the team's. Logs are kept for 30 days. Needs an API
    key with the factory:read scope; keys from `prime login` have it.
    """
    json_mode = json_output
    if follow and end:
        _fail(json_mode, "invalid_argument", "--end cannot be combined with --follow.")
    cluster = cluster or _default_cluster(json_mode, "prime factory k8s logs")
    params = build_params(
        cluster=cluster,
        pool_id=pool,
        namespace=namespace,
        pod=pod,
        container=container,
        all_namespaces=all_namespaces,
        since=since,
        start=start,
        end=end,
        search=search,
    )
    client = FactoryK8sLogsClient(APIClient())

    if follow:
        try:
            _follow(client, params, json_mode, cluster, all_namespaces)
        except KeyboardInterrupt:
            return
        return

    result = _query(client, params, tail, json_mode, cluster, all_namespaces)
    if json_mode:
        output_data_as_json(result, console)
        return

    lines = result["lines"]
    for entry in sorted(lines, key=_sort_key):
        _print_entry(entry)
    if not lines:
        where = ", ".join(result["namespaces"]) or f"your reservations on {cluster}"
        err_console.print(f"[dim]No log lines matched in {escape(where)}.[/dim]")
    elif result.get("next_cursor") or result.get("truncated"):
        err_console.print(
            f"[dim]Showing the latest {len(lines)} lines; more match. "
            "Raise --tail, or narrow with --since, --pod or --search.[/dim]"
        )


def _display_time(ts: Any) -> str:
    parts = _ts_parts(ts)
    if parts is None:
        return str(ts) if ts else "-"
    return parts[0].strftime("%Y-%m-%d %H:%M UTC")


@logs_app.command("targets")
def targets(
    cluster: Optional[str] = CLUSTER_ARGUMENT,
    json_output: bool = JSON_OPTION,
) -> None:
    """List the namespaces whose logs you can read on a cluster.

    Each namespace is readable for the time its access grant was live.
    Logs are kept for 30 days. Needs an API key with the factory:read scope.
    """
    json_mode = json_output
    cluster = cluster or _default_cluster(json_mode, "prime factory k8s logs targets")
    try:
        data = FactoryK8sLogsClient(APIClient()).targets(cluster)
    except APIError as e:
        _api_fail(json_mode, e, cluster, False)
    if json_mode:
        output_data_as_json(data, console)
        return

    rows = data.get("namespaces") or []
    if not rows:
        console.print(f"You can't read any reservation logs on '{escape(cluster)}'.")
        return
    table = Table(title=f"Readable namespaces on {escape(cluster)}")
    table.add_column("Namespace", style="cyan", overflow="fold")
    table.add_column("Pool", style="blue", overflow="fold")
    table.add_column("User", overflow="fold")
    table.add_column("Granted", no_wrap=True)
    table.add_column("Revoked", no_wrap=True)
    for row in rows:
        table.add_row(
            escape(str(row.get("namespace") or "-")),
            escape(str(row.get("pool_id") or "-")),
            escape(str(row.get("user_email") or "-")),
            _display_time(row.get("grant_created_at")),
            _display_time(row.get("grant_revoked_at")) if row.get("grant_revoked_at") else "-",
        )
    console.print(table)
    scope = (
        "every reservation of the team" if data.get("scope") == "team" else "your own reservations"
    )
    console.print(f"[dim]Scope: {scope}. {RETENTION_NOTE}[/dim]")
