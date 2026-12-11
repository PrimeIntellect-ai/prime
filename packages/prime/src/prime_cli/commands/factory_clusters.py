"""`prime factory clusters` — per-node metrics for dedicated clusters."""

import json
import re
import signal
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, NoReturn, Optional, Sequence, Tuple, Union

import typer
from rich.console import Group, RenderableType
from rich.live import Live
from rich.markup import escape
from rich.table import Table
from rich.text import Text

from ..api.factory import FactoryClient
from ..api.factory_metrics import (
    METRICS_WINDOWS,
    ClusterNodeMetrics,
    Coverage,
    FactoryMetricsClient,
    GpuMetrics,
    IbPortEvent,
    IbPortMetrics,
    MetricPoint,
    MetricValues,
    NodeMetrics,
    WindowStats,
    XidError,
)
from ..client import APIClient, APIError, ServerError
from ..core import Config
from ..core.client import NotFoundError, UnauthorizedError, ValidationError
from ..utils import get_console, human_age, is_plain_mode, json_output_help, output_data_as_json

# `cluster_metrics` is registered on the factory app itself (factory.py), not
# on a sub-app of its own: it sits alongside `status`, `nodes` and `workloads`
# as one more view of the same clusters.
console = get_console()

METRICS_JSON_HELP = json_output_help(
    ". = {schema_version, cluster_id, cluster_display_name, window, step_seconds,",
    "     as_of, available, unavailable_reason, unavailable_code, missing_nodes, nodes[]}",
    ".missing_nodes = names from --nodes or the --job's nodes that are not GPU nodes",
    "                 of the cluster (tables warn about them)",
    ".nodes[] = {name, gpu_type, gpu_count, state, slurm_reason, reporting,",
    "            last_reported_at, current, current_age_seconds, coverage, series,",
    "            window, gpus[], ib_ports[], ib_events[], xid_errors[], health}",
    ".reporting = reporting | gpu_only | host_only | not_reporting | null; tables add",
    "             `not reporting (last 3h ago)`, `GPU exporter silent` or",
    "             `host exporter silent` to STATE",
    ".slurm_reason = Slurm's node reason, shown quoted after STATE",
    ".health = ok | gpu_error | null (the GPUs report nothing); tables show gpu_error as",
    "          `GPU error` (older servers: null whenever no GPU has an XID gauge)",
    ".xid_errors[] = {gpu, code, meaning, first_seen, last_seen, active, category}",
    "  category = hardware | application; hardware first, each newest first. Tables",
    "  count application XIDs apart (`+3 app`) and list them only with --node",
    ".gpus[] = {index, current, current_age_seconds, series, window} — only with --node",
    ".window = {gpu_power_violation_seconds, gpu_thermal_violation_seconds,",
    "           gpu_temperature_max_celsius} over the whole window (worst GPU on a node);",
    "          tables show `(power brake 56s)` / `(thermal 2min)` beside POWER / TEMP",
    ".ib_ports[] = {device, port, state, physical_state, rate_bytes_per_second,",
    "               symbol_errors, link_downed, receive_errors, current, series}",
    "              (current/series only with --node)",
    ".ib_events[] = {device, port, counter, first_seen, last_seen, count,",
    "                resolution_seconds}, newest first; counter = link_downed |",
    "                symbol_errors | receive_errors; null when the read failed",
    ".current = {gpu_util_percent, gpu_memory_used_bytes, gpu_temperature_celsius,",
    "            gpu_power_watts, gpu_nvlink_bytes_per_second, gpu_sm_clock_mhz,",
    "            gpu_memory_clock_mhz, cpu_util_percent, memory_used_bytes,",
    "            memory_total_bytes, network_rx_bytes_per_second,",
    "            network_tx_bytes_per_second, tcp_retransmits_per_second,",
    "            ib_rx_bytes_per_second, ib_tx_bytes_per_second,",
    "            gpu_sm_clock_min_mhz, gpu_util_min_percent (the node's slowest GPU,",
    "              shown as `(min N)` beside the mean),",
    "            gpu_power_violation_percent, gpu_thermal_violation_percent (share of",
    "              time the worst GPU was throttled; shown when .window is absent)}",
    "          Not yet populated by every server (null until then):",
    "            gpu_memory_total_bytes, ib_errors_per_second",
    ".series = {<metric>: [{timestamp, value}]} keyed by .current field names, on the",
    "          step_seconds grid; a key is absent without data, value is null for a gap",
    ".current_age_seconds = {<metric>: seconds} when current predates the final step",
    ".coverage = {<metric>: {reporting, total}} GPUs/ports summed into a node value",
    "  (both optional; tables mark old values `·30s` and partial sums `(4/8)`)",
    "Newer servers may add keys; they are passed through here and not rendered.",
    "--node: the server returns only that node in .nodes[]",
    "--nodes / --job: the server returns only those nodes (an older server ignores",
    "  --nodes and the CLI keeps the matching nodes; it refuses --job)",
    "--sort/--top: .nodes[] is reordered worst first and cut, each node exactly as",
    "  the server sent it",
    "--current-only: series is dropped from nodes[], gpus[] and ib_ports[]",
    "Errors go to stderr as {error: {code, message}}; code: invalid_argument,",
    "  ambiguous_cluster, not_found, unauthorized, metrics_unavailable, server_error",
    "Exit codes (all output modes): 0 ok, 1 other error, 2 invalid usage,",
    "  3 cluster/node/job not found or no access, 4 unauthorized,",
    "  5 metrics store unavailable (HTTP 503)",
)

ERROR_EXIT_CODES = {
    "invalid_argument": 2,
    "ambiguous_cluster": 2,
    "not_found": 3,
    "unauthorized": 4,
    "metrics_unavailable": 5,
    "server_error": 1,
}
# A selector outside this shape (spaces, punctuation) or all digits can't be a cluster id.
ID_LIKE = re.compile(r"[A-Za-z0-9_-]+")
# A cuid: lowercase alphanumeric, no separators. Display names in the fleet all
# carry hyphens, so this tells the two apart well enough to skip a lookup —
# and a wrong guess only costs the 404 that `metrics` already handles.
CLUSTER_ID = re.compile(r"[a-z0-9]{20,32}")

SPARK_CHARS = "▁▂▃▄▅▆▇█"
BAR_WIDTH = 8
WIDE_COLUMNS = 120
MISSING = "[dim]—[/dim]"
# A null `current` falls back to a series point at most this many steps old.
FALLBACK_STEPS = 3
# Same styles and "under inspection" wording as `prime factory nodes`.
STATE_STYLES = {
    "ready": "green",
    "not_ready": "red",
    "offline": "red",
    "cordoned": "yellow",
    "draining": "dim",
    "unknown": "dim",
}
IB_STATE_STYLES = {
    "active": "green",
    "active_defer": "green",
    "armed": "yellow",
    "init": "yellow",
    "down": "red",
}
# Same labels as the dashboard's time range picker.
WINDOW_LABELS = {
    "1h": "Last hour",
    "6h": "Last 6 hours",
    "24h": "Last 24 hours",
    "7d": "Last 7 days",
}
# A node's slowest GPU this far under its mean (fraction), or this many
# utilization points under it, is worth a second look: a synchronous job runs
# at the speed of that GPU.
CLOCK_SPREAD_MATERIAL = 0.2
UTIL_SPREAD_MATERIAL_POINTS = 20.0
# Throttling below these is counter noise, not a cooling or power fault.
VIOLATION_SHOWN_SECONDS = 1.0
VIOLATION_SHOWN_PERCENT = 1.0
SORT_KEYS = ("temp", "min-clock", "errors")
SORT_LABELS = {"temp": "hottest", "min-clock": "slowest SM clock", "errors": "most errors"}
HOSTLIST_MAX = 10_000
MISSING_NAMES_SHOWN = 10
IB_EVENTS_SHOWN = 20
IB_EVENT_LABELS = {
    "link_downed": "link down",
    "symbol_errors": "symbol errors",
    "receive_errors": "receive errors",
}
# Older servers send no XID category. XID 31 (GPU memory page fault) is the
# application XID that matters there: the gauge holds it until the next XID,
# so it reads active for days.
APPLICATION_XIDS = frozenset({31})
UNAVAILABLE_FALLBACK = {
    "no_cluster_label": "the cluster has not reported its metrics label yet",
    "no_data": "no metrics were reported for this cluster in this window",
}


def _wide() -> bool:
    """Bars and the fleet trend column need room; narrow terminals get numbers only."""
    return not is_plain_mode() and console.width >= WIDE_COLUMNS


def _spark_width() -> int:
    return 20 if _wide() else 12


def _pct(used: Optional[float], total: Optional[float]) -> Optional[float]:
    if used is None or not total:
        return None
    return 100.0 * used / total


def _level_style(percent: float) -> str:
    if percent >= 90:
        return "red"
    if percent >= 70:
        return "yellow"
    return "green"


def _bar(percent: Optional[float], label: Optional[str] = None) -> str:
    """`████░░░░  52%`, colored by level; just the number when not `_wide()`."""
    if percent is None:
        return MISSING
    clamped = max(0.0, min(100.0, percent))
    text = label if label is not None else f"{clamped:3.0f}%"
    style = _level_style(clamped)
    if is_plain_mode():
        return text
    if not _wide():
        return f"[{style}]{text}[/{style}]"
    filled = round(clamped / 100 * BAR_WIDTH)
    return f"[{style}]{'█' * filled}[/{style}][dim]{'░' * (BAR_WIDTH - filled)}[/dim] {text}"


def _on_grid(points: Sequence[MetricPoint], step_seconds: Optional[int]) -> List[Optional[float]]:
    """Lay points on the ``step_seconds`` grid so missing timestamps become gaps."""
    if not points or not step_seconds or step_seconds <= 0:
        return [p.value for p in points]
    start = min(p.timestamp for p in points)
    values: List[Optional[float]] = [None] * (
        (max(p.timestamp for p in points) - start) // step_seconds + 1
    )
    for p in points:
        values[min(len(values) - 1, round((p.timestamp - start) / step_seconds))] = p.value
    return values


def sparkline(
    points: Sequence[MetricPoint],
    width: int = 20,
    lo: Optional[float] = None,
    hi: Optional[float] = None,
    step_seconds: Optional[int] = None,
) -> str:
    """Render a series as unicode blocks, bucket-averaged down to ``width``.

    ``lo``/``hi`` pin the scale (0–100 for percentages); otherwise the
    series' own range is used so small swings stay visible. Gaps (``None``
    values, timestamps missing from the ``step_seconds`` grid, or buckets
    with no values) render as spaces, never as zero.
    """
    values = _on_grid(points, step_seconds)
    if len(values) > width:
        size = len(values) / width
        buckets = (values[int(i * size) : int((i + 1) * size)] for i in range(width))
        values = [
            sum(known) / len(known) if known else None
            for known in ([v for v in chunk if v is not None] for chunk in buckets)
        ]
    known = [v for v in values if v is not None]
    if not known:
        return ""
    low = min(known) if lo is None else lo
    high = max(known) if hi is None else hi
    span = high - low
    top = len(SPARK_CHARS) - 1
    return "".join(
        " "
        if v is None
        else SPARK_CHARS[0 if span <= 0 else max(0, min(top, round((v - low) / span * top)))]
        for v in values
    )


_BINARY_UNITS = ((4, "TiB"), (3, "GiB"), (2, "MiB"), (1, "KiB"))


def _bytes(value: float) -> str:
    for power, unit in _BINARY_UNITS:
        if abs(value) >= 1024**power:
            scaled = value / 1024**power
            return f"{scaled:.0f} {unit}" if scaled >= 100 else f"{scaled:.1f} {unit}"
    return f"{value:.0f} B"


def _pair(first: Optional[float], second: Optional[float], suffix: str = "") -> str:
    """`61/80 GiB`, `1.8/1.2 GiB/s` — both values in the unit that suits the larger."""
    known = [v for v in (first, second) if v is not None]
    if not known:
        return MISSING
    ref = max(known)
    scale, unit = next(((1024**p, u) for p, u in _BINARY_UNITS if ref >= 1024**p), (1, "B"))

    def fmt(v: Optional[float]) -> str:
        if v is None:
            return "—"
        return f"{v / scale:.1f}" if ref / scale < 10 else f"{v / scale:.0f}"

    return f"{fmt(first)}/{fmt(second)} {unit}{suffix}"


def _amount(value: Optional[float]) -> str:
    return MISSING if value is None else _bytes(value)


def _rate(value: Optional[float]) -> str:
    return MISSING if value is None else f"{_bytes(value)}/s"


def _num(value: Optional[float], unit: str) -> str:
    return MISSING if value is None else f"{value:.0f}{unit}"


def _state(state: str) -> str:
    style = STATE_STYLES.get(state)
    label = "under inspection" if state == "cordoned" else escape(state.replace("_", " "))
    return f"[{style}]{label}[/{style}]" if style else label


def _silent(node: NodeMetrics) -> bool:
    """No exporter is reporting: the server says so, or (older servers) nothing came."""
    if node.reporting is not None:
        return node.reporting == "not_reporting"
    if any(v is not None for v in node.current.model_dump().values()):
        return False
    return not any(p.value is not None for points in node.series.values() for p in points)


def _reporting_note(node: NodeMetrics) -> Optional[str]:
    """`not reporting (last 3h ago)`, `GPU exporter silent`, … or None when all report."""
    if _silent(node):
        note = "not reporting"
        if node.last_reported_at is not None:
            note += f" (last {human_age(node.last_reported_at)} ago)"
        return note
    if node.reporting == "host_only":
        return "GPU exporter silent"
    if node.reporting == "gpu_only":
        return "host exporter silent"
    return None


def _silent_line(node: NodeMetrics) -> str:
    state = "under inspection" if node.state == "cordoned" else escape(node.state.replace("_", " "))
    if node.last_reported_at is not None:
        since = f"last reported {human_age(node.last_reported_at)} ago"
    else:
        since = "nothing reported in this window"
    return (
        f"[yellow]{escape(node.name)} is {state} and not reporting ({since}): "
        "no GPU or host metrics to show.[/yellow]"
    )


def _short_reason(reason: str) -> str:
    from .factory import _short_reason as short

    return short(reason)


def _node_state(node: NodeMetrics, stacked: bool = False) -> str:
    """The node's state, with a GPU error in place of "ready" (or after any other state),
    then Slurm's reason and which exporters are silent; one per line when ``stacked``."""
    state = _state(node.state)
    if node.health == "gpu_error":
        error = "GPU error" if is_plain_mode() else "[bold red]GPU error[/bold red]"
        state = error if node.state == "ready" else f"{state}, {error}"
    if node.slurm_reason:
        reason = escape(_short_reason(node.slurm_reason))
        reason = reason if is_plain_mode() else f"[yellow]{reason}[/yellow]"
        state += f"\n{reason}" if stacked else f" {reason}"
    note = _reporting_note(node)
    if note:
        note = note if is_plain_mode() else f"[yellow]{note}[/yellow]"
        state += f"\n{note}" if stacked else f", {note}"
    return state


def _xid_count(node: NodeMetrics) -> str:
    """`2 (1 active)`; a dim 0 when the node reports XIDs and has none.

    Application XIDs are counted apart (`+3 app`): they say the job faulted,
    not the GPU, and their gauge reads active until the next XID replaces it.
    """
    hardware = _hardware_xids(node)
    application = len(node.xid_errors) - len(hardware)
    if not hardware and not application:
        return MISSING if node.health is None else "[dim]0[/dim]"
    active = sum(1 for x in hardware if x.active)
    text = str(len(hardware)) if hardware or not application else ""
    if active:
        text += f" [bold red]({active} active)[/bold red]"
    if application:
        text = (text + " " if text else "") + f"[dim]+{application} app[/dim]"
    return text


def _xid_table(nodes: Sequence[NodeMetrics], show_node: bool, application: bool = True) -> Table:
    """One row per XID, newest first per node; ``application=False`` leaves app XIDs out."""
    table = Table(show_header=True, header_style="bold", box=None, pad_edge=False)
    if show_node:
        table.add_column("NODE", style="bold", no_wrap=True)
    table.add_column("GPU", justify="right")
    table.add_column("XID", justify="right")
    table.add_column("MEANING")
    table.add_column("LAST SEEN", justify="right", no_wrap=True)
    table.add_column("STATUS", no_wrap=True)
    for node in nodes:
        for xid in node.xid_errors if application else _hardware_xids(node):
            row = [escape(node.name)] if show_node else []
            if _application_xid(xid):
                status = "[dim]application[/dim]"
            else:
                status = "[bold red]active[/bold red]" if xid.active else "[dim]recent[/dim]"
            row += [
                str(xid.gpu),
                str(xid.code),
                escape(xid.meaning) if xid.meaning else MISSING,
                f"{human_age(xid.last_seen)} ago" if xid.last_seen else MISSING,
                status,
            ]
            table.add_row(*row, style="dim" if _application_xid(xid) else None)
    return table


def _utc_minute(stamp: Optional[datetime]) -> str:
    return MISSING if stamp is None else stamp.astimezone(timezone.utc).strftime("%m-%d %H:%M")


def _ib_event_label(event: IbPortEvent) -> str:
    label = escape(IB_EVENT_LABELS.get(event.counter, event.counter.replace("_", " ")))
    if is_plain_mode():
        return label
    return f"[bold red]{label}[/bold red]" if event.counter == "link_downed" else label


def _ib_events(nodes: Sequence[NodeMetrics], show_node: bool, limit: int) -> List[RenderableType]:
    """IB error runs, newest first, with UTC times to line up with training stalls."""
    events = [(n, e) for n in nodes for e in n.ib_events or []]
    if not events:
        return []
    oldest = datetime.min.replace(tzinfo=timezone.utc)
    events.sort(key=lambda pair: pair[1].last_seen or oldest, reverse=True)
    table = Table(show_header=True, header_style="bold", box=None, pad_edge=False)
    if show_node:
        table.add_column("NODE", style="bold", no_wrap=True)
    table.add_column("IB PORT", no_wrap=True)
    table.add_column("IB EVENT", no_wrap=True)
    table.add_column("COUNT", justify="right")
    table.add_column("FROM (UTC)", no_wrap=True)
    table.add_column("TO (UTC)", no_wrap=True)
    table.add_column("LAST SEEN", justify="right", no_wrap=True)
    for node, event in events[:limit]:
        row = [escape(node.name)] if show_node else []
        row += [
            escape(f"{event.device}/{event.port}"),
            _ib_event_label(event),
            MISSING if event.count is None else f"~{event.count}",
            _utc_minute(event.first_seen),
            _utc_minute(event.last_seen),
            f"{human_age(event.last_seen)} ago" if event.last_seen else MISSING,
        ]
        table.add_row(*row)
    out: List[RenderableType] = [Text(), table]
    notes = []
    resolution = max((e.resolution_seconds or 0 for _, e in events[:limit]), default=0)
    if resolution:
        notes.append(f"times are step ends, {_duration(resolution)} resolution")
    if len(events) > limit:
        notes.append(f"{len(events) - limit} older not shown; --node <name> or --json lists them")
    if notes:
        out.append(Text.from_markup(f"[dim]IB events: {escape('; '.join(notes))}[/dim]"))
    return out


def _ib_events_failed(node: NodeMetrics) -> bool:
    """The server sent ``ib_events: null``: it tried and the read failed (absent = older server)."""
    return "ib_events" in node.model_fields_set and node.ib_events is None


def _application_xid_note(nodes: Sequence[NodeMetrics]) -> Optional[str]:
    """`134 application XIDs (31) on 37 nodes not listed …`, or None without any."""
    affected = [n for n in nodes if len(_hardware_xids(n)) < len(n.xid_errors)]
    if not affected:
        return None
    count = sum(len(n.xid_errors) - len(_hardware_xids(n)) for n in affected)
    codes = sorted({x.code for n in affected for x in n.xid_errors if _application_xid(x)})
    return (
        f"[dim]{count} application XID{'s' if count != 1 else ''} "
        f"({', '.join(map(str, codes))}) on {len(affected)} "
        f"node{'s' if len(affected) != 1 else ''} "
        "not listed: the job faulted, not the GPU. --node <name> or --json lists them.[/dim]"
    )


def _used_of_total(used: Optional[float], total: Optional[float], bar: bool = True) -> str:
    """Used/total with a level bar; used alone when the total is unknown."""
    percent = _pct(used, total)
    if percent is None:
        return _amount(used)
    label = f"{_pair(used, total)} {percent:.0f}%"
    if not bar:
        style = _level_style(percent)
        return label if is_plain_mode() else f"[{style}]{label}[/{style}]"
    return _bar(percent, label)


def _errors(value: Optional[float], label: str) -> str:
    if value is None:
        return MISSING
    if value == 0:
        return f"[dim]0{label}[/dim]"
    shown = f"{value:g}{label}"
    return f"[bold red]{shown}[/bold red]"


def _trend(series: Dict[str, List[MetricPoint]], key: str, step: int, percent: bool = True) -> str:
    line = sparkline(
        series.get(key, []),
        width=_spark_width(),
        lo=0 if percent else None,
        hi=100 if percent else None,
        step_seconds=step,
    )
    return f"[cyan]{line}[/cyan]" if line else MISSING


def _ib_health(ports: Sequence[IbPortMetrics]) -> str:
    """`8/8` when every rail is up, `7/8` in red when one is not.

    Without this the cluster view has nothing about the fabric, so a node with
    a dead rail renders identically to a healthy one and you can only find it
    by already suspecting it and drilling in with `--node`.
    """
    if not ports:
        return MISSING
    up = sum(1 for p in ports if p.state in ("active", "active_defer"))
    text = f"{up}/{len(ports)}"
    if up == len(ports):
        return text if is_plain_mode() else f"[dim]{text}[/dim]"
    return text if is_plain_mode() else f"[bold red]{text}[/bold red]"


def _age(seconds: float) -> str:
    whole = round(seconds)
    if whole >= 3600:
        return f"{whole // 3600}h"
    if whole >= 120:
        return f"{whole // 60}min"
    return f"{whole}s"


def _per_second(value: Optional[float]) -> str:
    if value is None:
        return MISSING
    return f"{value:.1f}/s" if value < 10 else f"{value:,.0f}/s"


def _with_min(cell: str, minimum: Optional[float], material: bool) -> str:
    """``cell (min N)``: the slowest GPU next to the node's mean, loud only when it matters."""
    if minimum is None:
        return cell
    note = f"(min {minimum:.0f})"
    if is_plain_mode():
        return f"{cell} {note}"
    return f"{cell} [bold yellow]{note}[/bold yellow]" if material else f"{cell} [dim]{note}[/dim]"


def _clock_spread_material(mean: Optional[float], minimum: Optional[float]) -> bool:
    """One GPU clocked 20% under the node mean is throttling or idle in a busy node."""
    if mean is None or minimum is None or mean <= 0:
        return False
    return minimum <= mean * (1 - CLOCK_SPREAD_MATERIAL)


def _util_spread_material(mean: Optional[float], minimum: Optional[float]) -> bool:
    if mean is None or minimum is None:
        return False
    return mean - minimum >= UTIL_SPREAD_MATERIAL_POINTS


def _throttle_note(seconds: Optional[float], percent: Optional[float], label: str) -> str:
    """`(power brake 56s)` from the window's seconds, else `(power brake 12%)` from the
    current share; empty below the noise floor or without either value."""
    if seconds is not None:
        if seconds < VIOLATION_SHOWN_SECONDS:
            return ""
        note = f"({label} {_age(seconds)})"
    elif percent is not None and percent >= VIOLATION_SHOWN_PERCENT:
        note = f"({label} {percent:.0f}%)"
    else:
        return ""
    return f" {note}" if is_plain_mode() else f" [bold red]{note}[/bold red]"


def _temp(values: MetricValues, window: Optional[WindowStats], peak: bool = False) -> str:
    """Temperature with thermal throttling; ``peak`` adds the window's hottest reading."""
    cell = _num(values.gpu_temperature_celsius, "°C")
    high = window.gpu_temperature_max_celsius if window else None
    current = values.gpu_temperature_celsius
    if peak and high is not None and (current is None or round(high) > round(current)):
        cell += (
            f" [dim](peak {high:.0f}°C)[/dim]" if not is_plain_mode() else f" (peak {high:.0f}°C)"
        )
    return cell + _throttle_note(
        window.gpu_thermal_violation_seconds if window else None,
        values.gpu_thermal_violation_percent,
        "thermal",
    )


def _power(values: MetricValues, window: Optional[WindowStats]) -> str:
    return _num(values.gpu_power_watts, " W") + _throttle_note(
        window.gpu_power_violation_seconds if window else None,
        values.gpu_power_violation_percent,
        "power brake",
    )


def _throttled_seconds(window: Optional[WindowStats]) -> float:
    if window is None:
        return 0.0
    return (window.gpu_thermal_violation_seconds or 0) + (window.gpu_power_violation_seconds or 0)


def _sm_clock(values: MetricValues) -> str:
    mean, minimum = values.gpu_sm_clock_mhz, values.gpu_sm_clock_min_mhz
    if mean is None:
        return MISSING if minimum is None else _with_min(MISSING, minimum, False)
    return _with_min(_num(mean, " MHz"), minimum, _clock_spread_material(mean, minimum))


def _gpu_util(values: MetricValues) -> str:
    mean, minimum = values.gpu_util_percent, values.gpu_util_min_percent
    return _with_min(_bar(mean), minimum, _util_spread_material(mean, minimum))


def _clocks(sm: Optional[float], memory: Optional[float]) -> str:
    if sm is None and memory is None:
        return MISSING
    return "/".join("—" if v is None else f"{v:.0f}" for v in (sm, memory)) + " MHz"


def _port_errors(ports: Sequence[IbPortMetrics]) -> Optional[int]:
    """Errors in the window summed over every port's counters; ``None`` if none report."""
    counts = [
        count
        for p in ports
        for count in (p.symbol_errors, p.link_downed, p.receive_errors)
        if count is not None
    ]
    return sum(counts) if counts else None


class _Latest:
    """``current`` with nulls filled from the last ``FALLBACK_STEPS`` series steps.

    A single missed scrape at the final step would otherwise blank a metric
    whose series has data right up to it. ``note(*keys)`` is the suffix for a
    cell shown from those keys: a partial sum as ``(4/8)`` and a value from
    before the final step as ``·30s``.
    """

    def __init__(self, entity: Union[NodeMetrics, GpuMetrics], step: int) -> None:
        values = entity.current.model_dump()
        self.ages = {k: v for k, v in (entity.current_age_seconds or {}).items() if v}
        self.coverage: Dict[str, Coverage] = {}
        if isinstance(entity, NodeMetrics):
            self.coverage = {k: c for k, c in (entity.coverage or {}).items() if c}
        end = max((points[-1].timestamp for points in entity.series.values() if points), default=0)
        for key, value in values.items():
            if value is not None:
                continue
            for point in reversed(entity.series.get(key) or []):
                if end - point.timestamp > FALLBACK_STEPS * step:
                    break
                if point.value is not None:
                    values[key] = point.value
                    self.ages[key] = end - point.timestamp
                    # `coverage` counts what reported into the final step. The
                    # value on screen now comes from an earlier one, so that
                    # count describes a different timestamp: a complete older
                    # sum would still be labelled `(0/8)`.
                    self.coverage.pop(key, None)
                    break
        nvlink = "gpu_nvlink_bytes_per_second"
        if isinstance(entity, NodeMetrics) and values[nvlink] is None and entity.gpus:
            per_gpu = [_Latest(g, step) for g in entity.gpus]
            reported = [
                (getattr(c.values, nvlink), c.ages.get(nvlink, 0))
                for c in per_gpu
                if getattr(c.values, nvlink) is not None
            ]
            if reported:
                values[nvlink] = sum(v for v, _ in reported)
                total = entity.gpu_count or len(entity.gpus)
                self.coverage[nvlink] = Coverage(reporting=len(reported), total=total)
                # The sum is only as fresh as its stalest contributor.
                if age := max(age for _, age in reported):
                    self.ages[nvlink] = age
        self.values = MetricValues.model_construct(**values)

    def note(self, *keys: str) -> str:
        shown = [k for k in keys if getattr(self.values, k, None) is not None]
        out = ""
        partial = [
            c
            for c in (self.coverage.get(k) for k in shown)
            if c and c.total and c.reporting is not None and c.reporting < c.total
        ]
        if partial:
            least = min(partial, key=lambda c: c.reporting or 0)
            out += f" [yellow]({least.reporting}/{least.total})[/yellow]"
        age = max((self.ages[k] for k in shown if k in self.ages), default=0)
        if age:
            out += f" [dim]·{_age(age)}[/dim]"
        return out


def _nodes_table(metrics: ClusterNodeMetrics, trends: bool) -> Table:
    show_trend = trends and _wide()
    table = Table(
        show_header=True,
        header_style="bold",
        box=None,
        pad_edge=False,
        collapse_padding=not show_trend,
    )
    table.add_column("NODE", style="bold", no_wrap=True)
    table.add_column("STATE", min_width=10)
    table.add_column("GPU UTIL", no_wrap=True)
    table.add_column("GPU MEM", justify="right", no_wrap=True)
    table.add_column("TEMP", justify="right", no_wrap=True)
    table.add_column("POWER", justify="right", no_wrap=True)
    table.add_column("CPU", no_wrap=True)
    table.add_column("MEM", no_wrap=True)
    table.add_column("NET IN/OUT", justify="right")
    table.add_column("IB IN/OUT", justify="right")
    has_ib = any(n.ib_ports for n in metrics.nodes)
    if has_ib:
        table.add_column("IB UP", justify="right", no_wrap=True)
    # Older servers send neither field; the column only appears once one does.
    has_xids = any(n.xid_errors or n.health is not None for n in metrics.nodes)
    if has_xids:
        table.add_column("XIDS", justify="right", no_wrap=True)
    latest = [_Latest(n, metrics.step_seconds) for n in metrics.nodes]
    # Narrow terminals leave these to the --node view.
    room = _wide() or is_plain_mode()
    has_nvlink = room and any(c.values.gpu_nvlink_bytes_per_second is not None for c in latest)
    has_sm_clock = room and any(
        c.values.gpu_sm_clock_mhz is not None or c.values.gpu_sm_clock_min_mhz is not None
        for c in latest
    )
    has_tcp = room and any(c.values.tcp_retransmits_per_second is not None for c in latest)
    if has_nvlink:
        table.add_column("NVLINK", justify="right", no_wrap=True)
    if has_sm_clock:
        table.add_column("SM CLOCK", justify="right", no_wrap=True)
    if has_tcp:
        table.add_column("TCP RETX", justify="right", no_wrap=True)
    if show_trend:
        table.add_column("GPU UTIL TREND", no_wrap=True)
    for node, cur in zip(metrics.nodes, latest):
        v = cur.values
        gpu_mem = _pct(v.gpu_memory_used_bytes, v.gpu_memory_total_bytes)
        row = [
            escape(node.name),
            _node_state(node, stacked=True),
            _gpu_util(v) + cur.note("gpu_util_percent", "gpu_util_min_percent"),
            (
                _used_of_total(v.gpu_memory_used_bytes, v.gpu_memory_total_bytes, bar=False)
                if room or gpu_mem is None
                else _bar(gpu_mem)
            )
            + cur.note("gpu_memory_used_bytes", "gpu_memory_total_bytes"),
            _temp(v, node.window) + cur.note("gpu_temperature_celsius"),
            _power(v, node.window) + cur.note("gpu_power_watts"),
            _bar(v.cpu_util_percent) + cur.note("cpu_util_percent"),
            _bar(_pct(v.memory_used_bytes, v.memory_total_bytes))
            + cur.note("memory_used_bytes", "memory_total_bytes"),
            _pair(v.network_rx_bytes_per_second, v.network_tx_bytes_per_second, "/s")
            + cur.note("network_rx_bytes_per_second", "network_tx_bytes_per_second"),
            _pair(v.ib_rx_bytes_per_second, v.ib_tx_bytes_per_second, "/s")
            + cur.note("ib_rx_bytes_per_second", "ib_tx_bytes_per_second"),
        ]
        if has_ib:
            row.append(_ib_health(node.ib_ports))
        if has_xids:
            row.append(_xid_count(node))
        if has_nvlink:
            row.append(
                _rate(v.gpu_nvlink_bytes_per_second) + cur.note("gpu_nvlink_bytes_per_second")
            )
        if has_sm_clock:
            row.append(_sm_clock(v) + cur.note("gpu_sm_clock_mhz", "gpu_sm_clock_min_mhz"))
        if has_tcp:
            row.append(
                _per_second(v.tcp_retransmits_per_second) + cur.note("tcp_retransmits_per_second")
            )
        if show_trend:
            row.append(_trend(node.series, "gpu_util_percent", metrics.step_seconds))
        table.add_row(*row)
    return table


def _node_summary(node: NodeMetrics, step: int, trends: bool) -> Table:
    show_trend = trends and not is_plain_mode()
    table = Table(show_header=False, box=None, pad_edge=False)
    table.add_column(style="bold")
    table.add_column(no_wrap=True)
    if show_trend:
        table.add_column(no_wrap=True)
    latest = _Latest(node, step)
    cur = latest.values
    rows = [("STATE", _node_state(node), None, False)]
    if node.xid_errors or node.health is not None:
        rows.append(("XIDS", _xid_count(node), None, False))
    rows += [
        ("CPU", _bar(cur.cpu_util_percent), "cpu_util_percent", True),
    ]
    if cur.gpu_util_min_percent is not None:
        rows.append(
            ("GPU UTIL", _gpu_util(cur), ("gpu_util_percent", "gpu_util_min_percent"), True)
        )
    rows += [
        (
            "MEMORY",
            _used_of_total(cur.memory_used_bytes, cur.memory_total_bytes),
            ("memory_used_bytes", "memory_total_bytes"),
            False,
        ),
        (
            "GPU MEMORY",
            _used_of_total(cur.gpu_memory_used_bytes, cur.gpu_memory_total_bytes),
            ("gpu_memory_used_bytes", "gpu_memory_total_bytes"),
            False,
        ),
    ]
    if cur.gpu_power_watts is not None or _power(cur, node.window) != MISSING:
        rows.append(("GPU POWER", _power(cur, node.window), "gpu_power_watts", False))
    if cur.gpu_temperature_celsius is not None or node.window is not None:
        rows.append(
            ("GPU TEMP", _temp(cur, node.window, peak=True), "gpu_temperature_celsius", False)
        )
    if cur.gpu_nvlink_bytes_per_second is not None:
        rows.append(
            (
                "NVLINK",
                _rate(cur.gpu_nvlink_bytes_per_second),
                "gpu_nvlink_bytes_per_second",
                False,
            )
        )
    if cur.gpu_sm_clock_mhz is not None or cur.gpu_sm_clock_min_mhz is not None:
        rows.append(
            ("SM CLOCK", _sm_clock(cur), ("gpu_sm_clock_mhz", "gpu_sm_clock_min_mhz"), False)
        )
    rows += [
        ("NET IN", _rate(cur.network_rx_bytes_per_second), "network_rx_bytes_per_second", False),
        ("NET OUT", _rate(cur.network_tx_bytes_per_second), "network_tx_bytes_per_second", False),
    ]
    if cur.tcp_retransmits_per_second is not None:
        rows.append(
            (
                "TCP RETRANS",
                _per_second(cur.tcp_retransmits_per_second),
                "tcp_retransmits_per_second",
                False,
            )
        )
    if node.ib_ports or cur.ib_rx_bytes_per_second is not None:
        ib_errors = (
            _errors(_port_errors(node.ib_ports), " in window")
            if cur.ib_errors_per_second is None
            else _errors(cur.ib_errors_per_second, "/s")
        )
        rows += [
            ("IB IN", _rate(cur.ib_rx_bytes_per_second), "ib_rx_bytes_per_second", False),
            ("IB OUT", _rate(cur.ib_tx_bytes_per_second), "ib_tx_bytes_per_second", False),
            ("IB ERRORS", ib_errors, "ib_errors_per_second", False),
        ]
    for label, value, key, percent in rows:
        # A cell derived from more than one metric (used of total) is annotated
        # from all of them; the first is the one the trend is drawn from.
        keys = (key,) if isinstance(key, str) else key
        cells = [label, value + latest.note(*keys) if keys else value]
        if show_trend:
            cells.append(_trend(node.series, keys[0], step, percent) if keys else "")
        table.add_row(*cells)
    return table


def _gpus_table(node: NodeMetrics, step: int, trends: bool) -> Table:
    show_trend = trends and not is_plain_mode()
    table = Table(show_header=True, header_style="bold", box=None, pad_edge=False)
    table.add_column("GPU", justify="right")
    table.add_column("UTIL", no_wrap=True)
    table.add_column("MEMORY", no_wrap=True)
    table.add_column("TEMP", justify="right")
    table.add_column("POWER", justify="right")
    gpus = sorted(node.gpus, key=lambda g: g.index)
    latest = [_Latest(g, step) for g in gpus]
    has_nvlink = any(c.values.gpu_nvlink_bytes_per_second is not None for c in latest)
    has_clocks = any(
        c.values.gpu_sm_clock_mhz is not None or c.values.gpu_memory_clock_mhz is not None
        for c in latest
    )
    if has_nvlink:
        table.add_column("NVLINK", justify="right", no_wrap=True)
    if has_clocks:
        table.add_column("SM/MEM CLOCK", justify="right", no_wrap=True)
    if show_trend:
        table.add_column("UTIL TREND", no_wrap=True)
        table.add_column("TEMP TREND", no_wrap=True)
    for gpu, latest_gpu in zip(gpus, latest):
        cur = latest_gpu.values
        note = latest_gpu.note
        row = [
            str(gpu.index),
            _bar(cur.gpu_util_percent) + note("gpu_util_percent"),
            _used_of_total(cur.gpu_memory_used_bytes, cur.gpu_memory_total_bytes)
            + note("gpu_memory_used_bytes", "gpu_memory_total_bytes"),
            _temp(cur, gpu.window) + note("gpu_temperature_celsius"),
            _power(cur, gpu.window) + note("gpu_power_watts"),
        ]
        if has_nvlink:
            row.append(_rate(cur.gpu_nvlink_bytes_per_second) + note("gpu_nvlink_bytes_per_second"))
        if has_clocks:
            row.append(
                _clocks(cur.gpu_sm_clock_mhz, cur.gpu_memory_clock_mhz)
                + note("gpu_sm_clock_mhz", "gpu_memory_clock_mhz")
            )
        if show_trend:
            row.append(_trend(gpu.series, "gpu_util_percent", step))
            row.append(_trend(gpu.series, "gpu_temperature_celsius", step, percent=False))
        table.add_row(*row)
    return table


def _ib_state(port: IbPortMetrics) -> str:
    if port.state is None:
        return MISSING
    style = IB_STATE_STYLES.get(port.state)
    label = escape(port.state.replace("_", " "))
    text = f"[{style}]{label}[/{style}]" if style else label
    if port.physical_state:
        text += f" [dim]{escape(port.physical_state.replace('_', ' '))}[/dim]"
    return text


def _link_rate(value: Optional[float]) -> str:
    return MISSING if value is None else f"{value * 8 / 1e9:.0f} Gb/s"


def _ib_errors(port: IbPortMetrics) -> str:
    counts = [
        ("symbol", port.symbol_errors),
        ("link down", port.link_downed),
        ("receive", port.receive_errors),
    ]
    if all(count is None for _, count in counts):
        return MISSING
    raised = [f"{name} {count}" for name, count in counts if count]
    if not raised:
        return "[dim]0[/dim]"
    return f"[bold red]{', '.join(raised)}[/bold red]"


def _ib_ports_table(node: NodeMetrics) -> Table:
    table = Table(show_header=True, header_style="bold", box=None, pad_edge=False)
    table.add_column("IB PORT", no_wrap=True)
    table.add_column("STATE", no_wrap=True)
    table.add_column("RATE", justify="right", no_wrap=True)
    table.add_column("IN", justify="right", no_wrap=True)
    table.add_column("OUT", justify="right", no_wrap=True)
    table.add_column("ERRORS (WINDOW)")
    for port in node.ib_ports:
        table.add_row(
            escape(f"{port.device}/{port.port}"),
            _ib_state(port),
            _link_rate(port.rate_bytes_per_second),
            _rate(port.current.ib_rx_bytes_per_second),
            _rate(port.current.ib_tx_bytes_per_second),
            _ib_errors(port),
        )
    return table


def _duration(seconds: int) -> str:
    if seconds % 3600 == 0:
        return f"{seconds // 3600}h"
    if seconds % 60 == 0:
        return f"{seconds // 60}min"
    return f"{seconds}s"


def _header(
    metrics: ClusterNodeMetrics,
    node: Optional[NodeMetrics],
    node_name: Optional[str],
    total: Optional[int] = None,
    order: Optional[str] = None,
    job: Optional[int] = None,
) -> str:
    name = escape(metrics.cluster_display_name)
    parts = [f"[bold]{name}[/bold]"]
    if job is not None:
        parts.append(f"Slurm job {job}")
    if node is not None:
        gpus = f"{node.gpu_count}× {node.gpu_type}" if node.gpu_count and node.gpu_type else ""
        parts.append(f"[bold]{escape(node.name)}[/bold]" + (f" {escape(gpus)}" if gpus else ""))
    elif node_name is not None:
        parts.append(f"[bold]{escape(node_name)}[/bold]")
    elif metrics.nodes:
        count = len(metrics.nodes)
        gpus = sum(n.gpu_count or 0 for n in metrics.nodes)
        of = f" of {total}" if total is not None and total != count else ""
        summary = f"{count}{of} node{'s' if (total or count) != 1 else ''}"
        parts.append(f"{summary}, {gpus} GPUs" if gpus else summary)
    if order is not None:
        parts.append(f"{SORT_LABELS[order]} first")
    window = WINDOW_LABELS.get(metrics.window, escape(metrics.window))
    parts.append(f"{window}, {_duration(metrics.step_seconds)} steps")
    return " · ".join(parts)


def _inspection_legend() -> Text:
    from .factory import UNDER_INSPECTION_LEGEND

    return Text.from_markup(f"[dim]{UNDER_INSPECTION_LEGEND}[/dim]")


def render_metrics(
    metrics: ClusterNodeMetrics,
    node_name: Optional[str],
    trends: bool = True,
    total: Optional[int] = None,
    order: Optional[str] = None,
    missing: Sequence[str] = (),
    job: Optional[int] = None,
) -> List[RenderableType]:
    """Everything one refresh prints, as a list so plain mode can print it piecewise.

    ``total`` is the node count before ``--nodes``/``--top`` cut it down,
    ``order`` the ``--sort`` key and ``missing`` the ``--nodes`` names the
    response did not hold.
    """
    node = next((n for n in metrics.nodes if n.name == node_name), None) if node_name else None
    out: List[RenderableType] = [
        Text.from_markup(_header(metrics, node, node_name, total, order, job))
    ]
    if missing and metrics.available:
        shown = ", ".join(missing[:MISSING_NAMES_SHOWN])
        if len(missing) > MISSING_NAMES_SHOWN:
            shown += f", +{len(missing) - MISSING_NAMES_SHOWN} more"
        out.append(
            Text.from_markup(f"[yellow]Not GPU nodes of this cluster: {escape(shown)}[/yellow]")
        )
    if not metrics.available:
        reason = escape(
            metrics.unavailable_reason
            or UNAVAILABLE_FALLBACK.get(metrics.unavailable_code or "", "no metrics to show")
        )
        out.append(Text.from_markup(f"[yellow]Metrics are unavailable: {reason}[/yellow]"))
        return out
    if not metrics.nodes:
        out.append(Text.from_markup("[dim]No node metrics reported in this window.[/dim]"))
        return out
    if node_name is None:
        out.append(_nodes_table(metrics, trends))
        if any(n.state == "cordoned" for n in metrics.nodes):
            out.append(_inspection_legend())
        if any(_hardware_xids(n) for n in metrics.nodes):
            out += [Text(), _xid_table(metrics.nodes, show_node=True, application=False)]
        note = _application_xid_note(metrics.nodes)
        if note:
            out.append(Text.from_markup(note))
        out += _ib_events(metrics.nodes, show_node=True, limit=IB_EVENTS_SHOWN)
        return out
    if node is None:
        name = escape(node_name)
        out.append(Text.from_markup(f"[yellow]Node '{name}' is not reporting metrics.[/yellow]"))
        return out
    out.append(_node_summary(node, metrics.step_seconds, trends))
    if node.state == "cordoned":
        out.append(_inspection_legend())
    if _silent(node):
        out.append(Text.from_markup(_silent_line(node)))
    elif node.gpus:
        out.append(Text())
        out.append(_gpus_table(node, metrics.step_seconds, trends))
    elif node.reporting == "host_only":
        out.append(
            Text.from_markup(
                "[dim]The GPU exporter is silent, so there is no per-GPU breakdown.[/dim]"
            )
        )
    else:
        out.append(
            Text.from_markup(
                "[dim]No per-GPU breakdown was returned in this scrape; retry to fetch it.[/dim]"
            )
        )
    if node.ib_ports:
        out.append(Text())
        out.append(_ib_ports_table(node))
    if node.xid_errors:
        out += [Text(), _xid_table([node], show_node=False)]
    out += _ib_events([node], show_node=False, limit=len(node.ib_events or []))
    if _ib_events_failed(node):
        out.append(Text.from_markup("[dim]IB events could not be read this time.[/dim]"))
    return out


def _fail(json_mode: bool, code: str, message: str) -> NoReturn:
    """JSON mode: one ``{"error": {code, message}}`` object on stderr; else the human line."""
    if json_mode:
        typer.echo(json.dumps({"error": {"code": code, "message": message}}), err=True)
    else:
        console.print(f"[red]Error:[/red] {escape(message)}")
    raise typer.Exit(ERROR_EXIT_CODES[code])


def _error_code(error: APIError) -> str:
    if isinstance(error, UnauthorizedError):
        return "unauthorized"
    if isinstance(error, NotFoundError):
        return "not_found"
    if isinstance(error, ServerError) and str(error).startswith("HTTP 503"):
        return "metrics_unavailable"
    return "server_error"


def _filter_error(
    error: APIError, cluster: str, job: Optional[int], nodes: Optional[str]
) -> Optional[Tuple[str, str]]:
    """``(code, message)`` for a ``--job``/``--nodes`` rejection, or None for any other error."""
    if job is None and nodes is None:
        return None
    text = str(error)
    flag = f"--job {job}" if job is not None else f"--nodes '{nodes}'"
    if isinstance(error, ValidationError) or text.startswith("HTTP 422"):
        detail = text.removeprefix("HTTP 422: ")
        return "invalid_argument", f"The server rejected {flag}: {detail}"
    if job is not None and "Slurm" in text:
        if isinstance(error, NotFoundError):
            return "not_found", (
                f"Slurm job {job} was not found on cluster '{cluster}' "
                "(live queue and the last 7 days of accounting)."
            )
        if isinstance(error, ServerError):
            return "server_error", f"Could not look up Slurm job {job}: {text}"
    if nodes is not None and isinstance(error, NotFoundError):
        return "not_found", (
            f"None of --nodes '{nodes}' is a GPU node of cluster '{cluster}', or the cluster "
            "was not found or is not your team's."
        )
    return None


def _error_message(
    error: APIError,
    cluster: str,
    node: Optional[str],
    has_team: bool = True,
    job: Optional[int] = None,
    nodes: Optional[str] = None,
) -> Tuple[str, str]:
    """``(code, message)`` for a failed metrics request; the message is plain text."""
    scoped = _filter_error(error, cluster, job, nodes)
    if scoped is not None:
        return scoped
    code = _error_code(error)
    if code == "unauthorized":
        return code, f"{error} Cluster metrics need the factory read scope."
    if code == "not_found":
        if not has_team:
            # Without a team the selector went to the server as an id, because
            # display names and indexes only exist in `prime factory status`.
            # Say that, rather than leaving it reading as a permissions problem
            # — and say it with `--node` too, where the cause is the same.
            target = f"Cluster '{cluster}'"
            if node is not None:
                target += f" or its node '{node}'"
            return code, (
                f"{target} was not found. No team is selected, so a display name or "
                "index can't be resolved — run `prime switch` to select a team, or "
                "pass --team <team_id>."
            )
        if node is not None:
            return code, (
                f"Cluster '{cluster}' or its node '{node}' was not found, "
                "or you are not a member of the cluster's team."
            )
        return code, (
            f"Cluster '{cluster}' was not found, or you are not a member of its team. "
            "Run `prime factory status` to see your clusters."
        )
    if code == "metrics_unavailable":
        return code, "Node metrics are unavailable right now: the metrics store can't be reached."
    return code, str(error)


def _resolve_cluster_id(selector: str, team: Optional[str], json_mode: bool) -> str:
    """Map a display name or 1-based index from `prime factory status` to a cluster id.

    Anything that doesn't match (or no team context) is passed through as an id.
    If the status lookup fails, only a selector that could be an id is passed through.
    """
    team_id = team or Config().team_id
    if not team_id:
        return selector
    try:
        clusters = FactoryClient(APIClient()).get_status(team_id).clusters
    except APIError as e:
        if ID_LIKE.fullmatch(selector) and not selector.isdigit():
            return selector
        code = _error_code(e)
        _fail(
            json_mode,
            "server_error" if code == "metrics_unavailable" else code,
            f"Could not resolve cluster '{selector}' by name or index: "
            f"`prime factory status` failed ({e}). Pass the cluster id instead.",
        )
    if any(c.id == selector for c in clusters):
        return selector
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
        return selector
    if matches[0].id is None:
        _fail(
            json_mode,
            "invalid_argument",
            "This server does not report cluster ids yet; pass the cluster id instead of its name.",
        )
    return matches[0].id


def _strip_series(raw: Dict[str, Any]) -> Dict[str, Any]:
    """The raw response without ``series`` on nodes, GPUs and IB ports."""

    def drop(item: Dict[str, Any]) -> Dict[str, Any]:
        out = {k: v for k, v in item.items() if k != "series"}
        for key in ("gpus", "ib_ports"):
            if key in out:
                out[key] = [drop(child) for child in out[key]]
        return out

    return {**raw, "nodes": [drop(node) for node in raw["nodes"]]}


def _split_hostlist(spec: str) -> List[str]:
    """Split on the commas outside ``[...]``: ``a-[1,2],b`` is two patterns."""
    parts, depth, current = [], 0, ""
    for char in spec:
        if char == "[":
            depth += 1
        elif char == "]":
            depth -= 1
        if char == "," and depth == 0:
            parts.append(current)
            current = ""
        else:
            current += char
    parts.append(current)
    return [part.strip() for part in parts if part.strip()]


def _expand_host(pattern: str) -> List[str]:
    match = re.search(r"\[([^\[\]]*)\]", pattern)
    if match is None:
        if "[" in pattern or "]" in pattern:
            raise ValueError(f"unbalanced brackets in '{pattern}'")
        return [pattern]
    head, tail = pattern[: match.start()], pattern[match.end() :]
    names: List[str] = []
    for item in match.group(1).split(","):
        low, dash, high = item.strip().partition("-")
        if not low.isdigit() or (dash and not high.isdigit()):
            raise ValueError(f"'{item}' in '{pattern}' is not a number or a range")
        if not dash:
            values = [low]
        else:
            if int(high) < int(low) or int(high) - int(low) >= HOSTLIST_MAX:
                raise ValueError(f"range '{item}' in '{pattern}' is reversed or too large")
            values = [str(i).zfill(len(low)) for i in range(int(low), int(high) + 1)]
        for value in values:
            names += _expand_host(head + value + tail)
            if len(names) > HOSTLIST_MAX:
                raise ValueError(f"more than {HOSTLIST_MAX} nodes")
    return names


def expand_hostlist(spec: str) -> List[str]:
    """Node names from a comma list or a Slurm hostlist (``gpu-[001-004,010]``), in order."""
    names: List[str] = []
    for pattern in _split_hostlist(spec):
        names += [name for name in _expand_host(pattern) if name not in names]
    if not names:
        raise ValueError("no node names given")
    return names


def _application_xid(xid: XidError) -> bool:
    if xid.category is not None:
        return xid.category == "application"
    return xid.code in APPLICATION_XIDS


def _hardware_xids(node: NodeMetrics) -> List[XidError]:
    return [x for x in node.xid_errors if not _application_xid(x)]


def _error_score(node: NodeMetrics, step: int) -> Tuple[float, ...]:
    """Active hardware XIDs, IB ports not up, IB errors in the window, seconds of
    thermal or power-brake throttling, then all hardware XIDs."""
    hardware = _hardware_xids(node)
    ports_down = sum(
        1
        for p in node.ib_ports
        if p.state is not None and p.state not in ("active", "active_defer")
    )
    values = _Latest(node, step).values
    window = node.window
    if window is not None and (
        window.gpu_thermal_violation_seconds is not None
        or window.gpu_power_violation_seconds is not None
    ):
        throttled = _throttled_seconds(window)
    else:
        throttled = (values.gpu_thermal_violation_percent or 0) + (
            values.gpu_power_violation_percent or 0
        )
    return (
        sum(1 for x in hardware if x.active),
        ports_down,
        _port_errors(node.ib_ports) or 0,
        throttled,
        len(hardware),
    )


def _sort_key(sort: str, node: NodeMetrics, step: int) -> Tuple[Any, ...]:
    """Worst first; a node without the value sorts after every node with it."""
    values = _Latest(node, step).values
    if sort == "temp":
        temp = values.gpu_temperature_celsius
        return (temp is None, -(temp or 0), node.name)
    if sort == "min-clock":
        clock = values.gpu_sm_clock_min_mhz
        if clock is None:
            clock = values.gpu_sm_clock_mhz
        return (clock is None, clock or 0, node.name)
    return (tuple(-n for n in _error_score(node, step)), node.name)


def _scope(
    metrics: ClusterNodeMetrics,
    names: Optional[Sequence[str]],
    sort: Optional[str],
    top: Optional[int],
) -> Tuple[ClusterNodeMetrics, List[str]]:
    """``metrics`` cut down to ``names``, sorted worst first and cut to ``top``.

    The raw response follows the same selection and order, so ``--json`` keeps
    every key the server sent for the nodes it keeps. Also returns the asked-for
    names the response does not hold.
    """
    raw_nodes = metrics.raw_response.get("nodes", [])
    indices = list(range(len(metrics.nodes)))
    missing: List[str] = []
    if names is not None:
        wanted = set(names)
        indices = [i for i in indices if metrics.nodes[i].name in wanted]
        present = {metrics.nodes[i].name for i in indices}
        missing = [name for name in names if name not in present]
    if sort is not None:
        indices.sort(key=lambda i: _sort_key(sort, metrics.nodes[i], metrics.step_seconds))
    if top is not None:
        indices = indices[:top]
    scoped = metrics.model_copy(update={"nodes": [metrics.nodes[i] for i in indices]})
    raw = dict(metrics.raw_response)
    if len(raw_nodes) == len(metrics.nodes):
        raw["nodes"] = [raw_nodes[i] for i in indices]
    scoped._raw_response = raw
    return scoped, missing


def _raise_keyboard_interrupt(signum: int, frame: Any) -> NoReturn:
    raise KeyboardInterrupt


def _watch_footer(interval: int, error: Optional[str]) -> str:
    stamp = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
    footer = f"[dim]Updated {stamp} · refreshing every {interval}s · Ctrl+C to exit[/dim]"
    if error:
        footer = f"[yellow]Refresh failed: {escape(error)}[/yellow]\n" + footer
    return footer


def _refresh(fetch: Any, previous: ClusterNodeMetrics, describe: Any):
    """Keep the last good frame on a failed refresh instead of exiting."""
    try:
        return fetch(), None
    except APIError as e:
        return previous, describe(e)[1]


def _cluster_selector(argument: Optional[str], option: Optional[str], json_mode: bool) -> str:
    """The cluster from the positional argument or ``--cluster``, which mean the same."""
    if argument is not None and option is not None and argument != option:
        _fail(
            json_mode,
            "invalid_argument",
            f"Two clusters given: '{argument}' and --cluster '{option}'. Pass one.",
        )
    selector = argument if argument is not None else option
    if selector is not None:
        return selector
    _fail(json_mode, "invalid_argument", "Missing cluster: pass it as an argument or --cluster.")


def cluster_metrics(
    cluster: Optional[str] = typer.Argument(
        None,
        help="Cluster id, or display name / 1-based index from `prime factory status`",
    ),
    cluster_option: Optional[str] = typer.Option(
        None, "--cluster", help="Same as the CLUSTER argument, for symmetry with `nodes`"
    ),
    window: str = typer.Option(
        "1h",
        "--window",
        help="Time window: "
        + ", ".join(f"{w} ({WINDOW_LABELS[w].lower()})" for w in METRICS_WINDOWS),
    ),
    node: Optional[str] = typer.Option(
        None, "--node", help="Show the per-GPU breakdown for one node"
    ),
    nodes: Optional[str] = typer.Option(
        None,
        "--nodes",
        help="Only these nodes: a comma list or a Slurm hostlist, e.g. gpu-[025,031-033]",
    ),
    job: Optional[int] = typer.Option(
        None,
        "--job",
        min=1,
        help="Only the nodes this Slurm job holds (or held, up to 7 days ago)",
    ),
    sort: Optional[str] = typer.Option(
        None,
        "--sort",
        help="Worst nodes first: temp (hottest), min-clock (slowest GPU's SM clock), "
        "errors (active hardware XIDs, then IB ports down, IB errors, throttled time)",
    ),
    top: Optional[int] = typer.Option(
        None, "--top", min=1, help="Keep only the first N nodes after --sort"
    ),
    json_output: bool = typer.Option(
        False, "--json", help="Print the API response as JSON (same as --output json)"
    ),
    output: str = typer.Option("table", "--output", "-o", help="Output format: table or json"),
    current_only: bool = typer.Option(
        False,
        "--current-only",
        help="Latest values only: drop series from JSON and trend columns from tables",
    ),
    watch: bool = typer.Option(False, "--watch", help="Refresh until interrupted"),
    interval: int = typer.Option(
        10, "--interval", "-n", min=2, help="Seconds between refreshes with --watch"
    ),
    team: Optional[str] = typer.Option(
        None,
        "--team",
        "-t",
        hidden=True,
        help="Team ID override for name/index lookup (defaults to the selected account context)",
    ),
) -> None:
    """Show per-node GPU, CPU, memory and network metrics for a dedicated cluster."""
    if json_output:
        output = "json"
    if output not in ("table", "json"):
        _fail(False, "invalid_argument", f"Invalid output format: {output}")
    json_mode = output == "json"
    if window not in METRICS_WINDOWS:
        _fail(
            json_mode,
            "invalid_argument",
            f"Invalid --window '{window}'. Choose one of: {', '.join(METRICS_WINDOWS)}.",
        )
    if watch and json_mode:
        _fail(json_mode, "invalid_argument", "--watch cannot be combined with JSON output.")
    selector = _cluster_selector(cluster, cluster_option, json_mode)
    if sort is not None and sort not in SORT_KEYS:
        _fail(
            json_mode,
            "invalid_argument",
            f"Invalid --sort '{sort}'. Choose one of: {', '.join(SORT_KEYS)}.",
        )
    if top is not None and sort is None:
        _fail(json_mode, "invalid_argument", f"--top needs --sort {'|'.join(SORT_KEYS)}.")
    if node is not None and sort is not None:
        _fail(
            json_mode,
            "invalid_argument",
            "--node shows a single node; it cannot be combined with --sort or --top.",
        )
    if sum(option is not None for option in (node, nodes, job)) > 1:
        _fail(json_mode, "invalid_argument", "Pass only one of --node, --nodes and --job.")
    node_names: Optional[List[str]] = None
    if nodes is not None:
        try:
            node_names = expand_hostlist(nodes)
        except ValueError as e:
            _fail(json_mode, "invalid_argument", f"Invalid --nodes '{nodes}': {e}.")

    has_team = bool(team or Config().team_id)
    client = FactoryMetricsClient(APIClient())
    trends = not current_only

    # Resolving a name or index costs a `prime factory status` call (1.5s warm,
    # 13s cold) on top of the metrics call. A cluster id needs no lookup at all,
    # so spend it only on a selector that cannot already be one. The 404 below
    # is the safety net if the guess is wrong, and it is cheap: the server
    # rejects an unknown id before it queries anything.
    guessed = bool(CLUSTER_ID.fullmatch(selector))
    cluster_id = selector if guessed else _resolve_cluster_id(selector, team, json_mode)

    def fetch() -> ClusterNodeMetrics:
        return client.get_node_metrics(
            cluster_id,
            window,
            node,
            current_only,
            nodes=nodes.strip() if nodes is not None else None,
            slurm_job_id=job,
        )

    def describe(error: APIError) -> Tuple[str, str]:
        return _error_message(error, selector, node, has_team, job=job, nodes=nodes)

    try:
        metrics = fetch()
    except NotFoundError as e:
        # Only a guess is worth a second look. A selector that already went
        # through the lookup would pay for `/factory/status` twice and surface
        # a resolve error in place of this 404 — which is the real answer when
        # the cluster is resolved and it is the `--node` that does not exist.
        resolved = _resolve_cluster_id(selector, team, json_mode) if guessed else cluster_id
        if resolved == cluster_id:
            _fail(json_mode, *describe(e))
        cluster_id = resolved
        try:
            metrics = fetch()
        except APIError as retry:
            _fail(json_mode, *describe(retry))
    except APIError as e:
        _fail(json_mode, *describe(e))

    # Servers that know `slurm_job_id=` always send `missing_nodes`; an older one
    # ignores the parameter and would return the whole cluster as the job's.
    if job is not None and "missing_nodes" not in metrics.raw_response:
        _fail(
            json_mode,
            "server_error",
            "This server does not support --job yet. Use --nodes with the job's nodelist "
            "from `prime factory workloads` instead.",
        )

    # --nodes is filtered by the server when it can; an older server returns
    # every node and the same names are picked out here.
    scoping = node_names is not None or sort is not None

    def render(full: ClusterNodeMetrics) -> List[RenderableType]:
        if node is not None:
            return render_metrics(full, node, trends)
        scoped, missing = _scope(full, node_names, sort, top) if scoping else (full, [])
        missing += [name for name in full.missing_nodes if name not in missing]
        return render_metrics(
            scoped, None, trends, total=len(full.nodes), order=sort, missing=missing, job=job
        )

    if json_mode:
        raw = (
            _scope(metrics, node_names, sort, top)[0].raw_response
            if scoping
            else metrics.raw_response
        )
        output_data_as_json(_strip_series(raw) if current_only else raw, console)
        return

    if not watch:
        for item in render(metrics):
            console.print(item)
        return

    error: Optional[str] = None
    previous_sigterm = signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)
    try:
        # Live draws nothing when stdout is not a terminal, so a piped
        # --watch would otherwise write no bytes at all.
        if is_plain_mode() or not console.is_terminal:
            while True:
                for item in render(metrics):
                    console.print(item)
                console.print(_watch_footer(interval, error))
                time.sleep(interval)
                metrics, error = _refresh(fetch, metrics, describe)
        else:
            with Live(console=console, auto_refresh=False) as live:
                while True:
                    frame = [
                        *render(metrics),
                        Text(),
                        Text.from_markup(_watch_footer(interval, error)),
                    ]
                    live.update(Group(*frame), refresh=True)
                    time.sleep(interval)
                    metrics, error = _refresh(fetch, metrics, describe)
    except KeyboardInterrupt:
        return
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm or signal.SIG_DFL)
