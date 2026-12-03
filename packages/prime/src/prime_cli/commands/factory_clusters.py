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
    IbPortMetrics,
    MetricPoint,
    MetricValues,
    NodeMetrics,
)
from ..client import APIClient, APIError, ServerError
from ..core import Config
from ..core.client import NotFoundError, UnauthorizedError
from ..utils import get_console, human_age, is_plain_mode, json_output_help, output_data_as_json

# `cluster_metrics` is registered on the factory app itself (factory.py), not
# on a sub-app of its own: it sits alongside `status`, `nodes` and `workloads`
# as one more view of the same clusters.
console = get_console()

METRICS_JSON_HELP = json_output_help(
    ". = {schema_version, cluster_id, cluster_display_name, window, step_seconds,",
    "     as_of, available, unavailable_reason, unavailable_code, nodes[]}",
    ".nodes[] = {name, gpu_type, gpu_count, state, current, current_age_seconds,",
    "            coverage, series, gpus[], ib_ports[], xid_errors[], health}",
    ".health = ok | gpu_error | null (no XID gauge); tables show gpu_error as `GPU error`",
    ".xid_errors[] = {gpu, code, meaning, first_seen, last_seen, active}, newest first",
    ".gpus[] = {index, current, current_age_seconds, series} — filled only with --node",
    ".ib_ports[] = {device, port, state, physical_state, rate_bytes_per_second,",
    "               symbol_errors, link_downed, receive_errors, current, series}",
    "              (current/series only with --node)",
    ".current = {gpu_util_percent, gpu_memory_used_bytes, gpu_temperature_celsius,",
    "            gpu_power_watts, gpu_nvlink_bytes_per_second, gpu_sm_clock_mhz,",
    "            gpu_memory_clock_mhz, cpu_util_percent, memory_used_bytes,",
    "            memory_total_bytes, network_rx_bytes_per_second,",
    "            network_tx_bytes_per_second, tcp_retransmits_per_second,",
    "            ib_rx_bytes_per_second, ib_tx_bytes_per_second}",
    "          Not yet populated by every server (null until then):",
    "            gpu_memory_total_bytes, ib_errors_per_second",
    ".series = {<metric>: [{timestamp, value}]} keyed by .current field names, on the",
    "          step_seconds grid; a key is absent without data, value is null for a gap",
    ".current_age_seconds = {<metric>: seconds} when current predates the final step",
    ".coverage = {<metric>: {reporting, total}} GPUs/ports summed into a node value",
    "  (both optional; tables mark old values `·30s` and partial sums `(4/8)`)",
    "Newer servers may add keys; they are passed through here and not rendered.",
    "--node: the server returns only that node in .nodes[]",
    "--current-only: series is dropped from nodes[], gpus[] and ib_ports[]",
    "Errors go to stderr as {error: {code, message}}; code: invalid_argument,",
    "  ambiguous_cluster, not_found, unauthorized, metrics_unavailable, server_error",
    "Exit codes (all output modes): 0 ok, 1 other error, 2 invalid usage,",
    "  3 cluster/node not found or no access, 4 unauthorized,",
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


def _node_state(node: NodeMetrics) -> str:
    """The node's state, with a GPU error in place of "ready" (or after any other state)."""
    if node.health != "gpu_error":
        return _state(node.state)
    error = "GPU error" if is_plain_mode() else "[bold red]GPU error[/bold red]"
    return error if node.state == "ready" else f"{_state(node.state)}, {error}"


def _xid_count(node: NodeMetrics) -> str:
    """`2 (1 active)`; a dim 0 when the node reports XIDs and has none."""
    if not node.xid_errors:
        return MISSING if node.health is None else "[dim]0[/dim]"
    active = sum(1 for x in node.xid_errors if x.active)
    text = str(len(node.xid_errors))
    if active:
        text += f" [bold red]({active} active)[/bold red]"
    return text


def _xid_table(nodes: Sequence[NodeMetrics], show_node: bool) -> Table:
    table = Table(show_header=True, header_style="bold", box=None, pad_edge=False)
    if show_node:
        table.add_column("NODE", style="bold", no_wrap=True)
    table.add_column("GPU", justify="right")
    table.add_column("XID", justify="right")
    table.add_column("MEANING")
    table.add_column("LAST SEEN", justify="right", no_wrap=True)
    table.add_column("STATUS", no_wrap=True)
    for node in nodes:
        for xid in node.xid_errors:
            row = [escape(node.name)] if show_node else []
            row += [
                str(xid.gpu),
                str(xid.code),
                escape(xid.meaning) if xid.meaning else MISSING,
                f"{human_age(xid.last_seen)} ago" if xid.last_seen else MISSING,
                "[bold red]active[/bold red]" if xid.active else "[dim]recent[/dim]",
            ]
            table.add_row(*row)
    return table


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
    has_sm_clock = room and any(c.values.gpu_sm_clock_mhz is not None for c in latest)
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
            _node_state(node),
            _bar(v.gpu_util_percent) + cur.note("gpu_util_percent"),
            (
                _used_of_total(v.gpu_memory_used_bytes, v.gpu_memory_total_bytes, bar=False)
                if room or gpu_mem is None
                else _bar(gpu_mem)
            )
            + cur.note("gpu_memory_used_bytes", "gpu_memory_total_bytes"),
            _num(v.gpu_temperature_celsius, "°C") + cur.note("gpu_temperature_celsius"),
            _num(v.gpu_power_watts, " W") + cur.note("gpu_power_watts"),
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
            row.append(_num(v.gpu_sm_clock_mhz, " MHz") + cur.note("gpu_sm_clock_mhz"))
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
    if cur.gpu_power_watts is not None:
        rows.append(("GPU POWER", _num(cur.gpu_power_watts, " W"), "gpu_power_watts", False))
    if cur.gpu_nvlink_bytes_per_second is not None:
        rows.append(
            (
                "NVLINK",
                _rate(cur.gpu_nvlink_bytes_per_second),
                "gpu_nvlink_bytes_per_second",
                False,
            )
        )
    if cur.gpu_sm_clock_mhz is not None:
        rows.append(("SM CLOCK", _num(cur.gpu_sm_clock_mhz, " MHz"), "gpu_sm_clock_mhz", False))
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
            _num(cur.gpu_temperature_celsius, "°C") + note("gpu_temperature_celsius"),
            _num(cur.gpu_power_watts, " W") + note("gpu_power_watts"),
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
    metrics: ClusterNodeMetrics, node: Optional[NodeMetrics], node_name: Optional[str]
) -> str:
    name = escape(metrics.cluster_display_name)
    parts = [f"[bold]{name}[/bold]"]
    if node is not None:
        gpus = f"{node.gpu_count}× {node.gpu_type}" if node.gpu_count and node.gpu_type else ""
        parts.append(f"[bold]{escape(node.name)}[/bold]" + (f" {escape(gpus)}" if gpus else ""))
    elif node_name is not None:
        parts.append(f"[bold]{escape(node_name)}[/bold]")
    elif metrics.nodes:
        count = len(metrics.nodes)
        gpus = sum(n.gpu_count or 0 for n in metrics.nodes)
        summary = f"{count} node{'s' if count != 1 else ''}"
        parts.append(f"{summary}, {gpus} GPUs" if gpus else summary)
    window = WINDOW_LABELS.get(metrics.window, escape(metrics.window))
    parts.append(f"{window}, {_duration(metrics.step_seconds)} steps")
    return " · ".join(parts)


def _inspection_legend() -> Text:
    from .factory import UNDER_INSPECTION_LEGEND

    return Text.from_markup(f"[dim]{UNDER_INSPECTION_LEGEND}[/dim]")


def render_metrics(
    metrics: ClusterNodeMetrics, node_name: Optional[str], trends: bool = True
) -> List[RenderableType]:
    """Everything one refresh prints, as a list so plain mode can print it piecewise."""
    node = next((n for n in metrics.nodes if n.name == node_name), None) if node_name else None
    out: List[RenderableType] = [Text.from_markup(_header(metrics, node, node_name))]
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
        if any(n.xid_errors for n in metrics.nodes):
            out += [Text(), _xid_table(metrics.nodes, show_node=True)]
        return out
    if node is None:
        missing = escape(node_name)
        out.append(Text.from_markup(f"[yellow]Node '{missing}' is not reporting metrics.[/yellow]"))
        return out
    out.append(_node_summary(node, metrics.step_seconds, trends))
    if node.state == "cordoned":
        out.append(_inspection_legend())
    if node.gpus:
        out.append(Text())
        out.append(_gpus_table(node, metrics.step_seconds, trends))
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


def _error_message(
    error: APIError, cluster: str, node: Optional[str], has_team: bool = True
) -> Tuple[str, str]:
    """``(code, message)`` for a failed metrics request; the message is plain text."""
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


def _raise_keyboard_interrupt(signum: int, frame: Any) -> NoReturn:
    raise KeyboardInterrupt


def _watch_footer(interval: int, error: Optional[str]) -> str:
    stamp = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
    footer = f"[dim]Updated {stamp} · refreshing every {interval}s · Ctrl+C to exit[/dim]"
    if error:
        footer = f"[yellow]Refresh failed: {escape(error)}[/yellow]\n" + footer
    return footer


def _refresh(fetch: Any, previous: ClusterNodeMetrics, cluster: str, node: Optional[str]):
    """Keep the last good frame on a failed refresh instead of exiting."""
    try:
        return fetch(), None
    except APIError as e:
        return previous, _error_message(e, cluster, node)[1]


def cluster_metrics(
    cluster: str = typer.Argument(
        ..., help="Cluster id, or display name / 1-based index from `prime factory status`"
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

    has_team = bool(team or Config().team_id)
    client = FactoryMetricsClient(APIClient())
    trends = not current_only

    # Resolving a name or index costs a `prime factory status` call (1.5s warm,
    # 13s cold) on top of the metrics call. A cluster id needs no lookup at all,
    # so spend it only on a selector that cannot already be one. The 404 below
    # is the safety net if the guess is wrong, and it is cheap: the server
    # rejects an unknown id before it queries anything.
    guessed = bool(CLUSTER_ID.fullmatch(cluster))
    cluster_id = cluster if guessed else _resolve_cluster_id(cluster, team, json_mode)

    def fetch() -> ClusterNodeMetrics:
        return client.get_node_metrics(cluster_id, window, node, current_only)

    try:
        metrics = fetch()
    except NotFoundError as e:
        # Only a guess is worth a second look. A selector that already went
        # through the lookup would pay for `/factory/status` twice and surface
        # a resolve error in place of this 404 — which is the real answer when
        # the cluster is resolved and it is the `--node` that does not exist.
        resolved = _resolve_cluster_id(cluster, team, json_mode) if guessed else cluster_id
        if resolved == cluster_id:
            _fail(json_mode, *_error_message(e, cluster, node, has_team))
        cluster_id = resolved
        try:
            metrics = fetch()
        except APIError as retry:
            _fail(json_mode, *_error_message(retry, cluster, node, has_team))
    except APIError as e:
        _fail(json_mode, *_error_message(e, cluster, node, has_team))

    if json_mode:
        raw = metrics.raw_response
        output_data_as_json(_strip_series(raw) if current_only else raw, console)
        return

    if not watch:
        for item in render_metrics(metrics, node, trends):
            console.print(item)
        return

    error: Optional[str] = None
    previous_sigterm = signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)
    try:
        # Live draws nothing when stdout is not a terminal, so a piped
        # --watch would otherwise write no bytes at all.
        if is_plain_mode() or not console.is_terminal:
            while True:
                for item in render_metrics(metrics, node, trends):
                    console.print(item)
                console.print(_watch_footer(interval, error))
                time.sleep(interval)
                metrics, error = _refresh(fetch, metrics, cluster, node)
        else:
            with Live(console=console, auto_refresh=False) as live:
                while True:
                    frame = [
                        *render_metrics(metrics, node, trends),
                        Text(),
                        Text.from_markup(_watch_footer(interval, error)),
                    ]
                    live.update(Group(*frame), refresh=True)
                    time.sleep(interval)
                    metrics, error = _refresh(fetch, metrics, cluster, node)
    except KeyboardInterrupt:
        return
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm or signal.SIG_DFL)
