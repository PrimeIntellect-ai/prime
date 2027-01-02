"""`prime factory` — Model Factory fleet status and workloads."""

import math
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, NamedTuple, Optional, Protocol, Sequence, Tuple

import typer
from rich.markup import escape as rich_escape
from rich.table import Table
from rich.text import Text

from ..api.factory import (
    FactoryClient,
    FactoryCluster,
    FactoryNode,
    FactoryNodes,
    FactoryNodesCluster,
    FactoryPool,
    FactorySource,
    FactoryStatus,
    FactoryWorkload,
    FactoryWorkloads,
)
from ..api.factory_k8s import FactoryK8sClient
from ..client import APIClient, APIError
from ..core import Config
from ..utils import (
    PlainTyper,
    get_console,
    human_age,
    is_plain_mode,
    json_output_help,
    output_data_as_json,
    validate_output_format,
)
from .factory_k8s_workloads import K8sPool, load_jobs, reservation_pools

app = PlainTyper(
    help="View your team's dedicated Model Factory clusters, GPU allocations, and workloads.",
    no_args_is_help=True,
)
console = get_console()

FACTORY_STATUS_JSON_HELP = json_output_help(
    ". = {schema_version, as_of, clusters[]}",
    ".clusters[] = {display_name, gpu_type, total_gpus, status,",
    "                 unassigned_gpus, unknown_gpus, allocations[], sources[]}",
    ".allocations[] = {type, reserved_gpus, in_use_gpus, idle_inside_gpus, unknown_gpus,",
    "                  no_partition_gpus — slurm only: GPUs on nodes in no",
    "                  Slurm partition, never counted in idle_inside_gpus}",
    ".sources[] = {kind, status, observed_at}",
    "(legacy servers emit .clusters[].pools[] with the same fields)",
    "--team: use a different team than the selected account context",
)

FACTORY_NODES_JSON_HELP = json_output_help(
    ". = {schema_version, as_of, clusters[], sources[]}",
    ".clusters[] = {display_name, status, nodes[]}",
    ".nodes[] = {name, state, gpu_type, gpus_total, gpus_used, assigned_to,",
    "            slurm_bucket, partitions, taint_reason, power_cycle_requested_at}",
    ".partitions = [<name>] — [] means in no partition (state no_partition)",
    ".taint_reason = {taints, validation, validation_failure, validation_message,",
    "                 validation_failure_at}",
    ".validation_message = what a pending node's validation last reported; may be a",
    "                      check still in progress",
    ".power_cycle_requested_at = when a reboot was requested (ISO 8601 UTC), or",
    "                            'pending'; null when no reboot is pending",
    ".sources[] = {kind, status, observed_at} — one capacity entry per cluster,",
    "                                     in the same order as clusters[]",
    "--team: use a different team than the selected account context",
)

SLURM_ALLOCATED_IDLE_NOTE = (
    "slurm allocated/idle/draining = internal Slurm breakdown; uses explicit per-node slurm_bucket "
    "when available (matching dashboard), otherwise derives from state/gpus_used heuristic"
)


def _truncated_note(limit: int) -> str:
    """The dim truncation note, derived from the effective page size.

    Raising --limit is only advice while there is headroom to raise it.
    """
    note = f"Showing first {limit} workloads — narrow the server query with --type/--state/--since"
    if limit < WORKLOAD_LIMIT_MAX:
        note += ", or raise --limit"
    return note


# Plain-language names for source kinds shown to users. The internal enum
# values (e.g. "capacity") never appear in table output.
FRIENDLY_DATA_NAMES = {
    "capacity": "node data",
    "training": "training data",
    "inference": "inference data",
    "slurm": "scheduler data",
}


def _friendly_data_name(kind: str) -> str:
    return FRIENDLY_DATA_NAMES.get(kind, f"{rich_escape(kind)} data")


def _last_seen_phrase(sources: List[FactorySource]) -> str:
    """Render `<data> last seen <age> ago` for degraded sources, plain words only."""
    names: List[str] = []
    oldest: Optional[datetime] = None
    for source in sources:
        name = _friendly_data_name(source.kind)
        if name not in names:
            names.append(name)
        if source.observed_at and (oldest is None or source.observed_at < oldest):
            oldest = source.observed_at
    phrase = " and ".join(names) if names else "data"
    if oldest is not None:
        return f"{phrase} last seen {human_age(oldest)} ago"
    return f"{phrase} unavailable"


def _styled_status(status: Optional[str]) -> str:
    if status == "online":
        return "[green]online[/green]"
    if status == "offline":
        return "[red]offline[/red]"
    return rich_escape(status or "unknown")


class _DisplayNamedCluster(Protocol):
    """Structural type: anything with a public display name.

    The status and nodes payloads are different envelope shapes; cluster
    selection and labeling only ever read `display_name`.
    """

    display_name: str


def _cluster_label(cluster: _DisplayNamedCluster, index: int, multi: bool) -> str:
    label = rich_escape(cluster.display_name)
    if multi:
        label = f"[cyan]\\[{index}][/cyan] {label}"
    return f"[bold]{label}[/bold]"


class _Usage(NamedTuple):
    """Node counts for one table row: free + slurm + busy + unavailable == nodes.

    Matches the dashboard's four capacity buckets (mutually exclusive):
    - free: ready nodes outside Slurm with no GPU work (schedulable)
    - slurm: all nodes claimed by Slurm (labeled "in Slurm"; idle inside is NOT free)
    - busy: ready nodes outside Slurm running GPU work
    - unavailable: not-ready nodes outside Slurm

    Slurm pools store internal breakdown in separate fields (matches dashboard labels):
    - slurm_allocated: estimated allocated nodes within Slurm (from running jobs)
    - slurm_idle: ready spare nodes within Slurm (NOT counted in free)
    - slurm_draining: approximated from non-ready Slurm nodes (cordoned/offline)
    - slurm_no_partition: Slurm nodes in no partition (unschedulable, never idle)
    These do NOT participate in the four-bucket sum (they're subdivisions of `slurm`).
    """

    nodes: int
    free: int
    slurm: int
    busy: int
    unavailable: int
    slurm_allocated: int = 0
    slurm_idle: int = 0
    slurm_draining: int = 0
    slurm_no_partition: int = 0


def _gpus_per_node(nodes: List[FactoryNode]) -> int:
    """Node size of a cluster; a few nodes under-report their GPUs, so take the max."""
    return max((n.gpus_total or 0 for n in nodes), default=0)


def _pool_usage(
    nodes: List[FactoryNode],
    slurm_jobs: List[FactoryWorkload],
    allocations: List[FactoryPool],
) -> List[Tuple[str, _Usage]]:
    """Split one cluster's nodes into pools; every node lands in exactly one.

    Uses actual per-node data from the factory nodes API. Slurm breakdown prefers
    explicit slurm_bucket field when present, falls back to state/gpus_used heuristic.
    Ready non-Slurm nodes holding GPUs are attributed to training and inference from
    the allocation summary; whatever is left over is "other".

    Returns pools with _Usage where the four buckets (free/slurm/busy/unavailable)
    are mutually exclusive and sum to nodes. Slurm pools store internal breakdown
    in slurm_allocated/slurm_idle/slurm_draining fields.
    """
    gpus_per_node = _gpus_per_node(nodes)

    slurm = [n for n in nodes if n.assigned_to == "slurm"]

    # Prefer explicit slurm_bucket when available, fall back to heuristic
    slurm_with_bucket = [n for n in slurm if n.slurm_bucket is not None]
    if slurm_with_bucket:
        # Use explicit API buckets (matches dashboard bucketSlurmNode)
        slurm_allocated = sum(1 for n in slurm if n.slurm_bucket == "allocated")
        slurm_idle = sum(1 for n in slurm if n.slurm_bucket == "idle")
        slurm_draining = sum(1 for n in slurm if n.slurm_bucket == "draining")
        # Nodes with null bucket (missing/empty Slurm states) are in IN SLURM total
        # but not shown in allocated/idle/draining breakdown (matches dashboard treatment)
    else:
        # Fall back to state/gpus_used heuristic when slurm_bucket unavailable
        slurm_allocated = sum(1 for n in slurm if n.state == "ready" and (n.gpus_used or 0) > 0)
        slurm_idle = sum(1 for n in slurm if n.state == "ready" and (n.gpus_used or 0) == 0)
        slurm_draining = sum(1 for n in slurm if n.state == "draining")
    slurm_no_partition = sum(1 for n in slurm if n.state == "no_partition")

    names = sorted({job.scheduler_display_name for job in slurm_jobs if job.scheduler_display_name})
    slurm_label = f"slurm ({', '.join(names)})" if names else "slurm"
    # Slurm pool: ALL Slurm nodes go in slurm bucket only (free=0, busy=0, unavailable=0)
    # Internal breakdown stored separately in slurm_* fields (allocated/idle/draining)
    pools = [
        (
            slurm_label,
            _Usage(
                len(slurm),
                0,
                len(slurm),
                0,
                0,
                slurm_allocated,
                slurm_idle,
                slurm_draining,
                slurm_no_partition,
            ),
        )
    ]

    direct = [n for n in nodes if n.assigned_to != "slurm"]
    ready = [n for n in direct if n.state == "ready"]
    busy = sum(1 for n in ready if (n.gpus_used or 0) > 0)
    unattributed = busy
    for kind in ("training", "inference"):
        gpus = sum(a.in_use_gpus or 0 for a in allocations if a.type == kind)
        count = min(math.ceil(gpus / gpus_per_node) if gpus_per_node else 0, unattributed)
        # Training/inference pools: all nodes are busy (outside Slurm)
        pools.append((kind, _Usage(count, 0, 0, count, 0)))
        unattributed -= count
    # Other busy nodes (direct, ready, GPU work but not training/inference)
    pools.append(("other", _Usage(unattributed, 0, 0, unattributed, 0)))
    free = len(ready) - busy
    down = len(direct) - len(ready)
    # Unassigned: free nodes and unavailable nodes (outside Slurm)
    pools.append(("unassigned", _Usage(free + down, free, 0, 0, down)))
    return pools


def _cluster_pools(
    cluster: FactoryCluster, nodes_cluster: FactoryNodesCluster, slurm_jobs: FactoryWorkloads
) -> List[Tuple[str, _Usage]]:
    """A cluster's pool usage from its nodes and the running Slurm jobs on it."""
    jobs = [
        job
        for job in slurm_jobs.workloads
        if job.cluster_display_name == cluster.display_name
        and job.type == "slurm"
        and job.state == "running"
    ]
    return _pool_usage(nodes_cluster.nodes, jobs, cluster.pools)


def _usage_total(pools: List[Tuple[str, _Usage]]) -> _Usage:
    """Sum pools into cluster total; only sums the four-bucket fields.

    slurm_allocated/slurm_idle/slurm_draining are internal Slurm breakdown and must not be summed.
    """
    usages = [usage for _, usage in pools]
    return _Usage(
        nodes=sum(u.nodes for u in usages),
        free=sum(u.free for u in usages),
        slurm=sum(u.slurm for u in usages),
        busy=sum(u.busy for u in usages),
        unavailable=sum(u.unavailable for u in usages),
        # Slurm internal fields are not summed (they're already in the slurm pool)
        slurm_allocated=0,
        slurm_idle=0,
        slurm_draining=0,
    )


def _ambiguous_names(status: FactoryStatus, nodes: FactoryNodes) -> set:
    """Display names that appear twice in either snapshot: the two requests
    are independent, so such names cannot be paired safely."""
    return _duplicated_names([c.display_name for c in status.clusters]) | _duplicated_names(
        [c.display_name for c in nodes.clusters]
    )


def _short_gpu_type(gpu_type: Optional[str]) -> str:
    """Compact GPU model for the glance: 'B300_262GB' -> 'B300'."""
    if not gpu_type:
        return "—"
    return rich_escape(gpu_type.split("_")[0])


def _paired_nodes(
    cluster: FactoryCluster, index: int, nodes: FactoryNodes, ambiguous_names: set
) -> Optional[Tuple[FactoryNodesCluster, FactorySource]]:
    """The node view of a status cluster, paired by payload position.

    The status and nodes payloads are separate requests: a position whose
    name differs, or a name that appears twice in either payload, cannot
    be paired safely — never show one cluster's nodes on another's row.
    """
    if index >= len(nodes.clusters) or cluster.display_name in ambiguous_names:
        return None
    nodes_cluster = nodes.clusters[index]
    if nodes_cluster.display_name != cluster.display_name:
        return None
    return nodes_cluster, nodes.sources[index]


def _cluster_warning(
    cluster: FactoryCluster,
    paired: Optional[Tuple[FactoryNodesCluster, FactorySource]],
    slurm_jobs: FactoryWorkloads,
) -> Optional[str]:
    """One short line when the cluster is not online or its data is degraded."""
    problems: List[str] = []
    if cluster.status != "online":
        problems.append(_styled_status(cluster.status))
    sources = list(cluster.sources)
    if paired is None:
        problems.append("node data unavailable")
    else:
        nodes_cluster, node_source = paired
        sources.append(node_source)
        if any(n.assigned_to == "slurm" for n in nodes_cluster.nodes):
            sources.extend(slurm_jobs.sources)
    degraded = [s for s in sources if s.status != "ok"]
    if degraded:
        problems.append(_last_seen_phrase(degraded))
    return " · ".join(problems) if problems else None


def _no_partition_note(cluster: FactoryCluster, pools: List[Tuple[str, _Usage]]) -> Optional[str]:
    """`2 Slurm nodes (16 GPUs) in no partition — not schedulable`, or None.

    Nodes come from the node inventory, GPUs from the slurm allocation's
    ``no_partition_gpus``; older servers send neither.
    """
    nodes = sum(usage.slurm_no_partition for _, usage in pools)
    gpus = next(
        (a.no_partition_gpus for a in cluster.pools if a.type == "slurm" and a.no_partition_gpus),
        0,
    )
    if not nodes and not gpus:
        return None
    parts = []
    if nodes:
        parts.append(f"{nodes} Slurm node{'s' if nodes != 1 else ''}")
    if gpus:
        parts.append(f"({gpus} GPUs)" if nodes else f"{gpus} Slurm GPUs")
    return f"{' '.join(parts)} in no partition — not schedulable"


def _duplicated_names(names: List[str]) -> set:
    counts: Dict[str, int] = {}
    for name in names:
        counts[name] = counts.get(name, 0) + 1
    return {name for name, count in counts.items() if count > 1}


def _bucket_counts(usage: _Usage) -> tuple:
    """Extract the four-bucket counts for table display: (nodes, free, slurm, busy, unavailable).

    Never use the raw _Usage tuple in tables - it has 8 fields but tables only show 5.
    """
    return (usage.nodes, usage.free, usage.slurm, usage.busy, usage.unavailable)


def _count_cell(count: int) -> Text:
    # Zeros are dimmed so the non-zero counts stand out.
    return Text(str(count), style="dim default" if count == 0 else "")


def _render_status_table(
    status: FactoryStatus,
    nodes: FactoryNodes,
    slurm_jobs: FactoryWorkloads,
    selected: Optional[List[int]],
    verbose: bool,
) -> None:
    """One row per cluster, counted in nodes (sinfo-style); --verbose adds pool sub-rows.

    ``selected`` holds the original payload indices of a --cluster
    selection, so rows keep the 1-based index users select by and node
    views pair positionally with the full payload.
    """
    table = Table(show_header=True, header_style="bold", show_lines=False)
    table.add_column("CLUSTER", style="cyan")
    table.add_column("GPU")
    table.add_column("NODES", justify="right")
    table.add_column("FREE", justify="right", style="green")
    table.add_column("IN SLURM", justify="right")
    table.add_column("BUSY", justify="right")
    table.add_column("UNAVAILABLE", justify="right", style="red")

    ambiguous = _ambiguous_names(status, nodes)
    multi = len(status.clusters) > 1
    indices = selected if selected is not None else list(range(len(status.clusters)))
    warnings: List[str] = []
    for position, index in enumerate(indices):
        if verbose and position:
            table.add_section()
        cluster = status.clusters[index]
        name_cell = rich_escape(cluster.display_name)
        if multi:
            name_cell = f"[cyan]\\[{index + 1}][/cyan] {name_cell}"
        gpu_cell = _short_gpu_type(cluster.gpu_type)
        paired = _paired_nodes(cluster, index, nodes, ambiguous)
        warning = _cluster_warning(cluster, paired, slurm_jobs)
        if warning:
            warnings.append(f"{name_cell}: {warning}")
        pools = _cluster_pools(cluster, paired[0], slurm_jobs) if paired is not None else []
        no_partition = _no_partition_note(cluster, pools)
        if no_partition:
            warnings.append(f"{name_cell}: {no_partition}")
        if paired is None:
            table.add_row(name_cell, gpu_cell, *["—"] * 5)
            continue
        table.add_row(name_cell, gpu_cell, *map(_count_cell, _bucket_counts(_usage_total(pools))))
        if verbose:
            for label, usage in pools:
                if usage.nodes:
                    table.add_row(
                        f"  {rich_escape(label)}",
                        "",
                        *map(_count_cell, _bucket_counts(usage)),
                        style="dim",
                    )
    console.print(table)
    for warning in warnings:
        console.print(f"[yellow]{warning}[/yellow]")
    if verbose:
        console.print(f"[dim]{SLURM_ALLOCATED_IDLE_NOTE}[/dim]", highlight=False)


def _fetch_usage_view(
    client: FactoryClient, team_id: str, **workload_query: Any
) -> Tuple[FactoryStatus, FactoryNodes, FactoryWorkloads]:
    """Status, node inventory, and workloads, fetched in parallel."""
    with ThreadPoolExecutor(max_workers=3) as executor:
        status = executor.submit(client.get_status, team_id)
        nodes = executor.submit(client.get_nodes, team_id)
        workloads = executor.submit(client.get_workloads, team_id, **workload_query)
        return status.result(), nodes.result(), workloads.result()


def _select_cluster_indices(
    clusters: Sequence[_DisplayNamedCluster], selector: str, err_console: Any
) -> List[int]:
    """Select clusters by display name (exact) or 1-based index.

    Returns the selected indices so both the parsed models (table mode) and
    the raw API response clusters (JSON mode) can be filtered consistently.
    Errors go to ``err_console`` so the JSON stream on stdout stays clean.
    """
    matches = [i for i, c in enumerate(clusters) if c.display_name == selector]
    if len(matches) > 1:
        err_console.print(
            f"[red]Error:[/red] '{rich_escape(selector)}' matches multiple clusters. "
            "Use its 1-based index from `prime factory status` instead."
        )
        raise typer.Exit(1)
    if matches:
        return matches

    # Index path: ASCII digits only. str.isdigit() is True for Unicode
    # digits (e.g. '²', '①') that int() cannot parse, so a plain isdigit()
    # guard would raise ValueError instead of the clean miss error below.
    if selector.isascii() and selector.isdigit():
        index = int(selector)
        if 1 <= index <= len(clusters):
            return [index - 1]

    err_console.print(f"[red]Error:[/red] No cluster matched '{rich_escape(selector)}'.")
    if clusters:
        names = ", ".join(
            f"[{i + 1}] {rich_escape(c.display_name)}" for i, c in enumerate(clusters)
        )
        err_console.print(f"[dim]Available clusters: {names}[/dim]")
    raise typer.Exit(1)


@app.command(name="status", epilog=FACTORY_STATUS_JSON_HELP)
def factory_status(
    team: Optional[str] = typer.Option(
        None,
        "--team",
        "-t",
        hidden=True,
        help="Team ID override (defaults to the selected account context)",
    ),
    cluster: Optional[str] = typer.Option(
        None,
        "--cluster",
        help="Show only this cluster, by display name or 1-based index",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        help="Break each cluster down by pool: slurm, training, inference, other, unassigned",
    ),
    json_output: bool = typer.Option(
        False, "--json", help="Print the API response as JSON (same as --output json)"
    ),
    output: str = typer.Option("table", "--output", "-o", help="Output format: table or json"),
) -> None:
    """Show node usage across your team's factory clusters."""

    if json_output:
        output = "json"
    validate_output_format(output, console)

    # JSON mode keeps stdout strictly data: every diagnostic goes to stderr.
    err_console = get_console(stderr=True) if output == "json" else console

    team_id = team or Config().team_id
    if not team_id:
        err_console.print(
            "No team selected in the current account context. "
            "`prime factory status` shows your team's dedicated clusters."
        )
        err_console.print(
            "[dim]Run `prime switch` to select a team, or pass --team <team_id>.[/dim]"
        )
        return

    try:
        client = FactoryClient(APIClient())
        if output == "json":
            status = client.get_status(team_id)
        else:
            status, nodes, slurm_jobs = _fetch_usage_view(
                client, team_id, workload_type="slurm", state="running"
            )
    except APIError as e:
        # Escape upstream error text: raw brackets (e.g. pydantic
        # "[type=...]" metadata) would crash Rich markup rendering.
        err_console.print(f"[red]Error:[/red] {rich_escape(str(e))}")
        raise typer.Exit(1)

    clusters = status.clusters
    selected: Optional[List[int]] = None
    if cluster is not None:
        selected = _select_cluster_indices(clusters, cluster, err_console)
        clusters = [clusters[i] for i in selected]

    if output == "json":
        payload = status.raw_response
        if selected is not None:
            # Filter the raw response objects, not re-serialized models, so
            # --json stays an exact passthrough of the API payload.
            raw_clusters = status.raw_response.get("clusters", [])
            payload = {**status.raw_response, "clusters": [raw_clusters[i] for i in selected]}
        output_data_as_json(payload, console)
        return

    if not clusters:
        console.print("No factory clusters allocated.")
        return

    _render_status_table(status, nodes, slurm_jobs, selected, verbose)


FACTORY_WORKLOADS_JSON_HELP = json_output_help(
    ". = {schema_version, as_of, workloads[], sources[]}",
    ".workloads[] = {id, type, cluster_display_name, name, state, native_state,",
    "                 scheduler_display_name — the slurm cluster",
    "                 (deployment) the job runs on; null = direct platform",
    "                 placement or an unidentified deployment (rendered unknown),",
    "                 owner{kind, display_name}, requested_gpus, allocated_gpus,",
    "                 created_at, started_at, ended_at (terminal rows),",
    "                 reason (when supplied),",
    "                 source{kind, status, observed_at}}",
    ".sources[] = {kind, status, observed_at}",
    "--team: use a different team than the selected account context",
)

# Server-side filter values, mirrored from the public contract.
WORKLOAD_TYPE_FILTERS = ("training", "inference", "slurm")
WORKLOAD_STATE_FILTERS = ("running", "queued", "completed", "failed", "all")
# Terminal (or mixed-history) queries: larger result sets — the DURATION
# column appears and a default --limit applies.
TERMINAL_QUERY_STATES = ("completed", "failed", "all")
WORKLOAD_TERMINAL_STATES = ("completed", "failed")
# History queries can be large; the server caps at 200 rows.
WORKLOAD_LIMIT_MAX = 200
WORKLOAD_TERMINAL_DEFAULT_LIMIT = 50

# Plain-language row-group names for degraded sources; the internal source
# enum values never appear in their own right.
FRIENDLY_JOB_NAMES = {
    "training": "training jobs",
    "inference": "inference jobs",
    "slurm": "slurm jobs",
}


def _workload_kind(workload: FactoryWorkload) -> str:
    """Source kind that produced the row; falls back to the workload type."""
    return workload.source.kind or workload.type


def _view_degraded_sources(
    workloads: FactoryWorkloads,
    view_rows: List[FactoryWorkload],
    suppressed: List[FactoryWorkload],
    requested_type: Optional[str] = None,
    scheduler_filter_active: bool = False,
) -> List[FactorySource]:
    """Warning sources for the workloads view — warnings, never row erasure.

    Rows render on their own per-row evidence, so an aggregate degraded
    source can never erase healthy peers. Envelope-degraded kinds warn when
    they have rows in the narrowed view — even when every returned row of
    the kind is fresh, because the degraded portion produced no rows and
    must not vanish silently — or when they produced no rows at all in the
    payload (a failed read must not masquerade as an empty fleet). Kinds
    narrowed out of the view entirely do not warn.
    """
    warnings: List[FactorySource] = []
    seen: set = set()
    view_kinds = {row.source.kind for row in view_rows}
    payload_kinds = {row.source.kind for row in workloads.workloads}
    for source in workloads.sources:
        if source.status != "ok" and source.kind not in seen:
            zero_rows = source.kind not in payload_kinds
            if (
                requested_type is not None
                and source.kind != requested_type
                and zero_rows
                and source.kind not in view_kinds
            ):
                # Kinds narrowed out server-side by --type: their absence
                # is expected filtering, not a failed read.
                continue
            if source.kind in view_kinds or zero_rows:
                seen.add(source.kind)
                warnings.append(source)
            elif scheduler_filter_active and source.kind == requested_type:
                # The scheduler predicate removed every row of this kind
                # from the narrowed view; the degraded read may be exactly
                # the omitted portion — keep the warning.
                seen.add(source.kind)
                warnings.append(source)
    newest_by_kind: Dict[str, FactorySource] = {}
    for row in suppressed:
        kind = row.source.kind
        current = newest_by_kind.get(kind)
        if current is None or _is_newer_observed_at(row.source, current):
            # Several degraded rows may carry fallback evidence for the
            # same kind; the newest observation is the honest last-seen.
            newest_by_kind[kind] = row.source
    for source in newest_by_kind.values():
        if source.kind not in seen:
            seen.add(source.kind)
            warnings.append(source)
    return warnings


def _is_newer_observed_at(candidate: FactorySource, current: FactorySource) -> bool:
    """True when candidate's observation is more recent than current's.

    A missing observed_at on the incumbent never beats an observed
    candidate; two missing observed_ats keep the first (stable order).
    """
    if candidate.observed_at is None:
        return False
    if current.observed_at is None:
        return True
    return candidate.observed_at > current.observed_at


def _jobs_unavailable_line(
    kind: str, source: Optional[FactorySource], mixed_coverage: bool = False
) -> str:
    """Plain-language degraded-aggregate warning.

    Fresh rows of the same kind render alongside ("mixed coverage"): say
    the data is partial without claiming all jobs are gone, and omit the
    age — the aggregate's observed_at then describes the healthy read and
    cannot be attributed to the degraded evidence honestly. Without fresh
    peers, the wording keeps the degraded evidence's last-seen age.
    """
    if mixed_coverage:
        return f"some {rich_escape(kind)} job data is unavailable — results may be incomplete"
    jobs = FRIENDLY_JOB_NAMES.get(kind, f"{rich_escape(kind)} jobs")
    return f"{jobs} unavailable — {_last_seen_phrase([source] if source else [])}"


def _workload_owner_cell(workload: FactoryWorkload) -> str:
    owner = workload.owner
    if owner.display_name is None:
        return "[dim]-[/dim]"
    return rich_escape(owner.display_name)


def _parse_since(value: str) -> datetime:
    """Parse --since: Nd (days ago), Nh (hours ago), or an ISO 8601 stamp."""
    text = value.strip()
    days = re.fullmatch(r"(\d+)d", text)
    if days:
        try:
            return datetime.now(timezone.utc) - timedelta(days=int(days.group(1)))
        except (OverflowError, OSError):
            # Out-of-range relatives are invalid input, never a crash.
            raise ValueError(f"Invalid --since '{text}'.") from None
    hours = re.fullmatch(r"(\d+)h", text)
    if hours:
        try:
            return datetime.now(timezone.utc) - timedelta(hours=int(hours.group(1)))
        except (OverflowError, OSError):
            raise ValueError(f"Invalid --since '{text}'.") from None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        raise ValueError(f"Invalid --since '{text}'.") from None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _format_duration(started: datetime, ended: datetime) -> str:
    """Compact span humanization for the DURATION column."""
    seconds = int((ended - started).total_seconds())
    if seconds < 0:
        return "[dim]-[/dim]"
    days, remainder = divmod(seconds, 86400)
    hours, remainder = divmod(remainder, 3600)
    minutes = remainder // 60
    if days:
        text = f"{days}d"
        if hours:
            text += f" {hours}h"
        return text
    if hours:
        text = f"{hours}h"
        if minutes:
            text += f" {minutes}m"
        return text
    if minutes:
        return f"{minutes}m"
    return f"{seconds}s"


def _workload_duration_cell(workload: FactoryWorkload) -> str:
    """Run duration for terminal rows; dashes when the span is unknown."""
    if (
        workload.started_at is None
        or workload.ended_at is None
        or workload.state not in WORKLOAD_TERMINAL_STATES
    ):
        return "[dim]-[/dim]"
    return _format_duration(workload.started_at, workload.ended_at)


def _workload_age_reference(workload: FactoryWorkload) -> Optional[datetime]:
    """End time for terminal rows, wait start for queued rows, run start otherwise.

    Queued rows count from created_at: Slurm reports a pending job's start
    estimate as started_at (sometimes a year ahead), and a requeued row
    keeps its historical started_at.
    """
    if workload.state in WORKLOAD_TERMINAL_STATES:
        return workload.ended_at
    if workload.state == "queued":
        return workload.created_at
    return workload.started_at if workload.started_at is not None else workload.created_at


def _squeue_time(reference: datetime) -> str:
    """Time since reference like squeue's TIME: M:SS, H:MM:SS, or D-HH:MM:SS."""
    seconds = max(0, int((datetime.now(timezone.utc) - reference).total_seconds()))
    days, seconds = divmod(seconds, 86400)
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    if days:
        return f"{days}-{hours:02}:{minutes:02}:{seconds:02}"
    if hours:
        return f"{hours}:{minutes:02}:{seconds:02}"
    return f"{minutes}:{seconds:02}"


def _workload_age_cell(workload: FactoryWorkload) -> str:
    """Ended-relative age for terminal rows; squeue-style run/wait time for live ones."""
    reference = _workload_age_reference(workload)
    if reference is None:
        return "[dim]-[/dim]"
    if workload.state in WORKLOAD_TERMINAL_STATES:
        return f"{human_age(reference)} ago"
    return _squeue_time(reference)


def _workload_gpus(workload: FactoryWorkload) -> Optional[int]:
    """GPUs a queued job waits for, or that a running job holds.

    Finished rows often lack the allocation; their request stands in.
    """
    if workload.state == "queued":
        return workload.requested_gpus
    if workload.state in WORKLOAD_TERMINAL_STATES and workload.allocated_gpus is None:
        return workload.requested_gpus
    return workload.allocated_gpus


def _workload_nodes_cell(gpus: Optional[int], gpus_per_node: int) -> str:
    """Whole nodes for node-sized jobs, GPUs below one node, cpu without GPUs."""
    if gpus is None:
        return "[dim]-[/dim]"
    if gpus == 0:
        return "[dim]cpu[/dim]"
    if not gpus_per_node or gpus < gpus_per_node:
        return f"{gpus} gpu"
    return str(math.ceil(gpus / gpus_per_node))


def _workload_sort_key(workload: FactoryWorkload) -> Tuple[int, float]:
    """Like squeue: queued before running, then the newest first."""
    reference = _workload_age_reference(workload)
    return (
        {"queued": 0, "running": 1}.get(workload.state, 2),
        -reference.timestamp() if reference else math.inf,
    )


def _workload_pool(workload: FactoryWorkload) -> Tuple[int, str]:
    """Sort rank and label of the pool a job runs in: one per Slurm cluster."""
    if workload.type == "slurm":
        return 0, f"slurm ({workload.scheduler_display_name or 'unknown'})"
    return (1 if workload.type == "training" else 2), workload.type


def _workload_state_cell(workload: FactoryWorkload) -> str:
    state_styles = {
        "running": "green",
        "queued": "yellow",
        "stopping": "yellow",
        "failed": "red",
        "completed": "dim",
    }
    state = workload.state
    if state in state_styles:
        cell = f"[{state_styles[state]}]{rich_escape(state)}[/{state_styles[state]}]"
    else:
        cell = rich_escape(state or "unknown")
    native = workload.native_state
    # PENDING only restates "queued"; other native states add detail, e.g.
    # "failed (NODE_FAIL)".
    if (
        native
        and native.lower() != state.lower()
        and (state, native.upper()) != ("queued", "PENDING")
    ):
        cell += f" [dim]({rich_escape(native)})[/dim]"
    return cell


JOB_NAME_MAX = 40


def _short_job_name(name: str) -> str:
    """Cap a job name at JOB_NAME_MAX characters, cutting the middle so both ends stay."""
    if len(name) <= JOB_NAME_MAX:
        return name
    head = JOB_NAME_MAX // 2
    tail = JOB_NAME_MAX - head - 1
    return f"{name[:head]}…{name[-tail:]}"


def _name_cell(text: str, style: str = "") -> Text:
    """A NAME cell: cut with an ellipsis when the terminal is narrow, never wrapped."""
    return Text(text, style=style, no_wrap=True, overflow="ellipsis")


# NAME gives way first on narrow terminals.
WORKLOAD_COLUMNS: Dict[str, Dict[str, Any]] = {
    "NAME": {},
    "USER": {"no_wrap": True},
    "STATE": {"no_wrap": True},
    "NODES": {"justify": "right", "no_wrap": True},
    "AGE": {"justify": "right", "no_wrap": True},
    "DURATION": {"justify": "right", "no_wrap": True},
    "REASON": {"style": "yellow"},
    "ID": {"style": "dim", "no_wrap": True},
}


def _workload_cells(
    job: FactoryWorkload, gpus_per_node: int, show_duration: bool, show_reason: bool
) -> List[Any]:
    cells: List[Any] = [
        _name_cell(f"    {_short_job_name(job.name)}") if job.name else _name_cell("    -", "dim"),
        _workload_owner_cell(job),
        _workload_state_cell(job),
        _workload_nodes_cell(_workload_gpus(job), gpus_per_node),
        _workload_age_cell(job),
    ]
    if show_duration:
        cells.append(_workload_duration_cell(job))
    if show_reason:
        cells.append(rich_escape(job.reason) if job.reason else "[dim]-[/dim]")
    cells.append(rich_escape(job.id))
    return cells


def _cell_width(cell: Any) -> int:
    return (cell if isinstance(cell, Text) else Text.from_markup(cell)).cell_len


def _usage_text(usage: _Usage, k8s_nodes: int = 0) -> Text:
    """Break out reserved Kubernetes nodes from unavailable capacity when shown."""
    text = Text()
    for count, label, style in (
        (usage.free, "free", "green"),
        (usage.slurm, "in slurm", "default"),
        (k8s_nodes, "in k8s", "default"),
        (usage.busy, "busy", "default"),
        (usage.unavailable - k8s_nodes, "unavailable", "red"),
    ):
        if label == "in k8s" and not count:
            continue
        if text:
            text.append(" · ", style="dim")
        text.append(f"{count} {label}", style=style if count else "dim")
    return text


def _slurm_usage_text(usage: _Usage) -> Text:
    """Format Slurm pool internal breakdown: `<a> allocated · <i> idle · <d> draining`.

    Matches dashboard order and labels. Omits draining when 0 (like dashboard).
    Uses dedicated slurm_* fields that don't overlap with four-bucket fields.
    """
    text = Text()
    # Always show allocated and idle; omit draining when 0 (matches dashboard)
    for count, label, style in (
        (usage.slurm_allocated, "allocated", "default"),
        (usage.slurm_idle, "idle", "default"),
    ):
        if text:
            text.append(" · ", style="dim")
        text.append(f"{count} {label}", style=style if count else "dim")

    # Show draining only when > 0
    if usage.slurm_draining > 0:
        text.append(" · ", style="dim")
        text.append(f"{usage.slurm_draining} draining", style="red")
    if usage.slurm_no_partition > 0:
        text.append(" · ", style="dim")
        text.append(f"{usage.slurm_no_partition} no partition", style="yellow")

    return text


# A pool sub-header: its label and node counts (None when not known).
_PoolHeader = Tuple[str, Optional[_Usage]]
# A pool block in a workloads table: its header rows, then its job rows.
_PoolBlock = Tuple[List[_PoolHeader], List[List[Any]]]


def _pool_header(label: str, usage: Optional[_Usage], width: Optional[int] = None) -> Text:
    """A pool sub-header with its node counts.

    When the line is wider than ``width`` the counts move to their own
    line instead of wrapping in the middle of a count.

    Slurm pools show internal busy/idle/down; other pools show relevant four-bucket fields.
    """
    header = Text()
    header.append(f"  {label}", style="dim")
    if usage is not None and usage.nodes:
        # Slurm pools use special internal breakdown formatting
        is_slurm = label.startswith("slurm")
        counts = _slurm_usage_text(usage) if is_slurm else _usage_text(usage)
        fits = width is None or header.cell_len + 3 + counts.cell_len <= width
        header.append(" · " if fits else "\n    ", style="dim")
        header.append_text(counts)
    return header


def _usage_by_cluster(
    status: FactoryStatus, nodes: FactoryNodes, slurm_jobs: FactoryWorkloads
) -> Dict[str, List[Tuple[str, _Usage]]]:
    """Each cluster's pool usage, counted exactly as `prime factory status` does."""
    ambiguous = _ambiguous_names(status, nodes)
    usage: Dict[str, List[Tuple[str, _Usage]]] = {}
    for index, cluster in enumerate(status.clusters):
        paired = _paired_nodes(cluster, index, nodes, ambiguous)
        if paired is not None:
            usage[cluster.display_name] = _cluster_pools(cluster, paired[0], slurm_jobs)
    return usage


def _k8s_block(pool: K8sPool, show_reason: bool) -> _PoolBlock:
    label = f"k8s ({pool.name}) · {pool.allocated} allocated · {pool.idle} idle"
    if pool.unknown:
        label += f" · {pool.unknown} unknown"
    if pool.jobs is None:
        label += " · jobs unavailable"
    elif pool.limited:
        label += " · limited view"
    cells = []
    for job in pool.jobs or []:
        state = "+".join(sorted(job.phases))
        style = "green" if state == "running" else "yellow"
        user = job.namespace_user or job.submitter
        row = [
            _name_cell(f"    {_short_job_name(job.name)}"),
            Text(user) if user else "[dim]-[/dim]",
            Text(state, style=style),
            str(len(job.nodes)) if job.gpu else "[dim]cpu[/dim]",
            _squeue_time(job.created) if job.created else "[dim]-[/dim]",
        ]
        if show_reason:
            row.append("[dim]-[/dim]")
        row.append(Text(f"k8s:{job.uid[:12]}"))
        cells.append(row)
    return ([(label, None)], cells)


def _render_workloads(
    status: FactoryStatus,
    rows: List[FactoryWorkload],
    gpus_per_node: Dict[str, int],
    usage: Dict[str, List[Tuple[str, _Usage]]],
    kubernetes: dict[str, dict[str, K8sPool]],
    idle_clusters: Sequence[str] = (),
    show_duration: bool = False,
) -> List[List[Any]]:
    """One section per cluster, in `prime factory status` order.

    A cluster with jobs gets a table with a block per pool. The title and
    the pool headers carry the node counts of `prime factory status`: all
    Slurm nodes on one "slurm" row above the Slurm clusters' jobs, training
    and inference on their headers, and pools without listed jobs as
    count-only rows at the end, so every node is accounted for.
    ``idle_clusters`` without jobs show just their title and a short line.
    The tables share their column widths so the columns line up.
    """
    # DURATION appears only for terminal/history queries; REASON only when
    # the backend supplied blocking/waiting labels (never invented here).
    show_reason = any(row.reason for row in rows)
    columns = ["NAME", "USER", "STATE", "NODES", "AGE"]
    if show_duration:
        columns.append("DURATION")
    if show_reason:
        columns.append("REASON")
    columns.append("ID")

    status_index: Dict[Optional[str], int] = {}
    for index, cluster in enumerate(status.clusters):
        status_index.setdefault(cluster.display_name, index)
    by_cluster: Dict[Optional[str], List[FactoryWorkload]] = {}
    for row in rows:
        by_cluster.setdefault(row.cluster_display_name, []).append(row)

    sections: List[Tuple[Text, List[_PoolBlock], List[_PoolHeader]]] = []
    for name in sorted(
        set(by_cluster) | set(idle_clusters),
        key=lambda name: (status_index.get(name, len(status_index)), name or ""),
    ):
        pools_usage = usage.get(name or "")
        reservations = kubernetes.get(name or "", {})
        k8s_nodes = sum(pool.total for pool in reservations.values())
        index = status_index.get(name)
        title = Text()
        if index is None:
            title.append(name or "unknown cluster")
        else:
            cluster = status.clusters[index]
            label = cluster.display_name
            if len(status.clusters) > 1:
                label = f"[{index + 1}] {label}"
            title.append(label, style="cyan")
            if cluster.gpu_type:
                title.append(f" · {cluster.gpu_type.split('_')[0]}", style="dim")
        if pools_usage and _usage_total(pools_usage).nodes:
            title.append(" · ", style="dim")
            title.append_text(_usage_text(_usage_total(pools_usage), k8s_nodes))

        # Pool usage by kind. The API cannot tell how many Slurm clusters
        # share the nodes or which nodes belong to which, so the Slurm counts
        # sit on their own "slurm" row above the Slurm clusters' jobs.
        kinds = {label.split()[0]: u for label, u in pools_usage or []}
        slurm_usage = kinds.pop("slurm", None)
        slurm_counts = [("slurm", slurm_usage)] if slurm_usage and slurm_usage.nodes else []
        pools: Dict[Tuple[int, str], List[FactoryWorkload]] = {}
        for row in by_cluster.get(name, []):
            pools.setdefault(_workload_pool(row), []).append(row)
        cluster_gpus_per_node = gpus_per_node.get(name or "", 0)
        blocks: List[_PoolBlock] = []
        if (pools or reservations) and slurm_counts and not any(rank == 0 for rank, _ in pools):
            blocks.append((slurm_counts, []))
        for (rank, label), jobs in sorted(pools.items()):
            if rank == 0:
                headers, slurm_counts = slurm_counts + [(label, None)], []
            else:
                headers = [(label, kinds.pop(label, None))]
            cells = [
                _workload_cells(job, cluster_gpus_per_node, show_duration, show_reason)
                for job in sorted(jobs, key=_workload_sort_key)
            ]
            blocks.append((headers, cells))
        if reservations:
            # Pool taints put these nodes in the general unavailable bucket.
            # Show them exactly once, even when the namespace isn't accessible.
            unassigned = kinds["unassigned"]
            kinds["unassigned"] = unassigned._replace(
                nodes=unassigned.nodes - k8s_nodes,
                unavailable=unassigned.unavailable - k8s_nodes,
            )
            for key in sorted(reservations):
                blocks.append(_k8s_block(reservations[key], show_reason))
        count_rows = [(label, u) for label, u in kinds.items() if u.nodes]
        sections.append((title, blocks, count_rows))

    widths = [len(column) for column in columns]
    for _, blocks, count_rows in sections:
        for label, pool_usage in [h for headers, _ in blocks for h in headers] + count_rows:
            widths[0] = max(widths[0], _pool_header(label, pool_usage).cell_len)
        for _, jobs in blocks:
            for cells in jobs:
                widths = [max(w, _cell_width(cell)) for w, cell in zip(widths, cells)]
    if not is_plain_mode():
        # NAME never pushes a table past the terminal: it gets the room left
        # after the other columns, their padding, and the borders.
        room = console.width - sum(widths[1:]) - 3 * len(columns) - 1
        widths[0] = max(1, min(widths[0], room))

    rendered: List[List[Any]] = []
    blank = [""] * (len(columns) - 1)
    for title, blocks, count_rows in sections:
        if not blocks:
            rendered.append([title, Text("no running or queued jobs", style="dim")])
            continue
        table = Table(title=title, title_justify="left", header_style="bold")
        for column, width in zip(columns, widths):
            table.add_column(column, min_width=width, **WORKLOAD_COLUMNS[column])
        for position, (headers, jobs) in enumerate(blocks):
            if position:
                table.add_section()
            for label, pool_usage in headers:
                table.add_row(_pool_header(label, pool_usage, widths[0]), *blank)
            for cells in jobs:
                table.add_row(*cells)
        if count_rows:
            table.add_section()
            for label, pool_usage in count_rows:
                table.add_row(_pool_header(label, pool_usage, widths[0]), *blank)
        rendered.append([table])
    return rendered


def _raw_workload_matches(
    raw_workload: Dict[str, Any],
    user: Optional[str],
    cluster: Optional[str],
    scheduler: Optional[str] = None,
) -> bool:
    """Raw-payload mirror of the client-side --user/--cluster predicates."""
    owner = raw_workload.get("owner") or {}
    if user is not None and owner.get("display_name") != user:
        return False
    if cluster is not None and raw_workload.get("cluster_display_name") != cluster:
        return False
    if scheduler is not None and raw_workload.get("scheduler_display_name") != scheduler:
        return False
    return True


def _filter_workload_rows(
    rows: List[FactoryWorkload],
    user: Optional[str],
    cluster: Optional[str],
    scheduler: Optional[str] = None,
) -> List[FactoryWorkload]:
    """Client-side narrowing by owner, cluster, and Slurm cluster."""
    if user is not None:
        rows = [r for r in rows if r.owner.display_name == user]
    if cluster is not None:
        rows = [r for r in rows if r.cluster_display_name == cluster]
    if scheduler is not None:
        rows = [r for r in rows if r.scheduler_display_name == scheduler]
    return rows


def _select_workload_scope(
    selector: str,
    clusters: List[FactoryCluster],
    rows: List[FactoryWorkload],
    err_console: Any,
) -> Tuple[Optional[str], Optional[str]]:
    """Resolve --cluster to a (cluster, Slurm cluster) display-name filter.

    Clusters from `prime factory status` (name or 1-based index) win;
    otherwise the selector may name a Slurm cluster seen in the jobs.
    """
    is_cluster_name = any(c.display_name == selector for c in clusters)
    if not is_cluster_name and any(row.scheduler_display_name == selector for row in rows):
        return None, selector
    index = _select_cluster_indices(clusters, selector, err_console)[0]
    return clusters[index].display_name, None


@app.command(name="workloads", epilog=FACTORY_WORKLOADS_JSON_HELP)
def factory_workloads(
    team: Optional[str] = typer.Option(
        None,
        "--team",
        "-t",
        hidden=True,
        help="Team ID override (defaults to the selected account context)",
    ),
    type: Optional[str] = typer.Option(
        None, "--type", help="Filter by workload type: training, inference, or slurm"
    ),
    state: Optional[str] = typer.Option(
        None,
        "--state",
        help="Filter by state: running, queued, completed, failed, or all "
        "(default: running and queued)",
    ),
    since: Optional[str] = typer.Option(
        None,
        "--since",
        help="Only workloads after this time: Nd, Nh, or an ISO 8601 timestamp",
    ),
    limit: Optional[int] = typer.Option(
        None,
        "--limit",
        help=(
            "Maximum Factory API rows (1-200; 50 by default for terminal queries, "
            "200 when --cluster narrows them)"
        ),
    ),
    user: Optional[str] = typer.Option(None, "--user", help="Filter by owner display name"),
    cluster: Optional[str] = typer.Option(
        None,
        "--cluster",
        help="Show only one cluster (index or name from `prime factory status`) "
        "or one Slurm cluster",
    ),
    no_k8s: bool = typer.Option(
        False, "--no-k8s", help="Skip Kubernetes pool details and local kubectl lookups"
    ),
    json_output: bool = typer.Option(
        False, "--json", help="Print the API response as JSON (same as --output json)"
    ),
    output: str = typer.Option("table", "--output", "-o", help="Output format: table or json"),
) -> None:
    """Show your team's factory jobs per cluster and pool (squeue-like).

    The live table uses kubectl to show visible jobs across each reservation
    configured with `prime factory k8s login`. Job filters and JSON use only
    the factory workloads API.
    """

    if json_output:
        output = "json"
    validate_output_format(output, console)

    # JSON mode keeps stdout strictly data: every diagnostic goes to stderr.
    err_console = get_console(stderr=True) if output == "json" else console

    if type is not None and type not in WORKLOAD_TYPE_FILTERS:
        err_console.print(
            f"[red]Error:[/red] Invalid --type '{rich_escape(type)}'. "
            f"Choose one of: {', '.join(WORKLOAD_TYPE_FILTERS)}."
        )
        raise typer.Exit(1)
    if state is not None and state not in WORKLOAD_STATE_FILTERS:
        err_console.print(
            f"[red]Error:[/red] Invalid --state '{rich_escape(state)}'. "
            f"Choose one of: {', '.join(WORKLOAD_STATE_FILTERS)}."
        )
        raise typer.Exit(1)
    since_at: Optional[datetime] = None
    if since is not None:
        try:
            since_at = _parse_since(since)
        except ValueError as e:
            # Render the parse error plainly; never leak internals.
            err_console.print(f"[red]Error:[/red] {rich_escape(str(e))}")
            err_console.print("[dim]Use Nd, Nh, or an ISO 8601 timestamp.[/dim]")
            raise typer.Exit(1)
    if limit is not None and not 1 <= limit <= WORKLOAD_LIMIT_MAX:
        err_console.print(
            f"[red]Error:[/red] Invalid --limit '{limit}'. "
            f"Choose a value between 1 and {WORKLOAD_LIMIT_MAX}."
        )
        raise typer.Exit(1)
    if limit is None and state in TERMINAL_QUERY_STATES:
        # History queries can be large; fetch a bounded page by default.
        # --cluster narrows AFTER the server pages, so request the widest
        # bounded page there — otherwise matching history beyond the
        # default page would be filtered into a false empty result.
        limit = WORKLOAD_LIMIT_MAX if cluster is not None else WORKLOAD_TERMINAL_DEFAULT_LIMIT

    team_id = team or Config().team_id
    if not team_id:
        err_console.print(
            "No team selected in the current account context. "
            "`prime factory workloads` shows your team's factory workloads."
        )
        err_console.print(
            "[dim]Run `prime switch` to select a team, or pass --team <team_id>.[/dim]"
        )
        return

    try:
        client = FactoryClient(APIClient())
        if output == "json":
            # JSON needs the status payload only to resolve --cluster.
            workloads = client.get_workloads(
                team_id, workload_type=type, state=state, since=since_at, limit=limit
            )
            clusters = client.get_status(team_id).clusters if cluster is not None else []
        else:
            # The node counts come from the same data `prime factory status` uses.
            with ThreadPoolExecutor(max_workers=2) as executor:
                usage_view = executor.submit(
                    _fetch_usage_view, client, team_id, workload_type="slurm", state="running"
                )
                listed = executor.submit(
                    client.get_workloads,
                    team_id,
                    workload_type=type,
                    state=state,
                    since=since_at,
                    limit=limit,
                )
                (status, nodes, slurm_jobs), workloads = usage_view.result(), listed.result()
            clusters = status.clusters
    except APIError as e:
        # Escape upstream error text: raw brackets (e.g. pydantic
        # "[type=...]" metadata) would crash Rich markup rendering.
        err_console.print(f"[red]Error:[/red] {rich_escape(str(e))}")
        raise typer.Exit(1)

    rows = workloads.workloads
    cluster_name: Optional[str] = None
    slurm_cluster: Optional[str] = None
    if cluster is not None:
        cluster_name, slurm_cluster = _select_workload_scope(cluster, clusters, rows, err_console)
    rows = _filter_workload_rows(rows, user, cluster_name, scheduler=slurm_cluster)

    if output == "json":
        payload = workloads.raw_response
        if user is not None or cluster is not None:
            raw_rows = workloads.raw_response.get("workloads", [])
            # Filter the raw response objects with the same predicates as
            # the parsed models, not re-serialized models, so --json stays
            # an exact passthrough — and duplicate IDs (same id, different
            # owner/cluster) do not let filtered-out twins back in.
            payload = {
                **workloads.raw_response,
                "workloads": [
                    w
                    for w in raw_rows
                    if _raw_workload_matches(w, user, cluster_name, slurm_cluster)
                ],
            }
        output_data_as_json(payload, console)
        return

    if state is None:
        # The default view is the live queue: hosted runs the backend can
        # no longer classify (state "unknown") never belong in it.
        rows = [row for row in rows if row.state in ("running", "queued")]

    # Per-row freshness governs rendering: a row renders when its OWN
    # evidence is fresh, never suppressed by an aggregate worst-source or a
    # missing sibling group. Degraded aggregates are warnings only.
    available = [row for row in rows if row.source.status == "ok"]
    suppressed = [row for row in rows if row.source.status != "ok"]
    # A selected Slurm cluster scopes the view to Slurm jobs.
    degraded = _view_degraded_sources(
        workloads,
        rows,
        suppressed,
        requested_type=type or ("slurm" if slurm_cluster else None),
        scheduler_filter_active=slurm_cluster is not None,
    )

    # Degraded sources say so before anything else: a failed read must never
    # masquerade as an empty fleet or silently vanish. Fresh rows of the
    # same kind mark mixed coverage — partial data, not "all unavailable".
    fresh_kinds = {row.source.kind for row in rows if row.source.status == "ok"}
    for source in degraded:
        warning = _jobs_unavailable_line(source.kind, source, source.kind in fresh_kinds)
        console.print(f"[yellow]{warning}[/yellow]")

    usage = _usage_by_cluster(status, nodes, slurm_jobs)
    # The live, unfiltered view also shows clusters without jobs, so idle
    # capacity stays visible — but only when the job list is complete.
    idle_clusters: List[str] = []
    complete = limit is None and not workloads.truncated
    unfiltered = state is None and type is None and user is None and since is None
    if complete and unfiltered and not slurm_cluster:
        listed_clusters = {row.cluster_display_name for row in rows}
        idle_clusters = [
            name
            for name, pools in usage.items()
            if name not in listed_clusters
            and _usage_total(pools).nodes
            and cluster_name in (None, name)
        ]

    if available or idle_clusters:
        gpus_per_node = {c.display_name: _gpus_per_node(c.nodes) for c in nodes.clusters}
        show_duration = state in TERMINAL_QUERY_STATES
        kubernetes: dict[str, dict[str, K8sPool]] = {}
        shown = {row.cluster_display_name for row in available} | set(idle_clusters)
        if unfiltered and not slurm_cluster and not no_k8s:
            for group, source in zip(nodes.clusters, nodes.sources):
                name = group.display_name
                # Only use unambiguous inventories paired by _usage_by_cluster.
                if name in shown and name in usage:
                    fresh = source.status == "ok" and group.status != "offline"
                    pools = reservation_pools(group.nodes, fresh=fresh)
                    if pools:
                        kubernetes[name] = pools
            cluster_ids = {c.display_name: c.id for c in status.clusters if c.id}
            load_jobs(FactoryK8sClient(client.client), team_id, kubernetes, cluster_ids)
        sections = _render_workloads(
            status, available, gpus_per_node, usage, kubernetes, idle_clusters, show_duration
        )
        for position, section in enumerate(sections):
            if position:
                console.print()
            for renderable in section:
                console.print(renderable)
        if workloads.truncated:
            # The backend caps the unbounded default window at 200.
            effective = limit if limit is not None else WORKLOAD_LIMIT_MAX
            console.print(f"[dim]{_truncated_note(effective)}[/dim]")
        if any(usage[name][0][1].nodes for name in shown if name in usage):
            console.print(f"[dim]{SLURM_ALLOCATED_IDLE_NOTE}[/dim]", highlight=False)
        return

    if not rows and not degraded:
        # Matching-but-suppressed rows are NOT a miss (the warnings above
        # carry their unavailability), and a degraded relevant source can
        # never establish a no-match either — warning-only in both cases.
        _print_empty_workloads_result(
            type,
            state,
            since,
            user,
            cluster,
            limit,
            bool(workloads.truncated),
            pre_filter_row_count=len(workloads.workloads),
        )
    return None


def _print_empty_workloads_result(
    type: Optional[str],
    state: Optional[str],
    since: Optional[str],
    user: Optional[str],
    cluster: Optional[str],
    limit: Optional[int],
    truncated: bool = False,
    pre_filter_row_count: int = 0,
) -> None:
    # Distinguish an honestly empty fleet from filters that matched
    # nothing: --type/--state/--since are server-side, so a filtered
    # result of zero rows is not evidence that the team has no workloads.
    filters_active = (
        type is not None
        or state is not None
        or since is not None
        or user is not None
        or cluster is not None
    )
    # The page was cut before any CLIENT predicate when the backend
    # flagged truncation OR the response actually filled the requested
    # limit — merely SUPPLYING a limit proves nothing (a short response
    # was not cut). Server-side filters (--type/--state/--since) apply
    # before the cap: their zero-row results are definitive.
    client_filters_active = user is not None or cluster is not None
    capped_window = None
    if truncated:
        capped_window = limit if limit is not None else WORKLOAD_LIMIT_MAX
    elif limit is not None and pre_filter_row_count >= limit:
        capped_window = limit
    if client_filters_active and capped_window is not None:
        # The page was cut server-side (explicit limit or a truncated
        # envelope) BEFORE any client predicate ran — a miss beyond the
        # fetched window cannot be proven absent.
        console.print(
            "No factory workloads match the given filters in the fetched "
            f"window ({capped_window} rows)."
        )
    elif filters_active:
        # A filtered view matched nothing in the fetched data — say so even
        # when a degraded-source warning also printed (both facts are
        # true; the warning already qualified the data).
        console.print("No factory workloads match the given filters.")
    else:
        # Genuinely nothing running or queued, with fresh evidence.
        console.print("No factory workloads found.")


# Coarse public node states from the frozen nodes contract; the labels are
# the only node vocabulary shown to users.
# v1.5.2: `draining` = a Slurm-claimed node carrying a drain flag
# (takes no new work; GPU counts still show what is ON it).
# `tainted` = the node carries a blocking taint (e.g. pending hardware
# validation) and is not schedulable.
# `no_partition` = an otherwise ready Slurm node listed in no partition, so
# no job can be scheduled on it.
NODE_STATES = ("ready", "cordoned", "tainted", "draining", "no_partition", "offline", "unknown")
UNDER_INSPECTION_LEGEND = "under inspection = pulled from scheduling by Prime"
NO_PARTITION_LEGEND = "no partition = in Slurm but in no partition, so no job can run on it"
# The backend only ever populates slurm claims in v1.5; per-node
# training/inference placement is NOT observed and must not be filterable
# until it exists.
NODE_ASSIGNEES = ("slurm",)


class _NodesState:
    """Per-cluster rendering facts for the nodes view.

    Freshness comes from the envelope-level `sources` list: the frozen
    nodes contract pairs one capacity entry with each cluster, in the same
    order as `clusters` — the cluster objects carry no sources of their own.
    """

    def __init__(self, cluster: FactoryNodesCluster, source: Optional[FactorySource]) -> None:
        # Fail closed: a missing capacity source entry is unknown evidence,
        # never silently fresh.
        sources = [source] if source is not None else []
        source_status = {s.kind: s.status for s in sources}
        self.capacity_ok = source_status.get("capacity") == "ok"
        degraded = [s for s in sources if s.status != "ok"]
        self.capacity_sources = [s for s in degraded if s.kind == "capacity"]
        self.remaining_degraded = [s for s in degraded if s.kind != "capacity"]


def _node_state_cell(node: FactoryNode) -> str:
    state_styles = {
        "ready": "green",
        "cordoned": "yellow",
        "tainted": "yellow",
        # Draining renders lowercase dim (user spec): the node takes no
        # new work but still holds its GPUs/jobs — a caution note, not
        # the red of a dead node.
        "draining": "dim",
        "no_partition": "yellow",
        "offline": "red",
        "unknown": "dim",
    }
    state = node.state or "unknown"
    # Customer-facing display: "cordoned" is infra-speak — the public phrase
    # is "under inspection", as in the web app. The contract enum value
    # never renders.
    display = "under inspection" if state == "cordoned" else state.replace("_", " ")
    if state in state_styles:
        style = state_styles[state]
        cell = f"[{style}]{rich_escape(display)}[/{style}]"
    else:
        cell = rich_escape(display)
    notes = [_taint_reason_label(node)] if state == "tainted" else []
    # A pending reboot is not a state: the node keeps taking work until the
    # drain starts, so it rides along with whatever state it is in.
    if node.power_cycle_requested_at:
        notes.append("reboot pending")
    notes = [note for note in notes if note]
    if notes:
        cell += f" [dim]({rich_escape(', '.join(notes))})[/dim]"
    return cell


def _taint_reason_label(node: FactoryNode) -> Optional[str]:
    """`validation=pending`, else the blocking taints themselves."""
    reason = node.taint_reason
    if reason is None:
        return None
    if reason.validation:
        return f"validation={reason.validation}"
    if not reason.taints:
        return None
    label = ", ".join(reason.taints[:2])
    if len(reason.taints) > 2:
        label += f", +{len(reason.taints) - 2} more"
    return label


def _partitions_cell(node: FactoryNode) -> str:
    if node.partitions is None:
        return "[dim]-[/dim]"
    if not node.partitions:
        return "[yellow]none[/yellow]"
    return rich_escape(", ".join(node.partitions))


def _validation_failure_lines(nodes: List[FactoryNode]) -> List[str]:
    """One line per node whose hardware validation failed or is pending with a message."""
    lines = []
    for node in nodes:
        reason = node.taint_reason
        if reason is not None and reason.validation == "pending" and reason.validation_message:
            lines.append(
                f"{rich_escape(node.name)}: validation pending"
                f" — {rich_escape(reason.validation_message)}"
            )
            continue
        if reason is None or not (reason.validation_failure or reason.validation == "failed"):
            continue
        line = f"{rich_escape(node.name)}: validation failed"
        if reason.validation_failure:
            line += f" — {rich_escape(reason.validation_failure)}"
        if reason.validation_failure_at:
            line += f" [dim]({rich_escape(reason.validation_failure_at)})[/dim]"
        lines.append(line)
    return lines


def _node_gpu_cell(node: FactoryNode) -> str:
    """Used/total GPUs; unobserved components stay `-`, never 0."""

    def _count(value: Optional[int]) -> str:
        return str(value) if value is not None else "[dim]-[/dim]"

    return f"{_count(node.gpus_used)}/{_count(node.gpus_total)}"


def _nodes_cluster_header(
    cluster: FactoryNodesCluster, index: int, multi: bool, freshness: Optional[str]
) -> str:
    parts: List[str] = [_cluster_label(cluster, index, multi)]
    parts.append(_styled_status(cluster.status))
    if freshness:
        parts.append(freshness)
    return " · ".join(parts)


def _render_nodes_table(nodes: List[FactoryNode]) -> Table:
    table = Table(show_header=True, header_style="bold", show_lines=False)
    table.add_column("NODE", style="cyan")
    table.add_column("STATE", style="white")
    table.add_column("HELD", justify="right")
    table.add_column("ASSIGNED TO")
    # Older servers never send partitions; the column appears once one does.
    show_partitions = any(n.partitions is not None for n in nodes)
    if show_partitions:
        table.add_column("PARTITIONS")

    for node in nodes:
        if node.assigned_to:
            assigned = rich_escape(node.assigned_to)
        else:
            # Null means placement is NOT observed in v1.5 — the node is
            # not proven unassigned, so never label it that way.
            assigned = "[dim]unknown[/dim]"
        row = [
            rich_escape(node.name),
            _node_state_cell(node),
            _node_gpu_cell(node),
            assigned,
        ]
        if show_partitions:
            row.append(_partitions_cell(node))
        table.add_row(*row)
    return table


def _filter_nodes(
    nodes: List[FactoryNode],
    state: Optional[str],
    assigned_to: Optional[str],
) -> List[FactoryNode]:
    """Client-side narrowing of node rows by state and assignee."""
    if state is not None:
        nodes = [n for n in nodes if (n.state or "unknown") == state]
    if assigned_to is not None:
        nodes = [n for n in nodes if n.assigned_to == assigned_to]
    return nodes


def _filter_raw_nodes(
    raw_nodes: List[Dict[str, Any]],
    state: Optional[str],
    assigned_to: Optional[str],
) -> List[Dict[str, Any]]:
    """Raw-payload mirror of `_filter_nodes` for exact `--json` filtering."""
    if state is not None:
        raw_nodes = [n for n in raw_nodes if (n.get("state") or "unknown") == state]
    if assigned_to is not None:
        raw_nodes = [n for n in raw_nodes if n.get("assigned_to") == assigned_to]
    return raw_nodes


@app.command(name="nodes", epilog=FACTORY_NODES_JSON_HELP)
def factory_nodes(
    team: Optional[str] = typer.Option(
        None,
        "--team",
        "-t",
        hidden=True,
        help="Team ID override (defaults to the selected account context)",
    ),
    cluster: Optional[str] = typer.Option(
        None, "--cluster", help="Show only this cluster, by display name or 1-based index"
    ),
    state: Optional[str] = typer.Option(
        None,
        "--state",
        help=(
            "Filter nodes by state: ready, cordoned, tainted, draining, no_partition, "
            "offline, or unknown"
        ),
    ),
    assigned_to: Optional[str] = typer.Option(
        None,
        "--assigned-to",
        help=(
            "Filter nodes by assignee: slurm (per-node training/inference "
            "placement is not observed yet)"
        ),
    ),
    json_output: bool = typer.Option(
        False, "--json", help="Print the API response as JSON (same as --output json)"
    ),
    output: str = typer.Option("table", "--output", "-o", help="Output format: table or json"),
) -> None:
    """Show the nodes of your team's factory clusters (sinfo-like)."""

    if json_output:
        output = "json"
    validate_output_format(output, console)

    # JSON mode keeps stdout strictly data: every diagnostic goes to stderr.
    err_console = get_console(stderr=True) if output == "json" else console

    if state is not None and state not in NODE_STATES:
        err_console.print(
            f"[red]Error:[/red] Invalid --state '{rich_escape(state)}'. "
            f"Choose one of: {', '.join(NODE_STATES)}."
        )
        raise typer.Exit(1)
    if assigned_to is not None and assigned_to not in NODE_ASSIGNEES:
        err_console.print(
            f"[red]Error:[/red] Invalid --assigned-to '{rich_escape(assigned_to)}'. "
            "Only slurm is observable; per-node training/inference "
            "placement is not observed yet."
        )
        raise typer.Exit(1)

    team_id = team or Config().team_id
    if not team_id:
        err_console.print(
            "No team selected in the current account context. "
            "`prime factory nodes` shows your team's factory nodes."
        )
        err_console.print(
            "[dim]Run `prime switch` to select a team, or pass --team <team_id>.[/dim]"
        )
        return

    try:
        api_client = APIClient()
        nodes_payload = FactoryClient(api_client).get_nodes(team_id)
    except APIError as e:
        # Escape upstream error text: raw brackets (e.g. pydantic
        # "[type=...]" metadata) would crash Rich markup rendering.
        err_console.print(f"[red]Error:[/red] {rich_escape(str(e))}")
        raise typer.Exit(1)

    clusters = nodes_payload.clusters
    selected: Optional[List[int]] = None
    if cluster is not None:
        selected = _select_cluster_indices(clusters, cluster, err_console)
        clusters = [clusters[i] for i in selected]

    if output == "json":
        payload = nodes_payload.raw_response
        raw_clusters = nodes_payload.raw_response.get("clusters", [])
        raw_sources = nodes_payload.raw_response.get("sources", [])
        if selected is not None:
            # Index-based selection matches table mode: with duplicate
            # display names, name-matching would return both clusters. The
            # envelope-level sources pair with clusters by order, so they
            # follow the same selection.
            raw_clusters = [raw_clusters[i] for i in selected]
            raw_sources = [raw_sources[i] for i in selected if i < len(raw_sources)]
        if state is not None or assigned_to is not None:
            raw_clusters = [
                {
                    **raw_cluster,
                    "nodes": _filter_raw_nodes(raw_cluster.get("nodes", []), state, assigned_to),
                }
                for raw_cluster in raw_clusters
            ]
        if selected is not None or state is not None or assigned_to is not None:
            # Filter the raw response objects, not re-serialized models, so
            # --json stays an exact passthrough of the API payload.
            payload = {
                **nodes_payload.raw_response,
                "clusters": raw_clusters,
                "sources": raw_sources,
            }
        output_data_as_json(payload, console)
        return

    if not clusters:
        console.print("No factory clusters allocated.")
        return

    # Envelope-level sources pair with clusters by order; a missing entry
    # fails closed inside _NodesState.
    paired_sources = [
        nodes_payload.sources[i] if i < len(nodes_payload.sources) else None
        for i in (selected if selected is not None else range(len(clusters)))
    ]
    states = [_NodesState(cluster, source) for cluster, source in zip(clusters, paired_sources)]
    multi = len(clusters) > 1

    console.print("[bold]CLUSTERS[/bold]")
    for index, (c, state_obj) in enumerate(zip(clusters, states), start=1):
        if index > 1:
            console.print()
        freshness = (
            _last_seen_phrase(state_obj.remaining_degraded)
            if state_obj.remaining_degraded
            else None
        )
        console.print(_nodes_cluster_header(c, index, multi, freshness))

        if not state_obj.capacity_ok:
            # The node inventory itself is degraded: say so instead of a
            # quiet empty or stale table.
            line = "node breakdown unavailable"
            if state_obj.capacity_sources:
                line += f" — {_last_seen_phrase(state_obj.capacity_sources)}"
            console.print(f"[yellow]{line}[/yellow]")
            continue

        rows = _filter_nodes(c.nodes, state, assigned_to)
        if rows:
            console.print(_render_nodes_table(rows))
            for line in _validation_failure_lines(rows):
                console.print(f"[yellow]{line}[/yellow]")
            if any(n.state == "cordoned" for n in rows):
                # Footnotes only under a table, and only when the term shows.
                console.print(f"[dim]{UNDER_INSPECTION_LEGEND}[/dim]")
            if any(n.state == "no_partition" for n in rows):
                console.print(f"[dim]{NO_PARTITION_LEGEND}[/dim]")
        elif state is not None or assigned_to is not None:
            # Distinguish an honestly node-less cluster from filters that
            # matched nothing.
            console.print("[dim]no nodes match the given filters[/dim]")
        else:
            console.print("[dim]no nodes reported[/dim]")


# The team's Slurm deployments live under the factory namespace: the
# dedicated top-level surface is superseded by this sub-app.
from .factory_slurm import app as slurm_app  # noqa: E402

app.add_typer(slurm_app, name="slurm", rich_help_panel="Model Factory")

from .factory_clusters import METRICS_JSON_HELP, cluster_metrics  # noqa: E402

app.command(name="metrics", no_args_is_help=True, epilog=METRICS_JSON_HELP)(cluster_metrics)

from .factory_node_reboot import REBOOT_JSON_HELP, node_reboot  # noqa: E402

app.command(name="reboot", no_args_is_help=True, epilog=REBOOT_JSON_HELP)(node_reboot)

# Researcher kubeconfig setup for the team's Kubernetes reservations.
from .factory_k8s import app as k8s_app  # noqa: E402

app.add_typer(k8s_app, name="k8s", rich_help_panel="Model Factory")
app.add_typer(k8s_app, name="kubernetes", rich_help_panel="Model Factory", hidden=True)
