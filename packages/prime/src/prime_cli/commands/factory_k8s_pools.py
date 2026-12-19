"""`prime factory k8s reserve|reservations|scale|release|members` — team
self-service Kubernetes reservations on dedicated clusters.

A team admin reserves nodes into a named pool, grants teammates access, scales
it and releases it; members then `prime factory k8s login` to it. Every input
can be passed as a flag. Run in a terminal, `reserve` and `scale` prompt for
whatever is missing; anywhere else (scripts, CI, `-o json`) a missing input is
an error naming the flag.

The platform is the authority on every check (team admin, self-service, node
eligibility); the pickers only offer what it reports as available.
"""

import re
import shlex
import sys
import time
from typing import Any, Dict, List, Optional

import typer
from rich.markup import escape
from rich.table import Table

from ..api.factory import FactoryClient
from ..api.factory_k8s import FactoryK8sClient
from ..client import APIClient, APIError
from ..core import Config
from ..core.client import MethodNotAllowedError, UnauthorizedError, is_http_status
from ..utils import (
    PlainTyper,
    confirm_or_skip,
    get_console,
    output_data_as_json,
    prompt_validated,
    select_item_interactive,
    select_many_interactive,
    validate_output_format,
)
from .factory_k8s import app
from .factory_k8s import login as k8s_login
from .teams import fetch_team_members

console = get_console()

members_app = PlainTyper(help="Manage who can use a reservation", no_args_is_help=True)
app.add_typer(members_app, name="members")

# Hidden like `prime factory slurm`'s: the team comes from the selected
# account context; --team is the override.
TEAM_OPTION = typer.Option(None, "--team", "-t", hidden=True)
CLUSTER_OPTION = typer.Option(
    None, "--cluster", "-c", help="Cluster name or id (from `prime factory status`)"
)
OUTPUT_OPTION = typer.Option("table", "--output", "-o", help="Output format: table or json")
YES_OPTION = typer.Option(False, "--yes", "-y", help="Skip the confirmation prompt")

# Mirrors of the platform's bounds (node_pools/schemas.py); it re-checks them.
POOL_NAME_MAX = 22
_POOL_NAME_RE = re.compile(r"[a-z0-9]([-a-z0-9]*[a-z0-9])?")
MAX_POOL_NODES = 256
MAX_POOL_MEMBERS = 50

WAIT_TIMEOUT_S = 600
WAIT_POLL_S = 5

ERROR_HINTS = {
    403: (
        "Changing reservations needs team admin rights on the cluster's team, "
        "and self-service enabled on the cluster."
    ),
    409: (
        "The reservation changed, or another operation on it is still running. "
        "Check `prime factory k8s reservations` and try again."
    ),
    503: "The cluster or the team's tailnet couldn't be reached. Try again shortly.",
}
SCOPE_HINT = (
    "Reservations need an API key with the clusters scope: read to list them, "
    "read and write to change them."
)
UNSUPPORTED_HINT = (
    "This platform can't list {what} yet, so it can't be picked interactively. Pass {flag} instead."
)


def _client() -> FactoryK8sClient:
    return FactoryK8sClient(APIClient())


def _err_console(output: str):
    # JSON mode keeps stdout strictly data: everything else goes to stderr.
    return get_console(stderr=True) if output == "json" else console


def _interactive(output: str) -> bool:
    return output != "json" and sys.stdin.isatty()


def _fail(err_console, message: str, hint: Optional[str] = None) -> typer.Exit:
    """Print the error; the caller raises the returned exit."""
    err_console.print(f"[red]Error:[/red] {escape(message)}")
    if hint:
        err_console.print(f"[dim]{escape(hint)}[/dim]")
    return typer.Exit(1)


def _api_fail(err_console, error: APIError) -> typer.Exit:
    if isinstance(error, UnauthorizedError):
        return _fail(err_console, str(error), SCOPE_HINT)
    hint = next((h for code, h in ERROR_HINTS.items() if is_http_status(error, code)), None)
    return _fail(err_console, str(error), hint)


def _route_missing(error: APIError) -> bool:
    """A platform without the discovery routes yet: candidate-nodes falls
    through to `/{pool_id}` (405) and tailscale-credentials is FastAPI's bare
    404, unlike the route's own "Cluster not found"."""
    return isinstance(error, MethodNotAllowedError) or (
        is_http_status(error, 404) and str(error).startswith("Not Found")
    )


def _resolve_team(team: Optional[str], err_console) -> str:
    team_id = team or Config().team_id
    if not team_id:
        raise _fail(
            err_console,
            "No team selected in the current account context.",
            "Run `prime switch` to select a team, or pass --team <team_id>.",
        )
    return team_id


def validate_pool_name(name: str) -> Optional[str]:
    """The platform's pool-name rule; the error text, or None when valid."""
    if not name:
        return "A pool name is required."
    if len(name) > POOL_NAME_MAX:
        return f"Pool names are at most {POOL_NAME_MAX} characters (got {len(name)})."
    if not _POOL_NAME_RE.fullmatch(name):
        return (
            "Pool names use lowercase letters, digits and '-', "
            "and start and end with a letter or digit."
        )
    return None


# ---------------------------------------------------------------------------
# Lookups
# ---------------------------------------------------------------------------


def _team_clusters(team_id: str, err_console) -> List[Any]:
    try:
        status = FactoryClient(APIClient()).get_status(team_id)
    except APIError as e:
        raise _api_fail(err_console, e)
    return [c for c in status.clusters if c.id]


def _cluster_label(cluster: Any) -> str:
    gpus = f"{cluster.total_gpus}× {cluster.gpu_type}" if cluster.total_gpus else ""
    return f"{cluster.display_name}  [dim]{escape(gpus)}[/dim]" if gpus else cluster.display_name


def _resolve_cluster(clusters: List[Any], value: str, err_console) -> Any:
    for cluster in clusters:
        if value == cluster.id or value.lower() == cluster.display_name.lower():
            return cluster
    names = ", ".join(c.display_name for c in clusters) or "none"
    raise _fail(err_console, f"No cluster '{value}' in this team.", f"Clusters: {names}")


def _cluster_names(team_id: str, err_console) -> Dict[str, str]:
    return {c.id: c.display_name for c in _team_clusters(team_id, err_console)}


def _candidates(client: FactoryK8sClient, cluster_id: str, err_console) -> Optional[Dict]:
    """The cluster's nodes and flags, or None on a platform without the route."""
    try:
        return client.candidate_nodes(cluster_id)
    except APIError as e:
        if _route_missing(e):
            return None
        raise _api_fail(err_console, e)


def _credentials(client: FactoryK8sClient, team_id: str, err_console) -> Optional[List[Dict]]:
    """The team's Tailscale credentials, or None on a platform without the route."""
    try:
        return client.tailscale_credentials(team_id)
    except APIError as e:
        if _route_missing(e):
            return None
        raise _api_fail(err_console, e)


def _my_user_id(err_console) -> Optional[str]:
    """The caller's user id: the one saved by `prime login`, or else asked of
    the platform."""
    user_id = Config().user_id
    if user_id:
        return user_id
    try:
        response = APIClient().get("/user/whoami")
    except APIError as e:
        raise _api_fail(err_console, e)
    data = response.get("data") if isinstance(response, dict) else None
    return data.get("id") if isinstance(data, dict) else None


def _team_members(team_id: str, err_console) -> List[Dict[str, Any]]:
    try:
        return fetch_team_members(APIClient(), team_id)
    except APIError as e:
        raise _api_fail(err_console, e)


def _member_label(member: Dict[str, Any], me: Optional[str] = None) -> str:
    name = member.get("userName") or member.get("userEmail") or member.get("userId")
    email = member.get("userEmail")
    label = escape(str(name))
    if email and email != name:
        label += f"  [dim]{escape(email)}[/dim]"
    if me and member.get("userId") == me:
        label += " [dim](you)[/dim]"
    return label


def _resolve_members(values: List[str], members: List[Dict], err_console) -> List[str]:
    """User ids for emails, user ids or exact names, in the order given."""
    ids: List[str] = []
    for value in values:
        lowered = value.lower()
        matches = [
            m
            for m in members
            if value == m.get("userId") or lowered == (m.get("userEmail") or "").lower()
        ] or [m for m in members if lowered == (m.get("userName") or "").lower()]
        if len(matches) > 1:
            emails = ", ".join(m.get("userEmail") or m["userId"] for m in matches)
            raise _fail(
                err_console,
                f"'{value}' matches several teammates: {emails}.",
                "Pass an email or user id instead.",
            )
        match = matches[0] if matches else None
        if match is None:
            raise _fail(
                err_console,
                f"'{value}' is not a member of this team.",
                "Pass a teammate's email or user id (`prime teams members` lists them).",
            )
        if match["userId"] not in ids:
            ids.append(match["userId"])
    return ids


def _find_reservation(
    rows: List[Dict], value: str, cluster: Optional[str], team_id: str, err_console
) -> Dict[str, Any]:
    """A team reservation by pool id or name; --cluster settles a name used
    on several clusters."""
    by_id = [r for r in rows if r["pool"].get("id") == value]
    if by_id:
        return by_id[0]
    matches = [r for r in rows if r["pool"].get("name") == value]
    if cluster and matches:
        names = _cluster_names(team_id, err_console)
        matches = [
            r
            for r in matches
            if cluster == r["pool"].get("primeClusterId")
            or cluster.lower() == names.get(r["pool"].get("primeClusterId"), "").lower()
        ]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise _fail(
            err_console,
            f"No reservation '{value}' in this team.",
            "`prime factory k8s reservations` lists them.",
        )
    raise _fail(
        err_console, f"'{value}' names reservations on several clusters.", "Pass --cluster."
    )


def _reservations(client: FactoryK8sClient, team_id: str, err_console) -> List[Dict]:
    try:
        return client.list_reservations(team_id)
    except APIError as e:
        raise _api_fail(err_console, e)


# ---------------------------------------------------------------------------
# Pickers
# ---------------------------------------------------------------------------


def _node_label(node: Dict[str, Any]) -> str:
    gpus = node.get("gpus")
    return f"{escape(node['name'])}  [dim]{gpus} GPUs[/dim]" if gpus else escape(node["name"])


def _print_unavailable(nodes: List[Dict[str, Any]], err_console, limit: int = 15) -> None:
    """Each unavailable node with why; past `limit`, a count per reason."""
    if not nodes:
        return
    err_console.print(f"\n[dim]{len(nodes)} node(s) can't be reserved now:[/dim]")
    if len(nodes) <= limit:
        for node in nodes:
            reason = node.get("unavailableReason") or "unavailable"
            err_console.print(f"[dim]  {escape(node['name'])}: {escape(reason)}[/dim]")
        return
    by_reason: Dict[str, List[str]] = {}
    for node in nodes:
        by_reason.setdefault(node.get("unavailableReason") or "unavailable", []).append(
            node["name"]
        )
    for reason, names in sorted(by_reason.items(), key=lambda item: -len(item[1])):
        example = names[0] if len(names) == 1 else f"{names[0]}, …"
        err_console.print(f"[dim]  {len(names):>4}  {escape(reason)} ({escape(example)})[/dim]")


def _pick(choice: Optional[Any], err_console) -> Any:
    if choice is None:
        err_console.print("Cancelled.")
        raise typer.Exit(0)
    return choice


def _check_cluster_flags(candidates: Optional[Dict], cluster: Any, err_console) -> None:
    if candidates is None:
        return
    if not candidates.get("supportsNodePools"):
        raise _fail(
            err_console,
            f"Kubernetes reservations aren't enabled on {cluster.display_name} right now.",
            "Either it hasn't reported in recently or reservations aren't set up on it. "
            "Contact support if this persists.",
        )
    if not candidates.get("selfServiceEnabled"):
        raise _fail(
            err_console,
            f"Self-service is turned off for {cluster.display_name}.",
            "Ask Prime Intellect support to enable it for your team's cluster.",
        )


def _check_requested_nodes(
    requested: List[str], candidates: Optional[Dict], held: List[str], err_console
) -> None:
    """Refuse nodes the platform already reports as unavailable, with why,
    before sending anything. Nodes the reservation holds are never judged."""
    if candidates is None:
        return
    known = {n["name"]: n for n in candidates.get("nodes") or []}
    problems = []
    for name in requested:
        if name in held:
            continue
        node = known.get(name)
        if node is None:
            problems.append(f"{name}: not a node of this cluster")
        elif not node.get("available"):
            problems.append(f"{name}: {node.get('unavailableReason') or 'unavailable'}")
    if problems:
        raise _fail(err_console, "Some nodes can't be reserved: " + "; ".join(problems))


def _print_outcomes(outcomes: List[Dict], members: Dict[str, Dict], err_console) -> int:
    """Print each member's grant outcome; returns how many failed."""
    failed = 0
    for outcome in outcomes:
        user_id = outcome.get("userId") or ""
        who = _member_label(members.get(user_id, {"userId": user_id}))
        status = outcome.get("status") or "?"
        if status == "failed":
            failed += 1
            detail = escape(outcome.get("error") or "failed")
            err_console.print(f"  [red]✗[/red] {who}: {detail}")
        else:
            err_console.print(f"  [green]✓[/green] {who}: {escape(status)}")
    return failed


# ---------------------------------------------------------------------------
# reserve
# ---------------------------------------------------------------------------


@app.command("reserve")
def reserve(
    pool_name: Optional[str] = typer.Argument(
        None, help=f"Name for the reservation (lowercase, digits, '-'; ≤{POOL_NAME_MAX} chars)"
    ),
    cluster: Optional[str] = CLUSTER_OPTION,
    nodes: Optional[List[str]] = typer.Option(
        None, "--node", "-n", help="A node to reserve (repeatable)"
    ),
    members: Optional[List[str]] = typer.Option(
        None, "--member", "-m", help="A teammate to grant access, by email or user id (repeatable)"
    ),
    credential: Optional[str] = typer.Option(
        None,
        "--tailscale-credential",
        help="The team's saved Tailscale credential, by name or id",
    ),
    dev_operator: bool = typer.Option(
        False,
        "--dev-operator",
        help="Run a vcluster-backed dev prime-factory-operator in the reservation",
    ),
    no_self: bool = typer.Option(
        False, "--no-self", help="Don't grant yourself access (flags only)"
    ),
    wait: bool = typer.Option(
        False, "--wait", "-w", help="Wait until you can log in to the reservation"
    ),
    team: Optional[str] = TEAM_OPTION,
    yes: bool = YES_OPTION,
    output: str = OUTPUT_OPTION,
) -> None:
    """Reserve nodes of your team's cluster into a Kubernetes pool.

    In a terminal, prompts for anything not passed as a flag. Needs team admin
    rights and an API key with clusters read and write.
    """
    validate_output_format(output, console)
    err = _err_console(output)
    interactive = _interactive(output)
    team_id = _resolve_team(team, err)
    client = _client()
    missing: List[str] = []

    clusters = _team_clusters(team_id, err)
    if not clusters:
        raise _fail(err, "Your team has no dedicated clusters.")
    if cluster:
        chosen_cluster = _resolve_cluster(clusters, cluster, err)
    elif len(clusters) == 1:
        chosen_cluster = clusters[0]
    elif interactive:
        picked = select_item_interactive(
            [{"cluster": c} for c in clusters],
            action="reserve nodes on",
            item_type="cluster",
            display_fn=lambda item: _cluster_label(item["cluster"]),
        )
        chosen_cluster = _pick(picked, err)["cluster"]
    else:
        chosen_cluster = None
        missing.append("--cluster")

    if pool_name is not None:
        problem = validate_pool_name(pool_name)
        if problem:
            raise _fail(err, problem)
    elif interactive:
        pool_name = _pick(prompt_validated("Reservation name", validate_pool_name), err)
    else:
        missing.append("POOL_NAME")

    candidates = None
    if chosen_cluster is not None:
        candidates = _candidates(client, chosen_cluster.id, err)
        _check_cluster_flags(candidates, chosen_cluster, err)

    # Reserving a name that already exists on the cluster resumes that
    # reservation (the retry after a partial failure): the platform keeps its
    # nodes, tailnet and dev operator setting and only adds missing members,
    # so they are sent as they are.
    existing_entry = None
    if chosen_cluster is not None and pool_name is not None:
        existing_entry = next(
            (
                r
                for r in _reservations(client, team_id, err)
                if r["pool"].get("name") == pool_name
                and r["pool"].get("primeClusterId") == chosen_cluster.id
            ),
            None,
        )
    existing = existing_entry["pool"] if existing_entry else None
    held: List[str] = list(existing_entry.get("nodeNames") or []) if existing_entry else []
    if existing is not None and existing.get("releaseRequestedAt"):
        raise _fail(
            err,
            f"'{existing['name']}' on this cluster is being released.",
            "Wait until it's gone (`prime factory k8s reservations`), or pick another name.",
        )
    if existing is not None:
        err.print(
            f"[yellow]'{escape(existing['name'])}' already exists on this cluster: "
            "resuming it.[/yellow] Its nodes, tailnet and dev operator setting stay as they are; "
            "members without access are added."
        )

    node_names: List[str] = list(dict.fromkeys(nodes or []))
    if existing is not None:
        if node_names and set(node_names) != set(held):
            err.print(
                "[dim]--node is ignored when resuming. "
                "Use `prime factory k8s scale` to change its nodes.[/dim]"
            )
        node_names = list(held)
    elif node_names:
        _check_requested_nodes(node_names, candidates, [], err)
    elif interactive and chosen_cluster is not None:
        if candidates is None:
            raise _fail(
                err, "No nodes given.", UNSUPPORTED_HINT.format(what="nodes", flag="--node")
            )
        all_nodes = candidates.get("nodes") or []
        available = [n for n in all_nodes if n.get("available")]
        _print_unavailable([n for n in all_nodes if not n.get("available")], err)
        if not available:
            raise _fail(err, f"No node of {chosen_cluster.display_name} can be reserved right now.")
        picked = select_many_interactive(
            available,
            item_type="node",
            display_fn=_node_label,
            min_count=1,
            max_count=MAX_POOL_NODES,
        )
        node_names = [n["name"] for n in _pick(picked, err)]
    elif not node_names:
        missing.append("--node")

    me = _my_user_id(err)
    member_picker = interactive and not members
    if me is None and not no_self and not member_picker:
        raise _fail(
            err,
            "Couldn't tell which user you are, so you can't be added as a member.",
            "Run `prime whoami`, or pass --no-self.",
        )
    team_members = _team_members(team_id, err)
    members_by_id = {m["userId"]: m for m in team_members if m.get("userId")}
    if members:
        member_ids = _resolve_members(members, team_members, err)
        if me and not no_self and me not in member_ids:
            member_ids.insert(0, me)
    elif interactive and team_members:
        preselected = [i for i, m in enumerate(team_members) if m.get("userId") == me]
        picked = select_many_interactive(
            team_members,
            item_type="member",
            display_fn=lambda m: _member_label(m, me),
            preselected=preselected,
            max_count=MAX_POOL_MEMBERS,
        )
        member_ids = [m["userId"] for m in _pick(picked, err)]
    else:
        member_ids = [me] if me and not no_self else []

    credentials = _credentials(client, team_id, err)
    credential_id: Optional[str] = None
    credential_name: Optional[str] = None
    existing_credential = existing.get("tailscaleCredentialId") if existing else None
    if existing_credential and not credential:
        credential_id = existing_credential
        credential_name = next(
            (c.get("name") for c in credentials or [] if c.get("id") == existing_credential),
            None,
        )
    elif credential:
        match = next(
            (c for c in credentials or [] if credential in (c.get("id"), c.get("name"))), None
        )
        if credentials is not None and match is None:
            names = ", ".join(c.get("name") or c.get("id") for c in credentials) or "none"
            raise _fail(
                err, f"No Tailscale credential '{credential}' in this team.", f"Saved: {names}"
            )
        credential_id = match["id"] if match else credential
        credential_name = match.get("name") if match else None
    elif credentials is None:
        if interactive:
            err.print(
                "[dim]This platform can't list Tailscale credentials yet. Copy the id from "
                "your team's settings on the dashboard.[/dim]"
            )
            credential_id = _pick(
                prompt_validated(
                    "Tailscale credential id", lambda v: None if v else "An id is required."
                ),
                err,
            )
        else:
            missing.append("--tailscale-credential")
    elif not credentials:
        raise _fail(
            err,
            "Your team has no saved Tailscale credentials.",
            "A reservation is reached through its proxy on your tailnet. Add a credential "
            "under your team's settings on the dashboard first.",
        )
    elif len(credentials) == 1:
        credential_id, credential_name = credentials[0]["id"], credentials[0].get("name")
    elif interactive:
        picked = select_item_interactive(
            credentials,
            action="use",
            item_type="Tailscale credential",
            display_fn=lambda c: escape(c.get("name") or c["id"]),
        )
        picked = _pick(picked, err)
        credential_id, credential_name = picked["id"], picked.get("name")
    else:
        missing.append("--tailscale-credential")

    supports_dev = bool(candidates and candidates.get("supportsDevPrimeFactoryOperator"))
    if existing is not None:
        dev_operator = dev_operator or bool(existing.get("devPrimeFactoryOperator"))
    elif dev_operator and candidates is not None and not supports_dev:
        raise _fail(err, "This cluster doesn't support the dev operator option.")
    if existing is None and not dev_operator and interactive and supports_dev:
        dev_operator = typer.confirm(
            "Run a vcluster-backed dev prime-factory-operator in it?", default=False
        )

    if missing or chosen_cluster is None or pool_name is None or credential_id is None:
        raise _fail(
            err,
            "Missing " + ", ".join(missing) + ".",
            "Pass them as flags, or run this in a terminal to be prompted.",
        )

    if not yes:
        err.print(
            f"\n[bold]Reserve '{escape(pool_name)}' on {escape(chosen_cluster.display_name)}[/bold]"
        )
        err.print(f"  Nodes:     {escape(', '.join(node_names))}")
        who = [_member_label(members_by_id.get(i, {"userId": i}), me) for i in member_ids]
        err.print(f"  Members:   {', '.join(who) if who else '[dim]none[/dim]'}")
        err.print(f"  Tailnet:   {escape(credential_name or credential_id)}")
        if dev_operator:
            err.print("  Dev operator: yes")
        err.print()
    if not confirm_or_skip("Reserve these nodes?", yes, default=True, err=output == "json"):
        err.print("Cancelled.")
        raise typer.Exit(0)

    try:
        response = client.reserve(
            prime_cluster_id=chosen_cluster.id,
            pool_name=pool_name,
            node_names=node_names,
            member_user_ids=member_ids,
            tailscale_credential_id=credential_id,
            dev_prime_factory_operator=dev_operator,
        )
    except APIError as e:
        raise _api_fail(err, e)

    failed = 0
    if output == "json":
        output_data_as_json(response, console)
        failed = sum(1 for o in response.get("memberOutcomes") or [] if o.get("status") == "failed")
    else:
        console.print(f"[green]Reserved '{escape(pool_name)}'.[/green]")
        failed = _print_outcomes(response.get("memberOutcomes") or [], members_by_id, err)
        if interactive:
            command = _reserve_command(
                team,
                pool_name,
                chosen_cluster,
                node_names,
                member_ids,
                members_by_id,
                credential_name or credential_id,
                dev_operator,
                me,
            )
            err.print(f"\n[dim]Run again without prompts:[/dim]\n  {escape(command)}")
    if failed:
        err.print(
            f"\n[yellow]{failed} member(s) were not granted.[/yellow] "
            "Run the same reserve again to retry them: it resumes this reservation."
        )

    outcomes = response.get("memberOutcomes") or []
    my_grant_failed = any(o.get("userId") == me and o.get("status") == "failed" for o in outcomes)
    if me not in member_ids:
        if output != "json":
            err.print(
                "\n[dim]You are not a member, so there is nothing for you to log in to.[/dim]"
            )
    elif my_grant_failed:
        if wait:
            err.print(
                "\n[dim]Your own access wasn't granted, so there's nothing to wait for.[/dim]"
            )
    elif wait:
        cluster_name = _wait_for_login(client, chosen_cluster.display_name, pool_name, err)
        _offer_login(cluster_name, pool_name, interactive, err)
    elif output != "json":
        err.print(
            "\nIt takes a minute or two to come up. Check with `prime factory k8s list`, "
            "or pass --wait next time."
        )
    if failed:
        raise typer.Exit(1)


def _reserve_command(
    team, pool_name, cluster, node_names, member_ids, members_by_id, credential, dev_operator, me
) -> str:
    parts = ["prime", "factory", "k8s", "reserve", pool_name, "--cluster", cluster.display_name]
    for name in node_names:
        parts += ["--node", name]
    for user_id in member_ids:
        if user_id == me:
            continue
        member = members_by_id.get(user_id, {})
        parts += ["--member", member.get("userEmail") or user_id]
    # Unknown `me`: the members were picked explicitly, so the rerun mustn't
    # try to add the caller (or refuse because it can't identify them).
    if not me or me not in member_ids:
        parts.append("--no-self")
    parts += ["--tailscale-credential", credential]
    if dev_operator:
        parts.append("--dev-operator")
    if team:
        parts += ["--team", team]
    return " ".join(shlex.quote(p) for p in parts)


def _wait_for_login(
    client: FactoryK8sClient, cluster_display: str, pool_name: str, err_console
) -> str:
    """Poll the caller's login access until the reservation has a server to
    log in to; returns the cluster name `login` takes."""
    err_console.print(f"\nWaiting for '{pool_name}' to come up...")
    deadline = time.monotonic() + WAIT_TIMEOUT_S
    last = None
    while True:
        try:
            entries = client.login_access()
        except APIError as e:
            err_console.print(f"[yellow]Status check failed:[/yellow] {escape(str(e))}")
            entries = []
        for entry in entries:
            if (entry.get("displayName") or entry.get("cluster")) != cluster_display:
                continue
            for reservation in entry.get("reservations") or []:
                if reservation.get("pool") != pool_name:
                    continue
                status = reservation.get("status") or "Unknown"
                if reservation.get("server"):
                    err_console.print(f"[green]✓[/green] '{pool_name}' is ready.")
                    return entry["cluster"]
                if status == "Failed":
                    raise _fail(
                        err_console,
                        f"'{pool_name}' failed to come up.",
                        reservation.get("unavailableReason"),
                    )
                if status != last:
                    reason = reservation.get("unavailableReason")
                    detail = f" ({reason})" if reason else ""
                    err_console.print(f"  {escape(status)}{escape(detail)}")
                    last = status
        if time.monotonic() >= deadline:
            raise _fail(
                err_console,
                f"'{pool_name}' wasn't ready after {WAIT_TIMEOUT_S // 60} minutes.",
                "It may still be coming up. Check with `prime factory k8s list`.",
            )
        time.sleep(WAIT_POLL_S)


def _offer_login(cluster_name: str, pool_name: str, interactive: bool, err_console) -> None:
    command = f"prime factory k8s login {cluster_name} --pool {pool_name}"
    if interactive and typer.confirm(f"Write a kubeconfig now ({command})?", default=True):
        k8s_login(cluster=cluster_name, pool=pool_name)
    else:
        err_console.print(f"Log in with: {escape(command)}")


# ---------------------------------------------------------------------------
# reservations / scale / release
# ---------------------------------------------------------------------------


def _pool_status(pool: Dict[str, Any]) -> str:
    if pool.get("releaseRequestedAt"):
        return "[dim]Releasing[/dim]"
    state = pool.get("proxyState")
    if state == "Ready":
        return "[green]Ready[/green]"
    return f"[yellow]{escape(state or 'Provisioning')}[/yellow]"


@app.command("reservations")
def list_reservations(
    team: Optional[str] = TEAM_OPTION,
    output: str = OUTPUT_OPTION,
) -> None:
    """List your team's Kubernetes reservations, with their nodes and members."""
    validate_output_format(output, console)
    err = _err_console(output)
    team_id = _resolve_team(team, err)
    rows = _reservations(_client(), team_id, err)
    if output == "json":
        output_data_as_json({"reservations": rows}, console)
        return
    if not rows:
        console.print(
            "Your team has no Kubernetes reservations. Create one with `prime factory k8s reserve`."
        )
        return
    names = _cluster_names(team_id, err)
    table = Table(title="Kubernetes reservations", show_lines=True)
    table.add_column("Reservation", style="cyan", overflow="fold")
    table.add_column("Cluster", overflow="fold")
    table.add_column("Status", no_wrap=True)
    table.add_column("Nodes", overflow="fold")
    table.add_column("Members", overflow="fold")
    for row in rows:
        pool = row.get("pool") or {}
        grants = [g for g in row.get("grants") or [] if not g.get("revokedAt")]
        table.add_row(
            escape(pool.get("name") or "?"),
            escape(names.get(pool.get("primeClusterId") or "", pool.get("primeClusterId") or "?")),
            _pool_status(pool),
            escape(", ".join(row.get("nodeNames") or [])),
            escape(
                ", ".join(g.get("userEmail") or g.get("userName") or g["userId"] for g in grants)
            ),
        )
    console.print(table)


@app.command("scale")
def scale(
    reservation: str = typer.Argument(..., help="Reservation name or id"),
    nodes: Optional[List[str]] = typer.Option(
        None, "--node", "-n", help="The full node set to keep (repeatable)"
    ),
    add: Optional[List[str]] = typer.Option(None, "--add-node", help="A node to add (repeatable)"),
    remove: Optional[List[str]] = typer.Option(
        None, "--remove-node", help="A node to remove (repeatable)"
    ),
    cluster: Optional[str] = CLUSTER_OPTION,
    team: Optional[str] = TEAM_OPTION,
    yes: bool = YES_OPTION,
    output: str = OUTPUT_OPTION,
) -> None:
    """Change which nodes a reservation holds.

    Removed nodes are drained: the reservation's pods on them are evicted. In a
    terminal with no node flags, shows a checklist of the current and free nodes.
    Needs team admin rights and an API key with clusters read and write.
    """
    validate_output_format(output, console)
    err = _err_console(output)
    team_id = _resolve_team(team, err)
    client = _client()
    entry = _find_reservation(
        _reservations(client, team_id, err), reservation, cluster, team_id, err
    )
    pool = entry["pool"]
    current = list(entry.get("nodeNames") or [])

    if nodes and (add or remove):
        raise _fail(err, "Pass either --node, or --add-node/--remove-node, not both.")
    candidates = None
    if nodes or add or remove:
        target = (
            list(dict.fromkeys(nodes))
            if nodes
            else [n for n in dict.fromkeys(current + list(add or [])) if n not in set(remove or [])]
        )
        candidates = _candidates(client, pool["primeClusterId"], err)
        _check_requested_nodes(target, candidates, current, err)
    elif _interactive(output):
        candidates = _candidates(client, pool["primeClusterId"], err)
        if candidates is None:
            raise _fail(
                err, "No nodes given.", UNSUPPORTED_HINT.format(what="nodes", flag="--node")
            )
        by_name = {n["name"]: n for n in candidates.get("nodes") or []}
        held = [by_name.get(name, {"name": name}) for name in current]
        free = [n for n in by_name.values() if n.get("available") and n["name"] not in current]
        choices = held + free
        picked = select_many_interactive(
            choices,
            item_type="node",
            display_fn=_node_label,
            preselected=list(range(len(held))),
            min_count=1,
            max_count=MAX_POOL_NODES,
        )
        target = [n["name"] for n in _pick(picked, err)]
    else:
        raise _fail(err, "No nodes given.", "Pass --node, --add-node or --remove-node.")

    if not target:
        raise _fail(
            err,
            "A reservation needs at least one node.",
            "Use `prime factory k8s release` to give it up.",
        )
    adding = [n for n in target if n not in current]
    removing = [n for n in current if n not in target]
    if not adding and not removing:
        err.print("No change: the reservation already holds exactly these nodes.")
        return

    if not yes:
        err.print(
            f"\n[bold]Scale '{escape(pool['name'])}': {len(current)} → {len(target)} nodes[/bold]"
        )
        if adding:
            err.print(f"  Add:    {escape(', '.join(adding))}")
        if removing:
            err.print(f"  Remove: {escape(', '.join(removing))}")
            err.print(
                "[yellow]  Pods of this reservation on removed nodes will be evicted.[/yellow]"
            )
        err.print()
    if not confirm_or_skip("Apply?", yes, default=not removing, err=output == "json"):
        err.print("Cancelled.")
        raise typer.Exit(0)

    try:
        updated = client.scale(pool["id"], target, pool.get("membershipVersion", 1))
    except APIError as e:
        raise _api_fail(err, e)
    if output == "json":
        output_data_as_json(updated, console)
    else:
        console.print(f"[green]'{escape(pool['name'])}' now holds {len(target)} node(s).[/green]")
        if removing:
            err.print("[dim]Removed nodes are released once their pods have drained.[/dim]")


@app.command("release")
def release(
    reservation: str = typer.Argument(..., help="Reservation name or id"),
    cluster: Optional[str] = CLUSTER_OPTION,
    team: Optional[str] = TEAM_OPTION,
    yes: bool = YES_OPTION,
    output: str = OUTPUT_OPTION,
) -> None:
    """Release a reservation: its nodes go back to the cluster, and every
    member's namespace is deleted with everything in it.

    Needs team admin rights and an API key with clusters read and write.
    """
    validate_output_format(output, console)
    err = _err_console(output)
    team_id = _resolve_team(team, err)
    client = _client()
    entry = _find_reservation(
        _reservations(client, team_id, err), reservation, cluster, team_id, err
    )
    pool = entry["pool"]
    if not yes:
        grants = [g for g in entry.get("grants") or [] if not g.get("revokedAt")]
        err.print(f"\n[bold]Release '{escape(pool['name'])}'[/bold]")
        err.print(f"  Nodes:      {len(entry.get('nodeNames') or [])}")
        err.print(f"  Namespaces: {len(grants)} (deleted, with everything running in them)")
        err.print()
    if not confirm_or_skip("Release it?", yes, err=output == "json"):
        err.print("Cancelled.")
        raise typer.Exit(0)
    try:
        response = client.release(pool["id"])
    except APIError as e:
        raise _api_fail(err, e)
    if output == "json":
        output_data_as_json(response, console)
    else:
        console.print(
            f"[green]Releasing '{escape(pool['name'])}'.[/green] "
            "It's gone once the cluster has torn it down."
        )


# ---------------------------------------------------------------------------
# members
# ---------------------------------------------------------------------------


@members_app.command("add")
def add_members(
    reservation: str = typer.Argument(..., help="Reservation name or id"),
    members: List[str] = typer.Argument(..., help="Teammates to grant, by email or user id"),
    cluster: Optional[str] = CLUSTER_OPTION,
    team: Optional[str] = TEAM_OPTION,
    output: str = OUTPUT_OPTION,
) -> None:
    """Grant teammates access to a reservation.

    Needs team admin rights and an API key with clusters read and write.
    """
    validate_output_format(output, console)
    err = _err_console(output)
    team_id = _resolve_team(team, err)
    client = _client()
    entry = _find_reservation(
        _reservations(client, team_id, err), reservation, cluster, team_id, err
    )
    team_members = _team_members(team_id, err)
    user_ids = _resolve_members(members, team_members, err)
    try:
        response = client.add_members(entry["pool"]["id"], user_ids)
    except APIError as e:
        raise _api_fail(err, e)
    outcomes = response.get("memberOutcomes") or []
    if output == "json":
        output_data_as_json(response, console)
        failed = sum(1 for o in outcomes if o.get("status") == "failed")
    else:
        failed = _print_outcomes(
            outcomes, {m["userId"]: m for m in team_members if m.get("userId")}, err
        )
    if failed:
        raise typer.Exit(1)


@members_app.command("remove")
def remove_member(
    reservation: str = typer.Argument(..., help="Reservation name or id"),
    member: str = typer.Argument(..., help="The member to remove, by email or user id"),
    cluster: Optional[str] = CLUSTER_OPTION,
    team: Optional[str] = TEAM_OPTION,
    yes: bool = YES_OPTION,
    output: str = OUTPUT_OPTION,
) -> None:
    """Revoke a member's access. Their namespace is deleted with everything in it.

    Needs team admin rights, unless it's your own access, and an API key with
    clusters read and write.
    """
    validate_output_format(output, console)
    err = _err_console(output)
    team_id = _resolve_team(team, err)
    client = _client()
    entry = _find_reservation(
        _reservations(client, team_id, err), reservation, cluster, team_id, err
    )
    lowered = member.lower()
    grant = next(
        (
            g
            for g in entry.get("grants") or []
            if not g.get("revokedAt")
            and (
                member in (g.get("userId"), g.get("id"))
                or lowered == (g.get("userEmail") or "").lower()
            )
        ),
        None,
    )
    if grant is None:
        raise _fail(err, f"'{member}' has no access to '{entry['pool']['name']}'.")
    who = grant.get("userEmail") or grant.get("userName") or grant["userId"]
    question = (
        f"Remove {who} from '{entry['pool']['name']}' "
        f"and delete namespace {grant.get('namespace')}?"
    )
    if not confirm_or_skip(
        question,
        yes,
        err=output == "json",
    ):
        err.print("Cancelled.")
        raise typer.Exit(0)
    try:
        response = client.remove_member(entry["pool"]["id"], grant["id"])
    except APIError as e:
        raise _api_fail(err, e)
    if output == "json":
        output_data_as_json(response, console)
    else:
        console.print(f"[green]Removed {escape(who)}.[/green]")
