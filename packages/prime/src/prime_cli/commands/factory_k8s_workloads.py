"""Kubernetes reservations and visible jobs for the live workloads table."""

import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import yaml

from ..api.factory import FactoryNode
from ..api.factory_k8s import FactoryK8sClient
from ..client import APIError
from . import factory_k8s


@dataclass
class K8sJob:
    name: str
    uid: str
    created: datetime | None = None
    phases: set[str] = field(default_factory=set)
    nodes: set[str] = field(default_factory=set)
    gpu: bool = False
    submitters: set[str] = field(default_factory=set)
    namespace: str = ""
    namespace_user: str | None = None

    @property
    def submitter(self) -> str | None:
        # A label is a display hint. Never guess between conflicting replicas.
        return next(iter(self.submitters)) if len(self.submitters) == 1 else None


@dataclass
class K8sPool:
    name: str
    allocated: int = 0
    idle: int = 0
    unknown: int = 0
    # None means no visibility, [] means a successful, empty pod listing.
    jobs: list[K8sJob] | None = None
    limited: bool = False

    @property
    def total(self) -> int:
        return self.allocated + self.idle + self.unknown


def reservation_pools(nodes: list[FactoryNode], *, fresh: bool) -> dict[str, K8sPool]:
    """Only split nodes that the factory view counted as unavailable outside Slurm."""
    pools: dict[str, K8sPool] = {}
    for node in nodes:
        if node.assigned_to == "slurm" or node.state != "tainted" or not node.taint_reason:
            continue
        reason = node.taint_reason
        names = [t.split("=", 1)[1] for t in reason.taints if t.startswith("prime.ai/pool=")]
        if len(names) != 1 or not names[0]:
            continue
        name = names[0]
        pool = pools.setdefault(name, K8sPool(name))
        if (
            not fresh
            or len(reason.taints) != 1
            or reason.validation
            or node.power_cycle_requested_at
            or not node.gpus_total
            or node.gpus_used is None
        ):
            pool.unknown += 1
        elif node.gpus_used:
            pool.allocated += 1
        else:
            pool.idle += 1
    return pools


def group_pods(pods: list[dict[str, Any]]) -> list[K8sJob]:
    """Group replicas by run or controller. CPU sidecars never inflate node counts."""
    groups: dict[tuple[str, str], K8sJob] = {}
    for pod in pods:
        meta, spec = pod["metadata"], pod["spec"]
        phase = pod["status"].get("phase", "Unknown")
        if phase in ("Succeeded", "Failed"):
            continue
        labels = meta.get("labels", {})
        owner = next((o for o in meta.get("ownerReferences", []) if o.get("controller")), meta)
        name, uid = owner["name"], owner["uid"]
        for key in ("primeintellect.ai/primerun", "jobset.sigs.k8s.io/jobset-name"):
            uid_key = key.removesuffix("-name") + "-uid"
            if labels.get(key) and labels.get(uid_key):
                name, uid = labels[key], labels[uid_key]
                break
        namespace = meta["namespace"]
        job = groups.setdefault((namespace, uid), K8sJob(name, uid, namespace=namespace))
        submitter = labels.get(factory_k8s.SUBMITTER_LABEL)
        if factory_k8s.valid_submitter(submitter):
            job.submitters.add(submitter)
        created = datetime.fromisoformat(meta["creationTimestamp"])
        if created.tzinfo is None:
            raise ValueError("Missing pod creation time zone")
        if job.created is None or created < job.created:
            job.created = created
        job.phases.add(phase.lower())
        if any(
            int(container.get("resources", {}).get(kind, {}).get("nvidia.com/gpu", 0)) > 0
            for container in spec["containers"] + spec.get("initContainers", [])
            for kind in ("requests", "limits")
        ):
            job.gpu = True
            if spec.get("nodeName"):
                job.nodes.add(spec["nodeName"])
    return sorted(groups.values(), key=lambda job: (job.name, job.namespace))


_SYSTEM_NAMESPACES = {
    "kube-system",
    "kube-public",
    "kube-node-lease",
    "jobset-system",
    "prime-factory-operator",
}


def _active(grant: dict[str, Any]) -> bool:
    # Older responses only include the revocation timestamp.
    return not grant.get("revokedAt") and grant.get("status") in (None, "ACTIVE")


def _read_pods(command: list[str], namespace: str | None) -> list[dict[str, Any]] | None:
    scope = "--all-namespaces" if namespace is None else f"--namespace={namespace}"
    try:
        result = subprocess.run(
            [
                *command,
                "--request-timeout=4s",
                "get",
                "pods",
                scope,
                "--field-selector=status.phase!=Succeeded,status.phase!=Failed",
                "-o",
                "json",
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=True,
            timeout=6,
        )
        pods = json.loads(result.stdout)["items"]
        # Keep scope even if a proxy returns a broader response than requested.
        visible = []
        for pod in pods:
            ns = pod["metadata"].get("namespace", namespace)
            if ns and ns not in _SYSTEM_NAMESPACES and namespace in (None, ns):
                pod["metadata"]["namespace"] = ns
                visible.append(pod)
        return visible
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError, AttributeError):
        # Never forward plugin errors or pod payloads.
        return None


def visible_pods(
    cluster: str, pool: str, namespace: str, server: str, reservation: dict[str, Any] | None
) -> tuple[list[dict[str, Any]] | None, bool]:
    """Return application pods and whether the reservation view is incomplete."""
    command = factory_k8s.kubectl_context(cluster, pool, server)
    if not reservation:
        return _read_pods(command, namespace), True
    if reservation["pool"].get("devPrimeFactoryOperator") is True:
        # Only a reservation's dedicated virtual cluster is safe to query across
        # all namespaces. An empty successful listing needs no retry.
        pods = _read_pods(command, None)
        if pods is not None:
            return pods, False
        return _read_pods(command, namespace), True

    # A standard reservation shares its host cluster with other pools. Query
    # only this reservation's active namespaces, each under the caller's RBAC.
    namespaces = {namespace}
    for grant in reservation.get("grants") or []:
        ns = grant.get("namespace")
        if isinstance(ns, str) and ns and _active(grant):
            namespaces.add(ns)
    if len(namespaces) == 1:
        return _read_pods(command, namespace), False
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(lambda ns: _read_pods(command, ns), sorted(namespaces)))
    accessible = [result for result in results if result is not None]
    if not accessible:
        return None, True
    return [pod for result in accessible for pod in result], len(accessible) < len(results)


def _load_jobs(
    cluster: str, grant: dict[str, Any], pool: K8sPool, rows: list[dict[str, Any]], cluster_id: str
) -> None:
    matches = [
        row
        for row in rows
        if cluster_id
        and (row.get("pool") or {}).get("primeClusterId") == cluster_id
        and row["pool"].get("name") == pool.name
    ]
    reservation = matches[0] if len(matches) == 1 else None
    try:
        pods, pool.limited = visible_pods(
            cluster, pool.name, grant["namespace"], grant["server"], reservation
        )
        if pods is None:
            return
        jobs = group_pods(pods)
        if reservation:
            for job in jobs:
                job.namespace_user = _namespace_user(
                    [reservation], cluster_id, pool.name, job.namespace
                )
        pool.jobs = jobs
    except (OSError, yaml.YAMLError, ValueError, KeyError, TypeError, AttributeError):
        return


def _namespace_user(
    rows: list[dict[str, Any]], cluster_id: str, pool_name: str, namespace: str
) -> str | None:
    """Grant names are scoped by cluster, pool and namespace, never by pool creator."""
    if namespace == "default":
        return None
    matches = [
        grant
        for row in rows
        if isinstance(row, dict)
        and (row.get("pool") or {}).get("primeClusterId") == cluster_id
        and row["pool"].get("name") == pool_name
        and not row["pool"].get("devPrimeFactoryOperator")
        for grant in row.get("grants") or []
        if isinstance(grant, dict) and grant.get("namespace") == namespace and _active(grant)
    ]
    if len(matches) != 1:
        return None
    grant = matches[0]
    name = grant.get("userName")
    if not isinstance(name, str) or "@" in name or not name.isprintable():
        return None
    name = name.strip()
    return name if name and name != grant.get("userId") else None


def load_jobs(
    client: FactoryK8sClient,
    team_id: str,
    pools: dict[str, dict[str, K8sPool]],
    cluster_ids: dict[str, str],
) -> None:
    """Read only the current team's grants on clusters selected for this view."""
    if not pools or not factory_k8s.KUBECONFIG_DIR.is_dir():
        return
    try:
        access = client.login_access()
    except (APIError, AttributeError):
        return
    try:
        rows = client.list_reservations(team_id) if cluster_ids else []
    except (APIError, AttributeError, TypeError):
        # Namespace access can work without team membership visibility.
        rows = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        for entry in access:
            if not isinstance(entry, dict):
                continue
            cluster = entry.get("cluster")
            if not isinstance(cluster, str) or not re.fullmatch(r"[\w.-]+", cluster):
                continue
            label = entry.get("displayName") or cluster
            if not isinstance(label, str) or label not in pools:
                continue
            selected = pools[label]
            for grant in entry.get("reservations") or []:
                if not isinstance(grant, dict) or grant.get("teamId") != team_id:
                    continue
                name = grant.get("pool")
                if not isinstance(name, str):
                    continue
                pool = selected.get(name)
                namespace = grant.get("namespace")
                server = grant.get("server")
                if pool and namespace and server and grant.get("proxyReady"):
                    executor.submit(
                        _load_jobs, cluster, grant, pool, rows, cluster_ids.get(label, "")
                    )
