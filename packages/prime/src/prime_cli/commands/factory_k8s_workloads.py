"""Kubernetes reservations and namespace-scoped jobs for the live workloads table."""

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
    namespace_user: str | None = None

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
    groups: dict[str, K8sJob] = {}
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
        job = groups.setdefault(uid, K8sJob(name, uid))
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
    return sorted(groups.values(), key=lambda job: job.name)


def _load_jobs(cluster: str, namespace: str, server: str, pool: K8sPool) -> None:
    # Never fall back to kubectl's current cluster or all namespaces.
    try:
        result = subprocess.run(
            [
                *factory_k8s.kubectl_command(cluster, pool.name, namespace, server),
                "--request-timeout=4s",
                "get",
                "pods",
                "--field-selector=status.phase!=Succeeded,status.phase!=Failed",
                "-o",
                "json",
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=True,
            timeout=6,
        )
        pool.jobs = group_pods(json.loads(result.stdout)["items"])
    except (
        OSError,
        subprocess.SubprocessError,
        yaml.YAMLError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
    ):
        # Keep the capacity row. Never forward plugin errors or pod payloads.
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
        if isinstance(grant, dict)
        and grant.get("namespace") == namespace
        and grant.get("status") == "ACTIVE"
        and not grant.get("revokedAt")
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
    personal = []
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
                    executor.submit(_load_jobs, cluster, namespace, server, pool)
                    if namespace != "default" and label in cluster_ids:
                        personal.append((pool, cluster_ids[label], namespace))
    if any(pool.jobs for pool, _, _ in personal):
        try:
            rows = client.list_reservations(team_id)
            for pool, cluster_id, namespace in personal:
                pool.namespace_user = _namespace_user(rows, cluster_id, pool.name, namespace)
        except (APIError, AttributeError, TypeError):
            # Memberships may be hidden even when the caller can list pods.
            return
