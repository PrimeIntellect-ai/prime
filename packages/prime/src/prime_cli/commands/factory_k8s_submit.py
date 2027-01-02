"""Create a new workload with a display-only submitter label."""

import json
import subprocess
from typing import Any

import typer
import yaml

from ..api.factory_k8s import FactoryK8sClient
from ..client import APIClient, APIError
from ..core import Config
from .factory_k8s import SUBMITTER_LABEL, app, console, kubectl_command, valid_submitter


def _label_workload(manifest: dict[str, Any], slug: str, namespace: str) -> None:
    """Stamp the pod template as well as the object. PrimeRun propagates its labels."""
    kind = manifest["kind"]
    targets = [manifest]
    if kind in ("Job", "Deployment", "StatefulSet", "DaemonSet"):
        targets.append(manifest["spec"]["template"])
    elif kind == "JobSet":
        targets.extend(
            job["template"]["spec"]["template"] for job in manifest["spec"]["replicatedJobs"]
        )
    elif kind not in ("Pod", "PrimeRun"):
        raise ValueError("Unsupported workload")
    if (manifest.get("metadata") or {}).get("namespace", namespace) != namespace:
        raise ValueError("Wrong namespace")
    for target in targets:
        target.setdefault("metadata", {}).setdefault("labels", {})[SUBMITTER_LABEL] = slug


@app.command("submit")
def submit(
    cluster: str = typer.Argument(..., help="Cluster name from 'prime factory k8s list'"),
    pool: str = typer.Option(..., "--pool", help="Reservation name"),
    file: typer.FileText = typer.Option(..., "--file", "-f", help="One manifest or - for stdin"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Use kubectl client-side dry run"),
) -> None:
    """Create a workload with your Prime username in the submitted-by label.

    Supports Pod, PrimeRun, Job, JobSet, Deployment, StatefulSet and DaemonSet.
    This label is visible to other readers of the workload and is not an identity check.
    """
    client = APIClient()
    team_id = Config().team_id
    try:
        matches = [
            grant
            for entry in FactoryK8sClient(client).login_access()
            if entry.get("cluster") == cluster
            for grant in entry.get("reservations") or []
            if grant.get("pool") == pool and team_id and grant.get("teamId") == team_id
        ]
        if len(matches) != 1 or not matches[0].get("proxyReady"):
            console.print(
                "Select a ready reservation in your current team with 'prime factory k8s list'."
            )
            raise typer.Exit(1)
        grant = matches[0]
        namespace = grant["namespace"]
        command = kubectl_command(cluster, pool, namespace, grant["server"])
        slug = (client.get("/user/whoami").get("data") or {}).get("slug")
    except (APIError, OSError, ValueError, KeyError, TypeError, AttributeError, yaml.YAMLError):
        console.print(
            "Could not verify your account and reservation. Check 'prime factory k8s login'."
        )
        raise typer.Exit(1) from None
    if not slug or not valid_submitter(slug):
        console.print("Set a Prime username compatible with Kubernetes labels before submitting.")
        raise typer.Exit(1)
    try:
        manifest = yaml.safe_load(file)
        _label_workload(manifest, slug, namespace)
        payload = json.dumps(manifest)
    except (yaml.YAMLError, OSError, KeyError, ValueError, TypeError, AttributeError):
        console.print("Expected one supported workload manifest for the selected namespace.")
        raise typer.Exit(1) from None

    command.extend(["create", "-f", "-"])
    if dry_run:
        command.append("--dry-run=client")
    try:
        subprocess.run(command, input=payload, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        console.print("kubectl create failed. Check kubectl and the selected reservation.")
        raise typer.Exit(1) from None
