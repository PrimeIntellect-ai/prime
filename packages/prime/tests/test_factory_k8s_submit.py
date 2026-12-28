"""Client-side Kubernetes submitter labels. No test talks to a cluster."""

import json
from types import SimpleNamespace

import pytest
from prime_cli.commands import factory_k8s_submit as submit
from prime_cli.commands.factory_k8s import SUBMITTER_LABEL
from prime_cli.main import app
from typer.testing import CliRunner


@pytest.mark.parametrize("kind", ["Job", "PrimeRun", "Pod", "JobSet", "Deployment"])
def test_label_templates(kind):
    first, second = {}, {}
    manifest = {"kind": kind, "metadata": {"labels": {"keep": "yes", SUBMITTER_LABEL: "old"}}}
    if kind == "JobSet":
        manifest["spec"] = {
            "replicatedJobs": [{"template": {"spec": {"template": t}}} for t in [first, second]]
        }
    elif kind in ("Job", "Deployment"):
        manifest["spec"] = {"template": first}
    submit._label_workload(manifest, "fern", "orchard")
    assert manifest["metadata"]["labels"] == {"keep": "yes", SUBMITTER_LABEL: "fern"}
    if kind in ("Job", "Deployment", "JobSet"):
        assert first["metadata"]["labels"][SUBMITTER_LABEL] == "fern"
    if kind == "JobSet":
        assert second["metadata"]["labels"][SUBMITTER_LABEL] == "fern"


def test_submit_uses_authenticated_slug_and_selected_grant(monkeypatch):
    identity = {"slug": "fern", "email": "private@example.com"}
    grant = {
        "pool": "orchard",
        "teamId": "team",
        "namespace": "default",
        "server": "https://proxy.example",
        "proxyReady": True,
    }
    monkeypatch.setattr(submit, "Config", lambda: SimpleNamespace(team_id="team"))
    monkeypatch.setattr(
        submit, "APIClient", lambda: SimpleNamespace(get=lambda endpoint: {"data": identity})
    )
    monkeypatch.setattr(
        submit.FactoryK8sClient,
        "login_access",
        lambda self: [{"cluster": "forest", "reservations": [grant]}],
    )
    monkeypatch.setattr(submit, "kubectl_command", lambda *args: ["kubectl", *args])
    calls = []
    monkeypatch.setattr(submit.subprocess, "run", lambda cmd, **kw: calls.append((cmd, kw)))

    def invoke(manifest):
        return CliRunner().invoke(
            app,
            ["factory", "k8s", "submit", "forest", "--pool", "orchard", "-f", "-", "--dry-run"],
            env={"PRIME_API_KEY": "dummy", "PRIME_DISABLE_VERSION_CHECK": "1"},
            input=manifest,
        )

    result = invoke("kind: PrimeRun\nmetadata: {name: cedar}\n")
    assert result.exit_code == 0, result.output
    command, options = calls[0]
    assert command[1:4] == ["forest", "orchard", "default"]
    assert command[-4:] == ["create", "-f", "-", "--dry-run=client"]
    assert json.loads(options["input"])["metadata"]["labels"][SUBMITTER_LABEL] == "fern"
    assert "private@example.com" not in options["input"]
    assert invoke("kind: Pod\nmetadata: {namespace: elsewhere}").exit_code != 0
    assert invoke("kind: Secret").exit_code != 0
    identity["slug"] = "private@example.com"
    assert invoke("kind: Pod").exit_code != 0
    identity["slug"] = "fern"
    grant["teamId"] = "different"
    assert invoke("kind: Pod").exit_code != 0
    assert len(calls) == 1
