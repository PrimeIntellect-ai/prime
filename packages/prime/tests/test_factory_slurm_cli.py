"""Tests for `prime factory slurm` (the deployment roster surface)."""

import json
from typing import Any, Dict, List, Optional

import pytest
from prime_cli.api.factory_slurm import (
    FactorySlurmAutoscaling,
    FactorySlurmAutoscalingEvent,
    FactorySlurmClient,
)
from prime_cli.client import APIError
from prime_cli.main import app
from prime_cli.utils.formatters import strip_ansi
from typer.testing import CliRunner

runner = CliRunner()

TEST_ENV = {
    "PRIME_API_KEY": "dummy",
    "PRIME_DISABLE_VERSION_CHECK": "1",
    "COLUMNS": "220",
    "TERM": "xterm",
}


def _cluster(cluster_id: str = "job-123", **overrides: Any) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "id": cluster_id,
        "primeClusterId": "pc-1",
        "displayName": "research-b300-slurm",
        "status": "RUNNING",
        "gpuType": "B300",
        "gpuCount": 48,
        "createdAt": "2026-10-08T10:00:00Z",
        "startedAt": "2026-10-08T10:05:00Z",
    }
    row.update(overrides)
    return row


def _member(username: str = "carol", **overrides: Any) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "username": username,
        "uid": 1001,
        "sshAuthorizedKeys": ["ssh-ed25519 AAAA key1 comment"],
        "sudo": False,
        "status": "ACTIVE",
        "linkedUserId": None,
        "linkedUserName": None,
        "linkedUserEmail": None,
    }
    row.update(overrides)
    return row


def _clusters_payload(rows: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    return {"data": rows if rows is not None else [_cluster()]}


def _members_payload(rows: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    return {"data": rows if rows is not None else [_member()]}


def _connection_payload(**overrides: Any) -> Dict[str, Any]:
    # snake_case on purpose: that is how the API spells this payload.
    row: Dict[str, Any] = {
        "connectable": True,
        "ssh_host": "203.0.113.10",
        "ssh_port": 22033,
        "ssh_command": "ssh -p 22033 username@203.0.113.10",
    }
    row.update(overrides)
    return row


def _autoscaling_event(**overrides: Any) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "id": "evt-1",
        "action": "scale_up",
        "reason": "pending_jobs",
        "summary": "Scaled out from 4 to 6 nodes (+2).",
        "fromNodes": 4,
        "toNodes": 6,
        "pendingJobs": 2,
        "pendingNodes": 2,
        "idleNodes": 0,
        "addedNodeCount": 2,
        "removedNodeCount": 0,
        "createdAt": "2026-12-17T03:38:00Z",
    }
    row.update(overrides)
    return row


def _autoscaling_payload(**overrides: Any) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "enabled": True,
        "minNodes": 1,
        "maxNodes": 8,
        "scaleUpStep": 4,
        "scaleDownStep": 2,
        "scaleDownIdleMinutes": 15,
        "scaleUpCooldownSeconds": 60,
        "scaleDownCooldownSeconds": 300,
        "clusterCapacityNodes": 16,
        "currentNodes": 6,
        "supported": True,
        "unsupportedReason": None,
        "status": "active",
        "lastEvaluatedAt": "2026-12-17T04:20:00Z",
        "lastDecision": "noop",
        "lastDecisionReason": "waiting_for_idle_duration",
        "lastDecisionSummary": ("2 nodes idle; waiting for 15m idle window before scaling in."),
        "lastPendingJobs": 0,
        "lastPendingNodes": 0,
        "lastUnfitJobs": 0,
        "lastIdleNodes": 2,
        "lastTargetNodes": 6,
        "lastScaleUpAt": "2026-12-17T03:38:00Z",
        "lastScaleDownAt": "2026-12-17T01:20:00Z",
        "events": [_autoscaling_event()],
    }
    row.update(overrides)
    return row


class _StubConfig:
    def __init__(self, team_id: Optional[str]) -> None:
        self._team_id = team_id

    @property
    def team_id(self) -> Optional[str]:
        return self._team_id


class _DummyAPIClient:
    def __init__(
        self,
        get_payload: Optional[Dict[str, Any]] = None,
        connection_payload: Optional[Dict[str, Any]] = None,
        connection_error: Optional[Exception] = None,
        get_error: Optional[Exception] = None,
        put_payload: Optional[Dict[str, Any]] = None,
        put_error: Optional[Exception] = None,
    ) -> None:
        self._get_payload = get_payload
        self._connection_payload = connection_payload
        self._connection_error = connection_error
        self._get_error = get_error
        self._put_payload = put_payload
        self._put_error = put_error
        self.calls: List[Dict[str, Any]] = []
        self.post_calls: List[Dict[str, Any]] = []
        self.put_calls: List[Dict[str, Any]] = []

    def get(self, endpoint, params=None, timeout=None):
        self.calls.append({"endpoint": endpoint, "params": params})
        # `/connection` is a separate route with its own payload shape.
        if endpoint.endswith("/connection"):
            if self._connection_error is not None:
                raise self._connection_error
            return self._connection_payload
        if self._get_error is not None:
            raise self._get_error
        return self._get_payload

    def post(self, endpoint, json=None):
        self.post_calls.append({"endpoint": endpoint, "json": json})
        body = dict(json or {})
        body.setdefault("uid", 1001)
        body.setdefault("sudo", False)
        body.setdefault("status", "ACTIVE")
        return body

    def request(self, method, endpoint, params=None, json=None, timeout=None):
        if method == "PUT":
            self.put_calls.append({"endpoint": endpoint, "json": json, "timeout": timeout})
            if self._put_error is not None:
                raise self._put_error
            if self._put_payload is not None:
                return self._put_payload
            merged = _autoscaling_payload()
            if isinstance(json, dict):
                merged.update(json)
                merged["status"] = "active" if merged["enabled"] else "disabled"
            return merged
        raise AssertionError(f"Unexpected request method: {method}")

    def delete(self, endpoint, params=None):
        self.calls.append({"endpoint": endpoint, "params": params})


def _install(
    monkeypatch: pytest.MonkeyPatch,
    get_payload: Optional[Dict[str, Any]] = None,
    team_id: Optional[str] = "team-123",
    connection_payload: Optional[Dict[str, Any]] = None,
    connection_error: Optional[Exception] = None,
    get_error: Optional[Exception] = None,
    put_payload: Optional[Dict[str, Any]] = None,
    put_error: Optional[Exception] = None,
) -> _DummyAPIClient:
    monkeypatch.delenv("PRIME_TEAM_ID", raising=False)
    dummy = _DummyAPIClient(
        get_payload=get_payload,
        connection_payload=connection_payload if connection_payload else _connection_payload(),
        connection_error=connection_error,
        get_error=get_error,
        put_payload=put_payload,
        put_error=put_error,
    )
    monkeypatch.setattr("prime_cli.commands.factory_slurm.APIClient", lambda: dummy)
    monkeypatch.setattr("prime_cli.commands.factory_slurm.Config", lambda: _StubConfig(team_id))
    monkeypatch.setattr("prime_cli.main.check_for_update", lambda: (False, None))
    return dummy


def test_slurm_list_table_and_json_passthrough(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = _clusters_payload()
    dummy = _install(monkeypatch, payload)

    result = runner.invoke(app, ["factory", "slurm", "list"], env=TEST_ENV)
    output = strip_ansi(result.output)
    assert result.exit_code == 0, result.output
    assert "research-b300-slurm" in output
    assert "RUNNING" in output and "B300" in output and "48" in output
    assert dummy.calls[0]["endpoint"] == "/slurm-clusters/team-123"

    json_result = runner.invoke(app, ["factory", "slurm", "list", "--json"], env=TEST_ENV)
    assert json.loads(json_result.stdout) == payload


def test_slurm_list_empty_and_no_team(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, {"data": []})
    result = runner.invoke(app, ["factory", "slurm", "list"], env=TEST_ENV)
    assert result.exit_code == 0, result.output
    assert "No Slurm deployments found." in strip_ansi(result.output)

    _install(monkeypatch, {"data": []}, team_id=None)
    hint = runner.invoke(app, ["factory", "slurm", "list"], env=TEST_ENV)
    assert hint.exit_code == 0, hint.output
    assert "prime switch" in strip_ansi(hint.output)


def test_slurm_get_detail_and_miss(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, _clusters_payload())

    result = runner.invoke(app, ["factory", "slurm", "get", "job-123"], env=TEST_ENV)
    output = strip_ansi(result.output)
    assert result.exit_code == 0, result.output
    assert "research-b300-slurm" in output
    assert "48" in output

    miss = runner.invoke(app, ["factory", "slurm", "get", "nope"], env=TEST_ENV)
    miss_output = strip_ansi(miss.output)
    assert miss.exit_code == 1, miss.output
    assert "No Slurm deployment matched 'nope'" in miss_output


def test_slurm_get_renders_ssh_coordinates(monkeypatch: pytest.MonkeyPatch) -> None:
    dummy = _install(monkeypatch, _clusters_payload())

    result = runner.invoke(app, ["factory", "slurm", "get", "job-123"], env=TEST_ENV)
    output = strip_ansi(result.output)
    assert result.exit_code == 0, result.output
    assert "SSH host: 203.0.113.10" in output
    assert "SSH port: 22033" in output
    # Rendered from the server's own ssh_command, never rebuilt here.
    assert "SSH: ssh -p 22033 username@203.0.113.10" in output
    # The team is a query parameter on this route, not a path segment.
    connection_call = dummy.calls[-1]
    assert connection_call["endpoint"] == "/slurm-clusters/job-123/connection"
    assert connection_call["params"] == {"team_id": "team-123"}


def test_slurm_get_json_merges_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    # The cluster row is echoed verbatim (including fields this CLI
    # version does not model) with the connection payload attached.
    row = _cluster(volumeBindings=[{"volumeId": "vol-1"}])
    _install(monkeypatch, _clusters_payload([row]))

    result = runner.invoke(app, ["factory", "slurm", "get", "job-123", "--json"], env=TEST_ENV)
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {**row, "connection": _connection_payload()}


def test_slurm_get_omits_port_when_the_api_omits_it(monkeypatch: pytest.MonkeyPatch) -> None:
    # A null ssh_port is the default port 22, not a missing value: the
    # CLI must render the server's command as-is rather than inventing
    # a -p flag the dashboard doesn't show.
    _install(
        monkeypatch,
        _clusters_payload(),
        connection_payload=_connection_payload(
            ssh_port=None, ssh_command="ssh username@203.0.113.10"
        ),
    )
    result = runner.invoke(app, ["factory", "slurm", "get", "job-123"], env=TEST_ENV)
    output = strip_ansi(result.output)
    assert result.exit_code == 0, result.output
    assert "SSH host: 203.0.113.10" in output
    assert "SSH port:" not in output
    assert "SSH: ssh username@203.0.113.10" in output
    assert "-p" not in output


def test_slurm_get_renders_command_override_without_coordinates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # An admin-set full-command override is opaque (jump hosts, custom
    # identity files) and arrives with no host or port to render.
    _install(
        monkeypatch,
        _clusters_payload(),
        connection_payload=_connection_payload(
            ssh_host=None,
            ssh_port=None,
            ssh_command="ssh -J bastion.example.com username@login.internal",
        ),
    )
    result = runner.invoke(app, ["factory", "slurm", "get", "job-123"], env=TEST_ENV)
    output = strip_ansi(result.output)
    assert result.exit_code == 0, result.output
    assert "SSH: ssh -J bastion.example.com username@login.internal" in output
    assert "SSH host:" not in output and "SSH port:" not in output


def test_slurm_get_never_invents_connect_info(monkeypatch: pytest.MonkeyPatch) -> None:
    # A deployment the API reports as not connectable has no usable
    # login target: the detail view renders what the API provides and
    # never fabricates a host or port.
    _install(
        monkeypatch,
        _clusters_payload([_cluster(status="PENDING")]),
        connection_payload=_connection_payload(
            connectable=False, ssh_host=None, ssh_port=None, ssh_command=None
        ),
    )
    result = runner.invoke(app, ["factory", "slurm", "get", "job-123"], env=TEST_ENV)
    output = strip_ansi(result.output)
    assert result.exit_code == 0, result.output
    assert "SSH: unavailable" in output
    assert "SSH host:" not in output and "SSH port:" not in output


def test_slurm_get_survives_connection_lookup_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    # The roster details are still worth printing when only the connect
    # lookup fails (older backend, missing scope).
    _install(
        monkeypatch,
        _clusters_payload(),
        connection_error=APIError("HTTP 404: Not Found"),
    )

    result = runner.invoke(app, ["factory", "slurm", "get", "job-123"], env=TEST_ENV)
    output = strip_ansi(result.output)
    assert result.exit_code == 0, result.output
    assert "research-b300-slurm" in output
    assert "Could not read SSH coordinates" in output
    # Not "unavailable": a failed lookup knows nothing either way, and
    # claiming the deployment isn't RUNNING would contradict the
    # RUNNING status printed two lines above.
    assert "SSH: unknown" in output
    assert "not RUNNING" not in output

    json_result = runner.invoke(app, ["factory", "slurm", "get", "job-123", "--json"], env=TEST_ENV)
    assert json_result.exit_code == 0, json_result.output
    assert json.loads(json_result.stdout)["connection"] is None


def test_slurm_members_table_and_json(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = _members_payload(
        [_member("carol"), _member("bob", uid=1002, sudo=True, sshAuthorizedKeys=[])]
    )
    dummy = _install(monkeypatch, payload)

    result = runner.invoke(app, ["factory", "slurm", "members", "job-123"], env=TEST_ENV)
    output = strip_ansi(result.output)
    assert result.exit_code == 0, result.output
    assert "carol" in output and "bob" in output
    assert "ssh-ed25519 AAAA" in output  # truncated key line still visible
    assert dummy.calls[0]["endpoint"] == "/slurm-clusters/team-123/job-123/members"

    json_result = runner.invoke(
        app, ["factory", "slurm", "members", "job-123", "--json"], env=TEST_ENV
    )
    assert json.loads(json_result.stdout) == payload


def test_slurm_add_member_body_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    dummy = _install(monkeypatch)

    result = runner.invoke(
        app,
        [
            "factory",
            "slurm",
            "add-member",
            "job-123",
            "dave",
            "--ssh-key",
            "ssh-ed25519 AAAA dave-key",
            "--link-user",
            "user-9",
        ],
        env=TEST_ENV,
    )
    output = strip_ansi(result.output)
    assert result.exit_code == 0, result.output
    assert "Successfully added dave" in output
    assert dummy.post_calls[0]["endpoint"] == "/slurm-clusters/team-123/job-123/members"
    body = dummy.post_calls[0]["json"]
    assert body["username"] == "dave"
    assert body["sshAuthorizedKeys"] == ["ssh-ed25519 AAAA dave-key"]
    assert body["linkedUserId"] == "user-9"


def test_slurm_remove_member_confirms_and_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    dummy = _install(monkeypatch)

    skipped = runner.invoke(
        app,
        ["factory", "slurm", "remove-member", "job-123", "carol"],
        env=TEST_ENV,
        input="n\n",
    )
    assert skipped.exit_code == 0, skipped.output
    assert "Cancelled" in strip_ansi(skipped.output)
    assert not dummy.calls

    result = runner.invoke(
        app,
        ["factory", "slurm", "remove-member", "job-123", "carol", "--yes"],
        env=TEST_ENV,
    )
    output = strip_ansi(result.output)
    assert result.exit_code == 0, result.output
    assert "Successfully removed carol" in output
    assert dummy.calls[0]["endpoint"] == "/slurm-clusters/team-123/job-123/members/carol"


def test_slurm_add_ssh_key_body_shape_and_success(monkeypatch: pytest.MonkeyPatch) -> None:
    class _PostClient:
        def __init__(self) -> None:
            self.post_calls: List[Dict[str, Any]] = []

        def post(self, endpoint, json=None):
            self.post_calls.append({"endpoint": endpoint, "json": json})
            # A real add-ssh-key response is the full updated member (every
            # key, including pre-existing ones) — never just the one posted.
            return _member(
                "dave",
                sudo=True,
                sshAuthorizedKeys=["ssh-ed25519 OLD old-key", "ssh-ed25519 NEW dave-devbox"],
            )

    dummy = _PostClient()
    monkeypatch.setattr("prime_cli.commands.factory_slurm.APIClient", lambda: dummy)
    monkeypatch.setattr("prime_cli.commands.factory_slurm.Config", lambda: _StubConfig("team-123"))
    monkeypatch.setattr("prime_cli.main.check_for_update", lambda: (False, None))

    result = runner.invoke(
        app,
        [
            "factory",
            "slurm",
            "add-ssh-key",
            "job-123",
            "dave",
            "--ssh-key",
            "ssh-ed25519 NEW dave-devbox",
        ],
        env=TEST_ENV,
    )
    output = strip_ansi(result.output)
    assert result.exit_code == 0, result.output
    assert "Successfully added a key to dave" in output
    assert (
        dummy.post_calls[0]["endpoint"] == "/slurm-clusters/team-123/job-123/members/dave/ssh-keys"
    )
    assert dummy.post_calls[0]["json"] == {"sshAuthorizedKey": "ssh-ed25519 NEW dave-devbox"}
    # Sudo and the pre-existing key survive — this command never touches
    # either (the bug it exists to avoid: a remove+recreate silently
    # resets sudo to no).
    assert "Sudo: yes" in output
    assert "ssh-ed25519 OLD old-key" in output


def test_slurm_add_ssh_key_malformed_response_is_clean_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _BadPostClient:
        def post(self, endpoint, json=None):
            return {"unexpected": "shape"}

    monkeypatch.setattr("prime_cli.commands.factory_slurm.APIClient", lambda: _BadPostClient())
    monkeypatch.setattr("prime_cli.commands.factory_slurm.Config", lambda: _StubConfig("team-123"))
    monkeypatch.setattr("prime_cli.main.check_for_update", lambda: (False, None))

    result = runner.invoke(
        app,
        ["factory", "slurm", "add-ssh-key", "job-123", "dave", "--ssh-key", "key"],
        env=TEST_ENV,
    )
    output = strip_ansi(result.output)
    assert result.exit_code == 1, result.output
    assert "Error" in output
    assert "ValidationError" not in result.output


def test_slurm_remove_ssh_key_confirms_and_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    dummy = _install(monkeypatch)

    skipped = runner.invoke(
        app,
        ["factory", "slurm", "remove-ssh-key", "job-123", "carol", "AAAAC3xx"],
        env=TEST_ENV,
        input="n\n",
    )
    assert skipped.exit_code == 0, skipped.output
    assert "Cancelled" in strip_ansi(skipped.output)
    assert not dummy.calls

    result = runner.invoke(
        app,
        ["factory", "slurm", "remove-ssh-key", "job-123", "carol", "AAAAC3xx", "--yes"],
        env=TEST_ENV,
    )
    output = strip_ansi(result.output)
    assert result.exit_code == 0, result.output
    assert "Successfully removed a key from carol" in output
    assert (
        dummy.calls[0]["endpoint"]
        == "/slurm-clusters/team-123/job-123/members/carol/ssh-keys/AAAAC3xx"
    )


def test_slurm_remove_ssh_key_translates_to_url_safe_base64(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Key blobs are standard base64 (may contain + and /); the server's
    # path segment is the RFC 4648 §5 url-safe alphabet. Users paste the
    # prefix exactly as it appears in the key line, so the CLI — not the
    # person — does the translation.
    dummy = _install(monkeypatch)

    runner.invoke(
        app,
        ["factory", "slurm", "remove-ssh-key", "job-123", "carol", "ab+c/d", "--yes"],
        env=TEST_ENV,
    )
    assert (
        dummy.calls[0]["endpoint"]
        == "/slurm-clusters/team-123/job-123/members/carol/ssh-keys/ab-c_d"
    )


@pytest.mark.parametrize("prefix", ["..", "../..", ".", "a/../b"])
def test_slurm_remove_ssh_key_rejects_dot_segment_prefix(
    monkeypatch: pytest.MonkeyPatch, prefix: str
) -> None:
    # A prefix that is (or contains) a dot segment would, as a URL path
    # segment, get normalized away — "ssh-keys/.." resolves to the
    # member's own delete route, removing the whole member instead of
    # one key. Reject before the request is ever built, never send it.
    dummy = _install(monkeypatch)

    result = runner.invoke(
        app,
        ["factory", "slurm", "remove-ssh-key", "job-123", "carol", prefix, "--yes"],
        env=TEST_ENV,
    )
    output = strip_ansi(result.output)
    assert result.exit_code == 1, result.output
    assert "not a valid SSH key prefix" in output
    assert not dummy.calls


@pytest.mark.parametrize(
    "prefix,expected",
    [
        ("AAAAB3NzaC1yc2EAAAADAQABAAABgQC7x==", "AAAAB3NzaC1yc2EAAAADAQABAAABgQC7x=="),
        ("AAAAB3NzaC1yc2EAAAADAQABAAABgQC7x=", "AAAAB3NzaC1yc2EAAAADAQABAAABgQC7x="),
        ("ab+c/d==", "ab-c_d=="),
    ],
)
def test_slurm_remove_ssh_key_accepts_padded_blob(
    monkeypatch: pytest.MonkeyPatch, prefix: str, expected: str
) -> None:
    # RSA/ECDSA blobs routinely end in base64 padding ("=" or "=="), and
    # this command's own docstring says to paste the prefix exactly as
    # it appears in the key line — which may be the whole blob.
    dummy = _install(monkeypatch)

    result = runner.invoke(
        app,
        ["factory", "slurm", "remove-ssh-key", "job-123", "carol", prefix, "--yes"],
        env=TEST_ENV,
    )
    assert result.exit_code == 0, result.output
    assert (
        dummy.calls[0]["endpoint"]
        == f"/slurm-clusters/team-123/job-123/members/carol/ssh-keys/{expected}"
    )


def test_slurm_escaping_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    # Rich markup in cluster names, statuses, usernames, and key lines must
    # never crash rendering or be interpreted as markup.
    payload = _clusters_payload([_cluster(displayName="slurm-[bold]team", status="RUN[red]NING")])
    _install(monkeypatch, payload)
    result = runner.invoke(app, ["factory", "slurm", "list"], env=TEST_ENV)
    output = strip_ansi(result.output)
    assert result.exit_code == 0, result.output
    assert "slurm-[bold]team" in output
    assert "RUN[red]NING" in output

    _install(
        monkeypatch,
        _members_payload([_member("user-[bold]name", sshAuthorizedKeys=["key [red] line"])]),
    )
    members = runner.invoke(app, ["factory", "slurm", "members", "job-123"], env=TEST_ENV)
    members_output = strip_ansi(members.output)
    assert members.exit_code == 0, members.output
    assert "user-[bold]name" in members_output


def test_slurm_list_malformed_success_body_is_clean_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _BrokenClient:
        def get(self, endpoint, params=None, timeout=None):
            raise ValueError("Expecting value: line 1 column 1 (char 0)")

    monkeypatch.setattr("prime_cli.commands.factory_slurm.APIClient", lambda: _BrokenClient())
    monkeypatch.setattr("prime_cli.commands.factory_slurm.Config", lambda: _StubConfig("team-123"))
    monkeypatch.setattr("prime_cli.main.check_for_update", lambda: (False, None))

    result = runner.invoke(app, ["factory", "slurm", "list"], env=TEST_ENV)
    output = strip_ansi(result.output)
    assert result.exit_code == 1, result.output
    assert "malformed response body" in output
    assert "ValueError" not in result.output


def test_slurm_list_schema_drift_is_clean_error(monkeypatch: pytest.MonkeyPatch) -> None:
    # A row missing gpuCount: pydantic drift surfaces as the coarse
    # clean error in BOTH table and json modes — never a traceback.
    bad_payload = {
        "data": [
            {
                "id": "job-123",
                "primeClusterId": "pc-1",
                "displayName": "broken-row",
                "status": "RUNNING",
                "gpuType": "B300",
                # gpuCount missing
                "createdAt": "2026-10-08T10:00:00Z",
            }
        ]
    }
    _install(monkeypatch, bad_payload)

    result = runner.invoke(app, ["factory", "slurm", "list"], env=TEST_ENV)
    output = strip_ansi(result.output)
    assert result.exit_code == 1, result.output
    assert "malformed response body" in output
    assert "ValidationError" not in result.output

    json_result = runner.invoke(app, ["factory", "slurm", "list", "--json"], env=TEST_ENV)
    json_output = strip_ansi(json_result.output)
    assert json_result.exit_code == 1, json_result.output
    assert "malformed response body" in json_output
    # stdout carries no partial JSON


def test_slurm_json_mode_diagnostics_stay_off_stdout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Missing team in --json mode: the hint goes to stderr, stdout stays
    # parseable (empty) for JSON consumers.
    _install(monkeypatch, {"data": []}, team_id=None)

    result = runner.invoke(app, ["factory", "slurm", "list", "--json"], env=TEST_ENV)
    assert result.exit_code == 0, result.output
    assert "prime switch" not in result.stdout
    assert "No team" not in result.stdout


def test_slurm_add_member_malformed_response_is_clean_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _BadPostClient:
        def post(self, endpoint, json=None):
            return {"unexpected": "shape"}

    monkeypatch.setattr("prime_cli.commands.factory_slurm.APIClient", lambda: _BadPostClient())
    monkeypatch.setattr("prime_cli.commands.factory_slurm.Config", lambda: _StubConfig("team-123"))
    monkeypatch.setattr("prime_cli.main.check_for_update", lambda: (False, None))

    result = runner.invoke(
        app,
        ["factory", "slurm", "add-member", "job-123", "dave", "--ssh-key", "key"],
        env=TEST_ENV,
    )
    output = strip_ansi(result.output)
    assert result.exit_code == 1, result.output
    assert "Error" in output
    assert "ValidationError" not in result.output


def test_slurm_missing_data_field_is_malformed_not_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The documented envelope requires data: an omitted or non-list field is
    # schema drift, never an authoritative empty roster.
    _install(monkeypatch, {})
    result = runner.invoke(app, ["factory", "slurm", "list"], env=TEST_ENV)
    output = strip_ansi(result.output)
    assert result.exit_code == 1, result.output
    assert "malformed response body" in output
    assert "No Slurm deployments found." not in output

    _install(monkeypatch, {"data": "not-a-list"})
    members = runner.invoke(app, ["factory", "slurm", "members", "job-123"], env=TEST_ENV)
    members_output = strip_ansi(members.output)
    assert members.exit_code == 1, members.output
    assert "malformed response body" in members_output
    assert "No members found." not in members_output


def test_slurm_members_id_only_link_renders(monkeypatch: pytest.MonkeyPatch) -> None:
    # A member with linkedUserId but no name/email is still linked
    # (--link-user operates on IDs) — render the ID, never a dash.
    payload = _members_payload(
        [_member("carol", linkedUserId="user-9", linkedUserName=None, linkedUserEmail=None)]
    )
    _install(monkeypatch, payload)

    result = runner.invoke(app, ["factory", "slurm", "members", "job-123"], env=TEST_ENV)
    output = strip_ansi(result.output)

    assert result.exit_code == 0, result.output
    assert "user-9" in output


def test_slurm_add_member_non_json_success_body_is_clean_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # HTTP 2xx with a non-JSON body on the POST path: the coarse
    # malformed-response error, never a decoder traceback.
    class _BadPostClient:
        def post(self, endpoint, json=None):
            raise ValueError("Expecting value: line 1 column 1 (char 0)")

    monkeypatch.setattr("prime_cli.commands.factory_slurm.APIClient", lambda: _BadPostClient())
    monkeypatch.setattr("prime_cli.commands.factory_slurm.Config", lambda: _StubConfig("team-123"))
    monkeypatch.setattr("prime_cli.main.check_for_update", lambda: (False, None))

    result = runner.invoke(
        app,
        ["factory", "slurm", "add-member", "job-123", "dave", "--ssh-key", "key"],
        env=TEST_ENV,
    )
    output = strip_ansi(result.output)
    assert result.exit_code == 1, result.output
    assert "malformed response body" in output
    assert "ValueError" not in result.output
    assert "Traceback" not in result.output


def test_slurm_autoscale_show_table_and_events(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = _autoscaling_payload(
        events=[
            _autoscaling_event(),
            _autoscaling_event(
                id="evt-2",
                action="config_updated",
                reason="enabled",
                summary="Autoscaling enabled (min 1, max 8, idle window 15m).",
                fromNodes=4,
                toNodes=4,
                addedNodeCount=0,
                createdAt="2026-12-17T00:00:00Z",
            ),
        ]
    )
    dummy = _install(monkeypatch, get_payload=payload)

    result = runner.invoke(app, ["factory", "slurm", "autoscale", "job-123"], env=TEST_ENV)
    output = strip_ansi(result.output)

    assert result.exit_code == 0, result.output
    assert dummy.calls == [
        {"endpoint": "/slurm-clusters/team-123/job-123/autoscaling", "params": None}
    ]
    assert not dummy.put_calls
    assert "Autoscaling: enabled (active)" in output
    assert "Nodes: 6 current (min 1, max 8, capacity 16)" in output
    assert "Policy: step +4/-2, idle 15m, cooldown 60s up / 300s down" in output
    assert "waiting_for_idle_duration" in output
    assert "0 pending jobs (0 nodes), 2 idle nodes" in output
    assert "Target nodes: 6" in output
    assert "scale_up" in output
    assert "4 -> 6" in output
    assert "Scaled out from 4 to 6 nodes (+2)." in output
    assert "config_updated" in output


def test_slurm_autoscale_show_disabled_unsupported_and_empty_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _autoscaling_payload(
        enabled=False,
        status="unsupported",
        supported=False,
        unsupportedReason=(
            "This cluster was deployed with a fixed worker set; "
            "autoscaling requires DaemonSet mode."
        ),
        clusterCapacityNodes=None,
        lastEvaluatedAt=None,
        lastDecision=None,
        lastDecisionReason=None,
        lastDecisionSummary=None,
        lastPendingJobs=None,
        lastPendingNodes=None,
        lastUnfitJobs=None,
        lastIdleNodes=None,
        lastTargetNodes=None,
        lastScaleUpAt=None,
        lastScaleDownAt=None,
        events=[],
    )
    _install(monkeypatch, get_payload=payload)

    result = runner.invoke(app, ["factory", "slurm", "autoscale", "job-123"], env=TEST_ENV)
    output = strip_ansi(result.output)

    assert result.exit_code == 0, result.output
    assert "Autoscaling: disabled (unsupported)" in output
    assert "Unsupported: This cluster was deployed with a fixed worker set" in output
    assert "Nodes: 6 current (min 1, max 8)" in output
    assert "capacity" not in output
    assert "Autoscaling is disabled." in output
    assert "No recent scaling events." in output


def test_slurm_autoscale_show_json_passthrough(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = _autoscaling_payload(futureField="preserved")
    _install(monkeypatch, get_payload=payload)

    for flag in (["--json"], ["-o", "json"]):
        result = runner.invoke(
            app, ["factory", "slurm", "autoscale", "job-123", *flag], env=TEST_ENV
        )
        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout) == payload


def test_slurm_autoscale_full_update_skips_get_and_sends_exact_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dummy = _install(monkeypatch)

    result = runner.invoke(
        app,
        [
            "factory",
            "slurm",
            "autoscale",
            "job-123",
            "--enable",
            "--min-nodes",
            "1",
            "--max-nodes",
            "8",
            "--scale-up-step",
            "3",
            "--scale-down-step",
            "1",
            "--idle-minutes",
            "20",
            "--scale-up-cooldown",
            "30",
            "--scale-down-cooldown",
            "180",
        ],
        env=TEST_ENV,
    )
    output = strip_ansi(result.output)

    assert result.exit_code == 0, result.output
    assert not dummy.calls
    assert len(dummy.put_calls) == 1
    assert dummy.put_calls[0]["endpoint"] == "/slurm-clusters/team-123/job-123/autoscaling"
    assert dummy.put_calls[0]["json"] == {
        "enabled": True,
        "minNodes": 1,
        "maxNodes": 8,
        "scaleUpStep": 3,
        "scaleDownStep": 1,
        "scaleDownIdleMinutes": 20,
        "scaleUpCooldownSeconds": 30,
        "scaleDownCooldownSeconds": 180,
    }
    assert "Updated autoscaling for job-123" in output


def test_slurm_autoscale_update_allows_zero_bounds_and_zero_cooldowns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dummy = _install(monkeypatch)

    result = runner.invoke(
        app,
        [
            "factory",
            "slurm",
            "autoscale",
            "job-123",
            "--enable",
            "--min-nodes",
            "0",
            "--max-nodes",
            "0",
            "--scale-up-cooldown",
            "0",
            "--scale-down-cooldown",
            "0",
        ],
        env=TEST_ENV,
    )

    assert result.exit_code == 0, result.output
    assert not dummy.calls
    assert dummy.put_calls[0]["json"] == {
        "enabled": True,
        "minNodes": 0,
        "maxNodes": 0,
        "scaleUpCooldownSeconds": 0,
        "scaleDownCooldownSeconds": 0,
    }


def test_slurm_autoscale_partial_update_reads_then_puts_merged_required_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    current = _autoscaling_payload(enabled=True, minNodes=2, maxNodes=8)
    dummy = _install(monkeypatch, get_payload=current)

    result = runner.invoke(
        app,
        ["factory", "slurm", "autoscale", "job-123", "--disable", "--idle-minutes", "30"],
        env=TEST_ENV,
    )

    assert result.exit_code == 0, result.output
    assert dummy.calls == [
        {"endpoint": "/slurm-clusters/team-123/job-123/autoscaling", "params": None}
    ]
    assert dummy.put_calls[0]["json"] == {
        "enabled": False,
        "minNodes": 2,
        "maxNodes": 8,
        "scaleDownIdleMinutes": 30,
    }


def test_slurm_autoscale_update_json_keeps_stdout_pure(monkeypatch: pytest.MonkeyPatch) -> None:
    updated = _autoscaling_payload(enabled=True, minNodes=0, maxNodes=12)
    dummy = _install(monkeypatch, put_payload=updated)

    result = runner.invoke(
        app,
        [
            "factory",
            "slurm",
            "autoscale",
            "job-123",
            "--enable",
            "--min-nodes",
            "0",
            "--max-nodes",
            "12",
            "--json",
        ],
        env=TEST_ENV,
    )

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == updated
    assert not dummy.calls


@pytest.mark.parametrize(
    ("args", "expected_msg"),
    [
        (["--min-nodes", "-1"], "--min-nodes must be >= 0"),
        (["--max-nodes", "-1"], "--max-nodes must be >= 0"),
        (["--min-nodes", "6", "--max-nodes", "4"], "--max-nodes (4) must be >= --min-nodes (6)"),
        (["--scale-up-step", "0"], "--scale-up-step must be between 1 and 64"),
        (["--scale-up-step", "65"], "--scale-up-step must be between 1 and 64"),
        (["--scale-down-step", "0"], "--scale-down-step must be between 1 and 64"),
        (["--scale-down-step", "65"], "--scale-down-step must be between 1 and 64"),
        (["--idle-minutes", "0"], "--idle-minutes must be between 1 and 1440"),
        (["--idle-minutes", "1441"], "--idle-minutes must be between 1 and 1440"),
        (["--scale-up-cooldown", "-1"], "--scale-up-cooldown must be between 0 and 86400"),
        (["--scale-up-cooldown", "86401"], "--scale-up-cooldown must be between 0 and 86400"),
        (["--scale-down-cooldown", "-1"], "--scale-down-cooldown must be between 0 and 86400"),
        (["--scale-down-cooldown", "86401"], "--scale-down-cooldown must be between 0 and 86400"),
    ],
)
def test_slurm_autoscale_rejects_invalid_bounds_client_side(
    monkeypatch: pytest.MonkeyPatch, args: List[str], expected_msg: str
) -> None:
    dummy = _install(monkeypatch, get_payload=_autoscaling_payload())

    result = runner.invoke(app, ["factory", "slurm", "autoscale", "job-123", *args], env=TEST_ENV)
    output = strip_ansi(result.output)

    assert result.exit_code == 1
    assert expected_msg in output
    assert not dummy.calls
    assert not dummy.put_calls


def test_slurm_autoscale_partial_update_rejects_merged_min_gt_max(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dummy = _install(monkeypatch, get_payload=_autoscaling_payload(minNodes=2, maxNodes=8))

    too_high_min = runner.invoke(
        app, ["factory", "slurm", "autoscale", "job-123", "--min-nodes", "10"], env=TEST_ENV
    )
    assert too_high_min.exit_code == 1
    assert "cannot exceed current max nodes (8)" in strip_ansi(too_high_min.output)
    assert not dummy.put_calls

    too_low_max = runner.invoke(
        app, ["factory", "slurm", "autoscale", "job-123", "--max-nodes", "1"], env=TEST_ENV
    )
    assert too_low_max.exit_code == 1
    assert "cannot be less than current min nodes (2)" in strip_ansi(too_low_max.output)
    assert not dummy.put_calls


@pytest.mark.parametrize(
    ("status_code", "expected_hint"),
    [
        (403, "slurm_clusters:read"),
        (404, "Cluster not found"),
        (503, "retry"),
    ],
)
def test_slurm_autoscale_read_http_error_hints(
    monkeypatch: pytest.MonkeyPatch, status_code: int, expected_hint: str
) -> None:
    _install(monkeypatch, get_error=APIError("Request failed", status_code=status_code))

    result = runner.invoke(app, ["factory", "slurm", "autoscale", "job-123"], env=TEST_ENV)
    output = strip_ansi(result.output)

    assert result.exit_code == 1
    assert expected_hint in output

    json_result = runner.invoke(
        app, ["factory", "slurm", "autoscale", "job-123", "--json"], env=TEST_ENV
    )
    assert json_result.exit_code == 1
    assert json_result.stdout == ""
    assert expected_hint in strip_ansi(json_result.stderr)


@pytest.mark.parametrize(
    ("status_code", "expected_hints"),
    [
        (400, ["0 <= minNodes <= maxNodes", "DaemonSet"]),
        (403, ["factory:write", "team admin", "self-service"]),
        (404, ["Cluster not found"]),
        (409, ["must be running"]),
        (422, ["Invalid autoscaling parameters"]),
        (503, ["retry"]),
    ],
)
def test_slurm_autoscale_write_http_error_hints(
    monkeypatch: pytest.MonkeyPatch, status_code: int, expected_hints: List[str]
) -> None:
    _install(monkeypatch, put_error=APIError("Request failed", status_code=status_code))

    result = runner.invoke(
        app,
        [
            "factory",
            "slurm",
            "autoscale",
            "job-123",
            "--enable",
            "--min-nodes",
            "1",
            "--max-nodes",
            "8",
        ],
        env=TEST_ENV,
    )
    output = strip_ansi(result.output)

    assert result.exit_code == 1
    for hint in expected_hints:
        assert hint in output

    json_result = runner.invoke(
        app,
        [
            "factory",
            "slurm",
            "autoscale",
            "job-123",
            "--enable",
            "--min-nodes",
            "1",
            "--max-nodes",
            "8",
            "--json",
        ],
        env=TEST_ENV,
    )
    assert json_result.exit_code == 1
    assert json_result.stdout == ""
    stderr = strip_ansi(json_result.stderr)
    for hint in expected_hints:
        assert hint in stderr


def test_slurm_autoscale_partial_update_read_403_mentions_read_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install(monkeypatch, get_error=APIError("Forbidden", status_code=403))

    result = runner.invoke(
        app, ["factory", "slurm", "autoscale", "job-123", "--disable"], env=TEST_ENV
    )

    assert result.exit_code == 1
    assert "slurm_clusters:read" in strip_ansi(result.output)


def test_slurm_autoscale_malformed_and_schema_drift_are_clean_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install(monkeypatch, get_error=ValueError("bad json"))
    bad_get = runner.invoke(app, ["factory", "slurm", "autoscale", "job-123"], env=TEST_ENV)
    assert bad_get.exit_code == 1
    assert "malformed response body" in strip_ansi(bad_get.output)
    assert "ValueError" not in bad_get.output

    _install(monkeypatch, get_payload={"enabled": True})
    drift_get = runner.invoke(
        app, ["factory", "slurm", "autoscale", "job-123", "--json"], env=TEST_ENV
    )
    assert drift_get.exit_code == 1
    assert drift_get.stdout == ""
    assert "malformed response body" in strip_ansi(drift_get.stderr)

    _install(monkeypatch, put_error=ValueError("bad json"))
    bad_put = runner.invoke(
        app,
        [
            "factory",
            "slurm",
            "autoscale",
            "job-123",
            "--enable",
            "--min-nodes",
            "1",
            "--max-nodes",
            "8",
        ],
        env=TEST_ENV,
    )
    assert bad_put.exit_code == 1
    assert "malformed response body" in strip_ansi(bad_put.output)
    assert "ValueError" not in bad_put.output


def test_slurm_autoscale_no_team_and_escaping(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, get_payload=_autoscaling_payload(), team_id=None)
    no_team = runner.invoke(
        app, ["factory", "slurm", "autoscale", "job-123", "--json"], env=TEST_ENV
    )
    assert no_team.exit_code == 0, no_team.output
    assert no_team.stdout == ""
    assert "prime switch" in strip_ansi(no_team.stderr)

    payload = _autoscaling_payload(
        status="active[bold]",
        lastDecision="noop[red]",
        lastDecisionReason="reason[cyan]",
        lastDecisionSummary="Waiting [red] on queue",
        events=[_autoscaling_event(action="scale_up[bold]", summary="Scaled [green] +2")],
    )
    _install(monkeypatch, get_payload=payload)
    escaped = runner.invoke(app, ["factory", "slurm", "autoscale", "job-123"], env=TEST_ENV)
    output = strip_ansi(escaped.output)
    assert escaped.exit_code == 0, escaped.output
    assert "active[bold]" in output
    assert "Waiting [red] on queue" in output
    assert "Scaled [green] +2" in output


def test_factory_slurm_client_autoscaling_models_and_methods() -> None:
    dummy = _DummyAPIClient(get_payload=_autoscaling_payload())
    client = FactorySlurmClient(dummy)  # type: ignore[arg-type]

    raw_get = client.get_autoscaling("team-123", "job-123")
    parsed = FactorySlurmAutoscaling.model_validate(raw_get)
    assert parsed.enabled is True
    assert parsed.min_nodes == 1
    assert parsed.max_nodes == 8
    assert parsed.cluster_capacity_nodes == 16
    assert len(parsed.events) == 1
    assert isinstance(parsed.events[0], FactorySlurmAutoscalingEvent)
    assert parsed.events[0].added_node_count == 2
    assert dummy.calls[0]["endpoint"] == "/slurm-clusters/team-123/job-123/autoscaling"

    raw_put = client.update_autoscaling(
        "team-123",
        "job-123",
        enabled=True,
        min_nodes=0,
        max_nodes=4,
        scale_up_step=2,
        scale_down_step=1,
        scale_down_idle_minutes=10,
        scale_up_cooldown_seconds=30,
        scale_down_cooldown_seconds=120,
    )
    assert FactorySlurmAutoscaling.model_validate(raw_put).max_nodes == 4
    assert dummy.put_calls[0]["endpoint"] == "/slurm-clusters/team-123/job-123/autoscaling"
    assert dummy.put_calls[0]["json"] == {
        "enabled": True,
        "minNodes": 0,
        "maxNodes": 4,
        "scaleUpStep": 2,
        "scaleDownStep": 1,
        "scaleDownIdleMinutes": 10,
        "scaleUpCooldownSeconds": 30,
        "scaleDownCooldownSeconds": 120,
    }

    with pytest.raises(ValueError, match="max_nodes"):
        client.update_autoscaling("team-123", "job-123", enabled=True, min_nodes=5, max_nodes=2)

    with pytest.raises(ValueError, match="enabled must be a boolean"):
        client.update_autoscaling(
            "team-123",
            "job-123",
            enabled=1,
            min_nodes=0,
            max_nodes=2,  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError, match="min_nodes"):
        client.update_autoscaling(
            "team-123",
            "job-123",
            enabled=True,
            min_nodes=True,  # type: ignore[arg-type]
            max_nodes=2,
        )


def test_slurm_autoscale_team_override_disabled_status_and_unfit_jobs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _autoscaling_payload(
        enabled=False,
        status="disabled",
        lastUnfitJobs=2,
        events=[],
    )
    dummy = _install(monkeypatch, get_payload=payload)

    result = runner.invoke(
        app,
        ["factory", "slurm", "autoscale", "job-123", "--team", "team-override"],
        env=TEST_ENV,
    )
    output = strip_ansi(result.output)

    assert result.exit_code == 0, result.output
    assert dummy.calls == [
        {"endpoint": "/slurm-clusters/team-override/job-123/autoscaling", "params": None}
    ]
    assert "Autoscaling: disabled\n" in output
    assert "disabled (disabled)" not in output
    assert "2 over max" in output

    paused_payload = _autoscaling_payload(enabled=True, status="paused", events=[])
    _install(monkeypatch, get_payload=paused_payload)
    paused = runner.invoke(app, ["factory", "slurm", "autoscale", "job-123"], env=TEST_ENV)
    assert paused.exit_code == 0, paused.output
    assert "Autoscaling: enabled (paused)" in strip_ansi(paused.output)


def test_slurm_autoscale_plain_mode_and_update_malformed_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install(monkeypatch, get_payload=_autoscaling_payload())
    plain = runner.invoke(
        app, ["factory", "slurm", "autoscale", "job-123", "--plain"], env=TEST_ENV
    )
    assert plain.exit_code == 0, plain.output
    assert "Autoscaling: enabled (active)" in plain.output
    assert "scale_up" in plain.output
    assert "┌" not in plain.output

    _install(monkeypatch, put_payload={"enabled": True})
    drift_put = runner.invoke(
        app,
        [
            "factory",
            "slurm",
            "autoscale",
            "job-123",
            "--enable",
            "--min-nodes",
            "1",
            "--max-nodes",
            "8",
            "--json",
        ],
        env=TEST_ENV,
    )
    assert drift_put.exit_code == 1
    assert drift_put.stdout == ""
    assert "malformed response body" in strip_ansi(drift_put.stderr)
