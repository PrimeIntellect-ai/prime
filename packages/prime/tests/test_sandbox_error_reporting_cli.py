"""Unit tests for VM sandbox error reporting in prime CLI."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from prime_cli.commands import images as images_cmd
from prime_cli.commands import login as login_cmd
from prime_cli.commands.images import _sanitize_upload_error
from prime_cli.core.config import Config as CLIConfig
from prime_cli.main import app
from prime_sandboxes import (
    APIError,
    BulkDeleteSandboxResponse,
    CommandResponse,
    CommandTimeoutError,
    DownloadTimeoutError,
    EgressPolicyStatus,
    ImageArtifactType,
    ImageBuildStatus,
    ImageListItem,
    ImageListResponse,
    ImageOwnerType,
    Sandbox,
    SandboxEgressPolicy,
    SandboxNotRunningError,
    UploadTimeoutError,
)
from typer.testing import CliRunner

runner = CliRunner()

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _make_sandbox(**overrides: Any) -> Sandbox:
    now = datetime.now(timezone.utc)
    payload: dict[str, Any] = {
        "id": "sbx-1",
        "name": "test-sbx",
        "dockerImage": "python:3.11-slim",
        "cpuCores": 1.0,
        "memoryGB": 2.0,
        "diskSizeGB": 5.0,
        "diskMountPath": "/workspace",
        "gpuCount": 0,
        "status": "TERMINATED",
        "timeoutMinutes": 60,
        "createdAt": now,
        "updatedAt": now,
        "terminationReason": "idle_timeout",
        "errorType": "IDLE_TIMEOUT",
        "errorMessage": "Sandbox was idle for 15 minutes",
        "exitCode": 137,
    }
    payload.update(overrides)
    return Sandbox.model_validate(payload)


def test_sandbox_get_shows_error_fields_and_formatted_termination_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PRIME_API_KEY", "dummy")
    monkeypatch.setenv("PRIME_DISABLE_VERSION_CHECK", "1")
    monkeypatch.setenv("COLUMNS", "200")
    sbx = _make_sandbox()
    monkeypatch.setattr("prime_cli.commands.sandbox.SandboxClient.get", lambda _s, _id: sbx)

    res = runner.invoke(app, ["sandbox", "get", "sbx-1"])
    assert res.exit_code == 0, res.output
    out = _strip_ansi(res.output)
    assert "Error Type" in out
    assert "IDLE_TIMEOUT" in out
    assert "Error Message" in out
    assert "Sandbox was idle for 15 minutes" in out
    assert "Idle timeout" in out
    assert "idle_timeout" not in out
    assert "Exit Code" in out
    assert "137" in out

    res_json = runner.invoke(app, ["sandbox", "get", "sbx-1", "-o", "json"])
    assert res_json.exit_code == 0
    data = json.loads(res_json.output)
    assert data["error_type"] == "IDLE_TIMEOUT"
    assert data["error_message"] == "Sandbox was idle for 15 minutes"
    assert data["termination_reason"] == "idle_timeout"
    assert data["exit_code"] == 137


def test_sandbox_list_shows_reason_column_and_json_error_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PRIME_API_KEY", "dummy")
    monkeypatch.setenv("PRIME_DISABLE_VERSION_CHECK", "1")
    monkeypatch.setenv("COLUMNS", "220")

    sbx = _make_sandbox(
        id="sbx-oom",
        status="ERROR",
        errorType="OOM_KILLED",
        errorMessage="OOM killer invoked",
        terminationReason="vm_died",
        exitCode=137,
    )
    monkeypatch.setattr(
        "prime_cli.commands.sandbox.SandboxClient.list",
        lambda _s, **_kw: SimpleNamespace(
            sandboxes=[sbx], total=1, page=1, per_page=50, has_next=False, next_cursor=None
        ),
    )

    res = runner.invoke(app, ["sandbox", "list", "--all"])
    assert res.exit_code == 0, res.output
    out = _strip_ansi(res.output)
    assert "Reason" in out
    assert "OOM_KILLED" in out

    res_json = runner.invoke(app, ["sandbox", "list", "--all", "-o", "json"])
    assert res_json.exit_code == 0
    data = json.loads(res_json.output)
    row = data["sandboxes"][0]
    assert row["error_type"] == "OOM_KILLED"
    assert row["error_message"] == "OOM killer invoked"
    assert row["termination_reason"] == "vm_died"
    assert row["exit_code"] == 137


def test_sandbox_run_reserved_exit_codes_and_bracket_escaping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PRIME_API_KEY", "dummy")
    monkeypatch.setenv("PRIME_DISABLE_VERSION_CHECK", "1")

    # Command exit code 137 + OOM kill_cause
    monkeypatch.setattr(
        "prime_cli.commands.sandbox.SandboxClient.execute_command",
        lambda *_a, **_kw: CommandResponse(
            stdout="", stderr="", exit_code=137, kill_cause="oom", status="killed by OOM"
        ),
    )
    res_oom = runner.invoke(app, ["sandbox", "run", "sbx-1", "python", "big.py"])
    assert res_oom.exit_code == 137
    assert "OOM" in _strip_ansi(res_oom.output)

    # Timeout -> 124
    def raise_timeout(*_a: Any, **_kw: Any) -> Any:
        raise CommandTimeoutError("sbx-1", "sleep 99", 5, stdout="step 1\n", stderr="hung\n")

    monkeypatch.setattr("prime_cli.commands.sandbox.SandboxClient.execute_command", raise_timeout)
    res_to = runner.invoke(app, ["sandbox", "run", "sbx-1", "sleep", "99"])
    assert res_to.exit_code == 124
    assert "step 1" in _strip_ansi(res_to.output)

    # Sandbox dead -> 125
    def raise_dead(*_a: Any, **_kw: Any) -> Any:
        raise SandboxNotRunningError("sbx-1", status="TERMINATED", error_type="NODE_FAILURE")

    monkeypatch.setattr("prime_cli.commands.sandbox.SandboxClient.execute_command", raise_dead)
    res_dead = runner.invoke(app, ["sandbox", "run", "sbx-1", "echo", "hi"])
    assert res_dead.exit_code == 125

    # API error with Rich markup-like brackets -> 126 and brackets preserved!
    def raise_api(*_a: Any, **_kw: Any) -> Any:
        raise APIError("HTTP 422: field [cpu_cores] failed [validation]")

    monkeypatch.setattr("prime_cli.commands.sandbox.SandboxClient.execute_command", raise_api)
    res_api = runner.invoke(app, ["sandbox", "run", "sbx-1", "echo", "hi"])
    assert res_api.exit_code == 126
    assert "[cpu_cores]" in _strip_ansi(res_api.output)
    assert "[validation]" in _strip_ansi(res_api.output)


def test_upload_and_download_catch_sandbox_errors_without_traceback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("PRIME_API_KEY", "dummy")
    monkeypatch.setenv("PRIME_DISABLE_VERSION_CHECK", "1")
    local = tmp_path / "f.txt"
    local.write_text("hi")

    monkeypatch.setattr(
        "prime_cli.commands.sandbox.SandboxClient.upload_file",
        lambda *_a, **_kw: (_ for _ in ()).throw(UploadTimeoutError("sbx-1", "/f.txt", 10)),
    )
    res_up = runner.invoke(app, ["sandbox", "upload", "sbx-1", str(local), "/f.txt"])
    assert res_up.exit_code == 1
    assert "Traceback" not in res_up.output
    assert "timed out" in res_up.output

    monkeypatch.setattr(
        "prime_cli.commands.sandbox.SandboxClient.download_file",
        lambda *_a, **_kw: (_ for _ in ()).throw(DownloadTimeoutError("sbx-1", "/f.txt", 10)),
    )
    res_dl = runner.invoke(
        app, ["sandbox", "download", "sbx-1", "/f.txt", str(tmp_path / "out.txt")]
    )
    assert res_dl.exit_code == 1
    assert "Traceback" not in res_dl.output
    assert "timed out" in res_dl.output


def test_json_mode_sends_errors_to_stderr_leaving_stdout_clean(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PRIME_API_KEY", "dummy")
    monkeypatch.setenv("PRIME_DISABLE_VERSION_CHECK", "1")
    monkeypatch.setattr(
        "prime_cli.commands.sandbox.SandboxClient.list",
        lambda *_a, **_kw: (_ for _ in ()).throw(APIError("HTTP 500: boom", status_code=500)),
    )

    res = runner.invoke(app, ["sandbox", "list", "-o", "json"])
    assert res.exit_code == 1
    assert res.stdout == ""
    assert "boom" in res.stderr


def test_bulk_delete_exits_nonzero_on_partial_failure_and_prints_prior_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PRIME_API_KEY", "dummy")
    monkeypatch.setenv("PRIME_DISABLE_VERSION_CHECK", "1")

    monkeypatch.setattr(
        "prime_cli.commands.sandbox.SandboxClient.bulk_delete",
        lambda _s, **_kw: BulkDeleteSandboxResponse(
            succeeded=["sbx-1"],
            failed=[{"sandbox_id": "sbx-2", "error": "Not found"}],
            message="",
        ),
    )
    res = runner.invoke(app, ["sandbox", "delete", "sbx-1", "sbx-2", "--yes"])
    assert res.exit_code == 1
    out = _strip_ansi(res.output)
    assert "sbx-1" in out
    assert "sbx-2" in out

    # Later batch raising still prints already-deleted IDs from earlier batch
    calls = 0

    def flaky_bulk_delete(_s: Any, sandbox_ids: list[str] | None = None, **_kw: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 1:
            return BulkDeleteSandboxResponse(succeeded=sandbox_ids or [], failed=[], message="")
        raise APIError("HTTP 503: upstream error", status_code=503)

    monkeypatch.setattr("prime_cli.commands.sandbox.SandboxClient.bulk_delete", flaky_bulk_delete)
    ids = [f"sbx-{i}" for i in range(105)]
    res2 = runner.invoke(app, ["sandbox", "delete", *ids, "--yes"])
    assert res2.exit_code == 1
    out2 = _strip_ansi(res2.output)
    assert "sbx-0" in out2
    assert "partial progress" in out2


def test_sandbox_create_wait_prints_failure_details_and_request_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PRIME_API_KEY", "dummy")
    monkeypatch.setenv("PRIME_DISABLE_VERSION_CHECK", "1")
    sbx = _make_sandbox(id="sbx-new", status="PENDING", errorType=None, errorMessage=None)
    monkeypatch.setattr("prime_cli.commands.sandbox.SandboxClient.create", lambda _s, _r: sbx)

    def fail_wait(_s: Any, _sid: str) -> None:
        raise SandboxNotRunningError(
            "sbx-new",
            status="ERROR",
            error_type="PLACEMENT_UNSATISFIABLE",
            error_message="No node has 8x H200",
            request_id="req-create-99",
        )

    monkeypatch.setattr("prime_cli.commands.sandbox.SandboxClient.wait_for_creation", fail_wait)
    res = runner.invoke(app, ["sandbox", "create", "--wait", "--yes"])
    assert res.exit_code == 1
    out = _strip_ansi(res.output)
    assert "PLACEMENT_UNSATISFIABLE" in out
    assert "No node has 8x H200" in out
    assert "req-create-99" in out


def test_egress_network_shows_rejection_reason_instead_of_retrying(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PRIME_API_KEY", "dummy")
    monkeypatch.setenv("PRIME_DISABLE_VERSION_CHECK", "1")
    monkeypatch.setattr(
        "prime_cli.commands.sandbox.SandboxClient.get_network",
        lambda _s, _sid: EgressPolicyStatus(
            policy=SandboxEgressPolicy(allowlist=["example.com"]),
            generation=2,
            applied_generation=1,
            applied=False,
            error="allow out contains domains but deny out is missing 0.0.0.0/0",
        ),
    )

    res = runner.invoke(app, ["sandbox", "network", "sbx-1"])
    assert res.exit_code == 0, res.output
    out = _strip_ansi(res.output)
    assert "allow out contains domains" in out
    assert "Retrying automatically" not in out


def test_sandbox_ssh_paused_hint_and_ssh_proxy_clean_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PRIME_API_KEY", "dummy")
    monkeypatch.setenv("PRIME_DISABLE_VERSION_CHECK", "1")
    monkeypatch.setattr("prime_cli.commands.sandbox_ssh.shutil.which", lambda _: "/usr/bin/ssh")
    monkeypatch.setattr(
        "prime_cli.commands.sandbox.SandboxClient.get",
        lambda _s, _id: _make_sandbox(
            id="sbx-paused",
            status="PAUSED",
            errorType=None,
            errorMessage=None,
            terminationReason=None,
        ),
    )

    res = runner.invoke(app, ["sandbox", "ssh", "sbx-paused"])
    assert res.exit_code == 1
    out = _strip_ansi(res.output)
    assert "PAUSED" in out
    assert "prime sandbox resume sbx-paused" in out

    # ssh_proxy connection failure prints clean stderr without Python traceback
    proc = subprocess.run(
        [sys.executable, "-m", "prime_cli.ssh_proxy", "127.0.0.1", "1", "sess-1"],
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert proc.returncode == 1
    assert "Traceback" not in proc.stderr
    assert "prime_cli.ssh_proxy:" in proc.stderr


def test_images_list_shows_error_message_and_push_strips_signed_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PRIME_API_KEY", "dummy")
    monkeypatch.setenv("PRIME_DISABLE_VERSION_CHECK", "1")
    monkeypatch.setenv("COLUMNS", "220")

    failed_row = ImageListItem.model_validate(
        {
            "id": "img-1",
            "artifactType": ImageArtifactType.VM_SANDBOX,
            "imageName": "broken",
            "imageTag": "v1",
            "status": ImageBuildStatus.FAILED,
            "errorMessage": "Dockerfile syntax error on line 3",
            "createdAt": "2026-04-01T10:00:00",
            "ownerType": ImageOwnerType.PERSONAL,
            "displayRef": "prime/me/broken:v1",
        }
    )
    monkeypatch.setattr(
        "prime_cli.commands.images.ImageClient.list",
        lambda _s, **_kw: ImageListResponse(data=[failed_row], total_count=1, offset=0, limit=50),
    )
    monkeypatch.setattr(images_cmd.console, "_width", 220)

    res = runner.invoke(app, ["images", "list"])
    assert res.exit_code == 0, res.output
    out = _strip_ansi(res.output)
    assert "Dockerfile syntax error on line 3" in out

    # Signed URL stripping on upload failure
    signed = "https://storage.googleapis.com/bucket/obj.tar?X-Goog-Signature=TOPSECRET123"
    req = httpx.Request("PUT", signed)
    resp = httpx.Response(403, request=req, text=f"SignatureDoesNotMatch for {signed}")
    sanitized = _sanitize_upload_error(httpx.HTTPStatusError("403", request=req, response=resp))
    assert "TOPSECRET123" not in sanitized
    assert "HTTP 403" in sanitized


def test_login_warns_when_prime_api_key_env_is_set(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("PRIME_API_KEY", "stale-env-key")
    monkeypatch.setenv("PRIME_DISABLE_VERSION_CHECK", "1")

    # Mock challenge/poll flow cleanly
    class FakeResp:
        def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
            self.status_code = status_code
            self._payload = payload

        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict[str, Any]:
            return self._payload

    import base64

    monkeypatch.setattr(login_cmd, "generate_ephemeral_keypair", lambda: (object(), "PUBKEY"))
    monkeypatch.setattr(login_cmd, "decrypt_challenge_response", lambda _k, _d: b"new-fresh-key")
    monkeypatch.setattr(login_cmd.webbrowser, "open", lambda _u: True)
    monkeypatch.setattr(login_cmd, "fetch_and_select_team", lambda _c, _cfg: None)
    monkeypatch.setattr(
        login_cmd.httpx,
        "post",
        lambda *_a, **_kw: FakeResp(200, {"challenge": "ch-1", "status_auth_token": "tok-1"}),
    )
    monkeypatch.setattr(
        login_cmd.httpx,
        "get",
        lambda *_a, **_kw: FakeResp(200, {"result": base64.b64encode(b"encrypted").decode()}),
    )
    monkeypatch.setattr(
        login_cmd,
        "APIClient",
        lambda **_kw: SimpleNamespace(get=lambda _p: {"data": {"id": "u-1", "name": "Alice"}}),
    )

    res = runner.invoke(app, ["login"])
    assert res.exit_code == 0, res.output
    out = _strip_ansi(res.output)
    assert "Successfully logged in!" in out
    assert "PRIME_API_KEY" in out
    assert "unset PRIME_API_KEY" in out


def test_cli_corrupt_config_json_raises_clear_value_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    cfg_dir = tmp_path / ".prime"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "config.json").write_text("{corrupt")

    with pytest.raises(ValueError, match="config.json.*invalid or unreadable"):
        CLIConfig()
