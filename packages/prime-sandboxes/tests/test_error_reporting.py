"""Unit tests for VM sandbox error reporting in prime-sandboxes."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from connectrpc.code import Code
from connectrpc.errors import ConnectError

from prime_sandboxes import (
    APIClient,
    APIError,
    AsyncAPIClient,
    CheckpointFailureReason,
    CommandTimeoutError,
    Config,
    DownloadTimeoutError,
    EgressPolicyStatus,
    PaymentRequiredError,
    ProcessOutputLostError,
    ReadFileTimeoutError,
    SandboxClient,
    SandboxDiskFullError,
    SandboxError,
    SandboxErrorCode,
    SandboxErrorContext,
    SandboxEvent,
    SandboxFileNotFoundError,
    SandboxNotRunningError,
    SandboxStatus,
    SandboxStatusSnapshot,
    TerminationReason,
    UnauthorizedError,
    UploadTimeoutError,
    VolumeSyncFailedError,
)
from prime_sandboxes._proto.command_session import command_session_pb2 as pb
from prime_sandboxes.sandbox import _build_terminated_message


@pytest.fixture(autouse=True)
def _no_exec_reattach(monkeypatch: pytest.MonkeyPatch) -> None:
    """These tests cover how a failed exec is reported, so it gives up at once
    instead of re-attaching (covered in test_exec_reattach.py)."""
    monkeypatch.setattr("prime_sandboxes.sandbox._EXEC_MAX_REATTACHES", 0)


# ---------------------------------------------------------------------------
# Enums & exception hierarchy
# ---------------------------------------------------------------------------


def test_sandbox_error_code_and_termination_reason_match_contract() -> None:
    expected_codes = {
        "PLACEMENT_FAILED",
        "INVALID_REQUEST",
        "IMAGE_BUILD_FAILED",
        "IMAGE_UNBOOTABLE",
        "DISK_GROW_FAILED",
        "CHECKPOINT_RESTORE_FAILED",
        "GPU_SETUP_FAILED",
        "START_COMMAND_FAILED",
        "OOM_KILLED",
        "GUEST_SHUTDOWN",
        "GUEST_CRASHED",
        "SANDBOX_UNRESPONSIVE",
        "PLATFORM_FAILURE",
        "TIMEOUT",
        "IDLE_TIMEOUT",
        "CREATE_FAILED",
        "INTERNAL",
        "PREEMPTED",
    }
    assert {c.value for c in SandboxErrorCode} == expected_codes

    expected_reasons = {
        "user_deleted",
        "timeout",
        "idle_timeout",
        "start_command_exited",
        "sandbox_exited",
        "platform_interrupted",
        "create_failed",
        "gang_rollback",
        "admin",
        "platform_cancelled",
    }
    assert {r.value for r in TerminationReason} == expected_reasons

    assert {r.value for r in CheckpointFailureReason} == {
        "freeze_failed",
        "upload_failed",
        "refused",
        "ext4_unsupported",
        "timeout",
        "platform_interrupted",
    }


@pytest.mark.parametrize(
    "error_type, termination_reason, expected",
    [
        ("NODE_FAILURE", None, "platform failure"),
        ("PLACEMENT_TIMEOUT", None, "No capacity was available"),
        ("PLACEMENT_UNSATISFIABLE", None, "No capacity was available"),
        (None, "node_lost", "interrupted by a platform failure"),
        (None, "node_drained", "interrupted by a platform failure"),
        (None, "vm_died", "The sandbox exited"),
    ],
)
def test_legacy_codes_render_public_messages(
    error_type: str | None, termination_reason: str | None, expected: str
) -> None:
    message = _build_terminated_message(
        "true",
        {
            "status": "TERMINATED",
            "error_type": error_type,
            "termination_reason": termination_reason,
        },
    )
    assert expected in message
    for term in ("node", "fleet", "host", "drain"):
        assert term not in message.lower()


def test_common_sandbox_error_hierarchy() -> None:
    assert issubclass(SandboxError, RuntimeError)
    assert issubclass(SandboxNotRunningError, SandboxError)
    assert issubclass(CommandTimeoutError, SandboxError)
    assert issubclass(UploadTimeoutError, SandboxError)
    assert issubclass(DownloadTimeoutError, SandboxError)
    assert issubclass(ReadFileTimeoutError, (DownloadTimeoutError, SandboxError, APIError))
    assert issubclass(VolumeSyncFailedError, SandboxError)


# ---------------------------------------------------------------------------
# Structured APIError parsing & retry behavior
# ---------------------------------------------------------------------------


def test_api_error_parses_unified_ingress_envelope() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            410,
            request=request,
            headers={"X-Request-ID": "req-hdr-1"},
            json={
                "error": {
                    "code": "sandbox_terminated",
                    "message": "Sandbox has already terminated",
                    "sandbox_id": "sbx-42",
                    "request_id": "req-body-1",
                    "retryable": False,
                    "details": {"reason": "idle_timeout"},
                },
                "detail": "Sandbox has already terminated",
            },
        )

    client = APIClient(api_key="test-key")
    client.client = httpx.Client(transport=httpx.MockTransport(handler))

    with pytest.raises(APIError) as exc_info:
        client.request("GET", "/sandbox/sbx-42")

    err = exc_info.value
    assert err.status_code == 410
    assert err.code == "sandbox_terminated"
    assert err.message == "Sandbox has already terminated"
    assert err.sandbox_id == "sbx-42"
    assert err.request_id == "req-body-1"
    assert err.retryable is False
    assert err.details == {"reason": "idle_timeout"}
    assert "req-body-1" in str(err)


def test_api_error_parses_dataplane_connect_json_shape() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            504,
            request=request,
            headers={"X-Request-ID": "req-dp-1"},
            json={
                "error": "upstream_timeout",
                "message": "Sandbox request timed out",
                "sandboxId": "sbx-dp",
                "requestId": "req-dp-body",
                "retryable": True,
                "code": "deadline_exceeded",
                "details": {"upstream": "conduitd"},
            },
        )

    client = APIClient(api_key="test-key")
    client.client = httpx.Client(transport=httpx.MockTransport(handler))

    with pytest.raises(APIError) as exc_info:
        client.request("POST", "/sandbox/sbx-dp/action")

    err = exc_info.value
    assert err.status_code == 504
    assert err.code == "upstream_timeout"
    assert err.sandbox_id == "sbx-dp"
    assert err.request_id == "req-dp-body"
    assert err.retryable is True
    assert err.details == {}


@pytest.mark.parametrize(
    "extra, expected",
    [
        ({"metadata": {"reason": "port_closed", "port": 8080}, "details": []}, "metadata"),
        ({"details": {"reason": "port_closed", "port": 8080}}, "legacy"),
        ({"details": [{"type": "x"}]}, None),
    ],
)
def test_dataplane_connect_json_reads_metadata_then_legacy_dict_details(
    extra: dict[str, Any], expected: str | None
) -> None:
    from prime_sandboxes.core.client import _extract_response_error_fields

    resp = httpx.Response(
        502,
        request=httpx.Request("GET", "https://gw/x"),
        json={"error": "port_closed", "message": "port closed", **extra},
    )
    details = _extract_response_error_fields(resp)["details"]
    if expected is None:
        assert details is None
    else:
        assert details == {"port": 8080}


@pytest.mark.parametrize(
    "legacy, code, retryable",
    [
        ("gateway_draining", "service_unavailable", True),
        ("gateway_overloaded", "service_unavailable", True),
        ("ingress_unavailable", "service_unavailable", True),
        ("service_unavailable", "service_unavailable", True),
        ("route_closing", "sandbox_unreachable", None),
        ("route_unavailable", "sandbox_unreachable", None),
    ],
)
def test_dataplane_legacy_codes_map_to_public_codes(
    legacy: str, code: str, retryable: bool | None
) -> None:
    from prime_sandboxes.core.client import _extract_response_error_fields

    resp = httpx.Response(
        503,
        request=httpx.Request("GET", "https://gw/x"),
        json={"error": legacy, "message": "gateway is draining", "metadata": {"reason": "x"}},
    )
    fields = _extract_response_error_fields(resp)
    assert fields["code"] == code
    assert fields["retryable"] is retryable
    assert fields["details"] == {}
    if legacy != code:
        assert "gateway" not in fields["message"]


def test_dataplane_shutting_down_reason_maps_lifetime_to_timeout() -> None:
    from prime_sandboxes.core.client import _extract_response_error_fields

    resp = httpx.Response(
        503,
        request=httpx.Request("GET", "https://gw/x"),
        json={"error": "sandbox_shutting_down", "metadata": {"reason": "lifetime"}},
    )
    assert _extract_response_error_fields(resp)["details"] == {"reason": "timeout"}


def test_api_error_parses_fastapi_422_errors_array() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            422,
            request=request,
            headers={"X-Request-ID": "req-422"},
            json={
                "errors": [
                    {"param": "body -> cpu_cores", "details": "Input should be a valid integer"},
                    {"param": "body -> memory_gb", "details": "Must be positive"},
                ]
            },
        )

    client = APIClient(api_key="test-key")
    client.client = httpx.Client(transport=httpx.MockTransport(handler))

    with pytest.raises(APIError) as exc_info:
        client.request("POST", "/sandbox", json={})

    err = exc_info.value
    assert err.status_code == 422
    assert err.code == "validation_error"
    assert err.request_id == "req-422"
    assert "body -> cpu_cores: Input should be a valid integer" in str(err)
    assert "body -> memory_gb: Must be positive" in str(err)
    assert '{"errors"' not in str(err)


@pytest.mark.parametrize(
    "status_code,expected",
    [
        (403, "Blocked at edge (HTTP 403)"),
        (429, "Rate limited at edge (HTTP 429)"),
    ],
)
def test_api_error_truncates_html_edge_bodies(
    monkeypatch: pytest.MonkeyPatch, status_code: int, expected: str
) -> None:
    monkeypatch.setattr(APIClient._idempotent_request_with_retry.retry, "sleep", lambda _: None)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code,
            request=request,
            headers={"Content-Type": "text/html", "X-Request-ID": "edge-req"},
            text="<!DOCTYPE html><html><body><h1>Cloud Armor Deny</h1>"
            + ("x" * 2000)
            + "</body></html>",
        )

    client = APIClient(api_key="test-key")
    client.client = httpx.Client(transport=httpx.MockTransport(handler))

    with pytest.raises(APIError) as exc_info:
        client.request("GET", "/sandbox")

    err = exc_info.value
    assert err.status_code == status_code
    assert err.request_id == "edge-req"
    assert expected in str(err)
    assert "<!DOCTYPE html>" not in str(err)
    assert len(str(err)) < 200


def test_non_json_2xx_wraps_as_api_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            request=request,
            headers={"X-Request-ID": "req-bad-200"},
            text="<html>proxy splash page</html>",
        )

    client = APIClient(api_key="test-key")
    client.client = httpx.Client(transport=httpx.MockTransport(handler))

    with pytest.raises(APIError) as exc_info:
        client.request("GET", "/sandbox")

    err = exc_info.value
    assert err.status_code == 200
    assert err.code == "invalid_json"
    assert err.request_id == "req-bad-200"


def test_401_and_402_preserve_server_body_and_401_includes_source_and_base_url(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("PRIME_API_KEY", "env-secret-key")
    monkeypatch.setenv("PRIME_API_BASE_URL", "https://api.staging.example")

    def handler_401(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            request=request,
            headers={"X-Request-ID": "req-401"},
            json={"detail": "Token permission missing: scope 'sandbox', permission 'write'"},
        )

    client = APIClient()
    client.client = httpx.Client(transport=httpx.MockTransport(handler_401))

    with pytest.raises(UnauthorizedError) as exc_401:
        client.request("POST", "/sandbox", json={})

    msg_401 = str(exc_401.value)
    assert "Token permission missing: scope 'sandbox', permission 'write'" in msg_401
    assert "PRIME_API_KEY env var" in msg_401
    assert "base_url: https://api.staging.example" in msg_401
    assert exc_401.value.request_id == "req-401"

    def handler_402(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            402,
            request=request,
            headers={"X-Request-ID": "req-402"},
            json={"detail": "Team wallet balance ($0.00) is below minimum required"},
        )

    client.client = httpx.Client(transport=httpx.MockTransport(handler_402))
    with pytest.raises(PaymentRequiredError) as exc_402:
        client.request("POST", "/sandbox", json={})

    assert "Team wallet balance ($0.00) is below minimum required" in str(exc_402.value)
    assert exc_402.value.request_id == "req-402"


def test_403_names_team_source_not_team_id(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("PRIME_TEAM_ID", raising=False)
    monkeypatch.delenv("PRIME_CONTEXT", raising=False)
    cfg_dir = tmp_path / ".prime"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "config.json").write_text(
        json.dumps({"api_key": "cfg-key", "team_id": "team-stale-99"})
    )

    def handler_403(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            403,
            request=request,
            json={"detail": "You are not a member of this team"},
        )

    client = APIClient()
    client.client = httpx.Client(transport=httpx.MockTransport(handler_403))

    with pytest.raises(APIError) as exc_info:
        client.request("GET", "/sandbox")

    msg = str(exc_info.value)
    assert "You are not a member of this team" in msg
    assert "team-stale-99" not in msg
    assert "config.json" in msg


def test_corrupt_config_json_raises_clear_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    cfg_dir = tmp_path / ".prime"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "config.json").write_text("{broken json")
    monkeypatch.delenv("PRIME_API_KEY", raising=False)

    with pytest.warns(UserWarning, match="config.json.*invalid or unreadable"):
        cfg = Config()
    with pytest.raises(ValueError, match="config.json.*invalid or unreadable"):
        cfg.api_key

    # The file is not needed when a key comes from elsewhere.
    with pytest.warns(UserWarning):
        assert APIClient(api_key="explicit").api_key == "explicit"
    monkeypatch.setenv("PRIME_API_KEY", "env-key")
    with pytest.warns(UserWarning):
        assert Config().api_key == "env-key"


def test_hard_quota_429_is_not_retried_while_rate_limit_429_is(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(APIClient._non_idempotent_request_with_retry.retry, "sleep", lambda _: None)

    quota_calls = 0

    def quota_handler(request: httpx.Request) -> httpx.Response:
        nonlocal quota_calls
        quota_calls += 1
        return httpx.Response(
            429,
            request=request,
            json={
                "error": {
                    "code": "sandbox_limit_exceeded",
                    "message": "Sandbox limit exceeded for wallet",
                    "retryable": False,
                },
                "detail": "Sandbox limit exceeded for wallet",
            },
        )

    client = APIClient(api_key="test-key")
    client.client = httpx.Client(transport=httpx.MockTransport(quota_handler))

    with pytest.raises(APIError) as exc_info:
        client.request("POST", "/sandbox", json={})

    assert quota_calls == 1
    assert exc_info.value.status_code == 429
    assert exc_info.value.retryable is False


@pytest.mark.asyncio
async def test_request_without_retries_makes_one_attempt() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(503, request=request, json={"detail": "down"})

    client = APIClient(api_key="test-key")
    client.client = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(APIError):
        client.request("GET", "/sandbox/x/error-context", retries=False)
    assert calls == 1

    aclient = AsyncAPIClient(api_key="test-key")
    await aclient.client.aclose()
    aclient.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(APIError):
            await aclient.request("GET", "/sandbox/x/error-context", retries=False)
    finally:
        await aclient.client.aclose()
    assert calls == 2


def test_burst_429_is_retryable_but_hard_quota_message_is_not() -> None:
    from prime_sandboxes.core.client import _is_retryable_429_response

    def resp(detail: str, headers: dict[str, str] | None = None) -> httpx.Response:
        return httpx.Response(
            429,
            request=httpx.Request("POST", "https://x/sandbox"),
            headers=headers,
            json={"detail": detail},
        )

    burst = "VM sandbox creation burst limit exceeded. Please retry shortly."
    assert _is_retryable_429_response(resp(burst, {"Retry-After": "2"}))
    assert _is_retryable_429_response(resp(burst))
    assert _is_retryable_429_response(resp("Too many requests", {"Retry-After": "1"}))
    assert not _is_retryable_429_response(resp("Sandbox limit exceeded for wallet"))


@pytest.mark.asyncio
async def test_async_client_matches_sync_envelope_and_non_json_handling() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/bad-json"):
            return httpx.Response(
                200, request=request, text="not json", headers={"X-Request-ID": "r1"}
            )
        return httpx.Response(
            422,
            request=request,
            headers={"X-Request-ID": "r2"},
            json={"errors": [{"param": "body -> name", "details": "Field required"}]},
        )

    client = AsyncAPIClient(api_key="test-key")
    await client.client.aclose()
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(APIError) as e1:
            await client.request("GET", "/bad-json")
        assert e1.value.code == "invalid_json"
        assert e1.value.request_id == "r1"

        with pytest.raises(APIError) as e2:
            await client.request("POST", "/sandbox", json={})
        assert e2.value.status_code == 422
        assert "body -> name: Field required" in str(e2.value)
        assert e2.value.request_id == "r2"
    finally:
        await client.aclose()


# ---------------------------------------------------------------------------
# CommandTimeoutError output preservation, output_truncated, kill_cause
# ---------------------------------------------------------------------------


def _fake_auth_cache() -> Any:
    return SimpleNamespace(
        get_or_refresh=lambda _sid: {
            "gateway_url": "https://gateway.example",
            "user_ns": "ns",
            "job_id": "job-1",
            "token": "tok",
        },
        invalidate=lambda _sid: None,
    )


def _async_fake_auth_cache() -> Any:
    async def get_or_refresh(_sid: str) -> dict[str, str]:
        return {
            "gateway_url": "https://gateway.example",
            "user_ns": "ns",
            "job_id": "job-1",
            "token": "tok",
        }

    async def invalidate(_sid: str) -> None:
        return None

    return SimpleNamespace(get_or_refresh=get_or_refresh, invalidate=invalidate)


def test_command_timeout_preserves_partial_output_and_notes_kill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_stream(*_args: Any, **_kwargs: Any):
        yield pb.StartResponse(
            event=pb.CommandSessionEvent(
                data=pb.CommandSessionEvent.DataEvent(stdout=b"line1\nline2\n")
            )
        )
        yield pb.StartResponse(
            event=pb.CommandSessionEvent(
                data=pb.CommandSessionEvent.DataEvent(stderr=b"waiting on lock\n")
            )
        )
        raise ConnectError(Code.DEADLINE_EXCEEDED, "deadline exceeded")

    class FakeRPC:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def execute_server_stream(self, *a: Any, **kw: Any):
            return fake_stream(*a, **kw)

        def close(self) -> None:
            pass

    monkeypatch.setattr("prime_sandboxes.sandbox.ConnectClientSync", FakeRPC)
    client = SandboxClient(APIClient(api_key="test-key"))
    client._auth_cache = _fake_auth_cache()
    client._get_sandbox_error_context = lambda _sid, **_kw: {  # type: ignore[method-assign]
        "status": "RUNNING",
        "error_type": None,
        "error_message": None,
    }

    with pytest.raises(CommandTimeoutError) as exc_info:
        client.execute_command("sbx-1", "apt-get install -y foo", timeout=5)

    err = exc_info.value
    assert err.stdout == "line1\nline2\n"
    assert err.stderr == "waiting on lock\n"
    text = str(err)
    # The stream failed well before the 5s timeout, so it is not reported as one.
    assert "before its 5s timeout" in text
    assert "killed at the deadline" not in text
    # Output is kept on attributes but never put into the message (logs/Sentry).
    assert "line2" not in text
    assert "waiting on lock" not in text
    assert ".stdout/.stderr" in text


def test_command_timeout_message_reports_early_deadline() -> None:
    assert "timed out after 300s" in str(CommandTimeoutError("sbx-1", "cmd", 300))
    full = CommandTimeoutError("sbx-1", "cmd", 300, elapsed=299.9996)
    assert "timed out after 300s" in str(full)
    early = CommandTimeoutError("sbx-1", "cmd", 300, elapsed=42.3)
    assert "timed out after 42s, before its 300s timeout" in str(early)
    assert early.elapsed == 42.3


def test_exec_output_truncated_and_kill_cause_surfaced(monkeypatch: pytest.MonkeyPatch) -> None:
    events = [
        pb.StartResponse(
            event=pb.CommandSessionEvent(
                data=pb.CommandSessionEvent.DataEvent(stdout=b"partial stdout\n")
            )
        ),
        pb.StartResponse(
            event=pb.CommandSessionEvent(
                end=pb.CommandSessionEvent.EndEvent(
                    exit_code=137,
                    exited=True,
                    status="killed by OOM",
                    kill_cause=pb.CommandSessionEvent.KILL_CAUSE_OOM,
                    output_truncated=True,
                )
            )
        ),
    ]

    class FakeRPC:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def execute_server_stream(self, *_a: Any, **_kw: Any):
            return iter(events)

        def close(self) -> None:
            pass

    monkeypatch.setattr("prime_sandboxes.sandbox.ConnectClientSync", FakeRPC)
    client = SandboxClient(APIClient(api_key="test-key"))
    client._auth_cache = _fake_auth_cache()

    res = client.execute_command("sbx-1", "python big.py")
    assert res.exit_code == 137
    assert res.stdout == "partial stdout\n"
    assert res.kill_cause == "oom"
    assert res.status == "killed by OOM"
    assert res.output_truncated is True
    assert "output truncated" in res.stderr


@pytest.mark.parametrize("ended", [True, False])
def test_exec_out_of_range_after_exit_is_ignored(
    monkeypatch: pytest.MonkeyPatch, ended: bool
) -> None:
    def fake_stream(*_args: Any, **_kwargs: Any):
        yield pb.StartResponse(
            event=pb.CommandSessionEvent(data=pb.CommandSessionEvent.DataEvent(stdout=b"hello\n"))
        )
        if ended:
            yield pb.StartResponse(
                event=pb.CommandSessionEvent(end=pb.CommandSessionEvent.EndEvent(exit_code=0))
            )
        raise ConnectError(Code.OUT_OF_RANGE, "command output replay unavailable: cursor 10")

    class FakeRPC:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def execute_server_stream(self, *a: Any, **kw: Any):
            return fake_stream(*a, **kw)

        def close(self) -> None:
            pass

    monkeypatch.setattr("prime_sandboxes.sandbox.ConnectClientSync", FakeRPC)
    client = SandboxClient(APIClient(api_key="test-key"))
    client._auth_cache = _fake_auth_cache()

    if not ended:
        with pytest.raises(ProcessOutputLostError, match="sbx-1"):
            client.execute_command("sbx-1", "yes")
        return
    # The exit event ends the call; an error after it is never read.
    res = client.execute_command("sbx-1", "yes")
    assert res.exit_code == 0
    assert res.stdout == "hello\n"


# ---------------------------------------------------------------------------
# /error-context transport fallback, 410 no-fabricated error_type, 503 shutting down
# ---------------------------------------------------------------------------


def test_exec_transport_failure_checks_error_context_and_attaches_lookup_failure_note(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FailingRPC:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def execute_server_stream(self, *_a: Any, **_kw: Any):
            raise ConnectError(Code.UNAVAILABLE, "gateway 503")

        def close(self) -> None:
            pass

    monkeypatch.setattr("prime_sandboxes.sandbox.ConnectClientSync", FailingRPC)
    client = SandboxClient(APIClient(api_key="test-key"))
    client._auth_cache = _fake_auth_cache()

    # Case 1: sandbox is dead -> raises SandboxNotRunningError with structured fields
    client._get_sandbox_error_context = lambda _sid, **_kw: {  # type: ignore[method-assign]
        "status": "TERMINATED",
        "error_type": "START_COMMAND_FAILED",
        "error_message": "Start command exited with code 137",
        "exit_code": 137,
        "termination_reason": "start_command_exited",
        "request_id": "req-ctx-1",
    }
    with pytest.raises(SandboxNotRunningError) as exc_dead:
        client.execute_command("sbx-dead", "echo hi")
    assert exc_dead.value.error_type == "START_COMMAND_FAILED"
    assert exc_dead.value.exit_code == 137
    assert exc_dead.value.termination_reason == "start_command_exited"
    assert exc_dead.value.request_id == "req-ctx-1"

    # Case 2: /error-context lookup itself fails -> attached as note, not swallowed
    def failing_req(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise APIError("control plane 503")

    client = SandboxClient(APIClient(api_key="test-key"))
    client._auth_cache = _fake_auth_cache()
    client.client.request = failing_req  # type: ignore[method-assign]
    with pytest.raises(APIError) as exc_lookup_fail:
        client.execute_command("sbx-live", "echo hi")
    assert "sbx-live" in str(exc_lookup_fail.value)
    if sys.version_info >= (3, 11):  # add_note is 3.11+; 3.10 must still raise the real error
        notes = getattr(exc_lookup_fail.value, "__notes__", [])
        assert any("error-context: APIError" in n for n in notes)
        assert not any("control plane 503" in n for n in notes)


def test_transient_exec_retry_looks_up_error_context_once_after_last_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tenacity import retry, retry_if_exception, stop_after_attempt

    import prime_sandboxes.sandbox as sandbox_mod

    attempts = 0

    class FailingRPC:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def execute_server_stream(self, *_a: Any, **_kw: Any):
            nonlocal attempts
            attempts += 1
            raise ConnectError(Code.UNAVAILABLE, "gateway 503")

        def close(self) -> None:
            pass

    monkeypatch.setattr("prime_sandboxes.sandbox.ConnectClientSync", FailingRPC)
    monkeypatch.setattr(
        sandbox_mod,
        "_transient_exec_retry_policy",
        retry(
            retry=retry_if_exception(sandbox_mod._is_transient_exec_error),
            stop=stop_after_attempt(3),
            reraise=True,
        ),
    )
    client = SandboxClient(APIClient(api_key="test-key"))
    client._auth_cache = _fake_auth_cache()
    lookups: list[dict[str, Any]] = []

    def lookup(_sid: str, **kw: Any) -> dict[str, Any]:
        lookups.append(kw)
        return {"status": "TERMINATED", "termination_reason": "user_deleted"}

    client._get_sandbox_error_context = lookup  # type: ignore[method-assign]

    with pytest.raises(SandboxNotRunningError):
        sandbox_mod._transient_exec_retry(client.execute_command)("sbx-1", "echo hi")

    assert attempts == 3
    assert lookups == [
        {"timeout": sandbox_mod._TRANSPORT_ERROR_CONTEXT_TIMEOUT_SECONDS, "retries": False}
    ]


def test_410_does_not_fabricate_sandbox_not_found_error_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def terminated(*_args: Any, **_kwargs: Any) -> httpx.Response:
        req = httpx.Request("GET", "https://gateway.example/read-file")
        return httpx.Response(410, request=req, json={"error": "sandbox_terminated"})

    monkeypatch.setattr(SandboxClient, "_gateway_read_file_get", staticmethod(terminated))
    client = SandboxClient.__new__(SandboxClient)
    client._auth_cache = _fake_auth_cache()
    client._get_sandbox_error_context = lambda _sid, **_kw: {  # type: ignore[method-assign]
        "status": "TERMINATED",
        "error_type": None,
        "error_message": None,
        "termination_reason": "user_deleted",
    }

    with pytest.raises(SandboxNotRunningError) as exc_info:
        client.read_file("sbx-del", "/tmp/a")

    assert exc_info.value.error_type is None
    assert exc_info.value.termination_reason == "user_deleted"
    assert "no longer present on its node" not in str(exc_info.value)


def test_download_maps_502_sandbox_not_found_404_507_and_503_shutting_down(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    client = SandboxClient.__new__(SandboxClient)
    client._auth_cache = _fake_auth_cache()
    client._get_sandbox_error_context = lambda _sid, **_kw: {  # type: ignore[method-assign]
        "status": "TERMINATED",
        "error_type": "IDLE_TIMEOUT",
        "error_message": "Idle timeout reached",
        "termination_reason": "idle_timeout",
    }

    # 502 sandbox_not_found -> SandboxNotRunningError
    def resp_502(*_a: Any, **_kw: Any) -> httpx.Response:
        req = httpx.Request("GET", "https://gateway.example/download")
        return httpx.Response(502, request=req, json={"error": "sandbox_not_found"})

    monkeypatch.setattr(SandboxClient, "_gateway_get", staticmethod(resp_502))
    with pytest.raises(SandboxNotRunningError) as exc_502:
        client.download_file("sbx-1", "/a", str(tmp_path / "a"))
    assert isinstance(exc_502.value, APIError)  # older SDKs raised APIError here

    # 503 sandbox_shutting_down -> checks error-context -> SandboxNotRunningError
    def resp_503(*_a: Any, **_kw: Any) -> httpx.Response:
        req = httpx.Request("GET", "https://gateway.example/download")
        return httpx.Response(503, request=req, json={"error": "sandbox_shutting_down"})

    monkeypatch.setattr(SandboxClient, "_gateway_get", staticmethod(resp_503))
    with pytest.raises(SandboxNotRunningError) as exc_503:
        client.download_file("sbx-1", "/a", str(tmp_path / "a"))
    assert exc_503.value.error_type == "IDLE_TIMEOUT"
    assert isinstance(exc_503.value, APIError)

    # 404 -> SandboxFileNotFoundError
    def resp_404(*_a: Any, **_kw: Any) -> httpx.Response:
        req = httpx.Request("GET", "https://gateway.example/download")
        return httpx.Response(404, request=req, text="not found")

    monkeypatch.setattr(SandboxClient, "_gateway_get", staticmethod(resp_404))
    with pytest.raises(SandboxFileNotFoundError):
        client.download_file("sbx-1", "/missing", str(tmp_path / "a"))

    # 507 -> SandboxDiskFullError
    def resp_507(*_a: Any, **_kw: Any) -> httpx.Response:
        req = httpx.Request("GET", "https://gateway.example/download")
        return httpx.Response(507, request=req, text="no space left")

    monkeypatch.setattr(SandboxClient, "_gateway_get", staticmethod(resp_507))
    with pytest.raises(SandboxDiskFullError):
        client.download_file("sbx-1", "/big", str(tmp_path / "a"))


def test_build_terminated_message_handles_all_vm_error_codes() -> None:
    for code in SandboxErrorCode:
        msg = _build_terminated_message(
            "python run.py",
            {"status": "TERMINATED", "error_type": code.value, "error_message": "extra"},
        )
        assert "Details: extra" in msg
        # Ensure we didn't fall back to only the generic "The sandbox was terminated."
        assert "The sandbox was terminated." not in msg


# ---------------------------------------------------------------------------
# bulk_wait_for_creation, wait_for_creation timeouts, events & error_context
# ---------------------------------------------------------------------------


def test_bulk_wait_includes_error_type_and_message() -> None:
    client = SandboxClient(APIClient(api_key="test-key"))
    client.get_sandbox_statuses = lambda _ids: SimpleNamespace(  # type: ignore[method-assign]
        statuses=[
            SandboxStatusSnapshot(
                sandbox_id="sbx-bad",
                status=SandboxStatus.ERROR,
                error_type="GPU_SETUP_FAILED",
                error_message="nvidia-smi lists 0 GPUs, want 1",
            )
        ],
        errors=[],
    )

    with pytest.raises(SandboxError) as exc_info:
        client.bulk_wait_for_creation(["sbx-bad"], max_attempts=1)

    msg = str(exc_info.value)
    assert "sbx-bad" in msg
    assert "GPU_SETUP_FAILED" in msg
    assert "nvidia-smi lists 0 GPUs, want 1" in msg


def test_wait_for_creation_timeouts_include_last_status_and_build_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = SandboxClient(APIClient(api_key="test-key"))
    client._sandbox_status_batcher = SimpleNamespace(  # type: ignore[assignment]
        get=lambda sid: SandboxStatusSnapshot(
            sandbox_id=sid,
            status=SandboxStatus.PENDING,
            pending_image_build_id="bld-9876",
        )
    )
    ticks = iter([0.0, 0.0, 0.0, 100.0, 100.0, 100.0])
    monkeypatch.setattr("prime_sandboxes.sandbox.time.monotonic", lambda: next(ticks))
    monkeypatch.setattr("prime_sandboxes.sandbox.time.sleep", lambda _: None)

    with pytest.raises(SandboxNotRunningError) as exc_build:
        client.wait_for_creation("sbx-1", max_attempts=1, image_build_timeout_seconds=10)
    assert "bld-9876" in str(exc_build.value)

    client._sandbox_status_batcher = SimpleNamespace(  # type: ignore[assignment]
        get=lambda sid: SandboxStatusSnapshot(
            sandbox_id=sid,
            status=SandboxStatus.PROVISIONING,
        )
    )
    ticks2 = iter([0.0, 0.0, 5.0, 5.0, 5.0])
    monkeypatch.setattr("prime_sandboxes.sandbox.time.monotonic", lambda: next(ticks2))
    with pytest.raises(SandboxNotRunningError) as exc_prov:
        client.wait_for_creation("sbx-1", max_attempts=1)
    assert "PROVISIONING" in str(exc_prov.value)
    assert "elapsed:" in str(exc_prov.value)


def test_get_events_and_get_error_context_and_egress_error_field() -> None:
    now = datetime.now(timezone.utc).isoformat()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/events"):
            return httpx.Response(
                200,
                request=request,
                json={
                    "events": [
                        {
                            "timestamp": now,
                            "event_type": "TERMINATED",
                            "error_type": "START_COMMAND_FAILED",
                            "error_message": "Start command exited with code 2",
                            "termination_reason": "start_command_exited",
                            "exitCode": 2,
                            "details": {"exit_code": 2},
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            request=request,
            json={
                "status": "TERMINATED",
                "errorType": "START_COMMAND_FAILED",
                "errorMessage": "Start command exited with code 2",
                "exitCode": 2,
                "terminationReason": "start_command_exited",
                "fault": "user",
                "retryable": False,
                "lastOperationError": {"operation": "start", "message": "boom"},
            },
        )

    api = APIClient(api_key="test-key")
    api.client = httpx.Client(transport=httpx.MockTransport(handler))
    sbx = SandboxClient(api)

    events = sbx.get_events("sbx-1")
    assert len(events) == 1
    assert isinstance(events[0], SandboxEvent)
    assert events[0].error_type == "START_COMMAND_FAILED"
    assert events[0].termination_reason == "start_command_exited"
    assert events[0].exit_code == 2

    ctx = sbx.get_error_context("sbx-1")
    assert isinstance(ctx, SandboxErrorContext)
    assert ctx.exit_code == 2
    assert ctx.fault == "user"
    assert ctx.retryable is False
    assert ctx.last_operation_error == {"operation": "start", "message": "boom"}

    egress = EgressPolicyStatus.model_validate(
        {
            "policy": {"allowlist": ["example.com"]},
            "generation": 2,
            "applied_generation": 1,
            "applied": False,
            "error": "allow out contains domains but deny out is missing 0.0.0.0/0",
        }
    )
    assert egress.error == "allow out contains domains but deny out is missing 0.0.0.0/0"


# ---------------------------------------------------------------------------
# Connect-RPC FAILED_PRECONDITION (410/409) & EndEvent KILL_CAUSE_TIMEOUT parity
# ---------------------------------------------------------------------------


def test_sync_exec_failed_precondition_maps_terminated_and_preserves_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FailedPreconditionRPC:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def execute_server_stream(self, *_a: Any, **_kw: Any):
            raise ConnectError(Code.FAILED_PRECONDITION, "The sandbox has been terminated")

        def close(self) -> None:
            pass

    monkeypatch.setattr("prime_sandboxes.sandbox.ConnectClientSync", FailedPreconditionRPC)
    client = SandboxClient(APIClient(api_key="test-key"))
    client._auth_cache = _fake_auth_cache()

    # Terminated sandbox -> SandboxNotRunningError carrying stored cause
    client._get_sandbox_error_context = lambda _sid, **_kw: {  # type: ignore[method-assign]
        "status": "TERMINATED",
        "error_type": "START_COMMAND_FAILED",
        "error_message": "Start command exited with code 42",
        "exit_code": 42,
        "termination_reason": "start_command_exited",
    }
    with pytest.raises(SandboxNotRunningError) as exc_term:
        client.execute_command("sbx-dead", "echo hi")
    assert exc_term.value.status == "TERMINATED"
    assert exc_term.value.error_type == "START_COMMAND_FAILED"
    assert exc_term.value.exit_code == 42

    # Paused sandbox -> SandboxNotRunningError with status=PAUSED
    client._get_sandbox_error_context = lambda _sid, **_kw: {  # type: ignore[method-assign]
        "status": "PAUSED",
        "error_type": None,
        "error_message": None,
    }
    with pytest.raises(SandboxNotRunningError) as exc_paused:
        client.execute_command("sbx-paused", "echo hi")
    assert exc_paused.value.status == "PAUSED"

    # Running sandbox -> preserves original APIError
    client._get_sandbox_error_context = lambda _sid, **_kw: {  # type: ignore[method-assign]
        "status": "RUNNING",
        "error_type": None,
        "error_message": None,
    }
    with pytest.raises(APIError) as exc_run:
        client.execute_command("sbx-live", "echo hi")
    assert not isinstance(exc_run.value, SandboxNotRunningError)
    assert exc_run.value.code == "failed_precondition"
    assert "sbx-live" in str(exc_run.value)


@pytest.mark.asyncio
async def test_async_exec_and_control_rpc_failed_precondition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class AsyncFailedPreconditionRPC:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def execute_server_stream(self, *_a: Any, **_kw: Any):
            async def _gen():
                if False:
                    yield None
                raise ConnectError(Code.FAILED_PRECONDITION, "The sandbox has been terminated")

            return _gen()

        async def execute_unary(self, *_a: Any, **_kw: Any):
            raise ConnectError(Code.FAILED_PRECONDITION, "The sandbox has been terminated")

        async def close(self) -> None:
            pass

    monkeypatch.setattr("prime_sandboxes.sandbox.ConnectClient", AsyncFailedPreconditionRPC)
    from prime_sandboxes import AsyncSandboxClient
    from prime_sandboxes.rpc_command_session import (
        COMMAND_SESSION_SEND_SIGNAL_RPC_METHOD,
        build_command_session_send_signal_request,
    )

    client = AsyncSandboxClient(api_key="test-key")
    client._auth_cache = _async_fake_auth_cache()
    try:

        async def dead_ctx(_sid: str, **_kw: Any) -> dict[str, Any]:
            return {
                "status": "TERMINATED",
                "error_type": "START_COMMAND_FAILED",
                "error_message": "Start command exited with code 42",
                "exit_code": 42,
                "termination_reason": "start_command_exited",
            }

        client._get_sandbox_error_context = dead_ctx  # type: ignore[method-assign]

        with pytest.raises(SandboxNotRunningError) as exc_exec:
            await client.execute_command("sbx-dead", "echo hi")
        assert exc_exec.value.error_type == "START_COMMAND_FAILED"
        assert exc_exec.value.exit_code == 42

        req = build_command_session_send_signal_request(
            session_uuid="00000000-0000-0000-0000-000000000001",
            signal="terminate",
            signal_uuid="00000000-0000-0000-0000-000000000002",
        )
        with pytest.raises(SandboxNotRunningError) as exc_ctrl:
            await client._execute_process_control_rpc(
                "sbx-dead", req, COMMAND_SESSION_SEND_SIGNAL_RPC_METHOD, 5000, "signal"
            )
        assert exc_ctrl.value.error_type == "START_COMMAND_FAILED"

        async def running_ctx(_sid: str, **_kw: Any) -> dict[str, Any]:
            return {"status": "RUNNING", "error_type": None, "error_message": None}

        client._get_sandbox_error_context = running_ctx  # type: ignore[method-assign]
        with pytest.raises(APIError) as exc_running:
            await client.execute_command("sbx-live", "echo hi")
        assert exc_running.value.code == "failed_precondition"
        assert "sbx-live" in str(exc_running.value)
    finally:
        await client.aclose()


def test_sync_exec_end_event_kill_cause_timeout_raises_command_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = [
        pb.StartResponse(
            event=pb.CommandSessionEvent(
                data=pb.CommandSessionEvent.DataEvent(stdout=b"BEFORE_TIMEOUT\n")
            )
        ),
        pb.StartResponse(
            event=pb.CommandSessionEvent(
                data=pb.CommandSessionEvent.DataEvent(stderr=b"stderr hint\n")
            )
        ),
        pb.StartResponse(
            event=pb.CommandSessionEvent(
                end=pb.CommandSessionEvent.EndEvent(
                    exit_code=137,
                    exited=False,
                    status="timed out",
                    kill_cause=pb.CommandSessionEvent.KILL_CAUSE_TIMEOUT,
                )
            )
        ),
    ]

    class FakeRPC:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def execute_server_stream(self, *_a: Any, **_kw: Any):
            return iter(events)

        def close(self) -> None:
            pass

    monkeypatch.setattr("prime_sandboxes.sandbox.ConnectClientSync", FakeRPC)
    client = SandboxClient(APIClient(api_key="test-key"))
    client._auth_cache = _fake_auth_cache()
    client._get_sandbox_error_context = lambda _sid, **_kw: {  # type: ignore[method-assign]
        "status": "RUNNING",
        "error_type": None,
        "error_message": None,
    }

    with pytest.raises(CommandTimeoutError) as exc_info:
        client.execute_command("sbx-1", "sleep 30", timeout=3)

    assert exc_info.value.stdout == "BEFORE_TIMEOUT\n"
    assert exc_info.value.stderr == "stderr hint\n"
    assert "BEFORE_TIMEOUT" not in str(exc_info.value)


@pytest.mark.asyncio
async def test_async_exec_end_event_timeout_raises_while_process_keeps_cause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = [
        pb.StartResponse(
            event=pb.CommandSessionEvent(
                start=pb.CommandSessionEvent.StartEvent(pid=123, output_replay=False)
            )
        ),
        pb.StartResponse(
            event=pb.CommandSessionEvent(
                data=pb.CommandSessionEvent.DataEvent(stdout=b"BEFORE_TIMEOUT\n")
            )
        ),
        pb.StartResponse(
            event=pb.CommandSessionEvent(
                end=pb.CommandSessionEvent.EndEvent(
                    exit_code=137,
                    exited=False,
                    status="timed out",
                    kill_cause=pb.CommandSessionEvent.KILL_CAUSE_TIMEOUT,
                )
            )
        ),
    ]

    class FakeAsyncRPC:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def execute_server_stream(self, *_a: Any, **_kw: Any):
            async def _gen():
                for ev in events:
                    yield ev

            return _gen()

        async def close(self) -> None:
            pass

    monkeypatch.setattr("prime_sandboxes.sandbox.ConnectClient", FakeAsyncRPC)
    from prime_sandboxes import AsyncSandboxClient
    from prime_sandboxes.process import AsyncSandboxProcess

    client = AsyncSandboxClient(api_key="test-key")
    client._auth_cache = _async_fake_auth_cache()
    try:

        async def running_ctx(_sid: str, **_kw: Any) -> dict[str, Any]:
            return {"status": "RUNNING", "error_type": None, "error_message": None}

        client._get_sandbox_error_context = running_ctx  # type: ignore[method-assign]

        with pytest.raises(CommandTimeoutError) as exc_info:
            await client.execute_command("sbx-1", "sleep 30", timeout=3)

        assert exc_info.value.stdout == "BEFORE_TIMEOUT\n"
        assert "BEFORE_TIMEOUT" not in str(exc_info.value)

        # Lower-level AsyncSandboxProcess still surfaces kill_cause="timeout" without raising
        async def _noop_write(_b: bytes) -> None:
            return None

        async def _noop_signal(_s: Any) -> None:
            return None

        fake_client = FakeAsyncRPC()
        proc = await AsyncSandboxProcess._create(
            fake_client,  # type: ignore[arg-type]
            fake_client.execute_server_stream(),
            _noop_write,
            _noop_signal,
            sandbox_id="sbx-1",
        )
        rc = await proc.wait()
        assert rc == 137
        assert proc.kill_cause == "timeout"
        assert proc.exit_status == "timed out"
        await proc.aclose()
    finally:
        await client.aclose()


def test_error_messages_omit_secrets_and_internal_urls() -> None:
    from prime_sandboxes.core.client import build_api_error_from_response
    from prime_sandboxes.exceptions import CommandTimeoutError

    timeout = CommandTimeoutError("sbx-1", "export TOKEN=hunter2", 5, stdout="hunter2")
    assert "hunter2" not in str(timeout)
    assert timeout.command == "export TOKEN=hunter2"

    url = "https://gw.internal/ns-1/job-1/upload"
    response = httpx.Response(502, text="", request=httpx.Request("POST", url))
    err = build_api_error_from_response(
        response,
        fallback_error=httpx.HTTPStatusError("boom", request=response.request, response=response),
    )
    assert url not in str(err)

    big = httpx.Response(500, text="x" * 5000, request=httpx.Request("GET", url))
    big_err = build_api_error_from_response(big)
    assert len(str(big_err)) < 1000 and len(big_err.body) <= 500
