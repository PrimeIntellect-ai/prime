"""execute_command survives stream drops; uploads survive mid-response connection drops.

execute_command runs as an idempotent command session: Start carries a
session_uuid, a drop before the StartEvent re-sends Start (attach, not a second
spawn), and a drop after it re-attaches with Connect from the last output
sequence, so sandboxd's replay fills in what was missed.
"""

from typing import Any, cast

import httpx
import pytest
from conftest import _AsyncFakeCache, _auth_payload, _end_event, _start_event, _stdout_event
from connectrpc.code import Code
from connectrpc.errors import ConnectError

from prime_sandboxes._proto.command_session import command_session_pb2 as pb
from prime_sandboxes.core import APIError
from prime_sandboxes.core.client import APIClient
from prime_sandboxes.exceptions import ProcessOutputLostError
from prime_sandboxes.sandbox import AsyncSandboxClient, SandboxClient


class _SyncFakeCache:
    def get_or_refresh(self, _sandbox_id: str):
        return _auth_payload()


def _sync_client(monkeypatch, fake_client) -> SandboxClient:
    monkeypatch.setattr("prime_sandboxes.sandbox._EXEC_REATTACH_BACKOFF_SECONDS", 0)
    monkeypatch.setattr("prime_sandboxes.sandbox.ConnectClientSync", fake_client)
    client = SandboxClient(APIClient(api_key="test-key"))
    cast(Any, client)._auth_cache = _SyncFakeCache()
    return client


@pytest.mark.asyncio
async def test_drop_after_start_reattaches_from_last_sequence(monkeypatch):
    calls = []
    ping_intervals = []

    class _FakeConnectClient:
        def __init__(self, _address: str, **_kwargs):
            pass

        def execute_server_stream(self, **kwargs):
            ping_intervals.append(kwargs["headers"].get("Keepalive-Ping-Interval"))
            method, request = kwargs["method"].name, kwargs["request"]
            calls.append((method, request))

            async def events():
                if method == "Start":
                    yield _start_event(42, output_replay=True)
                    yield _stdout_event(b"a", sequence=1)
                    raise ConnectError(Code.INTERNAL, "stream reset")
                # Replay resends sequence 1, which must not be duplicated.
                yield _start_event(42, pb.ConnectResponse, output_replay=True)
                yield _stdout_event(b"a", pb.ConnectResponse, sequence=1)
                yield _stdout_event(b"b", pb.ConnectResponse, sequence=2)
                yield _end_event(3, pb.ConnectResponse, output_sequence=2)

            return events()

        async def close(self):
            pass

    monkeypatch.setattr("prime_sandboxes.sandbox._EXEC_REATTACH_BACKOFF_SECONDS", 0)
    monkeypatch.setattr("prime_sandboxes.sandbox.ConnectClient", _FakeConnectClient)
    client = AsyncSandboxClient(api_key="test-key")
    cast(Any, client)._auth_cache = _AsyncFakeCache()
    try:
        result = await client.execute_command("sbx", "long-job")
    finally:
        await client.aclose()

    assert ping_intervals == ["20", "20"]
    assert (result.stdout, result.exit_code) == ("ab", 3)
    (start_method, start), (connect_method, connect) = calls
    assert (start_method, connect_method) == ("Start", "Connect")
    assert start.session_uuid and start.HasField("after_sequence")
    assert connect.session.session_uuid == start.session_uuid
    assert connect.after_sequence == 1


def test_drop_before_start_resends_identical_start(monkeypatch):
    requests = []
    ping_intervals = []

    class _FakeConnectClient:
        def __init__(self, _address: str, **_kwargs):
            pass

        def execute_server_stream(self, **kwargs):
            ping_intervals.append(kwargs["headers"].get("Keepalive-Ping-Interval"))
            requests.append((kwargs["method"].name, kwargs["request"]))
            if len(requests) == 1:
                raise ConnectError(Code.UNAVAILABLE, "upstream connect error")
            return iter([_start_event(7, output_replay=True), _end_event(0)])

        def close(self):
            pass

    result = _sync_client(monkeypatch, _FakeConnectClient).execute_command("sbx", "true")

    assert ping_intervals == ["20", "20"]
    assert result.exit_code == 0
    assert [method for method, _ in requests] == ["Start", "Start"]
    assert requests[0][1] == requests[1][1]


def test_drop_without_replay_support_reports_lost_output(monkeypatch):
    class _FakeConnectClient:
        def __init__(self, _address: str, **_kwargs):
            pass

        def execute_server_stream(self, **_kwargs):
            def events():
                yield _start_event(7, output_replay=False)
                yield _stdout_event(b"partial")
                raise ConnectError(Code.INTERNAL, "stream reset")

            return events()

        def close(self):
            pass

    with pytest.raises(ProcessOutputLostError):
        _sync_client(monkeypatch, _FakeConnectClient).execute_command("sbx", "true")


@pytest.mark.parametrize("code", [Code.PERMISSION_DENIED, Code.RESOURCE_EXHAUSTED])
def test_definitive_errors_are_not_reattached(monkeypatch, code):
    attempts = []

    class _FakeConnectClient:
        def __init__(self, _address: str, **_kwargs):
            pass

        def execute_server_stream(self, **_kwargs):
            attempts.append(1)
            raise ConnectError(code, "no")

        def close(self):
            pass

    with pytest.raises(APIError, match=f"Connect RPC failed \\({code.value}\\)"):
        _sync_client(monkeypatch, _FakeConnectClient).execute_command("sbx", "true")
    assert len(attempts) == 1


def test_reattach_budget_is_bounded(monkeypatch):
    attempts = []

    class _FakeConnectClient:
        def __init__(self, _address: str, **_kwargs):
            pass

        def execute_server_stream(self, **_kwargs):
            attempts.append(1)
            raise ConnectError(Code.INTERNAL, "stream reset")

        def close(self):
            pass

    with pytest.raises(APIError, match="Connect RPC failed \\(internal\\)"):
        _sync_client(monkeypatch, _FakeConnectClient).execute_command("sbx", "true")
    assert len(attempts) == 9  # the first attempt plus 8 re-attaches


def test_upload_retries_connection_dropped_mid_response(monkeypatch):
    posts = []

    def fake_post(url, headers, timeout, json=None, files=None, params=None):
        posts.append(params)
        request = httpx.Request("POST", url)
        if len(posts) == 1:
            raise httpx.ReadError("connection reset", request=request)
        body = {
            "success": True,
            "path": params["path"],
            "size": 2,
            "timestamp": "2026-01-01T00:00:00Z",
        }
        return httpx.Response(200, json=body, request=request)

    monkeypatch.setattr("prime_sandboxes.sandbox.RETRY_409_BASE_DELAY", 0)
    client = SandboxClient(APIClient(api_key="test-key"))
    cast(Any, client)._auth_cache = _SyncFakeCache()
    cast(Any, client)._gateway_post = fake_post

    result = client.upload_bytes("sbx", "/tmp/x", b"hi", "x")

    assert result.path == "/tmp/x"
    assert len(posts) == 2
