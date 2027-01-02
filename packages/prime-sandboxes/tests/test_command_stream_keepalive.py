"""Command-session streams request application-level keepalives on every attempt."""

from typing import Any, cast

import pytest
from conftest import _AsyncFakeCache, _auth_payload, _end_event, _start_event, _stdout_event
from connectrpc.code import Code
from connectrpc.errors import ConnectError

from prime_sandboxes._proto.command_session import command_session_pb2 as pb
from prime_sandboxes.core.client import APIClient
from prime_sandboxes.sandbox import AsyncSandboxClient, SandboxClient


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["sync_exec", "async_exec", "open", "attach"])
async def test_keepalive_on_every_command_stream(monkeypatch, operation):
    calls = []
    attaching = operation == "attach"

    def events(**kwargs):
        method = kwargs["method"].name
        request = kwargs["request"]
        calls.append((method, kwargs["headers"].copy()))
        response_type = pb.StartResponse if method == "Start" else pb.ConnectResponse

        if len(calls) == 1:
            # Drop before the server announces the PID (retry Start or Connect).
            raise ConnectError(Code.UNAVAILABLE, "stream dropped")

        yield _start_event(42, response_type, output_replay=True)
        if method == "Start":
            yield _stdout_event(b"first", response_type, sequence=1)
            yield response_type(
                event=pb.CommandSessionEvent(keepalive=pb.CommandSessionEvent.KeepAlive())
            )
            # Drop after the PID and one output event (resume with Connect).
            raise ConnectError(Code.UNAVAILABLE, "stream dropped")

        sequence = 0 if attaching else 1
        assert request.after_sequence == sequence
        yield response_type(
            event=pb.CommandSessionEvent(keepalive=pb.CommandSessionEvent.KeepAlive())
        )
        yield _stdout_event(b"last", response_type, sequence=sequence + 1)
        yield _end_event(0, response_type, output_sequence=sequence + 1)

    class SyncFakeCache:
        def get_or_refresh(self, _sandbox_id):
            return _auth_payload()

    class SyncRPC:
        def __init__(self, _address, **_kwargs):
            pass

        def execute_server_stream(self, **kwargs):
            return events(**kwargs)

        def close(self):
            pass

    class AsyncRPC:
        def __init__(self, _address, **_kwargs):
            pass

        async def execute_server_stream(self, **kwargs):
            for event in events(**kwargs):
                yield event

        async def close(self):
            pass

    monkeypatch.setattr("prime_sandboxes.sandbox.ConnectClientSync", SyncRPC)
    monkeypatch.setattr("prime_sandboxes.sandbox.ConnectClient", AsyncRPC)
    monkeypatch.setattr("prime_sandboxes.sandbox._EXEC_REATTACH_BACKOFF_SECONDS", 0)
    monkeypatch.setattr("prime_sandboxes.process._STREAM_RECONNECT_BACKOFF_SECONDS", 0)

    if operation == "sync_exec":
        sync_client = SandboxClient(APIClient(api_key="test-key"))
        cast(Any, sync_client)._auth_cache = SyncFakeCache()
        result = sync_client.execute_command("sbx", "long-job")
        assert (result.stdout, result.exit_code) == ("firstlast", 0)
    else:
        client = AsyncSandboxClient(api_key="test-key")
        cast(Any, client)._auth_cache = _AsyncFakeCache()
        try:
            if operation == "async_exec":
                result = await client.execute_command("sbx", "long-job")
                assert (result.stdout, result.exit_code) == ("firstlast", 0)
            else:
                process = (
                    await client.attach_process("sbx", "session-1")
                    if attaching
                    else await client.open_process("sbx", "long-job")
                )
                output = b"".join([chunk async for chunk in process.stdout])
                assert await process.wait() == 0
                assert output == (b"last" if attaching else b"firstlast")
                await process.aclose()
        finally:
            await client.aclose()

    expected_methods = ["Connect", "Connect"] if attaching else ["Start", "Start", "Connect"]
    assert [method for method, _ in calls] == expected_methods
    for method, headers in calls:
        assert headers == {"Authorization": "Bearer tok", "Keepalive-Ping-Interval": "20"}, method
