"""Tests for command transport selection: every exec goes over Connect RPC."""

import asyncio
from datetime import datetime, timedelta, timezone
from typing import Any, cast

import pytest
from connectrpc.code import Code
from connectrpc.errors import ConnectError

from prime_sandboxes._connectrpc import GOOGLE_PROTOBUF_BINARY_CODEC
from prime_sandboxes._proto.command_session import command_session_pb2
from prime_sandboxes.core.client import APIClient
from prime_sandboxes.models import CommandResponse
from prime_sandboxes.sandbox import AsyncSandboxClient, SandboxClient


def _auth_payload():
    return {
        "gateway_url": "https://gateway.example.com",
        "user_ns": "ns",
        "job_id": "job",
        "token": "tok",
        "expires_at": (datetime.now(timezone.utc) + timedelta(minutes=30)).isoformat(),
    }


class _FakeCache:
    def get_or_refresh(self, _sandbox_id: str):
        return _auth_payload()


class _AsyncFakeCache:
    async def get_or_refresh(self, _sandbox_id: str):
        return _auth_payload()


@pytest.mark.parametrize("user", [None, "ubuntu"])
def test_sync_execute_command_uses_connect(user):
    client = SandboxClient(APIClient(api_key="test-key"))
    cast(Any, client)._auth_cache = _FakeCache()

    called = {"connect": False}

    def _connect(*_args, **_kwargs):
        called["connect"] = True
        assert _kwargs["user"] == user
        return CommandResponse(stdout="ok", stderr="", exit_code=0)

    client_any = cast(Any, client)
    client_any._execute_command_connect_rpc = _connect

    result = client.execute_command("sbx-gpu", "echo hi", user=user)

    assert called["connect"]
    assert result.exit_code == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("user", [None, "ubuntu"])
async def test_async_execute_command_uses_connect(user):
    client = AsyncSandboxClient(api_key="test-key")
    cast(Any, client)._auth_cache = _AsyncFakeCache()

    called = {"connect": False}

    async def _connect(*_args, **_kwargs):
        called["connect"] = True
        assert _kwargs["user"] == user
        return CommandResponse(stdout="ok", stderr="", exit_code=0)

    client_any = cast(Any, client)
    client_any._execute_command_connect_rpc = _connect

    try:
        result = await client.execute_command("sbx-gpu", "echo hi", user=user)

        assert called["connect"]
        assert result.exit_code == 0
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_async_open_process_streams_vm_command_session(monkeypatch):
    calls = []
    client_init_kwargs = {}
    start_kwargs = {}
    input_written = asyncio.Event()
    terminated = asyncio.Event()

    class _FakeConnectClient:
        def __init__(self, address: str, **kwargs):
            self.address = address
            client_init_kwargs.update(kwargs)

        def execute_server_stream(self, **kwargs):
            start_kwargs.update(kwargs)
            calls.append((kwargs["method"].name, kwargs["request"]))
            start_response = getattr(command_session_pb2, "StartResponse")
            command_session_event = getattr(command_session_pb2, "CommandSessionEvent")

            async def events():
                yield start_response(
                    event=command_session_event(start=command_session_event.StartEvent(pid=42))
                )
                yield start_response(
                    event=command_session_event(
                        data=command_session_event.DataEvent(stdout=b"hello\n")
                    )
                )
                yield start_response(
                    event=command_session_event(
                        data=command_session_event.DataEvent(stderr=b"warn\n")
                    )
                )
                await input_written.wait()
                await terminated.wait()
                yield start_response(
                    event=command_session_event(
                        end=command_session_event.EndEvent(
                            exit_code=7,
                            exited=True,
                            status="exit",
                        )
                    )
                )

            return events()

        async def execute_unary(self, **kwargs):
            calls.append((kwargs["method"].name, kwargs["request"]))
            if kwargs["method"].name == "SendInput":
                input_written.set()
            elif kwargs["method"].name == "SendSignal":
                terminated.set()
            response_type = getattr(command_session_pb2, f"{kwargs['method'].name}Response")
            return response_type()

        async def close(self):
            return None

    monkeypatch.setattr("prime_sandboxes.sandbox.ConnectClient", _FakeConnectClient)

    client = AsyncSandboxClient(api_key="test-key")
    cast(Any, client)._auth_cache = _AsyncFakeCache()
    try:
        process = await client.open_process(
            "sbx-vm",
            "cat",
            working_dir="/workspace",
            env={"KEY": "value"},
            user="ubuntu",
        )
        await process.write_stdin(b"input\n")
        await process.terminate()
        stdout = [chunk async for chunk in process.stdout]
        stderr = [chunk async for chunk in process.stderr]

        assert process.pid == 42
        assert await process.wait() == 7
        assert process.returncode == 7
        assert stdout == [b"hello\n"]
        assert stderr == [b"warn\n"]
        assert [name for name, _ in calls] == ["Start", "SendInput", "SendSignal"]
        assert calls[0][1].stdin is True
        assert start_kwargs["timeout_ms"] == 9_999_999_999
        assert client_init_kwargs["codec"] is GOOGLE_PROTOBUF_BINARY_CODEC
        assert client_init_kwargs["send_compression"] is None
        assert calls[0][1].command.user == "ubuntu"
        assert calls[0][1].command.cwd == "/workspace"
        assert calls[0][1].command.envs == {"KEY": "value"}
        session_uuid = calls[0][1].session_uuid
        assert session_uuid  # Start carries the client-generated idempotency key
        assert calls[1][1].session.session_uuid == session_uuid
        assert calls[1][1].input.stdin == b"input\n"
        assert calls[1][1].input_uuid  # each stdin write carries its own idempotency key
        assert calls[2][1].session.session_uuid == session_uuid
        assert calls[2][1].signal == command_session_pb2.SIGNAL_SIGTERM
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_process_recovery_retries_start_and_refreshes_rejected_auth(monkeypatch):
    start_requests = []
    retry_tokens = []

    class _RejectedTokenCache:
        def __init__(self):
            self.invalidations = 0

        async def get_or_refresh(self, _sandbox_id: str):
            auth = _auth_payload()
            auth["token"] = "stale" if self.invalidations == 0 else "fresh"
            return auth

        async def invalidate(self, _sandbox_id: str):
            self.invalidations += 1

    class _FakeConnectClient:
        def __init__(self, _address: str, **_kwargs):
            pass

        def execute_server_stream(self, **kwargs):
            assert kwargs["method"].name == "Start"
            start_requests.append(kwargs["request"])
            attempt = len(start_requests)
            token = kwargs["headers"]["Authorization"]
            if attempt > 1:
                retry_tokens.append(token)

            async def events():
                if attempt == 1:
                    raise ConnectError(Code.UNAVAILABLE, "stream dropped")
                if token == "Bearer stale":
                    raise ConnectError(Code.UNAUTHENTICATED, "expired token")
                yield command_session_pb2.StartResponse(
                    event=command_session_pb2.CommandSessionEvent(
                        start=command_session_pb2.CommandSessionEvent.StartEvent(
                            pid=42, output_replay=True
                        )
                    )
                )
                yield command_session_pb2.StartResponse(
                    event=command_session_pb2.CommandSessionEvent(
                        end=command_session_pb2.CommandSessionEvent.EndEvent(exit_code=0)
                    )
                )

            return events()

        async def close(self):
            pass

    monkeypatch.setattr("prime_sandboxes.sandbox.ConnectClient", _FakeConnectClient)
    monkeypatch.setattr("prime_sandboxes.process._STREAM_RECONNECT_BACKOFF_SECONDS", 0)

    client = AsyncSandboxClient(api_key="test-key")
    cache = _RejectedTokenCache()
    cast(Any, client)._auth_cache = cache
    try:
        process = await client.open_process("sbx-vm", "sleep 1", user="ubuntu")

        assert await process.wait() == 0
        # The PID was never observed, so recovery re-issues Start; the shared
        # session_uuid turns the retries into create-or-attach instead of respawns.
        assert len(start_requests) == 3
        assert len({request.session_uuid for request in start_requests}) == 1
        assert all(request.command.user == "ubuntu" for request in start_requests)
        assert start_requests[0].session_uuid
        assert retry_tokens == ["Bearer stale", "Bearer fresh"]
        assert cache.invalidations == 1
        await process.aclose()
    finally:
        await client.aclose()


def test_sync_connect_execution_collects_stdout_stderr(monkeypatch):
    client_init_kwargs = {}

    class _FakeConnectClient:
        def __init__(self, address: str, **kwargs):
            self.address = address
            client_init_kwargs.update(kwargs)

        def execute_server_stream(self, **_kwargs):
            start_response = getattr(command_session_pb2, "StartResponse")
            command_session_event = getattr(command_session_pb2, "CommandSessionEvent")

            for chunk in [b"hello \xf0\x9f", b"\x92\x80\n"]:
                yield start_response(
                    event=command_session_event(data=command_session_event.DataEvent(stdout=chunk))
                )
            for chunk in [b"warn \xe2", b"\x82\xac\xff\n"]:
                yield start_response(
                    event=command_session_event(data=command_session_event.DataEvent(stderr=chunk))
                )
            yield start_response(
                event=command_session_event(
                    end=command_session_event.EndEvent(
                        exit_code=7,
                        exited=True,
                        status="exit",
                    )
                )
            )

        def close(self):
            return None

    monkeypatch.setattr("prime_sandboxes.sandbox.ConnectClientSync", _FakeConnectClient)

    client = SandboxClient(APIClient(api_key="test-key"))
    cast(Any, client)._auth_cache = _FakeCache()
    result = client._execute_command_connect_rpc(
        sandbox_id="sbx-gpu",
        command="echo hi",
    )

    assert result.stdout == "hello 💀\n"
    assert result.stderr == "warn €�\n"
    assert result.exit_code == 7
    assert client_init_kwargs["codec"] is GOOGLE_PROTOBUF_BINARY_CODEC
    assert client_init_kwargs["send_compression"] is None


@pytest.mark.asyncio
async def test_async_connect_execution_collects_split_utf8(monkeypatch):
    class _FakeConnectClient:
        def __init__(self, _address: str, **_kwargs):
            pass

        def execute_server_stream(self, **_kwargs):
            event_type = command_session_pb2.CommandSessionEvent

            async def events():
                for chunk in [b"\xf0\x9f", b"\x92\x80"]:
                    yield command_session_pb2.StartResponse(
                        event=event_type(data=event_type.DataEvent(stdout=chunk))
                    )
                for chunk in [b"\xe2", b"\x82\xac"]:
                    yield command_session_pb2.StartResponse(
                        event=event_type(data=event_type.DataEvent(stderr=chunk))
                    )
                yield command_session_pb2.StartResponse(
                    event=event_type(end=event_type.EndEvent(exit_code=0))
                )

            return events()

        async def close(self):
            pass

    monkeypatch.setattr("prime_sandboxes.sandbox.ConnectClient", _FakeConnectClient)
    client = AsyncSandboxClient(api_key="test-key")
    cast(Any, client)._auth_cache = _AsyncFakeCache()
    try:
        result = await client.execute_command("sbx-gpu", "echo hi")
        assert result.stdout == "💀"
        assert result.stderr == "€"
        assert result.exit_code == 0
    finally:
        await client.aclose()


def test_sync_connect_execution_maps_deadline_to_timeout(monkeypatch):
    class _FakeConnectClient:
        def __init__(self, _address: str, **_kwargs):
            pass

        def execute_server_stream(self, **_kwargs):
            raise ConnectError(Code.DEADLINE_EXCEEDED, "deadline")

        def close(self):
            return None

    monkeypatch.setattr("prime_sandboxes.sandbox.ConnectClientSync", _FakeConnectClient)

    client = SandboxClient(APIClient(api_key="test-key"))
    cast(Any, client)._auth_cache = _FakeCache()
    cast(Any, client)._get_sandbox_error_context = lambda sandbox_id, **_kw: {
        "status": "RUNNING",
        "error_type": None,
        "error_message": None,
    }

    with pytest.raises(Exception) as exc_info:
        client._execute_command_connect_rpc(
            sandbox_id="sbx-gpu",
            command="sleep 100",
            timeout=2,
        )

    assert "timed out" in str(exc_info.value).lower()


@pytest.mark.asyncio
async def test_native_sessions_and_controls_share_bounded_command_pool(monkeypatch):
    """Long-lived streams reserve pool slots through exit, with control RPC headroom."""
    from conftest import _end_event, _start_event

    from prime_sandboxes.sandbox import _CommandTransportPool

    active = {}
    controls = []

    class FakeConnectClient:
        def __init__(self, address, **kwargs):
            self.http_client = kwargs["http_client"]

        def execute_server_stream(self, **kwargs):
            request = kwargs["request"]
            exited = asyncio.Event()
            active[request.session_uuid] = (self.http_client, exited)

            async def events():
                yield _start_event(42, output_replay=True)
                await exited.wait()
                yield _end_event(0)

            return events()

        async def execute_unary(self, **kwargs):
            request = kwargs["request"]
            owner, exited = active[request.session.session_uuid]
            assert any(self.http_client is slot[0] for slot in client._command_pool._slots)
            controls.append(kwargs["method"].name)
            if kwargs["method"].name == "SendSignal":
                exited.set()
            return getattr(command_session_pb2, kwargs["method"].name + "Response")()

        async def close(self):
            pass

    monkeypatch.setattr("prime_sandboxes.sandbox.ConnectClient", FakeConnectClient)
    client = AsyncSandboxClient(api_key="test-key")
    cast(Any, client)._auth_cache = _AsyncFakeCache()
    client._command_pool = _CommandTransportPool(object)
    try:
        processes = await asyncio.gather(
            *(client.open_process(f"sandbox-{i}", "cat") for i in range(181))
        )
        assert [slot[1] for slot in client._command_pool._slots] == [90, 90, 1]
        await asyncio.gather(*(p.write_stdin(b"input") for p in processes))
        await asyncio.gather(*(p.terminate() for p in processes))
        assert await asyncio.gather(*(p.wait() for p in processes)) == [0] * 181
        await asyncio.gather(*(p.aclose() for p in processes))
        assert [slot[1] for slot in client._command_pool._slots] == [0, 0, 0]
        assert controls.count("SendInput") == controls.count("SendSignal") == 181
        # Command churn reuses a released slot rather than allocating another transport.
        process = await client.open_process("next-sandbox", "cat")
        assert [slot[1] for slot in client._command_pool._slots] == [1, 0, 0]
        await process.aclose()
        assert [slot[1] for slot in client._command_pool._slots] == [0, 0, 0]
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_native_pool_lease_released_on_stream_construction_error(monkeypatch):
    """Synchronous RPC setup failure must not reserve a connection slot forever."""
    from prime_sandboxes.sandbox import _CommandTransportPool

    class BrokenConnectClient:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("cannot construct stream")

    monkeypatch.setattr("prime_sandboxes.sandbox.ConnectClient", BrokenConnectClient)
    client = AsyncSandboxClient(api_key="test-key")
    cast(Any, client)._auth_cache = _AsyncFakeCache()
    client._command_pool = _CommandTransportPool(object)
    try:
        with pytest.raises(RuntimeError, match="cannot construct stream"):
            await client.open_process("sandbox", "cat")
        assert [slot[1] for slot in client._command_pool._slots] == [0]
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_plaintext_sessions_and_controls_share_one_client(monkeypatch):
    """Direct LAN processes reuse one client, so they reuse authorized connections."""
    from conftest import _end_event, _start_event

    seen = []
    stdin_written = asyncio.Event()

    class FakeConnectClient:
        def __init__(self, address, **kwargs):
            seen.append(kwargs["http_client"])

        def execute_server_stream(self, **kwargs):
            stdin_written.clear()

            async def events():
                yield _start_event(42, output_replay=True)
                await stdin_written.wait()
                yield _end_event(0)

            return events()

        async def execute_unary(self, **kwargs):
            stdin_written.set()
            return getattr(command_session_pb2, kwargs["method"].name + "Response")()

        async def close(self):
            pass

    class PlaintextCache:
        async def get_or_refresh(self, _sandbox_id: str):
            return {**_auth_payload(), "gateway_url": "http://job.sandbox.internal:49983"}

    monkeypatch.setattr("prime_sandboxes.sandbox.ConnectClient", FakeConnectClient)
    client = AsyncSandboxClient(api_key="test-key")
    cast(Any, client)._auth_cache = PlaintextCache()
    try:
        for _ in range(2):
            process = await client.open_process("sandbox", "cat")
            await process.write_stdin(b"input")
            assert await process.wait() == 0
            await process.aclose()
    finally:
        await client.aclose()

    assert len(seen) == 4
    assert seen[0] is not None and all(http_client is seen[0] for http_client in seen)
    assert client._command_pool._slots == []


def _connect_frame(flags: int, payload: bytes) -> bytes:
    return bytes([flags]) + len(payload).to_bytes(4, "big") + payload


def _http_chunk(data: bytes) -> bytes:
    return f"{len(data):x}\r\n".encode() + data + b"\r\n"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["open_process", "execute_command"])
async def test_plaintext_commands_reuse_one_connection(mode):
    """Sequential direct LAN commands reuse one HTTP/1.1 connection even when
    Connect's end-of-stream frame arrives in a later write than the end event."""
    from conftest import _end_event, _start_event

    accepted = 0
    events = _connect_frame(0, _start_event(42, output_replay=True).SerializeToString())
    events += _connect_frame(0, _end_event(0).SerializeToString())

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        nonlocal accepted
        accepted += 1
        try:
            while True:
                head = (await reader.readuntil(b"\r\n\r\n")).decode("latin-1").lower()
                if "transfer-encoding: chunked" in head:
                    while size := int((await reader.readline()).split(b";")[0], 16):
                        await reader.readexactly(size + 2)
                    await reader.readline()
                else:
                    length = [h for h in head.splitlines() if h.startswith("content-length:")]
                    await reader.readexactly(int(length[0].split(":")[1]) if length else 0)
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/connect+proto\r\n"
                    b"Transfer-Encoding: chunked\r\n\r\n" + _http_chunk(events)
                )
                await writer.drain()
                await asyncio.sleep(0.01)
                writer.write(_http_chunk(_connect_frame(2, b"{}")) + b"0\r\n\r\n")
                await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]

    class LocalCache:
        async def get_or_refresh(self, _sandbox_id: str):
            return {**_auth_payload(), "gateway_url": f"http://127.0.0.1:{port}"}

    client = AsyncSandboxClient(api_key="test-key")
    cast(Any, client)._auth_cache = LocalCache()
    try:
        for _ in range(5):
            if mode == "open_process":
                process = await client.open_process("sandbox", "true")
                assert await process.wait() == 0
                await process.aclose()
            else:
                assert (await client.execute_command("sandbox", "true")).exit_code == 0
    finally:
        await client.aclose()
        server.close()

    assert accepted == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["open_process", "execute_command"])
async def test_stream_that_never_ends_after_exit_is_abandoned(monkeypatch, mode):
    """A stream left open after its end event cannot hold up the result or aclose()."""
    from conftest import _end_event, _start_event

    class FakeConnectClient:
        def __init__(self, _address, **_kwargs):
            pass

        def execute_server_stream(self, **_kwargs):
            async def events():
                yield _start_event(42, output_replay=True)
                yield _end_event(0)
                await asyncio.Event().wait()

            return events()

        async def close(self):
            pass

    monkeypatch.setattr("prime_sandboxes._connectrpc.STREAM_DRAIN_SECONDS", 0.05)
    monkeypatch.setattr("prime_sandboxes.sandbox.ConnectClient", FakeConnectClient)
    client = AsyncSandboxClient(api_key="test-key")
    cast(Any, client)._auth_cache = _AsyncFakeCache()
    try:
        if mode == "open_process":
            process = await client.open_process("sandbox", "true")
            assert await process.wait() == 0
            await asyncio.wait_for(process.aclose(), 1)
        else:
            result = await asyncio.wait_for(client.execute_command("sandbox", "true"), 1)
            assert result.exit_code == 0
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_blocked_stdin_cannot_starve_kill(monkeypatch):
    """Full streaming and blocked-input connections must leave kill admissible."""
    from conftest import _end_event, _start_event

    from prime_sandboxes.sandbox import _CommandTransportPool

    active = {}
    all_inputs_started = asyncio.Event()
    unblock_inputs = asyncio.Event()
    input_clients = []
    signal_clients = []

    class FakeConnectClient:
        def __init__(self, address, **kwargs):
            self.http_client = kwargs["http_client"]

        def execute_server_stream(self, **kwargs):
            exited = asyncio.Event()
            active[kwargs["request"].session_uuid] = exited

            async def events():
                yield _start_event(42, output_replay=True)
                await exited.wait()
                yield _end_event(0)

            return events()

        async def execute_unary(self, **kwargs):
            if kwargs["method"].name == "SendInput":
                input_clients.append(self.http_client)
                if len(input_clients) == 90:
                    all_inputs_started.set()
                await unblock_inputs.wait()
            else:
                signal_clients.append(self.http_client)
                unblock_inputs.set()
                active[kwargs["request"].session.session_uuid].set()
            return getattr(command_session_pb2, kwargs["method"].name + "Response")()

        async def close(self):
            pass

    monkeypatch.setattr("prime_sandboxes.sandbox.ConnectClient", FakeConnectClient)
    client = AsyncSandboxClient(api_key="test-key")
    cast(Any, client)._auth_cache = _AsyncFakeCache()
    client._command_pool = _CommandTransportPool(object)
    processes = []
    writes = []
    try:
        processes = await asyncio.gather(
            *(client.open_process(f"sandbox-{i}", "sleep 60") for i in range(90))
        )
        writes = [asyncio.create_task(p.write_stdin(b"large blocked write")) for p in processes]
        await asyncio.wait_for(all_inputs_started.wait(), timeout=1)
        assert [slot[1] for slot in client._command_pool._slots] == [90, 90]
        await asyncio.wait_for(processes[0].kill(), timeout=1)
        assert signal_clients[0] is not input_clients[0]
        assert len(client._command_pool._slots) == 3
        await asyncio.gather(*writes)
        await asyncio.gather(*(p.aclose() for p in processes))
        assert all(slot[1] == 0 for slot in client._command_pool._slots)
    finally:
        unblock_inputs.set()
        await asyncio.gather(*writes, return_exceptions=True)
        await asyncio.gather(*(p.aclose() for p in processes), return_exceptions=True)
        await client.aclose()
