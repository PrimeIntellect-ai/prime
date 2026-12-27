"""Readiness waits must not depend on a guest /bin/bash."""

import asyncio
from types import SimpleNamespace

import pytest
from connectrpc.code import Code
from connectrpc.errors import ConnectError

from prime_sandboxes import APIClient, AsyncSandboxClient, SandboxClient
from prime_sandboxes._proto.command_session import command_session_pb2 as pb

_ALPINE_BASH_ERROR = 'resolve command "/bin/bash": stat /bin/bash: no such file or directory'


def _running(sandbox_id: str) -> SimpleNamespace:
    return SimpleNamespace(
        sandbox_id=sandbox_id,
        status="RUNNING",
        error_type=None,
        error_message=None,
        pending_image_build_id=None,
    )


class _AlpineGateway:
    """Gateway that behaves like an alpine:3.21 guest for a bash start request."""

    def __init__(self, *args, **kwargs):
        pass

    def close(self) -> None:
        pass

    def execute_server_stream(self, *, request, method, headers, timeout_ms):
        if getattr(method, "name", "") == "Start":
            spec = getattr(request, "command", None)
            if getattr(spec, "cmd", "") == "/bin/bash":
                raise ConnectError(Code.INVALID_ARGUMENT, _ALPINE_BASH_ERROR)
        return iter(())

    def execute_unary(self, *, request, method, headers, timeout_ms):
        return pb.ListResponse()


def test_wait_for_creation_does_not_require_bash(monkeypatch) -> None:
    client = SandboxClient(APIClient(api_key="test-key"))
    client._auth_cache = SimpleNamespace(
        get_or_refresh=lambda _sandbox_id: {
            "gateway_url": "https://gateway.example.com",
            "user_ns": "ns",
            "job_id": "job",
            "token": "tok",
        }
    )
    client._sandbox_status_batcher = SimpleNamespace(get=_running)
    monkeypatch.setattr("prime_sandboxes.sandbox.ConnectClientSync", _AlpineGateway)

    client.wait_for_creation("sandbox-a", max_attempts=1)


@pytest.mark.asyncio
async def test_wait_for_creation_cancellation_propagates() -> None:
    async def never_respond(_reader, writer) -> None:
        await asyncio.sleep(60)
        writer.close()

    server = await asyncio.start_server(never_respond, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    client = AsyncSandboxClient(api_key="test-key")

    async def auth(_sandbox_id: str) -> dict:
        return {
            "gateway_url": f"http://127.0.0.1:{port}",
            "user_ns": "ns",
            "job_id": "job",
            "token": "tok",
        }

    async def status(sandbox_id: str) -> SimpleNamespace:
        return _running(sandbox_id)

    client._auth_cache = SimpleNamespace(get_or_refresh=auth)
    client._sandbox_status_batcher = SimpleNamespace(get=status)
    task = asyncio.create_task(client.wait_for_creation("sandbox-a", max_attempts=1))
    await asyncio.sleep(0.1)
    task.cancel()
    try:
        with pytest.raises(asyncio.CancelledError):
            await task
        assert task.cancelled()
    finally:
        server.close()
        await client.aclose()


@pytest.mark.asyncio
async def test_wait_for_creation_falls_back_when_list_is_unimplemented(monkeypatch) -> None:
    client = AsyncSandboxClient(api_key="test-key")

    async def auth(_sandbox_id: str) -> dict:
        return {
            "gateway_url": "https://gateway.example.com",
            "user_ns": "ns",
            "job_id": "job",
            "token": "tok",
        }

    async def status(sandbox_id: str) -> SimpleNamespace:
        return _running(sandbox_id)

    client._auth_cache = SimpleNamespace(get_or_refresh=auth)
    client._sandbox_status_batcher = SimpleNamespace(get=status)
    methods: list[str] = []

    class _MissingListGateway(_AlpineGateway):
        async def close(self) -> None:
            pass

        async def execute_unary(self, *, request, method, headers, timeout_ms):
            methods.append(method.name)
            raise ConnectError(Code.UNIMPLEMENTED, "List is not implemented")

        def execute_server_stream(self, *, request, method, headers, timeout_ms):
            methods.append(method.name)
            assert request.command.cmd == "/bin/bash"
            assert list(request.command.args) == ["-c", "echo 'sandbox ready'"]

            async def events():
                yield pb.StartResponse(
                    event=pb.CommandSessionEvent(start=pb.CommandSessionEvent.StartEvent(pid=1))
                )
                yield pb.StartResponse(
                    event=pb.CommandSessionEvent(end=pb.CommandSessionEvent.EndEvent(exit_code=0))
                )

            return events()

    monkeypatch.setattr("prime_sandboxes.sandbox.ConnectClient", _MissingListGateway)
    try:
        await client.wait_for_creation("sandbox-a", max_attempts=1)
    finally:
        await client.aclose()

    assert methods == ["List", "Start"]
