"""Live-process RPCs retry safely via sandboxd's idempotency keys.

Start carries a session_uuid (create-or-attach; see also the Start-retry test in
test_command_transport_selection.py), stdin writes carry an input_uuid
(duplicate applies are acknowledged, not repeated), and signals address the
session by id and carry a signal_uuid (duplicate deliveries are acknowledged,
not repeated), so every transient link fault is retried instead of surfacing.
"""

import asyncio
from typing import Any, cast

import pytest
from conftest import _AsyncFakeCache, _end_event, _start_event, _stdout_event
from connectrpc.code import Code
from connectrpc.errors import ConnectError

from prime_sandboxes._proto.command_session import command_session_pb2 as pb
from prime_sandboxes.core import APIError
from prime_sandboxes.sandbox import AsyncSandboxClient


async def _open_process(monkeypatch, fake_client_factory, command="cat", **kwargs):
    monkeypatch.setattr("prime_sandboxes.process._STREAM_RECONNECT_BACKOFF_SECONDS", 0)
    monkeypatch.setattr("prime_sandboxes.sandbox._PROCESS_CONTROL_RETRY_INITIAL_DELAY", 0)
    monkeypatch.setattr("prime_sandboxes.sandbox.ConnectClient", fake_client_factory)
    client = AsyncSandboxClient(api_key="test-key")
    cast(Any, client)._auth_cache = _AsyncFakeCache()
    return client, await client.open_process("sbx-vm", command, **kwargs)


@pytest.mark.asyncio
async def test_reconnect_selects_session_uuid_and_replays_exit(monkeypatch):
    """A post-PID drop re-attaches by session selector; a missed exit is replayed."""
    connect_selectors = []
    session_uuids = []

    class _FakeConnectClient:
        def __init__(self, _address: str, **_kwargs):
            pass

        def execute_server_stream(self, **kwargs):
            method = kwargs["method"].name

            async def events():
                if method == "Start":
                    session_uuids.append(kwargs["request"].session_uuid)
                    yield _start_event(42, output_replay=True)
                    yield _stdout_event(b"partial\n", sequence=1)
                    raise ConnectError(Code.UNAVAILABLE, "stream dropped")
                assert kwargs["request"].after_sequence == 1
                selector = kwargs["request"].session
                connect_selectors.append((selector.WhichOneof("selector"), selector.session_uuid))
                # The process exited while detached; Connect replays the retained
                # start and end events, mirroring sandboxd since the Connect
                # retained-exit fix in platform PR #4735 (same source as Start replay).
                yield _start_event(42, pb.ConnectResponse, output_replay=True)
                yield _end_event(5, pb.ConnectResponse, output_sequence=1)

            return events()

        async def close(self):
            pass

    client, process = await _open_process(monkeypatch, _FakeConnectClient)
    try:
        assert await process.wait() == 5
        assert connect_selectors == [("session_uuid", session_uuids[0])]
        await process.aclose()
    finally:
        await client.aclose()


@pytest.mark.parametrize(
    ("kwargs", "expected_timeout_ms"),
    [({}, 9_999_999_999), ({"timeout": 60}, 60_000)],
)
@pytest.mark.asyncio
async def test_process_timeout_applies_to_start_and_reconnect(
    monkeypatch, kwargs, expected_timeout_ms
):
    """sandboxd kills the process at Connect-Timeout-Ms, so no timeout means the protocol max."""
    timeouts = []

    class _FakeConnectClient:
        def __init__(self, _address: str, **_kwargs):
            pass

        def execute_server_stream(self, **stream_kwargs):
            method = stream_kwargs["method"].name
            timeouts.append((method, stream_kwargs["timeout_ms"]))

            async def events():
                if method == "Start":
                    yield _start_event(42, output_replay=True)
                    raise ConnectError(Code.UNAVAILABLE, "stream dropped")
                yield _start_event(42, pb.ConnectResponse, output_replay=True)
                yield _end_event(0, pb.ConnectResponse)

            return events()

        async def close(self):
            pass

    client, process = await _open_process(monkeypatch, _FakeConnectClient, **kwargs)
    try:
        assert await process.wait() == 0
        assert timeouts == [("Start", expected_timeout_ms), ("Connect", expected_timeout_ms)]
        await process.aclose()
    finally:
        await client.aclose()


class _ControlFakeConnectClient:
    """Start succeeds; each queued fault is raised by one unary control RPC."""

    def __init__(self):
        self.input_requests = []
        self.signal_requests = []
        self.unary_faults = []
        self.exit_requested = asyncio.Event()

    def execute_server_stream(self, **kwargs):
        assert kwargs["method"].name == "Start"

        async def events():
            yield _start_event(42, output_replay=True)
            await self.exit_requested.wait()
            yield _end_event(0)

        return events()

    async def execute_unary(self, **kwargs):
        request = kwargs["request"]
        if kwargs["method"].name == "SendInput":
            self.input_requests.append(request)
            if self.unary_faults:
                raise self.unary_faults.pop(0)  # response lost after the write applied
            return pb.SendInputResponse()
        assert kwargs["method"].name == "SendSignal"
        self.signal_requests.append(request)
        if self.unary_faults:
            raise self.unary_faults.pop(0)
        self.exit_requested.set()
        return pb.SendSignalResponse()

    async def close(self):
        pass


@pytest.mark.asyncio
async def test_stdin_retry_reuses_input_uuid_and_signal_retry_succeeds(monkeypatch):
    fake = _ControlFakeConnectClient()
    # INTERNAL "Error reading content" exercises the message-marker arm of the
    # transient classifier; DEADLINE_EXCEEDED below exercises the code arm.
    fake.unary_faults = [ConnectError(Code.INTERNAL, "Error reading content")]

    client, process = await _open_process(monkeypatch, lambda *_args, **_kwargs: fake)
    try:
        await process.write_stdin(b"hello\n")

        # The write's fault was ambiguous; the retry reused the input_uuid, so the
        # server could acknowledge a duplicate apply without writing again.
        assert len(fake.input_requests) == 2
        assert fake.input_requests[0].input_uuid
        assert fake.input_requests[0].input_uuid == fake.input_requests[1].input_uuid

        await process.write_stdin(b"world\n")
        input_uuids = {request.input_uuid for request in fake.input_requests}
        assert len(input_uuids) == 2  # a distinct logical write gets a distinct id

        fake.unary_faults = [ConnectError(Code.DEADLINE_EXCEEDED, "deadline")]
        await process.terminate()
        assert len(fake.signal_requests) == 2  # transient fault, retried
        # The retried signal reused the signal_uuid, so the server could
        # acknowledge a duplicate delivery without signaling again.
        assert fake.signal_requests[0].signal_uuid
        assert fake.signal_requests[0].signal_uuid == fake.signal_requests[1].signal_uuid

        assert await process.wait() == 0
        await process.aclose()
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_failed_precondition_control_rpc_is_not_retried(monkeypatch):
    fake = _ControlFakeConnectClient()
    fake.unary_faults = [ConnectError(Code.FAILED_PRECONDITION, "session spec conflict")]

    client, process = await _open_process(monkeypatch, lambda *_args, **_kwargs: fake)
    try:
        with pytest.raises(APIError, match="failed_precondition"):
            await process.write_stdin(b"hello\n")
        assert len(fake.input_requests) == 1  # surfaced immediately, no retry

        await process.terminate()
        assert await process.wait() == 0
        await process.aclose()
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_nowait_writes_keep_order_and_close_stdin_follows_them(monkeypatch):
    fake = _ControlFakeConnectClient()

    client, process = await _open_process(monkeypatch, lambda *_args, **_kwargs: fake)
    try:
        process.write_stdin_nowait(b"one\n")
        process.write_stdin_nowait(b"two\n")
        await process.close_stdin()
        await process.close_stdin()  # idempotent: no second RPC

        inputs = [request.input for request in fake.input_requests]
        assert [i.WhichOneof("input") for i in inputs] == ["stdin", "stdin", "close_stdin"]
        assert [inputs[0].stdin, inputs[1].stdin] == [b"one\n", b"two\n"]
        assert len({request.input_uuid for request in fake.input_requests}) == 3

        with pytest.raises(BrokenPipeError, match="stdin is closed"):
            await process.write_stdin(b"late\n")

        await process.terminate()
        assert await process.wait() == 0
        await process.aclose()
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_failed_nowait_write_fails_later_stdin_calls(monkeypatch):
    fake = _ControlFakeConnectClient()
    fake.unary_faults = [ConnectError(Code.FAILED_PRECONDITION, "stdin not enabled")]

    client, process = await _open_process(monkeypatch, lambda *_args, **_kwargs: fake)
    try:
        process.write_stdin_nowait(b"lost\n")
        with pytest.raises(APIError, match="failed_precondition"):
            await process.write_stdin(b"next\n")
        assert len(fake.input_requests) == 1  # the queued write after it was never sent
        with pytest.raises(APIError, match="failed_precondition"):
            process.write_stdin_nowait(b"again\n")

        await process.terminate()
        assert await process.wait() == 0
        await process.aclose()
    finally:
        await client.aclose()
