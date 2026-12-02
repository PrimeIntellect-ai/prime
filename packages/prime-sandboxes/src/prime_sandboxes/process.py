"""Live process handles for VM sandboxes."""

import asyncio
import contextlib
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Literal, cast

from connectrpc.client import ConnectClient
from connectrpc.code import Code
from connectrpc.errors import ConnectError
from google.protobuf.message import Message
from pyqwest import HTTPTransport

from ._connectrpc import raise_if_cancelled
from .core import APIError
from .exceptions import ProcessOutputLostError
from .rpc_command_session import (
    _CommandSessionStartResponseLike,
    is_recoverable_stream_fault,
    parse_command_session_start_event,
)

logger = logging.getLogger(__name__)

_EOF = object()
_EXIT_WAIT_SECONDS = 5
_STREAM_MAX_RECONNECTS = 8
_STREAM_RECONNECT_BACKOFF_SECONDS = 0.5
_STREAM_RECONNECT_MAX_DELAY_SECONDS = 30
# The reconnect budget is per outage, not per process lifetime: a stream that stays
# up this long after re-attaching gets a fresh budget. Must exceed the max delay so
# back-to-back drops within one outage keep counting against the same budget.
_STREAM_RECONNECT_RESET_SECONDS = 120

_WriteStdin = Callable[[bytes], Awaitable[None]]
_SendSignal = Callable[[Literal["terminate", "kill"]], Awaitable[None]]
_ReleaseTransport = Callable[[], None]
# Arguments are whether Start was observed and the last queued output sequence;
# the callee retries Start (create-or-attach) or resumes the existing session.
_Reconnect = Callable[[bool, int], AsyncIterator[Message]]


class _AsyncProcessStream(AsyncIterator[bytes]):
    """One byte stream produced by an :class:`AsyncSandboxProcess`."""

    def __init__(self) -> None:
        self._queue: asyncio.Queue[bytes | BaseException | object] = asyncio.Queue()
        self._closed = False

    def __aiter__(self) -> "_AsyncProcessStream":
        return self

    async def __anext__(self) -> bytes:
        item = await self._queue.get()
        if item is _EOF:
            raise StopAsyncIteration
        if isinstance(item, BaseException):
            raise item
        assert isinstance(item, bytes)
        return item

    def feed(self, data: bytes) -> None:
        if data and not self._closed:
            self._queue.put_nowait(data)

    def fail(self, error: BaseException) -> None:
        if not self._closed:
            self._queue.put_nowait(error)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._queue.put_nowait(_EOF)


class AsyncSandboxProcess:
    """A live command running in a VM sandbox.

    ``stdout`` and ``stderr`` are independent async byte iterators. Stdin stays
    open until the process exits; the VM command-session protocol currently has
    no stdin-EOF operation, so callers should use their application's graceful
    shutdown message or ``terminate()``/``kill()``.
    """

    def __init__(
        self,
        stream_client: ConnectClient,
        stream: AsyncIterator[Message],
        write_stdin: _WriteStdin,
        send_signal: _SendSignal,
        transport: HTTPTransport | None = None,
        reconnect: _Reconnect | None = None,
        release_transport: _ReleaseTransport | None = None,
        session_uuid: str | None = None,
    ) -> None:
        self.stdout = _AsyncProcessStream()
        self.stderr = _AsyncProcessStream()
        self._stream_client = stream_client
        self._stream = stream
        self._transport = transport
        self._release_transport = release_transport
        self._write_stdin = write_stdin
        self._send_process_signal = send_signal
        self._reconnect = reconnect
        self.session_uuid = session_uuid
        """The sandboxd session of this process, for another client to attach to it
        (``AsyncSandboxClient.attach_process``)."""
        self._detaching = False
        self._remote_exited = False
        self._output_sequence = 0
        self._output_replay: bool | None = None
        self._interrupted = False
        self._observed_pid: int | None = None
        self._output_recovery_failed = False
        self._signals_sent: set[Literal["terminate", "kill"]] = set()
        self._closed = False
        self._close_lock = asyncio.Lock()
        loop = asyncio.get_running_loop()
        self._started: asyncio.Future[int] = loop.create_future()
        self._exit: asyncio.Future[int] = loop.create_future()
        # Retrieving a future's exception in a callback prevents an un-awaited
        # failed process from producing a noisy "exception was never retrieved"
        # warning; awaiting the future still raises the same exception.
        self._exit.add_done_callback(
            lambda future: future.exception() if not future.cancelled() else None
        )
        self._pump_task = asyncio.create_task(self._pump())

    @classmethod
    async def _create(
        cls,
        stream_client: ConnectClient,
        stream: AsyncIterator[Message],
        write_stdin: _WriteStdin,
        send_signal: _SendSignal,
        transport: HTTPTransport | None = None,
        reconnect: _Reconnect | None = None,
        release_transport: _ReleaseTransport | None = None,
        session_uuid: str | None = None,
        attached: bool = False,
    ) -> "AsyncSandboxProcess":
        """``attached`` streams a process that outlives this handle (``attach_process``):
        a failed or cancelled attach detaches from it instead of stopping it."""
        process = cls(
            stream_client,
            stream,
            write_stdin,
            send_signal,
            transport,
            reconnect,
            release_transport,
            session_uuid,
        )
        try:
            await asyncio.shield(process._started)
        except asyncio.CancelledError:
            if attached:
                await process.detach()
                raise
            # The Start RPC may already have created the remote process even if
            # its first event has not reached us. Briefly retain the stream so a
            # reported PID can be signalled instead of leaking on cancellation.
            with contextlib.suppress(BaseException):
                await asyncio.wait_for(asyncio.shield(process._started), timeout=5)
            await process.aclose()
            raise
        except BaseException:
            await (process.detach() if attached else process.aclose())
            raise
        return process

    @property
    def pid(self) -> int:
        if not self._started.done() or self._started.cancelled():
            raise RuntimeError("process has not started")
        return self._started.result()

    @property
    def returncode(self) -> int | None:
        if not self._exit.done() or self._exit.cancelled():
            return None
        try:
            return self._exit.result()
        except BaseException:
            return None

    async def write_stdin(self, data: bytes) -> None:
        """Write bytes to the process's standard input."""
        if not data:
            return
        if self._closed or self._remote_exited:
            raise BrokenPipeError("process has exited")
        await self._write_stdin(data)

    async def wait(self) -> int:
        """Wait for the process to exit and return its exit code."""
        return await asyncio.shield(self._exit)

    async def terminate(self) -> None:
        """Send SIGTERM to the process."""
        await self._send_signal("terminate")

    async def kill(self) -> None:
        """Send SIGKILL to the process."""
        await self._send_signal("kill")

    async def _send_signal(self, signal: Literal["terminate", "kill"]) -> None:
        if self._closed or self._remote_exited:
            return
        await self._send_process_signal(signal)
        self._signals_sent.add(signal)

    async def aclose(self) -> None:
        """Stop the process if needed and release its transport."""
        async with self._close_lock:
            if self._closed:
                return

            started = (
                self._started.done()
                and not self._started.cancelled()
                and self._started.exception() is None
            )
            if (
                started or self._observed_pid is not None or self._output_recovery_failed
            ) and not self._remote_exited:
                if "kill" in self._signals_sent:
                    await self._wait_for_exit_event()
                else:
                    terminate_sent = "terminate" in self._signals_sent
                    if not terminate_sent:
                        try:
                            await self.terminate()
                            terminate_sent = True
                        except Exception:
                            pass
                    if terminate_sent:
                        await self._wait_for_exit_event()

                    if not self._remote_exited:
                        try:
                            await self.kill()
                        except Exception:
                            pass
                        else:
                            await self._wait_for_exit_event()

            if not self._pump_task.done():
                self._pump_task.cancel()
            with contextlib.suppress(BaseException):
                await self._pump_task
            if not self._exit.done():
                self._exit.set_exception(
                    APIError("Process closed before its exit status was observed")
                )
            await self._stream_client.close()
            await self._close_transport()
            self._closed = True

    async def detach(self) -> None:
        """Release this handle's stream and transport and leave the process running,
        for a client to attach to it later (``AsyncSandboxClient.attach_process``).
        Unlike ``aclose()``, it sends no signal."""
        async with self._close_lock:
            if self._closed:
                return
            # The cancelled stream surfaces as a dropped stream, which the pump would
            # otherwise re-attach.
            self._detaching = True
            if not self._pump_task.done():
                self._pump_task.cancel()
            with contextlib.suppress(BaseException):
                await self._pump_task
            if not self._exit.done():
                self._exit.set_exception(APIError("Process detached before its exit was observed"))
            await self._stream_client.close()
            await self._close_transport()
            self._closed = True

    async def _close_transport(self) -> None:
        release, self._release_transport = self._release_transport, None
        if release is not None:
            release()
        transport, self._transport = self._transport, None
        if transport is not None:
            with contextlib.suppress(Exception):
                await transport.aclose()

    async def _wait_for_exit_event(self) -> bool:
        if self._remote_exited:
            return True
        if self._exit.done():
            return False
        try:
            await asyncio.wait_for(
                asyncio.shield(self._exit),
                timeout=_EXIT_WAIT_SECONDS,
            )
        except Exception:
            return False
        return self._remote_exited

    def _can_reconnect(self, reconnects: int, error: BaseException | None) -> bool:
        """Whether the stream fault is recoverable and reconnect budget remains."""
        if (
            self._reconnect is None
            or self._remote_exited
            or self._detaching
            or reconnects >= _STREAM_MAX_RECONNECTS
        ):
            return False
        return not isinstance(error, ProcessOutputLostError) and is_recoverable_stream_fault(error)

    async def _aclose_stream(self) -> None:
        close = getattr(self._stream, "aclose", None)
        if close is not None:
            with contextlib.suppress(BaseException):
                await close()

    async def _reconnect_stream(self, reconnects: int, error: BaseException | None) -> None:
        reconnect = self._reconnect
        assert reconnect is not None

        delay = min(
            _STREAM_RECONNECT_BACKOFF_SECONDS * 2 ** (reconnects - 1),
            _STREAM_RECONNECT_MAX_DELAY_SECONDS,
        )
        logger.warning(
            "live process stream dropped (%s); re-attaching %d/%d in %.1fs",
            error or "ended without an exit event",
            reconnects,
            _STREAM_MAX_RECONNECTS,
            delay,
        )
        await self._aclose_stream()
        await asyncio.sleep(delay)
        self._stream = reconnect(self._started.done(), self._output_sequence)

    def _accept_output_event(self, response: Message) -> bool:
        """Validate replay metadata before exposing any bytes or a successful exit."""
        event = cast(_CommandSessionStartResponseLike, response).event
        kind = event.WhichOneof("event")
        if kind == "start":
            pid = int(event.start.pid)
            if self._observed_pid is not None and self._observed_pid != pid:
                raise ProcessOutputLostError("Process identity changed while reconnecting")
            self._observed_pid = pid
            supported = event.start.output_replay
            if (self._interrupted or self._output_replay is True) and not supported:
                raise ProcessOutputLostError(
                    "Process stream interrupted, but sandboxd does not support output replay; "
                    "complete output cannot be guaranteed"
                )
            self._output_replay = supported
        elif kind == "data" and self._output_replay:
            sequence = event.data.sequence
            if sequence == 0 or sequence > self._output_sequence + 1:
                raise ProcessOutputLostError(
                    f"Process output gap: expected sequence {self._output_sequence + 1}, "
                    f"received {sequence}"
                )
            if sequence <= self._output_sequence:
                return False
            self._output_sequence = sequence
        elif kind == "end" and self._output_replay:
            if event.end.output_sequence != self._output_sequence:
                raise ProcessOutputLostError(
                    f"Process exited with missing output: received sequence "
                    f"{self._output_sequence}, final sequence {event.end.output_sequence}"
                )
        return True

    async def _pump(self) -> None:
        ended = False
        reconnects = 0
        last_reconnect = 0.0
        try:
            while not ended:
                error: BaseException | None = None
                try:
                    async for response in self._stream:
                        if not self._accept_output_event(response):
                            continue
                        event = parse_command_session_start_event(response)
                        if event is None:
                            continue
                        kind, value = event
                        if kind == "start":
                            # A re-attached stream re-announces the pid; keep the first.
                            if not self._started.done():
                                self._started.set_result(cast(int, value))
                        elif kind == "stdout":
                            self.stdout.feed(cast(bytes, value))
                        elif kind == "stderr":
                            self.stderr.feed(cast(bytes, value))
                        elif kind == "end":
                            ended = True
                            self._remote_exited = True
                            if not self._started.done():
                                raise APIError("Process ended before reporting its PID")
                            if not self._exit.done():
                                self._exit.set_result(cast(int, value))
                            break
                except asyncio.CancelledError:
                    raise
                except BaseException as stream_error:
                    raise_if_cancelled(stream_error)
                    error = stream_error

                if ended:
                    if error is not None:
                        raise error
                    break
                if time.monotonic() - last_reconnect >= _STREAM_RECONNECT_RESET_SECONDS:
                    reconnects = 0
                if not self._can_reconnect(reconnects, error):
                    if error is not None:
                        raise error
                    raise APIError("Process stream ended without an exit event")

                self._interrupted = True
                if self._output_replay is False:
                    raise ProcessOutputLostError(
                        "Process stream interrupted, but sandboxd does not support output replay; "
                        "complete output cannot be guaranteed"
                    ) from error
                reconnects += 1
                last_reconnect = time.monotonic()
                await self._reconnect_stream(reconnects, error)
        except asyncio.CancelledError:
            raise
        except BaseException as error:
            raise_if_cancelled(error)
            if isinstance(error, ConnectError) and error.code in (
                Code.OUT_OF_RANGE,
                Code.DATA_LOSS,
            ):
                error = ProcessOutputLostError(
                    f"Process output replay unavailable: {error.message}"
                )
            elif isinstance(error, ConnectError):
                cause = error
                error = APIError(f"process stream RPC failed ({error.code.value}): {error.message}")
                error.__cause__ = cause
            # Replay can fail before the first PID is delivered. The session
            # may still be running remotely, so aclose must signal it by UUID.
            if isinstance(error, ProcessOutputLostError):
                self._output_recovery_failed = True
            if not self._started.done():
                self._started.set_exception(error)
            if not self._exit.done():
                self._exit.set_exception(error)
                self.stdout.fail(error)
                self.stderr.fail(error)
        finally:
            self.stdout.close()
            self.stderr.close()
            await self._aclose_stream()
            await self._stream_client.close()
            # Callers that only consume the streams never reach aclose(), so a
            # process-owned transport is released here too once the stream ends.
            await self._close_transport()
