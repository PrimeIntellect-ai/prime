"""Regression tests for APIClient and AsyncAPIClient default request timeouts."""

import asyncio
import socket
import threading
import time
from contextlib import asynccontextmanager, contextmanager
from typing import AsyncIterator, Iterator, List, Tuple

import httpx
import pytest

from prime_sandboxes.core.client import APIClient, APITimeoutError, AsyncAPIClient


@contextmanager
def _silent_tcp_server(
    *, send_partial_headers: bool = False
) -> Iterator[Tuple[int, List[socket.socket]]]:
    """Start a local TCP server that accepts connections and holds them open without finishing."""
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", 0))
    server.listen(16)
    server.settimeout(0.05)
    port = server.getsockname()[1]

    stop = threading.Event()
    accepted: List[socket.socket] = []

    def accept_loop() -> None:
        while not stop.is_set():
            try:
                conn, _ = server.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            accepted.append(conn)
            if send_partial_headers:
                try:
                    conn.settimeout(0.5)
                    conn.recv(4096)
                    conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 10\r\n\r\n")
                except OSError:
                    pass

    thread = threading.Thread(target=accept_loop, daemon=True)
    thread.start()
    try:
        yield port, accepted
    finally:
        stop.set()
        try:
            server.close()
        except OSError:
            pass
        for conn in list(accepted):
            try:
                conn.close()
            except OSError:
                pass
        thread.join(timeout=1.0)


@asynccontextmanager
async def _async_silent_tcp_server(
    *, send_partial_headers: bool = False
) -> AsyncIterator[Tuple[int, List[asyncio.StreamWriter]]]:
    """Start an asyncio TCP server that accepts connections and holds them open."""
    release = asyncio.Event()
    writers: List[asyncio.StreamWriter] = []

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        writers.append(writer)
        try:
            if send_partial_headers:
                await asyncio.wait_for(reader.read(4096), timeout=0.5)
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 10\r\n\r\n")
                await writer.drain()
            await release.wait()
        except (OSError, asyncio.TimeoutError, asyncio.CancelledError):
            pass
        finally:
            writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        yield port, writers
    finally:
        release.set()
        for writer in list(writers):
            writer.close()
        server.close()
        await server.wait_closed()


def _run_with_deadline(fn, *, deadline: float) -> Tuple[BaseException | None, float]:
    """Run a blocking call on a daemon thread so an unbounded hang fails fast in tests."""
    outcome: dict[str, BaseException | None] = {"error": None}
    started = time.monotonic()

    def target() -> None:
        try:
            fn()
        except BaseException as exc:  # noqa: BLE001
            outcome["error"] = exc

    worker = threading.Thread(target=target, daemon=True)
    worker.start()
    worker.join(timeout=deadline)
    elapsed = time.monotonic() - started
    if worker.is_alive():
        pytest.fail(f"Request without explicit timeout hung past {deadline:.2f}s deadline")
    return outcome["error"], elapsed


class TestSyncAPIClientDefaultTimeout:
    """Sync APIClient falls back to its configured httpx timeout when none is passed."""

    @pytest.mark.parametrize(
        ("method", "kwargs"),
        [
            ("GET", {}),
            ("DELETE", {}),
            ("POST", {"json": {"name": "sbx"}}),
            ("POST", {"json": {"name": "sbx"}, "idempotent_post": True}),
            ("GET", {"retries": False}),
        ],
    )
    def test_request_without_timeout_uses_client_default_extension(self, method, kwargs):
        seen: List[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(dict(request.extensions["timeout"]))
            return httpx.Response(200, request=request, json={"ok": True})

        client = APIClient(api_key="test-key")
        configured = client.client.timeout
        client.client = httpx.Client(
            transport=httpx.MockTransport(handler),
            timeout=configured,
        )
        try:
            result = client.request(method, "sandbox/test", **kwargs)
        finally:
            client.client.close()

        assert result == {"ok": True}
        assert seen == [configured.as_dict()]
        assert all(v is not None for v in seen[0].values())

    def test_request_with_explicit_timeout_uses_caller_timeout_extension(self):
        seen: List[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(dict(request.extensions["timeout"]))
            return httpx.Response(200, request=request, json={"ok": True})

        client = APIClient(api_key="test-key")
        client.client = httpx.Client(
            transport=httpx.MockTransport(handler),
            timeout=client.client.timeout,
        )
        try:
            result = client.request("GET", "sandbox/test", timeout=2.5)
        finally:
            client.client.close()

        assert result == {"ok": True}
        assert seen == [{"connect": 2.5, "read": 2.5, "write": 2.5, "pool": 2.5}]

    def test_silent_server_times_out_within_client_default_bound(self):
        with _silent_tcp_server() as (port, accepted):
            client = APIClient(api_key="test-key")
            client.base_url = f"http://127.0.0.1:{port}"
            client.client.close()
            client.client = httpx.Client(timeout=httpx.Timeout(0.15, connect=0.15))
            try:
                error, elapsed = _run_with_deadline(
                    lambda: client.delete("sandbox/test"),
                    deadline=1.5,
                )
            finally:
                client.client.close()

            assert len(accepted) >= 1
            assert isinstance(error, APITimeoutError)
            assert isinstance(error.__cause__, httpx.ReadTimeout)
            assert elapsed < 1.0

    def test_silent_server_honors_explicit_timeout_over_client_default(self):
        with _silent_tcp_server() as (port, accepted):
            client = APIClient(api_key="test-key")
            client.base_url = f"http://127.0.0.1:{port}"
            try:
                error, elapsed = _run_with_deadline(
                    lambda: client.request("GET", "sandbox/test", timeout=0.15),
                    deadline=1.5,
                )
            finally:
                client.client.close()

            assert len(accepted) >= 1
            assert isinstance(error, APITimeoutError)
            assert isinstance(error.__cause__, httpx.ReadTimeout)
            assert elapsed < 1.0

    def test_pool_timeout_uses_client_default_and_triggers_retry_decorator(self, monkeypatch):
        sleeps: List[float] = []
        monkeypatch.setattr(
            APIClient._idempotent_request_with_retry.retry,
            "sleep",
            sleeps.append,
        )

        with _silent_tcp_server(send_partial_headers=True) as (port, _accepted):
            client = APIClient(api_key="test-key")
            client.base_url = f"http://127.0.0.1:{port}"
            client.client.close()
            client.client = httpx.Client(
                timeout=httpx.Timeout(2.0, pool=0.1),
                limits=httpx.Limits(max_connections=1),
            )
            try:
                with client.client.stream("GET", f"{client.base_url}/hold"):
                    error, elapsed = _run_with_deadline(
                        lambda: client.request("GET", "sandbox/test"),
                        deadline=1.5,
                    )
            finally:
                client.client.close()

            assert isinstance(error, APITimeoutError)
            assert isinstance(error.__cause__, httpx.PoolTimeout)
            assert len(sleeps) == 2
            assert elapsed < 1.2


class TestAsyncAPIClientDefaultTimeout:
    """AsyncAPIClient falls back to its configured httpx timeout when none is passed."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("method", "kwargs"),
        [
            ("GET", {}),
            ("DELETE", {}),
            ("POST", {"json": {"name": "sbx"}}),
            ("POST", {"json": {"name": "sbx"}, "idempotent_post": True}),
            ("GET", {"retries": False}),
        ],
    )
    async def test_request_without_timeout_uses_client_default_extension(self, method, kwargs):
        seen: List[dict] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            seen.append(dict(request.extensions["timeout"]))
            return httpx.Response(200, request=request, json={"ok": True})

        client = AsyncAPIClient(api_key="test-key")
        configured = client.client.timeout
        await client.client.aclose()
        client.client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            timeout=configured,
        )
        try:
            result = await client.request(method, "sandbox/test", **kwargs)
        finally:
            await client.aclose()

        assert result == {"ok": True}
        assert seen == [configured.as_dict()]
        assert all(v is not None for v in seen[0].values())

    @pytest.mark.asyncio
    async def test_request_with_explicit_timeout_uses_caller_timeout_extension(self):
        seen: List[dict] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            seen.append(dict(request.extensions["timeout"]))
            return httpx.Response(200, request=request, json={"ok": True})

        client = AsyncAPIClient(api_key="test-key")
        configured = client.client.timeout
        await client.client.aclose()
        client.client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            timeout=configured,
        )
        try:
            result = await client.request("GET", "sandbox/test", timeout=2.5)
        finally:
            await client.aclose()

        assert result == {"ok": True}
        assert seen == [{"connect": 2.5, "read": 2.5, "write": 2.5, "pool": 2.5}]

    @pytest.mark.asyncio
    async def test_silent_server_times_out_within_client_default_bound(self):
        async with _async_silent_tcp_server() as (port, writers):
            client = AsyncAPIClient(api_key="test-key")
            client.base_url = f"http://127.0.0.1:{port}"
            await client.client.aclose()
            client.client = httpx.AsyncClient(timeout=httpx.Timeout(0.15, connect=0.15))
            started = time.monotonic()
            try:
                with pytest.raises(APITimeoutError) as exc_info:
                    await asyncio.wait_for(client.delete("sandbox/test"), timeout=1.5)
            except asyncio.TimeoutError:
                pytest.fail("Async request without explicit timeout hung past 1.50s deadline")
            finally:
                await client.aclose()

            elapsed = time.monotonic() - started
            assert len(writers) >= 1
            assert isinstance(exc_info.value.__cause__, httpx.ReadTimeout)
            assert elapsed < 1.0

    @pytest.mark.asyncio
    async def test_silent_server_honors_explicit_timeout_over_client_default(self):
        async with _async_silent_tcp_server() as (port, writers):
            client = AsyncAPIClient(api_key="test-key")
            client.base_url = f"http://127.0.0.1:{port}"
            started = time.monotonic()
            try:
                with pytest.raises(APITimeoutError) as exc_info:
                    await asyncio.wait_for(
                        client.request("GET", "sandbox/test", timeout=0.15),
                        timeout=1.5,
                    )
            except asyncio.TimeoutError:
                pytest.fail("Async request with explicit timeout hung past 1.50s deadline")
            finally:
                await client.aclose()

            elapsed = time.monotonic() - started
            assert len(writers) >= 1
            assert isinstance(exc_info.value.__cause__, httpx.ReadTimeout)
            assert elapsed < 1.0

    @pytest.mark.asyncio
    async def test_pool_timeout_uses_client_default_and_triggers_retry_decorator(self, monkeypatch):
        sleeps: List[float] = []

        async def record_sleep(delay: float) -> None:
            sleeps.append(delay)

        monkeypatch.setattr(
            AsyncAPIClient._idempotent_request_with_retry.retry,
            "sleep",
            record_sleep,
        )

        async with _async_silent_tcp_server(send_partial_headers=True) as (port, _writers):
            client = AsyncAPIClient(api_key="test-key")
            client.base_url = f"http://127.0.0.1:{port}"
            await client.client.aclose()
            client.client = httpx.AsyncClient(
                timeout=httpx.Timeout(2.0, pool=0.1),
                limits=httpx.Limits(max_connections=1),
            )
            started = time.monotonic()
            try:
                async with client.client.stream("GET", f"{client.base_url}/hold"):
                    try:
                        with pytest.raises(APITimeoutError) as exc_info:
                            await asyncio.wait_for(
                                client.request("GET", "sandbox/test"),
                                timeout=1.5,
                            )
                    except asyncio.TimeoutError:
                        pytest.fail(
                            "Async request waiting on pool without explicit timeout hung past 1.50s"
                        )
            finally:
                await client.aclose()

            elapsed = time.monotonic() - started
            assert isinstance(exc_info.value.__cause__, httpx.PoolTimeout)
            assert len(sleeps) == 2
            assert elapsed < 1.2
