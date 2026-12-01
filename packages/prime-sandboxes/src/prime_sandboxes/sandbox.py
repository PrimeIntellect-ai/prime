"""Sandbox client implementations."""

import asyncio
import contextlib
import functools
import json
import math
import os
import re
import shlex
import sys
import tempfile
import threading
import time
import uuid
import weakref
from collections import OrderedDict, deque
from collections.abc import AsyncIterator, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import (
    Any,
    Awaitable,
    Callable,
    Dict,
    Generic,
    Hashable,
    List,
    Literal,
    NoReturn,
    Optional,
    Tuple,
    TypeVar,
)

import aiofiles
import certifi
import httpx
from connectrpc.client import ConnectClient, ConnectClientSync
from connectrpc.code import Code
from connectrpc.errors import ConnectError
from connectrpc.method import MethodInfo
from google.protobuf.message import Message
from pyqwest import Client as HTTPClient
from pyqwest import HTTPTransport, HTTPVersion, SyncHTTPTransport
from pyqwest import SyncClient as SyncHTTPClient
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    stop_after_delay,
    wait_exponential,
    wait_random_exponential,
)

from ._connectrpc import GOOGLE_PROTOBUF_BINARY_CODEC, raise_if_cancelled
from ._polling import (
    CHECKPOINT_POLL_FAST_DELAY,
    CHECKPOINT_POLL_FAST_WINDOW,
    _checkpoint_poll_delay,
    _creation_poll_delay,
    _jittered_poll_delay,
)
from .core import APIClient, APIError, AsyncAPIClient
from .core.client import _RateLimitAwareWait
from .exceptions import (
    BatchStatusUnsupportedError,
    CommandTimeoutError,
    DownloadTimeoutError,
    SandboxDiskFullError,
    SandboxFileNotFoundError,
    SandboxFileTooLargeError,
    SandboxImagePullError,
    SandboxNotRunningError,
    SandboxOOMError,
    SandboxTimeoutError,
    UploadTimeoutError,
)
from .models import (
    BackgroundJob,
    BackgroundJobStatus,
    BackgroundJobStatusSnapshot,
    BatchBackgroundJobStatusResponse,
    BatchCheckpointResponse,
    BatchSandboxStatusResponse,
    BulkDeleteSandboxRequest,
    BulkDeleteSandboxResponse,
    CheckpointStorage,
    CommandResponse,
    CreateSandboxRequest,
    DeleteSandboxCheckpointsResponse,
    EgressPolicyStatus,
    FileUploadResponse,
    HeaderRule,
    LanNetwork,
    LanNetworkCheckpoint,
    LanNetworkMember,
    LanNetworkResume,
    LanRule,
    LocalhostForward,
    PausedSandbox,
    ReadFileResponse,
    Sandbox,
    SandboxCheckpoint,
    SandboxListResponse,
    SandboxLogsResponse,
    SandboxStatusSnapshot,
    SSHSession,
    validate_egress_lists,
    validate_header_rules,
)
from .process import AsyncSandboxProcess
from .rpc_command_session import (
    COMMAND_SESSION_CONNECT_RPC_METHOD,
    COMMAND_SESSION_SEND_INPUT_RPC_METHOD,
    COMMAND_SESSION_SEND_SIGNAL_RPC_METHOD,
    COMMAND_SESSION_START_RPC_METHOD,
    build_command_session_connect_request,
    build_command_session_send_input_request,
    build_command_session_send_signal_request,
    build_command_session_start_request,
    collect_command_session_start_event,
    is_transient_control_fault,
)
from .volumes import AsyncVolumes, Volumes

# Connection-level errors: request never reached the server, so retry is safe
# for any HTTP method (including non-idempotent POSTs).
# Note: ReadTimeout / ReadError are NOT in this tuple because they occur after
# the server has (at least partially) started responding — meaning the request
# was already processed and a retry would duplicate side effects on POST.
GATEWAY_CONNECTION_RETRYABLE_EXCEPTIONS = (
    httpx.RemoteProtocolError,  # Server disconnected unexpectedly
    httpx.ConnectError,  # Connection refused/failed
    httpx.PoolTimeout,  # No connection available in pool
)

# sandboxd kills a live process when its Connect-Timeout-Ms expires. A process
# with no timeout is bounded only by the sandbox lifetime, but connectrpc-python
# cancels a server stream before its first event when no timeout is supplied,
# so send the largest value the Connect protocol allows (10 digits, ~115 days).
_LIVE_PROCESS_NO_TIMEOUT_MS = 9_999_999_999
_PROCESS_INPUT_TIMEOUT_MS = 30_000
_PROCESS_SIGNAL_TIMEOUT_MS = 10_000
_LIVE_PROCESS_TCP_KEEPALIVE_SECONDS = 15.0
_LIVE_PROCESS_POOL_IDLE_TIMEOUT_SECONDS = 300.0

# Live-process control RPC retry budget (see _execute_process_control_rpc).
# Worst-case retry horizon: 3 attempts x the 30s stdin RPC timeout plus
# 0.5s + 1s backoff ~= 91.5s. sandboxd's idempotency window must exceed it
# (invariant 4 in the platform's sandboxd-idempotency context doc).
_PROCESS_CONTROL_RPC_ATTEMPTS = 3
_PROCESS_CONTROL_RETRY_INITIAL_DELAY = 0.5
_BACKGROUND_JOB_LAUNCH_ATTEMPTS = 3
_BACKGROUND_JOB_LAUNCH_BACKOFF_SECONDS = 0.5
# The platform retries a failed LAN push from its scheduled status sweep.
_LAN_SYNC_TIMEOUT_SECONDS = 120.0
_LAN_SYNC_POLL_SECONDS = 2.0


# A memory restore continues the paused guest, so its shape comes from the paused
# sandbox; the server refuses these fields when they differ from it.
_MEMORY_RESTORE_SHAPE = ("cpu_cores", "memory_gb", "gpu_count", "gpu_type")

# A pause's checkpoint carries its memory from FROZEN on; waiting for DURABLE
# would add the snapshot upload to the paused source's downtime.
_PAUSE_RESTORABLE_STATES = ("FROZEN", "DURABLE")


def _validate_timeout(timeout_seconds: float) -> None:
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be finite and greater than zero")


def _validate_fork_arguments(
    with_memory: bool,
    cpu_cores: Optional[float],
    memory_gb: Optional[float],
    timeout_seconds: float,
) -> None:
    """Reject arguments a fork cannot honour before it issues any request."""
    _validate_timeout(timeout_seconds)
    if with_memory and (cpu_cores is not None or memory_gb is not None):
        raise ValueError(
            "cpu_cores and memory_gb cannot be used with with_memory=True: "
            "a memory fork keeps the paused sandbox's shape"
        )


def _omit_unset_memory_shape(request: CreateSandboxRequest, payload: Dict[str, Any]) -> None:
    """Drop the shape defaults a memory restore must take from the paused sandbox,
    keeping only the fields the caller set explicitly."""
    if request.restore_memory:
        for field in _MEMORY_RESTORE_SHAPE:
            if field not in request.model_fields_set:
                payload.pop(field, None)


def _lan_rules_payload(rules: List[LanRule]) -> List[Dict[str, Any]]:
    return [r.model_dump(by_alias=True, exclude_none=True) for r in rules]


def _created_with_lan_rules(network: LanNetwork, rules: List[LanRule]) -> bool:
    """Whether the platform stored ``rules`` at creation. One from before rules on
    create ignores them and gives the network its default rules instead. Allow rules
    have no order, so neither do the compared lists."""

    def key(rule: LanRule) -> Any:
        return rule.from_, rule.to, tuple(sorted(set(rule.ports or ())))

    return sorted(map(key, network.rules)) == sorted(map(key, rules))


def _ignored_lan_rules(network_id: str, deleted: bool) -> APIError:
    outcome = "it was deleted" if deleted else "deleting it failed, so delete it yourself"
    return APIError(
        f"the platform ignored LAN network {network_id}'s rules at creation and "
        f"{outcome}; create it without rules and set them with set_lan_rules"
    )


_BACKGROUND_JOB_LAUNCH_TIMEOUT_SECONDS = 30
_SANDBOX_ERROR_CONTEXT_TIMEOUT_SECONDS = 10.0

_RequestMessage = TypeVar("_RequestMessage", bound=Message)
_ResponseMessage = TypeVar("_ResponseMessage", bound=Message)
_BatchKey = TypeVar("_BatchKey", bound=Hashable)
_BatchValue = TypeVar("_BatchValue")


@dataclass(frozen=True)
class _BatchItemError:
    """An error for one key in an otherwise successful transport batch."""

    error: Exception


class _BatcherClosedError(RuntimeError):
    """Raised when a lookup is interrupted by client shutdown."""


class _SyncPollLease:
    def __init__(self, registry: "_SyncPollLeaseRegistry", sandbox_id: str) -> None:
        self._registry = registry
        self.sandbox_id = sandbox_id
        self._released = False

    def release(self) -> None:
        if not self._released:
            self._released = True
            self._registry._release(self.sandbox_id)


class _SyncPollLeaseRegistry:
    """Coordinate sandbox-scoped sync operations with deletion."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._active: Dict[str, int] = {}
        self._draining: set[str] = set()

    def acquire(self, sandbox_id: str) -> _SyncPollLease:
        return self.acquire_many([sandbox_id])[0]

    def check_admission(self, sandbox_id: str) -> None:
        with self._condition:
            if sandbox_id in self._draining:
                raise APIError(f"Sandbox {sandbox_id} is being deleted")

    def acquire_many(self, sandbox_ids: List[str]) -> List[_SyncPollLease]:
        scopes = list(dict.fromkeys(sandbox_ids))
        with self._condition:
            blocked = next((scope for scope in scopes if scope in self._draining), None)
            if blocked is not None:
                raise APIError(f"Sandbox {blocked} is being deleted")
            for scope in scopes:
                self._active[scope] = self._active.get(scope, 0) + 1
        return [_SyncPollLease(self, scope) for scope in scopes]

    def _release(self, sandbox_id: str) -> None:
        with self._condition:
            remaining = self._active[sandbox_id] - 1
            if remaining:
                self._active[sandbox_id] = remaining
            else:
                del self._active[sandbox_id]
            self._condition.notify_all()

    def start_drain(self, sandbox_ids: List[str]) -> List[str]:
        scopes = list(dict.fromkeys(sandbox_ids))
        with self._condition:
            while any(scope in self._draining for scope in scopes):
                self._condition.wait()
            self._draining.update(scopes)
            self._condition.notify_all()
        return scopes

    def wait_for_drain(self, sandbox_ids: List[str]) -> None:
        with self._condition:
            while any(self._active.get(scope, 0) for scope in sandbox_ids):
                self._condition.wait()

    def begin_drain(self, sandbox_ids: List[str]) -> List[str]:
        scopes = self.start_drain(sandbox_ids)
        try:
            self.wait_for_drain(scopes)
        except BaseException:
            self.end_drain(scopes)
            raise
        return scopes

    def end_drain(self, sandbox_ids: List[str]) -> None:
        with self._condition:
            self._draining.difference_update(sandbox_ids)
            self._condition.notify_all()


class _AsyncPollLease:
    def __init__(self, registry: "_AsyncPollLeaseRegistry", sandbox_id: str) -> None:
        self._registry = registry
        self.sandbox_id = sandbox_id
        self._released = False

    def release(self) -> None:
        if not self._released:
            self._released = True
            self._registry._release(self.sandbox_id)


class _AsyncPollLeaseRegistry:
    """Coordinate sandbox-scoped async operations, deletion, and shutdown."""

    def __init__(self) -> None:
        self._active: Dict[str, int] = {}
        self._draining: set[str] = set()
        self._closing = False
        self._changed = asyncio.Event()

    def acquire(self, sandbox_id: str) -> _AsyncPollLease:
        return self.acquire_many([sandbox_id])[0]

    def check_admission(self, sandbox_id: str) -> None:
        if self._closing:
            raise _BatcherClosedError("Sandbox client is closing")
        if sandbox_id in self._draining:
            raise APIError(f"Sandbox {sandbox_id} is being deleted")

    def acquire_many(self, sandbox_ids: List[str]) -> List[_AsyncPollLease]:
        scopes = list(dict.fromkeys(sandbox_ids))
        if self._closing:
            raise _BatcherClosedError("Sandbox client is closing")
        blocked = next((scope for scope in scopes if scope in self._draining), None)
        if blocked is not None:
            raise APIError(f"Sandbox {blocked} is being deleted")
        for scope in scopes:
            self._active[scope] = self._active.get(scope, 0) + 1
        return [_AsyncPollLease(self, scope) for scope in scopes]

    def _notify_changed(self) -> None:
        changed = self._changed
        self._changed = asyncio.Event()
        changed.set()

    def _release(self, sandbox_id: str) -> None:
        remaining = self._active[sandbox_id] - 1
        if remaining:
            self._active[sandbox_id] = remaining
        else:
            del self._active[sandbox_id]
        self._notify_changed()

    async def start_drain(self, sandbox_ids: List[str]) -> List[str]:
        scopes = list(dict.fromkeys(sandbox_ids))
        if self._closing:
            raise _BatcherClosedError("Sandbox client is closing")
        while any(scope in self._draining for scope in scopes):
            changed = self._changed
            await changed.wait()
            if self._closing:
                raise _BatcherClosedError("Sandbox client is closing")
        self._draining.update(scopes)
        self._notify_changed()
        return scopes

    async def wait_for_drain(self, sandbox_ids: List[str]) -> None:
        while any(self._active.get(scope, 0) for scope in sandbox_ids):
            changed = self._changed
            await changed.wait()

    async def begin_drain(self, sandbox_ids: List[str]) -> List[str]:
        scopes = await self.start_drain(sandbox_ids)
        try:
            await self.wait_for_drain(scopes)
        except BaseException:
            self.end_drain(scopes)
            raise
        return scopes

    def end_drain(self, sandbox_ids: List[str]) -> None:
        self._draining.difference_update(sandbox_ids)
        self._notify_changed()

    def begin_close(self) -> None:
        self._closing = True
        self._notify_changed()

    async def wait_for_idle(self) -> None:
        while self._active:
            changed = self._changed
            await changed.wait()


@functools.lru_cache(maxsize=1)
def _ca_bundle() -> bytes:
    with open(certifi.where(), "rb") as ca_file:
        return ca_file.read()


def _canonical_uuid_key() -> str:
    """Mint one idempotency key; sandboxd rejects non-canonical UUID spellings."""
    return str(uuid.uuid4())


def _live_process_transport() -> HTTPTransport:
    # A bare HTTPTransport carries no trust roots on some pyqwest versions
    # (only the default singleton does), so pass certifi's bundle explicitly.
    return HTTPTransport(
        tls_ca_cert=_ca_bundle(),
        tcp_keepalive_interval=_LIVE_PROCESS_TCP_KEEPALIVE_SECONDS,
        pool_idle_timeout=_LIVE_PROCESS_POOL_IDLE_TIMEOUT_SECONDS,
    )


# The gateway caps concurrent HTTP/2 streams per connection (100 behind Google's
# front end), and pyqwest before 0.12 keeps every request to a host on one
# connection whatever the cap, so past it further commands queue client-side until
# their deadline. Each command transport therefore carries at most this many
# streams, and the pool opens another transport (connection) when all are full.
_COMMAND_STREAMS_PER_TRANSPORT = 90

_PooledClient = TypeVar("_PooledClient")


def _is_tls_gateway(base_url: str) -> bool:
    return base_url.startswith("https://")


def _command_transport() -> HTTPTransport:
    # Pinned HTTP/2: under ALPN a burst on a cold transport races the upgrade and
    # fails requests with "ALPN upgraded to HTTP/2". Plaintext gateways (local
    # stacks) bypass the pool, since pinned HTTP/2 there would mean h2c.
    return HTTPTransport(tls_ca_cert=_ca_bundle(), http_version=HTTPVersion.HTTP2)


def _sync_command_transport() -> SyncHTTPTransport:
    return SyncHTTPTransport(tls_ca_cert=_ca_bundle(), http_version=HTTPVersion.HTTP2)


class _CommandTransportPool(Generic[_PooledClient]):
    """Command-stream HTTP clients, each leased to at most a fixed number of streams."""

    def __init__(self, new_client: Callable[[], _PooledClient]) -> None:
        self._new_client = new_client
        # Transports are kept for the client's lifetime, bounded by peak
        # concurrency / limit; idle connections close via pool_idle_timeout.
        self._slots: List[List[Any]] = []  # [client, in-flight streams]
        self._lock = threading.Lock()

    @contextlib.contextmanager
    def lease(self) -> Iterator[_PooledClient]:
        with self._lock:
            slot = next(
                (s for s in self._slots if s[1] < _COMMAND_STREAMS_PER_TRANSPORT),
                None,
            )
            if slot is None:
                slot = [self._new_client(), 0]
                self._slots.append(slot)
            slot[1] += 1
        try:
            yield slot[0]
        finally:
            with self._lock:
                slot[1] -= 1


def _lease_command_client(
    pool: _CommandTransportPool[_PooledClient],
    leases: contextlib.ExitStack,
    base_url: str,
) -> Optional[_PooledClient]:
    """Lease a pooled command client for TLS gateways; plaintext uses the default."""
    if not _is_tls_gateway(base_url):
        return None
    return leases.enter_context(pool.lease())


def _network_update_payload(
    allow: Optional[List[str]],
    deny: Optional[List[str]],
    rules: Optional[Dict[str, HeaderRule]] = None,
) -> Dict[str, Any]:
    """Build the full-replacement egress policy payload.

    The caller supplies the allow/deny selection and the header rules together;
    rules left as None are part of the replacement and clear any stored rules.
    """
    if (allow is None) == (deny is None):
        raise ValueError("exactly one of allow or deny must be provided")

    entries = list(allow if allow is not None else deny or [])
    if not entries:
        raise ValueError("allow or deny must contain at least one destination")
    payload: Dict[str, Any]
    if "*" in entries:
        if entries != ["*"]:
            raise ValueError("'*' must be the only destination")
        payload = (
            {"allowlist": None, "denylist": []}
            if allow is not None
            else {"allowlist": [], "denylist": None}
        )
    else:
        allowlist = entries if allow is not None else None
        denylist = entries if deny is not None else None
        validate_egress_lists(allowlist, denylist)
        payload = {"allowlist": allowlist, "denylist": denylist}

    canonical_rules = validate_header_rules(rules)
    if canonical_rules is not None:
        payload["rules"] = {host: rule.model_dump() for host, rule in canonical_rules.items()}
    return payload


# Response-read failures: the server may have already processed the request
# (TCP connection dropped mid-response body). Only safe to retry on idempotent
# methods (GET/HEAD/PUT/DELETE), where a duplicate request is a no-op.
# ReadTimeout is STILL excluded even for idempotent methods — we can't
# distinguish "server hanging" from "server mid-processing", and retrying a
# hung request compounds load on an already-stressed server instead of
# recovering. ReadError (TCP reset / connection drop during read) is different:
# the connection is definitively gone, so retrying doesn't pile on.
GATEWAY_IDEMPOTENT_RETRYABLE_EXCEPTIONS = GATEWAY_CONNECTION_RETRYABLE_EXCEPTIONS + (
    httpx.ReadError,  # TCP connection broken while reading response
)

READ_FILE_RETRYABLE_EXCEPTIONS = GATEWAY_IDEMPOTENT_RETRYABLE_EXCEPTIONS + (
    httpx.ConnectTimeout,  # Timed out before the request reached the gateway
    httpx.ReadTimeout,  # Timed out waiting for an idempotent read response
)

# Retryable HTTP 5xx status codes (e.g. Cloudflare 524 timeout, server errors)
RETRYABLE_5XX_STATUSES = frozenset({500, 502, 503, 504, 524})

# Max retries for transient 409 errors
MAX_409_RETRIES = 4
RETRY_409_BASE_DELAY = 0.25  # 250ms, 500ms, 1000ms, 2000ms with exponential backoff
MAX_GATEWAY_ATTEMPTS = MAX_409_RETRIES + 1

# Refresh cached gateway auth this many seconds before its reported expiry.
AUTH_REFRESH_MARGIN_SECONDS = 60
AUTH_CACHE_WRITE_INTERVAL_SECONDS = 1.0

# Max bytes of stdout/stderr returned per background-job status check
JOB_OUTPUT_TAIL_BYTES = 10 * 1024 * 1024

# Keep a batch of simultaneously completed jobs from turning into a burst of
# gateway connections. Output reads share this client-wide limit and each job
# gets one deadline for its sequential stdout/stderr retrieval.
MAX_CONCURRENT_BACKGROUND_JOB_OUTPUT_READS = 20
BACKGROUND_JOB_OUTPUT_FETCH_TIMEOUT_SECONDS = 45.0
MAX_PENDING_BACKGROUND_JOB_OUTPUTS = 200
BACKGROUND_JOB_OUTPUT_CACHE_BYTES = 64 * 1024 * 1024

# Platform batch-status contracts cap one request at 100 identifiers. Concurrent
# single-item waits are collected briefly so callers share a request without
# adding a persistent worker to the client lifecycle.
MAX_STATUS_BATCH_SIZE = 100
MAX_CONCURRENT_BACKGROUND_JOB_PROBES = 20
STATUS_BATCH_WINDOW_SECONDS = 0.025

# Background-job completion polling starts with the caller-selected interval,
# then backs off after each non-terminal status to reduce load from older jobs.
BACKGROUND_JOB_POLL_MAX_DELAY = 20.0
BACKGROUND_JOB_POLL_BACKOFF_FACTOR = 1.5

# Legacy fixed schedule (1s for the first 5 polls, then 2s) that `max_attempts`
# used to describe. Retained only to derive the same wall-clock budget.
_LEGACY_FAST_POLLS = 5


@dataclass
class _SyncBatchEntry(Generic[_BatchKey, _BatchValue]):
    key: _BatchKey
    lease: _SyncPollLease
    waiters: List[Future[_BatchValue]]


class _SyncRequestBatcher(Generic[_BatchKey, _BatchValue]):
    """Coalesce concurrent sync lookups into bounded calls."""

    def __init__(
        self,
        fetch: Callable[[List[_BatchKey]], Dict[_BatchKey, _BatchValue | _BatchItemError]],
        sandbox_id_for_key: Callable[[_BatchKey], str],
        leases: _SyncPollLeaseRegistry,
    ) -> None:
        self._fetch = fetch
        self._sandbox_id_for_key = sandbox_id_for_key
        self._leases = leases
        self._lock = threading.Lock()
        self._pending: Dict[_BatchKey, _SyncBatchEntry[_BatchKey, _BatchValue]] = {}
        self._dispatching = False

    def get(self, key: _BatchKey) -> _BatchValue:
        """Return one result, sharing a batch with concurrent callers."""
        future: Future[_BatchValue] = Future()
        lease = self._leases.acquire(self._sandbox_id_for_key(key))
        redundant_lease: Optional[_SyncPollLease] = None
        with self._lock:
            entry = self._pending.get(key)
            if entry is None:
                self._pending[key] = _SyncBatchEntry(key, lease, [future])
            else:
                entry.waiters.append(future)
                redundant_lease = lease
            leader = not self._dispatching
            if leader:
                self._dispatching = True

        if redundant_lease is not None:
            redundant_lease.release()
        if leader:
            time.sleep(STATUS_BATCH_WINDOW_SECONDS)
            self._dispatch()

        return future.result()

    def _dispatch(self) -> None:
        """Drain all currently pending lookups in bounded chunks."""
        while True:
            with self._lock:
                keys = list(self._pending)[:MAX_STATUS_BATCH_SIZE]
                if not keys:
                    self._dispatching = False
                    return
                entries = {key: self._pending.pop(key) for key in keys}

            try:
                results = self._fetch(keys)
            except BaseException as exc:
                for entry in entries.values():
                    for waiter in entry.waiters:
                        if not waiter.done():
                            waiter.set_exception(exc)
                    entry.lease.release()
                if not isinstance(exc, Exception):
                    raise
                continue

            for key, entry in entries.items():
                if key not in results:
                    exc = APIError(f"Batch status response omitted {key!r}")
                    for waiter in entry.waiters:
                        if not waiter.done():
                            waiter.set_exception(exc)
                    entry.lease.release()
                    continue
                result = results[key]
                if isinstance(result, _BatchItemError):
                    for waiter in entry.waiters:
                        if not waiter.done():
                            waiter.set_exception(result.error)
                    entry.lease.release()
                    continue
                for waiter in entry.waiters:
                    if not waiter.done():
                        waiter.set_result(result)
                entry.lease.release()


class _AsyncBatchEntry(Generic[_BatchKey, _BatchValue]):
    def __init__(
        self,
        key: _BatchKey,
        lease: _AsyncPollLease,
        waiter: asyncio.Future[_BatchValue],
    ) -> None:
        self.key = key
        self.lease = lease
        self.waiters = [waiter]
        self.batch: Optional[_AsyncBatch[_BatchKey, _BatchValue]] = None


class _AsyncBatch(Generic[_BatchKey, _BatchValue]):
    def __init__(self, entries: List[_AsyncBatchEntry[_BatchKey, _BatchValue]]) -> None:
        self.entries = entries
        self.fetch_task: Optional[asyncio.Task[Dict[_BatchKey, _BatchValue | _BatchItemError]]] = (
            None
        )
        self.done = asyncio.Event()

    def has_waiters(self) -> bool:
        return any(entry.waiters for entry in self.entries)


class _AsyncRequestBatcher(Generic[_BatchKey, _BatchValue]):
    """Coalesce concurrent async lookups into bounded calls."""

    def __init__(
        self,
        fetch: Callable[
            [List[_BatchKey]],
            Awaitable[Dict[_BatchKey, _BatchValue | _BatchItemError]],
        ],
        sandbox_id_for_key: Callable[[_BatchKey], str],
        leases: _AsyncPollLeaseRegistry,
    ) -> None:
        self._fetch = fetch
        self._sandbox_id_for_key = sandbox_id_for_key
        self._leases = leases
        self._pending: Dict[_BatchKey, _AsyncBatchEntry[_BatchKey, _BatchValue]] = {}
        self._dispatch_task: Optional[asyncio.Task[None]] = None
        self._active_batch: Optional[_AsyncBatch[_BatchKey, _BatchValue]] = None
        self._closed = False
        self._close_task: Optional[asyncio.Task[None]] = None

    def _fail_pending(self, error: Exception) -> None:
        pending = list(self._pending.values())
        self._pending.clear()
        for entry in pending:
            for waiter in entry.waiters:
                if not waiter.done():
                    waiter.set_exception(error)
            entry.waiters.clear()
            entry.lease.release()

    def _start_dispatch(self) -> None:
        task = asyncio.create_task(self._dispatch())
        self._dispatch_task = task
        task.add_done_callback(self._dispatch_done)

    def _dispatch_done(self, task: asyncio.Task[None]) -> None:
        # A task cancelled before its coroutine starts never executes its
        # ``finally`` block, so settle pending work from the completion hook.
        if self._dispatch_task is not task:
            return
        self._dispatch_task = None
        if task.cancelled():
            self._fail_pending(
                _BatcherClosedError("Request batcher is closed")
                if self._closed
                else RuntimeError("Request batch dispatch cancelled")
            )
            return
        error = task.exception()
        if error is not None:
            self._fail_pending(
                error if isinstance(error, Exception) else RuntimeError("Request batch aborted")
            )
            return
        if self._pending and not self._closed:
            self._start_dispatch()

    async def get(self, key: _BatchKey) -> _BatchValue:
        """Return one result, sharing a batch with concurrent callers."""
        if self._closed:
            raise _BatcherClosedError("Request batcher is closed")
        future = asyncio.get_running_loop().create_future()
        lease = self._leases.acquire(self._sandbox_id_for_key(key))
        entry = self._pending.get(key)
        if entry is None:
            entry = _AsyncBatchEntry(key, lease, future)
            self._pending[key] = entry
        else:
            entry.waiters.append(future)
            lease.release()
        if self._dispatch_task is None:
            self._start_dispatch()
        try:
            return await asyncio.shield(future)
        except asyncio.CancelledError:
            await self._cancel_waiter(entry, future)
            raise

    async def _cancel_waiter(
        self,
        entry: _AsyncBatchEntry[_BatchKey, _BatchValue],
        future: asyncio.Future[_BatchValue],
    ) -> None:
        if future in entry.waiters:
            entry.waiters.remove(future)
        if not future.done():
            future.cancel()

        if entry.batch is None:
            if not entry.waiters and self._pending.get(entry.key) is entry:
                del self._pending[entry.key]
                entry.lease.release()
            return

        batch = entry.batch
        fetch_task = batch.fetch_task
        if batch.has_waiters() or fetch_task is None or fetch_task.done():
            return

        fetch_task.cancel()
        completion = asyncio.create_task(batch.done.wait())
        while not completion.done():
            try:
                await asyncio.shield(completion)
            except asyncio.CancelledError:
                pass

    def _finish_batch(
        self,
        batch: _AsyncBatch[_BatchKey, _BatchValue],
        results: Optional[Dict[_BatchKey, _BatchValue | _BatchItemError]],
        error: Optional[BaseException],
    ) -> None:
        for entry in batch.entries:
            if error is not None:
                for waiter in entry.waiters:
                    if waiter.done():
                        continue
                    if isinstance(error, asyncio.CancelledError):
                        if self._closed:
                            waiter.set_exception(_BatcherClosedError("Request batcher is closed"))
                        else:
                            waiter.cancel()
                    elif isinstance(error, Exception):
                        waiter.set_exception(error)
                    else:
                        waiter.set_exception(RuntimeError("Request batch dispatch aborted"))
            elif results is not None and entry.key not in results:
                exc = APIError(f"Batch status response omitted {entry.key!r}")
                for waiter in entry.waiters:
                    if not waiter.done():
                        waiter.set_exception(exc)
            elif results is not None:
                result = results[entry.key]
                for waiter in entry.waiters:
                    if waiter.done():
                        continue
                    if isinstance(result, _BatchItemError):
                        waiter.set_exception(result.error)
                    else:
                        waiter.set_result(result)
            entry.waiters.clear()
            entry.lease.release()
        batch.done.set()

    async def _dispatch(self) -> None:
        """Drain all currently pending lookups in bounded chunks."""
        try:
            await asyncio.sleep(STATUS_BATCH_WINDOW_SECONDS)
            while self._pending and not self._closed:
                keys = list(self._pending)[:MAX_STATUS_BATCH_SIZE]
                entries = [self._pending.pop(key) for key in keys]
                batch = _AsyncBatch(entries)
                self._active_batch = batch
                for entry in entries:
                    entry.batch = batch
                batch.fetch_task = asyncio.create_task(self._fetch(keys))
                results: Optional[Dict[_BatchKey, _BatchValue | _BatchItemError]] = None
                error: Optional[BaseException] = None
                dispatch_cancelled = False
                try:
                    results = await batch.fetch_task
                except BaseException as exc:
                    error = exc
                    task = asyncio.current_task()
                    dispatch_cancelled = bool(task is not None and task.cancelling())
                finally:
                    self._finish_batch(batch, results, error)
                    self._active_batch = None

                if dispatch_cancelled:
                    raise asyncio.CancelledError
                if error is not None and not isinstance(error, (Exception, asyncio.CancelledError)):
                    raise error
        finally:
            task = asyncio.current_task()
            dispatch_cancelled = bool(task is not None and task.cancelling())
            if dispatch_cancelled:
                self._fail_pending(
                    _BatcherClosedError("Request batcher is closed")
                    if self._closed
                    else RuntimeError("Request batch dispatch cancelled")
                )
            self._dispatch_task = None
            if self._pending and not self._closed and not dispatch_cancelled:
                self._start_dispatch()

    async def _close(self) -> None:
        self._closed = True
        pending = list(self._pending.values())
        self._pending.clear()
        for entry in pending:
            for waiter in entry.waiters:
                if not waiter.done():
                    waiter.set_exception(_BatcherClosedError("Request batcher is closed"))
            entry.waiters.clear()
            entry.lease.release()

        batch = self._active_batch
        if batch is not None:
            for entry in batch.entries:
                for waiter in entry.waiters:
                    if not waiter.done():
                        waiter.set_exception(_BatcherClosedError("Request batcher is closed"))

        dispatch_task = self._dispatch_task
        if dispatch_task is not None and not dispatch_task.done():
            dispatch_task.cancel()
            try:
                await dispatch_task
            except asyncio.CancelledError:
                pass
            finally:
                self._dispatch_done(dispatch_task)

    async def aclose(self) -> None:
        """Cancel and join all work owned by this batcher."""
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._close())
        try:
            await asyncio.shield(self._close_task)
        except asyncio.CancelledError:
            while not self._close_task.done():
                try:
                    await asyncio.shield(self._close_task)
                except asyncio.CancelledError:
                    pass
            if not self._close_task.cancelled():
                self._close_task.exception()
            raise


@dataclass(frozen=True)
class _BackgroundJobOutputStream:
    content: str
    truncated: bool


class _BackgroundJobOutputCache:
    """Byte-bounded LRU of immutable, successfully read output streams."""

    def __init__(self, max_bytes: int) -> None:
        self._max_bytes = max_bytes
        self._size = 0
        self._entries: OrderedDict[tuple[str, str, str], tuple[_BackgroundJobOutputStream, int]] = (
            OrderedDict()
        )

    def get(self, key: tuple[str, str, str]) -> Optional[_BackgroundJobOutputStream]:
        entry = self._entries.get(key)
        if entry is None:
            return None
        self._entries.move_to_end(key)
        return entry[0]

    def put(self, key: tuple[str, str, str], value: _BackgroundJobOutputStream) -> None:
        if self._max_bytes == 0:
            return
        # Account for a small fixed amount of per-entry metadata so empty
        # streams cannot make an otherwise byte-bounded cache unbounded.
        size = len(value.content.encode("utf-8")) + 128
        if size > self._max_bytes:
            return
        previous = self._entries.pop(key, None)
        if previous is not None:
            self._size -= previous[1]
        self._entries[key] = (value, size)
        self._size += size
        while self._size > self._max_bytes:
            _, (_, evicted_size) = self._entries.popitem(last=False)
            self._size -= evicted_size

    def purge_sandboxes(self, sandbox_ids: List[str]) -> None:
        scopes = set(sandbox_ids)
        for key in [key for key in self._entries if key[0] in scopes]:
            _, size = self._entries.pop(key)
            self._size -= size

    def clear(self) -> None:
        self._entries.clear()
        self._size = 0


def _completed_background_job_status(
    job: BackgroundJob,
    exit_code: int,
    stdout: Optional[_BackgroundJobOutputStream],
    stderr: Optional[_BackgroundJobOutputStream],
    stdout_error: Optional[str] = None,
    stderr_error: Optional[str] = None,
) -> BackgroundJobStatus:
    return BackgroundJobStatus(
        job_id=job.job_id,
        completed=True,
        exit_code=exit_code,
        stdout=stdout.content if stdout is not None else None,
        stderr=stderr.content if stderr is not None else None,
        stdout_error=stdout_error,
        stderr_error=stderr_error,
        stdout_truncated=stdout.truncated if stdout is not None else False,
        stderr_truncated=stderr.truncated if stderr is not None else False,
    )


def _output_unavailable_status(
    job: BackgroundJob,
    exit_code: int,
    message: str,
) -> BackgroundJobStatus:
    return _completed_background_job_status(
        job,
        exit_code,
        None,
        None,
        message,
        message,
    )


@dataclass
class _SyncOutputOperation:
    key: tuple[str, str, float]
    job: BackgroundJob
    exit_code: int
    deadline: float
    lease: _SyncPollLease
    waiters: int = 1
    active: bool = False
    runner_claimed: bool = False
    done: bool = False
    result: Optional[BackgroundJobStatus] = None
    error: Optional[BaseException] = None


class _SyncBackgroundJobOutputCoordinator:
    """Fair, bounded, caller-driven output work for the sync client."""

    def __init__(
        self,
        leases: _SyncPollLeaseRegistry,
        read_stream: Callable[
            [str, str, float, Optional[int]],
            tuple[Optional[_BackgroundJobOutputStream], Optional[str]],
        ],
        concurrency: int,
        queue_size: int,
        cache_bytes: int,
    ) -> None:
        self._leases = leases
        self._read_stream = read_stream
        self._concurrency = concurrency
        self._queue_size = queue_size
        self._condition = threading.Condition()
        self._cache = _BackgroundJobOutputCache(cache_bytes)
        self._inflight: Dict[tuple[str, str, float], _SyncOutputOperation] = {}
        self._pending: Dict[str, deque[_SyncOutputOperation]] = {}
        self._round_robin: deque[str] = deque()
        self._pending_count = 0
        self._active_count = 0

    @staticmethod
    def _stream_key(job: BackgroundJob, stream: str) -> tuple[str, str, str]:
        return (job.sandbox_id, job.job_id, stream)

    def _cached_status(self, job: BackgroundJob, exit_code: int) -> Optional[BackgroundJobStatus]:
        stdout = self._cache.get(self._stream_key(job, "stdout"))
        stderr = self._cache.get(self._stream_key(job, "stderr"))
        if stdout is None or stderr is None:
            return None
        return _completed_background_job_status(job, exit_code, stdout, stderr)

    def _remove_pending_locked(self, operation: _SyncOutputOperation) -> None:
        queue = self._pending.get(operation.job.sandbox_id)
        if queue is None:
            return
        try:
            queue.remove(operation)
        except ValueError:
            return
        self._pending_count -= 1
        if not queue:
            del self._pending[operation.job.sandbox_id]
            self._round_robin = deque(
                scope for scope in self._round_robin if scope != operation.job.sandbox_id
            )

    def _promote_locked(self) -> None:
        while self._active_count < self._concurrency and self._round_robin:
            sandbox_id = self._round_robin.popleft()
            queue = self._pending[sandbox_id]
            operation = queue.popleft()
            self._pending_count -= 1
            if queue:
                self._round_robin.append(sandbox_id)
            else:
                del self._pending[sandbox_id]
            operation.active = True
            self._active_count += 1
        self._condition.notify_all()

    def _detach_waiter_locked(self, operation: _SyncOutputOperation) -> Optional[_SyncPollLease]:
        operation.waiters -= 1
        if operation.waiters or operation.active or operation.done:
            return None
        self._remove_pending_locked(operation)
        self._inflight.pop(operation.key, None)
        operation.done = True
        self._promote_locked()
        return operation.lease

    def _run(self, operation: _SyncOutputOperation, timeout: Optional[int]) -> BackgroundJobStatus:
        result: Optional[BackgroundJobStatus] = None
        error: Optional[BaseException] = None
        try:
            with self._condition:
                stdout = self._cache.get(self._stream_key(operation.job, "stdout"))
                stderr = self._cache.get(self._stream_key(operation.job, "stderr"))

            stdout_error = None
            stderr_error = None
            if stdout is None:
                stdout, stdout_error = self._read_stream(
                    operation.job.sandbox_id,
                    operation.job.stdout_log_file,
                    operation.deadline,
                    timeout,
                )
                if stdout is not None:
                    with self._condition:
                        self._cache.put(self._stream_key(operation.job, "stdout"), stdout)
            if stderr is None:
                stderr, stderr_error = self._read_stream(
                    operation.job.sandbox_id,
                    operation.job.stderr_log_file,
                    operation.deadline,
                    timeout,
                )
                if stderr is not None:
                    with self._condition:
                        self._cache.put(self._stream_key(operation.job, "stderr"), stderr)
            result = _completed_background_job_status(
                operation.job,
                operation.exit_code,
                stdout,
                stderr,
                stdout_error,
                stderr_error,
            )
            return result
        except BaseException as exc:
            error = exc
            raise
        finally:
            with self._condition:
                operation.result = result
                operation.error = error
                operation.done = True
                if self._inflight.get(operation.key) is operation:
                    self._inflight.pop(operation.key)
                self._active_count -= 1
                self._promote_locked()
            operation.lease.release()

    def get(
        self,
        job: BackgroundJob,
        exit_code: int,
        timeout: Optional[int],
        started_at: Optional[float] = None,
    ) -> BackgroundJobStatus:
        output_timeout = (
            float(timeout) if timeout is not None else BACKGROUND_JOB_OUTPUT_FETCH_TIMEOUT_SECONDS
        )
        deadline = (started_at if started_at is not None else time.monotonic()) + max(
            0.0, output_timeout
        )
        key = (job.sandbox_id, job.job_id, output_timeout)
        operation: Optional[_SyncOutputOperation] = None
        release: Optional[_SyncPollLease] = None
        try:
            with self._condition:
                try:
                    self._leases.check_admission(job.sandbox_id)
                except APIError as exc:
                    return _output_unavailable_status(
                        job, exit_code, _format_exception_diagnostic(exc)
                    )
                cached = self._cached_status(job, exit_code)
                if cached is not None:
                    return cached
                operation = self._inflight.get(key)
                if operation is not None:
                    operation.waiters += 1
                    operation.deadline = max(operation.deadline, deadline)
                else:
                    while self._pending_count >= self._queue_size:
                        try:
                            self._leases.check_admission(job.sandbox_id)
                        except APIError as exc:
                            return _output_unavailable_status(
                                job, exit_code, _format_exception_diagnostic(exc)
                            )
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            message = (
                                f"Output retrieval deadline exceeded after {output_timeout:g}s"
                            )
                            return _output_unavailable_status(job, exit_code, message)
                        self._condition.wait(timeout=remaining)
                        cached = self._cached_status(job, exit_code)
                        if cached is not None:
                            return cached
                        operation = self._inflight.get(key)
                        if operation is not None:
                            break
                    if operation is not None:
                        operation.waiters += 1
                        operation.deadline = max(operation.deadline, deadline)
                    else:
                        # Condition waits invalidate all prior observations.
                        # Recheck immediately before insertion even when the
                        # wakeup also made queue capacity available.
                        cached = self._cached_status(job, exit_code)
                        if cached is not None:
                            return cached
                        operation = self._inflight.get(key)
                        if operation is not None:
                            operation.waiters += 1
                            operation.deadline = max(operation.deadline, deadline)
                        else:
                            try:
                                lease = self._leases.acquire(job.sandbox_id)
                            except APIError as exc:
                                return _output_unavailable_status(
                                    job, exit_code, _format_exception_diagnostic(exc)
                                )
                            operation = _SyncOutputOperation(key, job, exit_code, deadline, lease)
                            self._inflight[key] = operation
                            queue = self._pending.setdefault(job.sandbox_id, deque())
                            if not queue:
                                self._round_robin.append(job.sandbox_id)
                            queue.append(operation)
                            self._pending_count += 1
                            self._promote_locked()

                while not operation.done:
                    if operation.active and not operation.runner_claimed:
                        operation.runner_claimed = True
                        break
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        release = self._detach_waiter_locked(operation)
                        message = f"Output retrieval deadline exceeded after {output_timeout:g}s"
                        return _output_unavailable_status(job, exit_code, message)
                    self._condition.wait(timeout=remaining)
                else:
                    if operation.error is not None:
                        raise operation.error
                    assert operation.result is not None
                    return operation.result.model_copy(deep=True)

            return self._run(operation, timeout)
        except BaseException:
            if operation is not None and not operation.runner_claimed:
                with self._condition:
                    if not operation.done:
                        release = self._detach_waiter_locked(operation)
            raise
        finally:
            if release is not None:
                release.release()

    def cancel_sandboxes(self, sandbox_ids: List[str], message: str) -> None:
        scopes = set(sandbox_ids)
        releases: List[_SyncPollLease] = []
        with self._condition:
            for operation in list(self._inflight.values()):
                if operation.job.sandbox_id not in scopes or operation.active:
                    continue
                self._remove_pending_locked(operation)
                self._inflight.pop(operation.key, None)
                operation.result = _output_unavailable_status(
                    operation.job, operation.exit_code, message
                )
                operation.done = True
                releases.append(operation.lease)
            self._cache.purge_sandboxes(sandbox_ids)
            self._promote_locked()
        for lease in releases:
            lease.release()


class _AsyncOutputOperation:
    def __init__(
        self,
        key: tuple[str, str, float],
        job: BackgroundJob,
        exit_code: int,
        deadline: float,
        lease: _AsyncPollLease,
        timeout: Optional[int],
    ) -> None:
        self.key = key
        self.job = job
        self.exit_code = exit_code
        self.deadline = deadline
        self.lease = lease
        self.timeout = timeout
        self.waiters = 1
        self.active = False
        self.done = asyncio.Event()
        self.fetch_task: Optional[asyncio.Task[BackgroundJobStatus]] = None
        self.result: Optional[BackgroundJobStatus] = None
        self.error: Optional[BaseException] = None


class _AsyncBackgroundJobOutputCoordinator:
    """Fair, bounded, deduplicated output workers for the async client."""

    def __init__(
        self,
        leases: _AsyncPollLeaseRegistry,
        read_stream: Callable[
            [str, str, float, Optional[int]],
            Awaitable[tuple[Optional[_BackgroundJobOutputStream], Optional[str]]],
        ],
        concurrency: int,
        queue_size: int,
        cache_bytes: int,
    ) -> None:
        self._leases = leases
        self._read_stream = read_stream
        self._concurrency = concurrency
        self._queue_size = queue_size
        self._condition = asyncio.Condition()
        self._cache = _BackgroundJobOutputCache(cache_bytes)
        self._inflight: Dict[tuple[str, str, float], _AsyncOutputOperation] = {}
        self._pending: Dict[str, deque[_AsyncOutputOperation]] = {}
        self._round_robin: deque[str] = deque()
        self._pending_count = 0
        self._workers: List[asyncio.Task[None]] = []
        self._closed = False
        self._close_task: Optional[asyncio.Task[None]] = None

    @staticmethod
    def _stream_key(job: BackgroundJob, stream: str) -> tuple[str, str, str]:
        return (job.sandbox_id, job.job_id, stream)

    def _cached_status(self, job: BackgroundJob, exit_code: int) -> Optional[BackgroundJobStatus]:
        stdout = self._cache.get(self._stream_key(job, "stdout"))
        stderr = self._cache.get(self._stream_key(job, "stderr"))
        if stdout is None or stderr is None:
            return None
        return _completed_background_job_status(job, exit_code, stdout, stderr)

    def _ensure_workers_locked(self) -> None:
        if self._workers:
            return
        self._workers = [asyncio.create_task(self._worker()) for _ in range(self._concurrency)]

    def _remove_pending_locked(self, operation: _AsyncOutputOperation) -> None:
        queue = self._pending.get(operation.job.sandbox_id)
        if queue is None:
            return
        try:
            queue.remove(operation)
        except ValueError:
            return
        self._pending_count -= 1
        if not queue:
            del self._pending[operation.job.sandbox_id]
            self._round_robin = deque(
                scope for scope in self._round_robin if scope != operation.job.sandbox_id
            )

    def _pop_pending_locked(self) -> _AsyncOutputOperation:
        sandbox_id = self._round_robin.popleft()
        queue = self._pending[sandbox_id]
        operation = queue.popleft()
        self._pending_count -= 1
        if queue:
            self._round_robin.append(sandbox_id)
        else:
            del self._pending[sandbox_id]
        operation.active = True
        self._condition.notify_all()
        return operation

    async def _fetch(
        self,
        operation: _AsyncOutputOperation,
        timeout: Optional[int],
    ) -> BackgroundJobStatus:
        async with self._condition:
            stdout = self._cache.get(self._stream_key(operation.job, "stdout"))
            stderr = self._cache.get(self._stream_key(operation.job, "stderr"))

        stdout_error = None
        stderr_error = None
        if stdout is None:
            stdout, stdout_error = await self._read_stream(
                operation.job.sandbox_id,
                operation.job.stdout_log_file,
                operation.deadline,
                timeout,
            )
            if stdout is not None:
                async with self._condition:
                    self._cache.put(self._stream_key(operation.job, "stdout"), stdout)
        if stderr is None:
            stderr, stderr_error = await self._read_stream(
                operation.job.sandbox_id,
                operation.job.stderr_log_file,
                operation.deadline,
                timeout,
            )
            if stderr is not None:
                async with self._condition:
                    self._cache.put(self._stream_key(operation.job, "stderr"), stderr)
        return _completed_background_job_status(
            operation.job,
            operation.exit_code,
            stdout,
            stderr,
            stdout_error,
            stderr_error,
        )

    async def _worker(self) -> None:
        while True:
            async with self._condition:
                while not self._round_robin and not self._closed:
                    await self._condition.wait()
                if self._closed and not self._round_robin:
                    return
                operation = self._pop_pending_locked()
                operation.fetch_task = asyncio.create_task(
                    self._fetch(operation, operation.timeout)
                )

            try:
                result = await operation.fetch_task
                error: Optional[BaseException] = None
            except BaseException as exc:
                result = None
                error = exc

            if self._closed and isinstance(error, asyncio.CancelledError):
                error = _BatcherClosedError("Background job output coordinator is closed")

            async with self._condition:
                operation.result = result
                operation.error = error
                if self._inflight.get(operation.key) is operation:
                    self._inflight.pop(operation.key)
                operation.done.set()
                operation.lease.release()
                self._condition.notify_all()

    async def _detach_waiter(self, operation: _AsyncOutputOperation) -> None:
        release: Optional[_AsyncPollLease] = None
        wait_for_completion = False
        async with self._condition:
            operation.waiters -= 1
            if operation.waiters or operation.done.is_set():
                return
            if not operation.active:
                self._remove_pending_locked(operation)
                self._inflight.pop(operation.key, None)
                operation.done.set()
                release = operation.lease
                self._condition.notify_all()
            elif operation.fetch_task is not None:
                # Retire this operation before cancelling it. New callers must
                # start or join replacement work, never attach to a fetch that
                # has already lost its final waiter.
                if self._inflight.get(operation.key) is operation:
                    self._inflight.pop(operation.key)
                if not operation.fetch_task.done():
                    operation.fetch_task.cancel()
                wait_for_completion = True
                self._condition.notify_all()
        if release is not None:
            release.release()
        if wait_for_completion:
            completion = asyncio.create_task(operation.done.wait())
            while not completion.done():
                try:
                    await asyncio.shield(completion)
                except asyncio.CancelledError:
                    pass

    async def get(
        self,
        job: BackgroundJob,
        exit_code: int,
        timeout: Optional[int],
    ) -> BackgroundJobStatus:
        output_timeout = (
            float(timeout) if timeout is not None else BACKGROUND_JOB_OUTPUT_FETCH_TIMEOUT_SECONDS
        )
        loop = asyncio.get_running_loop()
        deadline = loop.time() + max(0.0, output_timeout)
        key = (job.sandbox_id, job.job_id, output_timeout)
        operation: Optional[_AsyncOutputOperation] = None
        async with self._condition:
            if self._closed:
                raise _BatcherClosedError("Background job output coordinator is closed")
            try:
                self._leases.check_admission(job.sandbox_id)
            except APIError as exc:
                return _output_unavailable_status(job, exit_code, _format_exception_diagnostic(exc))
            cached = self._cached_status(job, exit_code)
            if cached is not None:
                return cached
            operation = self._inflight.get(key)
            if operation is not None:
                operation.waiters += 1
                operation.deadline = max(operation.deadline, deadline)
            else:
                while self._pending_count >= self._queue_size:
                    try:
                        self._leases.check_admission(job.sandbox_id)
                    except APIError as exc:
                        return _output_unavailable_status(
                            job, exit_code, _format_exception_diagnostic(exc)
                        )
                    remaining = deadline - loop.time()
                    if remaining <= 0:
                        message = f"Output retrieval deadline exceeded after {output_timeout:g}s"
                        return _output_unavailable_status(job, exit_code, message)
                    try:
                        await asyncio.wait_for(self._condition.wait(), timeout=remaining)
                    except asyncio.TimeoutError:
                        message = f"Output retrieval deadline exceeded after {output_timeout:g}s"
                        return _output_unavailable_status(job, exit_code, message)
                    if self._closed:
                        raise _BatcherClosedError("Background job output coordinator is closed")
                    cached = self._cached_status(job, exit_code)
                    if cached is not None:
                        return cached
                    operation = self._inflight.get(key)
                    if operation is not None:
                        break
                if operation is not None:
                    operation.waiters += 1
                    operation.deadline = max(operation.deadline, deadline)
                else:
                    # Condition waits invalidate all prior observations.
                    # Recheck immediately before insertion even when the
                    # wakeup also made queue capacity available.
                    cached = self._cached_status(job, exit_code)
                    if cached is not None:
                        return cached
                    operation = self._inflight.get(key)
                    if operation is not None:
                        operation.waiters += 1
                        operation.deadline = max(operation.deadline, deadline)
                    else:
                        try:
                            lease = self._leases.acquire(job.sandbox_id)
                        except APIError as exc:
                            return _output_unavailable_status(
                                job, exit_code, _format_exception_diagnostic(exc)
                            )
                        operation = _AsyncOutputOperation(
                            key, job, exit_code, deadline, lease, timeout
                        )
                        self._inflight[key] = operation
                        queue = self._pending.setdefault(job.sandbox_id, deque())
                        if not queue:
                            self._round_robin.append(job.sandbox_id)
                        queue.append(operation)
                        self._pending_count += 1
                        self._ensure_workers_locked()
                        self._condition.notify_all()

        try:
            remaining = max(0.0, deadline - loop.time())
            await asyncio.wait_for(asyncio.shield(operation.done.wait()), timeout=remaining)
        except asyncio.TimeoutError:
            await self._detach_waiter(operation)
            message = f"Output retrieval deadline exceeded after {output_timeout:g}s"
            return _output_unavailable_status(job, exit_code, message)
        except asyncio.CancelledError:
            await self._detach_waiter(operation)
            raise
        if operation.error is not None:
            raise operation.error
        assert operation.result is not None
        return operation.result.model_copy(deep=True)

    async def cancel_sandboxes(self, sandbox_ids: List[str], message: str) -> None:
        scopes = set(sandbox_ids)
        releases: List[_AsyncPollLease] = []
        async with self._condition:
            for operation in list(self._inflight.values()):
                if operation.job.sandbox_id not in scopes or operation.active:
                    continue
                self._remove_pending_locked(operation)
                self._inflight.pop(operation.key, None)
                operation.result = _output_unavailable_status(
                    operation.job, operation.exit_code, message
                )
                operation.done.set()
                releases.append(operation.lease)
            self._cache.purge_sandboxes(sandbox_ids)
            self._condition.notify_all()
        for lease in releases:
            lease.release()

    async def _close(self) -> None:
        releases: List[_AsyncPollLease] = []
        active_tasks: List[asyncio.Task[BackgroundJobStatus]] = []
        async with self._condition:
            self._closed = True
            error = _BatcherClosedError("Background job output coordinator is closed")
            for operation in list(self._inflight.values()):
                if operation.active:
                    if operation.fetch_task is not None and not operation.fetch_task.done():
                        operation.fetch_task.cancel()
                        active_tasks.append(operation.fetch_task)
                    continue
                self._remove_pending_locked(operation)
                self._inflight.pop(operation.key, None)
                operation.error = error
                operation.done.set()
                releases.append(operation.lease)
            self._cache.clear()
            self._condition.notify_all()
        for lease in releases:
            lease.release()
        if active_tasks:
            await asyncio.gather(*active_tasks, return_exceptions=True)
        if self._workers:
            await asyncio.gather(*self._workers, return_exceptions=True)

    async def aclose(self) -> None:
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._close())
        try:
            await asyncio.shield(self._close_task)
        except asyncio.CancelledError:
            while not self._close_task.done():
                try:
                    await asyncio.shield(self._close_task)
                except asyncio.CancelledError:
                    pass
            if not self._close_task.cancelled():
                self._close_task.exception()
            raise


def _creation_timeout_seconds(max_attempts: int) -> float:
    """Wall-clock budget the legacy fixed-interval schedule gave `max_attempts`.

    Backoff means attempts no longer map 1:1 to elapsed time, so the budget is
    derived once here and enforced as a deadline. This keeps the effective
    timeout of every existing caller unchanged.
    """
    if max_attempts <= _LEGACY_FAST_POLLS:
        return float(max_attempts)
    return float(_LEGACY_FAST_POLLS + (max_attempts - _LEGACY_FAST_POLLS) * 2)


def _is_retryable_gateway_error(exc: BaseException) -> bool:
    """Check if an exception is retryable for idempotent gateway requests."""
    if isinstance(exc, GATEWAY_IDEMPOTENT_RETRYABLE_EXCEPTIONS):
        return True
    if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 429:
        return True
    if (
        isinstance(exc, httpx.HTTPStatusError)
        and exc.response.status_code in RETRYABLE_5XX_STATUSES
    ):
        if _is_gateway_sandbox_not_found(exc.response):
            return False
        return True
    return False


def _exception_chain(exc: BaseException) -> List[BaseException]:
    """Return an exception and its explicit causes without looping."""
    chain: List[BaseException] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        chain.append(current)
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return chain


def _format_exception_diagnostic(exc: BaseException) -> str:
    """Include nested OS errno details that transport wrappers otherwise hide."""
    diagnostic = f"{exc.__class__.__name__}: {exc}"
    os_causes: List[str] = []
    seen: set[int] = set()
    pending: List[BaseException] = [exc]
    while pending:
        error = pending.pop()
        if id(error) in seen:
            continue
        seen.add(id(error))
        if isinstance(error, OSError) and error.errno is not None:
            detail = f"{error.__class__.__name__}(errno={error.errno}): {error}"
            if detail not in os_causes:
                os_causes.append(detail)
        cause = error.__cause__ or error.__context__
        if cause is not None:
            pending.append(cause)
        grouped = getattr(error, "exceptions", ())
        pending.extend(child for child in reversed(grouped) if isinstance(child, BaseException))
    if os_causes:
        diagnostic += f"; OS cause: {'; '.join(os_causes)}"
    return diagnostic


def _is_retryable_reachability_error(exc: BaseException) -> bool:
    """Retry transport readiness failures, but surface local SDK defects."""
    chain = _exception_chain(exc)
    if any(
        isinstance(error, (AttributeError, ImportError, ModuleNotFoundError, TypeError))
        for error in chain
    ):
        return False
    if any(isinstance(error, SandboxNotRunningError) for error in chain):
        # A RUNNING control-plane status can briefly lead gateway registration.
        # Command execution maps that gateway miss to SandboxNotRunningError for
        # normal operations, but creation reachability checks must keep polling.
        return any(
            (isinstance(error, ConnectError) and error.code == Code.NOT_FOUND)
            or (
                isinstance(error, httpx.HTTPStatusError)
                and _is_gateway_sandbox_not_found(error.response)
            )
            for error in chain
        )

    for error in chain:
        if isinstance(error, CommandTimeoutError):
            return True
        if isinstance(error, ConnectError):
            return error.code in {Code.ABORTED, Code.DEADLINE_EXCEEDED, Code.UNAVAILABLE}
        if isinstance(error, httpx.HTTPStatusError):
            status = error.response.status_code
            return status in {408, 409} or status in RETRYABLE_5XX_STATUSES
        if isinstance(
            error,
            GATEWAY_IDEMPOTENT_RETRYABLE_EXCEPTIONS + (httpx.ConnectTimeout, httpx.ReadTimeout),
        ):
            return True
    return False


def _reachability_timeout_error(
    sandbox_id: str,
    timeout_seconds: float,
    last_error: BaseException | None,
) -> SandboxNotRunningError:
    message = (
        f"Sandbox {sandbox_id} reached RUNNING but did not become reachable through the "
        f"gateway within {timeout_seconds:g}s"
    )
    if last_error is not None:
        message += f". Last error: {last_error.__class__.__name__}: {last_error}"
    return SandboxNotRunningError(
        sandbox_id,
        status="RUNNING",
        error_type="GATEWAY_REACHABILITY_TIMEOUT",
        message=message,
    )


def _is_retryable_read_file_error(exc: BaseException) -> bool:
    """Check if an exception is retryable for read-file gateway requests."""
    if isinstance(exc, READ_FILE_RETRYABLE_EXCEPTIONS):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        if status == 429:
            return True
        if status == 408 or status in RETRYABLE_5XX_STATUSES:
            if _is_gateway_sandbox_not_found(exc.response):
                return False
            return True
    return False


def _is_retryable_gateway_post_error(exc: BaseException) -> bool:
    return isinstance(exc, GATEWAY_CONNECTION_RETRYABLE_EXCEPTIONS) or (
        isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 429
    )


_GATEWAY_RATE_LIMIT_DELAYS = (10.0, 30.0, 40.0)


# Retry decorator for idempotent gateway requests (connection errors, ReadError,
# and retryable HTTP responses). Safe for GET/HEAD/PUT/DELETE since duplicates are no-ops.
_gateway_retry = retry(
    retry=retry_if_exception(_is_retryable_gateway_error),
    stop=stop_after_attempt(4),
    wait=_RateLimitAwareWait(
        wait_exponential(multiplier=1, min=1, max=30), _GATEWAY_RATE_LIMIT_DELAYS
    ),
    reraise=True,
)

# Retry decorator for non-idempotent gateway requests. ReadError and 5xx imply
# the server may have processed the request, so retrying risks duplicate side effects.
_gateway_post_retry = retry(
    retry=retry_if_exception(_is_retryable_gateway_post_error),
    stop=stop_after_attempt(4),
    wait=_RateLimitAwareWait(
        wait_exponential(multiplier=1, min=1, max=30), _GATEWAY_RATE_LIMIT_DELAYS
    ),
    reraise=True,
)

# Retry decorator for read-file requests. read_file is idempotent and often used
# as a polling primitive, so transient read/connect/pool timeouts should not fail
# the operation on the first missed gateway response.
_read_file_retry = retry(
    retry=retry_if_exception(_is_retryable_read_file_error),
    stop=stop_after_attempt(4),
    wait=_RateLimitAwareWait(
        wait_random_exponential(multiplier=1, min=1, max=30), _GATEWAY_RATE_LIMIT_DELAYS
    ),
    reraise=True,
)


def _is_transient_exec_error(exc: BaseException) -> bool:
    """A command RPC link fault (gateway 502/503, dropped body), not a command outcome."""
    cause = exc.__cause__
    return (
        isinstance(exc, APIError)
        and isinstance(cause, ConnectError)
        and is_transient_control_fault(cause)
    )


# Retry for idempotent exec calls only: background-job status reads and the
# mkdir-guarded launch. A day-long rollout polls thousands of times, so one gateway
# or node-ingress blip must not end it. Timeouts and sandbox-gone errors are not
# APIErrors caused by a transient ConnectError and are never retried here.
_transient_exec_retry = retry(
    retry=retry_if_exception(_is_transient_exec_error),
    stop=stop_after_delay(120),
    wait=wait_random_exponential(multiplier=1, min=1, max=15),
    reraise=True,
)


_ENV_VAR_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _build_user_agent() -> str:
    """Build User-Agent string for prime-sandboxes"""
    from prime_sandboxes import __version__

    python_version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    return f"prime-sandboxes/{__version__} python/{python_version}"


def _validate_env_key(key: str) -> str:
    """Ensure environment variable keys are valid shell identifiers."""
    if not _ENV_VAR_PATTERN.fullmatch(key):
        raise ValueError(f"Invalid environment variable name: {key!r}")
    return key


def _owner_checkpoint_params(
    team_id: Optional[str],
    sandbox_id: Optional[str],
    states: Optional[List[str]],
    created_before: Optional[datetime],
    user_id: Optional[str] = None,
    labels: Optional[List[str]] = None,
    all_users: bool = False,
) -> Dict[str, Any]:
    """Query params shared by the account-wide checkpoint list and delete."""
    params: Dict[str, Any] = {}
    if team_id:
        params["team_id"] = team_id
    if sandbox_id:
        params["sandbox_id"] = sandbox_id
    if user_id:
        params["user_id"] = user_id
    if labels:
        params["labels"] = labels
    if all_users:
        params["all_users"] = "true"
    if states:
        params["state"] = states
    if created_before:
        params["created_before"] = created_before.isoformat()
    return params


def _validate_unique_batch_values(values: List[str], field_name: str) -> None:
    """Validate the shared bounded, non-empty, unique batch contract."""
    if not values or len(values) > MAX_STATUS_BATCH_SIZE:
        raise ValueError(f"{field_name} must contain between 1 and {MAX_STATUS_BATCH_SIZE} entries")
    if len(values) != len(set(values)):
        raise ValueError(f"{field_name} must be unique")


def _background_job_status_command(job: BackgroundJob) -> str:
    """Print the job's exit code, nothing while it runs, or "lost" if it died without one.

    An exit file only counts once it has content: on a full disk its write can leave it empty.
    The job is alive while its PID's cmdline still names its exit file; this also rules out
    zombies (empty cmdline) and reused PIDs. The exit file is re-read after the liveness check
    because the job writes it just before exiting.
    """
    exit_file = shlex.quote(job.exit_file)
    pid_file = shlex.quote(f"/tmp/job_{job.job_id}.launch/pid")
    return (
        f"grep -s . {exit_file} && exit; "
        f"grep -qF {exit_file} /proc/$(cat {pid_file} 2>/dev/null)/cmdline 2>/dev/null && exit; "
        f"grep -s . {exit_file} || echo lost"
    )


def _canonical_background_job(sandbox_id: str, job_id: str) -> BackgroundJob:
    """Build the canonical SDK background-job handle for a VM batch lookup."""
    return BackgroundJob(
        job_id=job_id,
        sandbox_id=sandbox_id,
        stdout_log_file=f"/tmp/job_{job_id}.stdout.log",
        stderr_log_file=f"/tmp/job_{job_id}.stderr.log",
        exit_file=f"/tmp/job_{job_id}.exit",
    )


def _background_job_probe_groups(
    jobs: list[BackgroundJob],
    results: dict[tuple[str, str], BackgroundJobStatusSnapshot | _BatchItemError],
) -> list[list[BackgroundJob]]:
    """Group unfinished jobs by guest; completed/error items need no extra RPC."""
    _validate_background_job_batch(jobs)
    groups: dict[str, list[BackgroundJob]] = {}
    for job in jobs:
        status = results.get((job.sandbox_id, job.job_id))
        if isinstance(status, BackgroundJobStatusSnapshot) and not status.completed:
            groups.setdefault(job.sandbox_id, []).append(job)
    return list(groups.values())


def _background_job_probe_command(jobs: list[BackgroundJob]) -> str:
    # Command substitution isolates the status command's early `exit`. Canonical
    # handles are validated before building this command, including the job IDs.
    commands = []
    for job in jobs:
        exit_file = shlex.quote(job.exit_file)
        pid_file = shlex.quote(f"/tmp/job_{job.job_id}.launch/pid")
        # Older SDKs did not record a PID. Missing provenance cannot distinguish
        # those live jobs from a guest that lost all temporary files. Preserve
        # pending in that case; callers still own their execution deadline.
        status_command = (
            f"grep -s . {exit_file} && exit; "
            f"test -r {pid_file} && test -s {pid_file} || exit 0; "
            f"{_background_job_status_command(job)}"
        )
        commands.append(
            f"status=$({status_command}) || exit; "
            f"printf '%s %s\\n' {shlex.quote(job.job_id)} \"$status\""
        )
    return "\n".join(commands)


def _parse_background_job_probe(
    jobs: list[BackgroundJob], response: CommandResponse
) -> dict[tuple[str, str], BackgroundJobStatusSnapshot | _BatchItemError]:
    if response.exit_code != 0:
        raise APIError(f"Background job liveness probe failed: {response.stderr.strip()}")
    rows: dict[str, str] = {}
    expected = {job.job_id for job in jobs}
    for line in response.stdout.splitlines():
        job_id, separator, status = line.partition(" ")
        if not separator or job_id not in expected or job_id in rows:
            raise APIError("Malformed background job liveness probe response")
        if status != "lost" and status and not re.fullmatch(r"-?\d+", status):
            raise APIError("Invalid background job liveness probe status")
        rows[job_id] = status
    if rows.keys() != expected:
        raise APIError("Background job liveness probe omitted jobs")
    results: dict[tuple[str, str], BackgroundJobStatusSnapshot | _BatchItemError] = {}
    for job in jobs:
        status = rows[job.job_id]
        key = (job.sandbox_id, job.job_id)
        if status == "lost":
            results[key] = _BatchItemError(
                APIError(f"Background job {job.job_id} exited without recording an exit code")
            )
        else:
            results[key] = BackgroundJobStatusSnapshot(
                sandbox_id=job.sandbox_id,
                job_id=job.job_id,
                completed=bool(status),
                exit_code=int(status) if status else None,
            )
    return results


def _validate_background_job_batch(jobs: List[BackgroundJob]) -> None:
    """Validate VM batching is limited to canonical SDK job handles."""
    if not jobs or len(jobs) > MAX_STATUS_BATCH_SIZE:
        raise ValueError(f"jobs must contain between 1 and {MAX_STATUS_BATCH_SIZE} entries")

    keys = []
    for job in jobs:
        if not re.fullmatch(r"[0-9A-Fa-f]{8}", job.job_id):
            raise ValueError(f"Invalid background job ID: {job.job_id}")
        if job != _canonical_background_job(job.sandbox_id, job.job_id):
            raise ValueError(
                "Batch status requires an unmodified BackgroundJob returned by "
                "start_background_job()."
            )
        keys.append((job.sandbox_id, job.job_id))
    if len(keys) != len(set(keys)):
        raise ValueError("jobs must be unique")


def _validate_background_job_output_limits(
    concurrency: int,
    queue_size: int,
    cache_bytes: int,
) -> None:
    if concurrency <= 0:
        raise ValueError("background_job_output_concurrency must be positive")
    if queue_size <= 0:
        raise ValueError("background_job_output_queue_size must be positive")
    if cache_bytes < 0:
        raise ValueError("background_job_output_cache_bytes must be non-negative")


def _sandbox_to_status_snapshot(sandbox: Sandbox) -> SandboxStatusSnapshot:
    """Convert a legacy full-sandbox lookup into the lightweight batch shape."""
    return SandboxStatusSnapshot(
        sandbox_id=sandbox.id,
        status=sandbox.status,
        error_type=sandbox.error_type,
        error_message=sandbox.error_message,
        pending_image_build_id=sandbox.pending_image_build_id,
    )


def _build_terminated_message(command: str, ctx: dict) -> str:
    """Build helpful error message for terminated sandbox."""
    cmd_preview = command[:50] + "..." if len(command) > 50 else command
    parts = [f"Command '{cmd_preview}' failed: sandbox is no longer running."]

    error_type = ctx.get("error_type")
    error_message = ctx.get("error_message")
    status = ctx.get("status")

    if error_type == "OOM_KILLED":
        parts.append("The sandbox ran out of memory.")
        parts.append("Consider requesting more memory or reducing memory usage.")
    elif error_type == "SANDBOX_UNRESPONSIVE":
        parts.append("The sandbox stopped responding and was terminated.")
    elif error_type == "NODE_FAILURE":
        parts.append("The sandbox's host failed; this was not caused by the sandbox.")
        parts.append("Retry with a new sandbox.")
    elif error_type == "TIMEOUT":
        parts.append("The sandbox exceeded its maximum runtime and was terminated.")
    elif error_type == "IMAGE_PULL_FAILED":
        parts.append("The sandbox failed to start due to image pull failure.")
    elif status == "TERMINATED":
        parts.append("The sandbox was terminated.")

    if error_message:
        parts.append(f"Details: {error_message}")

    return " ".join(parts)


def _is_gateway_sandbox_not_found(response: Optional[httpx.Response]) -> bool:
    """Return True when gateway indicates target sandbox no longer exists."""
    if response is None or response.status_code != 502:
        return False

    try:
        body = response.json()
    except Exception:
        return False

    if not isinstance(body, dict):
        return False

    return body.get("error") == "sandbox_not_found"


def _is_gateway_sandbox_terminated(response: httpx.Response) -> bool:
    """Return True when gateway reports the sandbox was deleted (HTTP 410)."""
    if response.status_code != 410:
        return False
    try:
        body = response.json()
    except Exception:
        return False
    return isinstance(body, dict) and body.get("error") == "sandbox_terminated"


def _raise_sandbox_gone(
    sandbox_id: str,
    ctx: dict,
    cause: BaseException,
    command: Optional[str] = None,
) -> NoReturn:
    """Raise SandboxNotRunningError for a sandbox that is terminated or gone from its node."""
    ctx["status"] = "TERMINATED"
    if not ctx.get("error_type"):
        ctx["error_type"] = "SANDBOX_NOT_FOUND"
    if not ctx.get("error_message"):
        ctx["error_message"] = (
            "Sandbox is terminated or no longer present on its node. Please create a new sandbox."
        )
    _raise_not_running_error(sandbox_id, ctx, command=command, cause=cause)


def _parse_local_forwards(body: Dict[str, Any]) -> List[LocalhostForward]:
    return [LocalhostForward.model_validate(f) for f in body.get("forwards") or []]


def _raise_local_forwards_error(sandbox_id: str, error: httpx.HTTPStatusError) -> NoReturn:
    status = error.response.status_code
    if status == 404:
        raise APIError(
            f"Sandbox {sandbox_id} does not support localhost forwards; "
            "recreate the sandbox to use them"
        ) from error
    raise APIError(f"Localhost forwards failed (HTTP {status}): {error.response.text}") from error


# A platform without POST /sandbox/{id}/snapshot answers FastAPI's bare route error.
_SNAPSHOT_ROUTE_MISSING = ("HTTP 404: Not Found", "HTTP 405: Method Not Allowed")


def _snapshot_route_missing(error: BaseException) -> bool:
    """Whether a snapshot request failed only because the platform lacks the endpoint."""
    return isinstance(error, APIError) and str(error) in _SNAPSHOT_ROUTE_MISSING


def _error_with_hint(error: BaseException, hint: str) -> BaseException:
    """Return ``error`` with ``hint`` appended to its message, keeping its type.

    APIError, TimeoutError, RuntimeError, and SandboxNotRunningError all build
    ``str()`` from ``args``, so callers keep their ``except`` branch and still
    read the hint."""
    error.args = (f"{error}; {hint}",)
    return error


_LIFECYCLE_FAILURES = {"PAUSED": "PAUSE_FAILED", "RUNNING": "RESUME_FAILED"}


def _is_rate_limited(error: Exception) -> bool:
    return isinstance(error, APIError) and str(error).startswith("HTTP 429")


def _reached_lifecycle_status(sandbox_id: str, sandbox: SandboxStatusSnapshot, status: str) -> bool:
    """Whether a pause or resume settled at ``status``; raises when it never will."""
    if sandbox.status == status:
        return True
    if sandbox.error_type == _LIFECYCLE_FAILURES[status]:
        raise RuntimeError(
            f"Sandbox {sandbox_id} did not reach {status} ({sandbox.error_type}): "
            f"{sandbox.error_message or 'no error details'}"
        )
    if sandbox.status in ("ERROR", "TERMINATED", "TIMEOUT"):
        _raise_not_running_error(
            sandbox_id,
            {
                "status": sandbox.status,
                "error_type": sandbox.error_type,
                "error_message": sandbox.error_message,
            },
        )
    return False


def _check_wait_timeout(timeout_seconds: float) -> None:
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be finite and greater than zero")


def _raise_not_running_error(
    sandbox_id: str,
    ctx: dict,
    command: str | None = None,
    cause: BaseException | None = None,
) -> NoReturn:
    """Raise appropriate SandboxNotRunningError subclass based on error_type."""
    error_type = ctx.get("error_type")
    status = ctx.get("status")

    if command:
        message = _build_terminated_message(command, ctx)
    elif ctx.get("error_message"):
        message = f"Sandbox {sandbox_id} failed ({error_type}): {ctx['error_message']}"
    else:
        message = None

    kwargs = {"command": command, "message": message}
    if error_type == "OOM_KILLED":
        exc = SandboxOOMError(sandbox_id, status, error_type, **kwargs)
    elif error_type == "TIMEOUT":
        exc = SandboxTimeoutError(sandbox_id, status, error_type, **kwargs)
    elif error_type == "IMAGE_PULL_FAILED":
        exc = SandboxImagePullError(sandbox_id, status, error_type, **kwargs)
    else:
        exc = SandboxNotRunningError(sandbox_id, status, error_type, **kwargs)

    if cause:
        raise exc from cause
    raise exc


def _auth_refresh_cutoff(auth_info: Dict[str, Any]) -> datetime:
    """Moment at which cached auth stops being usable (expiry minus margin)."""
    expires_at_str = auth_info["expires_at"].replace("Z", "+00:00")
    expires_at = datetime.fromisoformat(expires_at_str)
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    return expires_at - timedelta(seconds=AUTH_REFRESH_MARGIN_SECONDS)


def _write_auth_cache(cache_file: Any, data: str) -> None:
    """Atomically write the auth cache with 0600 permissions."""
    cache_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=cache_file.parent, prefix=f".{cache_file.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w") as f:
            f.write(data)
        with contextlib.suppress(OSError):
            os.chmod(tmp_name, 0o600)
        os.replace(tmp_name, cache_file)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise


def _prune_expired_auth(cache: Dict[str, Any]) -> int:
    """Evict expired or malformed entries from `cache` in place; return removed count."""
    now = datetime.now(timezone.utc)
    stale = []
    for sandbox_id, auth_info in list(cache.items()):
        try:
            if now >= _auth_refresh_cutoff(auth_info):
                stale.append(sandbox_id)
        except Exception:
            stale.append(sandbox_id)
    for sandbox_id in stale:
        cache.pop(sandbox_id, None)
    return len(stale)


def _load_auth_cache(cache_file: Any) -> tuple[Dict[str, Any], bool]:
    """Load auth cache from file and clean expired entries."""
    try:
        if cache_file.exists():
            with open(cache_file, "r") as f:
                cache = json.load(f)
            if isinstance(cache, dict):
                removed = _prune_expired_auth(cache)
                return cache, removed > 0
    except Exception:
        pass
    return {}, False


class _AuthCacheWriterState:
    """Shared persistence state referenced by `_AuthCacheFile` and its `weakref.finalize` hook."""

    def __init__(self, path: Any, owner_lock: Optional[threading.Lock] = None) -> None:
        self.path = path
        self.owner_lock = owner_lock
        self.state_lock = threading.Lock()
        self.write_lock = threading.Lock()
        self.last_write = float("-inf")
        self.pending: Optional[Dict[str, Any]] = None
        self.seq = 0
        self.written_seq = 0

    def prepare_write(
        self, cache: Dict[str, Any], force: bool = False
    ) -> Optional[tuple[int, Dict[str, Any]]]:
        with self.state_lock:
            self.pending = cache
            now = time.monotonic()
            if force or now - self.last_write >= AUTH_CACHE_WRITE_INTERVAL_SECONDS:
                _prune_expired_auth(cache)
                self.pending = None
                self.last_write = now
                self.seq += 1
                return self.seq, dict(cache)
            return None

    def write_snapshot(self, seq: int, snapshot: Dict[str, Any]) -> None:
        with self.write_lock:
            if seq <= self.written_seq:
                return
            try:
                _write_auth_cache(self.path, json.dumps(snapshot))
                self.written_seq = seq
            except Exception:
                pass

    def save(self, cache: Dict[str, Any], force: bool = False) -> None:
        prepared = self.prepare_write(cache, force)
        if prepared is not None:
            self.write_snapshot(*prepared)

    def take_pending(self) -> Optional[tuple[int, Dict[str, Any]]]:
        """Prune and snapshot any pending throttled cache under synchronization."""
        if self.owner_lock is not None:
            with self.owner_lock:
                return self._take_pending_locked()
        return self._take_pending_locked()

    def _take_pending_locked(self) -> Optional[tuple[int, Dict[str, Any]]]:
        with self.state_lock:
            cache, self.pending = self.pending, None
            if cache is None:
                return None
            _prune_expired_auth(cache)
            self.last_write = time.monotonic()
            self.seq += 1
            return self.seq, dict(cache)

    def flush(self) -> None:
        prepared = self.take_pending()
        if prepared is not None:
            self.write_snapshot(*prepared)


class _AuthCacheFile:
    """Throttled, atomic persistence for the auth cache.

    Writes run at most once per interval, prune expired entries before saving,
    and serialize/write ordered snapshots so async callers never block the event
    loop, hold the cache lock during disk I/O, or overwrite newer state out of order;
    pending throttled writes flush on close, GC, or exit via `weakref.finalize`
    without retaining dead clients or leaking `atexit` entries.
    """

    def __init__(self, path: Any, owner_lock: Optional[threading.Lock] = None) -> None:
        self.path = path
        self._state = _AuthCacheWriterState(path, owner_lock=owner_lock)
        self._finalizer = weakref.finalize(self, self._state.flush)

    def prepare_write(
        self, cache: Dict[str, Any], force: bool = False
    ) -> Optional[tuple[int, Dict[str, Any]]]:
        """Record `cache` as pending; if due (or forced), prune and return `(seq, snapshot)`."""
        return self._state.prepare_write(cache, force)

    def write_snapshot(self, seq: int, snapshot: Dict[str, Any]) -> None:
        """Serialize and atomically write `snapshot` unless a newer sequence already wrote."""
        self._state.write_snapshot(seq, snapshot)

    def save(self, cache: Dict[str, Any], force: bool = False) -> None:
        self._state.save(cache, force)

    def take_pending(self) -> Optional[tuple[int, Dict[str, Any]]]:
        return self._state.take_pending()

    def detach(self) -> None:
        self._finalizer.detach()

    def flush(self) -> None:
        self._state.flush()


def _check_cached_auth(cache: Dict[str, Any], sandbox_id: str) -> Optional[Dict[str, Any]]:
    """Return a copy of cached auth if still valid, else evict and return None."""
    if sandbox_id in cache:
        auth_info = cache[sandbox_id]
        if datetime.now(timezone.utc) < _auth_refresh_cutoff(auth_info):
            return dict(auth_info)
        del cache[sandbox_id]
    return None


class SandboxAuthCache:
    """Thread-safe auth cache for sync SandboxClient."""

    def __init__(self, cache_file_path: Any, client: Any) -> None:
        self._cache_file = cache_file_path
        self.client = client
        self._lock = threading.Lock()
        self._file = _AuthCacheFile(cache_file_path, owner_lock=self._lock)
        self._inflight: Dict[str, threading.Event] = {}
        self._auth_cache, needs_save = _load_auth_cache(self._cache_file)
        if needs_save:
            self._save_cache()

    def _save_cache(self, force: bool = False) -> None:
        """Persist the in-memory cache (throttled). Must be called under self._lock."""
        self._file.save(self._auth_cache, force)

    def get_or_refresh(self, sandbox_id: str) -> Dict[str, Any]:
        """Get cached auth or fetch a new token.

        Coalesces concurrent requests for the same sandbox_id so only one
        auth POST is issued while others wait for the result.
        """
        while True:
            with self._lock:
                cached = _check_cached_auth(self._auth_cache, sandbox_id)
                if cached:
                    return cached

                if sandbox_id in self._inflight:
                    event = self._inflight[sandbox_id]
                else:
                    event = None
                    self._inflight[sandbox_id] = threading.Event()

            if event is not None:
                event.wait()
                with self._lock:
                    cached = _check_cached_auth(self._auth_cache, sandbox_id)
                    if cached:
                        return cached
                continue

            try:
                response = self.client.request(
                    "POST",
                    f"/sandbox/{sandbox_id}/auth",
                    idempotent_post=True,
                )
                with self._lock:
                    self._auth_cache[sandbox_id] = response
                    self._save_cache()
                return dict(response)
            finally:
                with self._lock:
                    ev = self._inflight.pop(sandbox_id, None)
                if ev is not None:
                    ev.set()

    def set(self, sandbox_id: str, auth_info: Dict[str, Any]) -> None:
        with self._lock:
            self._auth_cache[sandbox_id] = auth_info
            self._save_cache()

    def invalidate(self, sandbox_id: str) -> None:
        """Drop cached auth for one sandbox (e.g. after a gateway 401)."""
        with self._lock:
            if self._auth_cache.pop(sandbox_id, None) is not None:
                self._save_cache()

    def clear(self) -> None:
        with self._lock:
            self._auth_cache = {}
            self._save_cache(force=True)


class AsyncSandboxAuthCache:
    """Async auth cache for AsyncSandboxClient."""

    def __init__(self, cache_file_path: Any, client: Any) -> None:
        self._cache_file = cache_file_path
        self._file = _AuthCacheFile(cache_file_path)
        self.client = client
        self._lock = asyncio.Lock()
        self._inflight: Dict[str, asyncio.Event] = {}
        self._auth_cache: Dict[str, Any] = {}
        self._loaded = False

    async def _ensure_loaded(self) -> bool:
        if self._loaded:
            return False
        self._auth_cache, needs_save = await asyncio.to_thread(_load_auth_cache, self._cache_file)
        self._loaded = True
        return needs_save

    async def _flush_snapshot(self, prepared: Optional[tuple[int, Dict[str, Any]]]) -> None:
        """Write `prepared` off the event loop (must be called without holding `self._lock`)."""
        if prepared is not None:
            seq, snapshot = prepared
            await asyncio.to_thread(self._file.write_snapshot, seq, snapshot)

    async def get_or_refresh(self, sandbox_id: str) -> Dict[str, Any]:
        """Get cached auth or fetch a new token.

        Coalesces concurrent requests for the same sandbox_id so only one
        auth POST is issued while others await the result.
        """
        if not self._loaded:
            load_prepared: Optional[tuple[int, Dict[str, Any]]] = None
            async with self._lock:
                if await self._ensure_loaded():
                    load_prepared = self._file.prepare_write(self._auth_cache)
            await self._flush_snapshot(load_prepared)

        while True:
            async with self._lock:
                cached = _check_cached_auth(self._auth_cache, sandbox_id)
                if cached:
                    return cached
                if sandbox_id in self._inflight:
                    event = self._inflight[sandbox_id]
                else:
                    event = None
                    self._inflight[sandbox_id] = asyncio.Event()

            if event is not None:
                await event.wait()
                async with self._lock:
                    cached = _check_cached_auth(self._auth_cache, sandbox_id)
                    if cached:
                        return cached
                continue

            prepared: Optional[tuple[int, Dict[str, Any]]] = None
            try:
                response = await self.client.request(
                    "POST",
                    f"/sandbox/{sandbox_id}/auth",
                    idempotent_post=True,
                )
                async with self._lock:
                    self._auth_cache[sandbox_id] = response
                    prepared = self._file.prepare_write(self._auth_cache)
            finally:
                async with self._lock:
                    ev = self._inflight.pop(sandbox_id, None)
                if ev is not None:
                    ev.set()
            await self._flush_snapshot(prepared)
            return dict(response)

    async def set(self, sandbox_id: str, auth_info: Dict[str, Any]) -> None:
        async with self._lock:
            await self._ensure_loaded()
            self._auth_cache[sandbox_id] = auth_info
            prepared = self._file.prepare_write(self._auth_cache)
        await self._flush_snapshot(prepared)

    async def invalidate(self, sandbox_id: str) -> None:
        """Drop cached auth for one sandbox (e.g. after a gateway 401)."""
        prepared: Optional[tuple[int, Dict[str, Any]]] = None
        async with self._lock:
            needs_save = await self._ensure_loaded()
            if self._auth_cache.pop(sandbox_id, None) is not None or needs_save:
                prepared = self._file.prepare_write(self._auth_cache)
        await self._flush_snapshot(prepared)

    async def clear(self) -> None:
        async with self._lock:
            self._auth_cache = {}
            self._loaded = True
            prepared = self._file.prepare_write(self._auth_cache, force=True)
        await self._flush_snapshot(prepared)

    async def aclose(self) -> None:
        """Flush any pending throttled write off-loop and detach the finalizer."""
        async with self._lock:
            prepared = self._file.take_pending()
        await self._flush_snapshot(prepared)
        self._file.detach()


def _is_waiting_for_image_build(sandbox: Sandbox | SandboxStatusSnapshot) -> bool:
    return sandbox.status == "PENDING" and bool(getattr(sandbox, "pending_image_build_id", None))


def _next_background_job_poll_delay(current_interval: float) -> float:
    """Increase a background-job poll delay without exponentiating its age."""
    return min(
        current_interval * BACKGROUND_JOB_POLL_BACKOFF_FACTOR,
        BACKGROUND_JOB_POLL_MAX_DELAY,
    )


def _create_payload(
    request: CreateSandboxRequest, default_team_id: Optional[str]
) -> Dict[str, Any]:
    payload = request.model_dump(
        by_alias=False, exclude_none=True, exclude={"lan_network_id", "lan_tags"}
    )
    _omit_unset_memory_shape(request, payload)
    # VM is the only runtime; send it explicitly so the created runtime
    # never depends on server-side defaults changing underneath the SDK.
    payload["vm"] = True
    # Auto-populate team_id from config if not specified
    if request.team_id is None and default_team_id is not None:
        payload["team_id"] = default_team_id
    payload["idempotency_key"] = request.idempotency_key or uuid.uuid4().hex
    return payload


class SandboxClient:
    """Client for sandbox API operations"""

    def __init__(
        self,
        api_client: APIClient,
        *,
        background_job_output_concurrency: int = MAX_CONCURRENT_BACKGROUND_JOB_OUTPUT_READS,
        background_job_output_queue_size: int = MAX_PENDING_BACKGROUND_JOB_OUTPUTS,
        background_job_output_cache_bytes: int = BACKGROUND_JOB_OUTPUT_CACHE_BYTES,
    ):
        _validate_background_job_output_limits(
            background_job_output_concurrency,
            background_job_output_queue_size,
            background_job_output_cache_bytes,
        )
        self.client = api_client
        self._auth_cache = SandboxAuthCache(
            self.client.config.config_dir / "sandbox_auth_cache.json",
            self.client,
        )
        self._operation_leases = _SyncPollLeaseRegistry()
        # One temporary pool per client bounds threads as well as active RPCs.
        self._background_job_probe_lock = threading.Lock()
        # Retained as an internal compatibility alias for integrations that
        # inspected the poll registry before it grew to cover output work.
        self._poll_leases = self._operation_leases
        # Checkpoints outlive their sandboxes; leases use checkpoint scopes.
        self._checkpoint_batcher = _SyncRequestBatcher(
            self._fetch_checkpoints,
            lambda checkpoint_id: f"checkpoint:{checkpoint_id}",
            self._operation_leases,
        )
        self._checkpoint_batch_supported: Optional[bool] = None
        # sandbox_id -> (network_id, tags) recorded by create(), joined by wait_for_creation.
        self._pending_lan_joins: Dict[str, Tuple[str, Optional[List[str]]]] = {}
        self._sandbox_status_batcher = _SyncRequestBatcher(
            self._fetch_sandbox_statuses,
            lambda sandbox_id: sandbox_id,
            self._operation_leases,
        )
        self._background_job_status_batcher = _SyncRequestBatcher(
            self._fetch_background_job_statuses,
            lambda key: key[0],
            self._operation_leases,
        )
        self._background_job_output_coordinator = _SyncBackgroundJobOutputCoordinator(
            self._operation_leases,
            self._read_background_job_output_stream,
            background_job_output_concurrency,
            background_job_output_queue_size,
            background_job_output_cache_bytes,
        )
        self._background_job_output_concurrency = background_job_output_concurrency
        self._command_pool: _CommandTransportPool[SyncHTTPClient] = _CommandTransportPool(
            lambda: SyncHTTPClient(transport=_sync_command_transport())
        )
        self._sandbox_status_batch_supported: Optional[bool] = None
        self._background_job_status_batch_supported: Optional[bool] = None
        self.volumes = Volumes(self)

    @staticmethod
    @_gateway_post_retry
    def _gateway_post(
        url: str,
        headers: Dict[str, str],
        timeout: float,
        json: Optional[Dict[str, Any]] = None,
        files: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> httpx.Response:
        """Make a POST request to the gateway with safe pre-processing retries."""
        with httpx.Client(timeout=timeout) as client:
            response = client.post(url, json=json, files=files, params=params, headers=headers)
        if response.status_code == 429:
            response.raise_for_status()
        return response

    @staticmethod
    @_gateway_retry
    def _gateway_get(
        url: str,
        headers: Dict[str, str],
        params: Dict[str, Any],
        timeout: float,
    ) -> httpx.Response:
        """Make a GET request to the gateway with retry on transient errors."""
        with httpx.Client(timeout=timeout) as client:
            response = client.get(url, params=params, headers=headers)
        if response.status_code == 429 or response.status_code in RETRYABLE_5XX_STATUSES:
            response.raise_for_status()
        return response

    @staticmethod
    @_read_file_retry
    def _gateway_read_file_get(
        url: str,
        headers: Dict[str, str],
        params: Dict[str, Any],
        timeout: float,
    ) -> httpx.Response:
        """Make a read-file GET request to the gateway with read-timeout retries."""
        with httpx.Client(timeout=timeout) as client:
            response = client.get(url, params=params, headers=headers)
        if response.status_code in {408, 429} or response.status_code in RETRYABLE_5XX_STATUSES:
            response.raise_for_status()
        return response

    def _is_sandbox_reachable(self, sandbox_id: str, timeout: int = 10) -> bool:
        """Test if a sandbox is reachable by executing a simple echo command"""
        self.execute_command(sandbox_id, "echo 'sandbox ready'", timeout=timeout)
        return True

    def _get_sandbox_error_context(
        self,
        sandbox_id: str,
        timeout: float = _SANDBOX_ERROR_CONTEXT_TIMEOUT_SECONDS,
    ) -> dict:
        """Fetch sandbox error context from the lightweight server endpoint."""
        try:
            response = self.client.request(
                "GET",
                f"/sandbox/{sandbox_id}/error-context",
                timeout=timeout,
            )
            return {
                "status": response.get("status"),
                "error_type": response.get("errorType") or response.get("error_type"),
                "error_message": response.get("errorMessage") or response.get("error_message"),
            }
        except Exception:
            return {"status": None, "error_type": None, "error_message": None}

    def _should_retry_409(
        self,
        sandbox_id: str,
        error: httpx.HTTPStatusError,
        attempt: int,
        command: Optional[str] = None,
    ) -> bool:
        """Check if a 409 error should be retried.

        Returns True and sleeps if should retry, raises appropriate error otherwise.
        """
        ctx = self._get_sandbox_error_context(sandbox_id)
        if ctx["status"] == "RUNNING":
            if attempt < MAX_409_RETRIES - 1:
                time.sleep(RETRY_409_BASE_DELAY * (2**attempt))
                return True
            raise APIError(
                f"Sandbox {sandbox_id} returned 409 after {MAX_409_RETRIES} retries. "
                "This may be a transient DNS or gateway issue. Please retry."
            ) from error
        # Sandbox is not running
        _raise_not_running_error(sandbox_id, ctx, command=command, cause=error)

    def _should_retry_upload_error(self, error: httpx.HTTPStatusError, attempt: int) -> bool:
        """Check if a transient error (408/5xx) on an idempotent upload should be retried."""
        status = error.response.status_code
        if status != 408 and status not in RETRYABLE_5XX_STATUSES:
            return False
        if _is_gateway_sandbox_not_found(error.response):
            return False
        if attempt < MAX_409_RETRIES - 1:
            time.sleep(RETRY_409_BASE_DELAY * (2**attempt))
            return True
        return False

    def _should_retry_401(self, sandbox_id: str, reauthed: bool) -> bool:
        """Check if a gateway 401 should be retried with fresh auth."""
        if reauthed:
            return False
        self._auth_cache.invalidate(sandbox_id)
        return True

    def clear_auth_cache(self) -> None:
        """Clear all cached auth tokens"""
        self._auth_cache.clear()

    def create(self, request: CreateSandboxRequest) -> Sandbox:
        """Create a new sandbox.

        With ``lan_network_id`` set, the sandbox joins that LAN network once it is
        running, during this client's ``wait_for_creation`` or
        ``bulk_wait_for_creation``."""
        payload = _create_payload(request, self.client.config.team_id)
        response = self.client.request(
            "POST",
            "/sandbox",
            json=payload,
            idempotent_post=True,
        )
        return self._accept_created(request, response)

    def create_gang(
        self, requests: List[CreateSandboxRequest], idempotency_key: Optional[str] = None
    ) -> List[Sandbox]:
        """Create up to 12 sandboxes together on one node, all or nothing.

        Members must share team, architecture, and GPU type; totals are capped
        at 48 CPU cores, 48 GB memory, 1000 GB disk, and 8 GPUs. Each member
        boots independently: wait with ``wait_for_gang``, which deletes the
        whole gang if any member fails to start."""
        payload = {
            "sandboxes": [_create_payload(r, self.client.config.team_id) for r in requests],
            "idempotency_key": idempotency_key or uuid.uuid4().hex,
        }
        response = self.client.request(
            "POST",
            "/sandbox/gang",
            json=payload,
            idempotent_post=True,
        )
        return [
            self._accept_created(r, created)
            for r, created in zip(requests, response["sandboxes"], strict=True)
        ]

    def wait_for_gang(
        self,
        sandbox_ids: List[str],
        max_attempts: int = 60,
        image_build_timeout_seconds: int = 3000,
    ) -> Dict[str, str]:
        """Wait until every sandbox of a gang is running.

        A gang is all or nothing: if any member fails or the wait times out,
        every member is deleted, including those already running, and the
        error is raised with the cleanup outcome."""
        try:
            return self.bulk_wait_for_creation(
                sandbox_ids,
                max_attempts=max_attempts,
                image_build_timeout_seconds=image_build_timeout_seconds,
            )
        except Exception as error:
            try:
                self.bulk_delete(sandbox_ids=sandbox_ids)
            except Exception as cleanup:
                raise RuntimeError(
                    f"Gang did not start ({error}); deleting its sandboxes also failed "
                    f"({cleanup}): delete {sandbox_ids} yourself"
                ) from error
            raise RuntimeError(f"Gang did not start and was deleted: {error}") from error

    def _accept_created(self, request: CreateSandboxRequest, response: Dict[str, Any]) -> Sandbox:
        sandbox = Sandbox.model_validate(response)
        # Seed the auth cache so the first gateway call skips POST /auth.
        if auth := response.get("gatewayAuth"):
            self._auth_cache.set(sandbox.id, auth)
        if request.lan_network_id is not None:
            self._pending_lan_joins[sandbox.id] = (request.lan_network_id, request.lan_tags)
        return sandbox

    def list(
        self,
        team_id: Optional[str] = None,
        status: Optional[str] = None,
        labels: Optional[List[str]] = None,
        per_page: int = 50,
        exclude_terminated: Optional[bool] = None,
        user_id: Optional[str] = None,
        cursor: Optional[str] = None,
    ) -> SandboxListResponse:
        """List sandboxes"""
        # Auto-populate team_id from config if not specified
        if team_id is None:
            team_id = self.client.config.team_id

        params: Dict[str, Any] = {"per_page": per_page}
        if cursor is not None:
            params["cursor"] = cursor
        if team_id:
            params["team_id"] = team_id
        if user_id:
            params["user_id"] = user_id
        if status:
            params["status"] = status
        if labels:
            params["labels"] = labels
        if exclude_terminated is not None:
            params["is_active"] = exclude_terminated

        response = self.client.request("GET", "/sandbox", params=params)
        return SandboxListResponse.model_validate(response)

    def get(self, sandbox_id: str) -> Sandbox:
        """Get a specific sandbox"""
        response = self.client.request("GET", f"/sandbox/{sandbox_id}")
        return Sandbox.model_validate(response)

    def pause(self, sandbox_id: str) -> PausedSandbox:
        """Request a pause of a running VM sandbox; it reaches PAUSED asynchronously
        (``wait_for_pause`` waits for it).

        The result carries the pause's ``checkpoint_id``: ``resume`` continues the
        sandbox, and ``create`` with that checkpoint and ``restore_memory=True`` forks it."""
        response = self.client.request("POST", f"/sandbox/{sandbox_id}/pause", idempotent_post=True)
        return PausedSandbox.model_validate(response)

    def resume(self, sandbox_id: str) -> Sandbox:
        """Request a resume of a paused VM sandbox; it reaches RUNNING asynchronously
        (``wait_for_resume`` waits for it)."""
        response = self.client.request("POST", f"/sandbox/{sandbox_id}/resume")
        return Sandbox.model_validate(response)

    def wait_for_pause(self, sandbox_id: str, timeout_seconds: float = 300) -> None:
        """Wait until a requested pause leaves the sandbox PAUSED.

        Concurrent waits share batched status lookups of up to 100 sandboxes and
        back off like creation waits (1 s, growing to 10 s, jittered), so thousands
        of waits stay near the platform's status rate limit; a rate-limited lookup
        is retried until ``timeout_seconds``. Raises RuntimeError when the pause
        failed (the sandbox keeps running), SandboxNotRunningError when the sandbox stopped, and
        TimeoutError on expiry."""
        self._wait_for_lifecycle_status(sandbox_id, "PAUSED", timeout_seconds)

    def wait_for_resume(self, sandbox_id: str, timeout_seconds: float = 300) -> None:
        """Wait until a requested resume leaves the sandbox RUNNING.

        Concurrent waits share batched status lookups of up to 100 sandboxes and
        back off like creation waits (1 s, growing to 10 s, jittered), so thousands
        of waits stay near the platform's status rate limit; a rate-limited lookup
        is retried until ``timeout_seconds``. Raises RuntimeError when the resume
        failed (the sandbox stays paused), SandboxNotRunningError when the sandbox stopped, and
        TimeoutError on expiry."""
        self._wait_for_lifecycle_status(sandbox_id, "RUNNING", timeout_seconds)

    def _wait_for_lifecycle_status(
        self, sandbox_id: str, status: str, timeout_seconds: float
    ) -> None:
        _check_wait_timeout(timeout_seconds)
        deadline = time.monotonic() + timeout_seconds
        poll_index = 0
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"Sandbox {sandbox_id} did not reach {status} within {timeout_seconds:g}s"
                )
            # Sleep first: the request was just accepted, so an immediate lookup
            # would only spend rate limit.
            time.sleep(min(_creation_poll_delay(poll_index), remaining))
            poll_index += 1
            try:
                sandbox = self._sandbox_status_batcher.get(sandbox_id)
            except APIError as error:
                if not _is_rate_limited(error):
                    raise
                continue
            if _reached_lifecycle_status(sandbox_id, sandbox, status):
                return

    def fork(
        self,
        sandbox_id: str,
        *,
        name: Optional[str] = None,
        timeout_minutes: Optional[int] = None,
        labels: Optional[List[str]] = None,
        cpu_cores: Optional[float] = None,
        memory_gb: Optional[float] = None,
        with_memory: bool = False,
        timeout_seconds: float = 300,
    ) -> Sandbox:
        """Fork a running sandbox into a new sandbox that keeps its filesystem.

        By default the source's disk is checkpointed, the wait runs until the
        checkpoint is DURABLE, and the new sandbox takes the source's team,
        region, shape (unless ``cpu_cores`` or ``memory_gb`` overrides it),
        timeout, and labels; the source keeps running.

        With ``with_memory=True`` the fork also continues the source's memory
        and processes: the source is paused, the fork is created from that pause
        with ``restore_memory=True``, and the source is resumed. That fork takes
        the paused sandbox's shape, environment, and secrets, so ``cpu_cores``
        and ``memory_gb`` are rejected. Pause and resume are asynchronous: the
        source stays PAUSED until the platform reports it RUNNING, and a pause
        wait that times out may still complete afterwards. The create is accepted
        without waiting for the new sandbox to run; wait with
        ``wait_for_creation``.

        ``timeout_seconds`` bounds the checkpoint or pause wait; ``name`` defaults
        to the source's name plus ``-fork``, and ``timeout_minutes`` and
        ``labels`` to the source's. If a memory fork's pause wait or create
        fails, the source is resumed on a best-effort basis; an error from that
        resume is appended to the original one with the source's id. If the
        create succeeds but the source does not resume, the raised error names
        the new sandbox so it can be deleted. If the pause request itself fails
        or its response is lost, the source may still become PAUSED: resume it
        with ``resume`` (``prime sandbox resume <id>``). A memory fork copies
        userspace random state and any keys or tokens already in the guest's
        memory, so rekey or regenerate them in the workload.
        """
        _validate_fork_arguments(with_memory, cpu_cores, memory_gb, timeout_seconds)
        if not with_memory:
            source = self.get(sandbox_id)
            checkpoint = self.checkpoint(sandbox_id)
            checkpoint = self.wait_for_checkpoint(checkpoint.id, timeout_seconds=timeout_seconds)
            return self.create(
                CreateSandboxRequest(
                    name=name or f"{source.name}-fork",
                    checkpoint_id=checkpoint.id,
                    team_id=source.team_id,
                    region=source.region,
                    cpu_cores=source.cpu_cores if cpu_cores is None else cpu_cores,
                    memory_gb=source.memory_gb if memory_gb is None else memory_gb,
                    gpu_count=source.gpu_count,
                    gpu_type=source.gpu_type,
                    timeout_minutes=(
                        source.timeout_minutes if timeout_minutes is None else timeout_minutes
                    ),
                    labels=source.labels if labels is None else labels,
                )
            )
        source, _ = self._pause_and_wait(sandbox_id, timeout_seconds)
        request = CreateSandboxRequest(
            name=name or f"{source.name}-fork",
            checkpoint_id=source.checkpoint_id,
            restore_memory=True,
            team_id=source.team_id,
            timeout_minutes=(
                source.timeout_minutes if timeout_minutes is None else timeout_minutes
            ),
            labels=source.labels if labels is None else labels,
        )
        try:
            forked = self.create(request)
        except BaseException as error:
            try:
                self.resume(sandbox_id)
            except Exception as resume_error:
                if isinstance(error, Exception):
                    raise _error_with_hint(
                        error,
                        f"the cleanup resume of sandbox {sandbox_id} failed "
                        f"({resume_error}); if it is PAUSED, resume it with "
                        f"'prime sandbox resume {sandbox_id}' (or resume())",
                    )
            raise
        try:
            self.resume(sandbox_id)
        except Exception as resume_error:
            raise _error_with_hint(
                resume_error,
                f"the fork {forked.id} was created but sandbox {sandbox_id} did not "
                f"resume; retry with 'prime sandbox resume {sandbox_id}' (resume()), "
                f"or delete the fork with delete()",
            )
        return forked

    def _pause_and_wait(
        self, sandbox_id: str, timeout_seconds: float
    ) -> tuple[PausedSandbox, SandboxCheckpoint]:
        """Pause a sandbox and wait until its memory checkpoint is restorable.

        Returns the pause response and the checkpoint observed while the source
        became PAUSED. If the wait fails, the source is resumed on a best-effort
        basis and a failed cleanup resume is appended to the original error."""
        try:
            source = self.pause(sandbox_id)
        except Exception as error:
            raise _error_with_hint(
                error,
                f"the pause request for sandbox {sandbox_id} may have been accepted and "
                f"may finish later; if the sandbox becomes PAUSED, resume it with "
                f"'prime sandbox resume {sandbox_id}' (or resume())",
            )
        try:
            return source, self._wait_for_pause_checkpoint(
                sandbox_id, source.checkpoint_id, timeout_seconds
            )
        except BaseException as error:
            try:
                self.resume(sandbox_id)
            except Exception as resume_error:
                if isinstance(error, Exception):
                    raise _error_with_hint(
                        error,
                        f"the cleanup resume of sandbox {sandbox_id} failed "
                        f"({resume_error}); if it is PAUSED, resume it with "
                        f"'prime sandbox resume {sandbox_id}' (or resume())",
                    )
            raise

    def _wait_for_pause_checkpoint(
        self, sandbox_id: str, checkpoint_id: str, timeout_seconds: float
    ) -> SandboxCheckpoint:
        """Wait until the pause checkpoint holds its memory and the source is PAUSED."""
        deadline = time.monotonic() + timeout_seconds
        phase_start = time.monotonic()
        slow_index = 0
        while time.monotonic() < deadline:
            checkpoint = self._checkpoint_batcher.get(checkpoint_id)
            if checkpoint.state in ("FAILED", "DELETING"):
                raise RuntimeError(
                    f"Pause checkpoint {checkpoint_id} cannot be restored "
                    f"(state={checkpoint.state}): {checkpoint.error or 'no error details'}"
                )
            if checkpoint.state in _PAUSE_RESTORABLE_STATES:
                sandbox = self._sandbox_status_batcher.get(sandbox_id)
                if sandbox.status == "PAUSED":
                    return checkpoint
                if sandbox.status in ("ERROR", "TERMINATED", "TIMEOUT"):
                    _raise_not_running_error(
                        sandbox_id,
                        {
                            "status": sandbox.status,
                            "error_type": sandbox.error_type,
                            "error_message": sandbox.error_message,
                        },
                    )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            if time.monotonic() - phase_start >= CHECKPOINT_POLL_FAST_WINDOW:
                time.sleep(min(_creation_poll_delay(slow_index), remaining))
                slow_index += 1
            else:
                time.sleep(min(_jittered_poll_delay(CHECKPOINT_POLL_FAST_DELAY), remaining))
        raise TimeoutError(
            f"Sandbox {sandbox_id} did not finish pausing within {timeout_seconds:g}s; "
            f"the pause may still complete (checkpoint {checkpoint_id}), and if it "
            "does the source stays PAUSED until resumed"
        )

    def checkpoint(self, sandbox_id: str, ttl_seconds: Optional[int] = None) -> SandboxCheckpoint:
        """Request a filesystem checkpoint; use wait_for_checkpoint before restoring.

        With ttl_seconds the platform deletes the checkpoint that long after the request.
        """
        path = f"/sandbox/{sandbox_id}/checkpoints"
        if ttl_seconds is not None:
            response = self.client.request("POST", path, json={"ttl_seconds": ttl_seconds})
        else:
            response = self.client.request("POST", path)
        return SandboxCheckpoint.model_validate(response)

    def snapshot(self, sandbox_id: str, *, timeout_seconds: float = 300) -> SandboxCheckpoint:
        """Capture a memory snapshot of a running sandbox; the sandbox keeps running.

        The platform pauses the VM for a few seconds while it captures memory and
        disk into a checkpoint, then resumes the same VM, so the sandbox stays
        RUNNING throughout. The wait runs until that checkpoint is FROZEN or
        DURABLE. On a platform without the snapshot endpoint, the source is
        instead paused, the wait also runs until it is PAUSED, and it is resumed
        (accepted asynchronously; it reaches RUNNING when the platform reports
        it). The returned checkpoint is the one observed then, so it is not
        necessarily DURABLE: a non-durable snapshot is restorable on the
        snapshotted node while the source exists, and ``wait_for_checkpoint``
        waits for disk durability, not proof that the memory snapshot was
        stored. ``timeout_seconds`` bounds the wait.

        No sandbox is created. Restore the checkpoint with ``create`` and
        ``restore_memory=True``, which creates a new sandbox and needs the source
        sandbox record to exist. A pause checkpoint has no TTL. GPU sandboxes and
        sandboxes with volumes cannot be snapshotted. A memory snapshot copies
        userspace random state and any keys or tokens already in the guest's
        memory, so rekey or regenerate them in the workload. If the source does
        not resume after the capture, the raised error names the checkpoint and
        the source.
        """
        _validate_timeout(timeout_seconds)
        try:
            response = self.client.request(
                "POST", f"/sandbox/{sandbox_id}/snapshot", idempotent_post=True
            )
        except APIError as error:
            if not _snapshot_route_missing(error):
                raise
            return self._snapshot_by_pause(sandbox_id, timeout_seconds)
        checkpoint = SandboxCheckpoint.model_validate(response)
        return self._wait_for_snapshot_checkpoint(checkpoint.id, timeout_seconds)

    def _wait_for_snapshot_checkpoint(
        self, checkpoint_id: str, timeout_seconds: float
    ) -> SandboxCheckpoint:
        """Wait until a snapshot checkpoint holds its memory (FROZEN or DURABLE)."""
        deadline = time.monotonic() + timeout_seconds
        phase_start = time.monotonic()
        slow_index = 0
        while time.monotonic() < deadline:
            checkpoint = self._checkpoint_batcher.get(checkpoint_id)
            if checkpoint.state in ("FAILED", "DELETING"):
                raise RuntimeError(
                    f"Snapshot checkpoint {checkpoint_id} cannot be restored "
                    f"(state={checkpoint.state}): {checkpoint.error or 'no error details'}"
                )
            if checkpoint.state in _PAUSE_RESTORABLE_STATES:
                return checkpoint
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            if time.monotonic() - phase_start >= CHECKPOINT_POLL_FAST_WINDOW:
                time.sleep(min(_creation_poll_delay(slow_index), remaining))
                slow_index += 1
            else:
                time.sleep(min(_jittered_poll_delay(CHECKPOINT_POLL_FAST_DELAY), remaining))
        raise TimeoutError(
            f"Snapshot checkpoint {checkpoint_id} was not captured within "
            f"{timeout_seconds:g}s; it may still complete, and the sandbox keeps running"
        )

    def _snapshot_by_pause(self, sandbox_id: str, timeout_seconds: float) -> SandboxCheckpoint:
        """Snapshot through pause and resume, for a platform without the snapshot endpoint."""
        _, checkpoint = self._pause_and_wait(sandbox_id, timeout_seconds)
        try:
            self.resume(sandbox_id)
        except Exception as error:
            raise _error_with_hint(
                error,
                f"snapshot checkpoint {checkpoint.id} was captured and stays restorable, "
                f"but sandbox {sandbox_id} did not resume; retry with "
                f"'prime sandbox resume {sandbox_id}' (or resume())",
            )
        return checkpoint

    def get_checkpoint_storage(
        self,
        team_id: Optional[str] = None,
        sandbox_id: Optional[str] = None,
        states: Optional[List[str]] = None,
        created_before: Optional[datetime] = None,
        user_id: Optional[str] = None,
        labels: Optional[List[str]] = None,
    ) -> CheckpointStorage:
        """Storage and count of the retained checkpoints matching these filters
        (as in list_all_checkpoints; none = your whole account or team_id),
        and the account's checkpoint storage limit."""
        team_id = team_id if team_id is not None else self.client.config.team_id
        params = _owner_checkpoint_params(
            team_id, sandbox_id, states, created_before, user_id, labels
        )
        params.update(limit=1, totals="true")
        response = self.client.request("GET", "/sandbox/checkpoints", params=params)
        return CheckpointStorage.model_validate(response.get("storage") or {})

    def list_all_checkpoints(
        self,
        team_id: Optional[str] = None,
        sandbox_id: Optional[str] = None,
        states: Optional[List[str]] = None,
        created_before: Optional[datetime] = None,
        user_id: Optional[str] = None,
        labels: Optional[List[str]] = None,
        limit: Optional[int] = None,
    ) -> List[SandboxCheckpoint]:
        """List every rootfs checkpoint of your account (or team_id), oldest first.

        Includes checkpoints of deleted sandboxes. user_id keeps one creator's
        checkpoints; labels keeps those whose sandbox had ALL these labels.
        limit stops after that many (oldest first) instead of paging through all.
        """
        team_id = team_id if team_id is not None else self.client.config.team_id
        params = _owner_checkpoint_params(
            team_id, sandbox_id, states, created_before, user_id, labels
        )
        if limit is not None:
            params["limit"] = min(limit, 500)
        results: List[SandboxCheckpoint] = []
        while True:
            response = self.client.request("GET", "/sandbox/checkpoints", params=params)
            results += [SandboxCheckpoint.model_validate(c) for c in response["checkpoints"]]
            if limit is not None and len(results) >= limit:
                return results[:limit]
            if not response.get("next_cursor"):
                return results
            params["cursor"] = response["next_cursor"]

    def delete_all_checkpoints(
        self,
        team_id: Optional[str] = None,
        sandbox_id: Optional[str] = None,
        states: Optional[List[str]] = None,
        created_before: Optional[datetime] = None,
        user_id: Optional[str] = None,
        labels: Optional[List[str]] = None,
        all_users: bool = False,
    ) -> DeleteSandboxCheckpointsResponse:
        """Delete every matching durable or failed checkpoint, with per-checkpoint errors.

        Each deletion behaves like delete_checkpoint; the active tip of a running
        sandbox is kept and reported as CONFLICT. In a team, only your own
        checkpoints are deleted unless you are a team admin and pass another
        user_id or all_users=True. labels keeps checkpoints whose sandbox had ALL
        these labels.
        """
        team_id = team_id if team_id is not None else self.client.config.team_id
        params = _owner_checkpoint_params(
            team_id, sandbox_id, states, created_before, user_id, labels, all_users
        )
        total = DeleteSandboxCheckpointsResponse(deleted=[], errors=[])
        while True:
            response = self.client.request("DELETE", "/sandbox/checkpoints", params=params)
            page = DeleteSandboxCheckpointsResponse.model_validate(response)
            total.deleted += page.deleted
            total.errors += page.errors
            if not response.get("next_cursor"):
                return total
            params["cursor"] = response["next_cursor"]

    def get_checkpoint(self, checkpoint_id: str) -> SandboxCheckpoint:
        """Get the latest state of a filesystem checkpoint."""
        response = self.client.request("GET", f"/sandbox/checkpoints/{checkpoint_id}")
        return SandboxCheckpoint.model_validate(response)

    def delete_checkpoint(self, checkpoint_id: str) -> None:
        """Delete a durable or failed checkpoint and stop its storage billing.

        Its data is kept while descendants still need it. Raises APIError (HTTP 409)
        while the checkpoint is pending or the active tip of a running sandbox.
        """
        self.client.request("DELETE", f"/sandbox/checkpoints/{checkpoint_id}")

    def delete_sandbox_checkpoints(self, sandbox_id: str) -> DeleteSandboxCheckpointsResponse:
        """Delete every checkpoint of a sandbox, with per-checkpoint errors.

        Each deletion is independent and behaves like delete_checkpoint: pending
        checkpoints and the active tip of a running sandbox are kept as CONFLICT.
        """
        response = self.client.request("DELETE", f"/sandbox/{sandbox_id}/checkpoints")
        return DeleteSandboxCheckpointsResponse.model_validate(response)

    def get_checkpoints(self, checkpoint_ids: List[str]) -> BatchCheckpointResponse:
        """Get up to 100 checkpoints across sandboxes, with per-ID lookup errors."""
        _validate_unique_batch_values(checkpoint_ids, "checkpoint_ids")
        if any(not checkpoint_id or len(checkpoint_id) > 64 for checkpoint_id in checkpoint_ids):
            raise ValueError("checkpoint_ids must contain IDs between 1 and 64 characters")
        if self._checkpoint_batch_supported is False:
            raise BatchStatusUnsupportedError("The platform does not support checkpoint batches.")
        try:
            response = self.client.request(
                "POST",
                "/sandbox/checkpoints:batchGet",
                json={"checkpoint_ids": checkpoint_ids},
                idempotent_post=True,
            )
        except APIError as exc:
            if "HTTP 404" in str(exc) or "HTTP 405" in str(exc):
                self._checkpoint_batch_supported = False
                raise BatchStatusUnsupportedError(
                    "The platform does not support checkpoint batches."
                ) from exc
            raise
        self._checkpoint_batch_supported = True
        return BatchCheckpointResponse.model_validate(response)

    def _fetch_checkpoints(
        self, checkpoint_ids: List[str]
    ) -> Dict[str, SandboxCheckpoint | _BatchItemError]:
        try:
            response = self.get_checkpoints(checkpoint_ids)
        except BatchStatusUnsupportedError:
            results: Dict[str, SandboxCheckpoint | _BatchItemError] = {}
            for checkpoint_id in checkpoint_ids:
                try:
                    results[checkpoint_id] = self.get_checkpoint(checkpoint_id)
                except Exception as exc:
                    results[checkpoint_id] = _BatchItemError(exc)
            return results

        results: Dict[str, SandboxCheckpoint | _BatchItemError] = {
            checkpoint.id: checkpoint for checkpoint in response.checkpoints
        }
        for error in response.errors:
            results[error.checkpoint_id] = _BatchItemError(
                APIError(
                    f"Checkpoint lookup failed for {error.checkpoint_id}: "
                    f"{error.code}: {error.message}"
                )
            )
        return results

    def wait_for_checkpoint(
        self, checkpoint_id: str, timeout_seconds: float = 300
    ) -> SandboxCheckpoint:
        """Wait for a filesystem checkpoint to become DURABLE, then for its
        volume merge to leave "pending" when the checkpoint reports one.

        Concurrent waits share cross-sandbox batches of up to 100 checkpoints.
        Polls at a fixed fast cadence for the first seconds of each wait
        phase, then with exponential backoff until timeout_seconds elapses,
        returning the durable checkpoint; checkpoints without a merge field
        (older servers, plain checkpoints) return at DURABLE. The fast
        cadence re-arms once when the checkpoint first reports a pending
        volume merge. Raises RuntimeError on FAILED,
        DELETING, or a failed merge (merge_error in the message) and
        TimeoutError on expiry.
        In-flight requests follow the API client's timeout and retry policy.
        A rate-limited lookup (HTTP 429) does not end the wait: it keeps
        polling until timeout_seconds, with creation's slower backoff (up to
        10 s) from then on, so thousands of concurrent waits do not fail when
        they spend the token's checkpoint lookup budget.
        """
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be finite and greater than zero")
        now = time.monotonic()
        deadline = now + timeout_seconds
        phase_start = now
        slow_index = 0
        merge_phase = False
        merge_pending = False
        rate_limited = False
        while time.monotonic() < deadline:
            try:
                checkpoint = self._checkpoint_batcher.get(checkpoint_id)
            except APIError as error:
                if not _is_rate_limited(error):
                    raise
                # The token's lookup budget is spent, not the checkpoint:
                # keep waiting, at the slower creation backoff from here on.
                rate_limited = True
            else:
                if checkpoint.state == "DURABLE":
                    if checkpoint.merge == "failed":
                        raise RuntimeError(
                            f"Checkpoint {checkpoint_id}'s volume merge failed: "
                            f"{checkpoint.merge_error or 'no error details'}"
                        )
                    if checkpoint.merge != "pending":
                        return checkpoint
                    if not merge_phase:
                        # The volume merge is a fresh server phase with its own
                        # short budget, so re-arm the fast cadence for it once.
                        merge_phase = True
                        phase_start = time.monotonic()
                        slow_index = 0
                    merge_pending = True
                elif checkpoint.state in ("FAILED", "DELETING"):
                    raise RuntimeError(
                        f"Checkpoint {checkpoint_id} cannot become durable "
                        f"(state={checkpoint.state}): "
                        f"{checkpoint.error or 'no error details'}"
                    )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            if rate_limited:
                time.sleep(min(_creation_poll_delay(slow_index), remaining))
                slow_index += 1
            elif time.monotonic() - phase_start >= CHECKPOINT_POLL_FAST_WINDOW:
                time.sleep(min(_checkpoint_poll_delay(slow_index), remaining))
                slow_index += 1
            else:
                time.sleep(min(_jittered_poll_delay(CHECKPOINT_POLL_FAST_DELAY), remaining))
        if merge_pending:
            raise TimeoutError(
                f"Checkpoint {checkpoint_id} did not finish its volume merge "
                f"within {timeout_seconds:g}s (merge=pending)"
            )
        raise TimeoutError(
            f"Checkpoint {checkpoint_id} did not become DURABLE within {timeout_seconds:g}s"
        )

    def list_checkpoints(
        self, sandbox_id: str, checkpoint_id: Optional[str] = None
    ) -> List[SandboxCheckpoint]:
        """List a sandbox's checkpoints oldest first, optionally only one ID."""
        params = {"checkpoint_id": checkpoint_id} if checkpoint_id else None
        response = self.client.request("GET", f"/sandbox/{sandbox_id}/checkpoints", params=params)
        return [SandboxCheckpoint.model_validate(c) for c in response["checkpoints"]]

    def get_sandbox_statuses(self, sandbox_ids: List[str]) -> BatchSandboxStatusResponse:
        """Get lightweight lifecycle state for up to 100 sandboxes."""
        _validate_unique_batch_values(sandbox_ids, "sandbox_ids")
        if self._sandbox_status_batch_supported is False:
            raise BatchStatusUnsupportedError(
                "The platform does not support batch sandbox status lookups."
            )
        try:
            response = self.client.request(
                "POST",
                "/sandbox/status:batchGet",
                json={"sandbox_ids": sandbox_ids},
                idempotent_post=True,
            )
        except APIError as exc:
            if "HTTP 404" in str(exc) or "HTTP 405" in str(exc):
                self._sandbox_status_batch_supported = False
                raise BatchStatusUnsupportedError(
                    "The platform does not support batch sandbox status lookups."
                ) from exc
            raise
        self._sandbox_status_batch_supported = True
        return BatchSandboxStatusResponse.model_validate(response)

    def _fetch_sandbox_statuses(
        self, sandbox_ids: List[str]
    ) -> Dict[str, SandboxStatusSnapshot | _BatchItemError]:
        """Fetch one coalesced lifecycle batch for concurrent waiters."""
        try:
            response = self.get_sandbox_statuses(sandbox_ids)
        except BatchStatusUnsupportedError:
            results: Dict[str, SandboxStatusSnapshot | _BatchItemError] = {}
            for sandbox_id in sandbox_ids:
                try:
                    results[sandbox_id] = _sandbox_to_status_snapshot(self.get(sandbox_id))
                except Exception as exc:
                    results[sandbox_id] = _BatchItemError(exc)
            return results

        results: Dict[str, SandboxStatusSnapshot | _BatchItemError] = {
            snapshot.sandbox_id: snapshot for snapshot in response.statuses
        }
        for error in response.errors:
            results[error.sandbox_id] = _BatchItemError(
                APIError(
                    f"Sandbox status lookup failed for {error.sandbox_id}: "
                    f"{error.code}: {error.message}"
                )
            )
        return results

    def delete(self, sandbox_id: str) -> Dict[str, Any]:
        """Delete a sandbox"""
        scopes = self._operation_leases.start_drain([sandbox_id])
        try:
            self._background_job_output_coordinator.cancel_sandboxes(
                scopes, f"APIError: Sandbox {sandbox_id} is being deleted"
            )
            self._operation_leases.wait_for_drain(scopes)
            self._background_job_output_coordinator.cancel_sandboxes(
                scopes, f"APIError: Sandbox {sandbox_id} is being deleted"
            )
            response = self.client.request("DELETE", f"/sandbox/{sandbox_id}")
            # A deleted sandbox never joins the LAN network create() recorded for it.
            self._pending_lan_joins.pop(sandbox_id, None)
            return response
        finally:
            self._operation_leases.end_drain(scopes)

    def get_network(self, sandbox_id: str) -> EgressPolicyStatus:
        """Get the desired and applied network rules of a VM sandbox."""
        response = self.client.request("GET", f"/sandbox/{sandbox_id}/egress-policy")
        return EgressPolicyStatus.model_validate(response)

    def create_lan_network(
        self,
        name: str,
        team_id: Optional[str] = None,
        rules: Optional[List[LanRule]] = None,
    ) -> LanNetwork:
        """Create a LAN network. Rules are directed and allow-only. ``rules`` are in
        force before any member joins. Without them, the network has the platform's
        default rules: none, so no member reaches another (older platforms let every
        member reach every other); ``set_lan_rules`` replaces them later. A platform
        that ignores ``rules`` at creation raises ``APIError``, once the network it
        created is deleted."""
        payload: Dict[str, Any] = {"name": name}
        team_id = team_id if team_id is not None else self.client.config.team_id
        if team_id is not None:
            payload["team_id"] = team_id
        if rules is not None:
            payload["rules"] = _lan_rules_payload(rules)
        response = self.client.request("POST", "/sandbox/networks", json=payload)
        network = LanNetwork.model_validate(response)
        if rules is not None and not _created_with_lan_rules(network, rules):
            # Never hand back a network whose members could reach each other unasked.
            try:
                self.delete_lan_network(network.id)
            except APIError as error:
                raise _ignored_lan_rules(network.id, deleted=False) from error
            raise _ignored_lan_rules(network.id, deleted=True)
        return network

    def list_lan_networks(self, team_id: Optional[str] = None) -> List[LanNetwork]:
        """List your personal LAN networks, or a team's."""
        team_id = team_id if team_id is not None else self.client.config.team_id
        params = {"team_id": team_id} if team_id is not None else None
        response = self.client.request("GET", "/sandbox/networks", params=params)
        return [LanNetwork.model_validate(n) for n in response["networks"]]

    def get_lan_network(self, network_id: str) -> LanNetwork:
        """Get a LAN network with its rules and members."""
        response = self.client.request("GET", f"/sandbox/networks/{network_id}")
        return LanNetwork.model_validate(response)

    def delete_lan_network(self, network_id: str) -> None:
        """Delete a LAN network; its members stop reaching each other through it."""
        self.client.request("DELETE", f"/sandbox/networks/{network_id}")

    def set_lan_rules(self, network_id: str, rules: List[LanRule]) -> LanNetwork:
        """Replace a LAN network's rules. Rules are directed and allow-only."""
        payload = {"rules": _lan_rules_payload(rules)}
        response = self.client.request("PUT", f"/sandbox/networks/{network_id}/rules", json=payload)
        return LanNetwork.model_validate(response)

    def add_lan_member(
        self, network_id: str, sandbox_id: str, tags: Optional[List[str]] = None
    ) -> LanNetworkMember:
        """Add a running VM sandbox to a LAN network, or replace its tags."""
        response = self.client.request(
            "PUT",
            f"/sandbox/networks/{network_id}/members/{sandbox_id}",
            json={"tags": tags or []},
        )
        return LanNetworkMember.model_validate(response)

    def _join_pending_lan(self, sandbox_ids: List[str]) -> None:
        """Join the LAN network create() recorded for each of these sandboxes."""
        for sandbox_id in sandbox_ids:
            pending = self._pending_lan_joins.get(sandbox_id)
            if pending is not None:
                # Leased like other sandbox operations: a delete waits for the join,
                # and a sandbox being deleted does not start one.
                lease = self._operation_leases.acquire(sandbox_id)
                try:
                    self._join_lan(pending[0], sandbox_id, pending[1])
                finally:
                    lease.release()
                self._pending_lan_joins.pop(sandbox_id, None)

    def _join_lan(self, network_id: str, sandbox_id: str, tags: Optional[List[str]]) -> None:
        """Add a member and wait until the platform has pushed it, and the network's
        current rules, to the VM layer. A failed inline push is retried by a background
        sweep, so poll for it. Until the rules are pushed, the VM layer enforces the
        network's previous ones: every member reaching every other, on a new network."""
        self.add_lan_member(network_id, sandbox_id, tags)
        deadline = time.monotonic() + _LAN_SYNC_TIMEOUT_SECONDS
        while True:
            network = self.get_lan_network(network_id)
            member = next((m for m in network.members or [] if m.sandbox_id == sandbox_id), None)
            if member is None:
                raise RuntimeError(f"Sandbox {sandbox_id} left LAN network {network_id}")
            if member.synced and network.synced:
                return
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"Sandbox {sandbox_id} joined LAN network {network_id}, but the "
                    f"membership and rules were not synced within {_LAN_SYNC_TIMEOUT_SECONDS}s"
                )
            time.sleep(_LAN_SYNC_POLL_SECONDS)

    def remove_lan_member(self, network_id: str, sandbox_id: str) -> None:
        """Remove a sandbox from a LAN network."""
        self.client.request("DELETE", f"/sandbox/networks/{network_id}/members/{sandbox_id}")

    def pause_lan_network(self, network_id: str) -> LanNetworkCheckpoint:
        """Pause every member of a LAN network together, so their pause checkpoints
        form a consistent cut: every member's pause is queued, or none is. Members
        pause on their own; a member's resume is refused until every member's pause
        has finished (``status`` leaves ``PENDING``)."""
        response = self.client.request("POST", f"/sandbox/networks/{network_id}/pause")
        return LanNetworkCheckpoint.model_validate(response)

    def resume_lan_network(self, network_id: str, network_checkpoint_id: str) -> LanNetworkResume:
        """Resume every paused member of a LAN network from one network checkpoint.
        Not atomic: when a member is refused, the others still resume and this raises
        ``APIError`` listing both; calling it again resumes only the members still
        paused."""
        response = self.client.request(
            "POST",
            f"/sandbox/networks/{network_id}/resume",
            json={"network_checkpoint_id": network_checkpoint_id},
        )
        return LanNetworkResume.model_validate(response)

    def list_lan_network_checkpoints(self, network_id: str) -> List[LanNetworkCheckpoint]:
        """List a LAN network's network checkpoints, newest first."""
        response = self.client.request("GET", f"/sandbox/networks/{network_id}/checkpoints")
        return [LanNetworkCheckpoint.model_validate(c) for c in response["checkpoints"]]

    def get_lan_network_checkpoint(
        self, network_id: str, network_checkpoint_id: str
    ) -> LanNetworkCheckpoint:
        """Get one network checkpoint with its status and member checkpoints."""
        response = self.client.request(
            "GET", f"/sandbox/networks/{network_id}/checkpoints/{network_checkpoint_id}"
        )
        return LanNetworkCheckpoint.model_validate(response)

    def create_ssh_session(
        self, sandbox_id: str, public_key: str, ttl_seconds: Optional[int] = None
    ) -> SSHSession:
        """Authorize an ephemeral SSH key for a VM sandbox."""
        payload: Dict[str, Any] = {"public_key": public_key}
        if ttl_seconds is not None:
            payload["ttl_seconds"] = ttl_seconds
        response = self.client.request("POST", f"/sandbox/{sandbox_id}/ssh-session", json=payload)
        return SSHSession.model_validate(response)

    def close_ssh_session(self, sandbox_id: str, session_id: str) -> None:
        """Revoke an SSH session."""
        self.client.request("DELETE", f"/sandbox/{sandbox_id}/ssh-session/{session_id}")

    def set_network(
        self,
        sandbox_id: str,
        *,
        allow: Optional[List[str]] = None,
        deny: Optional[List[str]] = None,
        rules: Optional[Dict[str, HeaderRule]] = None,
    ) -> EgressPolicyStatus:
        """Replace the network rules of a running VM sandbox.

        Exactly one of ``allow`` or ``deny`` must be provided. Each call is a
        complete replacement, never a merge; use ``["*"]`` to allow or deny
        all destinations. ``rules`` (per-host HTTPS header substitution rules)
        joins the same complete replacement: pass the full set or None to
        clear them. New connections follow the replacement once ``applied``
        is true; established flows are not revoked.
        """
        payload = _network_update_payload(allow, deny, rules)

        response = self.client.request(
            "PUT",
            f"/sandbox/{sandbox_id}/egress-policy",
            json=payload,
        )
        return EgressPolicyStatus.model_validate(response)

    def get_localhost_forwards(self, sandbox_id: str) -> List[LocalhostForward]:
        """Get the localhost forwards of a running VM sandbox."""
        return self._local_forwards_request(sandbox_id, None)

    def set_localhost_forwards(
        self, sandbox_id: str, forwards: List[LocalhostForward]
    ) -> List[LocalhostForward]:
        """Replace the localhost forwards of a running VM sandbox; returns the new set.

        Each forward makes the sandbox's own loopback port reach the same port on a
        peer sandbox. The peer must share a LAN network whose rules allow the port.
        Each call is a complete replacement, never a merge; an empty list removes
        all forwards. Applied before this returns.
        """
        payload = {"forwards": [f.model_dump(by_alias=True) for f in forwards]}
        return self._local_forwards_request(sandbox_id, payload)

    def _local_forwards_request(
        self, sandbox_id: str, payload: Optional[Dict[str, Any]]
    ) -> List[LocalhostForward]:
        """GET (payload None) or POST sandboxd's local-forwards through the gateway."""
        reauthed = False
        while True:
            auth = self._auth_cache.get_or_refresh(sandbox_id)
            gateway_url = auth["gateway_url"].rstrip("/")
            url = f"{gateway_url}/{auth['user_ns']}/{auth['job_id']}/network/local-forwards"
            headers = {"Authorization": f"Bearer {auth['token']}"}
            try:
                if payload is None:
                    response = self._gateway_get(url, headers=headers, params={}, timeout=30)
                else:
                    response = self._gateway_post(url, headers=headers, timeout=30, json=payload)
                response.raise_for_status()
                return _parse_local_forwards(response.json())
            except httpx.HTTPStatusError as e:
                if _is_gateway_sandbox_terminated(e.response):
                    _raise_sandbox_gone(
                        sandbox_id, self._get_sandbox_error_context(sandbox_id), cause=e
                    )
                if e.response.status_code == 401 and self._should_retry_401(sandbox_id, reauthed):
                    reauthed = True
                    continue
                _raise_local_forwards_error(sandbox_id, e)
            except httpx.RequestError as e:
                raise APIError(
                    f"Localhost forwards request failed: {_format_exception_diagnostic(e)}"
                ) from e

    def bulk_delete(
        self,
        sandbox_ids: Optional[List[str]] = None,
        labels: Optional[List[str]] = None,
        team_id: Optional[str] = None,
        user_id: Optional[str] = None,
        all_users: bool = False,
    ) -> BulkDeleteSandboxResponse:
        """Bulk delete multiple sandboxes."""
        request = BulkDeleteSandboxRequest(
            sandbox_ids=sandbox_ids,
            labels=labels,
            team_id=team_id,
            user_id=user_id,
            all_users=all_users,
        )
        payload = request.model_dump(by_alias=False, exclude_none=True)
        scopes = self._operation_leases.start_drain(sandbox_ids or [])
        try:
            self._background_job_output_coordinator.cancel_sandboxes(
                scopes, "APIError: Sandbox is being deleted"
            )
            self._operation_leases.wait_for_drain(scopes)
            self._background_job_output_coordinator.cancel_sandboxes(
                scopes, "APIError: Sandbox is being deleted"
            )
            response = self.client.request(
                "DELETE",
                "/sandbox",
                json=payload,
            )
            result = BulkDeleteSandboxResponse.model_validate(response)
            for sandbox_id in result.succeeded:
                self._pending_lan_joins.pop(sandbox_id, None)
            return result
        finally:
            self._operation_leases.end_drain(scopes)

    def get_logs(self, sandbox_id: str) -> str:
        """Get sandbox logs via backend"""
        response = self.client.request("GET", f"/sandbox/{sandbox_id}/logs")
        logs_response = SandboxLogsResponse.model_validate(response)
        return logs_response.logs

    def execute_command(
        self,
        sandbox_id: str,
        command: str,
        working_dir: Optional[str] = None,
        env: Optional[Dict[str, str]] = None,
        timeout: Optional[int] = None,
        user: Optional[str] = None,
    ) -> CommandResponse:
        """Execute via gateway, optionally as an existing guest username."""
        self._auth_cache.get_or_refresh(sandbox_id)
        return self._execute_command_connect_rpc(
            sandbox_id=sandbox_id,
            command=command,
            working_dir=working_dir,
            env=env,
            timeout=timeout,
            user=user,
        )

    def _execute_command_connect_rpc(
        self,
        sandbox_id: str,
        command: str,
        working_dir: Optional[str] = None,
        env: Optional[Dict[str, str]] = None,
        timeout: Optional[int] = None,
        user: Optional[str] = None,
    ) -> CommandResponse:
        effective_timeout = timeout if timeout is not None else 300
        request = build_command_session_start_request(
            command=command, working_dir=working_dir, env=env, user=user
        )

        reauthed = False
        while True:
            auth = self._auth_cache.get_or_refresh(sandbox_id)
            gateway_url = auth["gateway_url"].rstrip("/")
            base_url = f"{gateway_url}/{auth['user_ns']}/{auth['job_id']}"
            headers = {"Authorization": f"Bearer {auth['token']}"}
            stdout_parts = bytearray()
            stderr_parts = bytearray()
            exit_code: Optional[int] = None
            stream_started = False

            command_lease = contextlib.ExitStack()
            rpc_client = ConnectClientSync(
                base_url,
                codec=GOOGLE_PROTOBUF_BINARY_CODEC,
                send_compression=None,
                http_client=_lease_command_client(self._command_pool, command_lease, base_url),
            )
            try:
                stream = rpc_client.execute_server_stream(
                    request=request,
                    method=COMMAND_SESSION_START_RPC_METHOD,
                    headers=headers,
                    timeout_ms=effective_timeout * 1000,
                )
                for event in stream:
                    stream_started = True
                    event_exit_code = collect_command_session_start_event(
                        event,
                        stdout_parts,
                        stderr_parts,
                    )
                    if event_exit_code is not None:
                        exit_code = event_exit_code

                if exit_code is None:
                    raise APIError("Command stream ended without exit code")

                return CommandResponse(
                    stdout=stdout_parts.decode("utf-8", errors="replace"),
                    stderr=stderr_parts.decode("utf-8", errors="replace"),
                    exit_code=exit_code,
                )
            except ConnectError as e:
                # Only re-auth before any stream event.
                if (
                    e.code == Code.UNAUTHENTICATED
                    and not stream_started
                    and self._should_retry_401(sandbox_id, reauthed)
                ):
                    reauthed = True
                    continue

                if e.code == Code.DEADLINE_EXCEEDED:
                    ctx = self._get_sandbox_error_context(sandbox_id)
                    if ctx["status"] in ("TERMINATED", "ERROR", "TIMEOUT"):
                        _raise_not_running_error(sandbox_id, ctx, command=command, cause=e)
                    raise CommandTimeoutError(sandbox_id, command, effective_timeout) from e

                if e.code == Code.NOT_FOUND:
                    _raise_sandbox_gone(
                        sandbox_id,
                        self._get_sandbox_error_context(sandbox_id),
                        cause=e,
                        command=command,
                    )

                raise APIError(f"Connect RPC failed ({e.code.value}): {e.message}") from e
            except APIError:
                raise
            except Exception as e:
                raise APIError(f"Request failed: {e.__class__.__name__}: {e}") from e
            finally:
                rpc_client.close()
                command_lease.close()

    def start_background_job(
        self,
        sandbox_id: str,
        command: str,
        working_dir: Optional[str] = None,
        env: Optional[Dict[str, str]] = None,
        user: Optional[str] = None,
    ) -> BackgroundJob:
        """Start a long-running command in the background.

        Returns immediately with a job handle. Use get_background_job() to check
        status and retrieve results.

        Args:
            sandbox_id: The sandbox ID
            command: Command to execute
            working_dir: Working directory for command execution
            env: Environment variables
            user: Existing guest username; omitted preserves the sandbox default.

        Returns:
            BackgroundJob with job_id and file paths for polling
        """
        job_id = uuid.uuid4().hex[:8]
        stdout_log_file = f"/tmp/job_{job_id}.stdout.log"
        stderr_log_file = f"/tmp/job_{job_id}.stderr.log"
        exit_file = f"/tmp/job_{job_id}.exit"
        launch_dir = f"/tmp/job_{job_id}.launch"
        pid_file = f"{launch_dir}/pid"

        env_prefix = ""
        if env:
            exports = []
            for k, v in env.items():
                _validate_env_key(k)
                exports.append(f"export {k}={shlex.quote(v)}")
            env_prefix = "; ".join(exports)
            if env_prefix:
                env_prefix += "; "

        dir_prefix = f"cd {shlex.quote(working_dir)} || exit 1; " if working_dir else ""
        command_body = f"{env_prefix}{dir_prefix}{command}"
        # Guest users may lack a home dir; the job cds into an absolute working_dir itself.
        launch_cwd = "/" if working_dir and working_dir.startswith("/") else None
        exit_file_quoted = shlex.quote(exit_file)
        stdout_log_file_quoted = shlex.quote(stdout_log_file)
        stderr_log_file_quoted = shlex.quote(stderr_log_file)
        launch_dir_quoted = shlex.quote(launch_dir)
        # The job records its PID (for liveness checks while it has no exit file), acknowledges
        # the launch, then releases the launch output streams. Wrap command in subshell so 'exit'
        # terminates the subshell, not the outer shell, and 'echo $?' always runs.
        # The newline before ')' lets a caller command ending in a heredoc delimiter terminate.
        sh_command = (
            f"echo $$ > {shlex.quote(pid_file)} || exit 1; echo started; exec > /dev/null 2>&1; "
            f"({command_body}\n) > {stdout_log_file_quoted} 2> {stderr_log_file_quoted}; "
            f"echo $? > {exit_file_quoted}"
        )
        quoted_sh_command = shlex.quote(sh_command)

        # mkdir is the launch's idempotency guard: after an ambiguous timeout, only one attempt
        # can create it and run the user command. The command substitution returns once the job
        # acknowledges or dies, so a job that cannot start (e.g. on a full disk) fails the launch.
        bg_cmd = (
            f"mkdir {launch_dir_quoted} || {{ test -d {launch_dir_quoted}; exit; }}; "
            f"ack=$(nohup sh -c {quoted_sh_command} < /dev/null 2>&1 &); "
            'test "$ack" = started || { echo "job did not start${ack:+: $ack}" >&2; exit 1; }'
        )
        for attempt in range(_BACKGROUND_JOB_LAUNCH_ATTEMPTS):
            try:
                launch = _transient_exec_retry(self.execute_command)(
                    sandbox_id,
                    bg_cmd,
                    working_dir=launch_cwd,
                    timeout=_BACKGROUND_JOB_LAUNCH_TIMEOUT_SECONDS,
                    user=user,
                )
                break
            except CommandTimeoutError:
                if attempt == _BACKGROUND_JOB_LAUNCH_ATTEMPTS - 1:
                    raise
                time.sleep(_BACKGROUND_JOB_LAUNCH_BACKOFF_SECONDS * 2**attempt)
        if launch.exit_code != 0:
            raise APIError(f"Failed to launch background job {job_id}: {launch.stderr.strip()}")

        return BackgroundJob(
            job_id=job_id,
            sandbox_id=sandbox_id,
            stdout_log_file=stdout_log_file,
            stderr_log_file=stderr_log_file,
            exit_file=exit_file,
        )

    def get_background_job(
        self,
        sandbox_id: str,
        job: BackgroundJob,
        timeout: Optional[int] = None,
    ) -> BackgroundJobStatus:
        """Check the status of a background job.

        Args:
            sandbox_id: The sandbox ID
            job: The BackgroundJob handle from start_background_job()
            timeout: Optional output-retrieval deadline in seconds after the
                exit file is observed. When None, a bounded SDK default applies.

        Returns:
            BackgroundJobStatus with completed flag, and exit_code/stdout if
            done. stdout/stderr hold at most the last JOB_OUTPUT_TAIL_BYTES
            of each stream; the *_truncated flags report dropped output.
        """

        snapshot = self.get_background_job_status(sandbox_id, job, timeout=timeout)
        if not snapshot.completed:
            return BackgroundJobStatus(job_id=job.job_id, completed=False)
        assert snapshot.exit_code is not None
        return self._background_job_output_coordinator.get(job, snapshot.exit_code, timeout)

    @_transient_exec_retry
    def _get_background_job_status_unleased(
        self,
        sandbox_id: str,
        job: BackgroundJob,
        timeout: Optional[int],
    ) -> BackgroundJobStatusSnapshot:
        response = self.execute_command(
            sandbox_id, _background_job_status_command(job), timeout=timeout
        )
        status = response.stdout.strip()
        if status == "lost":
            raise APIError(f"Background job {job.job_id} exited without recording an exit code")
        exit_code = int(status) if status else None
        return BackgroundJobStatusSnapshot(
            sandbox_id=sandbox_id,
            job_id=job.job_id,
            completed=exit_code is not None,
            exit_code=exit_code,
        )

    def get_background_job_status(
        self,
        sandbox_id: str,
        job: BackgroundJob,
        timeout: Optional[int] = None,
    ) -> BackgroundJobStatusSnapshot:
        """Return completion metadata without downloading stdout or stderr."""
        lease = self._operation_leases.acquire(sandbox_id)
        try:
            return self._get_background_job_status_unleased(sandbox_id, job, timeout)
        finally:
            lease.release()

    def _request_background_job_status_batch(
        self,
        jobs: List[BackgroundJob],
        timeout: Optional[int] = None,
    ) -> Optional[BatchBackgroundJobStatusResponse]:
        """Return one raw platform batch, or None when the endpoint is unavailable."""
        if self._background_job_status_batch_supported is False:
            return None
        try:
            response = self.client.request(
                "POST",
                "/sandbox/background-jobs/status:batchGet",
                json={
                    "jobs": [{"sandbox_id": job.sandbox_id, "job_id": job.job_id} for job in jobs]
                },
                timeout=timeout if timeout is not None else 30,
                idempotent_post=True,
            )
        except APIError as exc:
            if "HTTP 404" in str(exc) or "HTTP 405" in str(exc):
                self._background_job_status_batch_supported = False
                return None
            raise
        self._background_job_status_batch_supported = True
        return BatchBackgroundJobStatusResponse.model_validate(response)

    def _reconcile_background_job_liveness(
        self,
        jobs: List[BackgroundJob],
        results: dict[tuple[str, str], BackgroundJobStatusSnapshot | _BatchItemError],
        timeout: int | None,
    ) -> None:
        # The platform batch only checks exit files. Probe pending jobs using the
        # same guest-side identity check as direct polling, once per sandbox.
        groups = _background_job_probe_groups(jobs, results)
        if not groups:
            return
        deadline = time.monotonic() + (30 if timeout is None else timeout)

        def probe(group: list[BackgroundJob]):
            try:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise APIError("Background job liveness probe deadline exceeded")
                response = self.execute_command(
                    group[0].sandbox_id,
                    _background_job_probe_command(group),
                    timeout=max(1, math.ceil(remaining)),
                )
                return _parse_background_job_probe(group, response)
            except Exception as exc:
                return {(job.sandbox_id, job.job_id): _BatchItemError(exc) for job in group}

        if not self._background_job_probe_lock.acquire(timeout=max(0, deadline - time.monotonic())):
            error = APIError("Background job liveness probe deadline exceeded")
            for group in groups:
                results.update({(j.sandbox_id, j.job_id): _BatchItemError(error) for j in group})
            return
        try:
            with ThreadPoolExecutor(
                max_workers=min(len(groups), MAX_CONCURRENT_BACKGROUND_JOB_PROBES)
            ) as executor:
                for group_results in executor.map(probe, groups):
                    results.update(group_results)
        finally:
            self._background_job_probe_lock.release()

    def _get_background_job_statuses_legacy_unleased(
        self,
        jobs: List[BackgroundJob],
        timeout: Optional[int],
    ) -> List[BackgroundJobStatusSnapshot]:
        return [
            self._get_background_job_status_unleased(job.sandbox_id, job, timeout) for job in jobs
        ]

    def _get_background_job_statuses_unleased(
        self,
        jobs: List[BackgroundJob],
        timeout: int | None,
    ) -> List[BackgroundJobStatusSnapshot]:
        body = self._request_background_job_status_batch(jobs, timeout)
        if body is None:
            return self._get_background_job_statuses_legacy_unleased(jobs, timeout)
        if body.errors:
            details = "; ".join(
                f"{error.sandbox_id}/{error.job_id}: {error.message}" for error in body.errors
            )
            if any(error.code == "NOT_VM" for error in body.errors):
                raise BatchStatusUnsupportedError(details)
            raise APIError(f"Background job batch status failed: {details}")
        runtime_statuses = {(status.sandbox_id, status.job_id): status for status in body.statuses}
        results: list[BackgroundJobStatusSnapshot] = []
        for job in jobs:
            runtime_status = runtime_statuses.get((job.sandbox_id, job.job_id))
            if runtime_status is None:
                raise APIError(f"VM batch status response omitted job {job.job_id}")
            if runtime_status.completed and runtime_status.exit_code is None:
                raise APIError(f"Completed VM background job {job.job_id} omitted exit_code")
            results.append(runtime_status)
        reconciled = {(status.sandbox_id, status.job_id): status for status in results}
        self._reconcile_background_job_liveness(jobs, reconciled, timeout)
        ordered = []
        for job in jobs:
            status = reconciled[(job.sandbox_id, job.job_id)]
            if isinstance(status, _BatchItemError):
                raise status.error
            ordered.append(status)
        return ordered

    def get_background_job_statuses(
        self,
        jobs: List[BackgroundJob],
        timeout: Optional[int] = None,
    ) -> List[BackgroundJobStatusSnapshot]:
        """Return ordered VM completion metadata without downloading output."""
        _validate_background_job_batch(jobs)
        leases = self._operation_leases.acquire_many([job.sandbox_id for job in jobs])
        try:
            return self._get_background_job_statuses_unleased(jobs, timeout)
        finally:
            for lease in leases:
                lease.release()

    def get_background_jobs(
        self,
        jobs: List[BackgroundJob],
        timeout: Optional[int] = None,
    ) -> List[BackgroundJobStatus]:
        """Get ordered VM status and hydrate output for completed jobs."""
        snapshots = self.get_background_job_statuses(jobs, timeout=timeout)
        results: List[Optional[BackgroundJobStatus]] = [None] * len(jobs)
        completed: List[tuple[int, BackgroundJob, int]] = []
        for index, (job, snapshot) in enumerate(zip(jobs, snapshots)):
            if not snapshot.completed:
                results[index] = BackgroundJobStatus(job_id=job.job_id, completed=False)
            else:
                assert snapshot.exit_code is not None
                completed.append((index, job, snapshot.exit_code))

        if completed:
            output_phase_started = time.monotonic()
            executor = ThreadPoolExecutor(
                max_workers=min(self._background_job_output_concurrency, len(completed)),
                thread_name_prefix="prime-job-output",
            )
            try:
                futures = {
                    executor.submit(
                        self._background_job_output_coordinator.get,
                        job,
                        exit_code,
                        timeout,
                        output_phase_started,
                    ): index
                    for index, job, exit_code in completed
                }
                for future, index in futures.items():
                    results[index] = future.result()
            finally:
                executor.shutdown(wait=True, cancel_futures=True)
        if any(result is None for result in results):
            raise RuntimeError("Background job output hydration omitted a result")
        return [result for result in results if result is not None]

    def _read_background_job_output_stream(
        self,
        sandbox_id: str,
        path: str,
        deadline: float,
        timeout: Optional[int],
    ) -> tuple[Optional[_BackgroundJobOutputStream], Optional[str]]:
        output_timeout = (
            float(timeout) if timeout is not None else BACKGROUND_JOB_OUTPUT_FETCH_TIMEOUT_SECONDS
        )
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None, f"Output retrieval deadline exceeded after {output_timeout:g}s"
        request_timeout = max(1, min(timeout if timeout is not None else 30, math.ceil(remaining)))
        try:
            response = self.read_file(
                sandbox_id,
                path,
                timeout=request_timeout,
                offset=-JOB_OUTPUT_TAIL_BYTES,
                length=JOB_OUTPUT_TAIL_BYTES,
            )
            return _BackgroundJobOutputStream(response.content, bool(response.truncated)), None
        except SandboxFileNotFoundError:
            return _BackgroundJobOutputStream("", False), None
        except APIError as exc:
            return None, _format_exception_diagnostic(exc)

    def _get_completed_background_job_output(
        self,
        sandbox_id: str,
        job: BackgroundJob,
        exit_code: int,
        timeout: Optional[int],
    ) -> BackgroundJobStatus:
        """Compatibility wrapper for coordinated output hydration."""
        return self._background_job_output_coordinator.get(job, exit_code, timeout)

    def _fetch_background_job_statuses(
        self, keys: List[tuple[str, str]]
    ) -> Dict[tuple[str, str], BackgroundJobStatusSnapshot | _BatchItemError]:
        """Fetch one coalesced VM job batch for concurrent run waiters."""
        jobs = [_canonical_background_job(sandbox_id, job_id) for sandbox_id, job_id in keys]
        body = self._request_background_job_status_batch(jobs)
        if body is None:
            results: Dict[tuple[str, str], BackgroundJobStatusSnapshot | _BatchItemError] = {}
            for job in jobs:
                key = (job.sandbox_id, job.job_id)
                try:
                    results[key] = self._get_background_job_statuses_legacy_unleased([job], None)[0]
                except Exception as exc:
                    results[key] = _BatchItemError(exc)
            return results

        results: Dict[tuple[str, str], BackgroundJobStatusSnapshot | _BatchItemError] = {}
        for error in body.errors:
            key = (error.sandbox_id, error.job_id)
            details = f"{error.sandbox_id}/{error.job_id}: {error.message}"
            exc = (
                BatchStatusUnsupportedError(details)
                if error.code == "NOT_VM"
                else APIError(f"Background job batch status failed: {details}")
            )
            results[key] = _BatchItemError(exc)

        runtime_statuses = {(status.sandbox_id, status.job_id): status for status in body.statuses}
        for job in jobs:
            key = (job.sandbox_id, job.job_id)
            if key in results:
                continue
            runtime_status = runtime_statuses.get(key)
            if runtime_status is None:
                continue
            if runtime_status.completed and runtime_status.exit_code is None:
                results[key] = _BatchItemError(
                    APIError(f"Completed VM background job {job.job_id} omitted exit_code")
                )
                continue
            results[key] = runtime_status
        self._reconcile_background_job_liveness(jobs, results, None)
        return results

    def run_background_job(
        self,
        sandbox_id: str,
        command: str,
        timeout: int = 900,
        working_dir: Optional[str] = None,
        env: Optional[Dict[str, str]] = None,
        poll_interval: int = 3,
    ) -> BackgroundJobStatus:
        """Run a command in the background and wait for completion.

        Combines start_background_job() + polling into a single call.
        Use this for long-running commands that would exceed HTTP timeouts
        with execute_command().

        Args:
            sandbox_id: The sandbox ID
            command: Command to execute
            timeout: Maximum seconds to wait for completion
            working_dir: Working directory for command execution
            env: Environment variables
            poll_interval: Initial seconds between status polls. The interval
                backs off to a maximum of 20 seconds as the job ages.

        Returns:
            BackgroundJobStatus with exit_code, stdout, stderr

        Raises:
            CommandTimeoutError: If command doesn't complete within timeout
            SandboxNotRunningError: If the sandbox terminates while the command is running
        """
        job = self.start_background_job(sandbox_id, command, working_dir=working_dir, env=env)
        deadline = time.monotonic() + timeout
        poll_delay = min(float(poll_interval), BACKGROUND_JOB_POLL_MAX_DELAY)
        while True:
            try:
                snapshot = self._background_job_status_batcher.get((sandbox_id, job.job_id))
            except APIError as error:
                # Error classification gets a separate bounded grace period so a
                # status poll that overruns the job deadline can still report that
                # the sandbox terminated.
                ctx = self._get_sandbox_error_context(
                    sandbox_id,
                    timeout=_SANDBOX_ERROR_CONTEXT_TIMEOUT_SECONDS,
                )
                if ctx["status"] in ("TERMINATED", "ERROR", "TIMEOUT"):
                    _raise_not_running_error(sandbox_id, ctx, command=command, cause=error)
                raise
            if snapshot.completed:
                assert snapshot.exit_code is not None
                return self._background_job_output_coordinator.get(job, snapshot.exit_code, None)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(poll_delay, remaining))
            poll_delay = _next_background_job_poll_delay(poll_delay)
        raise CommandTimeoutError(sandbox_id, command, timeout)

    def wait_for_creation(
        self,
        sandbox_id: str,
        max_attempts: int = 60,
        stability_checks: int = 1,
        image_build_timeout_seconds: int = 3000,
    ) -> None:
        """Wait for sandbox to be running and stable.

        Args:
            sandbox_id: The sandbox ID to wait for
            max_attempts: Defines the wall-clock budget for the wait, expressed
                in polls of the legacy fixed-interval schedule (see
                `_creation_timeout_seconds`). Status polls now back off, so this
                bounds elapsed time rather than the literal number of requests.
                Reaching RUNNING starts a fresh budget of the same size for the
                reachability phase, so a wait that gets that far can take up to
                twice this long.
            stability_checks: Number of consecutive successful reachability checks required
            image_build_timeout_seconds: Separate wall-clock budget while the
                platform auto-builds the VM image for a first-use image (the
                sandbox stays PENDING with pending_image_build_id set). That
                phase polls slowly and does not consume the creation budget.
        """
        consecutive_successes = 0
        image_build_deadline: Optional[float] = None
        timeout_seconds = _creation_timeout_seconds(max_attempts)
        deadline = time.monotonic() + timeout_seconds
        poll_index = 0
        reachability_phase = False
        last_reachability_error: BaseException | None = None
        while time.monotonic() < deadline:
            sandbox = self._sandbox_status_batcher.get(sandbox_id)
            if sandbox.status == "RUNNING":
                if not reachability_phase:
                    reachability_phase = True
                    deadline = time.monotonic() + timeout_seconds
                    poll_index = 0
                lease = self._poll_leases.acquire(sandbox_id)
                try:
                    try:
                        reachable = self._is_sandbox_reachable(sandbox_id)
                    finally:
                        lease.release()
                except Exception as error:
                    if not _is_retryable_reachability_error(error):
                        raise
                    last_reachability_error = error
                    reachable = False
                if reachable:
                    consecutive_successes += 1
                    if consecutive_successes >= stability_checks:
                        self._join_pending_lan([sandbox_id])
                        return
                    # Small delay between stability checks
                    time.sleep(0.5)
                    continue
                else:
                    # Reset counter if check fails
                    consecutive_successes = 0
            elif sandbox.status in ["ERROR", "TERMINATED", "TIMEOUT"]:
                ctx = {
                    "status": sandbox.status,
                    "error_type": sandbox.error_type,
                    "error_message": sandbox.error_message,
                }
                _raise_not_running_error(sandbox.sandbox_id, ctx)
            elif _is_waiting_for_image_build(sandbox):
                # The platform is building the VM image for this sandbox; it
                # starts on its own once the build completes. This phase runs on
                # its own budget, so hold the creation deadline back while it
                # lasts and reset the backoff for when the sandbox starts.
                if image_build_deadline is None:
                    image_build_deadline = time.monotonic() + image_build_timeout_seconds
                if time.monotonic() >= image_build_deadline:
                    raise SandboxNotRunningError(
                        sandbox_id,
                        message="Timeout waiting for the VM image build",
                    )
                time.sleep(10)
                deadline = time.monotonic() + timeout_seconds
                poll_index = 0
                continue

            # Never sleep past the deadline. The loop only re-checks it on the
            # next iteration, so an uncapped backoff delay would let the wait
            # run up to CREATION_POLL_MAX_DELAY (plus jitter) beyond the budget.
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(_creation_poll_delay(poll_index), remaining))
            poll_index += 1
        if reachability_phase:
            error = _reachability_timeout_error(
                sandbox_id,
                timeout_seconds,
                last_reachability_error,
            )
            raise error from last_reachability_error
        raise SandboxNotRunningError(
            sandbox_id,
            message=f"Sandbox did not reach RUNNING within {timeout_seconds:g}s",
        )

    def bulk_wait_for_creation(
        self,
        sandbox_ids: List[str],
        max_attempts: int = 60,
        image_build_timeout_seconds: int = 3000,
    ) -> Dict[str, str]:
        """Wait for up to 100 sandboxes using the batch lifecycle endpoint.

        Sandboxes PENDING on an automatic VM image build (first use of an
        image) are waited on a separate slower budget bounded by
        image_build_timeout_seconds instead of consuming max_attempts.
        """
        _validate_unique_batch_values(sandbox_ids, "sandbox_ids")
        final_statuses: Dict[str, str] = {}
        last_reachability_errors: Dict[str, BaseException] = {}
        image_build_deadline: Optional[float] = None

        attempt = 0
        while attempt < max_attempts:
            try:
                leases = self._poll_leases.acquire_many(sandbox_ids)
                try:
                    try:
                        response = self.get_sandbox_statuses(sandbox_ids)
                    except BatchStatusUnsupportedError:
                        outcomes = self._fetch_sandbox_statuses(sandbox_ids)
                        snapshots = []
                        for sandbox_id in sandbox_ids:
                            outcome = outcomes[sandbox_id]
                            if isinstance(outcome, _BatchItemError):
                                raise outcome.error
                            snapshots.append(outcome)
                        response = BatchSandboxStatusResponse(
                            statuses=snapshots,
                            errors=[],
                        )
                finally:
                    for lease in leases:
                        lease.release()
            except Exception as exc:
                if "429" in str(exc) or "Too Many Requests" in str(exc):
                    time.sleep(min(2**attempt, 60))
                    continue
                raise

            if response.errors:
                failures = [(error.sandbox_id, error.code) for error in response.errors]
                raise RuntimeError(f"Sandboxes unavailable: {failures}")

            total_running = 0
            all_failed = []
            total_image_build_waiting = 0
            for snapshot in response.statuses:
                status_value = snapshot.status.value
                if status_value == "RUNNING":
                    total_running += 1
                    final_statuses[snapshot.sandbox_id] = status_value
                elif status_value in ["ERROR", "TERMINATED", "TIMEOUT"]:
                    all_failed.append((snapshot.sandbox_id, status_value))
                    final_statuses[snapshot.sandbox_id] = status_value
                elif _is_waiting_for_image_build(snapshot):
                    total_image_build_waiting += 1

            if all_failed:
                raise RuntimeError(f"Sandboxes failed: {all_failed}")

            if total_running == len(sandbox_ids):
                all_reachable = True
                for sandbox_id in sandbox_ids:
                    if final_statuses.get(sandbox_id) == "RUNNING":
                        lease = self._poll_leases.acquire(sandbox_id)
                        try:
                            try:
                                reachable = self._is_sandbox_reachable(sandbox_id)
                            finally:
                                lease.release()
                        except Exception as error:
                            if not _is_retryable_reachability_error(error):
                                raise
                            last_reachability_errors[sandbox_id] = error
                            reachable = False
                        if not reachable:
                            all_reachable = False
                            final_statuses.pop(sandbox_id, None)

                if all_reachable:
                    self._join_pending_lan(sandbox_ids)
                    return final_statuses

            if total_image_build_waiting:
                # At least one sandbox is waiting on an automatic VM image
                # build; poll slowly on the image-build budget instead of
                # consuming the normal attempts.
                if image_build_deadline is None:
                    image_build_deadline = time.monotonic() + image_build_timeout_seconds
                if time.monotonic() < image_build_deadline:
                    time.sleep(10)
                    continue
                break

            attempt += 1
            sleep_time = 1 if attempt <= 5 else 2
            time.sleep(sleep_time)

        for sandbox_id in sandbox_ids:
            if sandbox_id not in final_statuses:
                final_statuses[sandbox_id] = "TIMEOUT"

        detail = ""
        if last_reachability_errors:
            errors = {
                sandbox_id: f"{error.__class__.__name__}: {error}"
                for sandbox_id, error in last_reachability_errors.items()
            }
            detail = f" Last reachability errors: {errors}"
        raise RuntimeError(
            f"Timeout waiting for sandboxes to be ready. Status: {final_statuses}.{detail}"
        )

    def upload_file(
        self,
        sandbox_id: str,
        file_path: str,
        local_file_path: str,
        timeout: Optional[int] = None,
    ) -> FileUploadResponse:
        """Upload file directly via gateway"""
        if not os.path.exists(local_file_path):
            raise FileNotFoundError(f"Local file not found: {local_file_path}")

        effective_timeout = timeout if timeout is not None else 300

        with open(local_file_path, "rb") as f:
            file_content = f.read()

        reauthed = False
        attempt = 0
        for _ in range(MAX_GATEWAY_ATTEMPTS):
            auth = self._auth_cache.get_or_refresh(sandbox_id)
            url = f"{auth['gateway_url']}/{auth['user_ns']}/{auth['job_id']}/upload"
            headers = {"Authorization": f"Bearer {auth['token']}"}
            try:
                files = {"file": (os.path.basename(local_file_path), file_content)}
                params = {"path": file_path, "sandbox_id": sandbox_id}
                response = self._gateway_post(
                    url, headers=headers, timeout=effective_timeout, files=files, params=params
                )
                response.raise_for_status()
                return FileUploadResponse.model_validate(response.json())
            except httpx.TimeoutException as e:
                raise UploadTimeoutError(sandbox_id, file_path, effective_timeout) from e
            except httpx.HTTPStatusError as e:
                if e.response.status_code == 507:
                    raise SandboxDiskFullError(
                        f"Upload failed: sandbox disk is full (no space left). "
                        f"Details: {e.response.text}"
                    ) from e
                if _is_gateway_sandbox_terminated(e.response):
                    _raise_sandbox_gone(
                        sandbox_id, self._get_sandbox_error_context(sandbox_id), cause=e
                    )
                if e.response.status_code == 401 and self._should_retry_401(sandbox_id, reauthed):
                    reauthed = True
                    continue
                if e.response.status_code == 409:
                    if self._should_retry_409(sandbox_id, e, attempt):
                        attempt += 1
                        continue
                elif self._should_retry_upload_error(e, attempt):
                    attempt += 1
                    continue
                error_details = (
                    f"HTTP {e.response.status_code} {e.request.method} "
                    f"{e.request.url}: {e.response.text}"
                )
                raise APIError(f"Upload failed: {error_details}") from e
            except httpx.RequestError as e:
                req = getattr(e, "request", None)
                method = getattr(req, "method", "?")
                u = getattr(req, "url", "?")
                raise APIError(f"Upload failed: {e.__class__.__name__} at {method} {u}: {e}") from e
            except Exception as e:
                raise APIError(f"Upload failed: {e.__class__.__name__}: {e}") from e

        raise APIError("Upload failed after retries")

    def upload_bytes(
        self,
        sandbox_id: str,
        file_path: str,
        file_bytes: bytes,
        filename: str,
        timeout: Optional[int] = None,
    ) -> FileUploadResponse:
        """Upload bytes directly to sandbox via gateway without writing to disk

        Args:
            sandbox_id: The sandbox ID
            file_path: Remote path in the sandbox where the file will be saved
            file_bytes: The bytes content to upload
            filename: Name for the file (used in multipart form)
            timeout: Optional timeout in seconds
        """
        effective_timeout = timeout if timeout is not None else 300

        reauthed = False
        # `attempt` counts only transient (409/5xx/408) retries, capped by the
        # helpers at MAX_409_RETRIES; the single 401 re-auth is bounded by
        # `reauthed`. The loop bound is a backstop sized for both budgets.
        attempt = 0
        for _ in range(MAX_GATEWAY_ATTEMPTS):
            auth = self._auth_cache.get_or_refresh(sandbox_id)
            url = f"{auth['gateway_url']}/{auth['user_ns']}/{auth['job_id']}/upload"
            headers = {"Authorization": f"Bearer {auth['token']}"}
            try:
                files = {"file": (filename, file_bytes)}
                params = {"path": file_path, "sandbox_id": sandbox_id}
                response = self._gateway_post(
                    url, headers=headers, timeout=effective_timeout, files=files, params=params
                )
                response.raise_for_status()
                return FileUploadResponse.model_validate(response.json())
            except httpx.TimeoutException:
                raise UploadTimeoutError(sandbox_id, file_path, effective_timeout)
            except httpx.HTTPStatusError as e:
                if e.response.status_code == 507:
                    raise SandboxDiskFullError(
                        f"Upload failed: sandbox disk is full (no space left). "
                        f"Details: {e.response.text}"
                    ) from e
                if _is_gateway_sandbox_terminated(e.response):
                    _raise_sandbox_gone(
                        sandbox_id, self._get_sandbox_error_context(sandbox_id), cause=e
                    )
                if e.response.status_code == 401 and self._should_retry_401(sandbox_id, reauthed):
                    reauthed = True
                    continue
                if e.response.status_code == 409:
                    if self._should_retry_409(sandbox_id, e, attempt):
                        attempt += 1
                        continue
                elif self._should_retry_upload_error(e, attempt):
                    attempt += 1
                    continue
                error_details = f"HTTP {e.response.status_code}: {e.response.text}"
                raise APIError(f"Upload failed: {error_details}")
            except Exception as e:
                raise APIError(f"Upload failed: {str(e)}")

        raise APIError("Upload failed after retries")

    def download_file(
        self,
        sandbox_id: str,
        file_path: str,
        local_file_path: str,
        timeout: Optional[int] = None,
    ) -> None:
        """Download file directly via gateway"""
        params = {"path": file_path, "sandbox_id": sandbox_id}

        effective_timeout = timeout if timeout is not None else 300

        reauthed = False
        attempt = 0
        for _ in range(MAX_GATEWAY_ATTEMPTS):
            auth = self._auth_cache.get_or_refresh(sandbox_id)
            url = f"{auth['gateway_url']}/{auth['user_ns']}/{auth['job_id']}/download"
            headers = {"Authorization": f"Bearer {auth['token']}"}
            try:
                response = self._gateway_get(
                    url, headers=headers, params=params, timeout=effective_timeout
                )
                response.raise_for_status()

                dir_path = os.path.dirname(local_file_path)
                if dir_path:
                    os.makedirs(dir_path, exist_ok=True)

                with open(local_file_path, "wb") as f:
                    f.write(response.content)
                return
            except httpx.TimeoutException as e:
                raise DownloadTimeoutError(sandbox_id, file_path, effective_timeout) from e
            except httpx.HTTPStatusError as e:
                if _is_gateway_sandbox_terminated(e.response):
                    _raise_sandbox_gone(
                        sandbox_id, self._get_sandbox_error_context(sandbox_id), cause=e
                    )
                if e.response.status_code == 401 and self._should_retry_401(sandbox_id, reauthed):
                    reauthed = True
                    continue
                if e.response.status_code == 409:
                    if self._should_retry_409(sandbox_id, e, attempt):
                        attempt += 1
                        continue
                error_details = (
                    f"HTTP {e.response.status_code} {e.request.method} "
                    f"{e.request.url}: {e.response.text}"
                )
                raise APIError(f"Download failed: {error_details}") from e
            except httpx.RequestError as e:
                req = getattr(e, "request", None)
                method = getattr(req, "method", "?")
                u = getattr(req, "url", "?")
                raise APIError(
                    f"Download failed: {e.__class__.__name__} at {method} {u}: {e}"
                ) from e
            except Exception as e:
                raise APIError(f"Download failed: {e.__class__.__name__}: {e}") from e

        raise APIError("Download failed after retries")

    def read_file(
        self,
        sandbox_id: str,
        file_path: str,
        timeout: Optional[int] = None,
        offset: Optional[int] = None,
        length: Optional[int] = None,
    ) -> ReadFileResponse:
        """Read a file (or a byte window of it) from a sandbox via gateway.

        offset/length require server-side windowed-read support. VM sandboxes
        don't support it yet: they ignore both params, return the whole file
        (subject to the read size limit), and omit total_size/offset/truncated
        from the response (detectable via ``response.offset is None``).
        """
        params: Dict[str, Any] = {"path": file_path}
        if offset is not None:
            params["offset"] = offset
        if length is not None:
            params["length"] = length

        effective_timeout = timeout if timeout is not None else 30

        reauthed = False
        # `attempt` counts only transient (409/5xx/408) retries, capped by the
        # helpers at MAX_409_RETRIES; the single 401 re-auth is bounded by
        # `reauthed`. The loop bound is a backstop sized for both budgets.
        attempt = 0
        for _ in range(MAX_GATEWAY_ATTEMPTS):
            auth = self._auth_cache.get_or_refresh(sandbox_id)
            gateway_url = auth["gateway_url"].rstrip("/")
            url = f"{gateway_url}/{auth['user_ns']}/{auth['job_id']}/read-file"
            headers = {"Authorization": f"Bearer {auth['token']}"}
            try:
                response = self._gateway_read_file_get(
                    url, headers=headers, params=params, timeout=effective_timeout
                )
                response.raise_for_status()
                return ReadFileResponse.model_validate(response.json())
            except httpx.TimeoutException as e:
                raise APIError(
                    f"Read file timed out after {effective_timeout}s "
                    f"({e.__class__.__name__}): {file_path}"
                ) from e
            except httpx.HTTPStatusError as e:
                if _is_gateway_sandbox_terminated(e.response):
                    _raise_sandbox_gone(
                        sandbox_id, self._get_sandbox_error_context(sandbox_id), cause=e
                    )
                if e.response.status_code == 401 and self._should_retry_401(sandbox_id, reauthed):
                    reauthed = True
                    continue
                if e.response.status_code == 404:
                    raise SandboxFileNotFoundError(f"File not found: {file_path}") from e
                if e.response.status_code == 413:
                    raise SandboxFileTooLargeError(
                        f"File too large to read: {file_path}: {e.response.text}"
                    ) from e
                if e.response.status_code == 409:
                    if self._should_retry_409(sandbox_id, e, attempt):
                        attempt += 1
                        continue
                error_details = (
                    f"HTTP {e.response.status_code} {e.request.method} "
                    f"{e.request.url}: {e.response.text}"
                )
                raise APIError(f"Read file failed: {error_details}") from e
            except httpx.RequestError as e:
                req = getattr(e, "request", None)
                method = getattr(req, "method", "?")
                u = getattr(req, "url", "?")
                raise APIError(
                    f"Read file failed at {method} {u}: {_format_exception_diagnostic(e)}"
                ) from e
            except Exception as e:
                raise APIError(f"Read file failed: {e.__class__.__name__}: {e}") from e

        raise APIError("Read file failed after retries")


class AsyncSandboxClient:
    """Async client for sandbox API operations"""

    def __init__(
        self,
        api_key: Optional[str] = None,
        max_connections: int = 1000,
        max_keepalive_connections: int = 200,
        *,
        background_job_output_concurrency: int = MAX_CONCURRENT_BACKGROUND_JOB_OUTPUT_READS,
        background_job_output_queue_size: int = MAX_PENDING_BACKGROUND_JOB_OUTPUTS,
        background_job_output_cache_bytes: int = BACKGROUND_JOB_OUTPUT_CACHE_BYTES,
    ):
        """Initialize async sandbox client

        Args:
            api_key: Optional API key (reads from config if not provided)
            max_connections: Maximum number of concurrent connections (default: 1000)
            max_keepalive_connections: Maximum keep-alive connections (default: 200)
            background_job_output_concurrency: Maximum completed jobs downloading output at once
            background_job_output_queue_size: Maximum unique completed jobs waiting for output
            background_job_output_cache_bytes: Maximum client-local successful output cache size
        """
        _validate_background_job_output_limits(
            background_job_output_concurrency,
            background_job_output_queue_size,
            background_job_output_cache_bytes,
        )
        self.client = AsyncAPIClient(api_key=api_key, user_agent=_build_user_agent())
        self._auth_cache = AsyncSandboxAuthCache(
            self.client.config.config_dir / "sandbox_auth_cache.json",
            self.client,
        )
        # Connection pool configuration
        self._max_connections = max_connections
        self._max_keepalive_connections = max_keepalive_connections
        # Shared httpx client for gateway operations (upload/download/execute)
        # Initialized lazily to allow connection pooling and reuse
        self._gateway_client: Optional[httpx.AsyncClient] = None
        self._command_transports: List[HTTPTransport] = []
        self._command_pool: _CommandTransportPool[HTTPClient] = _CommandTransportPool(
            self._new_command_http_client
        )
        self._operation_leases = _AsyncPollLeaseRegistry()
        self._background_job_probe_slots = asyncio.Semaphore(MAX_CONCURRENT_BACKGROUND_JOB_PROBES)
        self._poll_leases = self._operation_leases
        # Checkpoints outlive their sandboxes; leases use checkpoint scopes.
        self._checkpoint_batcher = _AsyncRequestBatcher(
            self._fetch_checkpoints,
            lambda checkpoint_id: f"checkpoint:{checkpoint_id}",
            self._operation_leases,
        )
        self._checkpoint_batch_supported: Optional[bool] = None
        # sandbox_id -> (network_id, tags) recorded by create(), joined by wait_for_creation.
        self._pending_lan_joins: Dict[str, Tuple[str, Optional[List[str]]]] = {}
        self._sandbox_status_batcher = _AsyncRequestBatcher(
            self._fetch_sandbox_statuses,
            lambda sandbox_id: sandbox_id,
            self._operation_leases,
        )
        self._background_job_status_batcher = _AsyncRequestBatcher(
            self._fetch_background_job_statuses,
            lambda key: key[0],
            self._operation_leases,
        )
        self._background_job_output_coordinator = _AsyncBackgroundJobOutputCoordinator(
            self._operation_leases,
            self._read_background_job_output_stream,
            background_job_output_concurrency,
            background_job_output_queue_size,
            background_job_output_cache_bytes,
        )
        self._sandbox_status_batch_supported: Optional[bool] = None
        self._background_job_status_batch_supported: Optional[bool] = None
        self._close_task: Optional[asyncio.Task[None]] = None
        self.volumes = AsyncVolumes(self)

    def _get_gateway_client(self) -> httpx.AsyncClient:
        """Get or create the shared gateway client for connection pooling

        Note: Timeout is set per-request, not on the client, to allow
        different operations to have different timeout values.
        """
        if self._gateway_client is None:
            self._gateway_client = httpx.AsyncClient(
                timeout=None,  # No default timeout - set per request
                limits=httpx.Limits(
                    max_connections=self._max_connections,
                    max_keepalive_connections=self._max_keepalive_connections,
                ),
            )
        return self._gateway_client

    @_gateway_post_retry
    async def _gateway_post(
        self,
        url: str,
        headers: Dict[str, str],
        timeout: float,
        json: Optional[Dict[str, Any]] = None,
        files: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> httpx.Response:
        """Make a POST request to the gateway with safe pre-processing retries."""
        gateway_client = self._get_gateway_client()
        response = await gateway_client.post(
            url, json=json, files=files, params=params, headers=headers, timeout=timeout
        )
        if response.status_code == 429:
            response.raise_for_status()
        return response

    @_gateway_retry
    async def _gateway_get(
        self,
        url: str,
        headers: Dict[str, str],
        params: Dict[str, Any],
        timeout: float,
    ) -> httpx.Response:
        """Make a GET request to the gateway with retry on transient errors."""
        gateway_client = self._get_gateway_client()
        response = await gateway_client.get(url, params=params, headers=headers, timeout=timeout)
        if response.status_code == 429 or response.status_code in RETRYABLE_5XX_STATUSES:
            response.raise_for_status()
        return response

    @_read_file_retry
    async def _gateway_read_file_get(
        self,
        url: str,
        headers: Dict[str, str],
        params: Dict[str, Any],
        timeout: float,
    ) -> httpx.Response:
        """Make a read-file GET request to the gateway with read-timeout retries."""
        gateway_client = self._get_gateway_client()
        response = await gateway_client.get(url, params=params, headers=headers, timeout=timeout)
        if response.status_code in {408, 429} or response.status_code in RETRYABLE_5XX_STATUSES:
            response.raise_for_status()
        return response

    async def _is_sandbox_reachable(self, sandbox_id: str, timeout: int = 10) -> bool:
        """Test if a sandbox is reachable by executing a simple echo command"""
        await self.execute_command(sandbox_id, "echo 'sandbox ready'", timeout=timeout)
        return True

    async def _get_sandbox_error_context(
        self,
        sandbox_id: str,
        timeout: float = _SANDBOX_ERROR_CONTEXT_TIMEOUT_SECONDS,
    ) -> dict:
        """Fetch sandbox error context from the lightweight server endpoint."""
        try:
            response = await self.client.request(
                "GET",
                f"/sandbox/{sandbox_id}/error-context",
                timeout=timeout,
            )
            return {
                "status": response.get("status"),
                "error_type": response.get("errorType") or response.get("error_type"),
                "error_message": response.get("errorMessage") or response.get("error_message"),
            }
        except Exception:
            return {"status": None, "error_type": None, "error_message": None}

    async def _should_retry_409(
        self,
        sandbox_id: str,
        error: httpx.HTTPStatusError,
        attempt: int,
        command: Optional[str] = None,
    ) -> bool:
        """Check if a 409 error should be retried (async).

        Returns True and sleeps if should retry, raises appropriate error otherwise.
        """
        ctx = await self._get_sandbox_error_context(sandbox_id)
        if ctx["status"] == "RUNNING":
            if attempt < MAX_409_RETRIES - 1:
                await asyncio.sleep(RETRY_409_BASE_DELAY * (2**attempt))
                return True
            raise APIError(
                f"Sandbox {sandbox_id} returned 409 after {MAX_409_RETRIES} retries. "
                "This may be a transient DNS or gateway issue. Please retry."
            ) from error
        # Sandbox is not running
        _raise_not_running_error(sandbox_id, ctx, command=command, cause=error)

    async def _should_retry_upload_error(self, error: httpx.HTTPStatusError, attempt: int) -> bool:
        """Check if a transient 408/5xx on an idempotent upload should be retried (async)."""
        status = error.response.status_code
        if status != 408 and status not in RETRYABLE_5XX_STATUSES:
            return False
        if _is_gateway_sandbox_not_found(error.response):
            return False
        if attempt < MAX_409_RETRIES - 1:
            await asyncio.sleep(RETRY_409_BASE_DELAY * (2**attempt))
            return True
        return False

    async def _should_retry_401(self, sandbox_id: str, reauthed: bool) -> bool:
        """Check if a gateway 401 should be retried with fresh auth (async)."""
        if reauthed:
            return False
        await self._auth_cache.invalidate(sandbox_id)
        return True

    async def clear_auth_cache(self) -> None:
        """Clear all cached auth tokens."""
        await self._auth_cache.clear()

    async def create(self, request: CreateSandboxRequest) -> Sandbox:
        """Create a new sandbox.

        With ``lan_network_id`` set, the sandbox joins that LAN network once it is
        running, during this client's ``wait_for_creation`` or
        ``bulk_wait_for_creation``."""
        payload = _create_payload(request, self.client.config.team_id)
        response = await self.client.request(
            "POST",
            "/sandbox",
            json=payload,
            idempotent_post=True,
        )
        return await self._accept_created(request, response)

    async def create_gang(
        self, requests: List[CreateSandboxRequest], idempotency_key: Optional[str] = None
    ) -> List[Sandbox]:
        """Create up to 12 sandboxes together on one node, all or nothing.

        Members must share team, architecture, and GPU type; totals are capped
        at 48 CPU cores, 48 GB memory, 1000 GB disk, and 8 GPUs. Each member
        boots independently: wait with ``wait_for_gang``, which deletes the
        whole gang if any member fails to start."""
        payload = {
            "sandboxes": [_create_payload(r, self.client.config.team_id) for r in requests],
            "idempotency_key": idempotency_key or uuid.uuid4().hex,
        }
        response = await self.client.request(
            "POST",
            "/sandbox/gang",
            json=payload,
            idempotent_post=True,
        )
        return [
            await self._accept_created(r, created)
            for r, created in zip(requests, response["sandboxes"], strict=True)
        ]

    async def wait_for_gang(
        self,
        sandbox_ids: List[str],
        max_attempts: int = 60,
        image_build_timeout_seconds: int = 3000,
    ) -> Dict[str, str]:
        """Wait until every sandbox of a gang is running.

        A gang is all or nothing: if any member fails or the wait times out,
        every member is deleted, including those already running, and the
        error is raised with the cleanup outcome."""
        try:
            return await self.bulk_wait_for_creation(
                sandbox_ids,
                max_attempts=max_attempts,
                image_build_timeout_seconds=image_build_timeout_seconds,
            )
        except Exception as error:
            try:
                await self.bulk_delete(sandbox_ids=sandbox_ids)
            except Exception as cleanup:
                raise RuntimeError(
                    f"Gang did not start ({error}); deleting its sandboxes also failed "
                    f"({cleanup}): delete {sandbox_ids} yourself"
                ) from error
            raise RuntimeError(f"Gang did not start and was deleted: {error}") from error

    async def _accept_created(
        self, request: CreateSandboxRequest, response: Dict[str, Any]
    ) -> Sandbox:
        sandbox = Sandbox.model_validate(response)
        # Seed the auth cache so the first gateway call skips POST /auth.
        if auth := response.get("gatewayAuth"):
            await self._auth_cache.set(sandbox.id, auth)
        if request.lan_network_id is not None:
            self._pending_lan_joins[sandbox.id] = (request.lan_network_id, request.lan_tags)
        return sandbox

    async def list(
        self,
        team_id: Optional[str] = None,
        status: Optional[str] = None,
        labels: Optional[List[str]] = None,
        per_page: int = 50,
        exclude_terminated: Optional[bool] = None,
        user_id: Optional[str] = None,
        cursor: Optional[str] = None,
    ) -> SandboxListResponse:
        """List sandboxes"""
        if team_id is None:
            team_id = self.client.config.team_id

        params: Dict[str, Any] = {"per_page": per_page}
        if cursor is not None:
            params["cursor"] = cursor
        if team_id:
            params["team_id"] = team_id
        if user_id:
            params["user_id"] = user_id
        if status:
            params["status"] = status
        if labels:
            params["labels"] = labels
        if exclude_terminated is not None:
            params["is_active"] = exclude_terminated

        response = await self.client.request("GET", "/sandbox", params=params)
        return SandboxListResponse.model_validate(response)

    async def get(self, sandbox_id: str) -> Sandbox:
        """Get a specific sandbox"""
        response = await self.client.request("GET", f"/sandbox/{sandbox_id}")
        return Sandbox.model_validate(response)

    async def pause(self, sandbox_id: str) -> PausedSandbox:
        """Request a pause of a running VM sandbox; it reaches PAUSED asynchronously
        (``wait_for_pause`` waits for it).

        The result carries the pause's ``checkpoint_id``: ``resume`` continues the
        sandbox, and ``create`` with that checkpoint and ``restore_memory=True`` forks it."""
        response = await self.client.request(
            "POST", f"/sandbox/{sandbox_id}/pause", idempotent_post=True
        )
        return PausedSandbox.model_validate(response)

    async def resume(self, sandbox_id: str) -> Sandbox:
        """Request a resume of a paused VM sandbox; it reaches RUNNING asynchronously
        (``wait_for_resume`` waits for it)."""
        response = await self.client.request("POST", f"/sandbox/{sandbox_id}/resume")
        return Sandbox.model_validate(response)

    async def wait_for_pause(self, sandbox_id: str, timeout_seconds: float = 300) -> None:
        """Wait until a requested pause leaves the sandbox PAUSED.

        Concurrent waits share batched status lookups of up to 100 sandboxes and
        back off like creation waits (1 s, growing to 10 s, jittered), so thousands
        of waits stay near the platform's status rate limit; a rate-limited lookup
        is retried until ``timeout_seconds``. Raises RuntimeError when the pause
        failed (the sandbox keeps running), SandboxNotRunningError when the sandbox stopped, and
        TimeoutError on expiry."""
        await self._wait_for_lifecycle_status(sandbox_id, "PAUSED", timeout_seconds)

    async def wait_for_resume(self, sandbox_id: str, timeout_seconds: float = 300) -> None:
        """Wait until a requested resume leaves the sandbox RUNNING.

        Concurrent waits share batched status lookups of up to 100 sandboxes and
        back off like creation waits (1 s, growing to 10 s, jittered), so thousands
        of waits stay near the platform's status rate limit; a rate-limited lookup
        is retried until ``timeout_seconds``. Raises RuntimeError when the resume
        failed (the sandbox stays paused), SandboxNotRunningError when the sandbox stopped, and
        TimeoutError on expiry."""
        await self._wait_for_lifecycle_status(sandbox_id, "RUNNING", timeout_seconds)

    async def _wait_for_lifecycle_status(
        self, sandbox_id: str, status: str, timeout_seconds: float
    ) -> None:
        _check_wait_timeout(timeout_seconds)
        deadline = time.monotonic() + timeout_seconds
        poll_index = 0
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"Sandbox {sandbox_id} did not reach {status} within {timeout_seconds:g}s"
                )
            # Sleep first: the request was just accepted, so an immediate lookup
            # would only spend rate limit.
            await asyncio.sleep(min(_creation_poll_delay(poll_index), remaining))
            poll_index += 1
            try:
                sandbox = await self._sandbox_status_batcher.get(sandbox_id)
            except APIError as error:
                if not _is_rate_limited(error):
                    raise
                continue
            if _reached_lifecycle_status(sandbox_id, sandbox, status):
                return

    async def fork(
        self,
        sandbox_id: str,
        *,
        name: Optional[str] = None,
        timeout_minutes: Optional[int] = None,
        labels: Optional[List[str]] = None,
        cpu_cores: Optional[float] = None,
        memory_gb: Optional[float] = None,
        with_memory: bool = False,
        timeout_seconds: float = 300,
    ) -> Sandbox:
        """Fork a running sandbox into a new sandbox that keeps its filesystem.

        By default the source's disk is checkpointed, the wait runs until the
        checkpoint is DURABLE, and the new sandbox takes the source's team,
        region, shape (unless ``cpu_cores`` or ``memory_gb`` overrides it),
        timeout, and labels; the source keeps running.

        With ``with_memory=True`` the fork also continues the source's memory
        and processes: the source is paused, the fork is created from that pause
        with ``restore_memory=True``, and the source is resumed. That fork takes
        the paused sandbox's shape, environment, and secrets, so ``cpu_cores``
        and ``memory_gb`` are rejected. Pause and resume are asynchronous: the
        source stays PAUSED until the platform reports it RUNNING, and a pause
        wait that times out may still complete afterwards. The create is accepted
        without waiting for the new sandbox to run; wait with
        ``wait_for_creation``.

        ``timeout_seconds`` bounds the checkpoint or pause wait; ``name`` defaults
        to the source's name plus ``-fork``, and ``timeout_minutes`` and
        ``labels`` to the source's. If a memory fork's pause wait or create
        fails, the source is resumed on a best-effort basis; an error from that
        resume is appended to the original one with the source's id. If the
        create succeeds but the source does not resume, the raised error names
        the new sandbox so it can be deleted. If the pause request itself fails
        or its response is lost, the source may still become PAUSED: resume it
        with ``resume`` (``prime sandbox resume <id>``). A memory fork copies
        userspace random state and any keys or tokens already in the guest's
        memory, so rekey or regenerate them in the workload.
        """
        _validate_fork_arguments(with_memory, cpu_cores, memory_gb, timeout_seconds)
        if not with_memory:
            source = await self.get(sandbox_id)
            checkpoint = await self.checkpoint(sandbox_id)
            checkpoint = await self.wait_for_checkpoint(
                checkpoint.id, timeout_seconds=timeout_seconds
            )
            return await self.create(
                CreateSandboxRequest(
                    name=name or f"{source.name}-fork",
                    checkpoint_id=checkpoint.id,
                    team_id=source.team_id,
                    region=source.region,
                    cpu_cores=source.cpu_cores if cpu_cores is None else cpu_cores,
                    memory_gb=source.memory_gb if memory_gb is None else memory_gb,
                    gpu_count=source.gpu_count,
                    gpu_type=source.gpu_type,
                    timeout_minutes=(
                        source.timeout_minutes if timeout_minutes is None else timeout_minutes
                    ),
                    labels=source.labels if labels is None else labels,
                )
            )
        source, _ = await self._pause_and_wait(sandbox_id, timeout_seconds)
        request = CreateSandboxRequest(
            name=name or f"{source.name}-fork",
            checkpoint_id=source.checkpoint_id,
            restore_memory=True,
            team_id=source.team_id,
            timeout_minutes=(
                source.timeout_minutes if timeout_minutes is None else timeout_minutes
            ),
            labels=source.labels if labels is None else labels,
        )
        try:
            forked = await self.create(request)
        except BaseException as error:
            try:
                await self.resume(sandbox_id)
            except Exception as resume_error:
                if isinstance(error, Exception):
                    raise _error_with_hint(
                        error,
                        f"the cleanup resume of sandbox {sandbox_id} failed "
                        f"({resume_error}); if it is PAUSED, resume it with "
                        f"'prime sandbox resume {sandbox_id}' (or resume())",
                    )
            raise
        try:
            await self.resume(sandbox_id)
        except Exception as resume_error:
            raise _error_with_hint(
                resume_error,
                f"the fork {forked.id} was created but sandbox {sandbox_id} did not "
                f"resume; retry with 'prime sandbox resume {sandbox_id}' (resume()), "
                f"or delete the fork with delete()",
            )
        return forked

    async def _pause_and_wait(
        self, sandbox_id: str, timeout_seconds: float
    ) -> tuple[PausedSandbox, SandboxCheckpoint]:
        """Pause a sandbox and wait until its memory checkpoint is restorable.

        Returns the pause response and the checkpoint observed while the source
        became PAUSED. If the wait fails, the source is resumed on a best-effort
        basis and a failed cleanup resume is appended to the original error."""
        try:
            source = await self.pause(sandbox_id)
        except Exception as error:
            raise _error_with_hint(
                error,
                f"the pause request for sandbox {sandbox_id} may have been accepted and "
                f"may finish later; if the sandbox becomes PAUSED, resume it with "
                f"'prime sandbox resume {sandbox_id}' (or resume())",
            )
        try:
            return source, await self._wait_for_pause_checkpoint(
                sandbox_id, source.checkpoint_id, timeout_seconds
            )
        except BaseException as error:
            try:
                await self.resume(sandbox_id)
            except Exception as resume_error:
                if isinstance(error, Exception):
                    raise _error_with_hint(
                        error,
                        f"the cleanup resume of sandbox {sandbox_id} failed "
                        f"({resume_error}); if it is PAUSED, resume it with "
                        f"'prime sandbox resume {sandbox_id}' (or resume())",
                    )
            raise

    async def _wait_for_pause_checkpoint(
        self, sandbox_id: str, checkpoint_id: str, timeout_seconds: float
    ) -> SandboxCheckpoint:
        """Wait until the pause checkpoint holds its memory and the source is PAUSED."""
        deadline = time.monotonic() + timeout_seconds
        phase_start = time.monotonic()
        slow_index = 0
        while time.monotonic() < deadline:
            checkpoint = await self._checkpoint_batcher.get(checkpoint_id)
            if checkpoint.state in ("FAILED", "DELETING"):
                raise RuntimeError(
                    f"Pause checkpoint {checkpoint_id} cannot be restored "
                    f"(state={checkpoint.state}): {checkpoint.error or 'no error details'}"
                )
            if checkpoint.state in _PAUSE_RESTORABLE_STATES:
                sandbox = await self._sandbox_status_batcher.get(sandbox_id)
                if sandbox.status == "PAUSED":
                    return checkpoint
                if sandbox.status in ("ERROR", "TERMINATED", "TIMEOUT"):
                    _raise_not_running_error(
                        sandbox_id,
                        {
                            "status": sandbox.status,
                            "error_type": sandbox.error_type,
                            "error_message": sandbox.error_message,
                        },
                    )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            if time.monotonic() - phase_start >= CHECKPOINT_POLL_FAST_WINDOW:
                await asyncio.sleep(min(_creation_poll_delay(slow_index), remaining))
                slow_index += 1
            else:
                await asyncio.sleep(
                    min(_jittered_poll_delay(CHECKPOINT_POLL_FAST_DELAY), remaining)
                )
        raise TimeoutError(
            f"Sandbox {sandbox_id} did not finish pausing within {timeout_seconds:g}s; "
            f"the pause may still complete (checkpoint {checkpoint_id}), and if it "
            "does the source stays PAUSED until resumed"
        )

    async def checkpoint(
        self, sandbox_id: str, ttl_seconds: Optional[int] = None
    ) -> SandboxCheckpoint:
        """Request a filesystem checkpoint; use wait_for_checkpoint before restoring.

        With ttl_seconds the platform deletes the checkpoint that long after the request.
        """
        path = f"/sandbox/{sandbox_id}/checkpoints"
        if ttl_seconds is not None:
            response = await self.client.request("POST", path, json={"ttl_seconds": ttl_seconds})
        else:
            response = await self.client.request("POST", path)
        return SandboxCheckpoint.model_validate(response)

    async def snapshot(self, sandbox_id: str, *, timeout_seconds: float = 300) -> SandboxCheckpoint:
        """Capture a memory snapshot of a running sandbox; the sandbox keeps running.

        The platform pauses the VM for a few seconds while it captures memory and
        disk into a checkpoint, then resumes the same VM, so the sandbox stays
        RUNNING throughout. The wait runs until that checkpoint is FROZEN or
        DURABLE. On a platform without the snapshot endpoint, the source is
        instead paused, the wait also runs until it is PAUSED, and it is resumed
        (accepted asynchronously; it reaches RUNNING when the platform reports
        it). The returned checkpoint is the one observed then, so it is not
        necessarily DURABLE: a non-durable snapshot is restorable on the
        snapshotted node while the source exists, and ``wait_for_checkpoint``
        waits for disk durability, not proof that the memory snapshot was
        stored. ``timeout_seconds`` bounds the wait.

        No sandbox is created. Restore the checkpoint with ``create`` and
        ``restore_memory=True``, which creates a new sandbox and needs the source
        sandbox record to exist. A pause checkpoint has no TTL. GPU sandboxes and
        sandboxes with volumes cannot be snapshotted. A memory snapshot copies
        userspace random state and any keys or tokens already in the guest's
        memory, so rekey or regenerate them in the workload. If the source does
        not resume after the capture, the raised error names the checkpoint and
        the source.
        """
        _validate_timeout(timeout_seconds)
        try:
            response = await self.client.request(
                "POST", f"/sandbox/{sandbox_id}/snapshot", idempotent_post=True
            )
        except APIError as error:
            if not _snapshot_route_missing(error):
                raise
            return await self._snapshot_by_pause(sandbox_id, timeout_seconds)
        checkpoint = SandboxCheckpoint.model_validate(response)
        return await self._wait_for_snapshot_checkpoint(checkpoint.id, timeout_seconds)

    async def _wait_for_snapshot_checkpoint(
        self, checkpoint_id: str, timeout_seconds: float
    ) -> SandboxCheckpoint:
        """Wait until a snapshot checkpoint holds its memory (FROZEN or DURABLE)."""
        deadline = time.monotonic() + timeout_seconds
        phase_start = time.monotonic()
        slow_index = 0
        while time.monotonic() < deadline:
            checkpoint = await self._checkpoint_batcher.get(checkpoint_id)
            if checkpoint.state in ("FAILED", "DELETING"):
                raise RuntimeError(
                    f"Snapshot checkpoint {checkpoint_id} cannot be restored "
                    f"(state={checkpoint.state}): {checkpoint.error or 'no error details'}"
                )
            if checkpoint.state in _PAUSE_RESTORABLE_STATES:
                return checkpoint
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            if time.monotonic() - phase_start >= CHECKPOINT_POLL_FAST_WINDOW:
                await asyncio.sleep(min(_creation_poll_delay(slow_index), remaining))
                slow_index += 1
            else:
                await asyncio.sleep(
                    min(_jittered_poll_delay(CHECKPOINT_POLL_FAST_DELAY), remaining)
                )
        raise TimeoutError(
            f"Snapshot checkpoint {checkpoint_id} was not captured within "
            f"{timeout_seconds:g}s; it may still complete, and the sandbox keeps running"
        )

    async def _snapshot_by_pause(
        self, sandbox_id: str, timeout_seconds: float
    ) -> SandboxCheckpoint:
        """Snapshot through pause and resume, for a platform without the snapshot endpoint."""
        _, checkpoint = await self._pause_and_wait(sandbox_id, timeout_seconds)
        try:
            await self.resume(sandbox_id)
        except Exception as error:
            raise _error_with_hint(
                error,
                f"snapshot checkpoint {checkpoint.id} was captured and stays restorable, "
                f"but sandbox {sandbox_id} did not resume; retry with "
                f"'prime sandbox resume {sandbox_id}' (or resume())",
            )
        return checkpoint

    async def get_checkpoint_storage(
        self,
        team_id: Optional[str] = None,
        sandbox_id: Optional[str] = None,
        states: Optional[List[str]] = None,
        created_before: Optional[datetime] = None,
        user_id: Optional[str] = None,
        labels: Optional[List[str]] = None,
    ) -> CheckpointStorage:
        """Storage and count of the retained checkpoints matching these filters
        (as in list_all_checkpoints; none = your whole account or team_id),
        and the account's checkpoint storage limit."""
        team_id = team_id if team_id is not None else self.client.config.team_id
        params = _owner_checkpoint_params(
            team_id, sandbox_id, states, created_before, user_id, labels
        )
        params.update(limit=1, totals="true")
        response = await self.client.request("GET", "/sandbox/checkpoints", params=params)
        return CheckpointStorage.model_validate(response.get("storage") or {})

    async def list_all_checkpoints(
        self,
        team_id: Optional[str] = None,
        sandbox_id: Optional[str] = None,
        states: Optional[List[str]] = None,
        created_before: Optional[datetime] = None,
        user_id: Optional[str] = None,
        labels: Optional[List[str]] = None,
        limit: Optional[int] = None,
    ) -> List[SandboxCheckpoint]:
        """List every rootfs checkpoint of your account (or team_id), oldest first."""
        team_id = team_id if team_id is not None else self.client.config.team_id
        params = _owner_checkpoint_params(
            team_id, sandbox_id, states, created_before, user_id, labels
        )
        if limit is not None:
            params["limit"] = min(limit, 500)
        results: List[SandboxCheckpoint] = []
        while True:
            response = await self.client.request("GET", "/sandbox/checkpoints", params=params)
            results += [SandboxCheckpoint.model_validate(c) for c in response["checkpoints"]]
            if limit is not None and len(results) >= limit:
                return results[:limit]
            if not response.get("next_cursor"):
                return results
            params["cursor"] = response["next_cursor"]

    async def delete_all_checkpoints(
        self,
        team_id: Optional[str] = None,
        sandbox_id: Optional[str] = None,
        states: Optional[List[str]] = None,
        created_before: Optional[datetime] = None,
        user_id: Optional[str] = None,
        labels: Optional[List[str]] = None,
        all_users: bool = False,
    ) -> DeleteSandboxCheckpointsResponse:
        """Delete every matching durable or failed checkpoint, with per-checkpoint errors."""
        team_id = team_id if team_id is not None else self.client.config.team_id
        params = _owner_checkpoint_params(
            team_id, sandbox_id, states, created_before, user_id, labels, all_users
        )
        total = DeleteSandboxCheckpointsResponse(deleted=[], errors=[])
        while True:
            response = await self.client.request("DELETE", "/sandbox/checkpoints", params=params)
            page = DeleteSandboxCheckpointsResponse.model_validate(response)
            total.deleted += page.deleted
            total.errors += page.errors
            if not response.get("next_cursor"):
                return total
            params["cursor"] = response["next_cursor"]

    async def get_checkpoint(self, checkpoint_id: str) -> SandboxCheckpoint:
        """Get the latest state of a filesystem checkpoint."""
        response = await self.client.request("GET", f"/sandbox/checkpoints/{checkpoint_id}")
        return SandboxCheckpoint.model_validate(response)

    async def delete_checkpoint(self, checkpoint_id: str) -> None:
        """Delete a durable or failed checkpoint and stop its storage billing.

        Its data is kept while descendants still need it. Raises APIError (HTTP 409)
        while the checkpoint is pending or the active tip of a running sandbox.
        """
        await self.client.request("DELETE", f"/sandbox/checkpoints/{checkpoint_id}")

    async def delete_sandbox_checkpoints(self, sandbox_id: str) -> DeleteSandboxCheckpointsResponse:
        """Delete every checkpoint of a sandbox, with per-checkpoint errors.

        Each deletion is independent and behaves like delete_checkpoint: pending
        checkpoints and the active tip of a running sandbox are kept as CONFLICT.
        """
        response = await self.client.request("DELETE", f"/sandbox/{sandbox_id}/checkpoints")
        return DeleteSandboxCheckpointsResponse.model_validate(response)

    async def get_checkpoints(self, checkpoint_ids: List[str]) -> BatchCheckpointResponse:
        """Get up to 100 checkpoints across sandboxes, with per-ID lookup errors."""
        _validate_unique_batch_values(checkpoint_ids, "checkpoint_ids")
        if any(not checkpoint_id or len(checkpoint_id) > 64 for checkpoint_id in checkpoint_ids):
            raise ValueError("checkpoint_ids must contain IDs between 1 and 64 characters")
        if self._checkpoint_batch_supported is False:
            raise BatchStatusUnsupportedError("The platform does not support checkpoint batches.")
        try:
            response = await self.client.request(
                "POST",
                "/sandbox/checkpoints:batchGet",
                json={"checkpoint_ids": checkpoint_ids},
                idempotent_post=True,
            )
        except APIError as exc:
            if "HTTP 404" in str(exc) or "HTTP 405" in str(exc):
                self._checkpoint_batch_supported = False
                raise BatchStatusUnsupportedError(
                    "The platform does not support checkpoint batches."
                ) from exc
            raise
        self._checkpoint_batch_supported = True
        return BatchCheckpointResponse.model_validate(response)

    async def _fetch_checkpoints(
        self, checkpoint_ids: List[str]
    ) -> Dict[str, SandboxCheckpoint | _BatchItemError]:
        try:
            response = await self.get_checkpoints(checkpoint_ids)
        except BatchStatusUnsupportedError:
            checkpoints = await asyncio.gather(
                *(self.get_checkpoint(checkpoint_id) for checkpoint_id in checkpoint_ids),
                return_exceptions=True,
            )
            return {
                checkpoint_id: _BatchItemError(checkpoint)
                if isinstance(checkpoint, Exception)
                else checkpoint
                for checkpoint_id, checkpoint in zip(checkpoint_ids, checkpoints)
            }

        results: Dict[str, SandboxCheckpoint | _BatchItemError] = {
            checkpoint.id: checkpoint for checkpoint in response.checkpoints
        }
        for error in response.errors:
            results[error.checkpoint_id] = _BatchItemError(
                APIError(
                    f"Checkpoint lookup failed for {error.checkpoint_id}: "
                    f"{error.code}: {error.message}"
                )
            )
        return results

    async def wait_for_checkpoint(
        self, checkpoint_id: str, timeout_seconds: float = 300
    ) -> SandboxCheckpoint:
        """Wait for a filesystem checkpoint to become DURABLE.

        Concurrent waits share cross-sandbox batches of up to 100 checkpoints.
        Polls at a fixed fast cadence for the first seconds of each wait
        phase, then with exponential backoff until timeout_seconds elapses,
        returning the durable checkpoint; the fast cadence re-arms once when
        the checkpoint first reports a pending volume merge. Raises
        RuntimeError on FAILED or DELETING and TimeoutError on expiry.
        In-flight requests follow the API client's timeout and retry policy.
        A rate-limited lookup (HTTP 429) does not end the wait: it keeps
        polling until timeout_seconds, with creation's slower backoff (up to
        10 s) from then on, so thousands of concurrent waits do not fail when
        they spend the token's checkpoint lookup budget.
        """
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be finite and greater than zero")
        now = time.monotonic()
        deadline = now + timeout_seconds
        phase_start = now
        slow_index = 0
        merge_phase = False
        merge_pending = False
        rate_limited = False
        while time.monotonic() < deadline:
            try:
                checkpoint = await self._checkpoint_batcher.get(checkpoint_id)
            except APIError as error:
                if not _is_rate_limited(error):
                    raise
                # The token's lookup budget is spent, not the checkpoint:
                # keep waiting, at the slower creation backoff from here on.
                rate_limited = True
            else:
                if checkpoint.state == "DURABLE":
                    if checkpoint.merge == "failed":
                        raise RuntimeError(
                            f"Checkpoint {checkpoint_id}'s volume merge failed: "
                            f"{checkpoint.merge_error or 'no error details'}"
                        )
                    if checkpoint.merge != "pending":
                        return checkpoint
                    if not merge_phase:
                        # The volume merge is a fresh server phase with its own
                        # short budget, so re-arm the fast cadence for it once.
                        merge_phase = True
                        phase_start = time.monotonic()
                        slow_index = 0
                    merge_pending = True
                elif checkpoint.state in ("FAILED", "DELETING"):
                    raise RuntimeError(
                        f"Checkpoint {checkpoint_id} cannot become durable "
                        f"(state={checkpoint.state}): "
                        f"{checkpoint.error or 'no error details'}"
                    )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            if rate_limited:
                await asyncio.sleep(min(_creation_poll_delay(slow_index), remaining))
                slow_index += 1
            elif time.monotonic() - phase_start >= CHECKPOINT_POLL_FAST_WINDOW:
                await asyncio.sleep(min(_checkpoint_poll_delay(slow_index), remaining))
                slow_index += 1
            else:
                await asyncio.sleep(
                    min(_jittered_poll_delay(CHECKPOINT_POLL_FAST_DELAY), remaining)
                )
        if merge_pending:
            raise TimeoutError(
                f"Checkpoint {checkpoint_id} did not finish its volume merge "
                f"within {timeout_seconds:g}s (merge=pending)"
            )
        raise TimeoutError(
            f"Checkpoint {checkpoint_id} did not become DURABLE within {timeout_seconds:g}s"
        )

    async def list_checkpoints(
        self, sandbox_id: str, checkpoint_id: Optional[str] = None
    ) -> List[SandboxCheckpoint]:
        """List a sandbox's checkpoints oldest first, optionally only one ID."""
        params = {"checkpoint_id": checkpoint_id} if checkpoint_id else None
        response = await self.client.request(
            "GET", f"/sandbox/{sandbox_id}/checkpoints", params=params
        )
        return [SandboxCheckpoint.model_validate(c) for c in response["checkpoints"]]

    async def get_sandbox_statuses(self, sandbox_ids: List[str]) -> BatchSandboxStatusResponse:
        """Get lightweight lifecycle state for up to 100 sandboxes."""
        _validate_unique_batch_values(sandbox_ids, "sandbox_ids")
        if self._sandbox_status_batch_supported is False:
            raise BatchStatusUnsupportedError(
                "The platform does not support batch sandbox status lookups."
            )
        try:
            response = await self.client.request(
                "POST",
                "/sandbox/status:batchGet",
                json={"sandbox_ids": sandbox_ids},
                idempotent_post=True,
            )
        except APIError as exc:
            if "HTTP 404" in str(exc) or "HTTP 405" in str(exc):
                self._sandbox_status_batch_supported = False
                raise BatchStatusUnsupportedError(
                    "The platform does not support batch sandbox status lookups."
                ) from exc
            raise
        self._sandbox_status_batch_supported = True
        return BatchSandboxStatusResponse.model_validate(response)

    async def _fetch_sandbox_statuses(
        self, sandbox_ids: List[str]
    ) -> Dict[str, SandboxStatusSnapshot | _BatchItemError]:
        """Fetch one coalesced lifecycle batch for concurrent waiters."""
        try:
            response = await self.get_sandbox_statuses(sandbox_ids)
        except BatchStatusUnsupportedError:
            sandboxes = await asyncio.gather(
                *(self.get(sandbox_id) for sandbox_id in sandbox_ids),
                return_exceptions=True,
            )
            results: Dict[str, SandboxStatusSnapshot | _BatchItemError] = {}
            for sandbox_id, sandbox in zip(sandbox_ids, sandboxes):
                if isinstance(sandbox, Exception):
                    results[sandbox_id] = _BatchItemError(sandbox)
                else:
                    results[sandbox_id] = _sandbox_to_status_snapshot(sandbox)
            return results

        results: Dict[str, SandboxStatusSnapshot | _BatchItemError] = {
            snapshot.sandbox_id: snapshot for snapshot in response.statuses
        }
        for error in response.errors:
            results[error.sandbox_id] = _BatchItemError(
                APIError(
                    f"Sandbox status lookup failed for {error.sandbox_id}: "
                    f"{error.code}: {error.message}"
                )
            )
        return results

    async def delete(self, sandbox_id: str) -> Dict[str, Any]:
        """Delete a sandbox"""
        scopes = await self._operation_leases.start_drain([sandbox_id])
        try:
            await self._background_job_output_coordinator.cancel_sandboxes(
                scopes, f"APIError: Sandbox {sandbox_id} is being deleted"
            )
            await self._operation_leases.wait_for_drain(scopes)
            await self._background_job_output_coordinator.cancel_sandboxes(
                scopes, f"APIError: Sandbox {sandbox_id} is being deleted"
            )
            response = await self.client.request("DELETE", f"/sandbox/{sandbox_id}")
            # A deleted sandbox never joins the LAN network create() recorded for it.
            self._pending_lan_joins.pop(sandbox_id, None)
            return response
        finally:
            self._operation_leases.end_drain(scopes)

    async def get_network(self, sandbox_id: str) -> EgressPolicyStatus:
        """Get the desired and applied network rules of a VM sandbox."""
        response = await self.client.request("GET", f"/sandbox/{sandbox_id}/egress-policy")
        return EgressPolicyStatus.model_validate(response)

    async def create_lan_network(
        self,
        name: str,
        team_id: Optional[str] = None,
        rules: Optional[List[LanRule]] = None,
    ) -> LanNetwork:
        """Create a LAN network. Rules are directed and allow-only. ``rules`` are in
        force before any member joins. Without them, the network has the platform's
        default rules: none, so no member reaches another (older platforms let every
        member reach every other); ``set_lan_rules`` replaces them later. A platform
        that ignores ``rules`` at creation raises ``APIError``, once the network it
        created is deleted."""
        payload: Dict[str, Any] = {"name": name}
        team_id = team_id if team_id is not None else self.client.config.team_id
        if team_id is not None:
            payload["team_id"] = team_id
        if rules is not None:
            payload["rules"] = _lan_rules_payload(rules)
        response = await self.client.request("POST", "/sandbox/networks", json=payload)
        network = LanNetwork.model_validate(response)
        if rules is not None and not _created_with_lan_rules(network, rules):
            # Never hand back a network whose members could reach each other unasked.
            try:
                await self.delete_lan_network(network.id)
            except APIError as error:
                raise _ignored_lan_rules(network.id, deleted=False) from error
            raise _ignored_lan_rules(network.id, deleted=True)
        return network

    async def list_lan_networks(self, team_id: Optional[str] = None) -> List[LanNetwork]:
        """List your personal LAN networks, or a team's."""
        team_id = team_id if team_id is not None else self.client.config.team_id
        params = {"team_id": team_id} if team_id is not None else None
        response = await self.client.request("GET", "/sandbox/networks", params=params)
        return [LanNetwork.model_validate(n) for n in response["networks"]]

    async def get_lan_network(self, network_id: str) -> LanNetwork:
        """Get a LAN network with its rules and members."""
        response = await self.client.request("GET", f"/sandbox/networks/{network_id}")
        return LanNetwork.model_validate(response)

    async def delete_lan_network(self, network_id: str) -> None:
        """Delete a LAN network; its members stop reaching each other through it."""
        await self.client.request("DELETE", f"/sandbox/networks/{network_id}")

    async def set_lan_rules(self, network_id: str, rules: List[LanRule]) -> LanNetwork:
        """Replace a LAN network's rules. Rules are directed and allow-only."""
        payload = {"rules": _lan_rules_payload(rules)}
        response = await self.client.request(
            "PUT", f"/sandbox/networks/{network_id}/rules", json=payload
        )
        return LanNetwork.model_validate(response)

    async def add_lan_member(
        self, network_id: str, sandbox_id: str, tags: Optional[List[str]] = None
    ) -> LanNetworkMember:
        """Add a running VM sandbox to a LAN network, or replace its tags."""
        response = await self.client.request(
            "PUT",
            f"/sandbox/networks/{network_id}/members/{sandbox_id}",
            json={"tags": tags or []},
        )
        return LanNetworkMember.model_validate(response)

    async def _join_pending_lan(self, sandbox_ids: List[str]) -> None:
        """Join the LAN network create() recorded for each of these sandboxes."""

        async def join(sandbox_id: str) -> None:
            pending = self._pending_lan_joins.get(sandbox_id)
            if pending is not None:
                # Leased like other sandbox operations: a delete waits for the join,
                # and a sandbox being deleted does not start one.
                lease = self._operation_leases.acquire(sandbox_id)
                try:
                    await self._join_lan(pending[0], sandbox_id, pending[1])
                finally:
                    lease.release()
                self._pending_lan_joins.pop(sandbox_id, None)

        await asyncio.gather(*(join(sandbox_id) for sandbox_id in sandbox_ids))

    async def _join_lan(self, network_id: str, sandbox_id: str, tags: Optional[List[str]]) -> None:
        """Add a member and wait until the platform has pushed it, and the network's
        current rules, to the VM layer. A failed inline push is retried by a background
        sweep, so poll for it. Until the rules are pushed, the VM layer enforces the
        network's previous ones: every member reaching every other, on a new network."""
        await self.add_lan_member(network_id, sandbox_id, tags)
        deadline = time.monotonic() + _LAN_SYNC_TIMEOUT_SECONDS
        while True:
            network = await self.get_lan_network(network_id)
            member = next((m for m in network.members or [] if m.sandbox_id == sandbox_id), None)
            if member is None:
                raise RuntimeError(f"Sandbox {sandbox_id} left LAN network {network_id}")
            if member.synced and network.synced:
                return
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"Sandbox {sandbox_id} joined LAN network {network_id}, but the "
                    f"membership and rules were not synced within {_LAN_SYNC_TIMEOUT_SECONDS}s"
                )
            await asyncio.sleep(_LAN_SYNC_POLL_SECONDS)

    async def remove_lan_member(self, network_id: str, sandbox_id: str) -> None:
        """Remove a sandbox from a LAN network."""
        await self.client.request("DELETE", f"/sandbox/networks/{network_id}/members/{sandbox_id}")

    async def pause_lan_network(self, network_id: str) -> LanNetworkCheckpoint:
        """Pause every member of a LAN network together, so their pause checkpoints
        form a consistent cut: every member's pause is queued, or none is. Members
        pause on their own; a member's resume is refused until every member's pause
        has finished (``status`` leaves ``PENDING``)."""
        response = await self.client.request("POST", f"/sandbox/networks/{network_id}/pause")
        return LanNetworkCheckpoint.model_validate(response)

    async def resume_lan_network(
        self, network_id: str, network_checkpoint_id: str
    ) -> LanNetworkResume:
        """Resume every paused member of a LAN network from one network checkpoint.
        Not atomic: when a member is refused, the others still resume and this raises
        ``APIError`` listing both; calling it again resumes only the members still
        paused."""
        response = await self.client.request(
            "POST",
            f"/sandbox/networks/{network_id}/resume",
            json={"network_checkpoint_id": network_checkpoint_id},
        )
        return LanNetworkResume.model_validate(response)

    async def list_lan_network_checkpoints(self, network_id: str) -> List[LanNetworkCheckpoint]:
        """List a LAN network's network checkpoints, newest first."""
        response = await self.client.request("GET", f"/sandbox/networks/{network_id}/checkpoints")
        return [LanNetworkCheckpoint.model_validate(c) for c in response["checkpoints"]]

    async def get_lan_network_checkpoint(
        self, network_id: str, network_checkpoint_id: str
    ) -> LanNetworkCheckpoint:
        """Get one network checkpoint with its status and member checkpoints."""
        response = await self.client.request(
            "GET", f"/sandbox/networks/{network_id}/checkpoints/{network_checkpoint_id}"
        )
        return LanNetworkCheckpoint.model_validate(response)

    async def create_ssh_session(
        self, sandbox_id: str, public_key: str, ttl_seconds: Optional[int] = None
    ) -> SSHSession:
        """Authorize an ephemeral SSH key for a VM sandbox."""
        payload: Dict[str, Any] = {"public_key": public_key}
        if ttl_seconds is not None:
            payload["ttl_seconds"] = ttl_seconds
        response = await self.client.request(
            "POST", f"/sandbox/{sandbox_id}/ssh-session", json=payload
        )
        return SSHSession.model_validate(response)

    async def close_ssh_session(self, sandbox_id: str, session_id: str) -> None:
        """Revoke an SSH session."""
        await self.client.request("DELETE", f"/sandbox/{sandbox_id}/ssh-session/{session_id}")

    async def set_network(
        self,
        sandbox_id: str,
        *,
        allow: Optional[List[str]] = None,
        deny: Optional[List[str]] = None,
        rules: Optional[Dict[str, HeaderRule]] = None,
    ) -> EgressPolicyStatus:
        """Replace the network rules of a running VM sandbox.

        Exactly one of ``allow`` or ``deny`` must be provided. Each call is a
        complete replacement, never a merge; use ``["*"]`` to allow or deny
        all destinations. ``rules`` (per-host HTTPS header substitution rules)
        joins the same complete replacement: pass the full set or None to
        clear them. New connections follow the replacement once ``applied``
        is true; established flows are not revoked.
        """
        payload = _network_update_payload(allow, deny, rules)

        response = await self.client.request(
            "PUT",
            f"/sandbox/{sandbox_id}/egress-policy",
            json=payload,
        )
        return EgressPolicyStatus.model_validate(response)

    async def get_localhost_forwards(self, sandbox_id: str) -> List[LocalhostForward]:
        """Get the localhost forwards of a running VM sandbox."""
        return await self._local_forwards_request(sandbox_id, None)

    async def set_localhost_forwards(
        self, sandbox_id: str, forwards: List[LocalhostForward]
    ) -> List[LocalhostForward]:
        """Replace the localhost forwards of a running VM sandbox; returns the new set.

        Each forward makes the sandbox's own loopback port reach the same port on a
        peer sandbox. The peer must share a LAN network whose rules allow the port.
        Each call is a complete replacement, never a merge; an empty list removes
        all forwards. Applied before this returns.
        """
        payload = {"forwards": [f.model_dump(by_alias=True) for f in forwards]}
        return await self._local_forwards_request(sandbox_id, payload)

    async def _local_forwards_request(
        self, sandbox_id: str, payload: Optional[Dict[str, Any]]
    ) -> List[LocalhostForward]:
        """GET (payload None) or POST sandboxd's local-forwards through the gateway."""
        reauthed = False
        while True:
            auth = await self._auth_cache.get_or_refresh(sandbox_id)
            gateway_url = auth["gateway_url"].rstrip("/")
            url = f"{gateway_url}/{auth['user_ns']}/{auth['job_id']}/network/local-forwards"
            headers = {"Authorization": f"Bearer {auth['token']}"}
            try:
                if payload is None:
                    response = await self._gateway_get(url, headers=headers, params={}, timeout=30)
                else:
                    response = await self._gateway_post(
                        url, headers=headers, timeout=30, json=payload
                    )
                response.raise_for_status()
                return _parse_local_forwards(response.json())
            except httpx.HTTPStatusError as e:
                if _is_gateway_sandbox_terminated(e.response):
                    _raise_sandbox_gone(
                        sandbox_id, await self._get_sandbox_error_context(sandbox_id), cause=e
                    )
                if e.response.status_code == 401 and await self._should_retry_401(
                    sandbox_id, reauthed
                ):
                    reauthed = True
                    continue
                _raise_local_forwards_error(sandbox_id, e)
            except httpx.RequestError as e:
                raise APIError(
                    f"Localhost forwards request failed: {_format_exception_diagnostic(e)}"
                ) from e

    async def bulk_delete(
        self,
        sandbox_ids: Optional[List[str]] = None,
        labels: Optional[List[str]] = None,
        team_id: Optional[str] = None,
        user_id: Optional[str] = None,
        all_users: bool = False,
    ) -> BulkDeleteSandboxResponse:
        """Bulk delete multiple sandboxes."""
        request = BulkDeleteSandboxRequest(
            sandbox_ids=sandbox_ids,
            labels=labels,
            team_id=team_id,
            user_id=user_id,
            all_users=all_users,
        )
        payload = request.model_dump(by_alias=False, exclude_none=True)
        scopes = await self._operation_leases.start_drain(sandbox_ids or [])
        try:
            await self._background_job_output_coordinator.cancel_sandboxes(
                scopes, "APIError: Sandbox is being deleted"
            )
            await self._operation_leases.wait_for_drain(scopes)
            await self._background_job_output_coordinator.cancel_sandboxes(
                scopes, "APIError: Sandbox is being deleted"
            )
            response = await self.client.request(
                "DELETE",
                "/sandbox",
                json=payload,
            )
            result = BulkDeleteSandboxResponse.model_validate(response)
            for sandbox_id in result.succeeded:
                self._pending_lan_joins.pop(sandbox_id, None)
            return result
        finally:
            self._operation_leases.end_drain(scopes)

    async def get_logs(self, sandbox_id: str) -> str:
        """Get sandbox logs"""
        response = await self.client.request("GET", f"/sandbox/{sandbox_id}/logs")
        logs_response = SandboxLogsResponse.model_validate(response)
        return logs_response.logs

    async def execute_command(
        self,
        sandbox_id: str,
        command: str,
        working_dir: Optional[str] = None,
        env: Optional[Dict[str, str]] = None,
        timeout: Optional[int] = None,
        user: Optional[str] = None,
    ) -> CommandResponse:
        """Execute via gateway, optionally as an existing guest username (async)."""
        await self._auth_cache.get_or_refresh(sandbox_id)
        return await self._execute_command_connect_rpc(
            sandbox_id=sandbox_id,
            command=command,
            working_dir=working_dir,
            env=env,
            timeout=timeout,
            user=user,
        )

    async def open_process(
        self,
        sandbox_id: str,
        command: str,
        working_dir: Optional[str] = None,
        env: Optional[Dict[str, str]] = None,
        user: Optional[str] = None,
        timeout: Optional[int] = None,
    ) -> AsyncSandboxProcess:
        """Start a live process in a VM sandbox.

        ``timeout`` is the process's maximum runtime in seconds; sandboxd kills
        the process when it expires. ``None`` (default) leaves the process
        bounded only by the sandbox's lifetime.

        The returned handle streams stdout and stderr, accepts stdin writes,
        waits for the exit code, and can signal the process. If the stream drops before
        the first StartEvent, the SDK retries Start with the same session_uuid
        (create-or-attach); after it, the SDK re-attaches with Connect by
        session selector and last received output sequence. sandboxd replays
        retained output and exit status, including output emitted while detached.
        Expired output, incomplete pipe closure, or interruption on a server
        without replay raises ProcessOutputLostError instead of succeeding with
        incomplete output. Deploy replay-capable sandboxd before this SDK.
        Close process handles before closing their parent sandbox client.
        """
        if timeout is not None and timeout <= 0:
            raise ValueError("timeout must be a positive number of seconds")
        timeout_ms = (
            _LIVE_PROCESS_NO_TIMEOUT_MS
            if timeout is None
            else min(timeout * 1000, _LIVE_PROCESS_NO_TIMEOUT_MS)
        )
        # session_uuid is the Start idempotency key: re-issuing the same request
        # attaches to (or replays) the session instead of spawning a second
        # process.
        session_uuid = _canonical_uuid_key()
        request = build_command_session_start_request(
            command=command,
            working_dir=working_dir,
            env=env,
            stdin=True,
            session_uuid=session_uuid,
            after_sequence=0,
            user=user,
        )
        return await self._live_process(sandbox_id, session_uuid, timeout_ms, start=request)

    async def attach_process(
        self, sandbox_id: str, session_uuid: str, timeout: Optional[int] = None
    ) -> AsyncSandboxProcess:
        """Attach to a live process that ``open_process`` started, by the handle's
        ``session_uuid``: from another client, after the one that started it went away,
        or in a sandbox created from a memory checkpoint of the one it started in.

        The process keeps running while no client is attached. A sandboxd with output
        replay sends the output it retains from the start of the process, and the
        handle raises ProcessOutputLostError when part of it is gone. An older sandboxd
        sends only the output from the attach on. A process that exited within
        sandboxd's retention window reports its exit code. Pass the ``timeout`` the
        process was opened with, since sandboxd applies the stream's deadline to the
        process.
        """
        if timeout is not None and timeout <= 0:
            raise ValueError("timeout must be a positive number of seconds")
        timeout_ms = (
            _LIVE_PROCESS_NO_TIMEOUT_MS
            if timeout is None
            else min(timeout * 1000, _LIVE_PROCESS_NO_TIMEOUT_MS)
        )
        return await self._live_process(sandbox_id, session_uuid, timeout_ms)

    async def _live_process(
        self,
        sandbox_id: str,
        session_uuid: str,
        timeout_ms: int,
        start: Optional[Message] = None,
    ) -> AsyncSandboxProcess:
        """Stream the live process ``session_uuid``: start it with ``start``, or
        attach to it with Connect when ``start`` is None."""
        auth = await self._auth_cache.get_or_refresh(sandbox_id)
        gateway_url = auth["gateway_url"].rstrip("/")
        base_url = f"{gateway_url}/{auth['user_ns']}/{auth['job_id']}"
        headers = {"Authorization": f"Bearer {auth['token']}"}
        # Lease one slot for the process lifetime, including reconnects. The
        # command pool limits long-lived streams per connection and leaves room
        # for control RPCs, without opening a connection for every command.
        leases = contextlib.ExitStack()
        if _is_tls_gateway(base_url):
            transport = None
            http_client = leases.enter_context(self._command_pool.lease())
        else:
            # Plaintext command-session endpoints do not necessarily speak HTTP/2.
            transport = _live_process_transport()
            http_client = HTTPClient(transport=transport)
        try:
            rpc_client = ConnectClient(
                base_url,
                codec=GOOGLE_PROTOBUF_BINARY_CODEC,
                send_compression=None,
                http_client=http_client,
            )
            stream = rpc_client.execute_server_stream(
                request=(
                    build_command_session_connect_request(
                        session_uuid=session_uuid, after_sequence=0
                    )
                    if start is None
                    else start
                ),
                method=(
                    COMMAND_SESSION_CONNECT_RPC_METHOD
                    if start is None
                    else COMMAND_SESSION_START_RPC_METHOD
                ),
                headers=headers,
                timeout_ms=timeout_ms,
            )
        except BaseException:
            leases.close()
            if transport is not None:
                await transport.aclose()
            raise

        async def write_stdin(data: bytes) -> None:
            input_uuid = _canonical_uuid_key()
            await self._execute_process_control_rpc(
                sandbox_id,
                build_command_session_send_input_request(
                    session_uuid=session_uuid, data=data, input_uuid=input_uuid
                ),
                COMMAND_SESSION_SEND_INPUT_RPC_METHOD,
                _PROCESS_INPUT_TIMEOUT_MS,
                "stdin",
            )

        async def send_signal(signal: Literal["terminate", "kill"]) -> None:
            signal_uuid = _canonical_uuid_key()
            await self._execute_process_control_rpc(
                sandbox_id,
                build_command_session_send_signal_request(
                    session_uuid=session_uuid, signal=signal, signal_uuid=signal_uuid
                ),
                COMMAND_SESSION_SEND_SIGNAL_RPC_METHOD,
                _PROCESS_SIGNAL_TIMEOUT_MS,
                "signal",
            )

        async def reconnect(started: bool, after_sequence: int) -> AsyncIterator[Message]:
            # Before a StartEvent it is unknown whether the process was ever
            # spawned, so retry Start (create-or-attach); afterwards Connect
            # re-attaches from the last output cursor, including after exit.
            # `started` is fixed for this invocation, so pick once.
            if started or start is None:
                method = COMMAND_SESSION_CONNECT_RPC_METHOD
                reattach_request = build_command_session_connect_request(
                    session_uuid=session_uuid, after_sequence=after_sequence
                )
            else:
                method = COMMAND_SESSION_START_RPC_METHOD
                reattach_request = start
            reauthed = False
            while True:
                auth = await self._auth_cache.get_or_refresh(sandbox_id)
                base_url = f"{auth['gateway_url'].rstrip('/')}/{auth['user_ns']}/{auth['job_id']}"
                client = ConnectClient(
                    base_url,
                    codec=GOOGLE_PROTOBUF_BINARY_CODEC,
                    send_compression=None,
                    http_client=http_client,
                )
                try:
                    stream = client.execute_server_stream(
                        request=reattach_request,
                        method=method,
                        headers={"Authorization": f"Bearer {auth['token']}"},
                        timeout_ms=timeout_ms,
                    )
                    async for response in stream:
                        yield response
                    return
                except ConnectError as error:
                    if error.code == Code.UNAUTHENTICATED and await self._should_retry_401(
                        sandbox_id, reauthed
                    ):
                        reauthed = True
                        continue
                    raise
                finally:
                    await client.close()

        try:
            return await AsyncSandboxProcess._create(
                rpc_client,
                stream,
                write_stdin,
                send_signal,
                transport=transport,
                reconnect=reconnect,
                release_transport=leases.close,
                session_uuid=session_uuid,
                attached=start is None,
            )
        except BaseException:
            leases.close()
            raise

    async def _execute_process_control_rpc(
        self,
        sandbox_id: str,
        request: _RequestMessage,
        method: MethodInfo[_RequestMessage, _ResponseMessage],
        timeout_ms: int,
        operation: str,
    ) -> None:
        """Run one live-process control RPC with current sandbox auth.

        Transient faults are retried with backoff. Retries are safe because the
        caller's request carries the operation's idempotency key (input_uuid or
        signal_uuid) and is sent byte-identically on every attempt — do not
        rebuild it here: sandboxd acknowledges a duplicated apply of the same
        key without repeating it.
        """
        reauthed = False
        failures = 0
        # Not a tenacity policy like _gateway_retry: the one-shot 401 reauth
        # must retry without consuming a transient attempt, which a decorator's
        # single stop counter cannot express.
        while True:
            auth = await self._auth_cache.get_or_refresh(sandbox_id)
            gateway_url = auth["gateway_url"].rstrip("/")
            base_url = f"{gateway_url}/{auth['user_ns']}/{auth['job_id']}"
            headers = {"Authorization": f"Bearer {auth['token']}"}
            # Meter control calls too: blocked stdin writes must never fill the
            # unaccounted headroom and prevent a signal from unblocking them.
            with contextlib.ExitStack() as leases:
                http_client = _lease_command_client(self._command_pool, leases, base_url)
                rpc_client = ConnectClient(
                    base_url,
                    codec=GOOGLE_PROTOBUF_BINARY_CODEC,
                    send_compression=None,
                    http_client=http_client,
                )
                try:
                    # Every attempt resends `request` unchanged; only auth refreshes.
                    await rpc_client.execute_unary(
                        request=request,
                        method=method,
                        headers=headers,
                        timeout_ms=timeout_ms,
                    )
                    return
                except ConnectError as error:
                    raise_if_cancelled(error)
                    if error.code == Code.UNAUTHENTICATED and await self._should_retry_401(
                        sandbox_id, reauthed
                    ):
                        reauthed = True
                        continue
                    failures += 1
                    if failures < _PROCESS_CONTROL_RPC_ATTEMPTS and is_transient_control_fault(
                        error
                    ):
                        await asyncio.sleep(
                            _PROCESS_CONTROL_RETRY_INITIAL_DELAY * 2 ** (failures - 1)
                        )
                        continue
                    raise APIError(
                        f"process {operation} RPC failed ({error.code.value}): {error.message}"
                    ) from error
                finally:
                    await rpc_client.close()

    def _new_command_http_client(self) -> HTTPClient:
        transport = _command_transport()
        self._command_transports.append(transport)
        return HTTPClient(transport=transport)

    async def _execute_command_connect_rpc(
        self,
        sandbox_id: str,
        command: str,
        working_dir: Optional[str] = None,
        env: Optional[Dict[str, str]] = None,
        timeout: Optional[int] = None,
        user: Optional[str] = None,
    ) -> CommandResponse:
        effective_timeout = timeout if timeout is not None else 300
        request = build_command_session_start_request(
            command=command, working_dir=working_dir, env=env, user=user
        )

        reauthed = False
        while True:
            auth = await self._auth_cache.get_or_refresh(sandbox_id)
            gateway_url = auth["gateway_url"].rstrip("/")
            base_url = f"{gateway_url}/{auth['user_ns']}/{auth['job_id']}"
            headers = {"Authorization": f"Bearer {auth['token']}"}
            stdout_parts = bytearray()
            stderr_parts = bytearray()
            exit_code: Optional[int] = None
            stream_started = False

            command_lease = contextlib.ExitStack()
            rpc_client = ConnectClient(
                base_url,
                codec=GOOGLE_PROTOBUF_BINARY_CODEC,
                send_compression=None,
                http_client=_lease_command_client(self._command_pool, command_lease, base_url),
            )
            try:
                stream = rpc_client.execute_server_stream(
                    request=request,
                    method=COMMAND_SESSION_START_RPC_METHOD,
                    headers=headers,
                    timeout_ms=effective_timeout * 1000,
                )
                async for event in stream:
                    stream_started = True
                    event_exit_code = collect_command_session_start_event(
                        event,
                        stdout_parts,
                        stderr_parts,
                    )
                    if event_exit_code is not None:
                        exit_code = event_exit_code

                if exit_code is None:
                    raise APIError("Command stream ended without exit code")

                return CommandResponse(
                    stdout=stdout_parts.decode("utf-8", errors="replace"),
                    stderr=stderr_parts.decode("utf-8", errors="replace"),
                    exit_code=exit_code,
                )
            except ConnectError as e:
                raise_if_cancelled(e)
                # Only re-auth before any stream event.
                if (
                    e.code == Code.UNAUTHENTICATED
                    and not stream_started
                    and await self._should_retry_401(sandbox_id, reauthed)
                ):
                    reauthed = True
                    continue

                if e.code == Code.DEADLINE_EXCEEDED:
                    ctx = await self._get_sandbox_error_context(sandbox_id)
                    if ctx["status"] in ("TERMINATED", "ERROR", "TIMEOUT"):
                        _raise_not_running_error(sandbox_id, ctx, command=command, cause=e)
                    raise CommandTimeoutError(sandbox_id, command, effective_timeout) from e

                if e.code == Code.NOT_FOUND:
                    _raise_sandbox_gone(
                        sandbox_id,
                        await self._get_sandbox_error_context(sandbox_id),
                        cause=e,
                        command=command,
                    )

                raise APIError(f"Connect RPC failed ({e.code.value}): {e.message}") from e
            except APIError:
                raise
            except Exception as e:
                raise APIError(f"Request failed: {e.__class__.__name__}: {e}") from e
            finally:
                await rpc_client.close()
                command_lease.close()

    async def start_background_job(
        self,
        sandbox_id: str,
        command: str,
        working_dir: Optional[str] = None,
        env: Optional[Dict[str, str]] = None,
        user: Optional[str] = None,
    ) -> BackgroundJob:
        """Start a long-running command in the background (async).

        Returns immediately with a job handle. Use get_background_job() to check
        status and retrieve results.

        Args:
            sandbox_id: The sandbox ID
            command: Command to execute
            working_dir: Working directory for command execution
            env: Environment variables
            user: Existing guest username; omitted preserves the sandbox default.

        Returns:
            BackgroundJob with job_id and file paths for polling
        """
        job_id = uuid.uuid4().hex[:8]
        stdout_log_file = f"/tmp/job_{job_id}.stdout.log"
        stderr_log_file = f"/tmp/job_{job_id}.stderr.log"
        exit_file = f"/tmp/job_{job_id}.exit"
        launch_dir = f"/tmp/job_{job_id}.launch"
        pid_file = f"{launch_dir}/pid"

        env_prefix = ""
        if env:
            exports = []
            for k, v in env.items():
                _validate_env_key(k)
                exports.append(f"export {k}={shlex.quote(v)}")
            env_prefix = "; ".join(exports)
            if env_prefix:
                env_prefix += "; "

        dir_prefix = f"cd {shlex.quote(working_dir)} || exit 1; " if working_dir else ""
        command_body = f"{env_prefix}{dir_prefix}{command}"
        # Guest users may lack a home dir; the job cds into an absolute working_dir itself.
        launch_cwd = "/" if working_dir and working_dir.startswith("/") else None
        exit_file_quoted = shlex.quote(exit_file)
        stdout_log_file_quoted = shlex.quote(stdout_log_file)
        stderr_log_file_quoted = shlex.quote(stderr_log_file)
        launch_dir_quoted = shlex.quote(launch_dir)
        # The job records its PID (for liveness checks while it has no exit file), acknowledges
        # the launch, then releases the launch output streams. Wrap command in subshell so 'exit'
        # terminates the subshell, not the outer shell, and 'echo $?' always runs.
        # The newline before ')' lets a caller command ending in a heredoc delimiter terminate.
        sh_command = (
            f"echo $$ > {shlex.quote(pid_file)} || exit 1; echo started; exec > /dev/null 2>&1; "
            f"({command_body}\n) > {stdout_log_file_quoted} 2> {stderr_log_file_quoted}; "
            f"echo $? > {exit_file_quoted}"
        )
        quoted_sh_command = shlex.quote(sh_command)

        # mkdir is the launch's idempotency guard: after an ambiguous timeout, only one attempt
        # can create it and run the user command. The command substitution returns once the job
        # acknowledges or dies, so a job that cannot start (e.g. on a full disk) fails the launch.
        bg_cmd = (
            f"mkdir {launch_dir_quoted} || {{ test -d {launch_dir_quoted}; exit; }}; "
            f"ack=$(nohup sh -c {quoted_sh_command} < /dev/null 2>&1 &); "
            'test "$ack" = started || { echo "job did not start${ack:+: $ack}" >&2; exit 1; }'
        )
        for attempt in range(_BACKGROUND_JOB_LAUNCH_ATTEMPTS):
            try:
                launch = await _transient_exec_retry(self.execute_command)(
                    sandbox_id,
                    bg_cmd,
                    working_dir=launch_cwd,
                    timeout=_BACKGROUND_JOB_LAUNCH_TIMEOUT_SECONDS,
                    user=user,
                )
                break
            except CommandTimeoutError:
                if attempt == _BACKGROUND_JOB_LAUNCH_ATTEMPTS - 1:
                    raise
                await asyncio.sleep(_BACKGROUND_JOB_LAUNCH_BACKOFF_SECONDS * 2**attempt)
        if launch.exit_code != 0:
            raise APIError(f"Failed to launch background job {job_id}: {launch.stderr.strip()}")

        return BackgroundJob(
            job_id=job_id,
            sandbox_id=sandbox_id,
            stdout_log_file=stdout_log_file,
            stderr_log_file=stderr_log_file,
            exit_file=exit_file,
        )

    async def get_background_job(
        self,
        sandbox_id: str,
        job: BackgroundJob,
        timeout: Optional[int] = None,
    ) -> BackgroundJobStatus:
        """Check the status of a background job (async).

        Args:
            sandbox_id: The sandbox ID
            job: The BackgroundJob handle from start_background_job()
            timeout: Optional output-retrieval deadline in seconds after the
                exit file is observed. When None, a bounded SDK default applies.

        Returns:
            BackgroundJobStatus with completed flag, and exit_code/stdout if
            done. stdout/stderr hold at most the last JOB_OUTPUT_TAIL_BYTES
            of each stream; the *_truncated flags report dropped output.
        """

        snapshot = await self.get_background_job_status(sandbox_id, job, timeout=timeout)
        if not snapshot.completed:
            return BackgroundJobStatus(job_id=job.job_id, completed=False)
        assert snapshot.exit_code is not None
        return await self._background_job_output_coordinator.get(job, snapshot.exit_code, timeout)

    @_transient_exec_retry
    async def _get_background_job_status_unleased(
        self,
        sandbox_id: str,
        job: BackgroundJob,
        timeout: Optional[int],
    ) -> BackgroundJobStatusSnapshot:
        response = await self.execute_command(
            sandbox_id, _background_job_status_command(job), timeout=timeout
        )
        status = response.stdout.strip()
        if status == "lost":
            raise APIError(f"Background job {job.job_id} exited without recording an exit code")
        exit_code = int(status) if status else None
        return BackgroundJobStatusSnapshot(
            sandbox_id=sandbox_id,
            job_id=job.job_id,
            completed=exit_code is not None,
            exit_code=exit_code,
        )

    async def get_background_job_status(
        self,
        sandbox_id: str,
        job: BackgroundJob,
        timeout: Optional[int] = None,
    ) -> BackgroundJobStatusSnapshot:
        """Return completion metadata without downloading stdout or stderr."""
        lease = self._operation_leases.acquire(sandbox_id)
        try:
            return await self._get_background_job_status_unleased(sandbox_id, job, timeout)
        finally:
            lease.release()

    async def _request_background_job_status_batch(
        self,
        jobs: List[BackgroundJob],
        timeout: Optional[int] = None,
    ) -> Optional[BatchBackgroundJobStatusResponse]:
        """Return one raw platform batch, or None when the endpoint is unavailable."""
        if self._background_job_status_batch_supported is False:
            return None
        try:
            response = await self.client.request(
                "POST",
                "/sandbox/background-jobs/status:batchGet",
                json={
                    "jobs": [{"sandbox_id": job.sandbox_id, "job_id": job.job_id} for job in jobs]
                },
                timeout=timeout if timeout is not None else 30,
                idempotent_post=True,
            )
        except APIError as exc:
            if "HTTP 404" in str(exc) or "HTTP 405" in str(exc):
                self._background_job_status_batch_supported = False
                return None
            raise
        self._background_job_status_batch_supported = True
        return BatchBackgroundJobStatusResponse.model_validate(response)

    async def _reconcile_background_job_liveness(
        self,
        jobs: List[BackgroundJob],
        results: dict[tuple[str, str], BackgroundJobStatusSnapshot | _BatchItemError],
        timeout: int | None,
    ) -> None:
        groups = _background_job_probe_groups(jobs, results)
        if not groups:
            return
        deadline = time.monotonic() + (30 if timeout is None else timeout)

        async def probe(group: list[BackgroundJob]):
            try:
                remaining = max(0, deadline - time.monotonic())

                async def execute():
                    async with self._background_job_probe_slots:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise asyncio.TimeoutError
                        return await self.execute_command(
                            group[0].sandbox_id,
                            _background_job_probe_command(group),
                            timeout=max(1, math.ceil(remaining)),
                        )

                response = await asyncio.wait_for(execute(), timeout=remaining)
                return _parse_background_job_probe(group, response)
            except asyncio.TimeoutError:
                error = APIError("Background job liveness probe deadline exceeded")
                return {(job.sandbox_id, job.job_id): _BatchItemError(error) for job in group}
            except Exception as exc:
                return {(job.sandbox_id, job.job_id): _BatchItemError(exc) for job in group}

        # Cancellation propagates through gather, draining every child probe before
        # the caller's operation lease is released. One guest failure stays local.
        for group_results in await asyncio.gather(*(probe(group) for group in groups)):
            results.update(group_results)

    async def _get_background_job_statuses_legacy_unleased(
        self,
        jobs: List[BackgroundJob],
        timeout: Optional[int],
    ) -> List[BackgroundJobStatusSnapshot]:
        return list(
            await asyncio.gather(
                *(
                    self._get_background_job_status_unleased(job.sandbox_id, job, timeout)
                    for job in jobs
                )
            )
        )

    async def _get_background_job_statuses_unleased(
        self,
        jobs: List[BackgroundJob],
        timeout: int | None,
    ) -> List[BackgroundJobStatusSnapshot]:
        body = await self._request_background_job_status_batch(jobs, timeout)
        if body is None:
            return await self._get_background_job_statuses_legacy_unleased(jobs, timeout)
        if body.errors:
            details = "; ".join(
                f"{error.sandbox_id}/{error.job_id}: {error.message}" for error in body.errors
            )
            if any(error.code == "NOT_VM" for error in body.errors):
                raise BatchStatusUnsupportedError(details)
            raise APIError(f"Background job batch status failed: {details}")
        runtime_statuses = {(status.sandbox_id, status.job_id): status for status in body.statuses}
        results: list[BackgroundJobStatusSnapshot] = []
        for job in jobs:
            runtime_status = runtime_statuses.get((job.sandbox_id, job.job_id))
            if runtime_status is None:
                raise APIError(f"VM batch status response omitted job {job.job_id}")
            if runtime_status.completed and runtime_status.exit_code is None:
                raise APIError(f"Completed VM background job {job.job_id} omitted exit_code")
            results.append(runtime_status)
        reconciled = {(status.sandbox_id, status.job_id): status for status in results}
        await self._reconcile_background_job_liveness(jobs, reconciled, timeout)
        ordered = []
        for job in jobs:
            status = reconciled[(job.sandbox_id, job.job_id)]
            if isinstance(status, _BatchItemError):
                raise status.error
            ordered.append(status)
        return ordered

    async def get_background_job_statuses(
        self,
        jobs: List[BackgroundJob],
        timeout: Optional[int] = None,
    ) -> List[BackgroundJobStatusSnapshot]:
        """Return ordered VM completion metadata without downloading output."""
        _validate_background_job_batch(jobs)
        leases = self._operation_leases.acquire_many([job.sandbox_id for job in jobs])
        try:
            return await self._get_background_job_statuses_unleased(jobs, timeout)
        finally:
            for lease in leases:
                lease.release()

    async def get_background_jobs(
        self,
        jobs: List[BackgroundJob],
        timeout: Optional[int] = None,
    ) -> List[BackgroundJobStatus]:
        """Get ordered VM status and hydrate output for completed jobs."""
        snapshots = await self.get_background_job_statuses(jobs, timeout=timeout)

        async def hydrate(
            job: BackgroundJob, snapshot: BackgroundJobStatusSnapshot
        ) -> BackgroundJobStatus:
            if not snapshot.completed:
                return BackgroundJobStatus(job_id=job.job_id, completed=False)
            assert snapshot.exit_code is not None
            return await self._background_job_output_coordinator.get(
                job, snapshot.exit_code, timeout
            )

        return list(
            await asyncio.gather(
                *(hydrate(job, snapshot) for job, snapshot in zip(jobs, snapshots))
            )
        )

    async def _read_background_job_output_stream(
        self,
        sandbox_id: str,
        path: str,
        deadline: float,
        timeout: Optional[int],
    ) -> tuple[Optional[_BackgroundJobOutputStream], Optional[str]]:
        output_timeout = (
            float(timeout) if timeout is not None else BACKGROUND_JOB_OUTPUT_FETCH_TIMEOUT_SECONDS
        )
        loop = asyncio.get_running_loop()
        remaining = deadline - loop.time()
        if remaining <= 0:
            return None, f"Output retrieval deadline exceeded after {output_timeout:g}s"
        request_timeout = max(1, min(timeout if timeout is not None else 30, math.ceil(remaining)))

        async def fetch() -> ReadFileResponse:
            return await self.read_file(
                sandbox_id,
                path,
                timeout=request_timeout,
                offset=-JOB_OUTPUT_TAIL_BYTES,
                length=JOB_OUTPUT_TAIL_BYTES,
            )

        try:
            response = await asyncio.wait_for(fetch(), timeout=remaining)
            return _BackgroundJobOutputStream(response.content, bool(response.truncated)), None
        except SandboxFileNotFoundError:
            return _BackgroundJobOutputStream("", False), None
        except asyncio.TimeoutError:
            return None, f"Output retrieval deadline exceeded after {output_timeout:g}s"
        except APIError as exc:
            return None, _format_exception_diagnostic(exc)

    async def _get_completed_background_job_output(
        self,
        sandbox_id: str,
        job: BackgroundJob,
        exit_code: int,
        timeout: Optional[int],
    ) -> BackgroundJobStatus:
        """Compatibility wrapper for coordinated output hydration."""
        return await self._background_job_output_coordinator.get(job, exit_code, timeout)

    async def _fetch_background_job_statuses(
        self, keys: List[tuple[str, str]]
    ) -> Dict[tuple[str, str], BackgroundJobStatusSnapshot | _BatchItemError]:
        """Fetch one coalesced VM job batch for concurrent run waiters."""
        jobs = [_canonical_background_job(sandbox_id, job_id) for sandbox_id, job_id in keys]
        body = await self._request_background_job_status_batch(jobs)
        if body is None:

            async def get_legacy_status(
                job: BackgroundJob,
            ) -> BackgroundJobStatusSnapshot | _BatchItemError:
                try:
                    return (await self._get_background_job_statuses_legacy_unleased([job], None))[0]
                except Exception as exc:
                    return _BatchItemError(exc)

            statuses = await asyncio.gather(*(get_legacy_status(job) for job in jobs))
            return {(job.sandbox_id, job.job_id): status for job, status in zip(jobs, statuses)}

        results: Dict[tuple[str, str], BackgroundJobStatusSnapshot | _BatchItemError] = {}
        for error in body.errors:
            key = (error.sandbox_id, error.job_id)
            details = f"{error.sandbox_id}/{error.job_id}: {error.message}"
            exc = (
                BatchStatusUnsupportedError(details)
                if error.code == "NOT_VM"
                else APIError(f"Background job batch status failed: {details}")
            )
            results[key] = _BatchItemError(exc)

        runtime_statuses = {(status.sandbox_id, status.job_id): status for status in body.statuses}

        def build_status(
            job: BackgroundJob,
        ) -> BackgroundJobStatusSnapshot | _BatchItemError | None:
            key = (job.sandbox_id, job.job_id)
            if key in results:
                return None
            runtime_status = runtime_statuses.get(key)
            if runtime_status is None:
                return None
            if runtime_status.completed and runtime_status.exit_code is None:
                return _BatchItemError(
                    APIError(f"Completed VM background job {job.job_id} omitted exit_code")
                )
            return runtime_status

        statuses = [build_status(job) for job in jobs]
        for job, status in zip(jobs, statuses):
            if status is not None:
                results[(job.sandbox_id, job.job_id)] = status
        await self._reconcile_background_job_liveness(jobs, results, None)
        return results

    async def run_background_job(
        self,
        sandbox_id: str,
        command: str,
        timeout: int = 900,
        working_dir: Optional[str] = None,
        env: Optional[Dict[str, str]] = None,
        poll_interval: int = 3,
    ) -> BackgroundJobStatus:
        """Run a command in the background and wait for completion (async).

        Combines start_background_job() + polling into a single call.
        Use this for long-running commands that would exceed HTTP timeouts
        with execute_command().

        Args:
            sandbox_id: The sandbox ID
            command: Command to execute
            timeout: Maximum seconds to wait for completion
            working_dir: Working directory for command execution
            env: Environment variables
            poll_interval: Initial seconds between status polls. The interval
                backs off to a maximum of 20 seconds as the job ages.

        Returns:
            BackgroundJobStatus with exit_code, stdout, stderr

        Raises:
            CommandTimeoutError: If command doesn't complete within timeout
            SandboxNotRunningError: If the sandbox terminates while the command is running
        """
        job = await self.start_background_job(sandbox_id, command, working_dir=working_dir, env=env)
        deadline = time.monotonic() + timeout
        poll_delay = min(float(poll_interval), BACKGROUND_JOB_POLL_MAX_DELAY)
        while True:
            try:
                snapshot = await self._background_job_status_batcher.get((sandbox_id, job.job_id))
            except APIError as error:
                # Error classification gets a separate bounded grace period so a
                # status poll that overruns the job deadline can still report that
                # the sandbox terminated.
                context_timeout = _SANDBOX_ERROR_CONTEXT_TIMEOUT_SECONDS
                try:
                    ctx = await asyncio.wait_for(
                        self._get_sandbox_error_context(
                            sandbox_id,
                            timeout=context_timeout,
                        ),
                        timeout=context_timeout,
                    )
                except asyncio.TimeoutError:
                    raise error from None
                if ctx["status"] in ("TERMINATED", "ERROR", "TIMEOUT"):
                    _raise_not_running_error(sandbox_id, ctx, command=command, cause=error)
                raise
            if snapshot.completed:
                assert snapshot.exit_code is not None
                return await self._background_job_output_coordinator.get(
                    job, snapshot.exit_code, None
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            await asyncio.sleep(min(poll_delay, remaining))
            poll_delay = _next_background_job_poll_delay(poll_delay)
        raise CommandTimeoutError(sandbox_id, command, timeout)

    async def wait_for_creation(
        self,
        sandbox_id: str,
        max_attempts: int = 60,
        stability_checks: int = 1,
        image_build_timeout_seconds: int = 3000,
    ) -> None:
        """Wait for sandbox to be running and stable (async version).

        Args:
            sandbox_id: The sandbox ID to wait for
            max_attempts: Defines the wall-clock budget for the wait, expressed
                in polls of the legacy fixed-interval schedule (see
                `_creation_timeout_seconds`). Status polls now back off, so this
                bounds elapsed time rather than the literal number of requests.
                Reaching RUNNING starts a fresh budget of the same size for the
                reachability phase, so a wait that gets that far can take up to
                twice this long.
            stability_checks: Number of consecutive successful reachability checks required
            image_build_timeout_seconds: Separate wall-clock budget while the
                platform auto-builds the VM image for a first-use image (the
                sandbox stays PENDING with pending_image_build_id set). That
                phase polls slowly and does not consume the creation budget.
        """
        consecutive_successes = 0
        image_build_deadline: Optional[float] = None
        timeout_seconds = _creation_timeout_seconds(max_attempts)
        deadline = time.monotonic() + timeout_seconds
        poll_index = 0
        reachability_phase = False
        last_reachability_error: BaseException | None = None
        while time.monotonic() < deadline:
            sandbox = await self._sandbox_status_batcher.get(sandbox_id)
            if sandbox.status == "RUNNING":
                if not reachability_phase:
                    reachability_phase = True
                    deadline = time.monotonic() + timeout_seconds
                    poll_index = 0
                lease = self._poll_leases.acquire(sandbox_id)
                try:
                    try:
                        reachable = await self._is_sandbox_reachable(sandbox_id)
                    finally:
                        lease.release()
                except Exception as error:
                    if not _is_retryable_reachability_error(error):
                        raise
                    last_reachability_error = error
                    reachable = False
                if reachable:
                    consecutive_successes += 1
                    if consecutive_successes >= stability_checks:
                        await self._join_pending_lan([sandbox_id])
                        return
                    # Small delay between stability checks
                    await asyncio.sleep(0.5)
                    continue
                else:
                    # Reset counter if check fails
                    consecutive_successes = 0
            elif sandbox.status in ["ERROR", "TERMINATED", "TIMEOUT"]:
                ctx = {
                    "status": sandbox.status,
                    "error_type": sandbox.error_type,
                    "error_message": sandbox.error_message,
                }
                _raise_not_running_error(sandbox.sandbox_id, ctx)
            elif _is_waiting_for_image_build(sandbox):
                # The platform is building the VM image for this sandbox; it
                # starts on its own once the build completes. This phase runs on
                # its own budget, so hold the creation deadline back while it
                # lasts and reset the backoff for when the sandbox starts.
                if image_build_deadline is None:
                    image_build_deadline = time.monotonic() + image_build_timeout_seconds
                if time.monotonic() >= image_build_deadline:
                    raise SandboxNotRunningError(
                        sandbox_id,
                        message="Timeout waiting for the VM image build",
                    )
                await asyncio.sleep(10)
                deadline = time.monotonic() + timeout_seconds
                poll_index = 0
                continue

            # Never sleep past the deadline. The loop only re-checks it on the
            # next iteration, so an uncapped backoff delay would let the wait
            # run up to CREATION_POLL_MAX_DELAY (plus jitter) beyond the budget.
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            await asyncio.sleep(min(_creation_poll_delay(poll_index), remaining))
            poll_index += 1
        if reachability_phase:
            error = _reachability_timeout_error(
                sandbox_id,
                timeout_seconds,
                last_reachability_error,
            )
            raise error from last_reachability_error
        raise SandboxNotRunningError(
            sandbox_id,
            message=f"Sandbox did not reach RUNNING within {timeout_seconds:g}s",
        )

    async def bulk_wait_for_creation(
        self,
        sandbox_ids: List[str],
        max_attempts: int = 60,
        image_build_timeout_seconds: int = 3000,
    ) -> Dict[str, str]:
        """Wait for up to 100 sandboxes using the batch lifecycle endpoint.

        Sandboxes PENDING on an automatic VM image build (first use of an
        image) are waited on a separate slower budget bounded by
        image_build_timeout_seconds instead of consuming max_attempts.
        """

        _validate_unique_batch_values(sandbox_ids, "sandbox_ids")
        final_statuses: Dict[str, str] = {}
        last_reachability_errors: Dict[str, BaseException] = {}
        image_build_deadline: Optional[float] = None

        attempt = 0
        while attempt < max_attempts:
            try:
                leases = self._poll_leases.acquire_many(sandbox_ids)
                try:
                    try:
                        response = await self.get_sandbox_statuses(sandbox_ids)
                    except BatchStatusUnsupportedError:
                        outcomes = await self._fetch_sandbox_statuses(sandbox_ids)
                        snapshots = []
                        for sandbox_id in sandbox_ids:
                            outcome = outcomes[sandbox_id]
                            if isinstance(outcome, _BatchItemError):
                                raise outcome.error
                            snapshots.append(outcome)
                        response = BatchSandboxStatusResponse(
                            statuses=snapshots,
                            errors=[],
                        )
                finally:
                    for lease in leases:
                        lease.release()
            except Exception as exc:
                if "429" in str(exc) or "Too Many Requests" in str(exc):
                    await asyncio.sleep(min(2**attempt, 60))
                    continue
                raise

            if response.errors:
                failures = [(error.sandbox_id, error.code) for error in response.errors]
                raise RuntimeError(f"Sandboxes unavailable: {failures}")

            total_running = 0
            all_failed = []
            total_image_build_waiting = 0
            for snapshot in response.statuses:
                status_value = snapshot.status.value
                if status_value == "RUNNING":
                    total_running += 1
                    final_statuses[snapshot.sandbox_id] = status_value
                elif status_value in ["ERROR", "TERMINATED", "TIMEOUT"]:
                    all_failed.append((snapshot.sandbox_id, status_value))
                    final_statuses[snapshot.sandbox_id] = status_value
                elif _is_waiting_for_image_build(snapshot):
                    total_image_build_waiting += 1

            if all_failed:
                raise RuntimeError(f"Sandboxes failed: {all_failed}")

            if total_running == len(sandbox_ids):
                all_reachable = True
                for sandbox_id in sandbox_ids:
                    if final_statuses.get(sandbox_id) == "RUNNING":
                        lease = self._poll_leases.acquire(sandbox_id)
                        try:
                            try:
                                reachable = await self._is_sandbox_reachable(sandbox_id)
                            finally:
                                lease.release()
                        except Exception as error:
                            if not _is_retryable_reachability_error(error):
                                raise
                            last_reachability_errors[sandbox_id] = error
                            reachable = False
                        if not reachable:
                            all_reachable = False
                            final_statuses.pop(sandbox_id, None)

                if all_reachable:
                    await self._join_pending_lan(sandbox_ids)
                    return final_statuses

            if total_image_build_waiting:
                # At least one sandbox is waiting on an automatic VM image
                # build; poll slowly on the image-build budget instead of
                # consuming the normal attempts.
                if image_build_deadline is None:
                    image_build_deadline = time.monotonic() + image_build_timeout_seconds
                if time.monotonic() < image_build_deadline:
                    await asyncio.sleep(10)
                    continue
                break

            attempt += 1
            sleep_time = 1 if attempt <= 5 else 2
            await asyncio.sleep(sleep_time)

        for sandbox_id in sandbox_ids:
            if sandbox_id not in final_statuses:
                final_statuses[sandbox_id] = "TIMEOUT"

        detail = ""
        if last_reachability_errors:
            errors = {
                sandbox_id: f"{error.__class__.__name__}: {error}"
                for sandbox_id, error in last_reachability_errors.items()
            }
            detail = f" Last reachability errors: {errors}"
        raise RuntimeError(
            f"Timeout waiting for sandboxes to be ready. Status: {final_statuses}.{detail}"
        )

    async def upload_file(
        self,
        sandbox_id: str,
        file_path: str,
        local_file_path: str,
        timeout: Optional[int] = None,
    ) -> FileUploadResponse:
        """Upload a file to a sandbox via gateway (async)

        Uses aiofiles for non-blocking file I/O, then passes content to httpx.
        File content is loaded into memory, suitable for typical sandbox files.

        Args:
            sandbox_id: The sandbox ID
            file_path: Remote path in the sandbox
            local_file_path: Local file path to upload
            timeout: Optional timeout in seconds
        """
        if not await asyncio.to_thread(os.path.exists, local_file_path):
            raise FileNotFoundError(f"Local file not found: {local_file_path}")

        params = {"path": file_path, "sandbox_id": sandbox_id}

        effective_timeout = timeout if timeout is not None else 300

        # Read file asynchronously (non-blocking I/O)
        async with aiofiles.open(local_file_path, "rb") as f:
            file_content = await f.read()

        reauthed = False
        attempt = 0
        for _ in range(MAX_GATEWAY_ATTEMPTS):
            auth = await self._auth_cache.get_or_refresh(sandbox_id)
            gateway_url = auth["gateway_url"].rstrip("/")
            url = f"{gateway_url}/{auth['user_ns']}/{auth['job_id']}/upload"
            headers = {"Authorization": f"Bearer {auth['token']}"}
            try:
                files = {"file": (os.path.basename(local_file_path), file_content)}
                response = await self._gateway_post(
                    url, headers=headers, timeout=effective_timeout, files=files, params=params
                )
                response.raise_for_status()
                return FileUploadResponse.model_validate(response.json())
            except httpx.TimeoutException as e:
                raise UploadTimeoutError(sandbox_id, file_path, effective_timeout) from e
            except httpx.HTTPStatusError as e:
                if e.response.status_code == 507:
                    raise SandboxDiskFullError(
                        f"Upload failed: sandbox disk is full (no space left). "
                        f"Details: {e.response.text}"
                    ) from e
                if _is_gateway_sandbox_terminated(e.response):
                    _raise_sandbox_gone(
                        sandbox_id, await self._get_sandbox_error_context(sandbox_id), cause=e
                    )
                if e.response.status_code == 401 and await self._should_retry_401(
                    sandbox_id, reauthed
                ):
                    reauthed = True
                    continue
                if e.response.status_code == 409:
                    if await self._should_retry_409(sandbox_id, e, attempt):
                        attempt += 1
                        continue
                elif await self._should_retry_upload_error(e, attempt):
                    attempt += 1
                    continue
                error_details = (
                    f"HTTP {e.response.status_code} {e.request.method} "
                    f"{e.request.url}: {e.response.text}"
                )
                raise APIError(f"Upload failed: {error_details}") from e
            except httpx.RequestError as e:
                req = getattr(e, "request", None)
                method = getattr(req, "method", "?")
                u = getattr(req, "url", "?")
                raise APIError(f"Upload failed: {e.__class__.__name__} at {method} {u}: {e}") from e
            except Exception as e:
                raise APIError(f"Upload failed: {e.__class__.__name__}: {e}") from e

        raise APIError("Upload failed after retries")

    async def upload_bytes(
        self,
        sandbox_id: str,
        file_path: str,
        file_bytes: bytes,
        filename: str,
        timeout: Optional[int] = None,
    ) -> FileUploadResponse:
        """Upload bytes directly to sandbox via gateway without writing to disk (async)

        Args:
            sandbox_id: The sandbox ID
            file_path: Remote path in the sandbox where the file will be saved
            file_bytes: The bytes content to upload
            filename: Name for the file (used in multipart form)
            timeout: Optional timeout in seconds
        """
        params = {"path": file_path, "sandbox_id": sandbox_id}

        effective_timeout = timeout if timeout is not None else 300

        reauthed = False
        attempt = 0
        for _ in range(MAX_GATEWAY_ATTEMPTS):
            auth = await self._auth_cache.get_or_refresh(sandbox_id)
            gateway_url = auth["gateway_url"].rstrip("/")
            url = f"{gateway_url}/{auth['user_ns']}/{auth['job_id']}/upload"
            headers = {"Authorization": f"Bearer {auth['token']}"}
            try:
                files = {"file": (filename, file_bytes)}
                response = await self._gateway_post(
                    url, headers=headers, timeout=effective_timeout, files=files, params=params
                )
                response.raise_for_status()
                return FileUploadResponse.model_validate(response.json())
            except httpx.TimeoutException:
                raise UploadTimeoutError(sandbox_id, file_path, effective_timeout)
            except httpx.HTTPStatusError as e:
                if e.response.status_code == 507:
                    raise SandboxDiskFullError(
                        f"Upload failed: sandbox disk is full (no space left). "
                        f"Details: {e.response.text}"
                    ) from e
                if _is_gateway_sandbox_terminated(e.response):
                    _raise_sandbox_gone(
                        sandbox_id, await self._get_sandbox_error_context(sandbox_id), cause=e
                    )
                if e.response.status_code == 401 and await self._should_retry_401(
                    sandbox_id, reauthed
                ):
                    reauthed = True
                    continue
                if e.response.status_code == 409:
                    if await self._should_retry_409(sandbox_id, e, attempt):
                        attempt += 1
                        continue
                elif await self._should_retry_upload_error(e, attempt):
                    attempt += 1
                    continue
                error_details = f"HTTP {e.response.status_code}: {e.response.text}"
                raise APIError(f"Upload failed: {error_details}")
            except Exception as e:
                raise APIError(f"Upload failed: {str(e)}")

        raise APIError("Upload failed after retries")

    async def download_file(
        self,
        sandbox_id: str,
        file_path: str,
        local_file_path: str,
        timeout: Optional[int] = None,
    ) -> None:
        """Download a file from a sandbox via gateway (async)"""
        params = {"path": file_path, "sandbox_id": sandbox_id}

        effective_timeout = timeout if timeout is not None else 300

        reauthed = False
        attempt = 0
        for _ in range(MAX_GATEWAY_ATTEMPTS):
            auth = await self._auth_cache.get_or_refresh(sandbox_id)
            gateway_url = auth["gateway_url"].rstrip("/")
            url = f"{gateway_url}/{auth['user_ns']}/{auth['job_id']}/download"
            headers = {"Authorization": f"Bearer {auth['token']}"}
            try:
                response = await self._gateway_get(
                    url, headers=headers, params=params, timeout=effective_timeout
                )
                response.raise_for_status()
                content = response.content

                dir_path = os.path.dirname(local_file_path)
                if dir_path:
                    await asyncio.to_thread(os.makedirs, dir_path, exist_ok=True)

                # Write file asynchronously (non-blocking I/O)
                async with aiofiles.open(local_file_path, "wb") as f:
                    await f.write(content)
                return
            except httpx.TimeoutException as e:
                raise DownloadTimeoutError(sandbox_id, file_path, effective_timeout) from e
            except httpx.HTTPStatusError as e:
                if _is_gateway_sandbox_terminated(e.response):
                    _raise_sandbox_gone(
                        sandbox_id, await self._get_sandbox_error_context(sandbox_id), cause=e
                    )
                if e.response.status_code == 401 and await self._should_retry_401(
                    sandbox_id, reauthed
                ):
                    reauthed = True
                    continue
                if e.response.status_code == 409:
                    if await self._should_retry_409(sandbox_id, e, attempt):
                        attempt += 1
                        continue
                error_details = (
                    f"HTTP {e.response.status_code} {e.request.method} "
                    f"{e.request.url}: {e.response.text}"
                )
                raise APIError(f"Download failed: {error_details}") from e
            except httpx.RequestError as e:
                req = getattr(e, "request", None)
                method = getattr(req, "method", "?")
                u = getattr(req, "url", "?")
                raise APIError(
                    f"Download failed: {e.__class__.__name__} at {method} {u}: {e}"
                ) from e
            except Exception as e:
                raise APIError(f"Download failed: {e.__class__.__name__}: {e}") from e

        raise APIError("Download failed after retries")

    async def read_file(
        self,
        sandbox_id: str,
        file_path: str,
        timeout: Optional[int] = None,
        offset: Optional[int] = None,
        length: Optional[int] = None,
    ) -> ReadFileResponse:
        """Read a file (or a byte window of it) from a sandbox via gateway (async).

        offset/length require server-side windowed-read support. VM sandboxes
        don't support it yet: they ignore both params, return the whole file
        (subject to the read size limit), and omit total_size/offset/truncated
        from the response (detectable via ``response.offset is None``).
        """
        params: Dict[str, Any] = {"path": file_path}
        if offset is not None:
            params["offset"] = offset
        if length is not None:
            params["length"] = length

        effective_timeout = timeout if timeout is not None else 30

        reauthed = False
        attempt = 0
        for _ in range(MAX_GATEWAY_ATTEMPTS):
            auth = await self._auth_cache.get_or_refresh(sandbox_id)
            gateway_url = auth["gateway_url"].rstrip("/")
            url = f"{gateway_url}/{auth['user_ns']}/{auth['job_id']}/read-file"
            headers = {"Authorization": f"Bearer {auth['token']}"}
            try:
                response = await self._gateway_read_file_get(
                    url, headers=headers, params=params, timeout=effective_timeout
                )
                response.raise_for_status()
                return ReadFileResponse.model_validate(response.json())
            except httpx.TimeoutException as e:
                raise APIError(
                    f"Read file timed out after {effective_timeout}s "
                    f"({e.__class__.__name__}): {file_path}"
                ) from e
            except httpx.HTTPStatusError as e:
                if _is_gateway_sandbox_terminated(e.response):
                    _raise_sandbox_gone(
                        sandbox_id, await self._get_sandbox_error_context(sandbox_id), cause=e
                    )
                if e.response.status_code == 401 and await self._should_retry_401(
                    sandbox_id, reauthed
                ):
                    reauthed = True
                    continue
                if e.response.status_code == 404:
                    raise SandboxFileNotFoundError(f"File not found: {file_path}") from e
                if e.response.status_code == 413:
                    raise SandboxFileTooLargeError(
                        f"File too large to read: {file_path}: {e.response.text}"
                    ) from e
                if e.response.status_code == 409:
                    if await self._should_retry_409(sandbox_id, e, attempt):
                        attempt += 1
                        continue
                error_details = (
                    f"HTTP {e.response.status_code} {e.request.method} "
                    f"{e.request.url}: {e.response.text}"
                )
                raise APIError(f"Read file failed: {error_details}") from e
            except httpx.RequestError as e:
                req = getattr(e, "request", None)
                method = getattr(req, "method", "?")
                u = getattr(req, "url", "?")
                raise APIError(
                    f"Read file failed at {method} {u}: {_format_exception_diagnostic(e)}"
                ) from e
            except Exception as e:
                raise APIError(f"Read file failed: {e.__class__.__name__}: {e}") from e

        raise APIError("Read file failed after retries")

    async def _close(self) -> None:
        self._operation_leases.begin_close()
        batchers = (
            self._checkpoint_batcher,
            self._sandbox_status_batcher,
            self._background_job_status_batcher,
        )
        await asyncio.gather(
            *(
                batcher.aclose()
                for batcher in batchers
                if isinstance(batcher, _AsyncRequestBatcher)
            ),
            self._background_job_output_coordinator.aclose(),
        )
        await self._operation_leases.wait_for_idle()
        try:
            if self._gateway_client is not None:
                await self._gateway_client.aclose()
            # pyqwest's aclose() returns a bare awaitable that gather() rejects on 3.11.
            for transport in self._command_transports:
                await transport.aclose()
        finally:
            try:
                if isinstance(getattr(self, "_auth_cache", None), AsyncSandboxAuthCache):
                    await self._auth_cache.aclose()
            finally:
                await self.client.aclose()

    async def aclose(self) -> None:
        """Close this client's batchers, leases, and gateway tasks."""
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._close())
        try:
            await asyncio.shield(self._close_task)
        except asyncio.CancelledError:
            while not self._close_task.done():
                try:
                    await asyncio.shield(self._close_task)
                except asyncio.CancelledError:
                    pass
            if not self._close_task.cancelled():
                self._close_task.exception()
            raise

    async def __aenter__(self) -> "AsyncSandboxClient":
        """Async context manager entry"""
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Async context manager exit"""
        await self.aclose()
