"""Filesystem checkpoint SDK requests and response parsing."""

from datetime import datetime, timezone

import pytest
import pytest_asyncio

from prime_sandboxes import (
    APIClient,
    APIError,
    APITimeoutError,
    AsyncSandboxClient,
    CreateSandboxRequest,
    Sandbox,
    SandboxCheckpoint,
    SandboxClient,
    SandboxStatusSnapshot,
)


def checkpoint_response(
    state: str = "PENDING", merge: str | None = None, merge_error: str | None = None
) -> dict:
    now = datetime.now(timezone.utc).isoformat()
    return {
        "id": "checkpoint-1",
        "sandbox_id": "sandbox-1",
        "parent_id": None,
        "team_id": None,
        "state": state,
        "depth": 1,
        "docker_image": "python:3.11-slim",
        "merge": merge,
        "merge_error": merge_error,
        "created_at": now,
        "updated_at": now,
    }


def sandbox_response() -> dict:
    now = datetime.now(timezone.utc).isoformat()
    return {
        "id": "restored-1",
        "name": "restored",
        "docker_image": "python:3.11-slim",
        "cpu_cores": 1.0,
        "memory_gb": 1.0,
        "disk_size_gb": 5.0,
        "disk_mount_path": "/sandbox-workspace",
        "gpu_count": 0,
        "status": "PENDING",
        "timeout_minutes": 60,
        "created_at": now,
        "updated_at": now,
    }


def test_total_stored_bytes_adds_pause_memory() -> None:
    pause = SandboxCheckpoint.model_validate(
        checkpoint_response("DURABLE")
        | {"stored_bytes": 100, "has_memory": True, "snapshot_bytes": 50}
    )
    assert pause.total_stored_bytes == 150
    assert pause.model_dump()["total_stored_bytes"] == 150
    disk_only = SandboxCheckpoint.model_validate(
        checkpoint_response("DURABLE") | {"stored_bytes": 100}
    )
    assert not disk_only.has_memory
    assert disk_only.total_stored_bytes == 100
    # Unstored checkpoints and older responses omit sizes.
    assert SandboxCheckpoint.model_validate(checkpoint_response()).total_stored_bytes is None


def test_restore_request_rejects_image_and_disk_size() -> None:
    with pytest.raises(ValueError, match="omit docker_image"):
        CreateSandboxRequest(
            name="restored", checkpoint_id="checkpoint-1", docker_image="python:3.11-slim"
        )
    with pytest.raises(ValueError, match="omit docker_image"):
        CreateSandboxRequest(name="restored", checkpoint_id="checkpoint-1", disk_size_gb=10)


def test_restore_create_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    client = SandboxClient(APIClient(api_key="test-key"))
    calls = []

    def request(method: str, path: str, **kwargs: object) -> dict:
        calls.append((method, path, kwargs))
        return sandbox_response()

    monkeypatch.setattr(client.client, "request", request)
    restored = client.create(CreateSandboxRequest(name="restored", checkpoint_id="checkpoint-1"))

    assert restored.id == "restored-1"
    method, path, kwargs = calls[0]
    assert (method, path) == ("POST", "/sandbox")
    payload = kwargs["json"]
    assert payload["checkpoint_id"] == "checkpoint-1"
    assert payload["vm"] is True
    assert "docker_image" not in payload
    assert "disk_size_gb" not in payload


def test_restore_memory_requires_checkpoint() -> None:
    with pytest.raises(ValueError, match="restore_memory requires checkpoint_id"):
        CreateSandboxRequest(name="fork", docker_image="python:3.11-slim", restore_memory=True)


def test_memory_restore_payload_takes_the_paused_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    client = SandboxClient(APIClient(api_key="test-key"))
    payloads = []

    def request(method: str, path: str, **kwargs: object) -> dict:
        payloads.append(kwargs["json"])
        return sandbox_response()

    monkeypatch.setattr(client.client, "request", request)
    client.create(CreateSandboxRequest(name="fork", checkpoint_id="pause-1", restore_memory=True))
    client.create(
        CreateSandboxRequest(name="fork", checkpoint_id="pause-1", restore_memory=True, cpu_cores=2)
    )
    client.create(CreateSandboxRequest(name="cold", checkpoint_id="pause-1"))

    fork, explicit, cold = payloads
    assert fork["restore_memory"] is True
    # The defaults would conflict with a paused sandbox of another shape.
    for field in ("cpu_cores", "memory_gb", "gpu_count", "gpu_type"):
        assert field not in fork
    assert explicit["cpu_cores"] == 2
    assert "memory_gb" not in explicit
    assert "restore_memory" not in cold
    assert cold["cpu_cores"] == 1.0


@pytest.mark.asyncio
async def test_async_memory_restore_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    async with AsyncSandboxClient(api_key="test-key") as client:
        payloads = []

        async def request(method: str, path: str, **kwargs: object) -> dict:
            payloads.append(kwargs["json"])
            return sandbox_response()

        monkeypatch.setattr(client.client, "request", request)
        await client.create(
            CreateSandboxRequest(name="fork", checkpoint_id="pause-1", restore_memory=True)
        )

    assert payloads[0]["restore_memory"] is True
    assert "cpu_cores" not in payloads[0]


@pytest.mark.asyncio
async def test_async_restore_create_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    async with AsyncSandboxClient(api_key="test-key") as client:
        calls = []

        async def request(method: str, path: str, **kwargs: object) -> dict:
            calls.append((method, path, kwargs))
            return sandbox_response()

        monkeypatch.setattr(client.client, "request", request)
        restored = await client.create(
            CreateSandboxRequest(name="restored", checkpoint_id="checkpoint-1")
        )

    assert restored.id == "restored-1"
    payload = calls[0][2]["json"]
    assert payload["checkpoint_id"] == "checkpoint-1"
    assert "docker_image" not in payload
    assert "disk_size_gb" not in payload


def test_checkpoint_sync_requests_and_status(monkeypatch: pytest.MonkeyPatch) -> None:
    client = SandboxClient(APIClient(api_key="test-key"))
    calls = []

    def request(method: str, path: str, **kwargs) -> dict:
        calls.append((method, path))
        return checkpoint_response("PENDING" if method == "POST" else "DURABLE")

    monkeypatch.setattr(client.client, "request", request)
    created = client.checkpoint("sandbox-1")
    durable = client.get_checkpoint(created.id)

    assert isinstance(created, SandboxCheckpoint)
    assert created.state == "PENDING"
    assert durable.state == "DURABLE"
    assert calls == [
        ("POST", "/sandbox/sandbox-1/checkpoints"),
        ("GET", "/sandbox/checkpoints/checkpoint-1"),
    ]


@pytest.mark.asyncio
async def test_checkpoint_async_requests_and_status(monkeypatch: pytest.MonkeyPatch) -> None:
    async with AsyncSandboxClient(api_key="test-key") as client:
        calls = []

        async def request(method: str, path: str, **kwargs) -> dict:
            calls.append((method, path))
            return checkpoint_response("PENDING" if method == "POST" else "DURABLE")

        monkeypatch.setattr(client.client, "request", request)
        created = await client.checkpoint("sandbox-1")
        durable = await client.get_checkpoint(created.id)

    assert created.state == "PENDING"
    assert durable.state == "DURABLE"
    assert calls == [
        ("POST", "/sandbox/sandbox-1/checkpoints"),
        ("GET", "/sandbox/checkpoints/checkpoint-1"),
    ]


def test_list_checkpoints_sync_and_filter(monkeypatch: pytest.MonkeyPatch) -> None:
    client = SandboxClient(APIClient(api_key="test-key"))
    calls = []

    def request(method: str, path: str, params: dict | None = None) -> dict:
        calls.append((method, path, params))
        return {"checkpoints": [checkpoint_response("DURABLE")]}

    monkeypatch.setattr(client.client, "request", request)
    listed = client.list_checkpoints("sandbox-1")
    filtered = client.list_checkpoints("sandbox-1", "checkpoint-1")

    assert [c.state for c in listed] == ["DURABLE"]
    assert filtered[0].id == "checkpoint-1"
    assert calls == [
        ("GET", "/sandbox/sandbox-1/checkpoints", None),
        ("GET", "/sandbox/sandbox-1/checkpoints", {"checkpoint_id": "checkpoint-1"}),
    ]


@pytest.mark.asyncio
async def test_list_checkpoints_async(monkeypatch: pytest.MonkeyPatch) -> None:
    async with AsyncSandboxClient(api_key="test-key") as client:
        calls = []

        async def request(method: str, path: str, params: dict | None = None) -> dict:
            calls.append((method, path, params))
            return {"checkpoints": []}

        monkeypatch.setattr(client.client, "request", request)
        listed = await client.list_checkpoints("sandbox-1", "checkpoint-1")

    assert listed == []
    assert calls == [
        ("GET", "/sandbox/sandbox-1/checkpoints", {"checkpoint_id": "checkpoint-1"}),
    ]


@pytest_asyncio.fixture(params=[False, True], ids=["sync", "async"])
async def checkpoint_client(request):
    if request.param:
        async with AsyncSandboxClient(api_key="test-key") as client:
            yield client
    else:
        client = SandboxClient(APIClient(api_key="test-key"))
        try:
            yield client
        finally:
            client.client.client.close()


async def wait_for_checkpoint(client, timeout_seconds=300):
    if isinstance(client, AsyncSandboxClient):
        return await client.wait_for_checkpoint("checkpoint-1", timeout_seconds)
    return client.wait_for_checkpoint("checkpoint-1", timeout_seconds)


@pytest.fixture
def checkpoint_clock(monkeypatch):
    from prime_sandboxes import _polling
    from prime_sandboxes import sandbox as module

    sleeps = []
    now = [0.0]

    def sleep(delay):
        sleeps.append(delay)
        now[0] += delay

    async def async_sleep(delay):
        sleep(delay)

    monkeypatch.setattr(module.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(module.time, "sleep", sleep)
    monkeypatch.setattr(module.asyncio, "sleep", async_sleep)
    # The shared poll-delay helpers moved into _polling.
    monkeypatch.setattr(_polling.random, "uniform", lambda low, high: 0.0)
    return sleeps


def mock_checkpoint_status(client, monkeypatch, states, error=None):
    calls = []
    responses = iter(states)

    def get(checkpoint_id):
        calls.append(checkpoint_id)
        return SandboxCheckpoint.model_validate(
            {**checkpoint_response(next(responses)), "error": error}
        )

    async def async_get(checkpoint_id):
        return get(checkpoint_id)

    monkeypatch.setattr(
        client._checkpoint_batcher,
        "get",
        async_get if isinstance(client, AsyncSandboxClient) else get,
    )
    return calls


@pytest.mark.asyncio
@pytest.mark.parametrize("states", [["DURABLE"], ["PENDING", "FROZEN", "DURABLE"]])
async def test_wait_for_checkpoint_durable(
    checkpoint_client, checkpoint_clock, monkeypatch, states
):
    calls = mock_checkpoint_status(checkpoint_client, monkeypatch, states)
    durable = await wait_for_checkpoint(checkpoint_client)
    assert durable.state == "DURABLE"
    assert calls == ["checkpoint-1"] * len(states)
    # Non-terminal polls inside the fast window all wait the fast delay.
    assert checkpoint_clock == ([] if len(states) == 1 else [1.0, 1.0])


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["FAILED", "DELETING"])
async def test_wait_for_checkpoint_terminal(
    checkpoint_client, checkpoint_clock, monkeypatch, state
):
    mock_checkpoint_status(checkpoint_client, monkeypatch, [state], error="upload failed")
    with pytest.raises(RuntimeError, match=f"checkpoint-1.*{state}.*upload failed"):
        await wait_for_checkpoint(checkpoint_client)
    assert checkpoint_clock == []


@pytest.mark.asyncio
async def test_wait_for_checkpoint_timeout(checkpoint_client, checkpoint_clock, monkeypatch):
    calls = mock_checkpoint_status(checkpoint_client, monkeypatch, ["PENDING", "FROZEN"])
    with pytest.raises(TimeoutError, match="checkpoint-1.*2s"):
        await wait_for_checkpoint(checkpoint_client, timeout_seconds=2)
    assert calls == ["checkpoint-1", "checkpoint-1"]
    assert checkpoint_clock == [1.0, 1.0]


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan")])
async def test_wait_for_checkpoint_invalid_timeout(checkpoint_client, monkeypatch, timeout):
    calls = mock_checkpoint_status(checkpoint_client, monkeypatch, [])
    with pytest.raises(ValueError, match="timeout_seconds"):
        await wait_for_checkpoint(checkpoint_client, timeout_seconds=timeout)
    assert calls == []


@pytest.mark.asyncio
async def test_wait_for_checkpoint_api_error(checkpoint_client, monkeypatch):
    from prime_sandboxes import APIError

    def get(checkpoint_id):
        raise APIError("HTTP 404: checkpoint not found")

    async def async_get(checkpoint_id):
        return get(checkpoint_id)

    monkeypatch.setattr(
        checkpoint_client._checkpoint_batcher,
        "get",
        async_get if isinstance(checkpoint_client, AsyncSandboxClient) else get,
    )
    with pytest.raises(APIError, match="404"):
        await wait_for_checkpoint(checkpoint_client)


@pytest.mark.asyncio
async def test_wait_for_checkpoint_outlasts_rate_limited_lookups(
    checkpoint_client, checkpoint_clock, monkeypatch
):
    from prime_sandboxes import APIError

    script = iter([APIError("HTTP 429: Too Many Requests")] * 2 + ["PENDING", "DURABLE"])
    calls = []

    def get(checkpoint_id):
        calls.append(checkpoint_id)
        step = next(script)
        if isinstance(step, Exception):
            raise step
        return SandboxCheckpoint.model_validate(checkpoint_response(step))

    async def async_get(checkpoint_id):
        return get(checkpoint_id)

    monkeypatch.setattr(
        checkpoint_client._checkpoint_batcher,
        "get",
        async_get if isinstance(checkpoint_client, AsyncSandboxClient) else get,
    )
    durable = await wait_for_checkpoint(checkpoint_client)
    assert durable.state == "DURABLE"
    assert len(calls) == 4
    # After a 429 the wait drops the fast cadence for creation's backoff.
    assert checkpoint_clock == [1.0, 1.5, 2.25]


@pytest.mark.asyncio
async def test_wait_for_checkpoint_cancellation(monkeypatch):
    import asyncio

    async with AsyncSandboxClient(api_key="test-key") as client:
        mock_checkpoint_status(client, monkeypatch, ["PENDING"])
        sleeping = asyncio.Event()

        async def sleep(delay):
            sleeping.set()
            await asyncio.Event().wait()

        monkeypatch.setattr("prime_sandboxes.sandbox.asyncio.sleep", sleep)
        task = asyncio.create_task(client.wait_for_checkpoint("checkpoint-1"))
        await sleeping.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


def mock_checkpoint_merges(client, monkeypatch, merge_states):
    """Return DURABLE checkpoints whose merge status follows merge_states."""
    calls = []
    responses = iter(merge_states)

    def get(checkpoint_id):
        calls.append(checkpoint_id)
        merge, merge_error = next(responses)
        return SandboxCheckpoint.model_validate(
            checkpoint_response("DURABLE", merge=merge, merge_error=merge_error)
        )

    async def async_get(checkpoint_id):
        return get(checkpoint_id)

    monkeypatch.setattr(
        client._checkpoint_batcher,
        "get",
        async_get if isinstance(client, AsyncSandboxClient) else get,
    )
    return calls


@pytest.mark.asyncio
async def test_wait_for_checkpoint_polls_until_merge_not_pending(
    checkpoint_client, checkpoint_clock, monkeypatch
):
    calls = mock_checkpoint_merges(
        checkpoint_client, monkeypatch, [("pending", None), ("merged", None)]
    )

    checkpoint = await wait_for_checkpoint(checkpoint_client)

    assert checkpoint.state == "DURABLE"
    assert checkpoint.merge == "merged"
    assert calls == ["checkpoint-1", "checkpoint-1"]
    assert checkpoint_clock == [1.0]


@pytest.mark.asyncio
async def test_wait_for_checkpoint_merge_failed_raises(
    checkpoint_client, checkpoint_clock, monkeypatch
):
    calls = mock_checkpoint_merges(checkpoint_client, monkeypatch, [("failed", "quota exceeded")])

    with pytest.raises(RuntimeError, match="checkpoint-1.*volume merge failed.*quota exceeded"):
        await wait_for_checkpoint(checkpoint_client)
    assert calls == ["checkpoint-1"]
    assert checkpoint_clock == []


@pytest.mark.asyncio
async def test_wait_for_checkpoint_merge_pending_timeout(
    checkpoint_client, checkpoint_clock, monkeypatch
):
    calls = mock_checkpoint_merges(checkpoint_client, monkeypatch, [("pending", None)] * 2)

    with pytest.raises(TimeoutError, match="checkpoint-1.*volume merge.*2s"):
        await wait_for_checkpoint(checkpoint_client, timeout_seconds=2)
    assert calls == ["checkpoint-1", "checkpoint-1"]
    assert checkpoint_clock == [1.0, 1.0]


@pytest.mark.asyncio
async def test_wait_for_checkpoint_older_server_without_merge_fields(
    checkpoint_client, checkpoint_clock, monkeypatch
):
    # Older servers omit merge and merge_error entirely; the wait returns at
    # DURABLE exactly as before.
    calls = []

    def get(checkpoint_id):
        calls.append(checkpoint_id)
        row = {
            key: value
            for key, value in checkpoint_response("DURABLE").items()
            if key not in ("merge", "merge_error")
        }
        return SandboxCheckpoint.model_validate(row)

    async def async_get(checkpoint_id):
        return get(checkpoint_id)

    monkeypatch.setattr(
        checkpoint_client._checkpoint_batcher,
        "get",
        async_get if isinstance(checkpoint_client, AsyncSandboxClient) else get,
    )

    checkpoint = await wait_for_checkpoint(checkpoint_client)

    assert checkpoint.state == "DURABLE"
    assert checkpoint.merge is None
    assert checkpoint.merge_error is None
    assert calls == ["checkpoint-1"]
    assert checkpoint_clock == []


def mock_checkpoint_script(client, monkeypatch, rows):
    """Serve a scripted list of checkpoint rows; one per poll."""
    calls = []
    responses = iter(rows)

    def get(checkpoint_id):
        calls.append(checkpoint_id)
        return SandboxCheckpoint.model_validate(next(responses))

    async def async_get(checkpoint_id):
        return get(checkpoint_id)

    monkeypatch.setattr(
        client._checkpoint_batcher,
        "get",
        async_get if isinstance(client, AsyncSandboxClient) else get,
    )
    return calls


@pytest.mark.asyncio
async def test_wait_for_checkpoint_fast_window_expires_to_backoff(
    checkpoint_client, checkpoint_clock, monkeypatch
):
    # Non-terminal polls sleep the fixed fast delay for the first
    # CHECKPOINT_POLL_FAST_WINDOW seconds, then the backoff law resumes from
    # a fresh index.
    rows = [checkpoint_response("PENDING")] * 13 + [checkpoint_response("DURABLE")]

    mock_checkpoint_script(checkpoint_client, monkeypatch, rows)
    checkpoint = await wait_for_checkpoint(checkpoint_client)

    assert checkpoint.state == "DURABLE"
    assert checkpoint_clock == [1.0] * 10 + [1.0, 1.5, 2.0]


@pytest.mark.asyncio
async def test_wait_for_checkpoint_merge_rearms_fast_cadence(
    checkpoint_client, checkpoint_clock, monkeypatch
):
    # The merge phase re-arms the fast window even after the upload phase
    # already fell back to backoff.
    rows = [checkpoint_response("PENDING")] * 12
    rows += [
        checkpoint_response("DURABLE", merge="pending"),
        checkpoint_response("DURABLE", merge="pending"),
        checkpoint_response("DURABLE", merge="merged"),
    ]

    mock_checkpoint_script(checkpoint_client, monkeypatch, rows)
    checkpoint = await wait_for_checkpoint(checkpoint_client)

    assert checkpoint.merge == "merged"
    # Upload: ten fast sleeps, then the backoff law takes over.
    # Merge: one re-armed fast window, no matter how late the merge began.
    assert checkpoint_clock == [1.0] * 10 + [1.0, 1.5] + [1.0, 1.0]


@pytest.mark.asyncio
async def test_wait_for_checkpoint_merge_rearms_only_once(
    checkpoint_client, checkpoint_clock, monkeypatch
):
    # Once the re-armed merge window itself expires, later merge-pending polls
    # fall back to a fresh backoff index instead of re-arming again.
    rows = [checkpoint_response("PENDING")] * 12
    rows += [checkpoint_response("DURABLE", merge="pending")] * 11
    rows += [checkpoint_response("DURABLE", merge="merged")]

    mock_checkpoint_script(checkpoint_client, monkeypatch, rows)
    checkpoint = await wait_for_checkpoint(checkpoint_client)

    assert checkpoint.merge == "merged"
    # Twelve upload sleeps (fast window + backoff), ten re-armed fast sleeps,
    # then a fresh backoff index after the merge window expires.
    assert checkpoint_clock == [1.0] * 10 + [1.0, 1.5] + [1.0] * 10 + [1.0]


@pytest.mark.asyncio
async def test_wait_for_checkpoint_backoff_caps_at_max_delay(
    checkpoint_client, checkpoint_clock, monkeypatch
):
    rows = [checkpoint_response("PENDING")] * 29 + [checkpoint_response("DURABLE")]

    mock_checkpoint_script(checkpoint_client, monkeypatch, rows)
    checkpoint = await wait_for_checkpoint(checkpoint_client)

    assert checkpoint.state == "DURABLE"
    # Ten fast sleeps, one backoff ramp, then the capped 2s delay.
    assert checkpoint_clock == [1.0] * 11 + [1.5] + [2.0] * 17


async def concurrent_checkpoint_waits(client, checkpoint_ids):
    import asyncio
    import threading
    from concurrent.futures import ThreadPoolExecutor

    if isinstance(client, AsyncSandboxClient):
        return await asyncio.gather(
            *(client.wait_for_checkpoint(checkpoint_id) for checkpoint_id in checkpoint_ids),
            return_exceptions=True,
        )
    barrier = threading.Barrier(len(checkpoint_ids))

    def wait(checkpoint_id):
        barrier.wait(timeout=5)
        try:
            return client.wait_for_checkpoint(checkpoint_id)
        except Exception as error:
            return error

    with ThreadPoolExecutor(max_workers=len(checkpoint_ids)) as pool:
        return list(pool.map(wait, checkpoint_ids))


def mock_checkpoint_batch(client, monkeypatch, missing=None, unsupported=False):
    from prime_sandboxes import APIError

    calls = []

    def request(method, path, **kwargs):
        calls.append((method, path, kwargs))
        if method == "GET":
            return {**checkpoint_response("DURABLE"), "id": path.rsplit("/", 1)[-1]}
        assert path == "/sandbox/checkpoints:batchGet"
        assert kwargs["idempotent_post"] is True
        if unsupported:
            raise APIError("HTTP 404: Not Found")
        ids = kwargs["json"]["checkpoint_ids"]
        return {
            "checkpoints": [
                {
                    **checkpoint_response("DURABLE"),
                    "id": checkpoint_id,
                    "sandbox_id": f"sandbox-{checkpoint_id}",
                }
                for checkpoint_id in ids
                if checkpoint_id != missing
            ],
            "errors": (
                [{"checkpoint_id": missing, "code": "NOT_FOUND", "message": "Checkpoint not found"}]
                if missing in ids
                else []
            ),
        }

    async def async_request(method, path, **kwargs):
        return request(method, path, **kwargs)

    monkeypatch.setattr(
        client.client,
        "request",
        async_request if isinstance(client, AsyncSandboxClient) else request,
    )
    return calls


@pytest.mark.asyncio
async def test_concurrent_checkpoint_waits_share_batch(checkpoint_client, monkeypatch):
    calls = mock_checkpoint_batch(checkpoint_client, monkeypatch)
    results = await concurrent_checkpoint_waits(checkpoint_client, ["c1", "c2", "c1", "c3"])
    assert [result.id for result in results] == ["c1", "c2", "c1", "c3"]
    assert len(calls) == 1
    assert set(calls[0][2]["json"]["checkpoint_ids"]) == {"c1", "c2", "c3"}
    assert checkpoint_client._operation_leases._active == {}


@pytest.mark.asyncio
async def test_checkpoint_batch_lookup_error_is_isolated(checkpoint_client, monkeypatch):
    from prime_sandboxes import APIError

    calls = mock_checkpoint_batch(checkpoint_client, monkeypatch, missing="c2")
    results = await concurrent_checkpoint_waits(checkpoint_client, ["c1", "c2", "c3"])
    assert results[0].id == "c1" and results[2].id == "c3"
    assert isinstance(results[1], APIError)
    assert "c2: NOT_FOUND" in str(results[1])
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_checkpoint_batch_falls_back_once(checkpoint_client, monkeypatch):
    calls = mock_checkpoint_batch(checkpoint_client, monkeypatch, unsupported=True)
    results = await concurrent_checkpoint_waits(checkpoint_client, ["c1", "c2"])
    assert [result.id for result in results] == ["c1", "c2"]
    result = (
        await checkpoint_client.wait_for_checkpoint("c3")
        if isinstance(checkpoint_client, AsyncSandboxClient)
        else checkpoint_client.wait_for_checkpoint("c3")
    )
    assert result.id == "c3"
    assert [method for method, _, _ in calls].count("POST") == 1
    assert [method for method, _, _ in calls].count("GET") == 3


@pytest.mark.asyncio
async def test_checkpoint_batches_split_at_100(monkeypatch):
    async with AsyncSandboxClient(api_key="test-key") as client:
        calls = mock_checkpoint_batch(client, monkeypatch)
        ids = [f"c{index}" for index in range(101)]
        results = await concurrent_checkpoint_waits(client, ids)
        assert [result.id for result in results] == ids
        assert [len(kwargs["json"]["checkpoint_ids"]) for _, _, kwargs in calls] == [100, 1]


@pytest.mark.asyncio
@pytest.mark.parametrize("ids", [[], ["c"] * 2, [f"c{i}" for i in range(101)], [""], ["c" * 65]])
async def test_get_checkpoints_validates_ids(checkpoint_client, monkeypatch, ids):
    calls = mock_checkpoint_batch(checkpoint_client, monkeypatch)
    with pytest.raises(ValueError):
        if isinstance(checkpoint_client, AsyncSandboxClient):
            await checkpoint_client.get_checkpoints(ids)
        else:
            checkpoint_client.get_checkpoints(ids)
    assert calls == []


@pytest.mark.asyncio
async def test_checkpoint_batch_close_cancels_inflight_fetch(monkeypatch):
    import asyncio

    client = AsyncSandboxClient(api_key="test-key")
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def request(*args, **kwargs):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    monkeypatch.setattr(client.client, "request", request)
    waiter = asyncio.create_task(client.wait_for_checkpoint("c1"))
    await started.wait()
    await client.aclose()
    with pytest.raises(RuntimeError, match="closed"):
        await waiter
    assert cancelled.is_set()
    assert client._operation_leases._active == {}


@pytest.mark.asyncio
async def test_cancelling_one_checkpoint_waiter_keeps_shared_batch(monkeypatch):
    import asyncio

    async with AsyncSandboxClient(api_key="test-key") as client:
        started = asyncio.Event()
        finish = asyncio.Event()
        calls = []

        async def request(method, path, **kwargs):
            calls.append(kwargs["json"]["checkpoint_ids"])
            started.set()
            await finish.wait()
            return {"checkpoints": [checkpoint_response("DURABLE")], "errors": []}

        monkeypatch.setattr(client.client, "request", request)
        first = asyncio.create_task(client.wait_for_checkpoint("checkpoint-1"))
        second = asyncio.create_task(client.wait_for_checkpoint("checkpoint-1"))
        await started.wait()
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        finish.set()
        assert (await second).state == "DURABLE"
        assert calls == [["checkpoint-1"]]
        assert client._operation_leases._active == {}


def test_delete_checkpoints_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    client = SandboxClient(APIClient(api_key="test-key"))
    calls = []

    def request(method: str, path: str, **kwargs) -> dict:
        calls.append((method, path))
        return {} if "checkpoints/" in path else {"deleted": ["c1"], "errors": []}

    monkeypatch.setattr(client.client, "request", request)
    assert client.delete_checkpoint("c1") is None
    assert client.delete_sandbox_checkpoints("sbx-1").deleted == ["c1"]
    assert calls == [
        ("DELETE", "/sandbox/checkpoints/c1"),
        ("DELETE", "/sandbox/sbx-1/checkpoints"),
    ]


@pytest.mark.asyncio
async def test_delete_checkpoints_async(monkeypatch: pytest.MonkeyPatch) -> None:
    async with AsyncSandboxClient(api_key="test-key") as client:
        calls = []

        async def request(method: str, path: str, **kwargs) -> dict:
            calls.append((method, path))
            if "checkpoints/" in path:
                return {}
            return {
                "deleted": [],
                "errors": [{"checkpoint_id": "c2", "code": "CONFLICT", "message": "busy"}],
            }

        monkeypatch.setattr(client.client, "request", request)
        await client.delete_checkpoint("c1")
        result = await client.delete_sandbox_checkpoints("sbx-1")
    assert result.errors[0].code == "CONFLICT"
    assert calls == [
        ("DELETE", "/sandbox/checkpoints/c1"),
        ("DELETE", "/sandbox/sbx-1/checkpoints"),
    ]


def test_sync_client_returns_empty_dict_on_204() -> None:
    import httpx

    client = APIClient(api_key="test-key")
    client.client = httpx.Client(
        base_url=client.client.base_url,
        transport=httpx.MockTransport(lambda request: httpx.Response(204)),
    )
    assert client.request("DELETE", "/sandbox/checkpoints/c1") == {}


def test_pause_and_resume_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    client = SandboxClient(APIClient(api_key="test-key"))
    calls = []

    def request(method: str, path: str, **kwargs) -> dict:
        calls.append((method, path))
        return {**sandbox_response(), "checkpointId": "pause-1"}

    monkeypatch.setattr(client.client, "request", request)
    paused = client.pause("sandbox-1")
    client.resume("sandbox-1")

    assert paused.checkpoint_id == "pause-1"

    assert calls == [("POST", "/sandbox/sandbox-1/pause"), ("POST", "/sandbox/sandbox-1/resume")]


@pytest.mark.asyncio
async def test_async_pause_and_resume_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    async with AsyncSandboxClient(api_key="test-key") as client:
        calls = []

        async def request(method: str, path: str, **kwargs) -> dict:
            calls.append((method, path))
            return {**sandbox_response(), "checkpointId": "pause-1"}

        monkeypatch.setattr(client.client, "request", request)
        paused = await client.pause("sandbox-1")
        await client.resume("sandbox-1")

    assert paused.checkpoint_id == "pause-1"

    assert calls == [("POST", "/sandbox/sandbox-1/pause"), ("POST", "/sandbox/sandbox-1/resume")]


def test_update_timeout_request(monkeypatch: pytest.MonkeyPatch) -> None:
    client = SandboxClient(APIClient(api_key="test-key"))
    calls: list[tuple[str, str, dict]] = []

    def request(method: str, path: str, **kwargs) -> dict:
        calls.append((method, path, kwargs))
        return {**sandbox_response(), "timeout_minutes": 720}

    monkeypatch.setattr(client.client, "request", request)
    sandbox = client.update_timeout("sandbox-1", 720)

    assert sandbox.timeout_minutes == 720
    assert calls == [("PUT", "/sandbox/sandbox-1/timeout", {"json": {"timeout_minutes": 720}})]


@pytest.mark.asyncio
async def test_async_update_timeout_request(monkeypatch: pytest.MonkeyPatch) -> None:
    async with AsyncSandboxClient(api_key="test-key") as client:
        calls: list[tuple[str, str, dict]] = []

        async def request(method: str, path: str, **kwargs) -> dict:
            calls.append((method, path, kwargs))
            return {**sandbox_response(), "timeout_minutes": 720}

        monkeypatch.setattr(client.client, "request", request)
        sandbox = await client.update_timeout("sandbox-1", 720)

    assert sandbox.timeout_minutes == 720
    assert calls == [("PUT", "/sandbox/sandbox-1/timeout", {"json": {"timeout_minutes": 720}})]


def hold_response(held: bool = True) -> dict:
    return {
        "sandbox_id": "sandbox-1",
        "lease_id": "lease-1",
        "held": held,
        "expires_at": "2026-12-18T12:01:00Z" if held else None,
        "held_total_ms": 1500,
        "cap_ms": 240000,
    }


def test_hold_release_and_get_hold_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    client = SandboxClient(APIClient(api_key="test-key"))
    calls: list[tuple[str, str, dict]] = []

    def request(method: str, path: str, **kwargs) -> dict:
        calls.append((method, path, kwargs))
        return hold_response(held=path.endswith("/hold"))

    monkeypatch.setattr(client.client, "request", request)
    hold = client.hold("sandbox-1", ttl_seconds=30, lease_id="lease-1")
    released = client.release("sandbox-1", "lease-1")
    status = client.get_hold("sandbox-1")

    assert hold.held and hold.expires_at == datetime(2026, 12, 18, 12, 1, tzinfo=timezone.utc)
    assert not released.held and released.expires_at is None
    assert status.cap_ms == 240000
    assert calls == [
        (
            "POST",
            "/sandbox/sandbox-1/hold",
            {"json": {"ttl_seconds": 30, "lease_id": "lease-1"}, "idempotent_post": True},
        ),
        (
            "POST",
            "/sandbox/sandbox-1/release",
            {"json": {"lease_id": "lease-1"}, "idempotent_post": True},
        ),
        ("GET", "/sandbox/sandbox-1/hold", {}),
    ]


def test_hold_without_lease_id_sends_a_new_one(monkeypatch: pytest.MonkeyPatch) -> None:
    client = SandboxClient(APIClient(api_key="test-key"))
    bodies: list[dict] = []

    def request(method: str, path: str, **kwargs) -> dict:
        bodies.append(kwargs["json"])
        return hold_response()

    monkeypatch.setattr(client.client, "request", request)
    client.hold("sandbox-1")
    client.hold("sandbox-1")

    assert [body["ttl_seconds"] for body in bodies] == [60, 60]
    assert bodies[0]["lease_id"] != bodies[1]["lease_id"]


@pytest.mark.asyncio
async def test_async_hold_release_and_get_hold_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with AsyncSandboxClient(api_key="test-key") as client:
        calls: list[tuple[str, str, dict]] = []

        async def request(method: str, path: str, **kwargs) -> dict:
            calls.append((method, path, kwargs))
            return hold_response(held=path.endswith("/hold"))

        monkeypatch.setattr(client.client, "request", request)
        hold = await client.hold("sandbox-1", lease_id="lease-1")
        released = await client.release("sandbox-1", "lease-1")
        status = await client.get_hold("sandbox-1")

    assert hold.held and not released.held and status.held_total_ms == 1500
    assert calls == [
        (
            "POST",
            "/sandbox/sandbox-1/hold",
            {"json": {"ttl_seconds": 60, "lease_id": "lease-1"}, "idempotent_post": True},
        ),
        (
            "POST",
            "/sandbox/sandbox-1/release",
            {"json": {"lease_id": "lease-1"}, "idempotent_post": True},
        ),
        ("GET", "/sandbox/sandbox-1/hold", {}),
    ]


def test_pause_with_auto_resume_options(monkeypatch: pytest.MonkeyPatch) -> None:
    client = SandboxClient(APIClient(api_key="test-key"))
    calls: list[tuple[str, str, dict]] = []
    wake = datetime(2026, 12, 10, 15, 30, 0, tzinfo=timezone.utc)

    def request(method: str, path: str, **kwargs) -> dict:
        calls.append((method, path, kwargs))
        return {
            **sandbox_response(),
            "checkpointId": "pause-1",
            "resumeAt": "2026-12-10T15:30:00Z",
        }

    monkeypatch.setattr(client.client, "request", request)
    p1 = client.pause("sandbox-1", resume_after_seconds=600)
    p2 = client.pause("sandbox-1", resume_at=wake)

    assert p1.resume_at == wake
    assert p2.resume_at == wake
    assert calls[0] == (
        "POST",
        "/sandbox/sandbox-1/pause",
        {"json": {"resume_after_seconds": 600}, "idempotent_post": True},
    )
    assert calls[1] == (
        "POST",
        "/sandbox/sandbox-1/pause",
        {"json": {"resume_at": "2026-12-10T15:30:00Z"}, "idempotent_post": True},
    )

    client.pause("sandbox-1", wake_on_request=True)
    client.pause("sandbox-1", resume_after_seconds=600, wake_on_request=True)
    assert calls[2][2]["json"] == {"wake_on_request": True}
    assert calls[3][2]["json"] == {"resume_after_seconds": 600, "wake_on_request": True}

    with pytest.raises(ValueError, match="at most one"):
        client.pause("sandbox-1", resume_at=wake, resume_after_seconds=60)
    with pytest.raises(ValueError, match="timezone-aware"):
        client.pause("sandbox-1", resume_at=datetime(2026, 12, 10, 15, 30, 0))
    with pytest.raises(ValueError, match="between 1"):
        client.pause("sandbox-1", resume_after_seconds=0)
    with pytest.raises(ValueError, match="between 1"):
        client.pause("sandbox-1", resume_after_seconds=True)


@pytest.mark.asyncio
async def test_async_pause_with_auto_resume_options(monkeypatch: pytest.MonkeyPatch) -> None:
    wake = datetime(2026, 12, 10, 15, 30, 0, tzinfo=timezone.utc)
    async with AsyncSandboxClient(api_key="test-key") as client:
        calls: list[tuple[str, str, dict]] = []

        async def request(method: str, path: str, **kwargs) -> dict:
            calls.append((method, path, kwargs))
            return {
                **sandbox_response(),
                "checkpointId": "pause-1",
                "resumeAt": "2026-12-10T15:30:00Z",
            }

        monkeypatch.setattr(client.client, "request", request)
        paused = await client.pause("sandbox-1", resume_after_seconds=300)
        paused_at = await client.pause("sandbox-1", resume_at=wake)
        await client.pause("sandbox-1", resume_at=wake, wake_on_request=True)

    assert paused.resume_at == wake
    assert paused_at.resume_at == wake
    assert calls[0][2]["json"] == {"resume_after_seconds": 300}
    assert calls[1][2]["json"] == {"resume_at": "2026-12-10T15:30:00Z"}
    assert calls[2][2]["json"] == {"resume_at": "2026-12-10T15:30:00Z", "wake_on_request": True}


def fork_source_response() -> dict:
    return {
        **sandbox_response(),
        "id": "sandbox-1",
        "name": "box",
        "status": "RUNNING",
        "team_id": "team-1",
        "labels": ["a"],
        "timeout_minutes": 90,
        "gpu_count": 0,
        "gpu_type": None,
        "cpu_cores": 2.0,
        "memory_gb": 4.0,
    }


def paused_response() -> dict:
    return {**fork_source_response(), "checkpointId": "pause-1"}


async def fork(client, **kwargs):
    if isinstance(client, AsyncSandboxClient):
        return await client.fork("sandbox-1", **kwargs)
    return client.fork("sandbox-1", **kwargs)


def mock_disk_fork(client, monkeypatch, calls, payloads, wait_error=None):
    source = Sandbox.model_validate(fork_source_response())
    checkpoint = SandboxCheckpoint.model_validate(checkpoint_response("DURABLE"))
    is_async = isinstance(client, AsyncSandboxClient)

    def get(sandbox_id):
        calls.append(("get", sandbox_id))
        return source

    def checkpoint_request(sandbox_id):
        calls.append(("checkpoint", sandbox_id))
        return checkpoint

    def wait(checkpoint_id, timeout_seconds=300):
        calls.append(("wait", checkpoint_id, timeout_seconds))
        if wait_error is not None:
            raise wait_error
        return checkpoint

    def request(method, path, **kwargs):
        calls.append((method, path))
        payloads.append(kwargs["json"])
        return sandbox_response()

    async def async_get(sandbox_id):
        return get(sandbox_id)

    async def async_checkpoint_request(sandbox_id):
        return checkpoint_request(sandbox_id)

    async def async_wait(checkpoint_id, timeout_seconds=300):
        return wait(checkpoint_id, timeout_seconds)

    async def async_request(method, path, **kwargs):
        return request(method, path, **kwargs)

    monkeypatch.setattr(client, "get", async_get if is_async else get)
    monkeypatch.setattr(
        client, "checkpoint", async_checkpoint_request if is_async else checkpoint_request
    )
    monkeypatch.setattr(client, "wait_for_checkpoint", async_wait if is_async else wait)
    monkeypatch.setattr(client.client, "request", async_request if is_async else request)


# A platform that predates POST /sandbox/{id}/snapshot answers FastAPI's bare 404.
SNAPSHOT_ROUTE_MISSING = APIError("HTTP 404: Not Found")


def mock_fork_http(
    client,
    monkeypatch,
    calls,
    payloads,
    create_error=None,
    resume_error=None,
    pause_error=None,
    snapshot_error=None,
):
    def handle(method, path, **kwargs):
        calls.append((method, path))
        if path.endswith("/snapshot"):
            if snapshot_error is not None:
                raise snapshot_error
            return {**checkpoint_response("PENDING"), "id": "snap-1"}
        if path.endswith("/pause"):
            if pause_error is not None:
                raise pause_error
            return paused_response()
        if path.endswith("/resume"):
            if resume_error is not None:
                raise resume_error
            return {**sandbox_response(), "status": "RUNNING"}
        payloads.append(kwargs["json"])
        if create_error is not None:
            raise create_error
        return sandbox_response()

    async def async_handle(method, path, **kwargs):
        return handle(method, path, **kwargs)

    monkeypatch.setattr(
        client.client,
        "request",
        async_handle if isinstance(client, AsyncSandboxClient) else handle,
    )


def mock_fork_polls(client, monkeypatch, calls, checkpoint_states, statuses, error=None):
    checkpoint_states = iter(checkpoint_states)
    statuses = iter(statuses)

    def checkpoint_get(checkpoint_id):
        calls.append(("checkpoint", checkpoint_id))
        return SandboxCheckpoint.model_validate(
            {
                **checkpoint_response(next(checkpoint_states)),
                "id": checkpoint_id,
                "error": error,
            }
        )

    def status_get(sandbox_id):
        calls.append(("status", sandbox_id))
        return SandboxStatusSnapshot(sandbox_id=sandbox_id, status=next(statuses))

    async def async_checkpoint_get(checkpoint_id):
        return checkpoint_get(checkpoint_id)

    async def async_status_get(sandbox_id):
        return status_get(sandbox_id)

    is_async = isinstance(client, AsyncSandboxClient)
    monkeypatch.setattr(
        client._checkpoint_batcher,
        "get",
        async_checkpoint_get if is_async else checkpoint_get,
    )
    monkeypatch.setattr(
        client._sandbox_status_batcher,
        "get",
        async_status_get if is_async else status_get,
    )


RESUME_409 = "HTTP 409: Sandbox must be PAUSED to resume (current status: RUNNING)"


@pytest.mark.asyncio
async def test_fork_defaults_to_a_disk_checkpoint_and_restore(checkpoint_client, monkeypatch):
    calls = []
    payloads = []
    mock_disk_fork(checkpoint_client, monkeypatch, calls, payloads)

    forked = await fork(checkpoint_client)

    assert forked.id == "restored-1"
    assert calls == [
        ("get", "sandbox-1"),
        ("checkpoint", "sandbox-1"),
        ("wait", "checkpoint-1", 300),
        ("POST", "/sandbox"),
    ]
    payload = payloads[0]
    assert payload["checkpoint_id"] == "checkpoint-1"
    assert "restore_memory" not in payload
    assert payload["name"] == "box-fork"
    assert payload["team_id"] == "team-1"
    assert "region" not in payload
    assert payload["cpu_cores"] == 2.0
    assert payload["memory_gb"] == 4.0
    assert payload["gpu_count"] == 0
    assert payload["timeout_minutes"] == 90
    assert payload["labels"] == ["a"]


@pytest.mark.asyncio
async def test_fork_disk_path_applies_its_overrides(checkpoint_client, monkeypatch):
    calls = []
    payloads = []
    mock_disk_fork(checkpoint_client, monkeypatch, calls, payloads)

    await fork(
        checkpoint_client,
        name="copy",
        cpu_cores=8,
        memory_gb=16,
        timeout_minutes=30,
        timeout_seconds=45,
        labels=["b"],
    )

    assert calls[-2:] == [("wait", "checkpoint-1", 45), ("POST", "/sandbox")]
    payload = payloads[0]
    assert payload["name"] == "copy"
    assert payload["cpu_cores"] == 8
    assert payload["memory_gb"] == 16
    assert payload["timeout_minutes"] == 30
    assert payload["labels"] == ["b"]
    assert "advanced_configs" not in payload


@pytest.mark.asyncio
async def test_fork_applies_advanced_monitoring_override(checkpoint_client, monkeypatch):
    calls = []
    payloads = []
    mock_disk_fork(checkpoint_client, monkeypatch, calls, payloads)

    await fork(checkpoint_client, advanced_monitoring=False)

    assert payloads[0]["advanced_configs"] == {"advanced_monitoring": False}

    calls.clear()
    payloads.clear()
    mock_disk_fork(checkpoint_client, monkeypatch, calls, payloads)

    await fork(checkpoint_client, advanced_monitoring=True)

    assert payloads[0]["advanced_configs"] == {"advanced_monitoring": True}


@pytest.mark.asyncio
async def test_fork_disk_path_propagates_a_failed_checkpoint(checkpoint_client, monkeypatch):
    calls = []
    payloads = []
    failure = RuntimeError("Checkpoint checkpoint-1 cannot become durable (state=FAILED)")
    mock_disk_fork(checkpoint_client, monkeypatch, calls, payloads, wait_error=failure)

    with pytest.raises(RuntimeError, match="cannot become durable"):
        await fork(checkpoint_client)

    assert calls == [
        ("get", "sandbox-1"),
        ("checkpoint", "sandbox-1"),
        ("wait", "checkpoint-1", 300),
    ]
    assert payloads == []


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan")])
async def test_fork_validates_the_timeout_before_any_request(
    checkpoint_client, monkeypatch, timeout
):
    calls = []
    payloads = []
    mock_disk_fork(checkpoint_client, monkeypatch, calls, payloads)

    with pytest.raises(ValueError, match="timeout_seconds"):
        await fork(checkpoint_client, timeout_seconds=timeout)

    assert calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", [{"cpu_cores": 2}, {"memory_gb": 4}])
async def test_fork_with_memory_rejects_shape_overrides_before_pausing(
    checkpoint_client, monkeypatch, shape
):
    calls = []
    payloads = []
    mock_fork_http(checkpoint_client, monkeypatch, calls, payloads)

    with pytest.raises(ValueError, match="with_memory=True"):
        await fork(checkpoint_client, with_memory=True, **shape)

    assert calls == []


@pytest.mark.asyncio
async def test_fork_with_memory_pauses_creates_with_memory_and_resumes(
    checkpoint_client, monkeypatch
):
    calls = []
    payloads = []
    mock_fork_http(checkpoint_client, monkeypatch, calls, payloads)
    mock_fork_polls(checkpoint_client, monkeypatch, calls, ["FROZEN"], ["PAUSED"])

    forked = await fork(checkpoint_client, with_memory=True)

    assert forked.id == "restored-1"
    assert calls == [
        ("POST", "/sandbox/sandbox-1/pause"),
        ("checkpoint", "pause-1"),
        ("status", "sandbox-1"),
        ("POST", "/sandbox"),
        ("POST", "/sandbox/sandbox-1/resume"),
    ]
    payload = payloads[0]
    assert payload["checkpoint_id"] == "pause-1"
    assert payload["restore_memory"] is True
    assert payload["name"] == "box-fork"
    assert payload["team_id"] == "team-1"
    assert payload["labels"] == ["a"]
    assert payload["timeout_minutes"] == 90
    # The paused sandbox's shape cannot be overridden.
    for field in ("cpu_cores", "memory_gb", "gpu_count", "gpu_type"):
        assert field not in payload
    for field in ("start_command", "environment_vars", "secrets", "volumes"):
        assert field not in payload


@pytest.mark.asyncio
async def test_fork_with_memory_waits_for_the_pause_and_resumes_after_a_failed_create(
    checkpoint_client, checkpoint_clock, monkeypatch
):
    calls = []
    payloads = []
    failure = APIError("HTTP 500: create failed")
    mock_fork_http(checkpoint_client, monkeypatch, calls, payloads, create_error=failure)
    # A frozen checkpoint alone is not enough: the source must be PAUSED.
    mock_fork_polls(
        checkpoint_client,
        monkeypatch,
        calls,
        ["PENDING", "FROZEN", "FROZEN"],
        ["RUNNING", "PAUSED"],
    )

    with pytest.raises(APIError, match="create failed") as raised:
        await fork(checkpoint_client, with_memory=True)

    assert "cleanup resume" not in str(raised.value)
    assert calls == [
        ("POST", "/sandbox/sandbox-1/pause"),
        ("checkpoint", "pause-1"),
        ("checkpoint", "pause-1"),
        ("status", "sandbox-1"),
        ("checkpoint", "pause-1"),
        ("status", "sandbox-1"),
        ("POST", "/sandbox"),
        ("POST", "/sandbox/sandbox-1/resume"),
    ]


@pytest.mark.asyncio
async def test_fork_with_memory_reports_a_failed_cleanup_resume_on_the_pause_error(
    checkpoint_client, monkeypatch
):
    calls = []
    payloads = []
    mock_fork_http(
        checkpoint_client, monkeypatch, calls, payloads, resume_error=APIError(RESUME_409)
    )
    mock_fork_polls(
        checkpoint_client,
        monkeypatch,
        calls,
        ["FAILED"],
        [],
        error="sandboxes with volumes cannot be paused",
    )

    with pytest.raises(
        RuntimeError, match="cannot be restored.*volumes cannot be paused"
    ) as raised:
        await fork(checkpoint_client, with_memory=True)

    message = str(raised.value)
    assert "the cleanup resume of sandbox sandbox-1 failed" in message
    assert "Sandbox must be PAUSED" in message
    assert "prime sandbox resume sandbox-1" in message
    assert calls == [
        ("POST", "/sandbox/sandbox-1/pause"),
        ("checkpoint", "pause-1"),
        ("POST", "/sandbox/sandbox-1/resume"),
    ]
    assert payloads == []


def _assert_lost_pause_error(error: Exception, calls, payloads) -> None:
    message = str(error)
    assert "may have been accepted" in message
    assert "sandbox sandbox-1" in message
    assert "prime sandbox resume sandbox-1" in message
    assert calls == [("POST", "/sandbox/sandbox-1/pause")]
    assert payloads == []


def test_fork_with_memory_keeps_a_lost_pause_response_and_names_the_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = SandboxClient(APIClient(api_key="test-key"))
    calls = []
    payloads = []
    failure = APITimeoutError("Request timed out: pause")
    mock_fork_http(client, monkeypatch, calls, payloads, pause_error=failure)
    try:
        with pytest.raises(APITimeoutError) as raised:
            client.fork("sandbox-1", with_memory=True)
    finally:
        client.client.client.close()

    assert raised.value is failure
    _assert_lost_pause_error(raised.value, calls, payloads)


@pytest.mark.asyncio
async def test_fork_with_memory_keeps_a_lost_pause_response_and_names_the_source_async(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with AsyncSandboxClient(api_key="test-key") as client:
        calls = []
        payloads = []
        failure = APITimeoutError("Request timed out: pause")
        mock_fork_http(client, monkeypatch, calls, payloads, pause_error=failure)

        with pytest.raises(APITimeoutError) as raised:
            await client.fork("sandbox-1", with_memory=True)

    assert raised.value is failure
    _assert_lost_pause_error(raised.value, calls, payloads)


@pytest.mark.asyncio
async def test_fork_with_memory_timeout_keeps_the_timeout_and_names_the_source(
    checkpoint_client, checkpoint_clock, monkeypatch
):
    calls = []
    payloads = []
    mock_fork_http(
        checkpoint_client, monkeypatch, calls, payloads, resume_error=APIError(RESUME_409)
    )
    mock_fork_polls(checkpoint_client, monkeypatch, calls, ["PENDING", "PENDING"], [])

    with pytest.raises(TimeoutError, match="may still complete") as raised:
        await fork(checkpoint_client, with_memory=True, timeout_seconds=2)

    message = str(raised.value)
    assert "Sandbox sandbox-1 did not finish pausing within 2s" in message
    assert "cleanup resume of sandbox sandbox-1 failed" in message
    assert "prime sandbox resume sandbox-1" in message
    assert calls == [
        ("POST", "/sandbox/sandbox-1/pause"),
        ("checkpoint", "pause-1"),
        ("checkpoint", "pause-1"),
        ("POST", "/sandbox/sandbox-1/resume"),
    ]


@pytest.mark.asyncio
async def test_fork_with_memory_keeps_a_poll_error_and_names_the_source(
    checkpoint_client, monkeypatch
):
    calls = []
    payloads = []
    mock_fork_http(
        checkpoint_client, monkeypatch, calls, payloads, resume_error=APIError(RESUME_409)
    )
    failure = APIError("HTTP 500: status lookup failed")
    is_async = isinstance(checkpoint_client, AsyncSandboxClient)

    def checkpoint_get(checkpoint_id):
        calls.append(("checkpoint", checkpoint_id))
        raise failure

    async def async_checkpoint_get(checkpoint_id):
        return checkpoint_get(checkpoint_id)

    monkeypatch.setattr(
        checkpoint_client._checkpoint_batcher,
        "get",
        async_checkpoint_get if is_async else checkpoint_get,
    )

    with pytest.raises(APIError, match="status lookup failed") as raised:
        await fork(checkpoint_client, with_memory=True)

    assert raised.value is failure
    assert "cleanup resume of sandbox sandbox-1 failed" in str(raised.value)


def test_fork_with_memory_propagates_a_keyboard_interrupt_after_a_failed_cleanup_resume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = SandboxClient(APIClient(api_key="test-key"))
    calls = []
    payloads = []
    mock_fork_http(client, monkeypatch, calls, payloads, resume_error=APIError(RESUME_409))

    def checkpoint_get(checkpoint_id):
        raise KeyboardInterrupt

    monkeypatch.setattr(client._checkpoint_batcher, "get", checkpoint_get)
    try:
        with pytest.raises(KeyboardInterrupt):
            client.fork("sandbox-1", with_memory=True)
    finally:
        client.client.client.close()

    assert calls == [
        ("POST", "/sandbox/sandbox-1/pause"),
        ("POST", "/sandbox/sandbox-1/resume"),
    ]


@pytest.mark.asyncio
async def test_fork_with_memory_propagates_cancellation_after_a_failed_cleanup_resume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    async with AsyncSandboxClient(api_key="test-key") as client:
        calls = []
        payloads = []
        mock_fork_http(client, monkeypatch, calls, payloads, resume_error=APIError(RESUME_409))
        polling = asyncio.Event()

        async def checkpoint_get(checkpoint_id):
            polling.set()
            await asyncio.sleep(3600)

        monkeypatch.setattr(client._checkpoint_batcher, "get", checkpoint_get)
        task = asyncio.create_task(client.fork("sandbox-1", with_memory=True))
        await polling.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert task.cancelled()

    assert calls == [
        ("POST", "/sandbox/sandbox-1/pause"),
        ("POST", "/sandbox/sandbox-1/resume"),
    ]


async def checkpoint_call(client, sandbox_id="sandbox-1", **kwargs):
    if isinstance(client, AsyncSandboxClient):
        return await client.checkpoint(sandbox_id, **kwargs)
    return client.checkpoint(sandbox_id, **kwargs)


async def snapshot_call(client, sandbox_id="sandbox-1", **kwargs):
    if isinstance(client, AsyncSandboxClient):
        return await client.snapshot(sandbox_id, **kwargs)
    return client.snapshot(sandbox_id, **kwargs)


@pytest.mark.asyncio
async def test_checkpoint_defaults_to_a_disk_checkpoint(checkpoint_client, monkeypatch):
    calls = []
    responses = iter([checkpoint_response("PENDING"), checkpoint_response("PENDING")])

    def request(method, path, **kwargs):
        calls.append((method, path, kwargs.get("json")))
        return next(responses)

    async def async_request(method, path, **kwargs):
        return request(method, path, **kwargs)

    monkeypatch.setattr(
        checkpoint_client.client,
        "request",
        async_request if isinstance(checkpoint_client, AsyncSandboxClient) else request,
    )

    first = await checkpoint_call(checkpoint_client)
    second = await checkpoint_call(checkpoint_client, ttl_seconds=3600)

    assert first.state == "PENDING"
    assert second.state == "PENDING"
    assert calls == [
        ("POST", "/sandbox/sandbox-1/checkpoints", None),
        ("POST", "/sandbox/sandbox-1/checkpoints", {"ttl_seconds": 3600}),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["FROZEN", "DURABLE"])
async def test_snapshot_waits_for_the_platform_snapshot_without_pausing(
    checkpoint_client, monkeypatch, state
):
    calls = []
    payloads = []
    mock_fork_http(checkpoint_client, monkeypatch, calls, payloads)
    mock_fork_polls(checkpoint_client, monkeypatch, calls, ["PENDING", state], [])

    result = await snapshot_call(checkpoint_client)

    assert result.id == "snap-1"
    assert result.state == state
    assert calls == [
        ("POST", "/sandbox/sandbox-1/snapshot"),
        ("checkpoint", "snap-1"),
        ("checkpoint", "snap-1"),
    ]
    assert payloads == []


@pytest.mark.asyncio
async def test_snapshot_reports_a_failed_platform_snapshot(checkpoint_client, monkeypatch):
    calls = []
    payloads = []
    mock_fork_http(checkpoint_client, monkeypatch, calls, payloads)
    mock_fork_polls(
        checkpoint_client, monkeypatch, calls, ["FAILED"], [], error="sandboxes with volumes"
    )

    with pytest.raises(RuntimeError, match="snap-1 cannot be restored") as raised:
        await snapshot_call(checkpoint_client)

    assert "sandboxes with volumes" in str(raised.value)
    assert ("POST", "/sandbox/sandbox-1/pause") not in calls


@pytest.mark.asyncio
async def test_snapshot_does_not_fall_back_on_other_errors(checkpoint_client, monkeypatch):
    calls = []
    payloads = []
    mock_fork_http(
        checkpoint_client,
        monkeypatch,
        calls,
        payloads,
        snapshot_error=APIError("HTTP 404: Sandbox not found"),
    )

    with pytest.raises(APIError, match="Sandbox not found"):
        await snapshot_call(checkpoint_client)

    assert calls == [("POST", "/sandbox/sandbox-1/snapshot")]


@pytest.mark.asyncio
async def test_snapshot_timeout_says_the_sandbox_keeps_running(
    checkpoint_client, checkpoint_clock, monkeypatch
):
    calls = []
    payloads = []
    mock_fork_http(checkpoint_client, monkeypatch, calls, payloads)
    mock_fork_polls(checkpoint_client, monkeypatch, calls, ["PENDING", "PENDING"], [])

    with pytest.raises(TimeoutError, match="snap-1 was not captured") as raised:
        await snapshot_call(checkpoint_client, timeout_seconds=2)

    assert "keeps running" in str(raised.value)
    assert ("POST", "/sandbox/sandbox-1/resume") not in calls


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["FROZEN", "DURABLE"])
async def test_snapshot_without_the_endpoint_pauses_waits_and_resumes_the_source(
    checkpoint_client, monkeypatch, state
):
    calls = []
    payloads = []
    mock_fork_http(
        checkpoint_client, monkeypatch, calls, payloads, snapshot_error=SNAPSHOT_ROUTE_MISSING
    )
    mock_fork_polls(checkpoint_client, monkeypatch, calls, [state], ["PAUSED"])

    result = await snapshot_call(checkpoint_client)

    assert result.id == "pause-1"
    assert result.state == state
    assert calls == [
        ("POST", "/sandbox/sandbox-1/snapshot"),
        ("POST", "/sandbox/sandbox-1/pause"),
        ("checkpoint", "pause-1"),
        ("status", "sandbox-1"),
        ("POST", "/sandbox/sandbox-1/resume"),
    ]
    assert payloads == []


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout_seconds", [0, float("inf")])
async def test_snapshot_rejects_an_invalid_timeout_before_any_request(
    checkpoint_client, monkeypatch, timeout_seconds
):
    calls = []
    payloads = []
    mock_fork_http(checkpoint_client, monkeypatch, calls, payloads)

    with pytest.raises(ValueError, match="timeout_seconds"):
        await snapshot_call(checkpoint_client, timeout_seconds=timeout_seconds)

    assert calls == []


@pytest.mark.asyncio
async def test_snapshot_names_the_captured_checkpoint_when_resume_fails(
    checkpoint_client, monkeypatch
):
    calls = []
    payloads = []
    mock_fork_http(
        checkpoint_client,
        monkeypatch,
        calls,
        payloads,
        resume_error=APIError(RESUME_409),
        snapshot_error=SNAPSHOT_ROUTE_MISSING,
    )
    mock_fork_polls(checkpoint_client, monkeypatch, calls, ["FROZEN"], ["PAUSED"])

    with pytest.raises(APIError, match="snapshot checkpoint pause-1 was captured") as raised:
        await snapshot_call(checkpoint_client)

    message = str(raised.value)
    assert "sandbox sandbox-1 did not resume" in message
    assert "prime sandbox resume sandbox-1" in message
    assert calls == [
        ("POST", "/sandbox/sandbox-1/snapshot"),
        ("POST", "/sandbox/sandbox-1/pause"),
        ("checkpoint", "pause-1"),
        ("status", "sandbox-1"),
        ("POST", "/sandbox/sandbox-1/resume"),
    ]
    assert payloads == []


@pytest.mark.asyncio
async def test_snapshot_timeout_names_the_checkpoint(
    checkpoint_client, checkpoint_clock, monkeypatch
):
    calls = []
    payloads = []
    mock_fork_http(
        checkpoint_client, monkeypatch, calls, payloads, snapshot_error=SNAPSHOT_ROUTE_MISSING
    )
    mock_fork_polls(checkpoint_client, monkeypatch, calls, ["PENDING", "PENDING"], [])

    with pytest.raises(TimeoutError, match="may still complete") as raised:
        await snapshot_call(checkpoint_client, timeout_seconds=2)

    assert "checkpoint pause-1" in str(raised.value)
    assert calls == [
        ("POST", "/sandbox/sandbox-1/snapshot"),
        ("POST", "/sandbox/sandbox-1/pause"),
        ("checkpoint", "pause-1"),
        ("checkpoint", "pause-1"),
        ("POST", "/sandbox/sandbox-1/resume"),
    ]


@pytest.mark.asyncio
async def test_fork_with_memory_names_the_created_fork_when_the_source_does_not_resume(
    checkpoint_client, monkeypatch
):
    calls = []
    payloads = []
    mock_fork_http(
        checkpoint_client, monkeypatch, calls, payloads, resume_error=APIError(RESUME_409)
    )
    mock_fork_polls(checkpoint_client, monkeypatch, calls, ["FROZEN"], ["PAUSED"])

    with pytest.raises(APIError, match="the fork restored-1 was created") as raised:
        await fork(checkpoint_client, with_memory=True)

    message = str(raised.value)
    assert "sandbox sandbox-1 did not resume" in message
    assert "prime sandbox resume sandbox-1" in message
    assert "delete the fork with delete()" in message


def test_account_wide_list_and_delete_follow_cursors(monkeypatch: pytest.MonkeyPatch) -> None:
    client = SandboxClient(APIClient(api_key="test-key"))
    calls = []
    pages = {
        ("GET", None): {"checkpoints": [checkpoint_response("DURABLE")], "next_cursor": "c1"},
        ("GET", "c1"): {"checkpoints": [checkpoint_response("FAILED")], "next_cursor": None},
        ("DELETE", None): {"deleted": ["a"], "errors": [], "next_cursor": "c1"},
        ("DELETE", "c1"): {
            "deleted": ["b"],
            "errors": [{"checkpoint_id": "tip", "code": "CONFLICT", "message": "active"}],
            "next_cursor": None,
        },
    }

    def request(method: str, path: str, params: dict) -> dict:
        calls.append((method, path, dict(params)))
        return pages[(method, params.get("cursor"))]

    monkeypatch.setattr(client.client, "request", request)
    before = datetime(2026, 1, 1, tzinfo=timezone.utc)
    listed = client.list_all_checkpoints(
        team_id="team-1", states=["DURABLE"], created_before=before
    )
    result = client.delete_all_checkpoints(team_id="team-1")

    assert [c.state for c in listed] == ["DURABLE", "FAILED"]
    assert calls[0] == (
        "GET",
        "/sandbox/checkpoints",
        {"team_id": "team-1", "state": ["DURABLE"], "created_before": before.isoformat()},
    )
    assert calls[1][2]["cursor"] == "c1"
    assert result.deleted == ["a", "b"]
    assert [e.checkpoint_id for e in result.errors] == ["tip"]


def test_list_all_checkpoints_limit_stops_paging(monkeypatch: pytest.MonkeyPatch) -> None:
    client = SandboxClient(APIClient(api_key="test-key"))
    calls = []

    def request(method: str, path: str, params: dict) -> dict:
        calls.append(dict(params))
        return {"checkpoints": [checkpoint_response("DURABLE")] * 2, "next_cursor": "more"}

    monkeypatch.setattr(client.client, "request", request)
    listed = client.list_all_checkpoints(team_id="t", limit=3)
    assert len(listed) == 3
    assert len(calls) == 2
    assert calls[0]["limit"] == 3


def test_account_wide_calls_default_to_configured_team(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PRIME_TEAM_ID", "configured-team")
    client = SandboxClient(APIClient(api_key="test-key"))
    calls = []

    def request(method: str, path: str, params: dict) -> dict:
        calls.append((method, dict(params)))
        if method == "GET":
            return {"checkpoints": [], "next_cursor": None}
        return {"deleted": [], "errors": [], "next_cursor": None}

    monkeypatch.setattr(client.client, "request", request)
    client.list_all_checkpoints()
    client.delete_all_checkpoints()
    client.delete_all_checkpoints(team_id="explicit-team")
    assert [p.get("team_id") for _, p in calls] == [
        "configured-team",
        "configured-team",
        "explicit-team",
    ]


def test_explicit_zero_ttl_is_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    client = SandboxClient(APIClient(api_key="test-key"))
    sent = []

    def request(method: str, path: str, json: dict | None = None) -> dict:
        sent.append(json)
        return checkpoint_response()

    monkeypatch.setattr(client.client, "request", request)
    client.checkpoint("sandbox-1", ttl_seconds=0)
    assert sent == [{"ttl_seconds": 0}]


def test_account_wide_filters_and_all_users(monkeypatch: pytest.MonkeyPatch) -> None:
    client = SandboxClient(APIClient(api_key="test-key"))
    calls = []

    def request(method: str, path: str, params: dict) -> dict:
        calls.append((method, dict(params)))
        if method == "GET":
            return {"checkpoints": [], "next_cursor": None}
        return {"deleted": [], "errors": [], "next_cursor": None}

    monkeypatch.setattr(client.client, "request", request)
    client.list_all_checkpoints(team_id="team-1", user_id="u-2", labels=["run-1", "eval"])
    client.delete_all_checkpoints(team_id="team-1", labels=["run-1"])
    client.delete_all_checkpoints(team_id="team-1", all_users=True)

    assert calls == [
        ("GET", {"team_id": "team-1", "user_id": "u-2", "labels": ["run-1", "eval"]}),
        # Without user_id/all_users the platform deletes only the caller's own.
        ("DELETE", {"team_id": "team-1", "labels": ["run-1"]}),
        ("DELETE", {"team_id": "team-1", "all_users": "true"}),
    ]
