"""Tests for microVM guest clock synchronization (`set_clock`)."""

from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest

from prime_sandboxes import (
    AsyncSandboxClient,
    CommandResponse,
    SandboxClient,
    SandboxClockResponse,
    SandboxError,
)
from prime_sandboxes.core.client import APIClient
from prime_sandboxes.sandbox import _build_set_clock_command, _normalize_clock_epoch


def test_normalize_clock_epoch_accepts_numeric_and_datetime() -> None:
    assert _normalize_clock_epoch(1_700_000_000) == 1_700_000_000.0
    assert _normalize_clock_epoch(1_700_000_000.25) == pytest.approx(1_700_000_000.25)

    naive = datetime(2026, 6, 1, 12, 0, 0)
    aware = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    assert _normalize_clock_epoch(naive) == _normalize_clock_epoch(aware)

    with pytest.raises(ValueError):
        _normalize_clock_epoch(-1.0)
    with pytest.raises(ValueError):
        _normalize_clock_epoch(float("nan"))
    with pytest.raises(ValueError):
        _normalize_clock_epoch(float("inf"))
    with pytest.raises(ValueError):
        _normalize_clock_epoch(True)


def test_build_set_clock_command_has_python_and_date_fallback() -> None:
    cmd = _build_set_clock_command(1_800_000_000.5)
    assert "time.clock_settime(time.CLOCK_REALTIME, 1800000000.500000)" in cmd
    assert "date -u -s '@1800000000.500000'" in cmd
    assert "date -u -s '@1800000000'" in cmd


def test_sync_client_set_clock_success_and_error() -> None:
    client = SandboxClient(APIClient(api_key="test-key"))
    client.execute_command = MagicMock(  # type: ignore[method-assign]
        return_value=CommandResponse(stdout="1800000000.500123\n", stderr="", exit_code=0)
    )

    resp = client.set_clock("sbx-1", 1_800_000_000.5, timeout=10)
    assert isinstance(resp, SandboxClockResponse)
    assert resp.sandbox_id == "sbx-1"
    assert resp.epoch_seconds == pytest.approx(1_800_000_000.5)
    assert resp.guest_epoch_seconds == pytest.approx(1_800_000_000.500123)
    assert resp.iso_timestamp.endswith("+00:00")

    client.execute_command.assert_called_once()
    args, kwargs = client.execute_command.call_args
    assert args[0] == "sbx-1"
    assert "clock_settime" in args[1]
    assert kwargs["user"] == "root"
    assert kwargs["timeout"] == 10

    client.execute_command = MagicMock(  # type: ignore[method-assign]
        return_value=CommandResponse(stdout="", stderr="Operation not permitted", exit_code=1)
    )
    with pytest.raises(SandboxError, match="Operation not permitted"):
        client.set_clock("sbx-1", 1_800_000_000.5)


@pytest.mark.asyncio
async def test_async_client_set_clock_datetime_and_error() -> None:
    client = AsyncSandboxClient(api_key="test-key")
    target = datetime(2026, 7, 1, 8, 30, 0, tzinfo=timezone.utc)
    expected_epoch = target.timestamp()
    client.execute_command = AsyncMock(  # type: ignore[method-assign]
        return_value=CommandResponse(stdout=f"{expected_epoch:.6f}\n", stderr="", exit_code=0)
    )

    resp = await client.set_clock("sbx-async", target)
    assert resp.sandbox_id == "sbx-async"
    assert resp.epoch_seconds == pytest.approx(expected_epoch)
    assert resp.guest_epoch_seconds == pytest.approx(expected_epoch)
    assert resp.iso_timestamp == "2026-07-01T08:30:00+00:00"

    client.execute_command.assert_awaited_once()
    _, kwargs = client.execute_command.call_args
    assert kwargs["user"] == "root"
    assert kwargs["timeout"] == 15

    client.execute_command = AsyncMock(  # type: ignore[method-assign]
        return_value=CommandResponse(stdout="", stderr="EPERM", exit_code=1)
    )
    with pytest.raises(SandboxError, match="EPERM"):
        await client.set_clock("sbx-async", target)
