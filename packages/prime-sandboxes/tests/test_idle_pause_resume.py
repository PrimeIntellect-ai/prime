"""Auto-resume of sandboxes their idle timeout paused (idle_action="pause")."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from conftest import _auth_payload
from connectrpc.code import Code
from connectrpc.errors import ConnectError

from prime_sandboxes import APIError, AsyncSandboxClient, SandboxClient, SandboxNotRunningError
from prime_sandboxes.sandbox import _is_sandbox_paused_error

_PAUSED_BODY = {
    "error": "sandbox_paused",
    "sandbox_id": "sbx-1",
    "message": "The sandbox is paused; resume it before sending requests",
    "code": "failed_precondition",
}


def _response(status, body):
    return httpx.Response(status, json=body, request=httpx.Request("GET", "https://gw/read-file"))


def _client(idle_action):
    client = SandboxClient.__new__(SandboxClient)
    client._auth_cache = MagicMock(get_or_refresh=MagicMock(return_value=_auth_payload()))
    client._gateway_read_file_get = MagicMock(
        side_effect=[_response(409, _PAUSED_BODY), _response(200, {"content": "hi", "size": 2})]
    )
    client.get = MagicMock(return_value=SimpleNamespace(idle_action=idle_action, status="PAUSED"))
    client.resume = MagicMock()
    client.wait_for_resume = MagicMock()
    client._get_sandbox_error_context = MagicMock(
        return_value={"status": "PAUSED", "error_type": None, "error_message": None}
    )
    return client


def test_read_file_resumes_idle_paused_sandbox_and_retries():
    client = _client("pause")

    assert client.read_file("sbx-1", "/f").content == "hi"

    client.resume.assert_called_once_with("sbx-1")
    client.wait_for_resume.assert_called_once_with("sbx-1")
    assert client._gateway_read_file_get.call_count == 2


def test_read_file_keeps_paused_error_when_idle_action_is_terminate():
    client = _client("terminate")

    with pytest.raises(SandboxNotRunningError):
        client.read_file("sbx-1", "/f")

    client.resume.assert_not_called()
    assert client._gateway_read_file_get.call_count == 1


def test_call_refused_mid_pause_waits_for_paused_then_resumes(monkeypatch):
    monkeypatch.setattr("prime_sandboxes.sandbox.time.sleep", lambda _: None)
    client = _client("pause")
    client.get = MagicMock(
        side_effect=[
            SimpleNamespace(idle_action="pause", status="RUNNING"),
            SimpleNamespace(idle_action="pause", status="PAUSED"),
        ]
    )

    assert client.read_file("sbx-1", "/f").content == "hi"

    client.resume.assert_called_once_with("sbx-1")


def test_paused_detection_matches_only_the_gateway_refusal():
    paused = ConnectError(Code.FAILED_PRECONDITION, _PAUSED_BODY["message"])
    assert _is_sandbox_paused_error(paused)
    assert not _is_sandbox_paused_error(ConnectError(Code.FAILED_PRECONDITION, "other"))
    busy = _response(409, {"error": "busy"})
    assert not _is_sandbox_paused_error(
        httpx.HTTPStatusError("busy", request=busy.request, response=busy)
    )


@pytest.mark.asyncio
async def test_async_resume_tolerates_concurrent_resume():
    client = AsyncSandboxClient.__new__(AsyncSandboxClient)
    client.get = AsyncMock(return_value=SimpleNamespace(idle_action="pause", status="PAUSED"))
    client.resume = AsyncMock(side_effect=APIError("HTTP 409: busy"))
    client.wait_for_resume = AsyncMock()
    paused = ConnectError(Code.FAILED_PRECONDITION, _PAUSED_BODY["message"])

    assert await client._resume_if_idle_paused("sbx-1", paused)
    client.wait_for_resume.assert_awaited_once_with("sbx-1")
