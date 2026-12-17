"""Tests for AsyncSandboxClient(direct_lan=True) routing and gateway fallback."""

from typing import Callable, List

import httpx
import pytest

from prime_sandboxes._direct_lan import DirectLanRoutes, FallbackTransport
from prime_sandboxes.sandbox import AsyncSandboxClient

GATEWAY = "https://gateway.example.test"
LAN = "http://sbx1.sandbox.internal:49983"
AUTH = {"gateway_url": GATEWAY, "user_ns": "ns", "job_id": "sbx1", "token": "tok"}


class _Auth:
    async def get_or_refresh(self, _sandbox_id: str) -> dict:
        return dict(AUTH)


def _client(handler: Callable[[httpx.Request], httpx.Response]):
    """A direct-LAN client whose gateway client sends through ``handler``."""
    requests: List[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return handler(request)

    client = AsyncSandboxClient(api_key="test-key", direct_lan=True)
    client._auth_cache = _Auth()
    client._gateway_client = httpx.AsyncClient(
        transport=FallbackTransport(httpx.MockTransport(record), client._direct_lan)
    )
    return client, requests


@pytest.mark.asyncio
async def test_routes_over_lan_after_probe():
    client, requests = _client(lambda request: httpx.Response(200))

    for _ in range(2):
        auth = await client._sandbox_auth("sbx1")
        assert auth["gateway_url"] == LAN
        assert auth["token"] == "tok"
    # One probe, carrying the token on the gateway's path shape.
    assert [str(r.url) for r in requests] == [f"{LAN}/ns/sbx1/health"]
    assert requests[0].headers["Authorization"] == "Bearer tok"

    response = await client._gateway_get(f"{LAN}/ns/sbx1/download", {}, {}, timeout=5)
    assert response.status_code == 200
    assert str(requests[-1].url) == f"{LAN}/ns/sbx1/download"
    await client.aclose()


@pytest.mark.asyncio
async def test_failed_probe_keeps_gateway_without_reprobing():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host.endswith(".sandbox.internal"):
            raise httpx.ConnectError("Name or service not known", request=request)
        return httpx.Response(200)

    client, requests = _client(handler)
    for _ in range(3):
        assert (await client._sandbox_auth("sbx1"))["gateway_url"] == GATEWAY
    assert len(requests) == 1, "a failed probe must not repeat within the retry window"
    await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", [httpx.RemoteProtocolError, httpx.ConnectTimeout])
async def test_lan_connection_failure_falls_back_to_gateway(fault):
    lan_up = True

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host.endswith(".sandbox.internal") and not lan_up:
            raise fault("LAN down", request=request)
        return httpx.Response(200, text=request.url.host)

    client, requests = _client(handler)
    assert (await client._sandbox_auth("sbx1"))["gateway_url"] == LAN
    lan_up = False

    response = await client._gateway_post(
        f"{LAN}/ns/sbx1/upload", {"Authorization": "Bearer tok"}, timeout=5, json={"a": 1}
    )
    assert response.text == "gateway.example.test"
    resent = requests[-1]
    assert str(resent.url) == f"{GATEWAY}/ns/sbx1/upload"
    assert resent.headers["Host"] == "gateway.example.test"
    assert resent.content == b'{"a":1}'
    # The sandbox now uses the gateway.
    assert (await client._sandbox_auth("sbx1"))["gateway_url"] == GATEWAY
    await client.aclose()


@pytest.mark.asyncio
async def test_command_failure_marks_lan_route_failed():
    client, _ = _client(lambda request: httpx.Response(200))
    assert (await client._sandbox_auth("sbx1"))["gateway_url"] == LAN
    client._direct_lan_failed(f"{GATEWAY}/ns/sbx1")
    assert (await client._sandbox_auth("sbx1"))["gateway_url"] == LAN, "gateway URLs are ignored"
    client._direct_lan_failed(f"{LAN}/ns/sbx1")
    assert (await client._sandbox_auth("sbx1"))["gateway_url"] == GATEWAY
    await client.aclose()


@pytest.mark.asyncio
async def test_default_client_is_unchanged():
    client = AsyncSandboxClient(api_key="test-key")
    client._auth_cache = _Auth()
    assert client._direct_lan is None
    assert (await client._sandbox_auth("sbx1"))["gateway_url"] == GATEWAY
    assert not isinstance(client._get_gateway_client()._transport, FallbackTransport)
    await client.aclose()

    lan_client = AsyncSandboxClient(api_key="test-key", direct_lan=True)
    assert isinstance(lan_client._get_gateway_client()._transport, FallbackTransport)
    await lan_client.aclose()


@pytest.mark.asyncio
async def test_concurrent_routes_share_one_probe():
    import asyncio

    requests: List[httpx.Request] = []

    async def slow(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        await asyncio.sleep(0.05)
        return httpx.Response(200)

    routes = DirectLanRoutes()
    async with httpx.AsyncClient(transport=httpx.MockTransport(slow)) as http:
        results = await asyncio.gather(*(routes.route(dict(AUTH), http) for _ in range(5)))
    assert {r["gateway_url"] for r in results} == {LAN}
    assert len(requests) == 1
