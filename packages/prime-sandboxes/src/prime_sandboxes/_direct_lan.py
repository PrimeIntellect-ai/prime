"""Direct sandbox LAN access for clients running inside a Prime sandbox.

With ``AsyncSandboxClient(direct_lan=True)``, requests to a sandbox on the
same node go to its sandboxd over the sandbox LAN
(``http://<sandbox-id>.sandbox.internal:49983``) instead of hairpinning
through the public gateway. The node's conduitd checks the same sandbox token
the gateway does and accepts the same ``/<user_ns>/<sandbox_id>/...`` paths,
so only the scheme, host, and port of a gateway URL change.

A sandbox is routed over the LAN only after one ``/health`` request there
succeeds. Any other outcome (not a LAN peer, on another node, LAN access not
deployed) keeps the gateway for ``FAILED_RETRY_SECONDS``. A LAN connection
failure later falls back to the gateway the same way.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Dict, Optional, Set

import httpx

LAN_SUFFIX = ".sandbox.internal"
SANDBOXD_PORT = 49983
# How long a sandbox whose LAN route failed keeps using the gateway.
FAILED_RETRY_SECONDS = 300.0
# Covers the one gateway round trip conduitd makes to authorize a connection.
PROBE_TIMEOUT_SECONDS = 5.0
# Agent turns are often longer than httpx's 5 s default; every new LAN
# connection costs one gateway round trip, so keep pooled ones longer.
KEEPALIVE_EXPIRY_SECONDS = 300.0
# Marks the probe request, which must not fall back to the gateway.
_PROBE_EXTENSION = "prime_direct_lan_probe"
# Errors where the request did not complete over the LAN.
_FALLBACK_ERRORS = (
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.ReadError,
    httpx.WriteError,
    httpx.RemoteProtocolError,
)


def lan_job_id(url: str) -> Optional[str]:
    """The sandbox (job) ID a LAN URL addresses, or None for any other URL."""
    host = httpx.URL(url).host
    return host[: -len(LAN_SUFFIX)] if host.endswith(LAN_SUFFIX) else None


class DirectLanRoutes:
    """Per-sandbox choice between the LAN and the gateway."""

    def __init__(self) -> None:
        self._ok: Set[str] = set()
        self._failed_until: Dict[str, float] = {}
        self._probes: Dict[str, "asyncio.Task[bool]"] = {}
        # job_id -> the sandbox's real gateway URL, for fallback.
        self._gateways: Dict[str, str] = {}

    async def route(self, auth: Dict[str, Any], client: httpx.AsyncClient) -> Dict[str, Any]:
        """Return ``auth`` with ``gateway_url`` pointing at the LAN when usable."""
        job_id = auth["job_id"]
        self._gateways[job_id] = auth["gateway_url"]
        if job_id not in self._ok:
            if self._failed_until.get(job_id, 0.0) > time.monotonic():
                return auth
            probe = self._probes.get(job_id)
            if probe is None:
                probe = asyncio.ensure_future(self._probe(auth, client))
                self._probes[job_id] = probe
                probe.add_done_callback(lambda _: self._probes.pop(job_id, None))
            if not await asyncio.shield(probe):
                return auth
        return {**auth, "gateway_url": f"http://{job_id}{LAN_SUFFIX}:{SANDBOXD_PORT}"}

    async def _probe(self, auth: Dict[str, Any], client: httpx.AsyncClient) -> bool:
        job_id = auth["job_id"]
        url = f"http://{job_id}{LAN_SUFFIX}:{SANDBOXD_PORT}/{auth['user_ns']}/{job_id}/health"
        try:
            response = await client.get(
                url,
                headers={"Authorization": f"Bearer {auth['token']}"},
                timeout=PROBE_TIMEOUT_SECONDS,
                extensions={_PROBE_EXTENSION: True},
            )
            ok = response.is_success
        except Exception:
            ok = False
        if ok:
            self._ok.add(job_id)
        else:
            self.fail(job_id)
        return ok

    def fail(self, job_id: str) -> Optional[str]:
        """Send ``job_id`` to the gateway for a while; return its gateway URL."""
        self._ok.discard(job_id)
        self._failed_until[job_id] = time.monotonic() + FAILED_RETRY_SECONDS
        return self._gateways.get(job_id)

    def fail_url(self, url: str) -> None:
        """``fail`` the sandbox a LAN URL addresses; other URLs are ignored."""
        job_id = lan_job_id(url)
        if job_id is not None:
            self.fail(job_id)


class FallbackTransport(httpx.AsyncBaseTransport):
    """Resends a LAN request that failed at the connection level to the gateway.

    Retrying is safe: conduitd refuses a connection before sandboxd sees the
    request, and the gateway and LAN paths reach the same sandboxd handlers,
    whose writes are idempotent or carry idempotency keys.
    """

    def __init__(self, inner: httpx.AsyncBaseTransport, routes: DirectLanRoutes) -> None:
        self._inner = inner
        self._routes = routes

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        job_id = lan_job_id(str(request.url))
        if job_id is None or request.extensions.get(_PROBE_EXTENSION):
            return await self._inner.handle_async_request(request)
        try:
            return await self._inner.handle_async_request(request)
        except _FALLBACK_ERRORS:
            gateway = self._routes.fail(job_id)
            if gateway is None:
                raise
            target = httpx.URL(gateway)
            request.url = request.url.copy_with(
                scheme=target.scheme, host=target.host, port=target.port
            )
            request.headers["Host"] = target.netloc.decode("ascii")
            return await self._inner.handle_async_request(request)

    async def aclose(self) -> None:
        await self._inner.aclose()
