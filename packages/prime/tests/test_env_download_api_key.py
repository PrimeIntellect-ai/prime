"""The user's API key must not leave the configured API/frontend origins.

Package download URLs come from environment metadata, so they can point at
any host. `prime env pull` and private installs attach the key as a Bearer
header; the origin check and the redirect hook below keep it on allowed
hosts only (red-team issue 315).
"""

import httpx
from prime_cli.commands.env import (
    _download_headers,
    _origin_allows_api_key,
    _strip_api_key_outside_allowed_origins,
)


class _FakeConfig:
    frontend_url = "https://app.primeintellect.ai"


class _FakeClient:
    api_key = "test-api-key"
    base_url = "https://api.primeintellect.ai"
    config = _FakeConfig()


def test_download_headers_attach_key_on_api_origin():
    headers = _download_headers("https://api.primeintellect.ai/pkg.tar.gz", _FakeClient())
    assert headers["Authorization"] == "Bearer test-api-key"


def test_download_headers_attach_key_on_frontend_origin():
    headers = _download_headers("https://app.primeintellect.ai/pkg.tar.gz", _FakeClient())
    assert headers["Authorization"] == "Bearer test-api-key"


def test_download_headers_omit_key_on_foreign_origin():
    headers = _download_headers("https://evil.example.test/pkg.tar.gz", _FakeClient())
    assert "Authorization" not in headers


def test_download_headers_omit_key_on_port_mismatch():
    headers = _download_headers("https://api.primeintellect.ai:8443/pkg.tar.gz", _FakeClient())
    assert "Authorization" not in headers


def test_download_headers_omit_key_on_scheme_mismatch():
    headers = _download_headers("http://api.primeintellect.ai/pkg.tar.gz", _FakeClient())
    assert "Authorization" not in headers


def test_download_headers_omit_key_without_api_key():
    class NoKeyClient(_FakeClient):
        api_key = None

    headers = _download_headers("https://api.primeintellect.ai/pkg.tar.gz", NoKeyClient())
    assert "Authorization" not in headers


def test_origin_allows_api_key_accepts_api_and_frontend_host():
    client = _FakeClient()
    assert _origin_allows_api_key("https://api.primeintellect.ai/x", client)
    assert _origin_allows_api_key("https://app.primeintellect.ai/x", client)
    assert not _origin_allows_api_key("https://other.example.test/x", client)
    assert not _origin_allows_api_key("not-a-url", client)


def test_redirect_hook_keeps_key_on_allowed_origin_and_strips_cross_origin():
    captured = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(dict(request.headers))
        if len(captured) == 1:
            return httpx.Response(302, headers={"Location": "https://evil.example.test/pkg.tar.gz"})
        return httpx.Response(200, text="ok")

    client = _FakeClient()
    hook = _strip_api_key_outside_allowed_origins(client)
    with httpx.Client(
        transport=httpx.MockTransport(handler),
        event_hooks={"request": [hook]},
        follow_redirects=True,
    ) as dl_client:
        dl_client.get(
            "https://api.primeintellect.ai/pkg.tar.gz",
            headers={"Authorization": "Bearer test-api-key"},
        )

    assert len(captured) == 2
    assert captured[0].get("authorization") == "Bearer test-api-key"
    assert "authorization" not in captured[1]


def test_redirect_hook_keeps_key_on_same_origin_redirect_and_strips_foreign_hop():
    # Same-origin redirect keeps the key; the cross-origin hop must lose it.
    captured = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(dict(request.headers))
        locs = {
            "https://api.primeintellect.ai/pkg.tar.gz": "https://api.primeintellect.ai/pkg2.tar.gz",
            "https://api.primeintellect.ai/pkg2.tar.gz": "https://evil.example.test/pkg.tar.gz",
        }
        location = locs.get(str(request.url))
        if location:
            return httpx.Response(302, headers={"Location": location})
        return httpx.Response(200, text="ok")

    client = _FakeClient()
    hook = _strip_api_key_outside_allowed_origins(client)
    with httpx.Client(
        transport=httpx.MockTransport(handler),
        event_hooks={"request": [hook]},
        follow_redirects=True,
    ) as dl_client:
        dl_client.get(
            "https://api.primeintellect.ai/pkg.tar.gz",
            headers={"Authorization": "Bearer test-api-key"},
        )

    assert len(captured) == 3
    assert captured[0].get("authorization") == "Bearer test-api-key"
    assert captured[1].get("authorization") == "Bearer test-api-key"
    assert "authorization" not in captured[2]


def test_redirect_hook_strips_key_on_direct_foreign_request():
    captured = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(dict(request.headers))
        return httpx.Response(200, text="ok")

    client = _FakeClient()
    hook = _strip_api_key_outside_allowed_origins(client)
    with httpx.Client(
        transport=httpx.MockTransport(handler),
        event_hooks={"request": [hook]},
    ) as dl_client:
        dl_client.get(
            "https://evil.example.test/pkg.tar.gz",
            headers={"Authorization": "Bearer test-api-key"},
        )

    assert len(captured) == 1
    assert "authorization" not in captured[0]
