"""Tests for the auth proxy behind protected tunnels, against a fake Prime API."""

import base64
import json

import aiohttp
import pytest
import pytest_asyncio
from aiohttp import web
from aiohttp.test_utils import TestServer
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding
from yarl import URL

from prime_tunnel import auth_proxy
from prime_tunnel.auth_proxy import (
    LOGIN_COOKIE,
    PROBE_HEADER,
    SESSION_COOKIE,
    _safe_next,
    start_auth_proxy,
)
from prime_tunnel.exceptions import TunnelAuthError, TunnelError

OWNER_KEY = "key-owner"
STRANGER_KEY = "key-stranger"
TEAMMATE_KEY = "key-teammate"
FRIEND_KEY = "key-friend"
USERS = {
    OWNER_KEY: {"id": "u-owner", "name": "Owner", "email": "owner@example.com"},
    TEAMMATE_KEY: {"id": "u-mate", "name": "Mate", "email": "mate@example.com"},
    FRIEND_KEY: {"id": "u-friend", "name": "Friend", "email": "Friend@Example.com"},
    STRANGER_KEY: {"id": "u-stranger", "name": "Stranger", "email": "s@example.com"},
}
TEAMS = {OWNER_KEY: ["team-1"], TEAMMATE_KEY: ["team-1"]}


class FakePrime:
    """Fake of the Prime API endpoints the proxy uses."""

    def __init__(self):
        self.challenges = {}
        self.whoami_calls = 0

    def app(self) -> web.Application:
        app = web.Application()
        app.router.add_get("/api/v1/user/whoami", self.whoami)
        app.router.add_get("/api/v1/user/teams", self.teams)
        app.router.add_post("/api/v1/auth_challenge/generate", self.generate)
        app.router.add_get("/api/v1/auth_challenge/status", self.status)
        return app

    async def whoami(self, request):
        self.whoami_calls += 1
        key = request.headers.get("Authorization", "").removeprefix("Bearer ")
        user = USERS.get(key)
        if user is None:
            return web.json_response({"detail": "unauthorized"}, status=401)
        return web.json_response({"data": user})

    async def teams(self, request):
        teams = TEAMS.get(request.headers.get("Authorization", "").removeprefix("Bearer "), [])
        return web.json_response(
            {"data": [{"teamId": t} for t in teams], "total_count": len(teams)}
        )

    async def generate(self, request):
        body = await request.json()
        code = f"CODE{len(self.challenges)}"
        self.challenges[code] = {"pem": body["encryptionPublicKey"], "approved_key": None}
        return web.json_response({"challenge": code, "status_auth_token": f"tok-{code}"})

    async def status(self, request):
        code = request.query["challenge"]
        entry = self.challenges.get(code)
        if entry is None or request.headers.get("Authorization") != f"Bearer tok-{code}":
            return web.json_response({"detail": "not found"}, status=404)
        if entry["approved_key"] is None:
            return web.json_response({"result": None})
        public_key = serialization.load_pem_public_key(entry["pem"].encode())
        encrypted = public_key.encrypt(
            entry["approved_key"].encode(),
            padding.OAEP(
                mgf=padding.MGF1(algorithm=hashes.SHA256()), algorithm=hashes.SHA256(), label=None
            ),
        )
        return web.json_response({"result": base64.b64encode(encrypted).decode()})

    def approve(self, code: str, api_key: str) -> None:
        self.challenges[code]["approved_key"] = api_key


def upstream_app() -> web.Application:
    async def echo(request):
        return web.json_response(
            {"path": request.path_qs, "headers": dict(request.headers)},
            headers={"Set-Cookie": "app=1; Path=/"},
        )

    async def ws(request):
        socket = web.WebSocketResponse()
        await socket.prepare(request)
        async for msg in socket:
            if msg.type == aiohttp.WSMsgType.TEXT:
                await socket.send_str(f"echo:{msg.data}:{request.headers.get('X-Prime-User-Id')}")
        return socket

    app = web.Application()
    app.router.add_get("/ws", ws)
    app.router.add_route("*", "/{tail:.*}", echo)
    return app


@pytest_asyncio.fixture
async def env(monkeypatch):
    monkeypatch.setattr(auth_proxy, "_LOGIN_POLL_MIN_INTERVAL", 0.0)
    fake = FakePrime()
    prime_server = TestServer(fake.app())
    upstream_server = TestServer(upstream_app())
    await prime_server.start_server()
    await upstream_server.start_server()
    base = str(prime_server.make_url("")).rstrip("/")
    fake.base, fake.upstream_port = base, upstream_server.port
    proxy = await start_auth_proxy(
        upstream_port=upstream_server.port,
        owner_api_key=OWNER_KEY,
        base_url=base,
        frontend_url="https://app.example.com",
        secure_cookies=False,
    )
    session = aiohttp.ClientSession(cookie_jar=aiohttp.CookieJar(unsafe=True))
    try:
        yield fake, proxy, session, base
    finally:
        await session.close()
        await proxy.stop()
        await prime_server.close()
        await upstream_server.close()


def url(proxy, path="/"):
    return f"http://127.0.0.1:{proxy.port}{path}"


async def _sign_in(fake, proxy, session, key):
    async with session.get(url(proxy, "/__prime_auth/login?next=/app")) as r:
        assert r.status == 200
        page = await r.text()
    code = next(iter(fake.challenges))
    assert f"https://app.example.com/dashboard/tokens/challenge?code={code}" in page

    async with session.get(url(proxy, "/__prime_auth/poll")) as r:
        assert (await r.json())["status"] == "pending"
    fake.approve(code, key)
    async with session.get(url(proxy, "/__prime_auth/poll")) as r:
        return await r.json()


@pytest.mark.asyncio
async def test_request_without_session_is_rejected(env):
    _, proxy, session, _ = env
    async with session.get(url(proxy, "/api")) as r:
        assert r.status == 401
        assert (await r.json())["detail"] == "Prime authentication required"


@pytest.mark.asyncio
async def test_owner_api_key_is_forwarded_as_identity(env):
    _, proxy, session, _ = env
    async with session.post(
        url(proxy, "/api/run?x=1"), data="hi", headers={"X-Prime-Api-Key": OWNER_KEY}
    ) as r:
        assert r.status == 200
        headers = {k.lower(): v for k, v in (await r.json())["headers"].items()}
    assert headers["x-prime-user-id"] == "u-owner"
    assert "x-prime-api-key" not in headers


@pytest.mark.asyncio
async def test_bearer_key_is_stripped_before_forwarding(env):
    _, proxy, session, _ = env
    async with session.get(url(proxy), headers={"Authorization": f"Bearer {OWNER_KEY}"}) as r:
        assert r.status == 200
        assert "authorization" not in {k.lower() for k in (await r.json())["headers"]}


@pytest.mark.asyncio
async def test_api_key_status_codes(env):
    _, proxy, session, _ = env
    async with session.get(url(proxy), headers={"X-Prime-Api-Key": "bogus"}) as r:
        assert r.status == 401
    async with session.get(url(proxy), headers={"X-Prime-Api-Key": STRANGER_KEY}) as r:
        assert r.status == 403


@pytest.mark.asyncio
async def test_key_checks_are_cached(env):
    fake, proxy, session, _ = env
    before = fake.whoami_calls
    for _ in range(3):
        async with session.get(url(proxy), headers={"X-Prime-Api-Key": OWNER_KEY}) as r:
            assert r.status == 200
    assert fake.whoami_calls == before + 1


async def _status_for(fake, session, keys, **policy):
    proxy = await start_auth_proxy(
        upstream_port=fake.upstream_port,
        owner_api_key=OWNER_KEY,
        base_url=fake.base,
        frontend_url="https://app.example.com",
        secure_cookies=False,
        **policy,
    )
    try:
        statuses = {}
        for key in keys:
            async with session.get(url(proxy), headers={"X-Prime-Api-Key": key}) as r:
                statuses[key] = r.status
        return statuses
    finally:
        await proxy.stop()


@pytest.mark.asyncio
async def test_team_members_and_listed_users_are_allowed(env):
    fake, _, session, _ = env
    keys = [OWNER_KEY, TEAMMATE_KEY, FRIEND_KEY, STRANGER_KEY]
    statuses = await _status_for(
        fake, session, keys, team_id="team-1", allowed_users=["friend@example.com"]
    )
    assert statuses == {OWNER_KEY: 200, TEAMMATE_KEY: 200, FRIEND_KEY: 200, STRANGER_KEY: 403}


@pytest.mark.asyncio
async def test_without_team_teammates_are_not_allowed(env):
    fake, _, session, _ = env
    assert await _status_for(fake, session, [TEAMMATE_KEY]) == {TEAMMATE_KEY: 403}


@pytest.mark.asyncio
async def test_allow_all_lets_any_prime_user_in(env):
    fake, _, session, _ = env
    assert await _status_for(fake, session, [STRANGER_KEY], allow_all=True) == {STRANGER_KEY: 200}


@pytest.mark.asyncio
async def test_browser_is_sent_to_sign_in(env):
    _, proxy, session, _ = env
    async with session.get(
        url(proxy, "/app?tab=2"), headers={"Accept": "text/html"}, allow_redirects=False
    ) as r:
        assert r.status == 302
        location = URL(r.headers["Location"])
        assert location.path == "/__prime_auth/login"
        assert location.query["next"] == "/app?tab=2"


@pytest.mark.asyncio
async def test_owner_signs_in_and_is_forwarded_with_identity(env):
    fake, proxy, session, _ = env
    assert await _sign_in(fake, proxy, session, OWNER_KEY) == {"status": "done", "next": "/app"}

    session.cookie_jar.update_cookies({"other": "kept"})
    async with session.get(
        url(proxy, "/app"), headers={"X-Prime-User-Id": "spoofed"}, allow_redirects=False
    ) as r:
        assert r.status == 200
        assert r.headers["Set-Cookie"].startswith("app=1")
        body = await r.json()
    headers = {k.lower(): v for k, v in body["headers"].items()}
    assert headers["x-prime-user-id"] == "u-owner"
    assert headers["x-prime-user-email"] == "owner@example.com"
    assert headers["cookie"] == "other=kept"


@pytest.mark.asyncio
async def test_someone_else_is_denied(env):
    fake, proxy, session, _ = env
    assert await _sign_in(fake, proxy, session, STRANGER_KEY) == {
        "status": "denied",
        "user": "s@example.com",
    }
    async with session.get(url(proxy, "/app")) as r:
        assert r.status == 401


@pytest.mark.asyncio
async def test_forged_session_is_rejected(env):
    fake, proxy, session, _ = env
    await _sign_in(fake, proxy, session, OWNER_KEY)
    value = next(c.value for c in session.cookie_jar if c.key == SESSION_COOKIE)
    sig = value.rsplit(".", 1)[1]
    payload = json.dumps({"uid": "u-stranger", "exp": 9999999999}).encode()
    forged = base64.urlsafe_b64encode(payload).decode().rstrip("=")
    session.cookie_jar.clear()
    session.cookie_jar.update_cookies({SESSION_COOKIE: f"{forged}.{sig}"})
    async with session.get(url(proxy, "/")) as r:
        assert r.status == 401


@pytest.mark.asyncio
async def test_logout_clears_session(env):
    fake, proxy, session, _ = env
    await _sign_in(fake, proxy, session, OWNER_KEY)
    async with session.get(url(proxy, "/__prime_auth/logout"), allow_redirects=False) as r:
        assert r.status == 302
    assert not any(c.key in (SESSION_COOKIE, LOGIN_COOKIE) and c.value for c in session.cookie_jar)


@pytest.mark.asyncio
async def test_probe_token_passes_health_checks(env):
    _, proxy, session, _ = env
    async with session.get(url(proxy, "/health"), headers={PROBE_HEADER: proxy.probe_token}) as r:
        assert r.status == 200
        assert PROBE_HEADER.lower() not in {k.lower() for k in (await r.json())["headers"]}
    async with session.get(url(proxy, "/health"), headers={PROBE_HEADER: "wrong"}) as r:
        assert r.status == 401


@pytest.mark.asyncio
async def test_upstream_down_is_bad_gateway(env):
    fake, proxy, session, _ = env
    await _sign_in(fake, proxy, session, OWNER_KEY)
    proxy.upstream_port = 1
    async with session.get(url(proxy)) as r:
        assert r.status == 502


@pytest.mark.asyncio
async def test_bad_owner_key_fails_to_start(env):
    _, _, _, base = env
    with pytest.raises(TunnelAuthError):
        await start_auth_proxy(
            upstream_port=1, owner_api_key="bogus", base_url=base, frontend_url="https://x"
        )


@pytest.mark.parametrize(
    "value,expected",
    [
        ("/app?x=1", "/app?x=1"),
        (None, "/"),
        ("https://evil.com", "/"),
        ("//evil.com/x", "/"),
        ("/\\evil.com", "/"),
        ("/__prime_auth/logout", "/"),
    ],
)
def test_safe_next(value, expected):
    assert _safe_next(value) == expected


def test_protect_cannot_be_combined_with_basic_auth():
    from prime_tunnel import Tunnel

    with pytest.raises(TunnelError):
        Tunnel(local_port=8000, protect=True, http_user="alice")
    with pytest.raises(TunnelError):
        Tunnel(local_port=8000, allowed_users=["a@example.com"])


@pytest.mark.asyncio
async def test_protected_tunnel_points_frpc_at_proxy(env, monkeypatch, tmp_path):
    from datetime import datetime, timezone
    from pathlib import Path

    from prime_tunnel import Tunnel
    from prime_tunnel.models import TunnelInfo

    _, _, _, base = env
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("PRIME_API_KEY", OWNER_KEY)
    monkeypatch.setenv("PRIME_BASE_URL", base)

    tunnel = Tunnel(local_port=8080, protect=True)
    await tunnel._start_proxy()
    try:
        tunnel._tunnel_info = TunnelInfo(
            tunnel_id="t-test123",
            hostname="t-test123.tunnel.example.com",
            url="https://t-test123.tunnel.example.com",
            frp_token="tok",
            server_host="frp.example.com",
            server_port=7000,
            expires_at=datetime.now(timezone.utc),
        )
        content = tunnel._write_frpc_config().read_text()
        assert f"localPort = {tunnel._proxy.port}" in content
        assert 'localIP = "127.0.0.1"' in content
        assert tunnel._proxy.upstream_port == 8080
        assert tunnel._proxy.policy.owner_user_id == "u-owner"
        assert tunnel._probe_headers() == {PROBE_HEADER: tunnel._proxy.probe_token}
    finally:
        tunnel._tunnel_info = None
        await tunnel._cleanup()
    assert tunnel._proxy is None


@pytest.mark.asyncio
async def test_websocket_is_proxied_with_identity(env):
    _, proxy, session, _ = env
    ws_url = url(proxy, "/ws").replace("http", "ws")
    async with session.ws_connect(ws_url, headers={"X-Prime-Api-Key": OWNER_KEY}) as ws:
        await ws.send_str("hi")
        assert (await ws.receive()).data == "echo:hi:u-owner"


@pytest.mark.asyncio
async def test_websocket_without_credentials_is_rejected(env):
    _, proxy, session, _ = env
    with pytest.raises(aiohttp.WSServerHandshakeError) as exc:
        await session.ws_connect(url(proxy, "/ws").replace("http", "ws"))
    assert exc.value.status == 401


@pytest.mark.asyncio
async def test_returning_after_approval_completes_sign_in(env):
    fake, proxy, session, _ = env
    async with session.get(url(proxy, "/__prime_auth/login?next=/app")) as r:
        assert r.status == 200
    fake.approve(next(iter(fake.challenges)), OWNER_KEY)
    # Back to the tunnel without the sign-in page having polled (e.g. the Back button).
    html_accept = {"Accept": "text/html"}
    async with session.get(url(proxy, "/app"), headers=html_accept, allow_redirects=False) as r:
        assert r.status == 302
        assert r.headers["Location"] == "/app"
    async with session.get(url(proxy, "/app"), headers=html_accept) as r:
        assert r.status == 200


@pytest.mark.asyncio
async def test_me_reports_the_signed_in_user(env):
    fake, proxy, session, _ = env
    async with session.get(url(proxy, "/__prime_auth/me")) as r:
        assert r.status == 401
    await _sign_in(fake, proxy, session, OWNER_KEY)
    async with session.get(url(proxy, "/__prime_auth/me")) as r:
        assert (await r.json())["user_id"] == "u-owner"
