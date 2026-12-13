"""Prime sign-in in front of a tunnel.

The tunnel forwards to this proxy instead of to the service. API clients send
their Prime API key, as ``X-Prime-Api-Key: <key>`` or ``Authorization: Bearer
<key>``, checked with ``/user/whoami``. A browser without a session is sent to a
sign-in page that uses the same approval flow as
``prime login``: the visitor approves on the Prime platform, and the proxy sets a
session cookie for this tunnel's host. Who is let in is an ``AccessPolicy``.

Prime credentials and the proxy's cookies are removed before a request is
forwarded. The service gets ``X-Prime-User-Id``, ``X-Prime-User-Name`` and
``X-Prime-User-Email`` instead.

Needs the ``protect`` extra: ``pip install 'prime-tunnel[protect]'``.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import html
import json
import logging
import secrets
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional
from urllib.parse import quote, urlsplit

import httpx

from prime_tunnel.exceptions import TunnelAuthError, TunnelError

try:
    import aiohttp
    from aiohttp import web
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import padding, rsa
except ImportError as e:  # pragma: no cover - exercised only without the extra
    raise ImportError(
        "Protected tunnels need extra packages: pip install 'prime-tunnel[protect]'"
    ) from e

logger = logging.getLogger(__name__)

AUTH_PREFIX = "/__prime_auth"
SESSION_COOKIE = "__prime_tunnel_session"
LOGIN_COOKIE = "__prime_tunnel_login"
API_KEY_HEADER = "X-Prime-Api-Key"
PROBE_HEADER = "X-Prime-Tunnel-Probe"
IDENTITY_HEADERS = ("X-Prime-User-Id", "X-Prime-User-Name", "X-Prime-User-Email")

_HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "proxy-connection",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}
_WS_HANDSHAKE = {
    "sec-websocket-key",
    "sec-websocket-version",
    "sec-websocket-extensions",
    "sec-websocket-accept",
    "sec-websocket-protocol",
}
_SESSION_TTL = 12 * 3600
_LOGIN_TTL = 600.0
_LOGIN_MAX = 200
_LOGIN_POLL_MIN_INTERVAL = 2.0
_KEY_CACHE_TTL = 60.0
_KEY_CACHE_DENY_TTL = 10.0
_KEY_CACHE_MAX = 1000


@dataclass(frozen=True)
class PrimeUser:
    user_id: str
    name: Optional[str] = None
    email: Optional[str] = None


class AccessPolicy:
    """Who may use a protected tunnel.

    Allowed: the owner, anyone listed in ``allowed_users`` (user IDs or emails),
    members of ``team_id``, or every Prime user when ``allow_all`` is set.
    """

    def __init__(
        self,
        owner_user_id: str,
        team_id: Optional[str] = None,
        allowed_users: Optional[Iterable[str]] = None,
        allow_all: bool = False,
    ):
        self.owner_user_id = owner_user_id
        self.team_id = team_id
        self.allowed_users = {u.strip().lower() for u in (allowed_users or []) if u.strip()}
        self.allow_all = allow_all

    async def permits(self, user: PrimeUser, api: "PrimeAPI", api_key: str) -> bool:
        if self.allow_all or user.user_id == self.owner_user_id:
            return True
        if user.user_id.lower() in self.allowed_users:
            return True
        if user.email and user.email.lower() in self.allowed_users:
            return True
        if self.team_id:
            return self.team_id in await api.team_ids(api_key)
        return False


class ChallengeExpired(Exception):
    """The platform no longer knows the sign-in challenge."""


class PrimeAPI:
    """The Prime API calls the proxy makes."""

    def __init__(self, base_url: str, timeout: float = 15.0):
        self.base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(timeout=timeout)

    async def close(self) -> None:
        await self._client.aclose()

    async def whoami(self, api_key: str) -> Optional[PrimeUser]:
        """The user an API key belongs to, or None if the key is not accepted."""
        r = await self._client.get(
            f"{self.base_url}/api/v1/user/whoami",
            headers={"Authorization": f"Bearer {api_key}"},
        )
        if r.status_code in (401, 403):
            return None
        r.raise_for_status()
        data = r.json().get("data") or {}
        if not data.get("id"):
            return None
        return PrimeUser(str(data["id"]), data.get("name"), data.get("email"))

    async def team_ids(self, api_key: str) -> set[str]:
        """IDs of the teams the key's user belongs to."""
        ids: set[str] = set()
        offset, limit = 0, 100
        while True:
            r = await self._client.get(
                f"{self.base_url}/api/v1/user/teams",
                params={"offset": offset, "limit": limit},
                headers={"Authorization": f"Bearer {api_key}"},
            )
            if r.status_code in (401, 403):
                return ids
            r.raise_for_status()
            body = r.json()
            batch = body.get("data") or []
            ids.update(str(t["teamId"]) for t in batch if t.get("teamId"))
            offset += limit
            if not batch or offset >= body.get("total_count", 0):
                return ids

    async def create_challenge(self, public_pem: str) -> tuple[str, str]:
        """Start a sign-in approval. Returns (challenge code, status token)."""
        r = await self._client.post(
            f"{self.base_url}/api/v1/auth_challenge/generate",
            json={"encryptionPublicKey": public_pem},
        )
        r.raise_for_status()
        data = r.json()
        return data["challenge"], data["status_auth_token"]

    async def challenge_result(self, challenge: str, status_token: str) -> Optional[bytes]:
        """The encrypted API key once the visitor approved, else None."""
        r = await self._client.get(
            f"{self.base_url}/api/v1/auth_challenge/status",
            params={"challenge": challenge},
            headers={"Authorization": f"Bearer {status_token}"},
        )
        if r.status_code == 404:
            raise ChallengeExpired()
        r.raise_for_status()
        result = r.json().get("result")
        return base64.b64decode(result) if result else None


@dataclass
class _PendingLogin:
    private_key: "rsa.RSAPrivateKey"
    challenge: str
    status_token: str
    next_path: str
    created: float = field(default_factory=time.monotonic)
    last_poll: float = 0.0
    user: Optional[PrimeUser] = None
    denied: bool = False
    expired: bool = False
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _safe_next(value: Optional[str]) -> str:
    """Keep redirects on this host: only paths, never another origin."""
    if not value or not value.startswith("/") or value.startswith("//") or "\\" in value:
        return "/"
    parts = urlsplit(value)
    if parts.scheme or parts.netloc or parts.path.startswith(AUTH_PREFIX):
        return "/"
    return value


class AuthProxy:
    """Reverse proxy to ``upstream_host:upstream_port`` that requires Prime sign-in."""

    def __init__(
        self,
        upstream_port: int,
        policy: AccessPolicy,
        api: PrimeAPI,
        frontend_url: str,
        upstream_host: str = "127.0.0.1",
        secure_cookies: bool = True,
    ):
        self.upstream_port = upstream_port
        self.upstream_host = upstream_host
        self.policy = policy
        self.api = api
        self.frontend_url = frontend_url.rstrip("/")
        self.secure_cookies = secure_cookies
        self.listen_host = "127.0.0.1"
        self.port: Optional[int] = None
        self.probe_token = secrets.token_urlsafe(32)
        self._secret = secrets.token_bytes(32)
        self._logins: dict[str, _PendingLogin] = {}
        self._key_cache: dict[str, tuple[Optional[PrimeUser], bool, float]] = {}
        self._runner: Optional[web.AppRunner] = None
        self._session: Optional[aiohttp.ClientSession] = None

    async def start(self) -> int:
        """Start listening on a free local port. Returns the port."""
        app = web.Application()
        app.router.add_route("*", "/{tail:.*}", self._handle)
        self._session = aiohttp.ClientSession(
            auto_decompress=False,
            timeout=aiohttp.ClientTimeout(total=None, sock_connect=10),
            cookie_jar=aiohttp.DummyCookieJar(),
        )
        self._runner = web.AppRunner(app, access_log=None, handle_signals=False)
        await self._runner.setup()
        await web.TCPSite(self._runner, self.listen_host, 0).start()
        self.port = self._runner.addresses[0][1]
        return self.port

    async def stop(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None
        if self._session is not None:
            await self._session.close()
            self._session = None
        await self.api.close()

    # -- sessions --------------------------------------------------------------

    def _sign(self, payload: bytes) -> str:
        return _b64(hmac.new(self._secret, payload, hashlib.sha256).digest())

    def _make_session(self, user: PrimeUser) -> str:
        payload = json.dumps(
            {
                "uid": user.user_id,
                "name": user.name,
                "email": user.email,
                "exp": int(time.time() + _SESSION_TTL),
            },
            separators=(",", ":"),
        ).encode()
        return f"{_b64(payload)}.{self._sign(payload)}"

    def _read_session(self, value: Optional[str]) -> Optional[PrimeUser]:
        if not value or "." not in value:
            return None
        body, sig = value.rsplit(".", 1)
        try:
            payload = base64.urlsafe_b64decode(body + "=" * (-len(body) % 4))
            if not hmac.compare_digest(sig, self._sign(payload)):
                return None
            data = json.loads(payload)
        except ValueError:
            return None
        if data.get("exp", 0) < time.time():
            return None
        return PrimeUser(data["uid"], data.get("name"), data.get("email"))

    def _set_cookie(self, resp: web.StreamResponse, name: str, value: str, max_age: int) -> None:
        resp.set_cookie(
            name,
            value,
            max_age=max_age,
            path="/",
            httponly=True,
            secure=self.secure_cookies,
            samesite="Lax",
        )

    # -- API keys --------------------------------------------------------------

    async def _check_key(self, api_key: str) -> tuple[Optional[PrimeUser], bool]:
        """(user, allowed) for an API key, cached briefly to spare a whoami per request."""
        digest = hashlib.sha256(api_key.encode()).hexdigest()
        now = time.monotonic()
        cached = self._key_cache.get(digest)
        if cached and cached[2] > now:
            return cached[0], cached[1]
        user = await self.api.whoami(api_key)
        allowed = user is not None and await self.policy.permits(user, self.api, api_key)
        if len(self._key_cache) >= _KEY_CACHE_MAX:
            self._key_cache = {k: v for k, v in self._key_cache.items() if v[2] > now}
            if len(self._key_cache) >= _KEY_CACHE_MAX:
                self._key_cache.clear()
        ttl = _KEY_CACHE_TTL if allowed else _KEY_CACHE_DENY_TTL
        self._key_cache[digest] = (user, allowed, now + ttl)
        return user, allowed

    # -- requests --------------------------------------------------------------

    async def _handle(self, request: web.Request) -> web.StreamResponse:
        if request.path == AUTH_PREFIX or request.path.startswith(AUTH_PREFIX + "/"):
            return await self._handle_auth(request)
        if hmac.compare_digest(request.headers.get(PROBE_HEADER, ""), self.probe_token):
            return await self._forward(request, None)

        api_key = request.headers.get(API_KEY_HEADER, "").strip()
        if not api_key:
            auth = request.headers.get("Authorization", "")
            if auth[:7].lower() == "bearer ":
                api_key = auth[7:].strip()
                # The bearer token was for us; don't pass the key on to the service.
                request["strip_authorization"] = True

        user = self._read_session(request.cookies.get(SESSION_COOKIE))
        if user is not None and not request.headers.get(API_KEY_HEADER):
            # A browser with a session may send its own Authorization header to the
            # service; leave that alone.
            request.pop("strip_authorization", None)
            return await self._forward(request, user)

        if api_key:
            try:
                user, allowed = await self._check_key(api_key)
            except httpx.HTTPError as e:
                logger.warning("Prime API unreachable while checking a key: %s", e)
                return web.json_response(
                    {"detail": "Could not reach Prime to check credentials"}, status=503
                )
            if allowed:
                return await self._forward(request, user)
            if user is None:
                return web.json_response({"detail": "Invalid Prime API key"}, status=401)
            return web.json_response(
                {"detail": "This Prime user has no access to this tunnel"}, status=403
            )

        if request.method in ("GET", "HEAD") and "text/html" in request.headers.get("Accept", ""):
            await self._finish_pending_login(request)
            raise web.HTTPFound(f"{AUTH_PREFIX}/login?next={quote(request.path_qs, safe='')}")
        resp = web.json_response({"detail": "Prime authentication required"}, status=401)
        resp.headers["WWW-Authenticate"] = 'Bearer realm="prime-tunnel"'
        return resp

    async def _handle_auth(self, request: web.Request) -> web.StreamResponse:
        action = request.path[len(AUTH_PREFIX) :].strip("/")
        if action == "login" and request.method == "GET":
            return await self._login_page(request)
        if action == "poll" and request.method == "GET":
            return await self._poll(request)
        if action == "me":
            user = self._read_session(request.cookies.get(SESSION_COOKIE))
            if user is None:
                return web.json_response({"detail": "Not signed in"}, status=401)
            return web.json_response(
                {"user_id": user.user_id, "name": user.name, "email": user.email}
            )
        if action == "logout":
            resp = web.HTTPFound("/")
            resp.del_cookie(SESSION_COOKIE, path="/")
            resp.del_cookie(LOGIN_COOKIE, path="/")
            raise resp
        raise web.HTTPNotFound()

    async def _login_page(self, request: web.Request) -> web.StreamResponse:
        next_path = _safe_next(request.query.get("next"))
        if self._read_session(request.cookies.get(SESSION_COOKIE)):
            raise web.HTTPFound(next_path)

        login_id = request.cookies.get(LOGIN_COOKIE, "")
        login = self._logins.get(login_id)
        if login is None or login.expired or login.denied:
            now = time.monotonic()
            self._logins = {k: v for k, v in self._logins.items() if now - v.created < _LOGIN_TTL}
            while len(self._logins) >= _LOGIN_MAX:
                del self._logins[next(iter(self._logins))]
            private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
            public_pem = private_key.public_key().public_bytes(
                serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
            )
            try:
                challenge, status_token = await self.api.create_challenge(public_pem.decode())
            except (httpx.HTTPError, KeyError, ValueError) as e:
                logger.warning("Could not start Prime sign-in: %s", e)
                return _page(503, "Sign-in unavailable", _error_body())
            login_id = secrets.token_urlsafe(24)
            login = _PendingLogin(private_key, challenge, status_token, next_path)
            self._logins[login_id] = login
        else:
            login.next_path = next_path

        approve_url = (
            f"{self.frontend_url}/dashboard/tokens/challenge?code={quote(login.challenge)}"
        )
        body = _login_body(approve_url, login.challenge, request.host)
        resp = _page(200, "Sign in", body, script=_LOGIN_JS)
        self._set_cookie(resp, LOGIN_COOKIE, login_id, int(_LOGIN_TTL))
        return resp

    async def _advance_login(self, login: _PendingLogin) -> None:
        """Ask Prime whether the visitor approved, at most every couple of seconds."""
        async with login.lock:
            if login.user is not None or login.expired:
                return
            now = time.monotonic()
            if now - login.last_poll < _LOGIN_POLL_MIN_INTERVAL:
                return
            login.last_poll = now
            try:
                encrypted = await self.api.challenge_result(login.challenge, login.status_token)
            except ChallengeExpired:
                login.expired = True
                return
            if encrypted is None:
                return
            oaep = padding.OAEP(
                mgf=padding.MGF1(algorithm=hashes.SHA256()), algorithm=hashes.SHA256(), label=None
            )
            api_key = login.private_key.decrypt(encrypted, oaep).decode()
            # The key is only needed to learn who approved; it is not kept.
            user = await self.api.whoami(api_key)
            if user is None:
                login.expired = True
                return
            login.user = user
            login.denied = not await self.policy.permits(user, self.api, api_key)

    async def _poll(self, request: web.Request) -> web.StreamResponse:
        login_id = request.cookies.get(LOGIN_COOKIE, "")
        login = self._logins.get(login_id)
        if login is None:
            return web.json_response({"status": "expired"})
        try:
            await self._advance_login(login)
        except (httpx.HTTPError, ValueError) as e:
            logger.warning("Checking Prime sign-in failed: %s", e)
            return web.json_response({"status": "pending"})
        if login.expired:
            return web.json_response({"status": "expired"})
        if login.user is None:
            return web.json_response({"status": "pending"})
        if login.denied:
            who = login.user.email or login.user.name or login.user.user_id
            return web.json_response({"status": "denied", "user": who})
        resp = web.json_response({"status": "done", "next": login.next_path})
        self._finish_login(resp, login_id, login)
        return resp

    def _finish_login(self, resp: web.StreamResponse, login_id: str, login: _PendingLogin) -> None:
        assert login.user is not None
        self._set_cookie(resp, SESSION_COOKIE, self._make_session(login.user), _SESSION_TTL)
        resp.del_cookie(LOGIN_COOKIE, path="/")
        self._logins.pop(login_id, None)

    async def _finish_pending_login(self, request: web.Request) -> None:
        """Complete a sign-in the visitor approved without the sign-in page polling.

        They may come straight back to the tunnel (e.g. with Back) after approving.
        """
        login_id = request.cookies.get(LOGIN_COOKIE, "")
        login = self._logins.get(login_id)
        if login is None:
            return
        try:
            await self._advance_login(login)
        except (httpx.HTTPError, ValueError) as e:
            logger.warning("Checking Prime sign-in failed: %s", e)
            return
        if login.user is not None and not login.denied:
            resp = web.HTTPFound(request.path_qs)
            self._finish_login(resp, login_id, login)
            raise resp

    # -- forwarding ------------------------------------------------------------

    def _upstream_headers(self, request: web.Request, user: Optional[PrimeUser]) -> dict[str, str]:
        drop = _HOP_BY_HOP | {API_KEY_HEADER.lower(), PROBE_HEADER.lower(), "cookie"}
        drop |= {h.lower() for h in IDENTITY_HEADERS}
        if request.get("strip_authorization"):
            drop.add("authorization")
        headers = {k: v for k, v in request.headers.items() if k.lower() not in drop}
        cookies = [
            f"{k}={v}"
            for k, v in request.cookies.items()
            if k not in (SESSION_COOKIE, LOGIN_COOKIE)
        ]
        if cookies:
            headers["Cookie"] = "; ".join(cookies)
        if user is not None:
            headers["X-Prime-User-Id"] = user.user_id
            if user.name:
                headers["X-Prime-User-Name"] = quote(user.name, safe=" @.-_")
            if user.email:
                headers["X-Prime-User-Email"] = user.email
        return headers

    async def _forward(self, request: web.Request, user: Optional[PrimeUser]) -> web.StreamResponse:
        if request.headers.get("Upgrade", "").lower() == "websocket":
            return await self._forward_websocket(request, user)
        assert self._session is not None
        url = self._upstream_url(request, "http")
        try:
            upstream = await self._session.request(
                request.method,
                url,
                headers=self._upstream_headers(request, user),
                data=request.content if request.body_exists else None,
                allow_redirects=False,
                skip_auto_headers=("Accept-Encoding", "User-Agent", "Content-Type"),
            )
        except aiohttp.ClientError as e:
            logger.debug("Upstream request failed: %s", e)
            return web.Response(
                status=502, text="Bad gateway: the tunneled service is not answering"
            )

        async with upstream:
            resp = web.StreamResponse(status=upstream.status, reason=upstream.reason)
            for name, value in upstream.headers.items():
                if name.lower() not in _HOP_BY_HOP:
                    resp.headers.add(name, value)
            await resp.prepare(request)
            async for chunk in upstream.content.iter_any():
                await resp.write(chunk)
            await resp.write_eof()
            return resp

    def _upstream_url(self, request: web.Request, scheme: str) -> str:
        host = f"[{self.upstream_host}]" if ":" in self.upstream_host else self.upstream_host
        return f"{scheme}://{host}:{self.upstream_port}{request.raw_path}"

    async def _forward_websocket(
        self, request: web.Request, user: Optional[PrimeUser]
    ) -> web.StreamResponse:
        """Open the same websocket upstream and pump messages both ways."""
        assert self._session is not None
        headers = {
            k: v
            for k, v in self._upstream_headers(request, user).items()
            if k.lower() not in _WS_HANDSHAKE
        }
        protocols = [
            p.strip()
            for p in request.headers.get("Sec-WebSocket-Protocol", "").split(",")
            if p.strip()
        ]
        try:
            upstream = await self._session.ws_connect(
                self._upstream_url(request, "ws"),
                headers=headers,
                protocols=protocols,
                autoping=False,
                max_msg_size=0,
            )
        except (aiohttp.ClientError, aiohttp.WSServerHandshakeError) as e:
            logger.debug("Upstream websocket failed: %s", e)
            return web.Response(status=502, text="Bad gateway: the tunneled service refused")

        downstream = web.WebSocketResponse(
            protocols=[upstream.protocol] if upstream.protocol else (),
            autoping=False,
            max_msg_size=0,
        )
        await downstream.prepare(request)

        async def pump(src, dst) -> None:
            async for msg in src:
                if msg.type == aiohttp.WSMsgType.TEXT:
                    await dst.send_str(msg.data)
                elif msg.type == aiohttp.WSMsgType.BINARY:
                    await dst.send_bytes(msg.data)
                elif msg.type == aiohttp.WSMsgType.PING:
                    await dst.ping(msg.data)
                elif msg.type == aiohttp.WSMsgType.PONG:
                    await dst.pong(msg.data)
                else:
                    break
            await dst.close()

        tasks = [
            asyncio.ensure_future(pump(downstream, upstream)),
            asyncio.ensure_future(pump(upstream, downstream)),
        ]
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for t in tasks:
                t.cancel()
            await upstream.close()
            await downstream.close()
        return downstream


# -- pages ---------------------------------------------------------------------
# Styled after the Prime Intellect platform (app.primeintellect.ai).

_ASSETS = Path(__file__).with_name("auth_assets")
_PAGE_CSS = (_ASSETS / "page.css").read_text()
_LOGIN_JS = (_ASSETS / "login.js").read_text()
_LOGO_SVG = (_ASSETS / "prime-logo.svg").read_text()
_LOCK_ICON = (_ASSETS / "lock.svg").read_text()
_GLOBE_ICON = (_ASSETS / "globe.svg").read_text()
_ARROW_ICON = (_ASSETS / "arrow.svg").read_text()


def _page(status: int, title: str, body: str, script: str = "") -> web.Response:
    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex">
<title>{html.escape(title)} · Prime Intellect</title>
<style>{_PAGE_CSS}</style></head>
<body><main class="card"><div class="logo">{_LOGO_SVG}</div>{body}</main>
<footer>Secured by
<a href="https://www.primeintellect.ai" target="_blank" rel="noopener">Prime Intellect</a>
</footer>{f"<script>{script}</script>" if script else ""}</body></html>"""
    resp = web.Response(status=status, text=doc, content_type="text/html")
    resp.headers["Cache-Control"] = "no-store"
    resp.headers["Referrer-Policy"] = "no-referrer"
    return resp


def _eyebrow() -> str:
    return f'<div class="eyebrow mono">{_LOCK_ICON}Protected tunnel</div>'


def _error_body() -> str:
    return f"""{_eyebrow()}
<h1>Sign-in unavailable</h1>
<p>Could not reach Prime Intellect to start sign-in. Try again shortly.</p>
<button class="btn" type="button" onclick="location.reload()">Try again</button>"""


def _login_body(approve_url: str, challenge: str, host: str) -> str:
    return f"""{_eyebrow()}
<h1>Sign in to continue</h1>
<p>This tunnel is protected. Sign in with your Prime Intellect account to access it.</p>
<div class="host mono" title="{html.escape(host, quote=True)}">{_GLOBE_ICON}
<span>{html.escape(host)}</span></div>
<a class="btn" id="go" href="{html.escape(approve_url, quote=True)}" target="prime-auth"
   rel="opener" data-poll="{AUTH_PREFIX}/poll">Continue with Prime Intellect {_ARROW_ICON}</a>
<div class="status" id="status" role="status" aria-live="polite"></div>
<div class="divider"></div>
<div class="code-label mono">Verification code</div>
<div class="code mono">{html.escape(challenge)}</div>
<div class="hint">Check that the approval page shows this code.</div>"""


async def start_auth_proxy(
    upstream_port: int,
    owner_api_key: str,
    base_url: str,
    frontend_url: str,
    upstream_host: str = "127.0.0.1",
    team_id: Optional[str] = None,
    allowed_users: Optional[Iterable[str]] = None,
    allow_all: bool = False,
    secure_cookies: bool = True,
) -> AuthProxy:
    """Identify the owner from their API key and start an AuthProxy on a free local port."""
    api = PrimeAPI(base_url)
    try:
        owner = await api.whoami(owner_api_key)
    except httpx.HTTPError as e:
        await api.close()
        raise TunnelError(f"Could not reach Prime to set up tunnel protection: {e}") from e
    if owner is None:
        await api.close()
        raise TunnelAuthError("API key unauthorized. Check PRIME_API_KEY.")
    policy = AccessPolicy(owner.user_id, team_id, allowed_users, allow_all)
    proxy = AuthProxy(
        upstream_port,
        policy,
        api,
        frontend_url,
        upstream_host=upstream_host,
        secure_cookies=secure_cookies,
    )
    try:
        await proxy.start()
    except BaseException:
        await proxy.stop()
        raise
    return proxy
